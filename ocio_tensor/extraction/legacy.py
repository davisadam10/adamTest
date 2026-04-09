"""
ocio_tensor.extraction.legacy — OCIO 2.x GroupTransform-based op extractor.

This module implements :class:`LegacyExtractor`, which walks the
``processor.createGroupTransform()`` tree and dispatches each OCIO transform
to the corresponding ``nn.Module`` TensorOp.

For LUT transforms the GPU shader descriptor is used to extract the actual
LUT data (since the Python API does not expose the raw data directly on the
transform objects in all OCIO versions).

Unsupported transform types are replaced by :class:`UnsupportedOpModule`
sentinels that act as identity pass-throughs.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import torch.nn as nn

from .base import OpExtractor, UnsupportedOpModule

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401

__all__ = ["LegacyExtractor"]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Direction helpers
# ---------------------------------------------------------------------------

def _is_inverse(transform) -> bool:
    """Return True when the transform direction is INVERSE."""
    try:
        import PyOpenColorIO as OCIO  # noqa: F811
        return transform.getDirection() == OCIO.TRANSFORM_DIR_INVERSE
    except AttributeError:
        return False


def _direction_str(transform) -> str:
    return "inverse" if _is_inverse(transform) else "forward"


# ---------------------------------------------------------------------------
# LUT data extraction helpers
# ---------------------------------------------------------------------------

def _buf_to_numpy(buf, n_floats: int) -> np.ndarray:
    """Convert a ctypes float buffer or list to a numpy float32 array."""
    if hasattr(buf, "__len__"):
        return np.array(buf, dtype=np.float32).flatten()[:n_floats]
    # ctypes array
    import ctypes
    arr = np.ctypeslib.as_array(buf, shape=(n_floats,)).copy()
    return arr.astype(np.float32)


def _extract_lut1d_data(shader_desc, transform) -> tuple[np.ndarray | None, int]:
    """Try to extract 1-D LUT data from the GPU shader descriptor textures.

    Returns ``(lut_data, num_entries)`` or ``(None, 0)`` on failure.
    """
    try:
        n_tex = shader_desc.getNum1DTextures()
        for i in range(n_tex):
            tex_name, sampler_name, tex_width, tex_channels = shader_desc.get1DTexture(i)
            _, buf = shader_desc.get1DTextureValues(i)
            n_floats = tex_width * tex_channels
            data = _buf_to_numpy(buf, n_floats)
            if tex_channels == 3:
                # (N, 3) layout
                data = data.reshape(tex_width, 3)
            else:
                data = data.reshape(tex_width, 1)
            return data, tex_width
    except Exception as exc:  # noqa: BLE001
        log.debug("Could not extract 1D LUT from shader desc: %s", exc)
    return None, 0


def _extract_lut3d_data(shader_desc, index: int = 0) -> tuple[np.ndarray | None, int]:
    """Extract 3-D LUT data for the *index*-th 3D texture in *shader_desc*.

    Returns ``(flat_lut_data, size)`` or ``(None, 0)`` on failure.
    """
    try:
        n_tex = shader_desc.getNum3DTextures()
        if index >= n_tex:
            return None, 0
        # OCIO 2.x: get3DTexture returns (name, sampler_name, size)
        name, sampler_name, size = shader_desc.get3DTexture(index)
        _, buf = shader_desc.get3DTextureValues(index)
        n_floats = size * size * size * 3
        data = _buf_to_numpy(buf, n_floats)
        return data, size
    except Exception as exc:  # noqa: BLE001
        log.debug("Could not extract 3D LUT from shader desc: %s", exc)
    return None, 0


# ---------------------------------------------------------------------------
# Curve parsing helper for GradingRGBCurveTransform
# ---------------------------------------------------------------------------

def _parse_grading_curve(curve) -> list:
    """Extract control points from an OCIO GradingBSplineCurve object.

    Returns a list of (x, y) float tuples, or an empty list on failure.
    """
    pts = []
    try:
        n = curve.getNumControlPoints()
        for i in range(n):
            cp = curve.getControlPoint(i)
            pts.append((float(cp.x), float(cp.y)))
    except (AttributeError, TypeError):
        pass
    return pts


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class LegacyExtractor(OpExtractor):
    """Extract ``nn.Module`` TensorOps from an OCIO 2.x processor.

    Works with the stable OCIO 2.x Python API by walking the group transform
    tree returned by ``processor.createGroupTransform()``.  LUT data is
    extracted from the GPU shader descriptor since the transform objects do
    not always expose raw LUT data directly.

    Examples
    --------
    >>> import PyOpenColorIO as OCIO
    >>> config = OCIO.Config.CreateFromBuiltinConfig('studio-config-v1.0.0_aces-v1.3_ocio-v2.1')
    >>> proc = config.getProcessor('ACEScg', 'sRGB')
    >>> extractor = LegacyExtractor()
    >>> ops = extractor.extract(proc)
    """

    def extract(self, processor: "OCIO.Processor") -> list[nn.Module]:
        """Extract ops from *processor* by walking the group transform tree.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance.

        Returns
        -------
        list[nn.Module]
            Ordered list of ``nn.Module`` ops.
        """
        import PyOpenColorIO as OCIO  # noqa: F811

        # Build the GPU shader descriptor so we can extract LUT textures.
        try:
            gpu_proc = processor.getDefaultGPUProcessor()
            shader_desc = OCIO.GpuShaderDesc.CreateShaderDesc()
            gpu_proc.extractGpuShaderInfo(shader_desc)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not build GPU shader descriptor: %s", exc)
            shader_desc = None

        # Walk the group transform.
        group = processor.createGroupTransform()
        ops: list[nn.Module] = []
        lut3d_index = 0  # track which 3D texture to read next

        for i in range(group.getNumTransforms()):
            t = group.getTransform(i)
            try:
                op = self._dispatch(t, shader_desc, lut3d_index)
            except Exception as exc:  # noqa: BLE001
                type_name = type(t).__name__
                log.warning("Failed to build op for %s: %s", type_name, exc)
                op = UnsupportedOpModule(type_name, str(exc))

            if op is not None:
                ops.append(op)

                # Advance the 3D LUT counter if a Lut3D was consumed.
                if isinstance(t, OCIO.Lut3DTransform):
                    lut3d_index += 1

        return ops

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(
        self,
        transform,
        shader_desc,
        lut3d_index: int = 0,
    ) -> nn.Module | None:
        """Map an OCIO transform to a TensorOp ``nn.Module``.

        Parameters
        ----------
        transform:
            An OCIO transform object retrieved from the group.
        shader_desc:
            The GPU shader descriptor (used for LUT data).
        lut3d_index:
            Index of the next 3D texture to read from *shader_desc*.

        Returns
        -------
        nn.Module | None
            The corresponding TensorOp, an :class:`UnsupportedOpModule`, or
            ``None`` for no-op transforms.
        """
        import PyOpenColorIO as OCIO  # noqa: F811

        # Late imports to avoid circular dependencies at module load time.
        from ocio_tensor.ops import (  # noqa: PLC0415
            MatrixOffsetTensorOp,
            LogTensorOp,
            AntiLogTensorOp,
            ExponentTensorOp,
            RangeTensorOp,
            CDLTensorOp,
            FixedFunctionTensorOp,
            GradingPrimaryTensorOp,
            GradingToneTensorOp,
            GradingRGBCurveTensorOp,
            ExposureContrastTensorOp,
            Lut1DTensorOp,
            Lut3DTensorOp,
        )

        m = transform  # alias for brevity

        # ---- MatrixTransform ----------------------------------------
        if isinstance(m, OCIO.MatrixTransform):
            matrix = list(m.getMatrix())
            offset = list(m.getOffset())
            if _is_inverse(m):
                # Invert 4×4 matrix analytically
                import numpy as _np  # noqa: PLC0415
                mat44 = _np.array(matrix, dtype=np.float64).reshape(4, 4)
                try:
                    mat44_inv = _np.linalg.inv(mat44)
                    # Offset in inverted space: b_inv = -M_inv @ b
                    off4 = _np.array(offset, dtype=np.float64)
                    off_inv = -mat44_inv @ off4
                    return MatrixOffsetTensorOp(mat44_inv.flatten().tolist(), off_inv.tolist())
                except np.linalg.LinAlgError:
                    pass
            return MatrixOffsetTensorOp(matrix, offset)

        # ---- LogAffineTransform / LogCameraTransform ----------------
        if isinstance(m, (OCIO.LogAffineTransform, OCIO.LogCameraTransform)):
            log_slope = list(m.getLogSideSlopeValue())
            log_offset = list(m.getLogSideOffsetValue())
            lin_slope = list(m.getLinSideSlopeValue())
            lin_offset = list(m.getLinSideOffsetValue())
            base = float(m.getBase())
            direction = _direction_str(m)
            if direction == "inverse":
                return AntiLogTensorOp(log_slope, log_offset, lin_slope, lin_offset, base=base)
            return LogTensorOp(log_slope, log_offset, lin_slope, lin_offset, base=base)

        # ---- LogTransform -------------------------------------------
        if isinstance(m, OCIO.LogTransform):
            base = float(m.getBase())
            ones = [1.0, 1.0, 1.0]
            zeros = [0.0, 0.0, 0.0]
            direction = _direction_str(m)
            if direction == "inverse":
                return AntiLogTensorOp(ones, zeros, ones, zeros, base=base)
            return LogTensorOp(ones, zeros, ones, zeros, base=base)

        # ---- ExponentTransform --------------------------------------
        if isinstance(m, OCIO.ExponentTransform):
            value = list(m.getValue())  # 4-element [R, G, B, A] gamma
            direction = _direction_str(m)
            return ExponentTensorOp(value, style="basic", direction=direction)

        # ---- ExponentWithLinearTransform (moncurve) -----------------
        if isinstance(m, OCIO.ExponentWithLinearTransform):
            gamma = list(m.getGamma())      # 4-element
            offset_val = list(m.getOffset())  # 4-element (toe offset)
            direction = _direction_str(m)
            # Use the first channel values for the scalar moncurve
            g_scalar = float(gamma[0]) if gamma else 2.4
            o_scalar = float(offset_val[0]) if offset_val else 0.055
            return ExponentTensorOp(g_scalar, offset=o_scalar, style="moncurve", direction=direction)

        # ---- RangeTransform -----------------------------------------
        if isinstance(m, OCIO.RangeTransform):
            min_in = m.getMinInValue()
            max_in = m.getMaxInValue()
            min_out = m.getMinOutValue()
            max_out = m.getMaxOutValue()
            return RangeTensorOp(
                float(min_in) if min_in is not None else 0.0,
                float(max_in) if max_in is not None else 1.0,
                float(min_out) if min_out is not None else 0.0,
                float(max_out) if max_out is not None else 1.0,
            )

        # ---- CDLTransform -------------------------------------------
        if isinstance(m, OCIO.CDLTransform):
            slope = list(m.getSlope())
            offset_val = list(m.getOffset())
            power = list(m.getPower())
            sat = float(m.getSat())
            return CDLTensorOp(slope, offset_val, power, sat)

        # ---- FixedFunctionTransform ---------------------------------
        if isinstance(m, OCIO.FixedFunctionTransform):
            style_str = str(m.getStyle())
            try:
                params = list(m.getParams())
            except AttributeError:
                params = []
            return FixedFunctionTensorOp(style_str, params)

        # ---- GradingPrimaryTransform --------------------------------
        if isinstance(m, OCIO.GradingPrimaryTransform):
            style_str = str(m.getStyle())
            # Map OCIO style enum to our style strings
            if "LOG" in style_str.upper():
                style_key = "log"
            elif "LIN" in style_str.upper():
                style_key = "linear"
            else:
                style_key = "video"

            try:
                val = m.getValue()
                params = {
                    "brightness": float(getattr(val, "brightness", 0.0)),
                    "contrast": float(getattr(val, "contrast", 1.0)),
                    "saturation": float(getattr(val, "saturation", 1.0)),
                    "pivot": float(getattr(val, "pivot", 0.18)),
                }
                # Per-channel gain/lift/gamma if exposed
                if hasattr(val, "gain"):
                    g = val.gain
                    if hasattr(g, "red"):
                        params["gain"] = [float(g.red), float(g.green), float(g.blue)]
                if hasattr(val, "lift"):
                    lf = val.lift
                    if hasattr(lf, "red"):
                        params["lift"] = [float(lf.red), float(lf.green), float(lf.blue)]
                if hasattr(val, "gamma"):
                    gm = val.gamma
                    if hasattr(gm, "red"):
                        params["gamma"] = [float(gm.red), float(gm.green), float(gm.blue)]
                if hasattr(val, "offset"):
                    of = val.offset
                    if hasattr(of, "red"):
                        params["offset"] = [float(of.red), float(of.green), float(of.blue)]
            except AttributeError:
                params = {}

            return GradingPrimaryTensorOp(style_key, params)

        # ---- ExposureContrastTransform ------------------------------
        if isinstance(m, OCIO.ExposureContrastTransform):
            style_str = str(m.getStyle())
            if "LOG" in style_str.upper():
                style_key = "log"
            elif "LIN" in style_str.upper():
                style_key = "linear"
            else:
                style_key = "video"

            exposure = 0.0
            contrast = 1.0
            gamma = 1.0
            pivot = 0.18

            try:
                exposure = float(m.getExposure())
                contrast = float(m.getContrast())
                gamma = float(m.getGamma())
                pivot = float(m.getPivot())
            except AttributeError:
                pass

            return ExposureContrastTensorOp(
                exposure=exposure, contrast=contrast, gamma=gamma, pivot=pivot, style=style_key
            )

        # ---- Lut1DTransform -----------------------------------------
        if isinstance(m, OCIO.Lut1DTransform):
            lut_data = None
            if shader_desc is not None:
                lut_data, n_entries = _extract_lut1d_data(shader_desc, m)
            if lut_data is None:
                # Try direct length query
                try:
                    n_entries = m.getLength()
                    lut_data = np.zeros((n_entries, 3), dtype=np.float32)
                    for i in range(n_entries):
                        r, g, b = m.getValue(i)
                        lut_data[i] = [r, g, b]
                except Exception:  # noqa: BLE001
                    return UnsupportedOpModule("Lut1DTransform", "Could not extract LUT data")
            return Lut1DTensorOp(lut_data, input_min=0.0, input_max=1.0)

        # ---- Lut3DTransform -----------------------------------------
        if isinstance(m, OCIO.Lut3DTransform):
            lut_data = None
            size = 0
            if shader_desc is not None:
                lut_data, size = _extract_lut3d_data(shader_desc, lut3d_index)
            if lut_data is None:
                # Try to read directly from transform object
                try:
                    size = m.getGridSize()
                    total = size * size * size
                    lut_flat = []
                    for b in range(size):
                        for g in range(size):
                            for r in range(size):
                                rv, gv, bv = m.getValue(r, g, b)
                                lut_flat.extend([rv, gv, bv])
                    lut_data = np.array(lut_flat, dtype=np.float32)
                except Exception:  # noqa: BLE001
                    return UnsupportedOpModule("Lut3DTransform", "Could not extract LUT data")
            return Lut3DTensorOp(lut_data, size)

        # ---- GradingToneTransform -----------------------------------
        if isinstance(m, OCIO.GradingToneTransform):
            style_str = str(m.getStyle())
            if "LOG" in style_str.upper():
                style_key = "log"
            elif "LIN" in style_str.upper():
                style_key = "linear"
            else:
                style_key = "video"
            return GradingToneTensorOp(style_key)

        # ---- GradingRGBCurveTransform --------------------------------
        if isinstance(m, OCIO.GradingRGBCurveTransform):
            style_str = str(m.getStyle())
            if "LOG" in style_str.upper():
                style_key = "log"
            elif "LIN" in style_str.upper():
                style_key = "linear"
            else:
                style_key = "video"
            try:
                curves = {
                    "master": _parse_grading_curve(m.getValue().getMasterCurve()),
                    "red":    _parse_grading_curve(m.getValue().getRedCurve()),
                    "green":  _parse_grading_curve(m.getValue().getGreenCurve()),
                    "blue":   _parse_grading_curve(m.getValue().getBlueCurve()),
                }
            except AttributeError:
                curves = {}
            return GradingRGBCurveTensorOp(style_key, curves)

        # ---- Unsupported --------------------------------------------
        type_name = type(m).__name__
        log.warning("LegacyExtractor: unsupported transform type %r", type_name)
        return UnsupportedOpModule(type_name)
