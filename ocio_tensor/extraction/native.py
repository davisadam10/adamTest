"""
ocio_tensor.extraction.native — OCIO 2.6+ native op-descriptor extractor.

Uses ``processor.getOpDescriptors()`` and ``processor.getOpFingerprint()``
(OCIO 2.6+ Track A API) to obtain typed op descriptors without CPU-baking.

A module-level cache keyed on the processor fingerprint avoids rebuilding the
pipeline for identical processors.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch.nn as nn

from .base import OpExtractor, UnsupportedOpModule

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401

__all__ = ["NativeExtractor"]

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level cache: fingerprint → op list
# ---------------------------------------------------------------------------
_PROCESSOR_CACHE: dict[str, list[nn.Module]] = {}


# ---------------------------------------------------------------------------
# Direction helper
# ---------------------------------------------------------------------------

def _desc_direction(desc) -> str:
    try:
        import PyOpenColorIO as OCIO  # noqa: F811
        return "inverse" if desc.getDirection() == OCIO.TRANSFORM_DIR_INVERSE else "forward"
    except AttributeError:
        return "forward"


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class NativeExtractor(OpExtractor):
    """Extract ``nn.Module`` TensorOps via the OCIO 2.6+ native descriptor API.

    Uses ``processor.getOpDescriptors()`` to iterate op metadata without
    triggering a full CPU bake.  Results are cached by processor fingerprint
    (``processor.getOpFingerprint()``) so identical processor configurations
    are built only once.

    Examples
    --------
    >>> import PyOpenColorIO as OCIO
    >>> config = OCIO.Config.CreateFromBuiltinConfig('studio-config-v1.0.0_aces-v1.3_ocio-v2.1')
    >>> proc = config.getProcessor('ACEScg', 'sRGB')
    >>> extractor = NativeExtractor()
    >>> ops = extractor.extract(proc)
    """

    def extract(self, processor: "OCIO.Processor") -> list[nn.Module]:
        """Extract ops from *processor* using the native descriptor API.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance.

        Returns
        -------
        list[nn.Module]
            Ordered list of ``nn.Module`` ops.  Results are cached by
            fingerprint.
        """
        # Try to get fingerprint for caching.
        try:
            fingerprint = processor.getOpFingerprint()
        except AttributeError:
            fingerprint = None

        if fingerprint is not None and fingerprint in _PROCESSOR_CACHE:
            log.debug("NativeExtractor: cache hit for fingerprint %r", fingerprint)
            return _PROCESSOR_CACHE[fingerprint]

        ops = []
        try:
            descriptors = processor.getOpDescriptors()
            for desc in descriptors:
                try:
                    op = self._desc_to_op(desc)
                except Exception as exc:  # noqa: BLE001
                    type_name = str(getattr(desc, "getType", lambda: "unknown")())
                    log.warning("NativeExtractor: failed to build op for %r: %s", type_name, exc)
                    op = UnsupportedOpModule(type_name, str(exc))
                ops.append(op)
        except AttributeError as exc:
            log.warning(
                "NativeExtractor: getOpDescriptors() not available: %s.  "
                "Consider using LegacyExtractor instead.",
                exc,
            )

        if fingerprint is not None:
            _PROCESSOR_CACHE[fingerprint] = ops

        return ops

    # ------------------------------------------------------------------
    # Descriptor → TensorOp mapping
    # ------------------------------------------------------------------

    def _desc_to_op(self, desc) -> nn.Module:
        """Convert a single OCIO op descriptor to a TensorOp ``nn.Module``.

        Parameters
        ----------
        desc:
            An OCIO op descriptor object (from ``processor.getOpDescriptors()``).

        Returns
        -------
        nn.Module
            The corresponding TensorOp, or an :class:`UnsupportedOpModule`
            for unknown descriptor types.
        """
        from ocio_tensor.ops import (  # noqa: PLC0415
            MatrixOffsetTensorOp,
            LogTensorOp,
            AntiLogTensorOp,
            ExponentTensorOp,
            RangeTensorOp,
            CDLTensorOp,
            FixedFunctionTensorOp,
            GradingPrimaryTensorOp,
            ExposureContrastTensorOp,
            Lut1DTensorOp,
            Lut3DTensorOp,
            Lut3DTensorOpCUDA,
        )

        # OpDescriptorType enum values (string form used for dispatch).
        op_type: str = str(desc.getType())

        direction = _desc_direction(desc)

        # ---- Matrix / Offset ----------------------------------------
        if "MATRIX" in op_type.upper() or op_type == "OP_MATRIX":
            matrix = list(desc.getParamDoubleArray("matrix", 16))
            offset = list(desc.getParamDoubleArray("offset", 4))
            return MatrixOffsetTensorOp(matrix, offset)

        # ---- Log / AntiLog ------------------------------------------
        if "LOG" in op_type.upper():
            try:
                log_slope = list(desc.getParamDoubleArray("logSideSlope", 3))
                log_offset = list(desc.getParamDoubleArray("logSideOffset", 3))
                lin_slope = list(desc.getParamDoubleArray("linSideSlope", 3))
                lin_offset = list(desc.getParamDoubleArray("linSideOffset", 3))
            except (AttributeError, RuntimeError):
                ones = [1.0, 1.0, 1.0]
                zeros = [0.0, 0.0, 0.0]
                log_slope, log_offset, lin_slope, lin_offset = ones, zeros, ones, zeros

            try:
                base = float(desc.getParamDouble("base"))
            except (AttributeError, RuntimeError):
                base = 2.0

            if direction == "inverse":
                return AntiLogTensorOp(log_slope, log_offset, lin_slope, lin_offset, base=base)
            return LogTensorOp(log_slope, log_offset, lin_slope, lin_offset, base=base)

        # ---- Exponent -----------------------------------------------
        if "EXPONENT" in op_type.upper():
            try:
                gamma = list(desc.getParamDoubleArray("gamma", 4))
            except (AttributeError, RuntimeError):
                gamma = [1.0, 1.0, 1.0, 1.0]

            try:
                style_str = str(desc.getParamString("style"))
            except (AttributeError, RuntimeError):
                style_str = "basic"

            style = "moncurve" if "moncurve" in style_str.lower() else "basic"

            if style == "moncurve":
                try:
                    offset_val = list(desc.getParamDoubleArray("offset", 4))
                    g0 = float(gamma[0]) if gamma else 2.4
                    o0 = float(offset_val[0]) if offset_val else 0.055
                except (AttributeError, RuntimeError):
                    g0, o0 = 2.4, 0.055
                return ExponentTensorOp(g0, offset=o0, style="moncurve", direction=direction)

            return ExponentTensorOp(gamma, style="basic", direction=direction)

        # ---- Range --------------------------------------------------
        if "RANGE" in op_type.upper():
            try:
                min_in = float(desc.getParamDouble("minInValue"))
                max_in = float(desc.getParamDouble("maxInValue"))
                min_out = float(desc.getParamDouble("minOutValue"))
                max_out = float(desc.getParamDouble("maxOutValue"))
            except (AttributeError, RuntimeError):
                min_in, max_in, min_out, max_out = 0.0, 1.0, 0.0, 1.0
            return RangeTensorOp(min_in, max_in, min_out, max_out)

        # ---- CDL ----------------------------------------------------
        if "CDL" in op_type.upper():
            try:
                slope = list(desc.getParamDoubleArray("slope", 3))
                offset_cdl = list(desc.getParamDoubleArray("offset", 3))
                power = list(desc.getParamDoubleArray("power", 3))
                saturation = float(desc.getParamDouble("saturation"))
            except (AttributeError, RuntimeError):
                slope = [1.0, 1.0, 1.0]
                offset_cdl = [0.0, 0.0, 0.0]
                power = [1.0, 1.0, 1.0]
                saturation = 1.0
            return CDLTensorOp(slope, offset_cdl, power, saturation)

        # ---- LUT 1D -------------------------------------------------
        if "LUT1D" in op_type.upper() or op_type == "OP_LUT1D":
            try:
                lut_data = desc.getLutData()
                if hasattr(lut_data, "shape"):
                    # Already a numpy array
                    lut_np = lut_data.astype(np.float32)
                else:
                    lut_np = np.array(list(lut_data), dtype=np.float32)
                return Lut1DTensorOp(lut_np)
            except (AttributeError, RuntimeError) as exc:
                return UnsupportedOpModule(op_type, f"getLutData() failed: {exc}")

        # ---- LUT 3D -------------------------------------------------
        if "LUT3D" in op_type.upper() or op_type == "OP_LUT3D":
            try:
                lut_data = desc.getLutData()
                if hasattr(lut_data, "shape"):
                    lut_np = lut_data.astype(np.float32).flatten()
                else:
                    lut_np = np.array(list(lut_data), dtype=np.float32)

                # Determine grid size
                try:
                    size = int(desc.getParamInt("gridSize"))
                except (AttributeError, RuntimeError):
                    # Infer from data length: N^3 * 3
                    n_voxels = lut_np.size // 3
                    size = round(n_voxels ** (1 / 3))

                # Check interpolation style
                try:
                    interp = str(desc.getParamString("interpolation")).lower()
                except (AttributeError, RuntimeError):
                    interp = "linear"

                if "tetra" in interp:
                    return Lut3DTensorOpCUDA(lut_np, size)
                return Lut3DTensorOp(lut_np, size)

            except (AttributeError, RuntimeError) as exc:
                return UnsupportedOpModule(op_type, f"getLutData() failed: {exc}")

        # ---- Fixed Function -----------------------------------------
        if "FIXED" in op_type.upper() or "FUNCTION" in op_type.upper():
            try:
                style_str = str(desc.getParamString("style"))
            except (AttributeError, RuntimeError):
                style_str = op_type
            try:
                params = list(desc.getParamDoubleArray("params", 8))
            except (AttributeError, RuntimeError):
                params = []
            return FixedFunctionTensorOp(style_str, params)

        # ---- Grading Primary ----------------------------------------
        if "GRADING_PRIMARY" in op_type.upper() or "GRADINGPRIMARY" in op_type.upper():
            try:
                style_str = str(desc.getParamString("style"))
            except (AttributeError, RuntimeError):
                style_str = "log"
            style_key = "log" if "LOG" in style_str.upper() else (
                "linear" if "LIN" in style_str.upper() else "video"
            )
            return GradingPrimaryTensorOp(style_key)

        # ---- Exposure Contrast --------------------------------------
        if "EXPOSURE" in op_type.upper() or "CONTRAST" in op_type.upper():
            try:
                style_str = str(desc.getParamString("style"))
            except (AttributeError, RuntimeError):
                style_str = "linear"
            style_key = "log" if "LOG" in style_str.upper() else (
                "linear" if "LIN" in style_str.upper() else "video"
            )
            try:
                exposure = float(desc.getParamDouble("exposure"))
                contrast = float(desc.getParamDouble("contrast"))
                gamma = float(desc.getParamDouble("gamma"))
                pivot = float(desc.getParamDouble("pivot"))
            except (AttributeError, RuntimeError):
                exposure, contrast, gamma, pivot = 0.0, 1.0, 1.0, 0.18
            return ExposureContrastTensorOp(
                exposure=exposure, contrast=contrast, gamma=gamma, pivot=pivot, style=style_key
            )

        # ---- Unknown ------------------------------------------------
        log.warning("NativeExtractor: unknown op type %r", op_type)
        return UnsupportedOpModule(op_type)
