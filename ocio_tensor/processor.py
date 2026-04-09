"""
ocio_tensor.processor — The top-level ``TensorProcessor`` ``nn.Module``.

``TensorProcessor`` wraps an ``PyOpenColorIO.Processor`` instance and converts
its internal op list into a sequential ``nn.ModuleList`` of differentiable
PyTorch ops.  The resulting module can be used exactly like any other
``nn.Module``:

* Call it on an NCHW float32 tensor to transform colours.
* Move it to CUDA with ``.to('cuda')`` or ``.cuda()``.
* Nest it inside a larger network for end-to-end colour-aware learning.

Op type mapping
---------------
The extraction strategy (see :mod:`ocio_tensor.extraction`) returns a list of
op descriptor dicts.  ``TensorProcessor`` maps each dict's ``"type"`` key to
the appropriate ``nn.Module`` class:

+---------------------------+--------------------------------------+
| OCIO op type              | nn.Module class                      |
+===========================+======================================+
| ``Matrix``                | :class:`~.ops.MatrixOffsetTensorOp`  |
| ``Log``                   | :class:`~.ops.LogTensorOp`           |
| ``AntiLog``               | :class:`~.ops.AntiLogTensorOp`       |
| ``Exponent``              | :class:`~.ops.ExponentTensorOp`      |
| ``ExponentWithLinear``    | :class:`~.ops.ExponentTensorOp`      |
| ``Gamma``                 | :class:`~.ops.GammaTensorOp`         |
| ``Range``                 | :class:`~.ops.RangeTensorOp`         |
| ``CDL``                   | :class:`~.ops.CDLTensorOp`           |
| ``Lut1D``                 | :class:`~.ops.Lut1DTensorOp`         |
| ``Lut3D``                 | :class:`~.ops.Lut3DTensorOp`         |
| ``FixedFunction``         | :class:`~.ops.FixedFunctionTensorOp` |
| ``GradingPrimary``        | :class:`~.ops.GradingPrimaryTensorOp`|
| ``GradingTone``           | :class:`~.ops.GradingToneTensorOp`  |
| ``GradingRGBCurve``       | :class:`~.ops.GradingRGBCurveTensorOp`|
| ``ExposureContrast``      | :class:`~.ops.ExposureContrastTensorOp`|
+---------------------------+--------------------------------------+

Unknown op types raise a ``ValueError`` unless ``strict=False`` is passed to
the constructor, in which case they are silently skipped.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn

from .extraction import get_extractor, OpExtractor
from .ops import (
    MatrixOffsetTensorOp,
    LogTensorOp,
    AntiLogTensorOp,
    ExponentTensorOp,
    GammaTensorOp,
    RangeTensorOp,
    CDLTensorOp,
    Lut1DTensorOp,
    Lut3DTensorOp,
    Lut3DTensorOpCUDA,
    FixedFunctionTensorOp,
    GradingPrimaryTensorOp,
    GradingToneTensorOp,
    GradingRGBCurveTensorOp,
    ExposureContrastTensorOp,
)

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401

log = logging.getLogger(__name__)

__all__ = ["TensorProcessor"]


# ---------------------------------------------------------------------------
# Op builder: maps descriptor dict → nn.Module instance
# ---------------------------------------------------------------------------

def _build_op(desc: dict, use_cuda_lut: bool = False) -> Optional[nn.Module]:  # noqa: C901
    """Construct an ``nn.Module`` from an op descriptor dict.

    Parameters
    ----------
    desc:
        Op descriptor as returned by an :class:`~ocio_tensor.extraction.OpExtractor`.
    use_cuda_lut:
        When ``True``, use :class:`Lut3DTensorOpCUDA` for 3-D LUTs.

    Returns
    -------
    nn.Module or None
        ``None`` is returned for opaque/passthrough descriptors.

    Raises
    ------
    ValueError
        For unrecognised op types when called from a strict ``TensorProcessor``.
    """
    op_type: str = desc.get("type", "")

    # ------------------------------------------------------------------ Matrix
    if op_type == "Matrix":
        return MatrixOffsetTensorOp(
            matrix=desc["matrix"],
            offset=desc["offset"],
        )

    # ------------------------------------------------------------------ Log
    if op_type == "Log":
        return LogTensorOp(
            log_slope=desc.get("log_slope", [1.0, 1.0, 1.0]),
            log_offset=desc.get("log_offset", [0.0, 0.0, 0.0]),
            lin_slope=desc.get("lin_slope", [1.0, 1.0, 1.0]),
            lin_offset=desc.get("lin_offset", [0.0, 0.0, 0.0]),
            base=desc.get("base", 2.0),
        )

    if op_type == "AntiLog":
        return AntiLogTensorOp(
            log_slope=desc.get("log_slope", [1.0, 1.0, 1.0]),
            log_offset=desc.get("log_offset", [0.0, 0.0, 0.0]),
            lin_slope=desc.get("lin_slope", [1.0, 1.0, 1.0]),
            lin_offset=desc.get("lin_offset", [0.0, 0.0, 0.0]),
            base=desc.get("base", 2.0),
        )

    # ----------------------------------------------------------------- Exponent
    if op_type in ("Exponent", "ExponentWithLinear"):
        style = desc.get("style", "basic")
        # Normalise OCIO style strings to our style names
        if "linear" in style.lower() or "moncurve" in style.lower():
            style = "moncurve"
        else:
            style = "basic"
        return ExponentTensorOp(
            gamma=desc.get("gamma", [1.0, 1.0, 1.0, 1.0]),
            offset=desc.get("offset", 0.0),
            style=style,
            direction=desc.get("direction", "forward"),
        )

    # ------------------------------------------------------------------ Gamma
    if op_type == "Gamma":
        raw_style = str(desc.get("style", "basic")).lower()
        # Map OCIO style strings
        if "mirror" in raw_style and "moncurve" in raw_style:
            style = "moncurve_mirror"
        elif "moncurve" in raw_style:
            style = "moncurve"
        elif "mirror" in raw_style:
            style = "basic_mirror"
        elif "pass" in raw_style:
            style = "basic_pass_thru"
        else:
            style = "basic"
        return GammaTensorOp(
            gamma=desc.get("gamma", 1.0),
            offset=desc.get("offset", 0.0),
            style=style,
        )

    # ------------------------------------------------------------------ Range
    if op_type == "Range":
        return RangeTensorOp(
            min_in=desc.get("min_in", 0.0),
            max_in=desc.get("max_in", 1.0),
            min_out=desc.get("min_out", 0.0),
            max_out=desc.get("max_out", 1.0),
            style=desc.get("style", "clamp"),
        )

    # -------------------------------------------------------------------- CDL
    if op_type == "CDL":
        return CDLTensorOp(
            slope=desc.get("slope", [1.0, 1.0, 1.0]),
            offset=desc.get("offset", [0.0, 0.0, 0.0]),
            power=desc.get("power", [1.0, 1.0, 1.0]),
            saturation=desc.get("saturation", 1.0),
            style=desc.get("style", "asc_cdl"),
        )

    # ------------------------------------------------------------------ Lut1D
    if op_type == "Lut1D":
        import numpy as np
        return Lut1DTensorOp(
            lut_data=np.asarray(desc["lut"], dtype=np.float32),
            input_min=desc.get("input_min", 0.0),
            input_max=desc.get("input_max", 1.0),
            half_domain=bool(desc.get("half_domain", False)),
        )

    # ------------------------------------------------------------------ Lut3D
    if op_type == "Lut3D":
        import numpy as np
        lut_data = np.asarray(desc["lut"], dtype=np.float32)
        size = int(desc["grid_size"])
        if use_cuda_lut:
            return Lut3DTensorOpCUDA(lut_data=lut_data, size=size)
        return Lut3DTensorOp(lut_data=lut_data, size=size)

    # ---------------------------------------------------------- FixedFunction
    if op_type == "FixedFunction":
        try:
            return FixedFunctionTensorOp(
                style=desc.get("style", ""),
                params=desc.get("params", []),
            )
        except NotImplementedError as exc:
            warnings.warn(str(exc), stacklevel=3)
            return None

    # --------------------------------------------------------- GradingPrimary
    if op_type == "GradingPrimary":
        return GradingPrimaryTensorOp(
            style=desc.get("style", "log"),
            params=desc.get("params") or {},
        )

    # ------------------------------------------------------------ GradingTone
    if op_type == "GradingTone":
        return GradingToneTensorOp(
            style=desc.get("style", "log"),
            params=desc.get("params") or {},
        )

    # -------------------------------------------------------- GradingRGBCurve
    if op_type == "GradingRGBCurve":
        return GradingRGBCurveTensorOp(
            style=desc.get("style", "log"),
            curves=desc.get("curves") or {},
        )

    # ------------------------------------------------------ ExposureContrast
    if op_type == "ExposureContrast":
        return ExposureContrastTensorOp(
            style=desc.get("style", "linear"),
            exposure=float(desc.get("exposure", 0.0)),
            contrast=float(desc.get("contrast", 1.0)),
            gamma=float(desc.get("gamma", 1.0)),
            pivot=float(desc.get("pivot", 0.18)),
        )

    # ------------------------------------------------- Opaque CPU passthrough
    if op_type == "__opaque_cpu__":
        log.warning(
            "TensorProcessor: opaque OCIO CPU processor encountered. "
            "This op is not differentiable and will be wrapped in a "
            "non-differentiable passthrough layer."
        )
        cpu_proc = desc.get("cpu_processor")
        if cpu_proc is not None:
            return _OpaqueCPUPassthrough(cpu_proc)
        return None

    return None  # caller decides whether to raise


# ---------------------------------------------------------------------------
# Opaque CPU passthrough (non-differentiable fallback)
# ---------------------------------------------------------------------------

class _OpaqueCPUPassthrough(nn.Module):
    """Non-differentiable wrapper around an OCIO CPU processor.

    Used only as a last resort when no structured op data can be extracted.
    Gradients *do not* flow through this layer.
    """

    def __init__(self, cpu_processor) -> None:  # noqa: ANN001
        super().__init__()
        self._cpu = cpu_processor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import numpy as np

        device = x.device
        dtype = x.dtype
        x_np = x.detach().cpu().numpy()
        B, C, H, W = x_np.shape

        out = np.empty_like(x_np)
        for b in range(B):
            # OCIO applyRGB expects HWC layout with 3 channels
            frame = x_np[b].transpose(1, 2, 0)  # (H, W, C)
            if C == 3:
                rgb = frame.reshape(-1, 3).astype(np.float32)
                result = np.array(
                    [self._cpu.applyRGB(list(px)) for px in rgb], dtype=np.float32
                ).reshape(H, W, 3)
            else:
                result = frame  # pass through unknown channel counts
            out[b] = result.transpose(2, 0, 1)

        return torch.from_numpy(out).to(device=device, dtype=dtype)

    def extra_repr(self) -> str:
        return "mode=opaque_cpu_passthrough (not differentiable)"


# ---------------------------------------------------------------------------
# TensorProcessor
# ---------------------------------------------------------------------------

class TensorProcessor(nn.Module):
    """Differentiable ``nn.Module`` pipeline built from an OCIO processor.

    Converts a ``PyOpenColorIO.Processor`` into a sequential list of
    differentiable PyTorch ops.  All colour-science coefficients are stored as
    non-trainable buffers so that ``to(device)`` / ``to(dtype)`` work as
    expected, and gradients flow through the entire forward computation.

    Parameters
    ----------
    processor:
        A ``PyOpenColorIO.Processor`` instance.
    extractor:
        Optional custom :class:`~ocio_tensor.extraction.OpExtractor`.  When
        ``None`` (default), :func:`~ocio_tensor.extraction.get_extractor` is
        called to auto-select the best available strategy.
    strict:
        When ``True`` (default), raise :exc:`ValueError` for any op type that
        cannot be mapped to a differentiable module.  When ``False``, unknown
        ops are silently skipped.
    use_cuda_lut:
        When ``True``, prefer :class:`~.ops.Lut3DTensorOpCUDA` (tetrahedral
        interpolation) for 3-D LUT ops.  Requires the optional CUDA extension.
        Falls back gracefully to trilinear when unavailable.

    Examples
    --------
    >>> import PyOpenColorIO as OCIO
    >>> import torch
    >>> import ocio_tensor
    >>>
    >>> config = OCIO.Config.CreateFromEnv()
    >>> proc = config.getProcessor("ACEScg", "sRGB")
    >>> tp = ocio_tensor.TensorProcessor(proc)
    >>>
    >>> x = torch.rand(1, 3, 256, 256)
    >>> y = tp(x)               # forward pass
    >>> y.mean().backward()     # gradients through all ops
    """

    def __init__(
        self,
        processor: "OCIO.Processor",
        extractor: Optional[OpExtractor] = None,
        strict: bool = True,
        use_cuda_lut: bool = False,
    ) -> None:
        super().__init__()

        if extractor is None:
            extractor = get_extractor()

        descriptors = extractor.extract(processor)

        ops: list[nn.Module] = []
        for i, desc in enumerate(descriptors):
            op_type = desc.get("type", "<unknown>")
            try:
                module = _build_op(desc, use_cuda_lut=use_cuda_lut)
            except Exception as exc:
                if strict:
                    raise ValueError(
                        f"TensorProcessor: failed to build op #{i} (type={op_type!r}): {exc}"
                    ) from exc
                warnings.warn(
                    f"TensorProcessor: skipping op #{i} (type={op_type!r}): {exc}",
                    stacklevel=2,
                )
                continue

            if module is None:
                if strict and op_type not in ("__opaque_cpu__",):
                    raise ValueError(
                        f"TensorProcessor: unrecognised op type {op_type!r} at index {i}."
                    )
                if module is None:
                    log.debug("Skipping op %d (type=%r): no module built.", i, op_type)
                continue

            ops.append(module)
            log.debug("Built op %d: %r → %s", i, op_type, type(module).__name__)

        self.ops = nn.ModuleList(ops)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the full OCIO colour transform pipeline to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3 (or 4
            for ops that support alpha).  Values should typically be in the
            range expected by the source colour space.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape, in the target colour space.
        """
        for op in self.ops:
            x = op(x)
        return x

    def __len__(self) -> int:
        return len(self.ops)

    def extra_repr(self) -> str:
        return f"num_ops={len(self.ops)}"
