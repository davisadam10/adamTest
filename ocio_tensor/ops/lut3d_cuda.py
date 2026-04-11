"""
ocio_tensor.ops.lut3d_cuda — Tetrahedral 3-D LUT with custom CUDA kernel.

At import time this module attempts to JIT-compile the CUDA extension located
at ``ocio_tensor/cuda/lut3d_kernel.cu``.  If compilation fails (no CUDA
toolkit, incompatible driver, etc.) ``_cuda_ext`` is set to ``None`` and all
:class:`Lut3DTensorOpCUDA` instances silently fall back to trilinear
interpolation via :class:`~ocio_tensor.ops.lut3d.Lut3DTensorOp`.
"""

from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function

__all__ = ["Lut3DTensorOpCUDA", "_Lut3DTetrahedralFunction"]

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level CUDA extension (loaded once at import time)
# ---------------------------------------------------------------------------
_cuda_ext = None  # type: ignore[assignment]

def _try_load_cuda_ext():
    """Attempt to JIT-compile the tetrahedral LUT CUDA extension.

    Returns the compiled extension module or ``None`` on failure.
    """
    if not torch.cuda.is_available():
        log.debug("CUDA not available; skipping lut3d_cuda JIT compilation.")
        return None

    try:
        from torch.utils.cpp_extension import load  # noqa: PLC0415

        _here = os.path.dirname(os.path.abspath(__file__))
        kernel_path = os.path.normpath(
            os.path.join(_here, "..", "cuda", "lut3d_kernel.cu")
        )

        if not os.path.isfile(kernel_path):
            warnings.warn(
                f"lut3d_kernel.cu not found at {kernel_path!r}; "
                "tetrahedral LUT will fall back to trilinear.",
                stacklevel=2,
            )
            return None

        ext = load(
            name="lut3d_cuda",
            sources=[kernel_path],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
        log.info("lut3d_cuda CUDA extension loaded successfully.")
        return ext

    except (ImportError, RuntimeError, OSError) as exc:
        warnings.warn(
            f"CUDA LUT3D extension unavailable: {exc}  "
            "Falling back to trilinear interpolation.",
            stacklevel=2,
        )
        return None


_cuda_ext = _try_load_cuda_ext()


# ---------------------------------------------------------------------------
# autograd.Function wrapper around the CUDA kernel
# ---------------------------------------------------------------------------

class _Lut3DTetrahedralFunction(Function):
    """Autograd-compatible wrapper for the tetrahedral LUT CUDA kernels.

    This class is only used when ``_cuda_ext`` is not ``None`` *and* the
    input tensor resides on a CUDA device.

    Forward:
        Calls ``_cuda_ext.lut3d_forward(x, lut)`` and saves tensors for
        the backward pass.
    Backward:
        Calls ``_cuda_ext.lut3d_backward(grad_out, x, lut)`` to obtain
        gradients w.r.t. ``x`` and the LUT table.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        lut: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, lut)
        return _cuda_ext.lut3d_forward(x, lut)  # type: ignore[union-attr]

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x, lut = ctx.saved_tensors
        grad_x, grad_lut = _cuda_ext.lut3d_backward(grad_out, x, lut)  # type: ignore[union-attr]
        return grad_x, grad_lut


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------

class Lut3DTensorOpCUDA(nn.Module):
    """Tetrahedral 3-D LUT with a custom CUDA kernel.

    Falls back to :class:`~ocio_tensor.ops.lut3d.Lut3DTensorOp` (trilinear
    interpolation) when the CUDA extension is unavailable or when the input
    tensor is on the CPU.

    Parameters
    ----------
    lut_data:
        Flat float array of length ``size**3 * 3`` in OCIO B-G-R ordering.
    size:
        Grid size along each axis.
    """

    lut: torch.Tensor

    is_invertible = False  # arbitrary 3D LUT mapping has no closed-form inverse

    def __init__(self, lut_data: np.ndarray, size: int) -> None:
        super().__init__()

        lut_np = np.asarray(lut_data, dtype=np.float32)
        expected = size**3 * 3
        if lut_np.size != expected:
            raise ValueError(
                f"lut_data has {lut_np.size} elements; expected {expected} "
                f"(size={size})."
            )

        self.size = size

        # The CUDA kernel expects lut shaped as (size, size, size, 3) where
        # index order is [r][g][b] (R-outer, B-inner — opposite to OCIO flat
        # order which is B-outer, R-inner).  Reshape accordingly.
        # OCIO flat: b*size*size + g*size + r → (B, G, R, C)
        lut_bgrc = lut_np.reshape(size, size, size, 3)  # (B, G, R, C)
        # Reorder to (R, G, B, C) for the CUDA kernel.
        lut_rgbc = lut_bgrc.transpose(2, 1, 0, 3)  # (R, G, B, C)
        lut_tensor = torch.from_numpy(np.ascontiguousarray(lut_rgbc))

        self.register_buffer("lut", lut_tensor)  # (size, size, size, 3)

        # Build fallback (always, so state_dict is self-contained).
        from .lut3d import Lut3DTensorOp  # noqa: PLC0415

        self._fallback = Lut3DTensorOp(lut_data, size, interpolation="linear")

        if _cuda_ext is None:
            warnings.warn(
                "Lut3DTensorOpCUDA: CUDA kernel unavailable, using trilinear "
                "fallback for all inputs.",
                stacklevel=2,
            )

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the 3-D LUT using tetrahedral interpolation.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(B, 3, H, W)``.
        """
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                f"Expected NCHW input with C=3, got shape {tuple(x.shape)}"
            )

        if _cuda_ext is not None and x.is_cuda:
            lut = self.lut.to(x.device)
            return _Lut3DTetrahedralFunction.apply(x, lut)

        # CPU path or no CUDA kernel → trilinear fallback.
        return self._fallback(x)

    def extra_repr(self) -> str:
        cuda_ok = _cuda_ext is not None
        return f"size={self.size}, cuda_kernel={cuda_ok}"
