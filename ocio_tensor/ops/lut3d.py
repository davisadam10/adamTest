"""
ocio_tensor.ops.lut3d — Differentiable 3-D LUT via trilinear interpolation.

The primary class is :class:`Lut3DTensorOp`, which uses
``torch.nn.functional.grid_sample`` for GPU-friendly trilinear interpolation.

When tetrahedral interpolation is required, see :class:`Lut3DTensorOpCUDA` in
``lut3d_cuda.py``, which is re-exported from this module for convenience.

OCIO LUT axis ordering
----------------------
OCIO 3-D LUTs store samples in B-G-R fast-to-slow order (R is the *fastest*
varying index):

    flat_index = b * size*size + g * size + r

``grid_sample`` maps grid coordinates ``(x, y, z)`` → ``(W-dim, H-dim, D-dim)``
of the 5-D volume ``(N, C, D, H, W)``.  To get correct R-G-B → output mapping
we store the LUT volume as ``(1, 3, size, size, size)`` shaped as
``(N, C, D=R, H=G, W=B)`` (the innermost/fastest OCIO axis R becomes the
D-dimension, G becomes H, B becomes W).  The grid we build for each pixel is
``[2*b - 1, 2*g - 1, 2*r - 1]`` (x=b→W, y=g→H, z=r→D), so the axes align.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Lut3DTensorOp", "Lut3DTensorOpCUDA"]

log = logging.getLogger(__name__)


class Lut3DTensorOp(nn.Module):
    """Differentiable 3-D LUT using trilinear interpolation.

    Internally uses ``torch.nn.functional.grid_sample`` for efficient GPU
    execution.

    Parameters
    ----------
    lut_data:
        Flat float array of length ``size**3 * 3``.  Values follow OCIO's
        B-outer, G-middle, R-inner ordering:
        ``data[b*size*size*3 + g*size*3 + r*3 + channel]``.
    size:
        Number of grid points along each axis (the LUT is cubic).
    interpolation:
        ``'linear'`` — trilinear via ``grid_sample`` (default).
        ``'tetrahedral'`` — delegates to :class:`Lut3DTensorOpCUDA`.
    """

    lut_volume: torch.Tensor

    is_invertible = False  # arbitrary 3D LUT mapping has no closed-form inverse

    def __init__(
        self,
        lut_data: np.ndarray,
        size: int,
        interpolation: Literal["linear", "tetrahedral"] = "linear",
    ) -> None:
        super().__init__()

        if interpolation not in ("linear", "tetrahedral"):
            raise ValueError(
                f"interpolation must be 'linear' or 'tetrahedral', got {interpolation!r}"
            )
        if interpolation == "tetrahedral":
            raise ValueError(
                "Use Lut3DTensorOpCUDA for tetrahedral interpolation."
            )

        lut_np = np.asarray(lut_data, dtype=np.float32)
        expected = size**3 * 3
        if lut_np.size != expected:
            raise ValueError(
                f"lut_data has {lut_np.size} elements; expected {expected} "
                f"(size={size})."
            )

        # Reshape from flat OCIO ordering to (size, size, size, 3).
        # OCIO flat layout: index = b*size*size + g*size + r  → (B, G, R, C)
        lut_bgrc = lut_np.reshape(size, size, size, 3)  # (B, G, R, C)

        # We need (1, C, D, H, W) = (1, C, R, G, B) for grid_sample so that
        # querying with grid (x=b_norm, y=g_norm, z=r_norm) retrieves the
        # correct sample.  Transpose (B, G, R, C) → (C, R, G, B):
        lut_crgb = lut_bgrc.transpose(3, 2, 1, 0)  # (C, R, G, B)
        lut_volume = lut_crgb[np.newaxis]            # (1, C, R, G, B)

        self.size = size
        self.interpolation = interpolation

        self.register_buffer(
            "lut_volume", torch.from_numpy(np.ascontiguousarray(lut_volume))
        )

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the 3-D LUT via trilinear interpolation.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, 3, H, W)`` in the range ``[0, 1]``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(B, 3, H, W)``.
        """
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                f"Expected NCHW input with C=3, got shape {tuple(x.shape)}"
            )

        batch, _, h, w = x.shape

        # Clamp input to [0, 1].
        x = x.clamp(0.0, 1.0)

        r = x[:, 0]  # (B, H, W)
        g = x[:, 1]  # (B, H, W)
        b = x[:, 2]  # (B, H, W)

        # Remap [0, 1] → [-1, 1] for grid_sample.
        # Grid shape for 3-D grid_sample: (B, D_out, H_out, W_out, 3)
        # Here D_out=1 (we add a depth dim of 1 and squeeze it later).
        # grid[..., 0] = x-coord → W-dim of volume (our B-dim / slowest OCIO axis)
        # grid[..., 1] = y-coord → H-dim of volume (our G-dim)
        # grid[..., 2] = z-coord → D-dim of volume (our R-dim / fastest OCIO axis)
        grid_x = (2.0 * b - 1.0).unsqueeze(-1)  # (B, H, W, 1)
        grid_y = (2.0 * g - 1.0).unsqueeze(-1)  # (B, H, W, 1)
        grid_z = (2.0 * r - 1.0).unsqueeze(-1)  # (B, H, W, 1)

        # Stack into (B, H, W, 1, 3).
        grid = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # (B, H, W, 1, 3)
        # grid_sample expects (B, D_out, H_out, W_out, 3):
        grid = grid.permute(0, 3, 1, 2, 4)  # (B, 1, H, W, 3)

        # lut_volume: (1, 3, R, G, B) — broadcast over the batch dimension.
        vol = self.lut_volume.expand(batch, -1, -1, -1, -1)  # (B, 3, R, G, B)

        # grid_sample output: (B, 3, 1, H, W)
        out = F.grid_sample(
            vol,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        # Squeeze the extra D=1 dimension.
        out = out.squeeze(2)  # (B, 3, H, W)
        return out

    def extra_repr(self) -> str:
        return f"size={self.size}, interpolation={self.interpolation!r}"


# ---------------------------------------------------------------------------
# Deferred import — avoids circular dependency and keeps the CUDA extension
# optional.  Lut3DTensorOpCUDA is defined in lut3d_cuda.py and re-exported
# here so callers can do ``from ocio_tensor.ops.lut3d import Lut3DTensorOpCUDA``.
# ---------------------------------------------------------------------------
def __getattr__(name: str):  # module-level __getattr__ (PEP 562)
    if name == "Lut3DTensorOpCUDA":
        from .lut3d_cuda import Lut3DTensorOpCUDA as _cls  # noqa: PLC0415
        return _cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
