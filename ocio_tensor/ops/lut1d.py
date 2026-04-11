"""
ocio_tensor.ops.lut1d — Differentiable 1-D LUT with linear interpolation.

Supports:
- Standard LUTs (arbitrary N entries, shared or per-channel).
- Half-domain LUTs (65 536 entries addressed by float16 bit patterns).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

__all__ = ["Lut1DTensorOp"]

log = logging.getLogger(__name__)


class Lut1DTensorOp(nn.Module):
    """Per-channel 1-D LUT with linear interpolation.

    The LUT is applied channel-wise to an NCHW tensor (C=3).  Interpolation
    is linear (lerp) between adjacent table entries.

    Parameters
    ----------
    lut_data:
        Array of shape ``(N,)`` (broadcast to all channels) or ``(N, 3)``
        (one column per RGB channel).  Values are output colour values at
        uniformly-spaced input positions spanning ``[input_min, input_max]``.
    input_min:
        Lower bound of the input domain (maps to LUT index 0).
    input_max:
        Upper bound of the input domain (maps to LUT index N-1).
    half_domain:
        When ``True`` the LUT must have exactly 65 536 entries.  Input values
        are reinterpreted as float16 bit patterns (uint16 integers) and used
        as direct LUT indices — no interpolation is performed.
    """

    lut: torch.Tensor
    input_min: torch.Tensor
    input_max: torch.Tensor

    is_invertible = False  # arbitrary LUT mapping has no closed-form inverse

    def __init__(
        self,
        lut_data: np.ndarray,
        input_min: float = 0.0,
        input_max: float = 1.0,
        half_domain: bool = False,
    ) -> None:
        super().__init__()

        lut_np = np.asarray(lut_data, dtype=np.float32)

        if lut_np.ndim == 1:
            # Shared LUT: broadcast to 3 channels by adding a column dim.
            lut_np = lut_np[:, np.newaxis]  # (N, 1)
        elif lut_np.ndim == 2:
            if lut_np.shape[1] not in (1, 3):
                raise ValueError(
                    f"lut_data must have 1 or 3 channels, got shape {lut_np.shape}"
                )
        else:
            raise ValueError(
                f"lut_data must be 1-D or 2-D, got {lut_np.ndim}-D array"
            )

        n_entries = lut_np.shape[0]
        if n_entries < 2:
            raise ValueError("LUT must have at least 2 entries.")

        if half_domain and n_entries != 65536:
            raise ValueError(
                f"half_domain LUT must have exactly 65536 entries, got {n_entries}."
            )

        self.half_domain = half_domain
        self.n_entries = n_entries
        self.n_channels = lut_np.shape[1]  # 1 or 3

        self.register_buffer("lut", torch.from_numpy(lut_np))  # (N, C)
        self.register_buffer(
            "input_min", torch.tensor(input_min, dtype=torch.float32)
        )
        self.register_buffer(
            "input_max", torch.tensor(input_max, dtype=torch.float32)
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_standard(self, x: torch.Tensor) -> torch.Tensor:
        """Linear interpolation through the LUT for a standard (non-half) domain."""
        n = self.n_entries
        # Remap to float index in [0, N-1].
        denom = (self.input_max - self.input_min).clamp(min=1e-10)
        idx_f = (x - self.input_min) / denom * (n - 1)  # (B, C, H, W)

        idx_lo = idx_f.long().clamp(0, n - 2)  # (B, C, H, W)
        idx_hi = (idx_lo + 1).clamp(0, n - 1)  # (B, C, H, W)
        frac = (idx_f - idx_lo.float()).clamp(0.0, 1.0)  # (B, C, H, W)

        # Gather LUT values per channel.
        # self.lut: (N, num_lut_channels)  where num_lut_channels is 1 or 3.
        channels_out = []
        for c in range(3):
            lut_c = self.lut[:, min(c, self.n_channels - 1)]  # (N,)
            lo_c = lut_c[idx_lo[:, c]]   # (B, H, W)
            hi_c = lut_c[idx_hi[:, c]]   # (B, H, W)
            frac_c = frac[:, c]           # (B, H, W)
            out_c = lo_c + frac_c * (hi_c - lo_c)
            channels_out.append(out_c.unsqueeze(1))  # (B, 1, H, W)

        return torch.cat(channels_out, dim=1)  # (B, 3, H, W)

    def _apply_half_domain(self, x: torch.Tensor) -> torch.Tensor:
        """Direct index lookup using float16 bit patterns (no interpolation)."""
        # Cast to float16, then view raw uint16 bit pattern as index.
        x_f16 = x.half()  # float16 (B, 3, H, W)

        # view as uint16 — must be on CPU or handle byte casting.
        # We keep the operation device-agnostic by using .view(torch.int16) then
        # cast to int32 (avoid negative indices from int16 sign bit).
        idx = x_f16.view(torch.int16).to(torch.int32)  # reinterpret bits
        # Unsigned: values 0-65535.  int16 wraps at 32768, so restore unsigned:
        idx = idx & 0xFFFF  # (B, 3, H, W) — zero-extends to int32

        idx = idx.clamp(0, self.n_entries - 1)

        channels_out = []
        for c in range(3):
            lut_c = self.lut[:, min(c, self.n_channels - 1)]  # (N,)
            out_c = lut_c[idx[:, c]]  # (B, H, W)
            channels_out.append(out_c.unsqueeze(1))  # (B, 1, H, W)

        return torch.cat(channels_out, dim=1)  # (B, 3, H, W)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the 1-D LUT to an NCHW tensor with C=3.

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

        if self.half_domain:
            return self._apply_half_domain(x)
        return self._apply_standard(x)

    def extra_repr(self) -> str:
        return (
            f"n_entries={self.n_entries}, "
            f"n_channels={self.n_channels}, "
            f"input_min={self.input_min.item():.4f}, "
            f"input_max={self.input_max.item():.4f}, "
            f"half_domain={self.half_domain}"
        )
