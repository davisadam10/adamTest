"""
ocio_tensor.ops.log — Differentiable log-affine colour transforms.

Implements the OCIO ``LogCameraTransform`` / ``LogAffineTransform`` forward
(lin→log) and inverse (log→lin) directions as ``nn.Module`` classes.

Per-channel formula (forward, lin→log)::

    out[c] = log_slope[c] * log_b(lin_slope[c] * x[c] + lin_offset[c]) + log_offset[c]

where ``log_b`` denotes logarithm in the given base.

The argument to the logarithm is clamped to a small positive floor
(``1e-10``) to avoid ``-inf`` / ``nan`` in the gradient.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
import torch
import torch.nn as nn


class LogTensorOp(nn.Module):
    """Differentiable lin→log colour transform (log-affine).

    Computes per-channel::

        out[c] = log_slope[c] * log(lin_slope[c] * x[c] + lin_offset[c], base)
                 + log_offset[c]

    Parameters
    ----------
    log_slope:
        3-element array.  Multiplicative coefficient applied *after* the log.
    log_offset:
        3-element array.  Additive offset applied *after* the log.
    lin_slope:
        3-element array.  Multiplicative coefficient applied *before* the log.
    lin_offset:
        3-element array.  Additive offset applied *before* the log.
    base:
        Logarithm base (default ``2.0``).

    Examples
    --------
    >>> op = LogTensorOp([1,1,1], [0,0,0], [1,1,1], [0,0,0], base=2.0)
    >>> x = torch.tensor([[[[0.18]]]])  # (1,1,1,1) – single pixel, single channel demo
    """

    is_invertible = True

    def __init__(
        self,
        log_slope: Union[list, np.ndarray],
        log_offset: Union[list, np.ndarray],
        lin_slope: Union[list, np.ndarray],
        lin_offset: Union[list, np.ndarray],
        base: float = 2.0,
    ) -> None:
        super().__init__()

        self.register_buffer(
            "log_slope", torch.tensor(np.asarray(log_slope, dtype=np.float32))
        )
        self.register_buffer(
            "log_offset", torch.tensor(np.asarray(log_offset, dtype=np.float32))
        )
        self.register_buffer(
            "lin_slope", torch.tensor(np.asarray(lin_slope, dtype=np.float32))
        )
        self.register_buffer(
            "lin_offset", torch.tensor(np.asarray(lin_offset, dtype=np.float32))
        )
        self.register_buffer(
            "log_base", torch.tensor(float(base), dtype=torch.float32)
        )
        # Pre-compute 1 / ln(base) for the change-of-base formula
        self._ln_base_inv: float = 1.0 / math.log(base)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the lin→log transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        # Broadcast per-channel params over spatial dims: (C,) → (1, C, 1, 1)
        ls = self.lin_slope.view(1, -1, 1, 1)   # type: ignore[attr-defined]
        lo = self.lin_offset.view(1, -1, 1, 1)  # type: ignore[attr-defined]
        gs = self.log_slope.view(1, -1, 1, 1)   # type: ignore[attr-defined]
        go = self.log_offset.view(1, -1, 1, 1)  # type: ignore[attr-defined]

        arg = ls * x + lo
        # Clamp before log to match OCIO's behaviour: negative/zero inputs are
        # clamped to the smallest positive float (FLT_MIN ≈ 1.175e-38 for fp32,
        # DBL_MIN ≈ 2.225e-308 for fp64).  Using dtype-aware tiny keeps fp64
        # gradcheck working while matching OCIO's CPU output for negative pixels.
        #
        # Training note: the gradient at this clamp floor is 1/tiny ≈ 8.5e37
        # (fp32).  If images with sub-zero pixel values enter this op during
        # backprop, gradients will overflow.  Use upstream gradient clipping
        # (torch.nn.utils.clip_grad_norm_) when training with unclamped HDR data.
        arg = torch.clamp(arg, min=torch.finfo(x.dtype).tiny)

        # log_b(arg) = ln(arg) / ln(base)
        log_val = torch.log(arg) * self._ln_base_inv

        return gs * log_val + go

    def inverse(self) -> "AntiLogTensorOp":
        """Return a new AntiLogTensorOp that is the mathematical inverse."""
        return AntiLogTensorOp(
            self.log_slope.tolist(),
            self.log_offset.tolist(),
            self.lin_slope.tolist(),
            self.lin_offset.tolist(),
            base=self.log_base.item(),
        )

    def extra_repr(self) -> str:
        return f"base={self.log_base.item():.4g}"


class AntiLogTensorOp(nn.Module):
    """Differentiable log→lin colour transform (inverse log-affine).

    The inverse of :class:`LogTensorOp`.  Algebraically rearranged::

        out[c] = (base^((x[c] - log_offset[c]) / log_slope[c]) - lin_offset[c])
                 / lin_slope[c]

    Parameters
    ----------
    log_slope:
        3-element array (same meaning as in :class:`LogTensorOp`).
    log_offset:
        3-element array.
    lin_slope:
        3-element array.
    lin_offset:
        3-element array.
    base:
        Logarithm base (default ``2.0``).
    """

    is_invertible = True

    def __init__(
        self,
        log_slope: Union[list, np.ndarray],
        log_offset: Union[list, np.ndarray],
        lin_slope: Union[list, np.ndarray],
        lin_offset: Union[list, np.ndarray],
        base: float = 2.0,
    ) -> None:
        super().__init__()

        self.register_buffer(
            "log_slope", torch.tensor(np.asarray(log_slope, dtype=np.float32))
        )
        self.register_buffer(
            "log_offset", torch.tensor(np.asarray(log_offset, dtype=np.float32))
        )
        self.register_buffer(
            "lin_slope", torch.tensor(np.asarray(lin_slope, dtype=np.float32))
        )
        self.register_buffer(
            "lin_offset", torch.tensor(np.asarray(lin_offset, dtype=np.float32))
        )
        self.register_buffer(
            "log_base", torch.tensor(float(base), dtype=torch.float32)
        )
        self._ln_base: float = math.log(base)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the log→lin transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        ls = self.lin_slope.view(1, -1, 1, 1)   # type: ignore[attr-defined]
        lo = self.lin_offset.view(1, -1, 1, 1)  # type: ignore[attr-defined]
        gs = self.log_slope.view(1, -1, 1, 1)   # type: ignore[attr-defined]
        go = self.log_offset.view(1, -1, 1, 1)  # type: ignore[attr-defined]

        # exponent = (x - log_offset) / log_slope
        exponent = (x - go) / gs
        # base^exponent = exp(exponent * ln(base))
        powered = torch.exp(exponent * self._ln_base)

        return (powered - lo) / ls

    def inverse(self) -> "LogTensorOp":
        """Return a new LogTensorOp that is the mathematical inverse."""
        return LogTensorOp(
            self.log_slope.tolist(),
            self.log_offset.tolist(),
            self.lin_slope.tolist(),
            self.lin_offset.tolist(),
            base=self.log_base.item(),
        )

    def extra_repr(self) -> str:
        return f"base={self.log_base.item():.4g}"
