"""
ocio_tensor.ops.exposure_contrast — Differentiable OCIO ExposureContrast op.

Implements the OCIO ``ExposureContrastTransform`` as an ``nn.Module``.  The op
applies exposure (in stops), contrast (centred on a configurable pivot), and
gamma adjustments in one of three working colour spaces.

The three styles differ in where the stop-based exposure is applied:

* ``'linear'`` — exposure is a simple linear multiplier ``2^exposure``.
* ``'log'`` — exposure is added in log space (equivalent to a linear
  multiplier in scene-linear).
* ``'video'`` — exposure applied after a video gamma stage (implemented as
  linear multiplication on the input values).

All operations are composed from differentiable elementwise PyTorch ops so
that gradients flow through a full forward pass.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

__all__ = ["ExposureContrastTensorOp"]

_EPS = 1e-10


class ExposureContrastTensorOp(nn.Module):
    """Differentiable Exposure+Contrast colour operation.

    Applies the transform::

        # 1. Exposure  (stops → linear gain)
        x' = x * 2^exposure

        # 2. Contrast  (centred on pivot)
        x'' = pivot * (x' / pivot)^contrast      # log style
        # or
        x'' = pivot + (x' - pivot) * contrast    # linear style

        # 3. Gamma
        x_out = sign(x'') * |x''|^(1/gamma)      # symmetric power

    Parameters
    ----------
    style:
        Working colour-space: ``'linear'``, ``'log'``, or ``'video'``.
    exposure:
        Exposure adjustment in stops (default ``0.0``).
    contrast:
        Contrast multiplier (default ``1.0``).
    gamma:
        Gamma power applied after contrast (default ``1.0``, i.e. no-op).
    pivot:
        Luminance pivot for the contrast operation (default ``0.18``).

    Examples
    --------
    >>> op = ExposureContrastTensorOp('linear', exposure=1.0, contrast=1.2)
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    def __init__(
        self,
        style: str = "linear",
        exposure: float = 0.0,
        contrast: float = 1.0,
        gamma: float = 1.0,
        pivot: float = 0.18,
    ) -> None:
        super().__init__()

        _VALID = {"linear", "log", "video"}
        if style not in _VALID:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID)}."
            )
        self.style = style

        self.register_buffer(
            "exposure", torch.tensor(float(exposure), dtype=torch.float32)
        )
        self.register_buffer(
            "contrast", torch.tensor(float(contrast), dtype=torch.float32)
        )
        self.register_buffer(
            "gamma_p", torch.tensor(float(gamma), dtype=torch.float32)
        )
        self.register_buffer(
            "pivot", torch.tensor(float(pivot), dtype=torch.float32)
        )

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the exposure+contrast transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        exposure: torch.Tensor = self.exposure  # type: ignore[attr-defined]
        contrast: torch.Tensor = self.contrast  # type: ignore[attr-defined]
        gamma_p: torch.Tensor = self.gamma_p   # type: ignore[attr-defined]
        pivot: torch.Tensor = self.pivot       # type: ignore[attr-defined]

        # --------------------------------------------------
        # Step 1 — Exposure (in all styles: simple linear gain)
        # 2^exposure is the standard stop-based gain.
        exp_gain = torch.pow(
            torch.tensor(2.0, dtype=x.dtype, device=x.device), exposure
        )
        x1 = x * exp_gain

        # --------------------------------------------------
        # Step 2 — Contrast
        if self.style == "log":
            # Log-style contrast: multiplicative in log space
            # pivot * (x / pivot)^contrast = exp(contrast * log(x/pivot)) * pivot
            x_norm = (x1 / pivot.clamp(min=_EPS)).clamp(min=_EPS)
            x2 = pivot * torch.pow(x_norm, contrast)
        else:
            # Linear / video style: affine contrast around pivot
            x2 = pivot + (x1 - pivot) * contrast

        # --------------------------------------------------
        # Step 3 — Gamma (symmetric, handles negatives)
        g = gamma_p.clamp(min=_EPS)
        x3 = torch.sign(x2) * torch.pow(torch.abs(x2).clamp(min=0.0), 1.0 / g)

        return x3

    def extra_repr(self) -> str:
        return (
            f"style={self.style!r}, "
            f"exposure={self.exposure.item():.4g}, "  # type: ignore[attr-defined]
            f"contrast={self.contrast.item():.4g}, "  # type: ignore[attr-defined]
            f"gamma={self.gamma_p.item():.4g}, "      # type: ignore[attr-defined]
            f"pivot={self.pivot.item():.4g}"           # type: ignore[attr-defined]
        )
