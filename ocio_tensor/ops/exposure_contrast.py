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

Parameters are stored as ``nn.Parameter`` (with ``requires_grad=False``) so
that they appear in ``state_dict()`` and can be updated dynamically at runtime
via :meth:`update` without triggering gradient computation.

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

    Dynamic parameters are stored as non-trainable ``nn.Parameter`` tensors so
    they show up in :meth:`state_dict` and can be updated in-place after
    construction via :meth:`update`.

    Parameters
    ----------
    exposure:
        Exposure adjustment in stops (default ``0.0``).
    contrast:
        Contrast multiplier (default ``1.0``).
    gamma:
        Gamma power applied after contrast (default ``1.0``, i.e. no-op).
    pivot:
        Luminance pivot for the contrast operation (default ``0.18``).
    log_exposure_step:
        Step size for one stop in log-encoded data (default ``0.088``,
        approximately log10(2) for ACEScct/ACEScc-like log).
    log_mid_gray:
        Log-encoded value corresponding to mid-grey at 18% (default ``0.435``).
    style:
        Working colour-space: ``'linear'``, ``'log'``, or ``'video'``.

    Examples
    --------
    >>> op = ExposureContrastTensorOp(exposure=1.0, contrast=1.2)
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    >>> op.update(exposure=2.0)          # in-place, no grad recorded
    """

    is_invertible = True

    exposure: nn.Parameter
    contrast: nn.Parameter
    gamma_p: nn.Parameter
    pivot: nn.Parameter
    log_exposure_step: nn.Parameter
    log_mid_gray: nn.Parameter

    def __init__(
        self,
        exposure: float = 0.0,
        contrast: float = 1.0,
        gamma: float = 1.0,
        pivot: float = 0.18,
        log_exposure_step: float = 0.088,
        log_mid_gray: float = 0.435,
        style: str = "linear",
        direction: str = "forward",
    ) -> None:
        super().__init__()

        _VALID = {"linear", "log", "video"}
        if style not in _VALID:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID)}."
            )
        if direction not in {"forward", "inverse"}:
            raise ValueError(f"Unknown direction {direction!r}. Choose 'forward' or 'inverse'.")
        self.style = style
        self._direction = direction

        # Store as non-trainable nn.Parameter so they appear in state_dict
        # and can be updated in-place after construction.
        self.exposure = nn.Parameter(
            torch.tensor(float(exposure), dtype=torch.float32),
            requires_grad=False,
        )
        self.contrast = nn.Parameter(
            torch.tensor(float(contrast), dtype=torch.float32),
            requires_grad=False,
        )
        self.gamma_p = nn.Parameter(
            torch.tensor(float(gamma), dtype=torch.float32),
            requires_grad=False,
        )
        self.pivot = nn.Parameter(
            torch.tensor(float(pivot), dtype=torch.float32),
            requires_grad=False,
        )
        self.log_exposure_step = nn.Parameter(
            torch.tensor(float(log_exposure_step), dtype=torch.float32),
            requires_grad=False,
        )
        self.log_mid_gray = nn.Parameter(
            torch.tensor(float(log_mid_gray), dtype=torch.float32),
            requires_grad=False,
        )

    # ------------------------------------------------------------------
    # Dynamic update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update(
        self,
        exposure: Optional[float] = None,
        contrast: Optional[float] = None,
        gamma: Optional[float] = None,
        pivot: Optional[float] = None,
    ) -> None:
        """Update one or more grading parameters in-place (no gradient).

        Parameters
        ----------
        exposure:
            New exposure value in stops.  ``None`` → no change.
        contrast:
            New contrast multiplier.  ``None`` → no change.
        gamma:
            New gamma exponent.  ``None`` → no change.
        pivot:
            New contrast pivot.  ``None`` → no change.
        """
        if exposure is not None:
            self.exposure.fill_(float(exposure))
        if contrast is not None:
            self.contrast.fill_(float(contrast))
        if gamma is not None:
            self.gamma_p.fill_(float(gamma))
        if pivot is not None:
            self.pivot.fill_(float(pivot))

    # ------------------------------------------------------------------
    # Forward pass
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
        if self._direction == "inverse":
            return self._forward_inverse(x)
        return self._forward_fwd(x)

    def _forward_fwd(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1 — Exposure
        if self.style == "log":
            x1 = x + self.exposure * self.log_exposure_step
        else:
            exp_gain = torch.pow(
                torch.tensor(2.0, dtype=x.dtype, device=x.device),
                self.exposure,
            )
            x1 = x * exp_gain

        # Step 2 — Contrast
        if self.style == "log":
            x2 = self.log_mid_gray + (x1 - self.log_mid_gray) * self.contrast
        else:
            x2 = self.pivot + (x1 - self.pivot) * self.contrast

        # Step 3 — Gamma (symmetric power)
        g = self.gamma_p.clamp(min=_EPS)
        return torch.sign(x2) * torch.pow(torch.abs(x2).clamp(min=0.0), 1.0 / g)

    def _forward_inverse(self, x: torch.Tensor) -> torch.Tensor:
        # Inverse Step 3 — undo gamma (apply gamma, not 1/gamma)
        g = self.gamma_p.clamp(min=_EPS)
        x2 = torch.sign(x) * torch.pow(torch.abs(x).clamp(min=0.0), g)

        # Inverse Step 2 — undo contrast
        c = self.contrast.clamp(min=_EPS)
        if self.style == "log":
            x1 = self.log_mid_gray + (x2 - self.log_mid_gray) / c
        else:
            x1 = self.pivot + (x2 - self.pivot) / c

        # Inverse Step 1 — undo exposure
        if self.style == "log":
            return x1 - self.exposure * self.log_exposure_step
        else:
            exp_gain = torch.pow(
                torch.tensor(2.0, dtype=x.dtype, device=x.device),
                self.exposure,
            )
            return x1 / exp_gain.clamp(min=_EPS)

    def inverse(self) -> "ExposureContrastTensorOp":
        """Return a new ExposureContrastTensorOp that reverses this transform."""
        return ExposureContrastTensorOp(
            exposure=self.exposure.item(),          # type: ignore[attr-defined]
            contrast=self.contrast.item(),          # type: ignore[attr-defined]
            gamma=self.gamma_p.item(),              # type: ignore[attr-defined]
            pivot=self.pivot.item(),                # type: ignore[attr-defined]
            log_exposure_step=self.log_exposure_step.item(),  # type: ignore[attr-defined]
            log_mid_gray=self.log_mid_gray.item(),  # type: ignore[attr-defined]
            style=self.style,
            direction="inverse" if self._direction == "forward" else "forward",
        )

    def extra_repr(self) -> str:
        inv = f", direction={self._direction!r}" if self._direction != "forward" else ""
        return (
            f"style={self.style!r}, "
            f"exposure={self.exposure.item():.4g}, "  # type: ignore[attr-defined]
            f"contrast={self.contrast.item():.4g}, "  # type: ignore[attr-defined]
            f"gamma={self.gamma_p.item():.4g}, "      # type: ignore[attr-defined]
            f"pivot={self.pivot.item():.4g}"           # type: ignore[attr-defined]
            f"{inv}"
        )
