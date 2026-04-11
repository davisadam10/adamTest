"""
ocio_tensor.ops.grading_tone — Differentiable OCIO GradingTone op.

The OCIO ``GradingToneTransform`` provides independent control over the tonal
range of an image split into shadows, midtones, and highlights via smooth
weight functions.  Three working styles are supported:

* ``'log'``    — adjustments expressed in log-luminance space.
* ``'linear'`` — adjustments in linear-light scene space.
* ``'video'``  — adjustments after a video gamma stage.

Each tonal band is shaped by a cubic-spline-like smooth step weight so that
transitions between zones are seamless.  All operations use ``torch.where`` or
smooth approximations that remain differentiable everywhere.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

__all__ = ["GradingToneTensorOp"]

_EPS = 1e-10


def _smooth_step(x: torch.Tensor, edge0: float, edge1: float) -> torch.Tensor:
    """Differentiable GLSL-style smooth step in [0, 1]."""
    t = ((x - edge0) / (edge1 - edge0 + _EPS)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class GradingToneTensorOp(nn.Module):
    """Differentiable GradingTone colour operation.

    Independently adjusts shadows, midtones, and highlights via smooth
    weight functions and per-channel multipliers, then applies a global
    saturation.

    Parameters
    ----------
    style:
        Working colour-space: ``'log'``, ``'linear'``, or ``'video'``.
    params:
        Dictionary of grading parameters.  All keys are optional:

        * ``blacks``       — scalar shadow multiplier (default ``1.0``)
        * ``whites``       — scalar highlight multiplier (default ``1.0``)
        * ``midtones``     — scalar midtone multiplier (default ``1.0``)
        * ``shadows``      — shadow lift scalar (default ``0.0``)
        * ``highlights``   — highlight gain scalar (default ``1.0``)
        * ``saturation``   — global saturation scalar (default ``1.0``)
        * ``luma_weights`` — 3-element array (default BT.709)
        * ``shadow_limit`` — upper edge of shadow region (default ``0.3``)
        * ``highlight_limit`` — lower edge of highlight region (default ``0.7``)
        * ``midtone_centre`` — centre of midtone region (default ``0.5``)
        * ``midtone_width`` — half-width of midtone region (default ``0.3``)

    Examples
    --------
    >>> op = GradingToneTensorOp('log', {'blacks': 0.9, 'whites': 1.1})
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = False  # spline-based tone curves have no closed-form inverse

    def __init__(
        self,
        style: str = "log",
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        _VALID = {"log", "linear", "video"}
        if style not in _VALID:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID)}."
            )
        self.style = style
        p: Dict[str, Any] = params or {}

        self.register_buffer(
            "blacks",
            torch.tensor(float(p.get("blacks", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "whites",
            torch.tensor(float(p.get("whites", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "midtones",
            torch.tensor(float(p.get("midtones", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "shadows_lift",
            torch.tensor(float(p.get("shadows", 0.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "highlights_gain",
            torch.tensor(float(p.get("highlights", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "saturation",
            torch.tensor(float(p.get("saturation", 1.0)), dtype=torch.float32),
        )
        luma_w = np.asarray(
            p.get("luma_weights", [0.2126, 0.7152, 0.0722]), dtype=np.float32
        ).reshape(3)
        self.register_buffer("luma_weights", torch.tensor(luma_w, dtype=torch.float32))

        # Zone boundary scalars stored as plain Python floats (not buffers,
        # since they are hyper-parameters not colour-science data).
        self.shadow_limit = float(p.get("shadow_limit", 0.3))
        self.highlight_limit = float(p.get("highlight_limit", 0.7))
        self.midtone_centre = float(p.get("midtone_centre", 0.5))
        self.midtone_width = float(p.get("midtone_width", 0.3))

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the grading tone transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        blacks: torch.Tensor = self.blacks           # type: ignore[attr-defined]
        whites: torch.Tensor = self.whites           # type: ignore[attr-defined]
        midtones: torch.Tensor = self.midtones       # type: ignore[attr-defined]
        shadows_lift: torch.Tensor = self.shadows_lift  # type: ignore[attr-defined]
        highlights_gain: torch.Tensor = self.highlights_gain  # type: ignore[attr-defined]
        saturation: torch.Tensor = self.saturation   # type: ignore[attr-defined]
        luma_w: torch.Tensor = self.luma_weights     # type: ignore[attr-defined]

        # Compute per-pixel luminance as a proxy for tonal zone weighting.
        luma_4d = (x * luma_w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)  # (B,1,H,W)

        # Shadow weight: 1 near 0, smoothly falling to 0 at shadow_limit
        w_shadow = 1.0 - _smooth_step(luma_4d, 0.0, self.shadow_limit)

        # Highlight weight: 0 below highlight_limit, rising to 1 near 1
        w_highlight = _smooth_step(luma_4d, self.highlight_limit, 1.0)

        # Midtone weight: bell-shaped around midtone_centre
        lo = self.midtone_centre - self.midtone_width
        hi = self.midtone_centre + self.midtone_width
        w_mid_up = _smooth_step(luma_4d, lo, self.midtone_centre)
        w_mid_dn = 1.0 - _smooth_step(luma_4d, self.midtone_centre, hi)
        w_midtone = w_mid_up * w_mid_dn

        # Apply zone adjustments as weighted multipliers and lifts
        # Shadows: darkening / lifting
        x_out = x + w_shadow * (shadows_lift + x * (blacks - 1.0))
        # Highlights: gain
        x_out = x_out + w_highlight * (x_out * (highlights_gain * whites - 1.0))
        # Midtones: multiplicative
        x_out = x_out + w_midtone * (x_out * (midtones - 1.0))

        # Saturation (NHWC for dot product)
        x_hwc = x_out.permute(0, 2, 3, 1)
        luma_hwc = (x_hwc * luma_w).sum(dim=-1, keepdim=True)
        out_hwc = luma_hwc + saturation * (x_hwc - luma_hwc)
        return out_hwc.permute(0, 3, 1, 2)

    def extra_repr(self) -> str:
        return (
            f"style={self.style!r}, "
            f"blacks={self.blacks.item():.4g}, "     # type: ignore[attr-defined]
            f"whites={self.whites.item():.4g}, "     # type: ignore[attr-defined]
            f"midtones={self.midtones.item():.4g}"   # type: ignore[attr-defined]
        )
