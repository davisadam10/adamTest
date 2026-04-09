"""
ocio_tensor.ops.grading_tone — Differentiable OCIO GradingToneTransform.

The ``GradingTone`` op applies tonal (shadow/midtone/highlight) adjustments
with S-curve-like tone mapping.  Each tonal region is defined by a
``GradingRGBMSW`` object: ``red``, ``green``, ``blue``, ``master``,
``start``, and ``width`` parameters that control the region.

This implementation approximates the OCIO tone curve using smooth sigmoid-
based blending, which is fully differentiable.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["GradingToneTensorOp"]


def _parse_rgbmsw(val, default_rgb, default_m, default_s, default_w):
    """Parse a GradingRGBMSW-compatible object or plain values."""
    if val is None:
        return default_rgb, default_m, default_s, default_w
    if hasattr(val, "red"):
        rgb = [float(val.red), float(val.green), float(val.blue)]
        m = float(val.master)
        s = float(getattr(val, "start", default_s))
        w = float(getattr(val, "width", default_w))
        return rgb, m, s, w
    return default_rgb, default_m, default_s, default_w


def _smooth_region_weight(x: torch.Tensor, start: float, width: float) -> torch.Tensor:
    """Smooth region weight using a differentiable bell-curve."""
    if width < 1e-10:
        return torch.zeros_like(x)
    center = start + width * 0.5
    half_w = width * 0.5
    # Smooth bump: (1 - ((x - center)/half_w)^2)^2 clamped to [0, 1]
    t = ((x - center) / (half_w + 1e-10)).clamp(-1.0, 1.0)
    return (1.0 - t * t).clamp(0.0, 1.0) ** 2


class GradingToneTensorOp(nn.Module):
    """Differentiable OCIO ``GradingTone`` tonal grade.

    Parameters
    ----------
    style:
        One of ``'log'``, ``'lin'``, ``'video'``.
    blacks:
        Shadow region adjustment (``GradingRGBMSW`` or ``None``).
    shadows:
        Low-tone region adjustment.
    midtones:
        Mid-tone region adjustment.
    highlights:
        High-tone region adjustment.
    whites:
        Highlight-top region adjustment.
    s_contrast:
        Global S-contrast amount (scalar, 0 = no change).
    direction:
        ``'forward'`` or ``'inverse'``.

    Examples
    --------
    >>> op = GradingToneTensorOp('log')
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    def __init__(
        self,
        style: str = "log",
        blacks=None,
        shadows=None,
        midtones=None,
        highlights=None,
        whites=None,
        s_contrast: float = 0.0,
        direction: str = "forward",
    ) -> None:
        super().__init__()

        self.style = style
        self.inverse = direction == "inverse"

        # Parse each tonal region
        blk_rgb, blk_m, blk_s, blk_w = _parse_rgbmsw(blacks, [0., 0., 0.], 0.0, 0.0, 0.4)
        shd_rgb, shd_m, shd_s, shd_w = _parse_rgbmsw(shadows, [0., 0., 0.], 0.0, 0.0, 0.5)
        mid_rgb, mid_m, mid_s, mid_w = _parse_rgbmsw(midtones, [0., 0., 0.], 0.0, 0.3, 0.4)
        hlt_rgb, hlt_m, hlt_s, hlt_w = _parse_rgbmsw(highlights, [0., 0., 0.], 0.0, 0.5, 0.5)
        wht_rgb, wht_m, wht_s, wht_w = _parse_rgbmsw(whites, [0., 0., 0.], 0.0, 0.6, 0.4)

        def _effective(rgb, master):
            return [rgb[i] + master for i in range(3)]

        blk = _effective(blk_rgb, blk_m)
        shd = _effective(shd_rgb, shd_m)
        mid = _effective(mid_rgb, mid_m)
        hlt = _effective(hlt_rgb, hlt_m)
        wht = _effective(wht_rgb, wht_m)

        self.register_buffer("blacks", torch.tensor(blk, dtype=torch.float32))
        self.register_buffer("shadows", torch.tensor(shd, dtype=torch.float32))
        self.register_buffer("midtones", torch.tensor(mid, dtype=torch.float32))
        self.register_buffer("highlights", torch.tensor(hlt, dtype=torch.float32))
        self.register_buffer("whites", torch.tensor(wht, dtype=torch.float32))
        self.register_buffer("s_contrast", torch.tensor(float(s_contrast), dtype=torch.float32))

        # Region parameters (scalars)
        self.blk_s, self.blk_w = blk_s, blk_w
        self.shd_s, self.shd_w = shd_s, shd_w
        self.mid_s, self.mid_w = mid_s, mid_w
        self.hlt_s, self.hlt_w = hlt_s, hlt_w
        self.wht_s, self.wht_w = wht_s, wht_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the tonal grade.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(B, 3, H, W)``.
        """
        # Compute luminance for region weighting
        luma = 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]

        blk: torch.Tensor = self.blacks.view(1, 3, 1, 1)       # type: ignore[attr-defined]
        shd: torch.Tensor = self.shadows.view(1, 3, 1, 1)      # type: ignore[attr-defined]
        mid: torch.Tensor = self.midtones.view(1, 3, 1, 1)     # type: ignore[attr-defined]
        hlt: torch.Tensor = self.highlights.view(1, 3, 1, 1)   # type: ignore[attr-defined]
        wht: torch.Tensor = self.whites.view(1, 3, 1, 1)       # type: ignore[attr-defined]
        sc: torch.Tensor = self.s_contrast                     # type: ignore[attr-defined]

        # Compute region weights from luminance
        w_blk = _smooth_region_weight(luma, self.blk_s, self.blk_w)
        w_shd = _smooth_region_weight(luma, self.shd_s, self.shd_w)
        w_mid = _smooth_region_weight(luma, self.mid_s, self.mid_w)
        w_hlt = _smooth_region_weight(luma, self.hlt_s, self.hlt_w)
        w_wht = _smooth_region_weight(luma, self.wht_s, self.wht_w)

        # Apply tonal adjustments weighted by region
        delta = (
            w_blk * blk
            + w_shd * shd
            + w_mid * mid
            + w_hlt * hlt
            + w_wht * wht
        )

        out = x + delta

        # S-contrast: sigmoid-based contrast boost around midpoint
        if sc.abs().item() > 1e-6:
            mid_pt = 0.5
            t = torch.sigmoid(sc * (out - mid_pt) * 4.0)
            # Blend toward S-curve
            s_weight = sc.abs().clamp(0.0, 1.0)
            out = (1.0 - s_weight) * out + s_weight * t

        if self.inverse:
            # Approximate inverse by negating deltas
            out = x - delta

        return out

    def extra_repr(self) -> str:
        return f"style={self.style!r}, inverse={self.inverse}"
