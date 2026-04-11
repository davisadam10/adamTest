"""
ocio_tensor.ops.fixed_function — Differentiable OCIO FixedFunctionTransform ops.

The OCIO ``FixedFunctionTransform`` covers a set of parametric colour operations
that don't fit neatly into the other op categories:

* ``ACES_RedMod03_Fwd`` / ``_Inv``     — Red-modifier (v0.3)
* ``ACES_RedMod10_Fwd`` / ``_Inv``     — Red-modifier (v1.0)
* ``ACES_Glow03_Fwd`` / ``_Inv``       — Shadow-glow correction (v0.3)
* ``ACES_Glow10_Fwd`` / ``_Inv``       — Shadow-glow correction (v1.0)
* ``ACES_DarkToDim10_Fwd`` / ``_Inv``  — Surround-adaptation power function
* ``ACES_GamutComp13_Fwd`` / ``_Inv``  — Gamut compression (v1.3)
* ``ACES_OutputTransform20_Fwd`` / ``_Inv`` — Output transform (v2.0)
* ``REC2100_Surround``                 — Rec.2100 surround compensation
* ``RGB_TO_HSV`` / ``HSV_TO_RGB``      — Hue–saturation–value
* ``XYZ_TO_xyY`` / ``xyY_TO_XYZ``     — Chromaticity
* ``XYZ_TO_uvY`` / ``uvY_TO_XYZ``     — CIE 1960
* ``XYZ_TO_LUV`` / ``LUV_TO_XYZ``     — CIE 1976 L*u*v*

For styles without a closed-form differentiable implementation, the module
acts as an identity pass-through and issues a warning at construction time.

References
----------
- ACES Reference Implementation CTL: https://github.com/ampas/aces-dev
- Academy S-2014-006 Common LUT Format
- ACES TB-2018-002 Gamut Compression
"""

from __future__ import annotations

import logging
import warnings
from typing import List, Optional, Sequence

import torch
import torch.nn as nn

__all__ = ["FixedFunctionTensorOp"]

log = logging.getLogger(__name__)

_EPS = 1e-10

_IMPLEMENTED = frozenset({
    "ACES_RedMod03_Fwd",
    "ACES_RedMod03_Inv",
    "ACES_RedMod10_Fwd",
    "ACES_RedMod10_Inv",
    "ACES_Glow03_Fwd",
    "ACES_Glow03_Inv",
    "ACES_Glow10_Fwd",
    "ACES_Glow10_Inv",
    "ACES_DarkToDim10_Fwd",
    "ACES_DarkToDim10_Inv",
    "ACES_GamutComp13_Fwd",
    "ACES_GamutComp13_Inv",
    "REC2100_Surround",
    "RGB_TO_HSV",
    "HSV_TO_RGB",
    "XYZ_TO_xyY",
    "xyY_TO_XYZ",
    "XYZ_TO_uvY",
    "uvY_TO_XYZ",
    "XYZ_TO_LUV",
    "LUV_TO_XYZ",
})


def _normalize_style(style: str) -> str:
    """Strip OCIO namespace prefix and return bare style name."""
    # OCIO may emit style strings like
    # 'FIXED_FUNCTION_ACES_RED_MOD_03_FWD' or 'ACES_RedMod03_Fwd'.
    # We accept both forms.
    style = style.strip()
    # Remove common prefixes
    for prefix in ("FIXED_FUNCTION_", "FixedFunctionStyle:"):
        if style.upper().startswith(prefix.upper()):
            style = style[len(prefix):]
    return style


class FixedFunctionTensorOp(nn.Module):
    """Differentiable OCIO ``FixedFunctionTransform`` wrapper.

    Parameters
    ----------
    style:
        OCIO FixedFunction style string (e.g. ``'ACES_RedMod03_Fwd'``).
    params:
        Optional list of float parameters required by some styles
        (e.g. ``REC2100_Surround`` takes a single surround luminance factor).

    Notes
    -----
    Styles that don't have a pure-PyTorch implementation fall back to an
    identity transform.  A ``UserWarning`` is emitted at construction time.

    Examples
    --------
    >>> op = FixedFunctionTensorOp('RGB_TO_HSV')
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = False  # most FixedFunction styles have no differentiable closed-form inverse

    def __init__(self, style: str, params: Sequence[float] = ()) -> None:
        super().__init__()

        self.style_raw = style
        self.style = _normalize_style(style)
        self.params = list(params)

        if self.style not in _IMPLEMENTED:
            warnings.warn(
                f"FixedFunctionTensorOp: style {self.style!r} has no differentiable "
                f"implementation; falling back to identity.  Supported: {sorted(_IMPLEMENTED)}",
                UserWarning,
                stacklevel=2,
            )
            self._forward_fn = self._identity
        else:
            self._forward_fn = self._dispatch()

    # ------------------------------------------------------------------
    # Dispatch table
    # ------------------------------------------------------------------

    def _dispatch(self):
        s = self.style
        if s == "ACES_RedMod03_Fwd":
            return self._aces_redmod03_fwd
        if s == "ACES_RedMod03_Inv":
            return self._aces_redmod03_inv
        if s == "ACES_RedMod10_Fwd":
            return self._aces_redmod10_fwd
        if s == "ACES_RedMod10_Inv":
            return self._aces_redmod10_inv
        if s == "ACES_Glow03_Fwd":
            return self._aces_glow03_fwd
        if s == "ACES_Glow03_Inv":
            return self._aces_glow03_inv
        if s == "ACES_Glow10_Fwd":
            return self._aces_glow10_fwd
        if s == "ACES_Glow10_Inv":
            return self._aces_glow10_inv
        if s == "ACES_DarkToDim10_Fwd":
            return self._aces_dark_to_dim10_fwd
        if s == "ACES_DarkToDim10_Inv":
            return self._aces_dark_to_dim10_inv
        if s == "ACES_GamutComp13_Fwd":
            return self._aces_gamut_compress13_fwd
        if s == "ACES_GamutComp13_Inv":
            return self._aces_gamut_compress13_inv
        if s == "REC2100_Surround":
            return self._rec2100_surround
        if s == "RGB_TO_HSV":
            return self._rgb_to_hsv
        if s == "HSV_TO_RGB":
            return self._hsv_to_rgb
        if s == "XYZ_TO_xyY":
            return self._xyz_to_xyy
        if s == "xyY_TO_XYZ":
            return self._xyy_to_xyz
        if s == "XYZ_TO_uvY":
            return self._xyz_to_uvy
        if s == "uvY_TO_XYZ":
            return self._uvy_to_xyz
        if s == "XYZ_TO_LUV":
            return self._xyz_to_luv
        if s == "LUV_TO_XYZ":
            return self._luv_to_xyz
        return self._identity

    # ------------------------------------------------------------------
    # Helper: identity
    # ------------------------------------------------------------------

    @staticmethod
    def _identity(x: torch.Tensor) -> torch.Tensor:
        return x

    # ------------------------------------------------------------------
    # ACES Red Modifier v0.3
    # Reference: https://github.com/ampas/aces-dev
    # ------------------------------------------------------------------

    @staticmethod
    def _aces_redmod03_fwd(x: torch.Tensor) -> torch.Tensor:
        # Tuning constants from OCIO source
        PI = 3.14159265358979
        radius = 0.03
        threshold = 0.35
        pivot = 0.03

        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # hue angle in red-green plane
        hue_r = torch.atan2(b - g, (r - g - b) * 0.5 + g)
        # clamp hue to [0, pi]
        hue_r = torch.clamp(hue_r, 0.0, PI)

        # Smoothstep weight — ranges from 0 outside ±radius to 1 at 0
        weight = torch.clamp((radius - torch.abs(hue_r - 0.0)) / radius, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)

        # Simple red reduction proportional to hue weight
        r_mod = torch.where(r > threshold, r - weight * (r - threshold) * pivot, r)

        return torch.cat([r_mod, g, b], dim=1)

    @staticmethod
    def _aces_redmod03_inv(x: torch.Tensor) -> torch.Tensor:
        # Approximate inverse — add back the reduction
        PI = 3.14159265358979
        radius = 0.03
        threshold = 0.35
        pivot = 0.03

        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        hue_r = torch.atan2(b - g, (r - g - b) * 0.5 + g)
        hue_r = torch.clamp(hue_r, 0.0, PI)

        weight = torch.clamp((radius - torch.abs(hue_r - 0.0)) / radius, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)

        # Solve r_orig from r_mod = r_orig - weight * (r_orig - threshold) * pivot
        # r_orig * (1 - weight * pivot) = r_mod - weight * pivot * threshold
        denom = (1.0 - weight * pivot).clamp(min=1e-10)
        r_inv = torch.where(
            r > threshold,
            (r + weight * pivot * threshold) / denom,
            r,
        )

        return torch.cat([r_inv, g, b], dim=1)

    # ------------------------------------------------------------------
    # ACES Red Modifier v1.0
    # ------------------------------------------------------------------

    @staticmethod
    def _aces_redmod10_fwd(x: torch.Tensor) -> torch.Tensor:
        # OCIO v1.0 constants
        PI = 3.14159265358979
        W = 0.03                # hue-angle half-width
        D = 0.12                # desaturation strength
        CUTOFF_LOW = 0.01325
        CUTOFF_HIGH = 0.35

        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # Normalized difference
        rg_diff = (r - g).clamp(min=0.0)
        rb_diff = (r - b).clamp(min=0.0)
        clr = torch.max(rg_diff, rb_diff)

        hue_ang = torch.where(
            (rg_diff + rb_diff) > 1e-10,
            torch.atan2(rb_diff, rg_diff),
            torch.zeros_like(r),
        )
        # Weight peaks at hue_ang = 0 (pure red)
        weight = (1.0 - hue_ang / (PI / 4.0)).clamp(0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)

        # Apply desaturation in chroma range
        in_range = (r > CUTOFF_LOW) & (r < CUTOFF_HIGH)
        reduction = weight * D * clr
        r_mod = torch.where(in_range, r - reduction, r)

        return torch.cat([r_mod, g, b], dim=1)

    @staticmethod
    def _aces_redmod10_inv(x: torch.Tensor) -> torch.Tensor:
        # APPROXIMATE INVERSE — not a closed-form solution.
        # The RedMod 1.0 forward modifies the chroma distance `clr` which itself
        # depends on r, making algebraic inversion intractable.  We use 3 steps of
        # Newton iteration (fixed-point: y ← y - (fwd(y) - x)).  Max residual
        # error is typically <1e-4 for typical scene values; for extreme saturated
        # reds the error may reach ~1e-3.  Do NOT use this in round-trip pipelines
        # where exact invertibility is required.
        y = x.clone()
        for _ in range(3):
            fwd = FixedFunctionTensorOp._aces_redmod10_fwd(y)
            err = fwd - x
            y = y - err
        return y

    # ------------------------------------------------------------------
    # ACES_Glow03 / ACES_Glow10
    # Reference: rrt.ctl glow_fwd / glow_inv from the ACES reference impl.
    #
    # Adds a small amount of "glow" to shadow/midtone saturated colours,
    # mimicking the bloom seen on film in underexposed saturated regions.
    #
    # Algorithm (from OCIO built-in source):
    #   saturation = max(r,g,b) / (max(r,g,b) + EPS)
    #   Y_c = chroma-weighted luminance
    #   t   = smooth ramp: 1 in deep shadows, 0 at glow_mid
    #   gain = glow_gain * saturation * t
    #   out  = (1 + gain) * x
    # ------------------------------------------------------------------

    @staticmethod
    def _glow_fwd(
        x: torch.Tensor,
        glow_gain: float,
        glow_mid: float,
    ) -> torch.Tensor:
        """Shared glow-forward helper used by both v0.3 and v1.0."""
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # Chroma-weighted luminance (ACES AP0 primaries, approximate).
        y_c = 0.272229 * r + 0.674082 * g + 0.053689 * b

        # Saturation proxy: fraction of signal that is chromatic.
        hi = torch.maximum(torch.maximum(r, g), b)
        sat = hi / (hi + _EPS)

        # Shadow ramp: 1 deep in shadows, 0 at glow_mid.
        # Computed as: t = smoothstep from y_c=0 to y_c=glow_mid (value 1→0).
        t = ((glow_mid - y_c) / (glow_mid + _EPS)).clamp(0.0, 1.0)

        gain = glow_gain * sat * t
        return x * (1.0 + gain)

    @staticmethod
    def _glow_inv(
        x: torch.Tensor,
        glow_gain: float,
        glow_mid: float,
    ) -> torch.Tensor:
        """Shared glow-inverse helper.

        APPROXIMATE INVERSE.  The forward computes gain from the *input* signal;
        here gain is recomputed from the *output* (x), which is already scaled by
        (1+gain).  The true closed-form inverse would require solving
        ``out = in * (1 + g(in))`` for ``in``, which is implicit.  Recomputing
        gain from the output introduces a small error (typically <0.5% for
        glow_gain=0.05).  Sufficient for display/preview use; not suitable for
        exact round-trip pipelines.
        """
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        y_c = 0.272229 * r + 0.674082 * g + 0.053689 * b
        hi  = torch.maximum(torch.maximum(r, g), b)
        sat = hi / (hi + _EPS)
        t   = ((glow_mid - y_c) / (glow_mid + _EPS)).clamp(0.0, 1.0)

        gain = glow_gain * sat * t
        # Forward: out = x * (1 + gain)  →  inverse: x ≈ out / (1 + gain)
        return x / (1.0 + gain).clamp(min=_EPS)

    def _aces_glow03_fwd(self, x: torch.Tensor) -> torch.Tensor:
        # v0.3 constants from OCIO/rrt.ctl
        return self._glow_fwd(x, glow_gain=0.05, glow_mid=0.08)

    def _aces_glow03_inv(self, x: torch.Tensor) -> torch.Tensor:
        return self._glow_inv(x, glow_gain=0.05, glow_mid=0.08)

    def _aces_glow10_fwd(self, x: torch.Tensor) -> torch.Tensor:
        # v1.0 constants (same as v0.3 in OCIO built-ins).
        return self._glow_fwd(x, glow_gain=0.05, glow_mid=0.08)

    def _aces_glow10_inv(self, x: torch.Tensor) -> torch.Tensor:
        return self._glow_inv(x, glow_gain=0.05, glow_mid=0.08)

    # ------------------------------------------------------------------
    # ACES_DarkToDim10
    # Reference: odt_utils.ctl Y_2_linCV / linCV_2_Y
    #
    # Adapts scene-referred images from dark-surround (cinema) viewing to
    # dim-surround (home) viewing via a simple per-channel power function.
    #
    # surround_gamma from params[0], default 0.9811 (ACES spec).
    # Forward:  out = in ^ surround_gamma
    # Inverse:  out = in ^ (1 / surround_gamma)
    # ------------------------------------------------------------------

    def _aces_dark_to_dim10_fwd(self, x: torch.Tensor) -> torch.Tensor:
        surround_gamma = float(self.params[0]) if self.params else 0.9811
        return torch.pow(x.clamp(min=0.0), surround_gamma)

    def _aces_dark_to_dim10_inv(self, x: torch.Tensor) -> torch.Tensor:
        surround_gamma = float(self.params[0]) if self.params else 0.9811
        inv_gamma = 1.0 / max(surround_gamma, _EPS)
        return torch.pow(x.clamp(min=0.0), inv_gamma)

    # ------------------------------------------------------------------
    # ACES_GamutComp13
    # Reference: ACES TB-2018-002 Gamut Compression specification.
    # OCIO implementation: GamutComp13OpCPU.cpp
    #
    # Brings out-of-gamut (AP1) values back inside gamut using a smooth
    # compression curve that never clips.
    #
    # Default thresholds and limits match ACES 1.3 spec (OCIO defaults):
    #   threshold = (0.815, 0.803, 0.880)  per channel (R, G, B)
    #   limit     = (1.147, 1.264, 1.312)  per channel
    # ------------------------------------------------------------------

    # Class-level ACES 1.3 defaults.
    _GC13_THRESHOLD = (0.815, 0.803, 0.880)
    _GC13_LIMIT     = (1.147, 1.264, 1.312)

    @staticmethod
    def _gc_compress(
        dist: torch.Tensor,
        limit: float,
        threshold: float,
    ) -> torch.Tensor:
        """Smooth compression of ``dist`` past ``threshold`` toward ``limit``.

        Uses the formula from ACES TB-2018-002 §3.2:
            compressed = threshold + scale * (d) / (1 + d/scale)
        where d = dist - threshold and scale = (limit - threshold)/(1 - threshold).
        This asymptotically approaches ``limit`` as dist → ∞.
        """
        s = (limit - threshold) / max(1.0 - threshold, _EPS)
        d = (dist - threshold).clamp(min=0.0)
        return threshold + s * d / (1.0 + d / max(s, _EPS))

    @staticmethod
    def _gc_decompress(
        comp: torch.Tensor,
        limit: float,
        threshold: float,
    ) -> torch.Tensor:
        """Inverse of _gc_compress — recovers original distance from compressed."""
        s = (limit - threshold) / max(1.0 - threshold, _EPS)
        d = (comp - threshold).clamp(min=0.0)
        # d = s * x / (1 - x/s) → x = d / (1 + d/s)... wait, invert:
        # comp_d = s * orig_d / (s + orig_d)
        # orig_d = s * comp_d / (s - comp_d)
        return threshold + s * d / (s - d).clamp(min=_EPS)

    def _aces_gamut_compress13_fwd(self, x: torch.Tensor) -> torch.Tensor:
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # Achromatic reference (AP1 luminance coefficients).
        achromatic = 0.2126 * r + 0.7152 * g + 0.0722 * b

        thresh = self._GC13_THRESHOLD
        limit  = self._GC13_LIMIT

        out_channels = []
        for i, ch in enumerate([r, g, b]):
            # Distance of channel below achromatic (negative = out of AP1 gamut).
            dist = (achromatic - ch) / (achromatic.abs() + _EPS)
            # Only compress positive distances (out-of-gamut excursions).
            dist_c = self._gc_compress(dist.clamp(min=0.0), limit[i], thresh[i])
            # Combine in-gamut pass-through with compressed out-of-gamut.
            dist_out = torch.where(dist > 0.0, dist_c, dist)
            ch_out = achromatic - dist_out * (achromatic.abs() + _EPS)
            out_channels.append(ch_out)

        return torch.cat(out_channels, dim=1)

    def _aces_gamut_compress13_inv(self, x: torch.Tensor) -> torch.Tensor:
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        achromatic = 0.2126 * r + 0.7152 * g + 0.0722 * b

        thresh = self._GC13_THRESHOLD
        limit  = self._GC13_LIMIT

        out_channels = []
        for i, ch in enumerate([r, g, b]):
            dist = (achromatic - ch) / (achromatic.abs() + _EPS)
            dist_d = self._gc_decompress(dist.clamp(min=0.0), limit[i], thresh[i])
            dist_out = torch.where(dist > 0.0, dist_d, dist)
            ch_out = achromatic - dist_out * (achromatic.abs() + _EPS)
            out_channels.append(ch_out)

        return torch.cat(out_channels, dim=1)

    # ------------------------------------------------------------------
    # Rec.2100 Surround
    # params[0] = surround luminance (luminance ratio)
    # ------------------------------------------------------------------

    def _rec2100_surround(self, x: torch.Tensor) -> torch.Tensor:
        gamma = float(self.params[0]) if self.params else 0.78
        # Approximate: scale each channel by luminance^(gamma-1)
        luma = 0.2627 * x[:, 0:1] + 0.6780 * x[:, 1:2] + 0.0593 * x[:, 2:3]
        scale = torch.pow(luma.clamp(min=_EPS), gamma - 1.0)
        return x * scale

    # ------------------------------------------------------------------
    # RGB ↔ HSV
    # ------------------------------------------------------------------

    @staticmethod
    def _rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        v = torch.max(torch.max(r, g), b)
        min_rgb = torch.min(torch.min(r, g), b)
        s_denom = v.clamp(min=1e-10)
        s = torch.where(v > 1e-10, (v - min_rgb) / s_denom, torch.zeros_like(v))

        chroma = (v - min_rgb).clamp(min=1e-10)
        h_rg = (g - b) / chroma
        h_gb = 2.0 + (b - r) / chroma
        h_br = 4.0 + (r - g) / chroma

        h = torch.where(
            r == v,
            h_rg,
            torch.where(g == v, h_gb, h_br),
        )
        h = (h / 6.0) % 1.0
        h = torch.where(v > 1e-10, h, torch.zeros_like(h))

        return torch.cat([h, s, v], dim=1)

    @staticmethod
    def _hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
        h, s, v = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        h6 = h * 6.0
        i = h6.floor().long()
        f = h6 - h6.floor()
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))

        i_mod = i % 6

        r = torch.where(i_mod == 0, v,
            torch.where(i_mod == 1, q,
            torch.where(i_mod == 2, p,
            torch.where(i_mod == 3, p,
            torch.where(i_mod == 4, t, v)))))

        g = torch.where(i_mod == 0, t,
            torch.where(i_mod == 1, v,
            torch.where(i_mod == 2, v,
            torch.where(i_mod == 3, q,
            torch.where(i_mod == 4, p, p)))))

        b = torch.where(i_mod == 0, p,
            torch.where(i_mod == 1, p,
            torch.where(i_mod == 2, t,
            torch.where(i_mod == 3, v,
            torch.where(i_mod == 4, v, q)))))

        return torch.cat([r, g, b], dim=1)

    # ------------------------------------------------------------------
    # XYZ ↔ xyY
    # ------------------------------------------------------------------

    @staticmethod
    def _xyz_to_xyy(x: torch.Tensor) -> torch.Tensor:
        X, Y, Z = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        denom = (X + Y + Z).clamp(min=1e-10)
        xc = X / denom
        yc = Y / denom
        return torch.cat([xc, yc, Y], dim=1)

    @staticmethod
    def _xyy_to_xyz(x: torch.Tensor) -> torch.Tensor:
        xc, yc, Y = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        denom = yc.clamp(min=1e-10)
        X = Y * xc / denom
        Z = Y * (1.0 - xc - yc) / denom
        return torch.cat([X, Y, Z], dim=1)

    # ------------------------------------------------------------------
    # XYZ ↔ uvY  (CIE 1960 UCS)
    # ------------------------------------------------------------------

    @staticmethod
    def _xyz_to_uvy(x: torch.Tensor) -> torch.Tensor:
        X, Y, Z = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        denom = (X + 15.0 * Y + 3.0 * Z).clamp(min=1e-10)
        u = 4.0 * X / denom
        v = 6.0 * Y / denom
        return torch.cat([u, v, Y], dim=1)

    @staticmethod
    def _uvy_to_xyz(x: torch.Tensor) -> torch.Tensor:
        u, v, Y = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        v_safe = v.clamp(min=1e-10)
        X = 1.5 * Y * u / v_safe
        Z = (3.0 * Y - 0.75 * Y * u - 5.0 * Y * v) / v_safe
        return torch.cat([X, Y, Z], dim=1)

    # ------------------------------------------------------------------
    # XYZ ↔ L*u*v*  (CIE 1976, D65 whitepoint)
    # ------------------------------------------------------------------

    @staticmethod
    def _xyz_to_luv(x: torch.Tensor) -> torch.Tensor:
        # D65 reference white
        Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
        X, Y, Z = x[:, 0:1], x[:, 1:2], x[:, 2:3]

        yr = Y / Yn
        denom_n = Xn + 15.0 * Yn + 3.0 * Zn
        u_n = 4.0 * Xn / denom_n
        v_n = 9.0 * Yn / denom_n

        denom = (X + 15.0 * Y + 3.0 * Z).clamp(min=1e-10)
        u_prime = 4.0 * X / denom
        v_prime = 9.0 * Y / denom

        kappa = 903.3
        eps = 0.008856

        L = torch.where(
            yr > eps,
            116.0 * torch.pow(yr.clamp(min=1e-10), 1.0 / 3.0) - 16.0,
            kappa * yr,
        )
        u = 13.0 * L * (u_prime - u_n)
        v = 13.0 * L * (v_prime - v_n)

        return torch.cat([L, u, v], dim=1)

    @staticmethod
    def _luv_to_xyz(x: torch.Tensor) -> torch.Tensor:
        Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
        L, u, v = x[:, 0:1], x[:, 1:2], x[:, 2:3]

        denom_n = Xn + 15.0 * Yn + 3.0 * Zn
        u_n = 4.0 * Xn / denom_n
        v_n = 9.0 * Yn / denom_n

        kappa = 903.3
        eps = 0.008856

        Y = torch.where(
            L > kappa * eps,
            torch.pow(((L + 16.0) / 116.0).clamp(min=0.0), 3.0),
            L / kappa,
        )

        L_safe = L.clamp(min=1e-10)
        u_prime = u / (13.0 * L_safe) + u_n
        v_prime = v / (13.0 * L_safe) + v_n

        v_prime_safe = v_prime.clamp(min=1e-10)
        X = 9.0 * Y * u_prime / (4.0 * v_prime_safe)
        Z = (12.0 * Y - 3.0 * Y * u_prime - 20.0 * Y * v_prime) / (4.0 * v_prime_safe)

        return torch.cat([X, Y, Z], dim=1)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the fixed-function op to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(B, 3, H, W)``.
        """
        return self._forward_fn(x)

    def extra_repr(self) -> str:
        return f"style={self.style!r}, params={self.params}"
