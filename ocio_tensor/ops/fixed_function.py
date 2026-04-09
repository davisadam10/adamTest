"""
ocio_tensor.ops.fixed_function — Differentiable OCIO FixedFunctionTransform ops.

The OCIO ``FixedFunctionTransform`` covers a set of parametric colour operations
that don't fit neatly into the other op categories:

* ``ACES_RedMod03_Fwd`` / ``_Inv``   — Red-modifier (v0.3)
* ``ACES_RedMod10_Fwd`` / ``_Inv``   — Red-modifier (v1.0)
* ``ACES_GamutComp13_Fwd`` / ``_Inv`` — Gamut compression (v1.3)
* ``ACES_OutputTransform20_Fwd`` / ``_Inv`` — Output transform (v2.0)
* ``REC2100_Surround``              — Rec.2100 surround compensation
* ``RGB_TO_HSV`` / ``HSV_TO_RGB``   — Hue–saturation–value
* ``XYZ_TO_xyY`` / ``xyY_TO_XYZ``  — Chromaticity
* ``XYZ_TO_uvY`` / ``uvY_TO_XYZ``  — CIE 1960
* ``XYZ_TO_LUV`` / ``LUV_TO_XYZ``  — CIE 1976 L*u*v*

For styles without a closed-form differentiable implementation, the module
acts as an identity pass-through and issues a warning at construction time.
"""

from __future__ import annotations

import logging
import warnings
from typing import Sequence

import torch
import torch.nn as nn

__all__ = ["FixedFunctionTensorOp"]

log = logging.getLogger(__name__)

_IMPLEMENTED = frozenset({
    "ACES_RedMod03_Fwd",
    "ACES_RedMod03_Inv",
    "ACES_RedMod10_Fwd",
    "ACES_RedMod10_Inv",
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
        # Approximate inverse — pass-through for out-of-range; undo for in-range
        # (closed-form inversion is non-trivial due to clr depending on r)
        # Use a simple iterative Newton approximation with 2 steps
        y = x.clone()
        for _ in range(3):
            fwd = FixedFunctionTensorOp._aces_redmod10_fwd(y)
            err = fwd - x
            y = y - err
        return y

    # ------------------------------------------------------------------
    # Rec.2100 Surround
    # params[0] = surround luminance (luminance ratio)
    # ------------------------------------------------------------------

    def _rec2100_surround(self, x: torch.Tensor) -> torch.Tensor:
        gamma = float(self.params[0]) if self.params else 0.78
        # Approximate: scale each channel by luminance^(gamma-1)
        luma = 0.2627 * x[:, 0:1] + 0.6780 * x[:, 1:2] + 0.0593 * x[:, 2:3]
        scale = torch.pow(luma.clamp(min=1e-10), gamma - 1.0)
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
