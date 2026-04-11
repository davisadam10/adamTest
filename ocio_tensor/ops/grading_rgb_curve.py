"""
ocio_tensor.ops.grading_rgb_curve — Differentiable OCIO GradingRGBCurve op.

The OCIO ``GradingRGBCurveTransform`` applies independent B-spline tone curves
to each of the R, G, B channels plus a master (Y) curve applied to all
channels.  This implementation evaluates the curves as piecewise-monotone cubic
Hermite (PCHIP) splines stored as LUTs, which are differentiable via linear
interpolation between adjacent samples.

The user supplies control points for each curve; this module pre-samples each
curve into a fine LUT at construction time and applies it via lerp at runtime.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

__all__ = ["GradingRGBCurveTensorOp"]

_EPS = 1e-10
_LUT_RESOLUTION = 1024  # samples per curve LUT


# ---------------------------------------------------------------------------
# Cubic spline evaluation helpers (numpy, used at construction time only)
# ---------------------------------------------------------------------------

def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute PCHIP monotone-preserving derivatives at each knot."""
    n = len(x)
    h = np.diff(x)
    delta = np.diff(y) / np.clip(h, _EPS, None)

    m = np.zeros(n, dtype=np.float64)
    # Interior points
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] > 0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        else:
            m[i] = 0.0
    # Endpoint slopes
    m[0] = delta[0]
    m[-1] = delta[-1]
    return m


def _eval_pchip(
    x_knots: np.ndarray,
    y_knots: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
    """Evaluate PCHIP spline at *x_eval* given knots."""
    m = _pchip_slopes(x_knots, y_knots)
    y_eval = np.zeros_like(x_eval)

    for i in range(len(x_eval)):
        xi = x_eval[i]
        # Find segment
        seg = np.searchsorted(x_knots, xi, side="right") - 1
        seg = np.clip(seg, 0, len(x_knots) - 2)

        h = x_knots[seg + 1] - x_knots[seg]
        if h < _EPS:
            y_eval[i] = y_knots[seg]
            continue

        t = (xi - x_knots[seg]) / h
        # Hermite basis
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        y_eval[i] = (
            h00 * y_knots[seg]
            + h10 * h * m[seg]
            + h01 * y_knots[seg + 1]
            + h11 * h * m[seg + 1]
        )

    return y_eval


def _build_lut(
    control_points: Sequence[Tuple[float, float]],
    resolution: int = _LUT_RESOLUTION,
) -> np.ndarray:
    """Build a uniformly-sampled 1-D LUT from control points.

    Parameters
    ----------
    control_points:
        Sequence of ``(input, output)`` pairs.  Must be at least 2 and
        strictly increasing in the input dimension.
    resolution:
        Number of LUT samples over the range ``[0, 1]``.

    Returns
    -------
    np.ndarray
        1-D array of *resolution* float32 output values.
    """
    pts = np.array(sorted(control_points), dtype=np.float64)
    if pts.shape[0] < 2:
        raise ValueError("Each curve must have at least 2 control points.")

    x_knots = pts[:, 0]
    y_knots = pts[:, 1]
    x_eval = np.linspace(0.0, 1.0, resolution)
    y_eval = _eval_pchip(x_knots, y_knots, x_eval)
    return y_eval.astype(np.float32)


def _identity_lut(resolution: int = _LUT_RESOLUTION) -> np.ndarray:
    return np.linspace(0.0, 1.0, resolution, dtype=np.float32)


# ---------------------------------------------------------------------------
# LUT application (differentiable, called in forward)
# ---------------------------------------------------------------------------

def _apply_lut_1d(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply a 1-D LUT with linear interpolation.

    Parameters
    ----------
    x:
        Input tensor, arbitrary shape, assumed in ``[0, 1]``.
    lut:
        1-D float tensor of length *N*.

    Returns
    -------
    torch.Tensor
        Output tensor of the same shape as *x*.
    """
    N = lut.shape[0]
    idx_f = x.clamp(0.0, 1.0) * (N - 1)
    idx_lo = idx_f.long().clamp(0, N - 2)
    idx_hi = (idx_lo + 1).clamp(0, N - 1)
    frac = idx_f - idx_lo.float()
    return lut[idx_lo] + frac * (lut[idx_hi] - lut[idx_lo])


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------

_DEFAULT_IDENTITY = [(0.0, 0.0), (1.0, 1.0)]


class GradingRGBCurveTensorOp(nn.Module):
    """Differentiable per-channel and master tone curves.

    Builds a PCHIP spline LUT from each set of control points at construction
    time and applies them via linear-interpolation lookups at runtime.

    Parameters
    ----------
    style:
        Working colour-space: ``'log'``, ``'linear'``, or ``'video'``.
    curves:
        Dictionary with optional keys ``'master'``, ``'red'``, ``'green'``,
        ``'blue'``.  Each value is a list of ``(input, output)`` float pairs
        defining the tone curve.  Missing keys default to an identity curve
        (straight line from ``(0,0)`` to ``(1,1)``).

    Examples
    --------
    >>> curves = {
    ...     'master': [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)],
    ...     'red':    [(0.0, 0.0), (1.0, 1.0)],
    ... }
    >>> op = GradingRGBCurveTensorOp('log', curves)
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = False  # per-channel spline curves have no closed-form inverse

    def __init__(
        self,
        style: str = "log",
        curves: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        _VALID = {"log", "linear", "video"}
        if style not in _VALID:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID)}."
            )
        self.style = style
        c: Dict[str, Any] = curves or {}

        def _resolve(key: str) -> np.ndarray:
            pts = c.get(key, _DEFAULT_IDENTITY)
            if pts is None or len(pts) < 2:
                return _identity_lut()
            return _build_lut(pts)

        self.register_buffer("lut_master", torch.from_numpy(_resolve("master")))
        self.register_buffer("lut_red",    torch.from_numpy(_resolve("red")))
        self.register_buffer("lut_green",  torch.from_numpy(_resolve("green")))
        self.register_buffer("lut_blue",   torch.from_numpy(_resolve("blue")))

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the RGB curve transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        lut_m: torch.Tensor = self.lut_master  # type: ignore[attr-defined]
        lut_r: torch.Tensor = self.lut_red     # type: ignore[attr-defined]
        lut_g: torch.Tensor = self.lut_green   # type: ignore[attr-defined]
        lut_b: torch.Tensor = self.lut_blue    # type: ignore[attr-defined]

        # Apply master curve first (applied to all channels)
        x_m = _apply_lut_1d(x, lut_m)

        # Apply per-channel curves
        r_out = _apply_lut_1d(x_m[:, 0:1], lut_r)
        g_out = _apply_lut_1d(x_m[:, 1:2], lut_g)
        b_out = _apply_lut_1d(x_m[:, 2:3], lut_b)

        return torch.cat([r_out, g_out, b_out], dim=1)

    def extra_repr(self) -> str:
        return f"style={self.style!r}, lut_resolution={self.lut_master.shape[0]}"  # type: ignore[attr-defined]
