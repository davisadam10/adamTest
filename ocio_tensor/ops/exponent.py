"""
ocio_tensor.ops.exponent — Differentiable exponent / power-curve colour ops.

Implements the OCIO ``ExponentTransform`` and ``ExponentWithLinearTransform``
op styles as a single ``nn.Module``:

* ``'basic'``: ``out = sign(x) * |x|^gamma`` — symmetric power curve.
* ``'moncurve'``: piecewise linear + power (matches the sRGB TRC).  The
  crossover point and linear-segment slope are derived from *gamma* and
  *offset* exactly as in the OCIO reference implementation.

An ``inverse`` flag inverts the transform so that a single class covers both
OCIO forward (lin→display) and inverse (display→lin) directions.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn


def _moncurve_cutoff(gamma: float, offset: float) -> tuple[float, float]:
    """Compute the moncurve crossover point and linear slope.

    Matches the OCIO ``ExponentWithLinear`` implementation.

    Parameters
    ----------
    gamma:
        Power exponent (e.g. 2.4 for sRGB).
    offset:
        Offset / toe parameter (e.g. 0.055 for sRGB).

    Returns
    -------
    cutoff:
        The luminance value below which the linear segment applies.
    lin_slope:
        The slope of the linear segment.
    """
    # Derived from requiring C^1 continuity between the linear and power
    # segments.  The equations mirror the OCIO source:
    #   power segment: f(x) = ((x + offset) / (1 + offset))^gamma
    #   linear segment: f(x) = lin_slope * x
    # Continuity of value and derivative at the crossover x0 gives:
    #   x0 = offset / (gamma - 1)
    #   lin_slope = gamma / (1 + offset) * ((x0 + offset) / (1 + offset))^(gamma-1)
    x0 = offset / (gamma - 1.0)
    lin_slope = (
        gamma
        / (1.0 + offset)
        * ((x0 + offset) / (1.0 + offset)) ** (gamma - 1.0)
    )
    return x0, lin_slope


class ExponentTensorOp(nn.Module):
    """Differentiable exponent / power-curve colour transform.

    Parameters
    ----------
    gamma:
        For ``style='basic'``: a 4-element sequence giving per-channel gamma
        (only first 3 channels are used for RGB).
        For ``style='moncurve'``: a single float scalar.
    offset:
        Toe offset for the ``'moncurve'`` style (default ``0.0``).  Ignored
        for ``style='basic'``.
    style:
        ``'basic'`` (default) or ``'moncurve'``.
    direction:
        ``'forward'`` (lin→display, default) or ``'inverse'`` (display→lin).

    Examples
    --------
    >>> op = ExponentTensorOp(gamma=2.4, offset=0.055, style='moncurve')
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = True

    def __init__(
        self,
        gamma: Union[float, list, np.ndarray],
        offset: float = 0.0,
        style: str = "basic",
        direction: str = "forward",
    ) -> None:
        super().__init__()

        self.style = style
        self.inverse = direction == "inverse"

        if style == "basic":
            g_arr = np.asarray(gamma, dtype=np.float32).reshape(-1)
            # Accept either 3-element or 4-element gamma
            if g_arr.size == 1:
                g_arr = np.repeat(g_arr, 4).astype(np.float32)
            elif g_arr.size == 3:
                g_arr = np.append(g_arr, 1.0).astype(np.float32)
            self.register_buffer("gamma", torch.tensor(g_arr, dtype=torch.float32))
            self.register_buffer("offset_buf", torch.tensor(0.0, dtype=torch.float32))
        else:  # moncurve
            g_scalar = float(np.asarray(gamma).flat[0])
            off_scalar = float(offset)
            self.register_buffer("gamma", torch.tensor(g_scalar, dtype=torch.float32))
            self.register_buffer("offset_buf", torch.tensor(off_scalar, dtype=torch.float32))
            cutoff, lin_slope = _moncurve_cutoff(g_scalar, off_scalar)
            self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float32))
            self.register_buffer("lin_slope", torch.tensor(lin_slope, dtype=torch.float32))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward_basic(self, x: torch.Tensor) -> torch.Tensor:
        # gamma shape (4,) → (1, 4, 1, 1); slice to match channel count
        C = x.shape[1]
        g = self.gamma[:C].view(1, C, 1, 1)  # type: ignore[index]
        return torch.sign(x) * torch.pow(torch.abs(x).clamp(min=0.0), g)

    def _inverse_basic(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        g = self.gamma[:C].view(1, C, 1, 1)  # type: ignore[index]
        # Inverse: sign(x) * |x|^(1/gamma)
        g_inv = 1.0 / g.clamp(min=1e-10)
        return torch.sign(x) * torch.pow(torch.abs(x).clamp(min=0.0), g_inv)

    def _forward_moncurve(self, x: torch.Tensor) -> torch.Tensor:
        """lin → display (encode) moncurve."""
        gamma = self.gamma  # type: ignore[attr-defined]
        offset = self.offset_buf  # type: ignore[attr-defined]
        cutoff = self.cutoff  # type: ignore[attr-defined]
        lin_slope = self.lin_slope  # type: ignore[attr-defined]

        power_out = torch.pow(
            ((x + offset) / (1.0 + offset)).clamp(min=0.0), gamma
        )
        linear_out = lin_slope * x

        return torch.where(x >= cutoff, power_out, linear_out)

    def _inverse_moncurve(self, x: torch.Tensor) -> torch.Tensor:
        """display → lin (decode) moncurve."""
        gamma = self.gamma  # type: ignore[attr-defined]
        offset = self.offset_buf  # type: ignore[attr-defined]
        lin_slope = self.lin_slope  # type: ignore[attr-defined]

        # Inverse of power: x = (y^(1/gamma)) * (1+offset) - offset
        # Crossover in *encoded* domain: y_cutoff = lin_slope * x_cutoff
        cutoff_enc = lin_slope * self.cutoff  # type: ignore[attr-defined]

        power_in = torch.pow(x.clamp(min=0.0), 1.0 / gamma) * (1.0 + offset) - offset
        linear_in = x / lin_slope.clamp(min=1e-10)

        return torch.where(x >= cutoff_enc, power_in, linear_in)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the exponent transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        if self.style == "basic":
            return self._inverse_basic(x) if self.inverse else self._forward_basic(x)
        else:
            return self._inverse_moncurve(x) if self.inverse else self._forward_moncurve(x)

    def inverse(self) -> "ExponentTensorOp":
        """Return a new ExponentTensorOp with the direction flipped."""
        direction = "forward" if self.inverse else "inverse"
        if self.style == "basic":
            gamma = self.gamma.tolist()     # (4,) list
            return ExponentTensorOp(gamma=gamma, style="basic", direction=direction)
        else:  # moncurve
            gamma = self.gamma.item()
            offset = self.offset_buf.item()
            return ExponentTensorOp(gamma=gamma, offset=offset, style="moncurve",
                                    direction=direction)

    def extra_repr(self) -> str:
        inv = ", inverse=True" if self.inverse else ""
        return f"style={self.style!r}{inv}"
