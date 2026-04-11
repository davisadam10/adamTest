"""
ocio_tensor.ops.gamma — Differentiable gamma / power-curve with multiple
negative-handling styles.

Implements all five OCIO ``GammaTransform`` negative-value styles as an
``nn.Module``.  Where the OCIO spec calls for piecewise operations,
``torch.where`` is used so that autograd can differentiate through the
selected branch.

Supported styles
----------------
* ``'basic'`` — Power curve, negatives clamped to 0.
* ``'basic_mirror'`` — ``sign(x) * |x|^gamma`` (symmetric extension).
* ``'basic_pass_thru'`` — Power for non-negative, identity for negative.
* ``'moncurve'`` — Piecewise linear + power (matches sRGB TRC, positives only,
  negatives clamped to 0).
* ``'moncurve_mirror'`` — Moncurve for positive, flipped moncurve for negative.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
import torch
import torch.nn as nn


def _moncurve_params(gamma: float, offset: float) -> tuple[float, float]:
    """Return ``(cutoff, lin_slope)`` for the moncurve piecewise definition.

    Derived from C^1-continuity conditions identical to the OCIO source.
    """
    x0 = offset / (gamma - 1.0)
    lin_slope = (
        gamma
        / (1.0 + offset)
        * ((x0 + offset) / (1.0 + offset)) ** (gamma - 1.0)
    )
    return x0, lin_slope


class GammaTensorOp(nn.Module):
    """Differentiable gamma transform supporting all OCIO negative styles.

    Parameters
    ----------
    gamma:
        Scalar gamma exponent.
    offset:
        Toe offset for the ``'moncurve'`` and ``'moncurve_mirror'`` styles
        (default ``0.0``).
    style:
        One of ``'basic'``, ``'basic_mirror'``, ``'basic_pass_thru'``,
        ``'moncurve'``, or ``'moncurve_mirror'``.

    Examples
    --------
    >>> op = GammaTensorOp(gamma=2.2, style='basic_mirror')
    >>> x = torch.randn(1, 3, 8, 8)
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

        _VALID_STYLES = {
            "basic",
            "basic_mirror",
            "basic_pass_thru",
            "moncurve",
            "moncurve_mirror",
        }
        if style not in _VALID_STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID_STYLES)}."
            )

        self.style = style
        self._is_inverse = direction == "inverse"

        g_scalar = float(np.asarray(gamma).flat[0])
        off_scalar = float(offset)

        self.register_buffer("gamma", torch.tensor(g_scalar, dtype=torch.float32))
        self.register_buffer("offset_buf", torch.tensor(off_scalar, dtype=torch.float32))

        if style in ("moncurve", "moncurve_mirror"):
            if g_scalar <= 1.0:
                raise ValueError(
                    f"moncurve requires gamma > 1.0, got {g_scalar}."
                )
            cutoff, lin_slope = _moncurve_params(g_scalar, off_scalar)
            self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float32))
            self.register_buffer("lin_slope", torch.tensor(lin_slope, dtype=torch.float32))

    # ------------------------------------------------------------------
    # Style implementations (all differentiable via torch.where)
    # ------------------------------------------------------------------

    def _basic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(x.clamp(min=0.0), self.gamma)  # type: ignore[attr-defined]

    def _basic_inv(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        g_inv = 1.0 / g.clamp(min=1e-10)
        return torch.pow(x.clamp(min=0.0), g_inv)

    def _basic_mirror(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        return torch.sign(x) * torch.pow(torch.abs(x).clamp(min=0.0), g)

    def _basic_mirror_inv(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        g_inv = 1.0 / g.clamp(min=1e-10)
        return torch.sign(x) * torch.pow(torch.abs(x).clamp(min=0.0), g_inv)

    def _basic_pass_thru(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        powered = torch.pow(x.clamp(min=0.0), g)
        return torch.where(x >= 0.0, powered, x)

    def _basic_pass_thru_inv(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        g_inv = 1.0 / g.clamp(min=1e-10)
        powered = torch.pow(x.clamp(min=0.0), g_inv)
        return torch.where(x >= 0.0, powered, x)

    def _moncurve_pos(self, x: torch.Tensor) -> torch.Tensor:
        """Moncurve applied to positive branch."""
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        off: torch.Tensor = self.offset_buf  # type: ignore[attr-defined]
        cutoff: torch.Tensor = self.cutoff  # type: ignore[attr-defined]
        ls: torch.Tensor = self.lin_slope  # type: ignore[attr-defined]

        power_out = torch.pow(((x + off) / (1.0 + off)).clamp(min=0.0), g)
        linear_out = ls * x
        return torch.where(x >= cutoff, power_out, linear_out)

    def _moncurve_pos_inv(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse moncurve for the positive branch."""
        g: torch.Tensor = self.gamma  # type: ignore[attr-defined]
        off: torch.Tensor = self.offset_buf  # type: ignore[attr-defined]
        ls: torch.Tensor = self.lin_slope  # type: ignore[attr-defined]
        cutoff_enc = ls * self.cutoff  # type: ignore[attr-defined]

        power_in = torch.pow(x.clamp(min=0.0), 1.0 / g.clamp(min=1e-10)) * (1.0 + off) - off
        linear_in = x / ls.clamp(min=1e-10)
        return torch.where(x >= cutoff_enc, power_in, linear_in)

    def _moncurve(self, x: torch.Tensor) -> torch.Tensor:
        """Moncurve: positive branch as above, negatives clamped to 0."""
        pos_result = self._moncurve_pos(x.clamp(min=0.0))
        return torch.where(x >= 0.0, pos_result, torch.zeros_like(x))

    def _moncurve_inv(self, x: torch.Tensor) -> torch.Tensor:
        pos_result = self._moncurve_pos_inv(x.clamp(min=0.0))
        return torch.where(x >= 0.0, pos_result, torch.zeros_like(x))

    def _moncurve_mirror(self, x: torch.Tensor) -> torch.Tensor:
        """Moncurve for positive, flipped moncurve for negative."""
        pos_result = self._moncurve_pos(x.clamp(min=0.0))
        neg_result = -self._moncurve_pos((-x).clamp(min=0.0))
        return torch.where(x >= 0.0, pos_result, neg_result)

    def _moncurve_mirror_inv(self, x: torch.Tensor) -> torch.Tensor:
        pos_result = self._moncurve_pos_inv(x.clamp(min=0.0))
        neg_result = -self._moncurve_pos_inv((-x).clamp(min=0.0))
        return torch.where(x >= 0.0, pos_result, neg_result)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gamma transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        if self._is_inverse:
            dispatch_inv = {
                "basic": self._basic_inv,
                "basic_mirror": self._basic_mirror_inv,
                "basic_pass_thru": self._basic_pass_thru_inv,
                "moncurve": self._moncurve_inv,
                "moncurve_mirror": self._moncurve_mirror_inv,
            }
            return dispatch_inv[self.style](x)
        dispatch = {
            "basic": self._basic,
            "basic_mirror": self._basic_mirror,
            "basic_pass_thru": self._basic_pass_thru,
            "moncurve": self._moncurve,
            "moncurve_mirror": self._moncurve_mirror,
        }
        return dispatch[self.style](x)

    def inverse(self) -> "GammaTensorOp":
        """Return a new GammaTensorOp with the direction flipped."""
        direction = "forward" if self._is_inverse else "inverse"
        return GammaTensorOp(
            gamma=self.gamma.item(),  # type: ignore[attr-defined]
            offset=self.offset_buf.item(),  # type: ignore[attr-defined]
            style=self.style,
            direction=direction,
        )

    def extra_repr(self) -> str:
        inv = ", inverse=True" if self._is_inverse else ""
        return (
            f"gamma={self.gamma.item():.4g}, "  # type: ignore[attr-defined]
            f"offset={self.offset_buf.item():.4g}, "  # type: ignore[attr-defined]
            f"style={self.style!r}{inv}"
        )
