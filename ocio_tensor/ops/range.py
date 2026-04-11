"""
ocio_tensor.ops.range — Differentiable linear range / clamping op.

Implements the OCIO ``RangeTransform`` which clamps the input to
``[min_in, max_in]`` and linearly remaps it to ``[min_out, max_out]``.

Two styles are supported:

* ``'clamp'`` (default) — clamp both ends before the linear remap.
* ``'no_clamp'`` — skip the input clamp (i.e. extrapolate outside the range).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RangeTensorOp(nn.Module):
    """Differentiable linear range remap with optional clamping.

    Applies::

        clamped = clamp(x, min_in, max_in)   # only if style=='clamp'
        out = (clamped - min_in) / (max_in - min_in) * (max_out - min_out) + min_out

    If ``max_in == min_in`` the division is undefined; the op returns
    ``min_out`` everywhere in that case.

    Parameters
    ----------
    min_in:
        Lower bound of the input range.
    max_in:
        Upper bound of the input range.
    min_out:
        Lower bound of the output range.
    max_out:
        Upper bound of the output range.
    style:
        ``'clamp'`` (default) or ``'no_clamp'``.

    Examples
    --------
    >>> op = RangeTensorOp(0.0, 1.0, 0.0, 255.0)
    >>> x = torch.tensor([[[[0.5]]]])
    >>> op(x)
    tensor([[[[127.5000]]]])
    """

    is_invertible = True

    def __init__(
        self,
        min_in: float,
        max_in: float,
        min_out: float,
        max_out: float,
        style: str = "clamp",
    ) -> None:
        super().__init__()

        _VALID_STYLES = {"clamp", "no_clamp"}
        if style not in _VALID_STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID_STYLES)}."
            )
        self.style = style

        self.register_buffer("min_in", torch.tensor(float(min_in), dtype=torch.float32))
        self.register_buffer("max_in", torch.tensor(float(max_in), dtype=torch.float32))
        self.register_buffer("min_out", torch.tensor(float(min_out), dtype=torch.float32))
        self.register_buffer("max_out", torch.tensor(float(max_out), dtype=torch.float32))

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the range transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of arbitrary shape.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        min_in: torch.Tensor = self.min_in    # type: ignore[attr-defined]
        max_in: torch.Tensor = self.max_in    # type: ignore[attr-defined]
        min_out: torch.Tensor = self.min_out  # type: ignore[attr-defined]
        max_out: torch.Tensor = self.max_out  # type: ignore[attr-defined]

        range_in = max_in - min_in

        # Edge case: degenerate input range → return min_out everywhere
        if range_in.abs().item() < 1e-10:
            return torch.full_like(x, min_out.item())

        if self.style == "clamp":
            x = torch.clamp(x, min_in.item(), max_in.item())

        # Linear remap
        scale = (max_out - min_out) / range_in
        return (x - min_in) * scale + min_out

    def inverse(self) -> "RangeTensorOp":
        """Return a new RangeTensorOp that is the mathematical inverse.

        Swaps the input and output range bounds so that the inverse maps
        ``[min_out, max_out] → [min_in, max_in]``.
        """
        return RangeTensorOp(
            min_in=self.min_out.item(),   # type: ignore[attr-defined]
            max_in=self.max_out.item(),   # type: ignore[attr-defined]
            min_out=self.min_in.item(),   # type: ignore[attr-defined]
            max_out=self.max_in.item(),   # type: ignore[attr-defined]
            style=self.style,
        )

    def extra_repr(self) -> str:
        return (
            f"min_in={self.min_in.item():.4g}, "    # type: ignore[attr-defined]
            f"max_in={self.max_in.item():.4g}, "    # type: ignore[attr-defined]
            f"min_out={self.min_out.item():.4g}, "  # type: ignore[attr-defined]
            f"max_out={self.max_out.item():.4g}, "  # type: ignore[attr-defined]
            f"style={self.style!r}"
        )
