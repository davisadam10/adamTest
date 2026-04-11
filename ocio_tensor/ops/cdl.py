"""
ocio_tensor.ops.cdl — Differentiable ASC CDL colour transform.

Implements the ASC Color Decision List (CDL) three-step transform:

1. **Slope / Offset**: ``x_sc = slope * x + offset``
2. **Power**: ``x_pow = sign(x_sc) * |x_sc|^power``
3. **Saturation**: blend each pixel toward its weighted luminance value.

Two styles are available:

* ``'asc_cdl'`` (default) — clamp output to ``[0, 1]`` after saturation.
* ``'no_clamp'`` — skip the output clamp.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn


class CDLTensorOp(nn.Module):
    """Differentiable ASC CDL colour transform.

    Applies per-channel slope, offset, and power, followed by a global
    saturation mix in luminance space.

    Parameters
    ----------
    slope:
        3-element sequence.  Per-channel gain (must be > 0 in practice).
    offset:
        3-element sequence.  Per-channel additive offset.
    power:
        3-element sequence.  Per-channel power exponent.
    saturation:
        Scalar saturation factor (1.0 = no change, 0.0 = greyscale).
    luma_weights:
        3-element sequence used to compute the luminance value from RGB.
        Defaults to BT.709 coefficients ``(0.2126, 0.7152, 0.0722)``.
    style:
        ``'asc_cdl'`` (default, clamps output to [0, 1]) or ``'no_clamp'``.

    Examples
    --------
    >>> op = CDLTensorOp(slope=[1.0, 1.0, 1.0], offset=[0.0, 0.0, 0.0],
    ...                  power=[1.0, 1.0, 1.0], saturation=1.0)
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = False  # clamping in asc_cdl destroys information; no_clamp inversion is non-trivial

    def __init__(
        self,
        slope: Union[list, np.ndarray],
        offset: Union[list, np.ndarray],
        power: Union[list, np.ndarray],
        saturation: float,
        luma_weights: Union[list, np.ndarray] = (0.2126, 0.7152, 0.0722),
        style: str = "asc_cdl",
    ) -> None:
        super().__init__()

        _VALID_STYLES = {"asc_cdl", "no_clamp"}
        if style not in _VALID_STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID_STYLES)}."
            )
        self.style = style

        self.register_buffer(
            "slope",
            torch.tensor(np.asarray(slope, dtype=np.float32).reshape(3)),
        )
        self.register_buffer(
            "offset",
            torch.tensor(np.asarray(offset, dtype=np.float32).reshape(3)),
        )
        self.register_buffer(
            "power",
            torch.tensor(np.asarray(power, dtype=np.float32).reshape(3)),
        )
        self.register_buffer(
            "saturation",
            torch.tensor(float(saturation), dtype=torch.float32),
        )
        self.register_buffer(
            "luma_weights",
            torch.tensor(np.asarray(luma_weights, dtype=np.float32).reshape(3)),
        )

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the CDL transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        slope: torch.Tensor = self.slope            # type: ignore[attr-defined]
        offset: torch.Tensor = self.offset          # type: ignore[attr-defined]
        power: torch.Tensor = self.power            # type: ignore[attr-defined]
        saturation: torch.Tensor = self.saturation  # type: ignore[attr-defined]
        luma_w: torch.Tensor = self.luma_weights    # type: ignore[attr-defined]

        # Broadcast per-channel params: (3,) → (1, 3, 1, 1)
        s = slope.view(1, 3, 1, 1)
        o = offset.view(1, 3, 1, 1)
        p = power.view(1, 3, 1, 1)

        # Step 1 — Slope + Offset
        x_sc = s * x + o

        # Step 2 — Power.
        # OCIO CDL spec: power is applied only to non-negative (slope*x+offset).
        # Negative intermediate values are passed through linearly (no power).
        # This matches OCIO's CDL_NO_CLAMP and ASC_CDL behaviour.
        x_pow = torch.where(
            x_sc >= 0,
            torch.pow(x_sc.clamp(min=0.0), p),
            x_sc,
        )

        # Step 3 — Saturation in NHWC to simplify the dot product
        # Permute: (B, 3, H, W) → (B, H, W, 3)
        x_hwc = x_pow.permute(0, 2, 3, 1)  # (B, H, W, 3)

        # Luminance: weighted sum over channel dim → (B, H, W, 1)
        luma = (x_hwc * luma_w).sum(dim=-1, keepdim=True)  # (B, H, W, 1)

        # Saturation blend
        out_hwc = luma + saturation * (x_hwc - luma)

        # (B, H, W, 3) → (B, 3, H, W)
        out = out_hwc.permute(0, 3, 1, 2)

        if self.style == "asc_cdl":
            out = torch.clamp(out, 0.0, 1.0)

        return out

    def extra_repr(self) -> str:
        return (
            f"saturation={self.saturation.item():.4g}, "  # type: ignore[attr-defined]
            f"style={self.style!r}"
        )
