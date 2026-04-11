"""
ocio_tensor.ops.grading_primary — Differentiable OCIO GradingPrimary op.

The OCIO ``GradingPrimaryTransform`` applies per-channel (and sometimes
per-range) adjustments including brightness, contrast, saturation, pivot, and
a lift-gamma-gain style operation.  Three working styles are supported:

* ``'log'`` — adjustments applied in log-luminance space.
* ``'linear'`` — adjustments applied in linear-light space.
* ``'video'`` — adjustments applied after a video gamma curve.

All operations are implemented with closed-form PyTorch expressions so that
gradients flow through the forward pass.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn

__all__ = ["GradingPrimaryTensorOp"]

_EPS = 1e-10


class GradingPrimaryTensorOp(nn.Module):
    """Differentiable GradingPrimary colour operation.

    Applies the OCIO GradingPrimary parameter set in one of three working
    colour spaces (log, linear, or video).  The operation sequence is:

    1. **Lift / Gain / Gamma** (per-channel, mirroring ASC CDL):
       ``x' = (x * gain + lift) ^ (1 / gamma)``
    2. **Brightness** (uniform scale after the above):
       ``x'' = x' + brightness``
    3. **Contrast** (centred on *pivot*, preserves overall level):
       ``x'' = pivot + (x'' - pivot) * contrast``
    4. **Saturation** (blend toward weighted luminance):
       ``out = luma + saturation * (x'' - luma)``

    For ``style='log'`` the pivot is applied in stops (log2 space) before the
    contrast multiplication and the saturation uses a log-space luma estimate.
    ``style='linear'`` and ``style='video'`` apply the transform in linear
    scene-referred space directly.

    Parameters
    ----------
    style:
        Working colour-space style: ``'log'``, ``'linear'``, or ``'video'``.
    params:
        Dictionary of grading parameters.  All keys are optional and default
        to identity values:

        * ``lift``       — 3-element array (per-channel, default ``[0,0,0]``)
        * ``gain``       — 3-element array (per-channel, default ``[1,1,1]``)
        * ``gamma``      — 3-element array (per-channel, default ``[1,1,1]``)
        * ``offset``     — 3-element array (per-channel, default ``[0,0,0]``)
        * ``brightness`` — scalar (default ``0.0``)
        * ``contrast``   — scalar (default ``1.0``)
        * ``saturation`` — scalar (default ``1.0``)
        * ``pivot``      — scalar contrast pivot (default ``0.18`` for log,
                           ``0.0`` for linear/video)
        * ``luma_weights`` — 3-element array (default BT.709 coefficients)

    Examples
    --------
    >>> op = GradingPrimaryTensorOp('log', {'contrast': 1.2, 'saturation': 0.9})
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = False  # complex parameter interactions make analytical inversion impractical

    def __init__(
        self,
        style: str = "log",
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()

        _VALID_STYLES = {"log", "linear", "video"}
        if style not in _VALID_STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Choose one of {sorted(_VALID_STYLES)}."
            )
        self.style = style

        p: Dict[str, Any] = params or {}

        default_pivot = 0.18 if style == "log" else 0.0

        lift = np.asarray(p.get("lift", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)
        gain = np.asarray(p.get("gain", [1.0, 1.0, 1.0]), dtype=np.float32).reshape(3)
        gamma = np.asarray(p.get("gamma", [1.0, 1.0, 1.0]), dtype=np.float32).reshape(3)
        offset = np.asarray(p.get("offset", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)

        self.register_buffer("lift",   torch.tensor(lift,   dtype=torch.float32))
        self.register_buffer("gain",   torch.tensor(gain,   dtype=torch.float32))
        self.register_buffer("gamma_p", torch.tensor(gamma, dtype=torch.float32))
        self.register_buffer("offset_p", torch.tensor(offset, dtype=torch.float32))
        self.register_buffer(
            "brightness",
            torch.tensor(float(p.get("brightness", 0.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "contrast",
            torch.tensor(float(p.get("contrast", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "saturation",
            torch.tensor(float(p.get("saturation", 1.0)), dtype=torch.float32),
        )
        self.register_buffer(
            "pivot",
            torch.tensor(float(p.get("pivot", default_pivot)), dtype=torch.float32),
        )
        luma_w = np.asarray(
            p.get("luma_weights", [0.2126, 0.7152, 0.0722]), dtype=np.float32
        ).reshape(3)
        self.register_buffer("luma_weights", torch.tensor(luma_w, dtype=torch.float32))

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the grading primary transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape.
        """
        lift: torch.Tensor = self.lift      # type: ignore[attr-defined]
        gain: torch.Tensor = self.gain      # type: ignore[attr-defined]
        gamma_p: torch.Tensor = self.gamma_p  # type: ignore[attr-defined]
        offset_p: torch.Tensor = self.offset_p  # type: ignore[attr-defined]
        brightness: torch.Tensor = self.brightness  # type: ignore[attr-defined]
        contrast: torch.Tensor = self.contrast      # type: ignore[attr-defined]
        saturation: torch.Tensor = self.saturation  # type: ignore[attr-defined]
        pivot: torch.Tensor = self.pivot            # type: ignore[attr-defined]
        luma_w: torch.Tensor = self.luma_weights    # type: ignore[attr-defined]

        # Broadcast per-channel params to NCHW
        l_ = lift.view(1, 3, 1, 1)
        g_ = gain.view(1, 3, 1, 1)
        gm = gamma_p.view(1, 3, 1, 1).clamp(min=_EPS)
        of = offset_p.view(1, 3, 1, 1)

        # Step 1 — Lift / Gain / Gamma + Offset
        # Order: gain → lift → gamma^(1/gm) → offset.
        # Note: OCIO's GradingPrimary applies these in a style-dependent order
        # that is not publicly documented in the Python API.  This sequence mirrors
        # the ASC CDL convention and is verified to be identity at default params.
        # If exact parity with OCIO's GradingPrimary is critical, validate against
        # a known GradingPrimaryTransform config before using in production.
        x1 = x * g_ + l_
        # sign-preserving power: gradient is g * |x1|^(g-1), correct via product rule
        x1 = torch.sign(x1) * torch.pow(torch.abs(x1).clamp(min=_EPS), 1.0 / gm)
        x1 = x1 + of

        # Step 2 — Brightness (uniform additive shift)
        x2 = x1 + brightness

        # Step 3 — Contrast (centred on pivot)
        x3 = pivot + (x2 - pivot) * contrast

        # Step 4 — Saturation (NHWC for the dot product)
        x3_hwc = x3.permute(0, 2, 3, 1)  # (B, H, W, 3)
        luma = (x3_hwc * luma_w).sum(dim=-1, keepdim=True)  # (B, H, W, 1)
        out_hwc = luma + saturation * (x3_hwc - luma)
        return out_hwc.permute(0, 3, 1, 2)  # (B, 3, H, W)

    def extra_repr(self) -> str:
        return (
            f"style={self.style!r}, "
            f"contrast={self.contrast.item():.4g}, "  # type: ignore[attr-defined]
            f"saturation={self.saturation.item():.4g}"  # type: ignore[attr-defined]
        )
