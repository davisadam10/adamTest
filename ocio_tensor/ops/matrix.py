"""
ocio_tensor.ops.matrix — Differentiable 4×4 matrix + offset colour transform.

Implements the OCIO ``MatrixTransform`` op as an ``nn.Module``.  The 4×4
matrix and 4-element offset are stored as non-trainable float32 buffers so
that the tensors live on the correct device and participate in autograd graphs
when the module is moved to CUDA.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn


class MatrixOffsetTensorOp(nn.Module):
    """Differentiable 4×4 matrix + offset colour transform.

    Applies the affine transform::

        out = x @ M.T + b

    where ``M`` is a 4×4 matrix and ``b`` is a 4-element offset vector.
    The transform is applied per-pixel in NCHW layout; if the input has only
    3 channels it is temporarily padded to 4 for the matrix multiply and the
    4th output channel is discarded.

    Parameters
    ----------
    matrix:
        16-element sequence (row-major) or ``(4, 4)`` array representing the
        colour matrix.  Stored as a ``(4, 4)`` float32 buffer.
    offset:
        4-element sequence representing the additive offset applied after the
        matrix multiply.  Stored as a ``(4,)`` float32 buffer.

    Examples
    --------
    >>> import torch
    >>> op = MatrixOffsetTensorOp([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], [0,0,0,0])
    >>> x = torch.rand(1, 3, 8, 8)
    >>> y = op(x)
    >>> y.shape
    torch.Size([1, 3, 8, 8])
    """

    is_invertible = True

    def __init__(
        self,
        matrix: Union[list, np.ndarray],
        offset: Union[list, np.ndarray],
    ) -> None:
        super().__init__()

        m = np.asarray(matrix, dtype=np.float32).reshape(4, 4)
        b = np.asarray(offset, dtype=np.float32).reshape(4)

        self.register_buffer("matrix", torch.tensor(m, dtype=torch.float32))
        self.register_buffer("offset", torch.tensor(b, dtype=torch.float32))

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the matrix-offset transform to *x*.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, C, H, W)`` where ``C`` is 3 or 4.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape as *x*.
        """
        B, C, H, W = x.shape
        needs_pad = C == 3

        # (B, C, H, W) → (B, H, W, C)
        x_hwc = x.permute(0, 2, 3, 1)

        if needs_pad:
            # Pad channel dim to 4 with zeros.
            # OCIO's applyRGB processes 3-channel data by applying only the 3×3
            # submatrix of M plus the 3-element offset — the 4th (alpha) column of
            # M is effectively ignored for RGB-only inputs.  Padding with 0 matches
            # this: M[i,3]*0 = 0, so the 4th column never contributes to the RGB
            # output regardless of its values.  Do NOT change this to ones without
            # also masking the 4th column of M, or results will diverge from OCIO.
            pad = x_hwc.new_zeros(B, H, W, 1)
            x_hwc = torch.cat([x_hwc, pad], dim=-1)

        # Broadcast matrix multiply: (..., 4) @ (4, 4).T → (..., 4)
        out_hwc = x_hwc @ self.matrix.T + self.offset  # type: ignore[operator]

        if needs_pad:
            out_hwc = out_hwc[..., :3]

        # (B, H, W, C) → (B, C, H, W)
        return out_hwc.permute(0, 3, 1, 2)

    def inverse(self) -> "MatrixOffsetTensorOp":
        """Return a new MatrixOffsetTensorOp that is the mathematical inverse."""
        M = self.matrix.cpu().numpy()      # (4, 4)
        b = self.offset.cpu().numpy()      # (4,)
        M_inv = np.linalg.inv(M)
        b_inv = -(M_inv @ b)
        return MatrixOffsetTensorOp(M_inv.flatten().tolist(), b_inv.tolist())

    def extra_repr(self) -> str:
        return f"matrix=({self.matrix.shape[0]}×{self.matrix.shape[1]})"
