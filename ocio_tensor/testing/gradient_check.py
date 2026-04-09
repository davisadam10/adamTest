"""
ocio_tensor.testing.gradient_check — Gradient-correctness helpers using autograd.gradcheck.

Both :func:`gradcheck_op` and :func:`gradcheck_pipeline` convert the module to
double precision, generate random ``requires_grad=True`` inputs, and call
:func:`torch.autograd.gradcheck`.  They return ``True`` on success and re-raise
the ``RuntimeError`` emitted by gradcheck on failure.

Typical usage inside a pytest test::

    from ocio_tensor.testing.gradient_check import gradcheck_op
    from ocio_tensor.ops import LogTensorOp

    def test_log_gradcheck():
        op = LogTensorOp([1,1,1], [0,0,0], [1,1,1], [0,0,0], base=2.0)
        assert gradcheck_op(op)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ocio_tensor.processor import TensorProcessor

__all__ = ["gradcheck_op", "gradcheck_pipeline"]


def gradcheck_op(
    op: nn.Module,
    shape: tuple = (1, 3, 4, 4),
    eps: float = 1e-6,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    device: str = "cpu",
) -> bool:
    """Run :func:`torch.autograd.gradcheck` on a single TensorOp.

    The op is converted to double precision and evaluated on a random input
    with ``requires_grad=True``.  Numerical Jacobians are compared against the
    analytical Jacobians from autograd.

    Parameters
    ----------
    op:
        A differentiable ``nn.Module`` (a TensorOp).
    shape:
        Input tensor shape (default ``(1, 3, 4, 4)`` — one image, 3 channels,
        4×4 spatial, small for speed).
    eps:
        Finite-difference step size passed to ``gradcheck``.
    atol:
        Absolute tolerance for Jacobian comparison.
    rtol:
        Relative tolerance for Jacobian comparison.
    device:
        Device to use (default ``'cpu'``; CUDA is not required).

    Returns
    -------
    bool
        ``True`` if all Jacobian elements agree within tolerances.

    Raises
    ------
    RuntimeError
        Propagated from ``torch.autograd.gradcheck`` on failure.
    """
    # Convert op to double precision for numerical stability
    op_d = op.double().to(device)
    op_d.eval()

    # Generate a random input in a "safe" range for most ops (avoid exact zeros
    # for log ops, avoid negatives for pure power ops, etc.).  A small positive
    # offset keeps most ops well away from discontinuities.
    x = torch.rand(*shape, dtype=torch.float64, device=device) * 0.5 + 0.1
    x.requires_grad_(True)

    return torch.autograd.gradcheck(
        op_d,
        (x,),
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=True,
    )


def gradcheck_pipeline(
    tensor_processor: "TensorProcessor",
    shape: tuple = (1, 3, 4, 4),
    eps: float = 1e-6,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> bool:
    """Run :func:`torch.autograd.gradcheck` on a full ``TensorProcessor`` pipeline.

    Converts the entire pipeline to double precision and checks the gradient of
    the pipeline output with respect to the input image tensor.

    Parameters
    ----------
    tensor_processor:
        A :class:`~ocio_tensor.processor.TensorProcessor` instance.
    shape:
        Input tensor shape (default ``(1, 3, 4, 4)``).
    eps:
        Finite-difference step size.
    atol:
        Absolute tolerance.
    rtol:
        Relative tolerance.

    Returns
    -------
    bool
        ``True`` if all Jacobians agree within tolerances.

    Raises
    ------
    RuntimeError
        Propagated from ``torch.autograd.gradcheck`` on failure.
    """
    # Convert pipeline to fp64
    pipeline_d = tensor_processor.pipeline.double()
    pipeline_d.eval()

    x = torch.rand(*shape, dtype=torch.float64) * 0.5 + 0.1
    x.requires_grad_(True)

    return torch.autograd.gradcheck(
        pipeline_d,
        (x,),
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=True,
    )
