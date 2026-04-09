"""
ocio_tensor.extraction.base — Abstract base class for OCIO op extraction.

Defines the ``OpExtractor`` ABC and the ``UnsupportedOpModule`` sentinel that
acts as an identity pass-through when an OCIO op type has no differentiable
tensor implementation.
"""

from __future__ import annotations

import abc
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401

__all__ = ["OpExtractor", "UnsupportedOpModule"]


class UnsupportedOpModule(nn.Module):
    """Identity sentinel for OCIO ops with no tensor implementation.

    Acts as a no-op pass-through in the forward pass.  A ``UserWarning``
    is stored as the ``warning_message`` attribute and issued at construction
    time so that callers are notified of the unsupported op type.

    Parameters
    ----------
    op_type_name:
        Human-readable name of the unsupported OCIO op type (e.g.
        ``'GradingRGBCurveTransform'``).
    details:
        Optional additional context (e.g. parameter values) included in
        the warning message.

    Attributes
    ----------
    op_type_name : str
        The name passed at construction time.
    warning_message : str
        The full warning string that was issued.

    Examples
    --------
    >>> op = UnsupportedOpModule('SomeUnknownOp')
    >>> x = torch.rand(1, 3, 8, 8)
    >>> torch.allclose(op(x), x)
    True
    """

    def __init__(self, op_type_name: str, details: str = "") -> None:
        super().__init__()
        self.op_type_name = op_type_name
        msg_parts = [
            f"ocio_tensor: op type {op_type_name!r} has no differentiable "
            "tensor implementation and will be replaced by an identity "
            "pass-through."
        ]
        if details:
            msg_parts.append(f"Details: {details}")
        self.warning_message: str = " ".join(msg_parts)
        warnings.warn(self.warning_message, UserWarning, stacklevel=2)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return *x* unchanged (identity pass-through).

        Parameters
        ----------
        x:
            Input tensor of any shape.

        Returns
        -------
        torch.Tensor
            The same tensor object passed in.
        """
        return x

    def extra_repr(self) -> str:
        return f"op_type={self.op_type_name!r}, [UNSUPPORTED → identity]"


class OpExtractor(abc.ABC):
    """Abstract base class for OCIO op descriptor extraction strategies.

    Concrete sub-classes implement ``extract`` for a specific OCIO API version
    or introspection strategy.  The returned list of ``nn.Module`` objects
    follows the original OCIO transform order and is suitable for direct
    construction of a ``torch.nn.Sequential`` pipeline.

    Each unsupported op type should be represented by an
    :class:`UnsupportedOpModule` sentinel rather than being silently skipped,
    so that the pipeline remains structurally correct even when an op cannot
    be differentiated.
    """

    @abc.abstractmethod
    def extract(self, processor: "OCIO.Processor") -> list[nn.Module]:
        """Extract an ordered list of ``nn.Module`` TensorOps from *processor*.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance (not yet CPU-optimised).

        Returns
        -------
        list[nn.Module]
            Ordered list of differentiable ``nn.Module`` ops.  Unsupported op
            types are represented by :class:`UnsupportedOpModule` sentinels.
        """
