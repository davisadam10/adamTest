"""
ocio_tensor.extraction — Strategy layer for extracting OCIO ops as nn.Modules.

Two concrete extraction strategies are provided:

* :class:`NativeExtractor` — uses the OCIO 2.6+ ``Processor.getOpDescriptors()``
  API (Track A) to iterate typed op data without CPU-side baking.  Returns a
  list of ``nn.Module`` TensorOps directly.
* :class:`LegacyExtractor` — walks ``processor.createGroupTransform()`` and
  dispatches each OCIO transform object to the corresponding ``nn.Module``
  TensorOp.  Uses GPU shader descriptor textures to extract raw LUT data.

:func:`get_extractor` auto-detects which strategy is available at runtime.
"""

from __future__ import annotations

# Re-export from sub-modules so consumers can import from either
# ``ocio_tensor.extraction`` or ``ocio_tensor.extraction.base`` etc.

from .base import OpExtractor, UnsupportedOpModule          # noqa: F401
from .legacy import LegacyExtractor                         # noqa: F401
from .native import NativeExtractor                         # noqa: F401


def get_extractor() -> OpExtractor:
    """Return the best available :class:`OpExtractor` for the installed OCIO.

    Probes ``PyOpenColorIO.Processor`` for the ``getOpDescriptors`` attribute
    introduced in OCIO 2.6.  When present a :class:`NativeExtractor` is
    returned; otherwise a :class:`LegacyExtractor` is returned.

    The returned extractor's :meth:`~OpExtractor.extract` method accepts a
    ``PyOpenColorIO.Processor`` and returns a list of ``torch.nn.Module``
    TensorOps in transform order.

    Returns
    -------
    OpExtractor
        A ready-to-use extractor instance.
    """
    try:
        import PyOpenColorIO as OCIO  # noqa: F811
        if hasattr(OCIO.Processor, "getOpDescriptors"):
            return NativeExtractor()
    except ImportError:
        pass
    return LegacyExtractor()


__all__ = [
    "OpExtractor",
    "UnsupportedOpModule",
    "NativeExtractor",
    "LegacyExtractor",
    "get_extractor",
]
