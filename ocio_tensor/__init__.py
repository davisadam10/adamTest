"""
ocio_tensor — Differentiable PyTorch wrappers for OpenColorIO color processors.

This package converts an OpenColorIO ``Processor`` (or ``CPUProcessor``) into a
``torch.nn.Module`` pipeline whose forward pass is fully differentiable and runs
on any PyTorch-supported device (CPU or CUDA).  Gradients flow back through every
op—matrix multiplications, log/power curves, 3-D LUT trilinear interpolation,
CDL, etc.—so the pipeline can participate in gradient-based optimisation loops.

Usage::

    import PyOpenColorIO as OCIO
    import ocio_tensor

    config = OCIO.Config.CreateFromEnv()
    proc = config.getProcessor("ACEScg", "sRGB")
    tp = ocio_tensor.TensorProcessor(proc)  # builds nn.Module pipeline

    x = torch.rand(1, 3, 1080, 1920, device="cuda")
    y = tp(x)        # differentiable forward pass
    y.mean().backward()  # gradients flow back through all ops

The ``get_extractor`` helper selects the best available extraction strategy
automatically: OCIO 2.6+ native descriptors when present, a legacy fallback
otherwise.
"""

from .processor import TensorProcessor
from .extraction import get_extractor

__all__ = [
    "TensorProcessor",
    "get_extractor",
]
