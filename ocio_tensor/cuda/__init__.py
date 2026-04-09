"""
ocio_tensor.cuda — CUDA kernel sources and JIT compilation utilities.

The CUDA extension is compiled on first import via
:func:`ocio_tensor.cuda.setup.load_lut3d_extension`.  Pre-compilation can
be triggered manually::

    python -m ocio_tensor.cuda.setup
"""
