"""
ocio_tensor/cuda/setup.py — JIT compilation helper for the tetrahedral LUT
CUDA extension.

Provides :func:`load_lut3d_extension` which is called at package import time
by ``ocio_tensor.ops.lut3d_cuda``.  It can also be invoked directly to
pre-compile the extension::

    python -c "from ocio_tensor.cuda.setup import load_lut3d_extension; m = load_lut3d_extension()"
"""

from __future__ import annotations

import logging
import os
import warnings
from types import ModuleType
from typing import Optional

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_lut3d_extension() -> Optional[ModuleType]:
    """JIT-compile the tetrahedral LUT3D CUDA extension.

    Locates ``lut3d_kernel.cu`` relative to this file's directory, compiles
    it with ``torch.utils.cpp_extension.load``, and returns the resulting
    module.

    Returns
    -------
    module or None
        The compiled extension module, or ``None`` if compilation fails or
        CUDA is not available.

    Notes
    -----
    The compiled artefacts are cached in the default ``torch`` build directory
    (``~/.cache/torch_extensions/…`` on Linux) so subsequent calls are fast.
    """
    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            warnings.warn(
                "CUDA LUT3D extension unavailable: no CUDA device found.",
                stacklevel=2,
            )
            return None

        from torch.utils.cpp_extension import load  # noqa: PLC0415

        # Locate the kernel source relative to this file.
        _here = os.path.dirname(os.path.abspath(__file__))
        kernel_path = os.path.join(_here, "lut3d_kernel.cu")

        if not os.path.isfile(kernel_path):
            warnings.warn(
                f"CUDA LUT3D extension unavailable: kernel source not found at "
                f"{kernel_path!r}.",
                stacklevel=2,
            )
            return None

        log.debug("Compiling lut3d_cuda from %s …", kernel_path)

        module = load(
            name="lut3d_cuda",
            sources=[kernel_path],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                # Allow relaxed maths for speed; safe for colour transforms.
                "-ftz=true",
            ],
            extra_cflags=["-O3"],
            verbose=log.isEnabledFor(logging.DEBUG),
        )

        log.info("lut3d_cuda CUDA extension compiled and loaded successfully.")
        return module

    except Exception as exc:  # pylint: disable=broad-except
        warnings.warn(
            f"CUDA LUT3D extension unavailable: {exc}",
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Allow ``python setup.py`` invocation for manual pre-compilation.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    ext = load_lut3d_extension()
    if ext is not None:
        print(f"Extension loaded: {ext}")
    else:
        print("Extension could not be compiled (see warnings above).")
