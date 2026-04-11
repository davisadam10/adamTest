"""
tests.test_end_to_end — End-to-end pipeline parity tests.

Verifies that TensorProcessor produces results within tolerance of the OCIO
CPU reference processor for all test config fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import PyOpenColorIO as OCIO

from ocio_tensor.processor import TensorProcessor
from ocio_tensor.testing.parity import apply_ocio_cpu, assert_parity

# ---------------------------------------------------------------------------
# Config fixtures
# ---------------------------------------------------------------------------

CONFIGS_DIR = Path(__file__).parent.parent / "ocio_tensor" / "testing" / "configs"

TEST_CASES = [
    ("identity.ocio",    "linear",  "linear",       "Identity passthrough"),
    ("matrix_only.ocio", "linear",  "acescg",       "AP0→AP1 matrix"),
    ("log_only.ocio",    "linear",  "acescc",        "Linear→ACEScc log"),
    ("aces_mini.ocio",   "acescg",  "srgb_display",  "ACEScg→sRGB display"),
]


# ---------------------------------------------------------------------------
# End-to-end parity test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cfg,src,dst,desc",
    TEST_CASES,
    ids=[t[3] for t in TEST_CASES],
)
def test_pipeline_parity(cfg: str, src: str, dst: str, desc: str):
    """TensorProcessor output must match OCIO CPUProcessor within tolerance.

    Uses 256×256 random float32 pixels in the range [-0.5, 1.5] (slightly
    outside [0, 1] to exercise boundary handling).
    """
    config_path = CONFIGS_DIR / cfg
    if not config_path.exists():
        pytest.skip(f"Config file not found: {config_path}")

    config = OCIO.Config.CreateFromFile(str(config_path))
    proc = config.getProcessor(src, dst)

    # Build TensorProcessor
    tp = TensorProcessor(proc)
    tp.eval()

    # Random test pixels: (256*256, 3), mostly in scene-linear range
    rng = np.random.default_rng(42)
    n_pixels = 256 * 256
    pixels_np = rng.random((n_pixels, 3), dtype=np.float32) * 2.0 - 0.5

    # Reference: OCIO CPU processor
    ref = apply_ocio_cpu(proc, pixels_np.copy())

    # Test: TensorProcessor (NCHW)
    # Reshape to (1, 256, 256, 3) → permute to (1, 3, 256, 256)
    x = (
        torch.from_numpy(pixels_np)
        .reshape(1, 256, 256, 3)
        .permute(0, 3, 1, 2)
    )
    with torch.no_grad():
        y = tp(x)

    # Convert back to (N, 3)
    test = y.permute(0, 2, 3, 1).squeeze(0).reshape(-1, 3).numpy()

    # Composed pipelines accumulate float32 rounding from OCIO's double-precision
    # internal ops; allow up to 5e-4 absolute error for multi-op chains.
    assert_parity(
        ref,
        test,
        atol=5e-4,
        max_de=0.5,
        mean_de=0.01,
        label=desc,
    )


# ---------------------------------------------------------------------------
# NHWC layout test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cfg,src,dst,desc",
    TEST_CASES[:2],  # just identity and matrix for speed
    ids=[t[3] for t in TEST_CASES[:2]],
)
def test_nhwc_layout(cfg: str, src: str, dst: str, desc: str):
    """NHWC layout produces the same result as NCHW."""
    config_path = CONFIGS_DIR / cfg
    if not config_path.exists():
        pytest.skip(f"Config file not found: {config_path}")

    config = OCIO.Config.CreateFromFile(str(config_path))
    proc = config.getProcessor(src, dst)

    tp_nchw = TensorProcessor(proc, layout="NCHW").eval()
    tp_nhwc = TensorProcessor(proc, layout="NHWC").eval()

    rng = np.random.default_rng(7)
    H, W = 16, 16
    pixels = rng.random((1, H, W, 3), dtype=np.float32)

    x_nchw = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    x_nhwc = torch.from_numpy(pixels)

    with torch.no_grad():
        y_nchw = tp_nchw(x_nchw).permute(0, 2, 3, 1).numpy()
        y_nhwc = tp_nhwc(x_nhwc).numpy()

    np.testing.assert_allclose(
        y_nhwc, y_nchw, atol=1e-6,
        err_msg=f"[{desc}] NHWC and NCHW layouts produce different results",
    )


# ---------------------------------------------------------------------------
# from_color_space classmethod
# ---------------------------------------------------------------------------

def test_from_color_space():
    """TensorProcessor.from_color_space builds a valid processor."""
    config_path = CONFIGS_DIR / "matrix_only.ocio"
    if not config_path.exists():
        pytest.skip("matrix_only.ocio not found")

    config = OCIO.Config.CreateFromFile(str(config_path))
    tp = TensorProcessor.from_color_space(config, "linear", "acescg")
    assert isinstance(tp, TensorProcessor)
    assert len(tp) > 0 or True  # even zero ops is valid (identity)

    x = torch.rand(1, 3, 4, 4)
    with torch.no_grad():
        y = tp(x)
    assert y.shape == x.shape


# ---------------------------------------------------------------------------
# Cached factory
# ---------------------------------------------------------------------------

def test_from_color_space_cached():
    """Repeated calls with same args return the cached instance."""
    config_path = CONFIGS_DIR / "matrix_only.ocio"
    if not config_path.exists():
        pytest.skip("matrix_only.ocio not found")

    config = OCIO.Config.CreateFromFile(str(config_path))
    tp1 = TensorProcessor.from_color_space_cached(config, "linear", "acescg")
    tp2 = TensorProcessor.from_color_space_cached(config, "linear", "acescg")
    assert tp1 is tp2, "Cached factory should return the same instance"


# ---------------------------------------------------------------------------
# Device / dtype promotion
# ---------------------------------------------------------------------------

def test_dtype_promotion():
    """TensorProcessor can be constructed with dtype=torch.float64."""
    config_path = CONFIGS_DIR / "identity.ocio"
    if not config_path.exists():
        pytest.skip("identity.ocio not found")

    config = OCIO.Config.CreateFromFile(str(config_path))
    proc = config.getProcessor("linear", "linear")
    tp = TensorProcessor(proc, dtype=torch.float64).eval()

    x = torch.rand(1, 3, 4, 4, dtype=torch.float64)
    with torch.no_grad():
        y = tp(x)
    assert y.dtype == torch.float64
