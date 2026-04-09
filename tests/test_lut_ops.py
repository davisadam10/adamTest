"""
tests.test_lut_ops — Unit tests for Lut1DTensorOp and Lut3DTensorOp.

Verifies correct interpolation, edge-value handling, and shape correctness
for both 1-D and 3-D LUT implementations.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ocio_tensor.ops import Lut1DTensorOp, Lut3DTensorOp, Lut3DTensorOpCUDA

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _np_to_nchw(a: np.ndarray, batch: int = 1) -> torch.Tensor:
    """Convert (N, 3) numpy array to (1, 3, N, 1) NCHW tensor."""
    n = a.shape[0]
    return torch.from_numpy(
        a.reshape(1, n, 1, 3).astype(np.float32)
    ).permute(0, 3, 1, 2)


def _nchw_to_np(t: torch.Tensor) -> np.ndarray:
    """Convert (B, 3, H, W) tensor to (N, 3) numpy array."""
    return t.detach().cpu().permute(0, 2, 3, 1).reshape(-1, 3).numpy()


def _identity_lut1d(n: int) -> np.ndarray:
    """1-D identity LUT: output equals input (linear ramp)."""
    return np.linspace(0.0, 1.0, n, dtype=np.float32)


def _identity_lut3d(size: int) -> np.ndarray:
    """3-D identity LUT of shape (size**3 * 3,) in OCIO B-G-R-outer ordering."""
    flat = []
    for b in range(size):
        bv = b / (size - 1)
        for g in range(size):
            gv = g / (size - 1)
            for r in range(size):
                rv = r / (size - 1)
                flat.extend([rv, gv, bv])
    return np.array(flat, dtype=np.float32)


# ---------------------------------------------------------------------------
# TestLut1DOp
# ---------------------------------------------------------------------------

class TestLut1DOp:
    """Tests for Lut1DTensorOp."""

    def test_identity_lut(self):
        """Identity 1-D LUT should be an exact pass-through."""
        lut = _identity_lut1d(256)
        op = Lut1DTensorOp(lut, input_min=0.0, input_max=1.0).eval()

        pixels = np.random.default_rng(0).uniform(0.0, 1.0, (512, 3)).astype(np.float32)
        x = _np_to_nchw(pixels)
        with torch.no_grad():
            y = op(x)

        np.testing.assert_allclose(
            _nchw_to_np(y), pixels, atol=1e-5,
            err_msg="Identity 1D LUT is not a pass-through",
        )

    def test_gamma_lut(self):
        """1-D LUT encoding sRGB gamma (x^2.2) should match numpy reference."""
        n = 1024
        lut_x = np.linspace(0.0, 1.0, n, dtype=np.float32)
        # sRGB approximation: y = x^2.2
        lut_y = np.power(lut_x, 2.2).astype(np.float32)

        op = Lut1DTensorOp(lut_y, input_min=0.0, input_max=1.0).eval()

        # Test on a range of values
        pixels = np.linspace(0.01, 0.99, 64).reshape(-1, 1).repeat(3, axis=1).astype(np.float32)
        x = _np_to_nchw(pixels)
        with torch.no_grad():
            y = op(x)

        expected = np.power(pixels, 2.2).astype(np.float32)
        # Linear interpolation introduces some error vs the true gamma
        np.testing.assert_allclose(
            _nchw_to_np(y), expected, atol=1e-3,
            err_msg="Gamma 1D LUT mismatch (linear interp error too large)",
        )

    def test_edge_values(self):
        """Inputs at 0, 1, and slightly out of range should not produce NaN."""
        lut = _identity_lut1d(64)
        op = Lut1DTensorOp(lut, input_min=0.0, input_max=1.0).eval()

        edge = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-0.1, 0.5, 1.1],  # slightly out of range
            [0.0001, 0.9999, 0.5],
        ], dtype=np.float32)

        x = _np_to_nchw(edge)
        with torch.no_grad():
            y = op(x)

        y_np = _nchw_to_np(y)
        assert np.all(np.isfinite(y_np)), "Lut1DTensorOp produced inf/nan for edge inputs"

    def test_shape_preserved(self):
        """Output shape should match input shape (B, 3, H, W)."""
        lut = _identity_lut1d(256)
        op = Lut1DTensorOp(lut).eval()

        for shape in [(1, 3, 8, 8), (2, 3, 4, 16), (4, 3, 1, 1)]:
            x = torch.rand(*shape)
            with torch.no_grad():
                y = op(x)
            assert y.shape == torch.Size(shape), f"Shape mismatch for input {shape}"


# ---------------------------------------------------------------------------
# TestLut3DTrilinear
# ---------------------------------------------------------------------------

class TestLut3DTrilinear:
    """Tests for Lut3DTensorOp (trilinear interpolation)."""

    def test_identity_lut(self):
        """2×2×2 identity LUT should produce exact pass-through."""
        lut = _identity_lut3d(2)
        op = Lut3DTensorOp(lut, size=2).eval()

        pixels = np.random.default_rng(1).uniform(0.0, 1.0, (64, 3)).astype(np.float32)
        x = _np_to_nchw(pixels)
        with torch.no_grad():
            y = op(x)

        np.testing.assert_allclose(
            _nchw_to_np(y), pixels.clip(0, 1), atol=1e-5,
            err_msg="2x2x2 identity 3D LUT is not a pass-through",
        )

    def test_17cube_lut(self):
        """17^3 random LUT: output shape and value finiteness."""
        rng = np.random.default_rng(42)
        lut = rng.uniform(0.0, 1.0, 17**3 * 3).astype(np.float32)
        op = Lut3DTensorOp(lut, size=17).eval()

        pixels = rng.uniform(0.0, 1.0, (128, 3)).astype(np.float32)
        x = _np_to_nchw(pixels)
        with torch.no_grad():
            y = op(x)

        y_np = _nchw_to_np(y)
        assert y_np.shape == pixels.shape, "Output shape mismatch"
        assert np.all(np.isfinite(y_np)), "17^3 LUT produced inf/nan"

    def test_coordinate_mapping(self):
        """R=1,G=0,B=0 should map to the [1,0,0] corner of the LUT."""
        # Build a LUT where each RGB input maps to a known colour.
        # At the (r=1, g=0, b=0) corner we set output = (0.9, 0.1, 0.1)
        # At all other corners: identity
        size = 2
        lut = _identity_lut3d(size).copy()

        # OCIO ordering: b*size*size + g*size + r → flat index
        # r=1, g=0, b=0 → flat_pixel_index = 0*4 + 0*2 + 1 = 1
        # Each pixel stores (R, G, B), so bytes at: 1*3, 1*3+1, 1*3+2
        r_idx = 1  # r=1, g=0, b=0 → flat pixel index 1
        lut[r_idx * 3 + 0] = 0.9
        lut[r_idx * 3 + 1] = 0.1
        lut[r_idx * 3 + 2] = 0.1

        op = Lut3DTensorOp(lut, size=2).eval()

        pixel = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        x = _np_to_nchw(pixel)
        with torch.no_grad():
            y = op(x)

        y_np = _nchw_to_np(y)
        np.testing.assert_allclose(
            y_np, np.array([[0.9, 0.1, 0.1]], dtype=np.float32), atol=1e-5,
            err_msg="LUT corner coordinate mapping incorrect",
        )

    def test_out_of_range_clamped(self):
        """Inputs outside [0, 1] are clamped before LUT lookup (no NaN)."""
        lut = _identity_lut3d(4)
        op = Lut3DTensorOp(lut, size=4).eval()

        edge = np.array([
            [-0.5, 0.5, 1.5],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, -1.0, 3.0],
        ], dtype=np.float32)

        x = _np_to_nchw(edge)
        with torch.no_grad():
            y = op(x)

        y_np = _nchw_to_np(y)
        assert np.all(np.isfinite(y_np)), "Out-of-range input produced inf/nan"
        assert np.all(y_np >= 0.0) and np.all(y_np <= 1.0), (
            "Clamped LUT output should be in [0, 1]"
        )

    def test_shape_preserved(self):
        """Output shape should match input shape."""
        lut = _identity_lut3d(4)
        op = Lut3DTensorOp(lut, size=4).eval()

        for shape in [(1, 3, 8, 8), (2, 3, 4, 4)]:
            x = torch.rand(*shape).clamp(0, 1)
            with torch.no_grad():
                y = op(x)
            assert y.shape == torch.Size(shape)


# ---------------------------------------------------------------------------
# TestLut3DCUDAFallback
# ---------------------------------------------------------------------------

class TestLut3DCUDAFallback:
    """Tests for Lut3DTensorOpCUDA (with trilinear fallback on CPU)."""

    def test_cuda_matches_trilinear(self):
        """When CUDA unavailable (CPU), Lut3DTensorOpCUDA matches Lut3DTensorOp."""
        rng = np.random.default_rng(7)
        lut = rng.uniform(0.0, 1.0, 8**3 * 3).astype(np.float32)

        op_cpu = Lut3DTensorOp(lut, size=8).eval()
        op_cuda_cls = Lut3DTensorOpCUDA(lut, size=8).eval()

        pixels = rng.uniform(0.0, 1.0, (64, 3)).astype(np.float32)
        x = _np_to_nchw(pixels)

        with torch.no_grad():
            y_cpu = op_cpu(x)
            y_cuda_cls = op_cuda_cls(x)  # falls back to trilinear on CPU

        np.testing.assert_allclose(
            _nchw_to_np(y_cuda_cls), _nchw_to_np(y_cpu),
            atol=1e-5,
            err_msg="Lut3DTensorOpCUDA (fallback) doesn't match Lut3DTensorOp",
        )

    @requires_cuda
    def test_cuda_device(self):
        """On CUDA, output should be on CUDA and match CPU reference."""
        rng = np.random.default_rng(8)
        lut = rng.uniform(0.0, 1.0, 4**3 * 3).astype(np.float32)

        op_cpu = Lut3DTensorOp(lut, size=4).eval()
        op_cuda = Lut3DTensorOpCUDA(lut, size=4).cuda().eval()

        pixels = rng.uniform(0.0, 1.0, (32, 3)).astype(np.float32)
        x_cpu = _np_to_nchw(pixels)
        x_cuda = x_cpu.cuda()

        with torch.no_grad():
            y_cpu = op_cpu(x_cpu)
            y_cuda = op_cuda(x_cuda).cpu()

        np.testing.assert_allclose(
            _nchw_to_np(y_cuda), _nchw_to_np(y_cpu),
            atol=1e-4,
            err_msg="CUDA vs CPU LUT mismatch",
        )
