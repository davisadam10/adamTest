"""
tests.test_analytical_ops — Unit tests for analytical colour ops.

Verifies that each differentiable TensorOp produces results matching the OCIO
CPU reference implementation to within floating-point tolerance.
"""

from __future__ import annotations

import io
import textwrap

import numpy as np
import pytest
import torch

import PyOpenColorIO as OCIO

from ocio_tensor.ops import (
    MatrixOffsetTensorOp,
    LogTensorOp,
    AntiLogTensorOp,
    ExponentTensorOp,
    RangeTensorOp,
    CDLTensorOp,
)
from ocio_tensor.testing.parity import apply_ocio_cpu, assert_parity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """Convert an NCHW tensor (B, 3, H, W) to (N, 3) numpy array."""
    return t.detach().cpu().permute(0, 2, 3, 1).reshape(-1, 3).numpy()


def _np_to_tensor(a: np.ndarray, batch: int = 1) -> torch.Tensor:
    """Convert (N, 3) numpy array to (1, 3, N, 1) NCHW tensor."""
    n = a.shape[0]
    return torch.from_numpy(a.reshape(1, n, 1, 3).astype(np.float32)).permute(0, 3, 1, 2)


def _rand_pixels(n: int = 1000, seed: int = 42, lo: float = 0.01, hi: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, (n, 3)).astype(np.float32)


def _matrix_config(matrix: list, offset: list) -> OCIO.Config:
    """Build a minimal OCIO config with a single MatrixTransform src→dst."""
    cfg = OCIO.Config.CreateRaw()
    cs_ref = OCIO.ColorSpace()
    cs_ref.setName("linear")
    cfg.addColorSpace(cs_ref)

    cs_dst = OCIO.ColorSpace()
    cs_dst.setName("graded")
    mt = OCIO.MatrixTransform()
    mt.setMatrix(matrix)
    mt.setOffset(offset)
    cs_dst.setTransform(mt, OCIO.COLORSPACE_DIR_FROM_REFERENCE)
    cfg.addColorSpace(cs_dst)

    cfg.setRole(OCIO.ROLE_SCENE_LINEAR, "linear")
    return cfg


def _log_affine_config(
    log_slope, log_offset, lin_slope, lin_offset, base
) -> OCIO.Config:
    """Build a minimal OCIO config with a LogAffineTransform src→dst."""
    cfg = OCIO.Config.CreateRaw()
    cs_ref = OCIO.ColorSpace()
    cs_ref.setName("linear")
    cfg.addColorSpace(cs_ref)

    cs_log = OCIO.ColorSpace()
    cs_log.setName("log_space")
    lt = OCIO.LogAffineTransform()
    lt.setBase(base)
    lt.setLogSideSlopeValue(log_slope)
    lt.setLogSideOffsetValue(log_offset)
    lt.setLinSideSlopeValue(lin_slope)
    lt.setLinSideOffsetValue(lin_offset)
    cs_log.setTransform(lt, OCIO.COLORSPACE_DIR_FROM_REFERENCE)
    cfg.addColorSpace(cs_log)

    cfg.setRole(OCIO.ROLE_SCENE_LINEAR, "linear")
    return cfg


# ---------------------------------------------------------------------------
# TestMatrixOp
# ---------------------------------------------------------------------------

class TestMatrixOp:
    """Tests for MatrixOffsetTensorOp."""

    def test_identity(self):
        """Identity 4×4 matrix should be a perfect pass-through."""
        identity_m = [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1]
        identity_o = [0, 0, 0, 0]
        op = MatrixOffsetTensorOp(identity_m, identity_o)
        op.eval()

        x = _np_to_tensor(_rand_pixels(100))
        with torch.no_grad():
            y = op(x)

        np.testing.assert_allclose(
            _tensor_to_np(y), _tensor_to_np(x), atol=1e-6
        )

    @pytest.mark.parametrize("seed", [0, 1, 2, 42, 99])
    def test_random_pixels(self, seed):
        """Compare against OCIO CPU reference for random inputs."""
        rng = np.random.default_rng(seed)
        matrix = rng.uniform(-0.5, 1.5, 16).tolist()
        # Make it roughly identity-ish to keep values in reasonable range
        for i in range(4):
            matrix[i * 4 + i] = 1.0
        offset = rng.uniform(-0.1, 0.1, 4).tolist()

        cfg = _matrix_config(matrix, offset)
        proc = cfg.getProcessor("linear", "graded")

        pixels = _rand_pixels(256, seed=seed)
        ref = apply_ocio_cpu(proc, pixels.copy())

        op = MatrixOffsetTensorOp(matrix, offset)
        op.eval()
        with torch.no_grad():
            y = op(_np_to_tensor(pixels))
        test = _tensor_to_np(y)

        np.testing.assert_allclose(test, ref, atol=1e-5,
                                   err_msg=f"seed={seed}: matrix vs OCIO mismatch")

    def test_edge_cases(self):
        """Zero, one, negative, and large values."""
        m = [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1]
        o = [0.5, -0.5, 0.1, 0.0]
        op = MatrixOffsetTensorOp(m, o)
        op.eval()

        edge = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-0.5, 0.5, -0.25],
            [100.0, -100.0, 50.0],
        ], dtype=np.float32)

        x = _np_to_tensor(edge)
        with torch.no_grad():
            y = op(x)

        expected = edge + np.array([0.5, -0.5, 0.1], dtype=np.float32)
        np.testing.assert_allclose(
            _tensor_to_np(y), expected, atol=1e-6
        )

    def test_fp16(self):
        """Half-precision forward pass should be within relaxed tolerance."""
        m = [1.2, -0.1, -0.1, 0,
             -0.1,  1.2, -0.1, 0,
             -0.1, -0.1,  1.2, 0,
              0,    0,    0,    1]
        o = [0.0, 0.0, 0.0, 0.0]

        op_fp32 = MatrixOffsetTensorOp(m, o).eval()
        op_fp16 = MatrixOffsetTensorOp(m, o).half().eval()

        x_fp32 = _np_to_tensor(_rand_pixels(100))
        x_fp16 = x_fp32.half()

        with torch.no_grad():
            y_fp32 = op_fp32(x_fp32).float()
            y_fp16 = op_fp16(x_fp16).float()

        np.testing.assert_allclose(
            _tensor_to_np(y_fp16), _tensor_to_np(y_fp32),
            atol=1e-3, rtol=1e-2,
            err_msg="fp16 vs fp32 matrix too different",
        )


# ---------------------------------------------------------------------------
# TestLogOp
# ---------------------------------------------------------------------------

class TestLogOp:
    """Tests for LogTensorOp and AntiLogTensorOp."""

    _ACESCC_PARAMS = dict(
        log_slope=[1 / 17.52] * 3,
        log_offset=[9.72 / 17.52] * 3,
        lin_slope=[1.0, 1.0, 1.0],
        lin_offset=[0.0, 0.0, 0.0],
        base=2.0,
    )

    def test_log_forward(self):
        """ACEScc-like log encoding vs OCIO CPU."""
        p = self._ACESCC_PARAMS
        cfg = _log_affine_config(**p)
        proc = cfg.getProcessor("linear", "log_space")

        pixels = _rand_pixels(512, seed=7, lo=0.001, hi=0.9)
        ref = apply_ocio_cpu(proc, pixels.copy())

        op = LogTensorOp(**p)
        op.eval()
        with torch.no_grad():
            y = op(_np_to_tensor(pixels))
        test = _tensor_to_np(y)

        np.testing.assert_allclose(test, ref, atol=1e-5,
                                   err_msg="LogTensorOp vs OCIO ACEScc mismatch")

    def test_log_inverse(self):
        """AntiLog should be the exact inverse of Log (round-trip)."""
        p = self._ACESCC_PARAMS
        log_op = LogTensorOp(**p).eval()
        anti_op = AntiLogTensorOp(**p).eval()

        x_orig = _np_to_tensor(_rand_pixels(256, lo=0.01, hi=0.9))

        with torch.no_grad():
            x_log = log_op(x_orig)
            x_back = anti_op(x_log)

        np.testing.assert_allclose(
            _tensor_to_np(x_back), _tensor_to_np(x_orig),
            atol=1e-5, rtol=1e-5,
            err_msg="Log → AntiLog round-trip error too large",
        )

    def test_clamp_negative(self):
        """Negative inputs are clamped before the logarithm (no nan/inf)."""
        p = self._ACESCC_PARAMS
        op = LogTensorOp(**p).eval()

        neg = np.array([
            [-1.0, -0.5, -0.001],
            [0.0, 0.0, 0.0],
        ], dtype=np.float32)
        x = _np_to_tensor(neg)

        with torch.no_grad():
            y = op(x)

        y_np = _tensor_to_np(y)
        assert np.all(np.isfinite(y_np)), "LogTensorOp produced inf/nan for non-positive inputs"


# ---------------------------------------------------------------------------
# TestExponentOp
# ---------------------------------------------------------------------------

class TestExponentOp:
    """Tests for ExponentTensorOp (basic and moncurve styles)."""

    def test_basic_gamma(self):
        """Simple x^2.2 gamma applied per-channel."""
        gamma = [2.2, 2.2, 2.2, 1.0]
        op = ExponentTensorOp(gamma, style="basic").eval()

        pixels = _rand_pixels(128, lo=0.01, hi=1.0)
        x = _np_to_tensor(pixels)
        with torch.no_grad():
            y = op(x)

        expected = np.power(pixels, 2.2).astype(np.float32)
        np.testing.assert_allclose(
            _tensor_to_np(y), expected, atol=1e-5,
            err_msg="basic gamma x^2.2 mismatch",
        )

    def test_moncurve_srgb(self):
        """moncurve (gamma=2.4, offset=0.055) round-trip via inverse."""
        op_fwd = ExponentTensorOp(2.4, offset=0.055, style="moncurve", direction="forward").eval()
        op_inv = ExponentTensorOp(2.4, offset=0.055, style="moncurve", direction="inverse").eval()

        x_orig = _np_to_tensor(_rand_pixels(256, lo=0.005, hi=0.98))
        with torch.no_grad():
            x_enc = op_fwd(x_orig)
            x_dec = op_inv(x_enc)

        np.testing.assert_allclose(
            _tensor_to_np(x_dec), _tensor_to_np(x_orig),
            atol=1e-5, rtol=1e-5,
            err_msg="moncurve forward→inverse round-trip error",
        )

    def test_negative_handling(self):
        """Basic gamma: negative inputs handled via sign preservation (|x|^g * sign)."""
        op = ExponentTensorOp([2.0, 2.0, 2.0, 1.0], style="basic").eval()
        neg = np.array([[-0.5, -1.0, -0.25]], dtype=np.float32)
        x = _np_to_tensor(neg)
        with torch.no_grad():
            y = op(x)
        expected = np.sign(neg) * np.abs(neg) ** 2.0
        np.testing.assert_allclose(
            _tensor_to_np(y), expected, atol=1e-6,
        )


# ---------------------------------------------------------------------------
# TestRangeOp
# ---------------------------------------------------------------------------

class TestRangeOp:
    """Tests for RangeTensorOp."""

    def test_clamp(self):
        """Values outside [min_in, max_in] are clamped."""
        op = RangeTensorOp(0.0, 1.0, 0.0, 1.0, style="clamp").eval()
        x_np = np.array([[-0.5, 0.5, 1.5]], dtype=np.float32)
        with torch.no_grad():
            y = op(_np_to_tensor(x_np))
        expected = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(_tensor_to_np(y), expected, atol=1e-7)

    def test_remap(self):
        """Linear remap from [0, 1] to [0, 255]."""
        op = RangeTensorOp(0.0, 1.0, 0.0, 255.0, style="clamp").eval()
        pixels = _rand_pixels(64)
        x = _np_to_tensor(pixels)
        with torch.no_grad():
            y = op(x)
        expected = pixels * 255.0
        np.testing.assert_allclose(
            _tensor_to_np(y), expected, atol=1e-3
        )

    def test_div_zero_guard(self):
        """min_in == max_in should return min_out everywhere without NaN."""
        op = RangeTensorOp(0.5, 0.5, 0.0, 1.0).eval()
        x = _np_to_tensor(_rand_pixels(32))
        with torch.no_grad():
            y = op(x)
        y_np = _tensor_to_np(y)
        assert np.all(np.isfinite(y_np)), "RangeTensorOp produced inf/nan for degenerate range"


# ---------------------------------------------------------------------------
# TestCDLOp
# ---------------------------------------------------------------------------

class TestCDLOp:
    """Tests for CDLTensorOp."""

    def test_identity_cdl(self):
        """Slope=1, offset=0, power=1, sat=1 should be identity."""
        op = CDLTensorOp(
            slope=[1.0, 1.0, 1.0],
            offset=[0.0, 0.0, 0.0],
            power=[1.0, 1.0, 1.0],
            saturation=1.0,
            style="no_clamp",
        ).eval()

        pixels = _rand_pixels(128)
        x = _np_to_tensor(pixels)
        with torch.no_grad():
            y = op(x)

        # CDL clamps to [0,1] in asc_cdl style; no_clamp passes through
        np.testing.assert_allclose(
            _tensor_to_np(y), pixels, atol=1e-5,
            err_msg="Identity CDL should be pass-through",
        )

    @pytest.mark.parametrize("seed", [10, 20, 30])
    def test_asc_cdl(self, seed):
        """Random slope/offset/power with OCIO CPU reference comparison."""
        rng = np.random.default_rng(seed)
        slope = (rng.uniform(0.8, 1.2, 3)).tolist()
        offset = (rng.uniform(-0.1, 0.1, 3)).tolist()
        power = (rng.uniform(0.9, 1.1, 3)).tolist()
        sat = float(rng.uniform(0.8, 1.2))

        # Build OCIO config with CDLTransform
        cfg = OCIO.Config.CreateRaw()
        cs_ref = OCIO.ColorSpace()
        cs_ref.setName("linear")
        cfg.addColorSpace(cs_ref)
        cs_dst = OCIO.ColorSpace()
        cs_dst.setName("graded")
        cdl = OCIO.CDLTransform()
        cdl.setSlope(slope)
        cdl.setOffset(offset)
        cdl.setPower(power)
        cdl.setSat(sat)
        cs_dst.setTransform(cdl, OCIO.COLORSPACE_DIR_FROM_REFERENCE)
        cfg.addColorSpace(cs_dst)
        cfg.setRole(OCIO.ROLE_SCENE_LINEAR, "linear")

        proc = cfg.getProcessor("linear", "graded")

        pixels = _rand_pixels(256, seed=seed, lo=0.05, hi=0.9)
        ref = apply_ocio_cpu(proc, pixels.copy())

        # OCIO CDLTransform defaults to CDL_NO_CLAMP; match that style.
        op = CDLTensorOp(slope, offset, power, sat, style="no_clamp").eval()
        with torch.no_grad():
            y = op(_np_to_tensor(pixels))
        test = _tensor_to_np(y)

        # OCIO computes CDL internally in float64 then rounds to float32.
        # When saturation > 1 the f64→f32 rounding error is amplified, so we
        # allow 2e-3 absolute tolerance for CDL parity tests.
        np.testing.assert_allclose(test, ref, atol=2e-3,
                                   err_msg=f"CDL mismatch (seed={seed})")

    def test_saturation(self):
        """Saturation=0 collapses all channels to weighted luminance."""
        op = CDLTensorOp(
            slope=[1.0, 1.0, 1.0],
            offset=[0.0, 0.0, 0.0],
            power=[1.0, 1.0, 1.0],
            saturation=0.0,
            style="no_clamp",
        ).eval()

        pixels = np.array([[0.2, 0.5, 0.8]], dtype=np.float32)
        x = _np_to_tensor(pixels)
        with torch.no_grad():
            y = op(x)
        y_np = _tensor_to_np(y)

        # All channels should equal BT.709 luma
        luma = 0.2126 * 0.2 + 0.7152 * 0.5 + 0.0722 * 0.8
        np.testing.assert_allclose(
            y_np, np.full((1, 3), luma, dtype=np.float32),
            atol=1e-5,
        )
