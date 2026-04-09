"""
tests.test_gradients — Gradient correctness via torch.autograd.gradcheck.

Each op is converted to double precision and gradcheck is run to verify that
the analytical Jacobian (autograd) matches the numerical Jacobian (finite
differences).

End-to-end pipeline gradient checks are parameterised over the simpler
configs that don't require LUT data (identity and matrix).
"""

from __future__ import annotations

from pathlib import Path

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
    Lut1DTensorOp,
    Lut3DTensorOp,
)
from ocio_tensor.processor import TensorProcessor
from ocio_tensor.testing.gradient_check import gradcheck_op, gradcheck_pipeline

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

CONFIGS_DIR = Path(__file__).parent.parent / "ocio_tensor" / "testing" / "configs"

TEST_CASES = [
    ("identity.ocio",    "scene_linear", "scene_linear", "Identity passthrough"),
    ("matrix_only.ocio", "scene_linear", "acescg",       "AP0→AP1 matrix"),
    ("log_only.ocio",    "scene_linear", "acescc",        "Linear→ACEScc log"),
    ("aces_mini.ocio",   "acescg",       "srgb_display",  "ACEScg→sRGB display"),
]

# Small spatial size for speed in gradcheck
_GRADCHECK_SHAPE = (1, 3, 2, 2)


# ---------------------------------------------------------------------------
# Per-op gradient tests
# ---------------------------------------------------------------------------

class TestGradientsPerOp:
    """Gradient correctness for individual TensorOps."""

    def test_matrix_gradcheck(self):
        """MatrixOffsetTensorOp: analytical Jacobian matches finite differences."""
        m = [1.2, 0.1, -0.1, 0,
             -0.1, 1.1,  0.0, 0,
              0.0, 0.0,  0.9, 0,
              0,   0,    0,   1]
        o = [0.05, -0.02, 0.01, 0.0]
        op = MatrixOffsetTensorOp(m, o)
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_log_gradcheck(self):
        """LogTensorOp: gradcheck with ACEScc-like params."""
        op = LogTensorOp(
            log_slope=[1 / 17.52] * 3,
            log_offset=[9.72 / 17.52] * 3,
            lin_slope=[1.0, 1.0, 1.0],
            lin_offset=[0.0, 0.0, 0.0],
            base=2.0,
        )
        # Use inputs in (0.01, 0.9) to stay well away from the log singularity
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_antilog_gradcheck(self):
        """AntiLogTensorOp: gradcheck (inverse of log)."""
        op = AntiLogTensorOp(
            log_slope=[1 / 17.52] * 3,
            log_offset=[9.72 / 17.52] * 3,
            lin_slope=[1.0, 1.0, 1.0],
            lin_offset=[0.0, 0.0, 0.0],
            base=2.0,
        )
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_exponent_gradcheck(self):
        """ExponentTensorOp (basic gamma): gradcheck."""
        op = ExponentTensorOp([2.2, 2.2, 2.2, 1.0], style="basic")
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_exponent_moncurve_gradcheck(self):
        """ExponentTensorOp (moncurve sRGB): gradcheck away from the crossover."""
        op = ExponentTensorOp(2.4, offset=0.055, style="moncurve")
        # Use inputs mostly above the crossover (~0.04) for clean gradients
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_range_gradcheck(self):
        """RangeTensorOp: gradcheck for a simple remap."""
        op = RangeTensorOp(0.0, 1.0, 0.0, 2.0, style="clamp")
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_cdl_gradcheck(self):
        """CDLTensorOp (no_clamp style): gradcheck."""
        op = CDLTensorOp(
            slope=[1.1, 0.9, 1.05],
            offset=[0.05, -0.03, 0.01],
            power=[0.95, 1.1, 1.0],
            saturation=0.9,
            style="no_clamp",  # asc_cdl clamps, which is non-differentiable at the boundary
        )
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE)

    def test_lut1d_gradcheck(self):
        """Lut1DTensorOp: gradcheck for linear interpolation."""
        n = 16
        rng = np.random.default_rng(42)
        lut = rng.uniform(0.1, 0.9, n).astype(np.float32)
        op = Lut1DTensorOp(lut, input_min=0.0, input_max=1.0)
        # Inputs in (0.05, 0.95) to stay well inside the LUT domain
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE, atol=1e-3, rtol=1e-2)

    def test_lut3d_trilinear_gradcheck(self):
        """Lut3DTensorOp trilinear: gradcheck with a small 4^3 LUT."""
        size = 4
        rng = np.random.default_rng(7)
        lut = rng.uniform(0.05, 0.95, size**3 * 3).astype(np.float32)
        op = Lut3DTensorOp(lut, size=size)
        # Inputs clamped to [0, 1] by the LUT; use (0.05, 0.95) to avoid corners
        assert gradcheck_op(op, shape=_GRADCHECK_SHAPE, atol=1e-3, rtol=1e-2)


# ---------------------------------------------------------------------------
# End-to-end pipeline gradient tests
# ---------------------------------------------------------------------------

class TestGradientsEndToEnd:
    """Full-pipeline gradient checks using config fixtures."""

    @pytest.mark.parametrize(
        "cfg,src,dst,desc",
        TEST_CASES[:3],  # skip aces_mini (ExponentWithLinear has boundary effects)
        ids=[t[3] for t in TEST_CASES[:3]],
    )
    def test_pipeline_gradcheck(self, cfg: str, src: str, dst: str, desc: str):
        """gradcheck_pipeline passes for identity, matrix, and log configs."""
        config_path = CONFIGS_DIR / cfg
        if not config_path.exists():
            pytest.skip(f"Config file not found: {config_path}")

        config = OCIO.Config.CreateFromFile(str(config_path))
        proc = config.getProcessor(src, dst)
        tp = TensorProcessor(proc).eval()

        if len(tp.pipeline) == 0:
            pytest.skip(f"[{desc}] Pipeline is empty (identity); skipping gradcheck")

        assert gradcheck_pipeline(
            tp,
            shape=_GRADCHECK_SHAPE,
            atol=1e-3,
            rtol=1e-2,
        ), f"[{desc}] End-to-end gradcheck failed"
