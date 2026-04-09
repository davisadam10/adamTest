"""
tests.test_benchmarks — Performance benchmarks using pytest-benchmark.

Measures forward-pass throughput for TensorProcessor on various image
resolutions and batch sizes.  Results are reported by pytest-benchmark as
mean/stddev/min/max timing.

Run with::

    pytest tests/test_benchmarks.py --benchmark-only -v

GPU benchmarks require CUDA and correctly account for synchronisation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import PyOpenColorIO as OCIO

from ocio_tensor.processor import TensorProcessor

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

CONFIGS_DIR = Path(__file__).parent.parent / "ocio_tensor" / "testing" / "configs"

# ---------------------------------------------------------------------------
# Benchmark shapes
# ---------------------------------------------------------------------------

BENCH_SHAPES = [
    ("1080p",  (1, 3, 1080, 1920)),
    ("4K",     (1, 3, 2160, 3840)),
    ("batch8", (8, 3, 1080, 1920)),
]

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aces_mini_processor():
    """Return an OCIO Processor for the aces_mini.ocio config."""
    config_path = CONFIGS_DIR / "aces_mini.ocio"
    if not config_path.exists():
        pytest.skip(f"aces_mini.ocio not found at {config_path}")
    config = OCIO.Config.CreateFromFile(str(config_path))
    return config.getProcessor("acescg", "srgb_display")


@pytest.fixture(scope="module")
def matrix_processor():
    """Return an OCIO Processor for the matrix_only.ocio config."""
    config_path = CONFIGS_DIR / "matrix_only.ocio"
    if not config_path.exists():
        pytest.skip(f"matrix_only.ocio not found at {config_path}")
    config = OCIO.Config.CreateFromFile(str(config_path))
    return config.getProcessor("scene_linear", "acescg")


# ---------------------------------------------------------------------------
# Benchmark: TensorProcessor forward pass (aces_mini)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,shape",
    BENCH_SHAPES,
    ids=[b[0] for b in BENCH_SHAPES],
)
def test_benchmark_tensor_processor_cpu(
    benchmark, aces_mini_processor, name: str, shape: tuple
):
    """Benchmark TensorProcessor forward on CPU."""
    tp = TensorProcessor(aces_mini_processor).eval()
    x = torch.rand(*shape)

    def run():
        with torch.no_grad():
            return tp(x)

    result = benchmark(run)
    benchmark.extra_info["device"] = "cpu"
    benchmark.extra_info["shape"] = str(shape)
    benchmark.extra_info["n_ops"] = len(tp.pipeline)
    assert result.shape == torch.Size(shape)


@requires_cuda
@pytest.mark.parametrize(
    "name,shape",
    BENCH_SHAPES,
    ids=[b[0] for b in BENCH_SHAPES],
)
def test_benchmark_tensor_processor_cuda(
    benchmark, aces_mini_processor, name: str, shape: tuple
):
    """Benchmark TensorProcessor forward on CUDA with synchronisation."""
    tp = TensorProcessor(aces_mini_processor).cuda().eval()
    x = torch.rand(*shape, device="cuda")

    def run():
        with torch.no_grad():
            y = tp(x)
        torch.cuda.synchronize()
        return y

    result = benchmark(run)
    benchmark.extra_info["device"] = "cuda"
    benchmark.extra_info["shape"] = str(shape)
    benchmark.extra_info["n_ops"] = len(tp.pipeline)
    assert result.shape == torch.Size(shape)


# ---------------------------------------------------------------------------
# Benchmark: matrix-only pipeline (minimal overhead)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,shape",
    BENCH_SHAPES,
    ids=[b[0] for b in BENCH_SHAPES],
)
def test_benchmark_matrix_only_cpu(benchmark, matrix_processor, name: str, shape: tuple):
    """Benchmark matrix-only pipeline (pure matrix multiply, minimal overhead)."""
    tp = TensorProcessor(matrix_processor).eval()
    x = torch.rand(*shape)

    def run():
        with torch.no_grad():
            return tp(x)

    result = benchmark(run)
    benchmark.extra_info["device"] = "cpu"
    benchmark.extra_info["shape"] = str(shape)
    benchmark.extra_info["n_ops"] = len(tp.pipeline)
    assert result.shape == torch.Size(shape)


# ---------------------------------------------------------------------------
# Benchmark: half-precision (fp16) forward pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,shape",
    [("1080p", (1, 3, 1080, 1920))],
    ids=["1080p"],
)
def test_benchmark_fp16_cpu(benchmark, aces_mini_processor, name: str, shape: tuple):
    """Benchmark half-precision forward pass on CPU."""
    tp = TensorProcessor(aces_mini_processor, dtype=torch.float16).eval()
    x = torch.rand(*shape, dtype=torch.float16)

    def run():
        with torch.no_grad():
            return tp(x)

    result = benchmark(run)
    benchmark.extra_info["device"] = "cpu"
    benchmark.extra_info["dtype"] = "float16"
    benchmark.extra_info["shape"] = str(shape)
    assert result.shape == torch.Size(shape)


# ---------------------------------------------------------------------------
# Benchmark: large batch size
# ---------------------------------------------------------------------------

def test_benchmark_large_batch(benchmark, matrix_processor):
    """Benchmark with batch size 32, small spatial size."""
    tp = TensorProcessor(matrix_processor).eval()
    x = torch.rand(32, 3, 256, 256)

    def run():
        with torch.no_grad():
            return tp(x)

    result = benchmark(run)
    benchmark.extra_info["device"] = "cpu"
    benchmark.extra_info["batch_size"] = 32
    benchmark.extra_info["spatial"] = "256x256"
    assert result.shape == (32, 3, 256, 256)
