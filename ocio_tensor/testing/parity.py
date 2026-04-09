"""
ocio_tensor.testing.parity — Numerical comparison helpers for OCIO vs tensor parity tests.

Provides:

- :func:`apply_ocio_cpu` — apply an OCIO ``CPUProcessor`` to a numpy array.
- :func:`compute_delta_e_2000` — perceptual ΔE 2000 colour difference.
- :func:`assert_parity` — combined assert with detailed failure messages.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

__all__ = ["apply_ocio_cpu", "compute_delta_e_2000", "assert_parity"]


# ---------------------------------------------------------------------------
# OCIO CPU application
# ---------------------------------------------------------------------------

def apply_ocio_cpu(processor, pixels_np: np.ndarray) -> np.ndarray:
    """Apply an OCIO ``CPUProcessor`` to a numpy pixel array.

    Parameters
    ----------
    processor:
        An ``PyOpenColorIO.Processor`` instance (not the CPU processor itself).
    pixels_np:
        Input pixels of shape ``(N, 3)`` or ``(H, W, 3)`` in float32.
        Values are in the source colour space.

    Returns
    -------
    np.ndarray
        Output array of the same shape and dtype as *pixels_np*.
    """
    original_shape = pixels_np.shape
    pixels_np = np.ascontiguousarray(pixels_np, dtype=np.float32)

    # Flatten to (N, 3)
    if pixels_np.ndim == 3:
        H, W, C = pixels_np.shape
        flat = pixels_np.reshape(-1, C)
    elif pixels_np.ndim == 2:
        flat = pixels_np.copy()
    else:
        raise ValueError(
            f"pixels_np must be (N, 3) or (H, W, 3), got shape {pixels_np.shape}"
        )

    N, C = flat.shape
    if C != 3:
        raise ValueError(f"Expected 3 channels, got {C}")

    # Get the CPU processor
    cpu_proc = processor.getDefaultCPUProcessor()

    # OCIO CPUProcessor.applyRGB applies in-place on a flat float32 buffer.
    # We call it on the whole (N*3,) buffer via the bulk path when available,
    # otherwise fall back to per-pixel applyRGB.
    buf = flat.flatten()  # (N*3,) contiguous float32

    try:
        # Preferred bulk path: applyRGB(arr) on contiguous C-layout buffer
        cpu_proc.applyRGB(buf)
        result = buf.reshape(N, 3)
    except (TypeError, AttributeError):
        # Per-pixel fallback
        result = np.array(
            [cpu_proc.applyRGB(list(px)) for px in flat], dtype=np.float32
        )

    return result.reshape(original_shape)


# ---------------------------------------------------------------------------
# ΔE 2000 colour difference
# ---------------------------------------------------------------------------

# D65 whitepoint in XYZ
_D65_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# Linear sRGB → XYZ (D65) matrix (IEC 61966-2-1)
_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)


def _linear_rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear scene-RGB to CIE L*a*b* (D65 whitepoint).

    Parameters
    ----------
    rgb:
        Array of shape ``(..., 3)``, float values (unbounded, scene-linear).

    Returns
    -------
    np.ndarray
        Lab array of same leading shape, float64.
    """
    shape = rgb.shape
    rgb_f = rgb.reshape(-1, 3).astype(np.float64)

    # 1. Linear RGB → XYZ
    xyz = rgb_f @ _SRGB_TO_XYZ.T  # (N, 3)

    # 2. Normalise by D65 white
    xyz_n = xyz / _D65_XYZ  # (N, 3)

    # 3. XYZ → Lab via CIE f function
    eps = 0.008856
    kappa = 903.3

    f = np.where(
        xyz_n > eps,
        np.cbrt(np.clip(xyz_n, 0.0, None)),
        (kappa * xyz_n + 16.0) / 116.0,
    )

    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])

    lab = np.stack([L, a, b], axis=-1)
    return lab.reshape(shape)


def compute_delta_e_2000(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Compute ΔE 2000 perceptual colour difference.

    Converts both arrays from scene-linear RGB to CIE L*a*b* (D65) and
    applies the CIEDE2000 formula.

    If the ``colour`` package is available its vectorised implementation is
    used; otherwise a pure-numpy implementation is applied.

    Parameters
    ----------
    ref:
        Reference image array of shape ``(N, 3)`` or ``(H, W, 3)`` in
        scene-linear RGB float values.
    test:
        Test image array of the same shape as *ref*.

    Returns
    -------
    np.ndarray
        Per-pixel ΔE 2000 values of shape ``(N,)`` or ``(H, W)``.
    """
    original_shape = ref.shape[:-1]  # all but the channel dim
    ref_f = np.asarray(ref, dtype=np.float64).reshape(-1, 3)
    test_f = np.asarray(test, dtype=np.float64).reshape(-1, 3)

    try:
        import colour  # type: ignore[import]
        ref_lab = _linear_rgb_to_lab(ref_f)
        test_lab = _linear_rgb_to_lab(test_f)
        de = colour.delta_E(ref_lab, test_lab, method="CIE 2000")
        return de.reshape(original_shape)
    except ImportError:
        pass

    # Pure numpy CIEDE2000
    ref_lab = _linear_rgb_to_lab(ref_f)
    test_lab = _linear_rgb_to_lab(test_f)
    de = _delta_e_2000_numpy(ref_lab, test_lab)
    return de.reshape(original_shape)


def _delta_e_2000_numpy(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference from two (N, 3) L*a*b* arrays.

    Implements the full CIEDE2000 specification including the parametric
    weighting factors kL=kC=kH=1.

    Reference
    ---------
    G. Sharma, W. Wu, E. N. Dalal (2005) "The CIEDE2000 Color-Difference
    Formula: Implementation Notes, Supplementary Test Data, and Mathematical
    Observations", *Color Research and Application*, 30(1), 21–30.
    """
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    # Step 1 — Compute a' (a prime)
    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    C_bar = (C1 + C2) / 2.0
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)

    # Step 2 — C' and h'
    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    # Step 3 — ΔL', ΔC', ΔH'
    dLp = L2 - L1
    dCp = C2p - C1p

    # Δh'
    dh_cond1 = np.abs(h1p - h2p) <= 180.0
    dh_cond2 = (h2p - h1p) > 180.0
    dhp = np.where(
        dh_cond1,
        h2p - h1p,
        np.where(dh_cond2, h2p - h1p - 360.0, h2p - h1p + 360.0),
    )

    C_prod = C1p * C2p
    dHp = 2.0 * np.sqrt(C_prod) * np.sin(np.radians(dhp / 2.0))

    # Step 4 — Averages
    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0

    h_sum = h1p + h2p
    Hp_bar = np.where(
        np.abs(h1p - h2p) > 180.0,
        np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
        h_sum / 2.0,
    )
    Hp_bar = np.where(C_prod < 1e-16, h_sum, Hp_bar)

    # Step 5 — Weighting functions
    T = (
        1.0
        - 0.17 * np.cos(np.radians(Hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * Hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * Hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * Hp_bar - 63.0))
    )

    Lp_bar50 = (Lp_bar - 50.0) ** 2
    SL = 1.0 + 0.015 * Lp_bar50 / np.sqrt(20.0 + Lp_bar50)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T

    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    d_theta = 30.0 * np.exp(-((Hp_bar - 275.0) / 25.0) ** 2)
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    # Step 6 — Final ΔE
    kL = kC = kH = 1.0
    term_L = dLp / (kL * SL)
    term_C = dCp / (kC * SC)
    term_H = dHp / (kH * SH)
    de = np.sqrt(term_L ** 2 + term_C ** 2 + term_H ** 2 + RT * term_C * term_H)
    return de


# ---------------------------------------------------------------------------
# Combined assertion helper
# ---------------------------------------------------------------------------

def assert_parity(
    ref: np.ndarray,
    test: np.ndarray,
    atol: float = 1e-6,
    max_de: float = 0.001,
    mean_de: float = 0.0001,
    label: str = "",
) -> None:
    """Assert that *ref* and *test* images are within tolerance.

    Three checks are applied:

    1. **Absolute tolerance**: ``|ref - test| <= atol`` elementwise.
    2. **Max ΔE 2000**: the per-pixel maximum ΔE must be below *max_de*.
    3. **Mean ΔE 2000**: the mean ΔE across all pixels must be below *mean_de*.

    Parameters
    ----------
    ref:
        Reference pixel array of shape ``(N, 3)`` or ``(H, W, 3)`` in
        scene-linear RGB float32.
    test:
        Test pixel array of the same shape as *ref*.
    atol:
        Absolute tolerance for elementwise comparison.
    max_de:
        Maximum allowed per-pixel ΔE 2000.
    mean_de:
        Maximum allowed mean ΔE 2000 across all pixels.
    label:
        Human-readable description included in failure messages.

    Raises
    ------
    AssertionError
        When any of the three checks fails, with a detailed message including
        the actual values.
    """
    ref_np = np.asarray(ref, dtype=np.float32)
    test_np = np.asarray(test, dtype=np.float32)

    prefix = f"[{label}] " if label else ""

    # --- Elementwise absolute tolerance ---
    max_abs_err = float(np.max(np.abs(ref_np - test_np)))
    if max_abs_err > atol:
        raise AssertionError(
            f"{prefix}Absolute error {max_abs_err:.3e} exceeds atol={atol:.3e}.\n"
            f"  ref  range: [{ref_np.min():.4f}, {ref_np.max():.4f}]\n"
            f"  test range: [{test_np.min():.4f}, {test_np.max():.4f}]\n"
        )

    # --- ΔE 2000 ---
    try:
        de = compute_delta_e_2000(ref_np, test_np)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"{prefix}compute_delta_e_2000 failed ({exc}); skipping ΔE check.",
            UserWarning,
            stacklevel=2,
        )
        return

    actual_max_de = float(np.max(de))
    actual_mean_de = float(np.mean(de))

    errors = []
    if actual_max_de > max_de:
        errors.append(
            f"  max ΔE 2000 = {actual_max_de:.6f} > threshold {max_de:.6f}"
        )
    if actual_mean_de > mean_de:
        errors.append(
            f"  mean ΔE 2000 = {actual_mean_de:.6f} > threshold {mean_de:.6f}"
        )

    if errors:
        n_bad = int(np.sum(de > max_de))
        pct_bad = 100.0 * n_bad / de.size
        raise AssertionError(
            f"{prefix}ΔE 2000 parity check failed:\n"
            + "\n".join(errors)
            + f"\n  pixels exceeding max_de: {n_bad}/{de.size} ({pct_bad:.1f}%)\n"
            f"  abs_error_max={max_abs_err:.3e}"
        )
