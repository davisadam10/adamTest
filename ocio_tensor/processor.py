"""
ocio_tensor.processor — Core ``TensorProcessor`` class.

Wraps an OCIO ``Processor`` as a differentiable ``nn.Module`` pipeline.  The
pipeline is built once from a list of ``nn.Module`` TensorOps returned by the
best available :class:`~ocio_tensor.extraction.base.OpExtractor` strategy and
then exposed as a standard ``nn.Sequential``.

Usage::

    import PyOpenColorIO as OCIO
    from ocio_tensor import TensorProcessor

    config = OCIO.Config.CreateFromEnv()
    proc   = config.getProcessor("ACEScg", "sRGB")
    tp     = TensorProcessor(proc, layout="NCHW", device="cuda")

    x = torch.rand(1, 3, 1080, 1920, device="cuda")
    y = tp(x)          # differentiable
    y.mean().backward()
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn

from .extraction import get_extractor

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401
    from ocio_tensor.callbacks import DynamicPropertyObserver  # noqa: F401

log = logging.getLogger(__name__)

__all__ = ["TensorProcessor"]


# ---------------------------------------------------------------------------
# Module-level LRU instance cache
# ---------------------------------------------------------------------------

# Keyed on (fingerprint, layout, device_str, dtype_str).  Simple dict with
# FIFO eviction at 64 entries.  Not exposed as public API.
_TP_CACHE: dict[tuple, "TensorProcessor"] = {}
_TP_CACHE_MAX = 64


def _get_fingerprint(processor) -> Optional[str]:
    """Return the processor fingerprint string, or a fallback key."""
    try:
        return str(processor.getOpFingerprint())
    except AttributeError:
        pass
    try:
        group = processor.createGroupTransform()
        n = group.getNumTransforms()
        return f"__legacy_n{n}__"
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# TensorProcessor
# ---------------------------------------------------------------------------

class TensorProcessor(nn.Module):
    """Differentiable ``nn.Module`` pipeline built from an OCIO processor.

    Converts a ``PyOpenColorIO.Processor`` into an ``nn.Sequential`` of
    differentiable TensorOps.  All colour-science coefficients are stored as
    non-trainable buffers so that ``to(device)`` / ``to(dtype)`` work as
    expected, and gradients flow through the entire forward computation.

    Parameters
    ----------
    processor:
        A ``PyOpenColorIO.Processor`` instance.
    layout:
        Tensor layout: ``'NCHW'`` (default) or ``'NHWC'``.  When ``'NHWC'``,
        the input is permuted to ``NCHW`` before processing and back afterward.
    device:
        Move the module to this device after construction.
    dtype:
        Cast all buffers to this dtype after construction.

    Attributes
    ----------
    pipeline : nn.Sequential
        The ordered sequence of TensorOp modules.
    layout : str
        Tensor layout used by the ``forward`` method.
    fingerprint : str | None
        OCIO processor fingerprint for repr / cache keying.

    Examples
    --------
    >>> import PyOpenColorIO as OCIO
    >>> import torch
    >>> from ocio_tensor import TensorProcessor
    >>>
    >>> config = OCIO.Config.CreateFromEnv()
    >>> proc = config.getProcessor("ACEScg", "sRGB")
    >>> tp = TensorProcessor(proc)
    >>>
    >>> x = torch.rand(1, 3, 256, 256)
    >>> y = tp(x)               # forward pass
    >>> y.mean().backward()     # gradients through all ops
    """

    def __init__(
        self,
        processor,
        layout: str = "NCHW",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()

        if layout not in ("NCHW", "NHWC"):
            raise ValueError(f"layout must be 'NCHW' or 'NHWC', got {layout!r}")
        self.layout = layout

        # Resolve fingerprint for caching / repr.
        self.fingerprint: Optional[str] = _get_fingerprint(processor)

        # Extract ops using the best available extractor.
        extractor = get_extractor()
        log.debug("TensorProcessor: using %s", type(extractor).__name__)

        try:
            ops: list[nn.Module] = extractor.extract(processor)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "TensorProcessor: op extraction failed (%s); building empty pipeline.", exc
            )
            ops = []

        self.pipeline: nn.Sequential = nn.Sequential(*ops)

        # Move to device / dtype if specified.
        if device is not None:
            self.to(device=device)
        if dtype is not None:
            self.to(dtype=dtype)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the OCIO colour transform pipeline to *x*.

        Parameters
        ----------
        x:
            Input image tensor.
            * ``NCHW`` layout: shape ``(B, 3, H, W)``.
            * ``NHWC`` layout: shape ``(B, H, W, 3)``.

        Returns
        -------
        torch.Tensor
            Output tensor of the same shape as *x*.
        """
        nhwc = self.layout == "NHWC"

        if nhwc:
            x = x.permute(0, 3, 1, 2)  # NHWC → NCHW

        x = self.pipeline(x)

        if nhwc:
            x = x.permute(0, 2, 3, 1)  # NCHW → NHWC

        return x

    def __len__(self) -> int:
        return len(self.pipeline)

    def __repr__(self) -> str:
        fp = self.fingerprint or "<unknown>"
        n_ops = len(self.pipeline)
        return (
            f"{type(self).__name__}("
            f"layout={self.layout!r}, "
            f"n_ops={n_ops}, "
            f"fingerprint={fp!r})"
        )

    def extra_repr(self) -> str:
        return (
            f"layout={self.layout!r}, "
            f"n_ops={len(self.pipeline)}, "
            f"fingerprint={self.fingerprint!r}"
        )

    # ------------------------------------------------------------------
    # Tier 2: Inverse pipeline
    # ------------------------------------------------------------------

    def inverse(self) -> "TensorProcessor":
        """Return a new TensorProcessor that applies the inverse transform.

        Each op in the pipeline must be analytically invertible
        (``op.is_invertible is True``).  The ops are reversed and each one
        is replaced by its mathematical inverse.

        Returns
        -------
        TensorProcessor

        Raises
        ------
        ValueError
            If any op in the pipeline is not analytically invertible.
        """
        inv_ops = []
        for op in reversed(list(self.pipeline)):
            if not getattr(op, "is_invertible", False):
                raise ValueError(
                    f"TensorProcessor.inverse(): op {type(op).__name__!r} is not "
                    f"analytically invertible (is_invertible=False).  "
                    f"Use a LUT op with a known inverse or check op type."
                )
            inv_ops.append(op.inverse())  # type: ignore[attr-defined]

        from ocio_tensor.serialize import _build_tp
        inv_fp = f"inv({self.fingerprint})" if self.fingerprint else None
        return _build_tp(inv_ops, self.layout, inv_fp, None, None)

    # ------------------------------------------------------------------
    # Tier 2: Serialization
    # ------------------------------------------------------------------

    def save(self, path) -> None:
        """Save this pipeline to a ``.pt`` file.

        Delegates to :func:`ocio_tensor.serialize.save_pipeline`.
        """
        from ocio_tensor.serialize import save_pipeline
        save_pipeline(self, path)

    @staticmethod
    def load(path, device=None, dtype=None) -> "TensorProcessor":
        """Load a pipeline from a ``.pt`` file.

        Delegates to :func:`ocio_tensor.serialize.load_pipeline`.
        """
        from ocio_tensor.serialize import load_pipeline
        return load_pipeline(path, device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Tier 2: Dynamic property callbacks
    # ------------------------------------------------------------------

    def subscribe_to_param_changes(self, processor) -> "DynamicPropertyObserver":
        """Create a :class:`~ocio_tensor.callbacks.DynamicPropertyObserver` for
        this pipeline.

        Call ``observer.sync()`` before each forward pass to pull current OCIO
        dynamic property values into the pipeline's ExposureContrast ops.

        When Track A is available, you can instead pass
        ``observer.on_param_changed`` to ``processor.subscribeToParamChanges()``
        for push-based updates.

        Parameters
        ----------
        processor:
            The OCIO Processor whose dynamic properties should be tracked.

        Returns
        -------
        DynamicPropertyObserver
        """
        from ocio_tensor.callbacks import make_observer
        return make_observer(processor, self)

    # ------------------------------------------------------------------
    # Factory classmethods
    # ------------------------------------------------------------------

    @classmethod
    def from_color_space(
        cls,
        config,
        src: str,
        dst: str,
        **kwargs,
    ) -> "TensorProcessor":
        """Build a ``TensorProcessor`` for a colour-space conversion.

        Parameters
        ----------
        config:
            A ``PyOpenColorIO.Config`` object.
        src:
            Name of the source colour space.
        dst:
            Name of the destination colour space.
        **kwargs:
            Forwarded to the :class:`TensorProcessor` constructor (e.g.
            ``layout``, ``device``, ``dtype``).

        Returns
        -------
        TensorProcessor

        Examples
        --------
        >>> import PyOpenColorIO as OCIO
        >>> config = OCIO.Config.CreateFromEnv()
        >>> tp = TensorProcessor.from_color_space(config, "ACEScg", "sRGB")
        """
        proc = config.getProcessor(src, dst)
        return cls(proc, **kwargs)

    @classmethod
    def from_color_space_cached(
        cls,
        config,
        src: str,
        dst: str,
        layout: str = "NCHW",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "TensorProcessor":
        """Like :meth:`from_color_space` but caches the result by fingerprint.

        Subsequent calls with the same combination (resolved to the same OCIO
        processor fingerprint) return a cached instance without rebuilding the
        pipeline.  Cache capacity is 64 entries (FIFO eviction).

        Parameters
        ----------
        config:
            A ``PyOpenColorIO.Config`` object.
        src:
            Source colour space name.
        dst:
            Destination colour space name.
        layout:
            ``'NCHW'`` or ``'NHWC'``.
        device:
            Target device.
        dtype:
            Target dtype.

        Returns
        -------
        TensorProcessor
        """
        proc = config.getProcessor(src, dst)
        fingerprint = _get_fingerprint(proc) or f"{src}\u2192{dst}"
        device_str = str(device) if device is not None else "cpu"
        dtype_str = str(dtype) if dtype is not None else "float32"

        cache_key = (fingerprint, layout, device_str, dtype_str)
        if cache_key in _TP_CACHE:
            return _TP_CACHE[cache_key]

        tp = cls(proc, layout=layout, device=device, dtype=dtype)

        # Evict oldest entry if cache is full (FIFO)
        if len(_TP_CACHE) >= _TP_CACHE_MAX:
            oldest_key = next(iter(_TP_CACHE))
            del _TP_CACHE[oldest_key]

        _TP_CACHE[cache_key] = tp
        return tp
