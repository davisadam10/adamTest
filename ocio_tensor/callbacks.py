"""
ocio_tensor.callbacks — Dynamic property synchronisation between OCIO and TensorOps.

The OCIO ``ExposureContrastTransform`` supports dynamic properties that can be
updated at runtime without rebuilding the Processor.  This module bridges OCIO's
polling API to the :meth:`ExposureContrastTensorOp.update` method so that
parameter changes on the OCIO side are instantly reflected in the PyTorch pipeline.

Usage (polling model, works with OCIO 2.x)::

    from ocio_tensor.callbacks import make_observer

    tp = TensorProcessor(proc)
    observer = make_observer(proc, tp)

    # Before each forward pass, pull fresh OCIO values into the TensorOp:
    observer.sync()
    y = tp(x)

Usage (push model, requires Track A ``Processor.subscribeToParamChanges``)::

    proc.subscribeToParamChanges(observer.on_param_changed)
    # From here, updates to proc dynamic properties automatically propagate.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence

import torch.nn as nn

log = logging.getLogger(__name__)

try:
    import PyOpenColorIO as OCIO
    _OCIO_AVAILABLE = True
except ImportError:
    _OCIO_AVAILABLE = False


class DynamicPropertyObserver:
    """Synchronises OCIO dynamic property values to ExposureContrastTensorOp.

    Call :meth:`sync` manually before each forward pass, or pass
    :meth:`on_param_changed` to ``processor.subscribeToParamChanges`` when
    Track A is available.

    Parameters
    ----------
    processor:
        OCIO Processor whose dynamic properties should be tracked.
    ops:
        List of :class:`~ocio_tensor.ops.exposure_contrast.ExposureContrastTensorOp`
        instances to keep in sync.
    """

    def __init__(self, processor: object, ops: Sequence[nn.Module]) -> None:
        self._proc = processor
        self._ops: List[nn.Module] = list(ops)

    # ------------------------------------------------------------------

    def sync(self) -> None:
        """Pull current dynamic property values from OCIO and push to all ops.

        Safe to call every frame — no-op if no dynamic properties exist or if
        PyOpenColorIO is not installed.
        """
        if not _OCIO_AVAILABLE:
            return

        exposure = contrast = gamma = None

        try:
            if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_EXPOSURE):  # type: ignore[attr-defined]
                exposure = (
                    self._proc.getDynamicProperty(OCIO.DYNAMIC_PROPERTY_EXPOSURE)  # type: ignore[attr-defined]
                    .getValueAsDouble()
                )
        except Exception:
            pass

        try:
            if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_CONTRAST):  # type: ignore[attr-defined]
                contrast = (
                    self._proc.getDynamicProperty(OCIO.DYNAMIC_PROPERTY_CONTRAST)  # type: ignore[attr-defined]
                    .getValueAsDouble()
                )
        except Exception:
            pass

        try:
            if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_GAMMA):  # type: ignore[attr-defined]
                gamma = (
                    self._proc.getDynamicProperty(OCIO.DYNAMIC_PROPERTY_GAMMA)  # type: ignore[attr-defined]
                    .getValueAsDouble()
                )
        except Exception:
            pass

        if exposure is None and contrast is None and gamma is None:
            return

        for op in self._ops:
            try:
                kwargs: dict = {}
                if exposure is not None:
                    kwargs["exposure"] = exposure
                if contrast is not None:
                    kwargs["contrast"] = contrast
                if gamma is not None:
                    kwargs["gamma"] = gamma
                op.update(**kwargs)  # type: ignore[attr-defined]
            except Exception as e:
                log.warning(
                    "DynamicPropertyObserver.sync: failed to update op %r: %s", op, e
                )

    def on_param_changed(self, prop_type: object) -> None:
        """Callback for use with Track A ``Processor.subscribeToParamChanges``.

        Pass this method directly::

            processor.subscribeToParamChanges(observer.on_param_changed)
        """
        self.sync()

    def __call__(self) -> None:
        """Callable shorthand — ``observer()`` is equivalent to ``observer.sync()``."""
        self.sync()

    def set_exposure(self, value: float) -> None:
        """Directly set exposure on all observed ops and on the OCIO Processor."""
        for op in self._ops:
            try:
                op.update(exposure=value)  # type: ignore[attr-defined]
            except Exception:
                pass
        if _OCIO_AVAILABLE:
            try:
                if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_EXPOSURE):  # type: ignore[attr-defined]
                    self._proc.getDynamicProperty(  # type: ignore[attr-defined]
                        OCIO.DYNAMIC_PROPERTY_EXPOSURE
                    ).setValueAsDouble(value)
            except Exception:
                pass

    def set_contrast(self, value: float) -> None:
        """Directly set contrast on all observed ops and on the OCIO Processor."""
        for op in self._ops:
            try:
                op.update(contrast=value)  # type: ignore[attr-defined]
            except Exception:
                pass
        if _OCIO_AVAILABLE:
            try:
                if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_CONTRAST):  # type: ignore[attr-defined]
                    self._proc.getDynamicProperty(  # type: ignore[attr-defined]
                        OCIO.DYNAMIC_PROPERTY_CONTRAST
                    ).setValueAsDouble(value)
            except Exception:
                pass

    def set_gamma(self, value: float) -> None:
        """Directly set gamma on all observed ops and on the OCIO Processor."""
        for op in self._ops:
            try:
                op.update(gamma=value)  # type: ignore[attr-defined]
            except Exception:
                pass
        if _OCIO_AVAILABLE:
            try:
                if self._proc.hasDynamicProperty(OCIO.DYNAMIC_PROPERTY_GAMMA):  # type: ignore[attr-defined]
                    self._proc.getDynamicProperty(  # type: ignore[attr-defined]
                        OCIO.DYNAMIC_PROPERTY_GAMMA
                    ).setValueAsDouble(value)
            except Exception:
                pass


def make_observer(processor: object, pipeline: object) -> DynamicPropertyObserver:
    """Create a :class:`DynamicPropertyObserver` for all ExposureContrast ops
    in a pipeline.

    Parameters
    ----------
    processor:
        The OCIO Processor whose dynamic properties to track.
    pipeline:
        The :class:`~ocio_tensor.processor.TensorProcessor` or ``nn.Sequential``
        containing the ops to observe.

    Returns
    -------
    DynamicPropertyObserver
        Ready to use — call ``.sync()`` before each forward pass.
    """
    from ocio_tensor.ops.exposure_contrast import ExposureContrastTensorOp

    seq = getattr(pipeline, "pipeline", pipeline)
    ops: List[nn.Module] = [
        mod for mod in seq.modules()
        if isinstance(mod, ExposureContrastTensorOp)
    ]

    if not ops:
        log.warning(
            "make_observer: no ExposureContrastTensorOp found in pipeline — "
            "observer will be a no-op."
        )

    return DynamicPropertyObserver(processor, ops)
