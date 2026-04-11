"""
ocio_tensor.serialize — JSON serialization for TensorProcessor pipelines.

Saves a compiled op chain to disk and restores it without re-running the OCIO
optimizer.  Useful when PyOpenColorIO is not available at inference time.

Usage::

    from ocio_tensor.serialize import save_pipeline, load_pipeline

    save_pipeline(tp, "aces_pipeline.pt")
    tp2 = load_pipeline("aces_pipeline.pt")
    y = tp2(x)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

# ── Lazy imports to avoid circular dependency ────────────────────────────────

def _import_ops():
    from ocio_tensor.ops.matrix import MatrixOffsetTensorOp
    from ocio_tensor.ops.log import LogTensorOp, AntiLogTensorOp
    from ocio_tensor.ops.exponent import ExponentTensorOp
    from ocio_tensor.ops.gamma import GammaTensorOp
    from ocio_tensor.ops.range import RangeTensorOp
    from ocio_tensor.ops.cdl import CDLTensorOp
    from ocio_tensor.ops.lut1d import Lut1DTensorOp
    from ocio_tensor.ops.lut3d import Lut3DTensorOp
    from ocio_tensor.ops.fixed_function import FixedFunctionTensorOp
    from ocio_tensor.ops.exposure_contrast import ExposureContrastTensorOp
    return {
        "MatrixOffsetTensorOp":     MatrixOffsetTensorOp,
        "LogTensorOp":              LogTensorOp,
        "AntiLogTensorOp":          AntiLogTensorOp,
        "ExponentTensorOp":         ExponentTensorOp,
        "GammaTensorOp":            GammaTensorOp,
        "RangeTensorOp":            RangeTensorOp,
        "CDLTensorOp":              CDLTensorOp,
        "Lut1DTensorOp":            Lut1DTensorOp,
        "Lut3DTensorOp":            Lut3DTensorOp,
        "FixedFunctionTensorOp":    FixedFunctionTensorOp,
        "ExposureContrastTensorOp": ExposureContrastTensorOp,
    }


# ── Op → config dict ─────────────────────────────────────────────────────────

def _t(tensor: torch.Tensor) -> list:
    """Tensor → nested Python list (for JSON serialization)."""
    return tensor.cpu().float().tolist()


def op_to_config(op: nn.Module) -> Dict[str, Any]:
    """Serialize a single TensorOp to a JSON-compatible config dict.

    The returned dict contains the op class name and enough constructor
    arguments to reconstruct the op via :func:`op_from_config`.
    """
    cls = type(op).__name__

    if cls == "MatrixOffsetTensorOp":
        return {
            "type": cls,
            "matrix": _t(op.matrix),   # type: ignore[attr-defined]
            "offset": _t(op.offset),   # type: ignore[attr-defined]
        }

    if cls in ("LogTensorOp", "AntiLogTensorOp"):
        return {
            "type": cls,
            "log_slope":  _t(op.log_slope),   # type: ignore[attr-defined]
            "log_offset": _t(op.log_offset),  # type: ignore[attr-defined]
            "lin_slope":  _t(op.lin_slope),   # type: ignore[attr-defined]
            "lin_offset": _t(op.lin_offset),  # type: ignore[attr-defined]
            "base":       op.log_base.item(), # type: ignore[attr-defined]
        }

    if cls == "ExponentTensorOp":
        d: Dict[str, Any] = {
            "type":      cls,
            "style":     op.style,
            "direction": "inverse" if op.inverse else "forward",
        }
        if op.style == "basic":
            d["gamma"] = _t(op.gamma)   # type: ignore[attr-defined]
        else:
            d["gamma"]  = op.gamma.item()      # type: ignore[attr-defined]
            d["offset"] = op.offset_buf.item() # type: ignore[attr-defined]
        return d

    if cls == "GammaTensorOp":
        d = {
            "type":      cls,
            "style":     op.style,
            "direction": "inverse" if op.inverse else "forward",
        }
        if op.style in ("basic", "basic_mirror", "basic_pass_thru"):
            d["gamma"] = _t(op.gamma)   # type: ignore[attr-defined]
        else:
            d["gamma"]  = op.gamma.item()      # type: ignore[attr-defined]
            d["offset"] = op.offset_buf.item() # type: ignore[attr-defined]
        return d

    if cls == "RangeTensorOp":
        return {
            "type":    cls,
            "min_in":  op.min_in.item(),   # type: ignore[attr-defined]
            "max_in":  op.max_in.item(),   # type: ignore[attr-defined]
            "min_out": op.min_out.item(),  # type: ignore[attr-defined]
            "max_out": op.max_out.item(),  # type: ignore[attr-defined]
            "style":   op.style,
        }

    if cls == "CDLTensorOp":
        return {
            "type":       cls,
            "slope":      _t(op.slope),       # type: ignore[attr-defined]
            "offset":     _t(op.offset),      # type: ignore[attr-defined]
            "power":      _t(op.power),       # type: ignore[attr-defined]
            "saturation": op.saturation.item(), # type: ignore[attr-defined]
            "style":      op.style,
        }

    if cls == "Lut1DTensorOp":
        # LUT data stored via state_dict; only record type here
        return {"type": cls}

    if cls == "Lut3DTensorOp":
        return {
            "type":          cls,
            "interpolation": getattr(op, "interpolation", "linear"),
        }

    if cls == "FixedFunctionTensorOp":
        return {
            "type":   cls,
            "style":  op.style,
            "params": op.params,
        }

    if cls == "ExposureContrastTensorOp":
        return {
            "type":              cls,
            "style":             op.style,
            "direction":         op._direction,
            "exposure":          op.exposure.item(),          # type: ignore[attr-defined]
            "contrast":          op.contrast.item(),          # type: ignore[attr-defined]
            "gamma":             op.gamma_p.item(),           # type: ignore[attr-defined]
            "pivot":             op.pivot.item(),             # type: ignore[attr-defined]
            "log_exposure_step": op.log_exposure_step.item(), # type: ignore[attr-defined]
            "log_mid_gray":      op.log_mid_gray.item(),      # type: ignore[attr-defined]
        }

    # Unknown type — store class name only; will reload via state_dict
    return {"type": cls}


# ── Config dict → op ─────────────────────────────────────────────────────────

def op_from_config(
    config: Dict[str, Any],
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> nn.Module:
    """Reconstruct an op module from its config dict.

    Parameters
    ----------
    config:
        Dict produced by :func:`op_to_config`.
    state_dict:
        Corresponding ``op.state_dict()`` entry.  Required for LUT ops
        where the heavy tensor data is stored separately.
    """
    registry = _import_ops()
    cls_name = config["type"]

    if cls_name == "MatrixOffsetTensorOp":
        return registry[cls_name](config["matrix"], config["offset"])

    if cls_name in ("LogTensorOp", "AntiLogTensorOp"):
        return registry[cls_name](
            log_slope=config["log_slope"],
            log_offset=config["log_offset"],
            lin_slope=config["lin_slope"],
            lin_offset=config["lin_offset"],
            base=config["base"],
        )

    if cls_name == "ExponentTensorOp":
        return registry[cls_name](
            gamma=config["gamma"],
            offset=config.get("offset", 0.0),
            style=config["style"],
            direction=config.get("direction", "forward"),
        )

    if cls_name == "GammaTensorOp":
        return registry[cls_name](
            gamma=config["gamma"],
            offset=config.get("offset", 0.0),
            style=config["style"],
            direction=config.get("direction", "forward"),
        )

    if cls_name == "RangeTensorOp":
        return registry[cls_name](
            min_in=config["min_in"],
            max_in=config["max_in"],
            min_out=config["min_out"],
            max_out=config["max_out"],
            style=config.get("style", "clamp"),
        )

    if cls_name == "CDLTensorOp":
        return registry[cls_name](
            slope=config["slope"],
            offset=config["offset"],
            power=config["power"],
            saturation=config["saturation"],
            style=config.get("style", "asc_cdl"),
        )

    if cls_name == "Lut1DTensorOp":
        if state_dict is None:
            raise ValueError("state_dict required to reconstruct Lut1DTensorOp")
        lut = state_dict["lut"].numpy()
        entries, channels = lut.shape
        from ocio_tensor.ops.lut1d import Lut1DTensorOp
        op = Lut1DTensorOp.__new__(Lut1DTensorOp)
        nn.Module.__init__(op)
        op.load_state_dict(state_dict)
        return op

    if cls_name == "Lut3DTensorOp":
        if state_dict is None:
            raise ValueError("state_dict required to reconstruct Lut3DTensorOp")
        lut_vol = state_dict["lut_volume"]
        N = lut_vol.shape[0]
        lut_data = lut_vol.permute(3, 0, 1, 2).reshape(-1, 3).numpy()  # (N^3, 3)
        from ocio_tensor.ops.lut3d import Lut3DTensorOp
        interpolation = config.get("interpolation", "linear")
        op = Lut3DTensorOp(lut_data.flatten(), N, interpolation=interpolation)
        return op

    if cls_name == "FixedFunctionTensorOp":
        return registry[cls_name](
            style=config["style"],
            params=config.get("params", ()),
        )

    if cls_name == "ExposureContrastTensorOp":
        return registry[cls_name](
            exposure=config.get("exposure", 0.0),
            contrast=config.get("contrast", 1.0),
            gamma=config.get("gamma", 1.0),
            pivot=config.get("pivot", 0.18),
            log_exposure_step=config.get("log_exposure_step", 0.088),
            log_mid_gray=config.get("log_mid_gray", 0.435),
            style=config.get("style", "linear"),
            direction=config.get("direction", "forward"),
        )

    # Fallback: try to reconstruct via state_dict only
    if cls_name in registry and state_dict is not None:
        log.warning("op_from_config: reconstructing %s via state_dict fallback", cls_name)
        op = registry[cls_name].__new__(registry[cls_name])
        nn.Module.__init__(op)
        op.load_state_dict(state_dict, strict=False)
        return op

    raise ValueError(f"op_from_config: unknown or unregistered op type {cls_name!r}")


# ── Pipeline save / load ─────────────────────────────────────────────────────

def save_pipeline(tp: Any, path: str | Path) -> None:
    """Serialize a TensorProcessor to a ``.pt`` file.

    The file stores both the op configs (JSON-serializable metadata) and the
    full PyTorch ``state_dict`` for each op so that LUT tensors are preserved
    exactly.

    Parameters
    ----------
    tp:
        A :class:`~ocio_tensor.processor.TensorProcessor` instance.
    path:
        Destination file path (conventionally ``*.pt``).
    """
    op_configs  = [op_to_config(op) for op in tp.pipeline]
    state_dicts = [dict(op.state_dict()) for op in tp.pipeline]

    torch.save(
        {
            "version":     "1.0",
            "layout":      tp.layout,
            "fingerprint": tp.fingerprint,
            "op_configs":  op_configs,
            "state_dicts": state_dicts,
        },
        path,
    )
    log.debug("save_pipeline: wrote %d ops to %s", len(op_configs), path)


def load_pipeline(
    path: str | Path,
    device: Optional[Any] = None,
    dtype: Optional[torch.dtype] = None,
) -> Any:
    """Load a TensorProcessor from a ``.pt`` file produced by :func:`save_pipeline`.

    Parameters
    ----------
    path:
        Path to the ``.pt`` file.
    device:
        Optional torch device to move the pipeline to after loading.
    dtype:
        Optional torch dtype to cast the pipeline to after loading.

    Returns
    -------
    TensorProcessor
        A ready-to-use (eval mode) pipeline.
    """
    data = torch.load(path, map_location="cpu", weights_only=False)
    op_configs  = data["op_configs"]
    state_dicts = data["state_dicts"]
    layout      = data.get("layout", "NCHW")
    fingerprint = data.get("fingerprint")

    ops: List[nn.Module] = []
    for cfg, sd in zip(op_configs, state_dicts):
        try:
            ops.append(op_from_config(cfg, state_dict=sd))
        except Exception as e:
            log.warning("load_pipeline: failed to reconstruct op %r: %s", cfg.get("type"), e)
            from ocio_tensor.extraction.base import UnsupportedOpModule
            ops.append(UnsupportedOpModule(cfg.get("type", "unknown"), str(e)))

    return _build_tp(ops, layout, fingerprint, device, dtype)


def load_pipeline_json(
    json_str: str,
    state_dicts: Optional[List[Dict[str, torch.Tensor]]] = None,
    device: Optional[Any] = None,
    dtype: Optional[torch.dtype] = None,
) -> Any:
    """Reconstruct a TensorProcessor from a JSON string.

    Accepts the JSON format produced by OCIO Track A ``Processor.serializeToJSON()``
    (when Track A is compiled) or by :func:`save_pipeline` op configs.

    Parameters
    ----------
    json_str:
        JSON array string, one object per op.
    state_dicts:
        Optional list of PyTorch state dicts for ops that need binary tensor
        data (LUT ops).  Index must match the op order in ``json_str``.
    """
    raw_configs = json.loads(json_str)
    if not isinstance(raw_configs, list):
        raise ValueError("Expected a JSON array of op descriptor objects")

    # Normalise OCIO Track A integer type codes to class names if needed
    _TYPECODE_MAP = {
        1: "MatrixOffsetTensorOp",
        2: "LogTensorOp",
        3: "ExponentTensorOp",
        4: "RangeTensorOp",
        5: "CDLTensorOp",
        6: "GammaTensorOp",
        7: "Lut1DTensorOp",
        8: "Lut3DTensorOp",
        9: "FixedFunctionTensorOp",
        10: "GradingPrimaryTensorOp",
        13: "ExposureContrastTensorOp",
    }

    ops: List[nn.Module] = []
    for i, raw in enumerate(raw_configs):
        # Map numeric type code → class name if necessary
        if "type" in raw and isinstance(raw["type"], int):
            raw = dict(raw)
            raw["type"] = _TYPECODE_MAP.get(raw["type"], f"UnknownOp_{raw['type']}")

        sd = state_dicts[i] if state_dicts and i < len(state_dicts) else None
        try:
            ops.append(op_from_config(raw, state_dict=sd))
        except Exception as e:
            log.warning("load_pipeline_json: failed op %d (%r): %s", i, raw.get("type"), e)
            from ocio_tensor.extraction.base import UnsupportedOpModule
            ops.append(UnsupportedOpModule(raw.get("type", "unknown"), str(e)))

    return _build_tp(ops, "NCHW", None, device, dtype)


# ── Internal helper ──────────────────────────────────────────────────────────

def _build_tp(
    ops: List[nn.Module],
    layout: str,
    fingerprint: Optional[str],
    device: Optional[Any],
    dtype: Optional[torch.dtype],
) -> Any:
    """Construct a TensorProcessor from a list of already-built op modules."""
    from ocio_tensor.processor import TensorProcessor

    tp: TensorProcessor = object.__new__(TensorProcessor)
    nn.Module.__init__(tp)
    tp.pipeline    = nn.Sequential(*ops)
    tp.layout      = layout
    tp.fingerprint = fingerprint

    if device is not None or dtype is not None:
        kw: Dict[str, Any] = {}
        if device is not None:
            kw["device"] = torch.device(device)
        if dtype is not None:
            kw["dtype"] = dtype
        tp.pipeline = tp.pipeline.to(**kw)

    tp.eval()
    return tp
