"""
ocio_tensor.extraction — Strategy layer for extracting OCIO op descriptors.

Two concrete strategies are provided:

* ``NativeExtractor`` — uses the OCIO 2.6+ ``Processor.getOpDescriptors()`` API
  (Track A) to iterate op data without CPU-side baking.
* ``LegacyExtractor`` — falls back to inspecting the ``CPUProcessor`` group
  transforms via ``getOps()`` / format-context introspection.

``get_extractor()`` auto-detects which strategy is available at runtime by
probing the ``PyOpenColorIO`` module for the ``getOpDescriptors`` attribute and
returns the appropriate singleton.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import PyOpenColorIO as OCIO  # noqa: F401 – type-check only


class OpExtractor(ABC):
    """Abstract base class for OCIO op descriptor extraction strategies."""

    @abstractmethod
    def extract(self, processor: "OCIO.Processor") -> list:
        """Return a list of op descriptor dicts from *processor*.

        Each dict must contain at least the key ``"type"`` (a string matching
        one of the canonical OCIO op-type names) plus any additional keys
        required to construct the corresponding ``nn.Module`` op.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance (not yet CPU-optimised).

        Returns
        -------
        list[dict]
            Ordered list of op descriptors ready for ``TensorProcessor``.
        """


class NativeExtractor(OpExtractor):
    """Extraction via the OCIO 2.6+ ``getOpDescriptors()`` API."""

    def extract(self, processor: "OCIO.Processor") -> list:
        """Extract ops using the native descriptor API.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance.

        Returns
        -------
        list[dict]
            Ordered list of op descriptor dicts.
        """
        import PyOpenColorIO as OCIO  # noqa: F811

        descriptors = processor.getOpDescriptors()
        ops: list[dict] = []

        for desc in descriptors:
            op_type = desc.getType()
            data: dict = {"type": op_type}

            # --- Matrix / Offset ---
            if op_type == "Matrix":
                data["matrix"] = list(desc.getMatrix())
                data["offset"] = list(desc.getOffset())

            # --- Log ---
            elif op_type in ("Log", "AntiLog"):
                data["log_slope"] = list(desc.getLogSideSlopeValue())
                data["log_offset"] = list(desc.getLogSideOffsetValue())
                data["lin_slope"] = list(desc.getLinSideSlopeValue())
                data["lin_offset"] = list(desc.getLinSideOffsetValue())
                data["base"] = float(desc.getBase())

            # --- Exponent ---
            elif op_type in ("Exponent", "ExponentWithLinear"):
                data["gamma"] = list(desc.getGamma())
                data["offset"] = float(desc.getOffset()) if hasattr(desc, "getOffset") else 0.0
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "basic"
                data["direction"] = str(desc.getDirection()) if hasattr(desc, "getDirection") else "forward"

            # --- Gamma ---
            elif op_type == "Gamma":
                data["gamma"] = list(desc.getGamma())
                data["offset"] = float(desc.getOffset()) if hasattr(desc, "getOffset") else 0.0
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "basic"

            # --- Range ---
            elif op_type == "Range":
                data["min_in"] = float(desc.getMinInValue())
                data["max_in"] = float(desc.getMaxInValue())
                data["min_out"] = float(desc.getMinOutValue())
                data["max_out"] = float(desc.getMaxOutValue())
                style_val = desc.getStyle() if hasattr(desc, "getStyle") else None
                data["style"] = "no_clamp" if style_val and "no_clamp" in str(style_val).lower() else "clamp"

            # --- CDL ---
            elif op_type == "CDL":
                data["slope"] = list(desc.getSlope())
                data["offset"] = list(desc.getOffset())
                data["power"] = list(desc.getPower())
                data["saturation"] = float(desc.getSaturation())
                style_val = desc.getStyle() if hasattr(desc, "getStyle") else None
                data["style"] = "no_clamp" if style_val and "no_clamp" in str(style_val).lower() else "asc_cdl"

            # --- LUT 1D ---
            elif op_type == "Lut1D":
                data["lut"] = list(desc.getLut())
                data["num_channels"] = desc.getNumChannels() if hasattr(desc, "getNumChannels") else 3

            # --- LUT 3D ---
            elif op_type == "Lut3D":
                data["lut"] = list(desc.getLut())
                data["grid_size"] = int(desc.getGridSize())

            # --- Fixed Function ---
            elif op_type == "FixedFunction":
                data["style"] = str(desc.getStyle())
                data["params"] = list(desc.getParams()) if hasattr(desc, "getParams") else []

            # --- Grading Primary ---
            elif op_type == "GradingPrimary":
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "log"
                data["params"] = desc.getValue() if hasattr(desc, "getValue") else {}

            # --- Grading Tone ---
            elif op_type == "GradingTone":
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "log"
                data["params"] = desc.getValue() if hasattr(desc, "getValue") else {}

            # --- Grading RGB Curve ---
            elif op_type == "GradingRGBCurve":
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "log"
                data["curves"] = desc.getValue() if hasattr(desc, "getValue") else {}

            # --- Exposure Contrast ---
            elif op_type == "ExposureContrast":
                data["style"] = str(desc.getStyle()) if hasattr(desc, "getStyle") else "log"
                data["exposure"] = float(desc.getExposure()) if hasattr(desc, "getExposure") else 0.0
                data["contrast"] = float(desc.getContrast()) if hasattr(desc, "getContrast") else 1.0
                data["gamma"] = float(desc.getGamma()) if hasattr(desc, "getGamma") else 1.0
                data["pivot"] = float(desc.getPivot()) if hasattr(desc, "getPivot") else 0.18

            ops.append(data)

        return ops


class LegacyExtractor(OpExtractor):
    """Extraction via CPU-baked op introspection for OCIO < 2.6."""

    def extract(self, processor: "OCIO.Processor") -> list:
        """Extract ops by inspecting the baked ``CPUProcessor``.

        This path bakes the full processor chain into a ``CPUProcessor`` and
        then inspects its internal op list.  It provides less granularity than
        the native path but works with older OCIO builds.

        Parameters
        ----------
        processor:
            An ``PyOpenColorIO.Processor`` instance.

        Returns
        -------
        list[dict]
            Ordered list of op descriptor dicts.
        """
        import PyOpenColorIO as OCIO  # noqa: F811

        cpu = processor.getDefaultCPUProcessor()
        ops: list[dict] = []

        # OCIO < 2.6 does not expose individual op descriptors publicly.
        # The best available fallback is to retrieve the optimised matrix and
        # apply it as a single MatrixOffsetTensorOp.  The identity 4×4 matrix
        # is used when no matrix can be introspected.
        try:
            # Some builds expose getCPUProcessorMatrix() for the common case of
            # a single fused matrix+offset in the optimised pipeline.
            m44 = cpu.getMatrix()   # 16-element row-major float list
            b4 = cpu.getOffset()    # 4-element float list
            ops.append({"type": "Matrix", "matrix": list(m44), "offset": list(b4)})
        except AttributeError:
            # Last resort: wrap the entire CPU processor as an opaque apply call.
            # We cannot make this differentiable, so we record a special marker
            # that TensorProcessor will handle by falling back to cpu.applyRGB.
            ops.append({"type": "__opaque_cpu__", "cpu_processor": cpu})

        return ops


def get_extractor() -> OpExtractor:
    """Return the best available :class:`OpExtractor` for the installed OCIO.

    Probes ``PyOpenColorIO.Processor`` for the ``getOpDescriptors`` attribute
    introduced in OCIO 2.6.  When present a :class:`NativeExtractor` is
    returned; otherwise a :class:`LegacyExtractor` is returned.

    Returns
    -------
    OpExtractor
        A ready-to-use extractor instance.
    """
    try:
        import PyOpenColorIO as OCIO  # noqa: F811
        if hasattr(OCIO.Processor, "getOpDescriptors"):
            return NativeExtractor()
    except ImportError:
        pass
    return LegacyExtractor()


__all__ = [
    "OpExtractor",
    "NativeExtractor",
    "LegacyExtractor",
    "get_extractor",
]
