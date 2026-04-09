"""
ocio_tensor.ops — Individual differentiable op modules.

Each class in this sub-package corresponds to one OCIO op type and is an
``nn.Module`` whose parameters are stored as non-trainable buffers (the colour
science coefficients are fixed at construction time, but gradients still flow
through the forward computation).

Re-exported for convenience::

    from ocio_tensor.ops import MatrixOffsetTensorOp, Lut3DTensorOp, CDLTensorOp
"""

from .matrix import MatrixOffsetTensorOp
from .log import LogTensorOp, AntiLogTensorOp
from .exponent import ExponentTensorOp
from .gamma import GammaTensorOp
from .range import RangeTensorOp
from .cdl import CDLTensorOp
from .lut1d import Lut1DTensorOp
from .lut3d import Lut3DTensorOp, Lut3DTensorOpCUDA
from .fixed_function import FixedFunctionTensorOp
from .grading_primary import GradingPrimaryTensorOp
from .grading_tone import GradingToneTensorOp
from .grading_rgb_curve import GradingRGBCurveTensorOp
from .exposure_contrast import ExposureContrastTensorOp

__all__ = [
    "MatrixOffsetTensorOp",
    "LogTensorOp",
    "AntiLogTensorOp",
    "ExponentTensorOp",
    "GammaTensorOp",
    "RangeTensorOp",
    "CDLTensorOp",
    "Lut1DTensorOp",
    "Lut3DTensorOp",
    "Lut3DTensorOpCUDA",
    "FixedFunctionTensorOp",
    "GradingPrimaryTensorOp",
    "GradingToneTensorOp",
    "GradingRGBCurveTensorOp",
    "ExposureContrastTensorOp",
]
