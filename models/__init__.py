"""
模型模块
包含多层级域适应模型的所有组件
"""
from .model import DiseaseResistanceModel
from .components import (
    GradientReversalLayer,
    LearnableMask,
    Encoder,
    EfficientTensorFusion,
    DomainDiscriminator,
    DeepCluster
)
from .loss import CombinedLoss

__all__ = [
    'DiseaseResistanceModel',
    'GradientReversalLayer',
    'LearnableMask',
    'Encoder',
    'EfficientTensorFusion',
    'DomainDiscriminator',
    'DeepCluster',
    'CombinedLoss'
]
