"""
鸡群抗病力无监督聚类评估项目。
"""

__version__ = '1.0.0'
__author__ = 'AI Assistant'

from .models import DiseaseResistanceModel, CombinedLoss
from .utils import (
    Trainer,
    evaluate_clustering
)

__all__ = [
    'DiseaseResistanceModel',
    'CombinedLoss',
    'Trainer',
    'evaluate_clustering'
]
