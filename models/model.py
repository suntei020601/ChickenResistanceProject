"""
主模型：
将多层级输入经过掩码筛选、编码、融合、域对抗与深度聚类，输出风险相关表示。
"""
import torch
import torch.nn as nn
from .components import (
    GradientReversalLayer, LearnableMask, Encoder,
    EfficientTensorFusion, DomainDiscriminator, DeepCluster
)


class DiseaseResistanceModel(nn.Module):
    """
    疾病抵抗力评估模型
    
    架构:
    1. 可学习掩码 - 筛选关键指标
    2. 编码器 - 各层级特征提取
    3. 张量融合 - 多层级特征融合
    4. 域判别器 - 域对抗训练
    5. 深度聚类 - 辅助分类
    6. 分类器 - 最终预测
    """
    
    def __init__(
        self,
        level_dims,
        hidden_dim=64,
        fusion_output_dim=128,
        num_domains=3,
        deep_cluster_temperature=2.0
    ):
        super(DiseaseResistanceModel, self).__init__()
        self.num_levels = len(level_dims)

        # 1. 可学习掩码模块
        self.masks = nn.ModuleList([
            LearnableMask(dim) for dim in level_dims
        ])

        # 2. 编码器模块
        self.encoders = nn.ModuleList([
            Encoder(dim, hidden_dim, hidden_dim) for dim in level_dims
        ])

        # 3. 高效张量融合模块
        self.tensor_fusion = EfficientTensorFusion(
            self.num_levels,
            [hidden_dim] * self.num_levels,
            output_dim=fusion_output_dim
        )

        # 4. 域判别器
        self.grl = GradientReversalLayer()
        self.domain_discriminator = DomainDiscriminator(
            fusion_output_dim, hidden_dim, num_domains
        )

        # 5. 深度聚类模块
        self.deep_cluster = DeepCluster(
            fusion_output_dim,
            hidden_dim,
            num_clusters=3,
            temperature=deep_cluster_temperature
        )

        # 6. 分类器（为后续有监督微调预留；纯无监督阶段可不作为主监督信号）
        self.classifier = nn.Sequential(
            nn.Linear(fusion_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 3)  # 3分类
        )

    def forward(self, x_levels, domain_labels=None, grl_alpha=1.0):
        """
        前向传播
        
        Args:
            x_levels: 各层级输入特征列表
            domain_labels: 域标签（用于训练）
            grl_alpha: 梯度反转层参数
        
        Returns:
            dict: 包含所有输出的字典
        """
        # 1. 应用可学习掩码
        masked_features = []
        mask_weights = []
        for i, x in enumerate(x_levels):
            masked_x, weights = self.masks[i](x)
            masked_features.append(masked_x)
            mask_weights.append(weights)

        # 2. 各层级特征提取
        encoded_features = [
            self.encoders[i](x) for i, x in enumerate(masked_features)
        ]

        # 3. 多层次特征融合
        fused_tensor = self.tensor_fusion(encoded_features)

        # 4. 域判别（对抗训练）
        domain_pred = None
        if domain_labels is not None:
            reversed_features = self.grl(fused_tensor, alpha=grl_alpha)
            domain_pred = self.domain_discriminator(reversed_features)

        # 5. 深度聚类
        cluster_encoded, cluster_prob = self.deep_cluster(fused_tensor)

        # 6. 分类
        resistance_pred = self.classifier(fused_tensor)

        return {
            'fused_features': fused_tensor,
            'mask_weights': mask_weights,
            'domain_pred': domain_pred,
            'cluster_encoded': cluster_encoded,
            'cluster_prob': cluster_prob,
            'resistance_pred': resistance_pred
        }

    def get_key_indicators(self, top_k=3):
        """
        获取各层级关键指标索引
        
        Args:
            top_k: 返回前k个重要特征的索引
        
        Returns:
            list: 各层级的关键指标索引列表
        """
        key_indicators = []
        for i, mask in enumerate(self.masks):
            weights = torch.sigmoid(mask.mask.data)
            k = min(top_k, len(weights))
            top_indices = torch.topk(weights, k)[1]
            key_indicators.append(top_indices.cpu().numpy())
        return key_indicators
    
    def predict(self, x_levels):
        """
        预测接口 - 用于推理
        
        Args:
            x_levels: 各层级输入特征
        
        Returns:
            tuple: (预测类别, 各类别概率)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x_levels)
            probs = torch.softmax(outputs['resistance_pred'], dim=1)
            preds = torch.argmax(probs, dim=1)
        return preds, probs
