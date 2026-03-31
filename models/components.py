"""
模型组件模块
包含所有神经网络组件
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from sklearn.cluster import KMeans


class GradientReversalFunction(Function):
    """梯度反转函数 - 用于域对抗训练"""
    
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播时翻转梯度方向，实现“特征提取器 vs 域分类器”对抗
        output = grad_output.neg() * ctx.alpha
        return output, None


class GradientReversalLayer(nn.Module):
    """梯度反转层"""
    
    def __init__(self):
        super(GradientReversalLayer, self).__init__()

    def forward(self, x, alpha=1.0):
        return GradientReversalFunction.apply(x, alpha)


class LearnableMask(nn.Module):
    """可学习掩码模块 - 自动筛选关键指标"""
    
    def __init__(self, input_dim):
        super(LearnableMask, self).__init__()
        self.mask = nn.Parameter(torch.randn(input_dim) * 0.01)

    def forward(self, x):
        # mask_weights 取值在 (0,1)，可直接解释为“特征保留强度”
        mask_weights = torch.sigmoid(self.mask)
        masked_features = x * mask_weights
        return masked_features, mask_weights


class Encoder(nn.Module):
    """编码器模块 - 各层级特征提取"""
    
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class EfficientTensorFusion(nn.Module):
    """
    高效张量融合模块
    通过外积实现多层级特征融合，使用投影层降低维度
    """
    
    def __init__(self, num_levels, feature_dims, output_dim=128):
        super(EfficientTensorFusion, self).__init__()
        self.num_levels = num_levels
        self.feature_dims = feature_dims
        self.output_dim = output_dim

        # 为每个层级添加投影层
        self.projection_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, max(8, dim // 4)),
                nn.ReLU()
            ) for dim in feature_dims
        ])

        # 计算融合后的维度
        fusion_input_dim = 1
        for dim in [max(8, d // 4) for d in feature_dims]:
            fusion_input_dim *= (dim + 1)

        # 最终投影层
        self.projection = nn.Sequential(
            nn.Linear(fusion_input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )

    def forward(self, features):
        """
        输入：每个层级的编码特征列表 [B, D_i]
        输出：融合后的统一特征 [B, output_dim]
        """
        batch_size = features[0].size(0)

        # 投影降维
        projected_features = []
        for i, feat in enumerate(features):
            proj_feat = self.projection_layers[i](feat)
            projected_features.append(proj_feat)

        # 张量融合（外积）
        fused_tensor = None
        for i, feat in enumerate(projected_features):
            ones = torch.ones(batch_size, 1).to(feat.device)
            # 拼接常数 1，保留各模态的偏置与低阶信息
            extended_feat = torch.cat([ones, feat], dim=1)

            if i == 0:
                fused_tensor = extended_feat
            else:
                # 逐层外积展开：显式建模跨层级交互项
                fused_tensor = torch.einsum('bi,bj->bij', fused_tensor, extended_feat)
                fused_tensor = fused_tensor.reshape(batch_size, -1)

        # 最终投影
        reduced_features = self.projection(fused_tensor)
        return reduced_features


class DomainDiscriminator(nn.Module):
    """域判别器 - 用于学习跨域不变性特征"""
    
    def __init__(self, input_dim, hidden_dim, num_domains):
        super(DomainDiscriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_domains)
        )

    def forward(self, x):
        return self.net(x)


class DeepCluster(nn.Module):
    """深度聚类模块 - 用于无监督簇分配"""
    
    def __init__(self, input_dim, hidden_dim, num_clusters=3, temperature=2.0):
        super(DeepCluster, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        self.num_clusters = num_clusters
        self.cluster_centers = None
        self.temperature = float(temperature)

    def initialize_centers(self, features):
        """
        使用 KMeans 初始化聚类中心。
        若样本数不足 num_clusters，则随机补齐中心向量。
        """
        with torch.no_grad():
            if features.size(0) < self.num_clusters:
                self.cluster_centers = torch.randn(
                    self.num_clusters, features.size(1),
                    device=features.device
                )
                return

            encoded = self.encoder(features).cpu().numpy()
            n_clusters = min(self.num_clusters, encoded.shape[0])
            kmeans = KMeans(n_clusters=n_clusters, n_init=10)
            kmeans.fit(encoded)

            if n_clusters < self.num_clusters:
                remaining = torch.randn(
                    self.num_clusters - n_clusters,
                    encoded.shape[1], device=features.device
                )
                self.cluster_centers = torch.cat([
                    torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=features.device),
                    remaining
                ], dim=0)
            else:
                self.cluster_centers = torch.tensor(
                    kmeans.cluster_centers_,
                    dtype=torch.float32, device=features.device
                )

    def forward(self, x):
        encoded = self.encoder(x)
        if self.cluster_centers is None:
            # 首轮中心未初始化时，仅返回编码向量
            return encoded, None
        distances = torch.cdist(encoded, self.cluster_centers)
        # 温度系数：让 soft 分配不至于过于尖锐，减少“簇塌缩”
        soft_assign = F.softmax(-distances / self.temperature, dim=1)
        return encoded, soft_assign

    def target_distribution(self, q, cluster_freq=None):
        """
        计算目标分布 p（DEC/IDEC 风格）。
        如果提供 cluster_freq（K,），则使用全局簇频次而不是 batch 内求和，减少塌缩。
        """
        if cluster_freq is None:
            denom = torch.sum(q, dim=0)
        else:
            # 使用全局簇频次比 batch 频次更稳，能降低簇塌缩风险
            denom = cluster_freq
        weight = q ** 2 / (denom + 1e-10)
        return (weight.t() / torch.sum(weight, dim=1)).t()
