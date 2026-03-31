"""
损失函数模块：
将域对抗与深度聚类相关约束组合到统一训练目标中。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """
    组合损失函数
    包含分类损失、域分类损失和聚类损失
    """
    
    def __init__(
        self,
        lambda_domain=0.3,
        lambda_cluster=0.3,
        lambda_balance=0.0,
        lambda_marginal=0.0,
        lambda_sharpness=0.0,
        class_weights=None
    ):
        super(CombinedLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        self.lambda_domain = lambda_domain
        self.lambda_cluster = lambda_cluster
        self.lambda_balance = lambda_balance
        # 无监督：batch 内软分配边际趋近均匀，KL(Uniform || mean(q))，避免某一簇边际为零（塌缩）
        self.lambda_marginal = float(lambda_marginal)
        # 无监督：鼓励单样本软分配更明确（降低样本熵），提升可分性
        self.lambda_sharpness = float(lambda_sharpness)

    def forward(self, outputs, resistance_labels=None,
                domain_labels=None, cluster_targets=None):
        """
        计算组合损失
        
        Args:
            outputs: 模型输出字典
            resistance_labels: 抵抗力标签
            domain_labels: 域标签
            cluster_targets: 聚类目标分布
        
        Returns:
            tuple: (总损失, 损失组件字典)
        """
        total_loss = 0
        loss_components = {}

        # 1) 分类损失（有标签时启用）
        if resistance_labels is not None:
            cls_loss = self.ce_loss(outputs['resistance_pred'], resistance_labels)
            total_loss += cls_loss
            loss_components['cls_loss'] = cls_loss.item()

        # 2) 域分类损失（通过 GRL 与特征提取器形成对抗）
        if domain_labels is not None and outputs['domain_pred'] is not None:
            domain_loss = self.ce_loss(outputs['domain_pred'], domain_labels)
            total_loss += self.lambda_domain * domain_loss
            loss_components['domain_loss'] = domain_loss.item()

        # 3) 聚类损失（DEC 风格 KL）
        if cluster_targets is not None and outputs['cluster_prob'] is not None:
            if cluster_targets.size(0) != outputs['cluster_prob'].size(0):
                cluster_targets = cluster_targets[:outputs['cluster_prob'].size(0)]
            
            log_q = torch.log(outputs['cluster_prob'] + 1e-10)
            cluster_loss = self.kl_loss(log_q, cluster_targets)
            total_loss += self.lambda_cluster * cluster_loss
            loss_components['cluster_loss'] = cluster_loss.item()

            # 平衡正则：避免所有样本塌缩到同一簇
            if self.lambda_balance and self.lambda_balance > 0:
                q = outputs['cluster_prob']  # (batch, K)
                cluster_freq = torch.sum(q, dim=0)  # (K,)
                cluster_freq = cluster_freq / (torch.sum(cluster_freq) + 1e-10)
                balance_loss = torch.sum(cluster_freq * torch.log(cluster_freq + 1e-10))
                total_loss += self.lambda_balance * balance_loss
                loss_components['balance_loss'] = balance_loss.item()

            # 与 lambda_balance（边际熵）互补：KL(U||bar_q) 对 bar_q→0 的梯度更强，更不监督地推开各簇占用率
            if self.lambda_marginal and self.lambda_marginal > 0:
                q = outputs['cluster_prob']
                k = int(q.size(1))
                bar_q = q.mean(dim=0)
                # 适度平滑边际：减轻 KL(U||bar) 在极小 bar_k 时的过激梯度，减轻与 argmax 的割裂
                bar_q = bar_q + (1e-2 / float(k))
                bar_q = bar_q / (bar_q.sum() + 1e-10)
                target_u = torch.full_like(bar_q, 1.0 / float(k))
                log_bar = torch.log(bar_q + 1e-10).unsqueeze(0)
                marginal_kl = self.kl_loss(log_bar, target_u.unsqueeze(0))
                total_loss += self.lambda_marginal * marginal_kl
                loss_components['marginal_kl_loss'] = marginal_kl.item()

            # 样本级锐化：最小化每个样本的分配熵，增强簇分离（与 marginal 抗塌缩互补）
            if self.lambda_sharpness and self.lambda_sharpness > 0:
                q = outputs['cluster_prob']
                sample_entropy = -torch.sum(q * torch.log(q + 1e-10), dim=1).mean()
                total_loss += self.lambda_sharpness * sample_entropy
                loss_components['sharpness_entropy_loss'] = sample_entropy.item()

        loss_components['total_loss'] = total_loss.item()
        return total_loss, loss_components
