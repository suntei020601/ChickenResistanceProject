"""
评估器模块：
在无监督聚类场景下输出损失、簇分配和轮廓系数等指标。
"""
import torch
import numpy as np


def evaluate_clustering(model, dataloader, criterion, device):
    """
    聚类评估：
    - 输出 cluster 预测结果；
    - 计算 silhouette（若簇数量条件满足）；
    - 计算包含聚类项的平均损失。
    """
    from sklearn.metrics import silhouette_score

    model.eval()
    num_levels = len(model.masks)

    total_loss = 0.0
    all_cluster_preds = []
    all_embeddings = []

    with torch.no_grad():
        for batch in dataloader:
            x_levels = [batch[f'level_{i}'].to(device) for i in range(num_levels)]
            domain_labels = batch.get('domain', None)
            if domain_labels is not None:
                domain_labels = domain_labels.to(device)

            outputs = model(x_levels, domain_labels=domain_labels)

            # 计算聚类目标分布，用于让 loss 也包含 cluster_loss
            cluster_targets = None
            if (outputs['cluster_prob'] is not None and model.deep_cluster.cluster_centers is not None):
                cluster_targets = model.deep_cluster.target_distribution(outputs['cluster_prob'].detach())

            loss, _ = criterion(
                outputs,
                resistance_labels=None,
                domain_labels=domain_labels,
                cluster_targets=cluster_targets
            )
            total_loss += loss.item()

            cluster_prob = outputs['cluster_prob']
            preds = torch.argmax(cluster_prob, dim=1)
            all_cluster_preds.extend(preds.cpu().numpy())

            # 用 cluster_encoded 作为聚类 embedding（更贴合深度聚类分支）
            emb = outputs['cluster_encoded'].detach().cpu().numpy()
            all_embeddings.append(emb)

    avg_loss = total_loss / len(dataloader)
    all_embeddings = np.concatenate(all_embeddings, axis=0)
    all_cluster_preds = np.array(all_cluster_preds)

    sil = None
    try:
        if len(np.unique(all_cluster_preds)) > 1 and all_embeddings.shape[0] >= len(np.unique(all_cluster_preds)) + 1:
            sil = float(silhouette_score(all_embeddings, all_cluster_preds))
    except Exception:
        sil = None

    # 聚类规模
    unique, counts = np.unique(all_cluster_preds, return_counts=True)
    cluster_size = {int(u): int(c) for u, c in zip(unique.tolist(), counts.tolist())}

    return {
        "loss": avg_loss,
        "silhouette": sil,
        "cluster_predictions": all_cluster_preds,
        "cluster_size": cluster_size,
    }
