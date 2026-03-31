"""
项目主入口：
在 GSE202739 单细胞数据上执行无监督聚类训练与风险分层导出。
"""

import argparse
import json
import os
import sys

import torch

# Windows 控制台编码兼容处理，避免中文日志乱码
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from models import DiseaseResistanceModel, CombinedLoss
from utils import Trainer, EarlyStopping
from utils.data_loader import MultiLevelDataset, load_scRNA_mtx_data
from utils.evaluator import evaluate_clustering

from sklearn.cluster import KMeans
import numpy as np


def main():
    # -----------------------------
    # 1) 命令行参数定义
    # -----------------------------
    parser = argparse.ArgumentParser()
    default_data_dir = os.environ.get(
        "GSE202739_DIR",
        os.path.join(_PROJECT_ROOT, "data", "GSE202739"),
    )
    parser.add_argument("--data_dir", type=str, required=False, default=default_data_dir,
                        help=f"GSE data directory (default: {default_data_dir})")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_cells",
        type=int,
        default=8000,
        help="Maximum number of cells to load",
    )
    parser.add_argument(
        "--n_genes",
        type=int,
        default=150,
        help="Top variable genes; should be divisible by n_levels",
    )
    parser.add_argument("--n_levels", type=int, default=5, help="Number of input levels (default 5)")
    parser.add_argument(
        "--domain_k",
        type=int,
        default=4,
        help="Pseudo-domain count for domain adversarial learning",
    )
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument(
        "--lambda_domain",
        type=float,
        default=0.2,
        help="Domain adversarial loss weight",
    )
    parser.add_argument("--lambda_cluster", type=float, default=1.0, help="DEC clustering loss weight")
    parser.add_argument(
        "--lambda_balance",
        type=float,
        default=0.3,
        help="Cluster balance regularization weight",
    )
    parser.add_argument(
        "--lambda_marginal",
        type=float,
        default=0.2,
        help="Unsupervised batch marginal KL(Uniform || mean(q)); stronger anti-collapse than entropy alone",
    )
    parser.add_argument(
        "--lambda_sharpness",
        type=float,
        default=0.03,
        help="Unsupervised sample-entropy minimization for sharper cluster assignments",
    )
    parser.add_argument(
        "--cluster_warmup_epochs",
        type=int,
        default=10,
        help="Linearly ramp lambda_cluster from 0 to target over this many epochs (0=off)",
    )
    parser.add_argument(
        "--deep_cluster_temperature",
        type=float,
        default=4.0,
        help="DeepCluster soft assignment temperature",
    )
    parser.add_argument(
        "--no_domain_adapt",
        action="store_true",
        help="Ablation: disable domain adversarial training",
    )
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save_path", type=str, default="models/risk_cluster_best.pth")
    parser.add_argument("--results_val_path", type=str, default="results/risk_cluster_val.csv")
    parser.add_argument("--results_test_path", type=str, default="results/risk_cluster_test.csv")
    parser.add_argument("--kmeans3_trials", type=int, default=15, help="KMeans3 trial count")
    parser.add_argument("--kmeans3_balance_weight", type=float, default=1.0, help="KMeans3 balance weight")
    parser.add_argument(
        "--kmeans3_min_frac",
        type=float,
        default=0.08,
        help="Minimum cluster fraction threshold for KMeans3 fallback",
    )
    parser.add_argument(
        "--research_summary_path",
        type=str,
        default="results/risk_cluster_summary.json",
        help="Path to save research summary JSON",
    )
    args = parser.parse_args()

    # 对齐研究设定：当启用伪域时，默认开启非零域对抗权重
    if args.domain_k > 0 and args.lambda_domain <= 0 and not args.no_domain_adapt:
        args.lambda_domain = 0.15
        print(
            "[Config] domain_k>0 and lambda_domain<=0: auto-set lambda_domain=0.15. "
            "For ablation use --lambda_domain 0 --no_domain_adapt"
        )
    if args.domain_k == 0 and args.lambda_domain > 0:
        args.lambda_domain = 0.0
        print("[Config] domain_k=0: lambda_domain is set to 0.")

    # -----------------------------
    # 2) 运行设备与基础配置打印
    # -----------------------------
    # 设备选择（优先 CUDA）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("GSE202739 clustering training (unsupervised)")
    print("=" * 60)
    print(f"device={device}, seed={args.seed}")
    print(
        f"Config: n_levels={args.n_levels} | domain_k={args.domain_k} | "
        f"lambda_domain={args.lambda_domain} | lambda_cluster={args.lambda_cluster} | "
        f"lambda_marginal={args.lambda_marginal} | lambda_sharpness={args.lambda_sharpness} | "
        f"cluster_warmup_epochs={args.cluster_warmup_epochs} | "
        f"DeepCluster T={args.deep_cluster_temperature}"
    )

    # 解析 GEO 数据文件路径
    barcodes_path = os.path.join(args.data_dir, "GSE202739_barcodes.tsv", "barcodes.tsv")
    features_path = os.path.join(args.data_dir, "GSE202739_features.tsv", "features.tsv")
    mtx_path = os.path.join(args.data_dir, "GSE202739_matrix.mtx", "matrix.mtx")

    for p in [barcodes_path, features_path, mtx_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    # -----------------------------
    # 3) 准备输出目录（模型与结果）
    # -----------------------------
    # 创建输出目录
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.results_val_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.results_test_path), exist_ok=True)

    # 加载 scRNA 数据，返回 train/val/test、每层维度、基因符号等
    train_data, val_data, test_data, level_dims, barcodes, split_idx, top_gene_symbols = load_scRNA_mtx_data(
        mtx_path=mtx_path,
        barcodes_path=barcodes_path,
        features_path=features_path,
        n_levels=args.n_levels,
        n_genes=args.n_genes,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        max_cells=args.max_cells,
        domain_k=args.domain_k,
    )
    train_levels, train_domains, _ = train_data
    val_levels, val_domains, _ = val_data
    test_levels, test_domains, _ = test_data
    # split_idx = (train_idx, val_idx, test_idx)，后续可用于样本追踪

    if top_gene_symbols is None:
        print("[WARN] Gene symbols not loaded; marker-based scoring will degrade to fallback behavior.")

    # 默认抗病毒 marker 基因（用于后处理评分）
    default_marker_genes = [
        "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "OAS2", "STAT1", "IRF7",
        "IFI6", "IFI27", "RSAD2", "CMPK2"
    ]

    # 兼容 domain_k=0：构造全0域标签，统一后续流程
    if train_domains is None:
        train_domains = torch.zeros(train_levels[0].size(0), dtype=torch.long)
        val_domains = torch.zeros(val_levels[0].size(0), dtype=torch.long)
        test_domains = torch.zeros(test_levels[0].size(0), dtype=torch.long)

    # return_index=True：用于 DEC 训练时按索引回填固定目标分布 p
    train_dataset = MultiLevelDataset(train_levels, train_domains, resistance_labels=None, return_index=True)
    val_dataset = MultiLevelDataset(val_levels, val_domains, resistance_labels=None, return_index=True)
    test_dataset = MultiLevelDataset(test_levels, test_domains, resistance_labels=None, return_index=True)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    num_domains = len(torch.unique(train_domains))
    # 这里的域数来自伪域标签（或全0域），用于域判别器输出维度

    # 构建模型、损失函数与优化器
    model = DiseaseResistanceModel(
        level_dims=level_dims,
        hidden_dim=32,
        fusion_output_dim=64,
        num_domains=num_domains,
        deep_cluster_temperature=args.deep_cluster_temperature
    ).to(device)

    criterion = CombinedLoss(
        lambda_domain=args.lambda_domain,
        lambda_cluster=args.lambda_cluster,
        lambda_balance=args.lambda_balance,
        lambda_marginal=args.lambda_marginal,
        lambda_sharpness=args.lambda_sharpness,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    trainer = Trainer(
        model,
        criterion,
        optimizer,
        device,
        scheduler=scheduler,
        cluster_warmup_epochs=args.cluster_warmup_epochs,
    )
    # warmup 作用：前期减小 cluster loss 影响，避免一开始聚类目标过强导致不稳定
    if args.lambda_marginal and args.lambda_marginal > 0:
        print(
            f"[Config] Anti-collapse: KL(Uniform||mean(q)), lambda_marginal={args.lambda_marginal}"
        )
    if args.lambda_sharpness and args.lambda_sharpness > 0:
        print(
            f"[Config] Cluster sharpness: sample entropy minimization, "
            f"lambda_sharpness={args.lambda_sharpness}"
        )
    if args.cluster_warmup_epochs > 0:
        print(
            f"[Config] lambda_cluster warmup: 0 -> {args.lambda_cluster} "
            f"over {args.cluster_warmup_epochs} epochs"
        )
    print("Initializing cluster centers...")
    # 用训练集融合特征先做一次 KMeans 初始化聚类中心，提高收敛稳定性
    trainer.init_cluster_centers(train_loader)

    # 聚类模式下，早停监控验证集聚类评分（而非分类准确率）
    early_stopping = EarlyStopping(patience=args.patience, mode="max")

    print("Start clustering training...")
    trainer.fit(
        train_loader,
        val_loader,
        epochs=args.epochs,
        early_stopping=early_stopping,
        save_path=args.save_path
    )

    # 加载 best checkpoint
    if os.path.exists(args.save_path):
        try:
            checkpoint = torch.load(
                args.save_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(args.save_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    # -----------------------------
    # 4) 训练后评估与分层导出
    # -----------------------------
    # 评估
    print("验证集评估...")
    results_val = evaluate_clustering(model, val_loader, criterion, device)
    print(results_val)

    print("测试集评估...")
    results_test = evaluate_clustering(model, test_loader, criterion, device)
    print(results_test)

    # 计算每个样本的 marker 代理分数
    def compute_marker_scores(loader):
        """
        计算每个样本的 marker proxy 分数。
        规则：
        - 若 top_gene_symbols 可用，则仅对默认 marker 基因求均值；
        - 否则退化为全输入均值（仅作为兜底）。
        """
        model.eval()
        num_levels = len(model.masks)
        marker_set = set(default_marker_genes)
        marker_indices = None
        if top_gene_symbols is not None:
            marker_indices = [i for i, g in enumerate(top_gene_symbols) if g in marker_set]

        marker_score_all = []
        with torch.no_grad():
            for batch in loader:
                x_concat = torch.cat(
                    [batch[f'level_{i}'] for i in range(num_levels)],
                    dim=1,
                )
                if marker_indices is not None and len(marker_indices) > 0:
                    score = x_concat[:, marker_indices].mean(dim=1)
                else:
                    score = x_concat.mean(dim=1)
                marker_score_all.append(score.detach().cpu().numpy())
        if not marker_score_all:
            raise RuntimeError("compute_marker_scores: loader 为空")
        return np.concatenate(marker_score_all, axis=0)

    def build_unsup_risk_map(n_clusters=3):
        """基于聚类中心范数构造纯无监督风险映射。"""
        centers = getattr(model.deep_cluster, "cluster_centers", None)
        if centers is None:
            raise RuntimeError("DeepCluster 尚未初始化 cluster_centers")
        c = centers.detach().cpu().numpy()
        if c.shape[0] < n_clusters:
            raise RuntimeError(f"cluster_centers 数量不足: {c.shape[0]} < {n_clusters}")
        center_norm = np.linalg.norm(c[:n_clusters], axis=1)
        order = np.argsort(center_norm)  # small -> low, large -> high
        # 约定：中心范数越大，风险级别越高（仅用于无监督映射，不代表生物学因果）
        return {int(order[0]): "low", int(order[1]): "mid", int(order[2]): "high"}

    def apply_risk_map(cluster_ids, risk_map):
        """将簇 ID 批量映射为 low/mid/high，并返回计数统计。"""
        cluster_ids = np.asarray(cluster_ids)
        risk_labels = np.array([risk_map[int(c)] for c in cluster_ids], dtype=object)
        risk_counts = {r: int(np.sum(risk_labels == r)) for r in ["low", "mid", "high"]}
        return risk_labels, risk_counts

    def risk_by_equal_thirds(marker_scores):
        """按 marker 代理分数做三等分（辅助分层）。"""
        s = np.asarray(marker_scores).ravel()
        n = int(s.size)
        order = np.argsort(s)
        out = np.empty(n, dtype=object)
        i0 = n // 3
        i1 = 2 * n // 3
        out[order[:i0]] = "low"
        out[order[i0:i1]] = "mid"
        out[order[i1:]] = "high"
        return out

    # 主分层：按 DeepCluster 中心映射 low/mid/high
    val_marker_scores = compute_marker_scores(val_loader)
    test_marker_scores = compute_marker_scores(test_loader)
    val_deep_cluster_ids = np.asarray(results_val["cluster_predictions"], dtype=int)
    test_deep_cluster_ids = np.asarray(results_test["cluster_predictions"], dtype=int)
    unsup_risk_map = build_unsup_risk_map(n_clusters=3)
    val_risk_unsup, val_risk_unsup_counts = apply_risk_map(val_deep_cluster_ids, unsup_risk_map)
    test_risk_unsup, test_risk_unsup_counts = apply_risk_map(test_deep_cluster_ids, unsup_risk_map)
    print(f"[DeepCluster unsup risk] val risk_counts: {val_risk_unsup_counts} | map={unsup_risk_map}")
    print(f"[DeepCluster unsup risk] test risk_counts: {test_risk_unsup_counts} | map={unsup_risk_map}")

    # marker 三等分仅作为辅助对照
    val_risk_tertile = risk_by_equal_thirds(val_marker_scores)
    test_risk_tertile = risk_by_equal_thirds(test_marker_scores)
    print(
        "[Marker tertile] val:",
        {r: int(np.sum(val_risk_tertile == r)) for r in ["low", "mid", "high"]},
    )
    print(
        "[Marker tertile] test:",
        {r: int(np.sum(test_risk_tertile == r)) for r in ["low", "mid", "high"]},
    )

    # 在嵌入空间上执行 KMeans3 后处理，提升分层稳定性
    def assign_kmeans3(loader, split_name):
        """
        在 cluster_encoded 上做 3 类 KMeans 后处理。
        若类别严重不均衡，则逐级回退：
        emb -> emb+marker -> marker1d -> marker三等分。
        """
        model.eval()
        num_levels = len(model.masks)
        emb_all = []
        marker_score_all = []

        marker_set = set(default_marker_genes)
        marker_indices = None
        if top_gene_symbols is not None:
            marker_indices = [i for i, g in enumerate(top_gene_symbols) if g in marker_set]

        with torch.no_grad():
            for batch in loader:
                x_levels = [batch[f'level_{i}'].to(device) for i in range(num_levels)]
                domain_labels = batch.get('domain', None)
                if domain_labels is not None:
                    domain_labels = domain_labels.to(device)
                outputs = model(x_levels, domain_labels=domain_labels)
                emb = outputs.get('cluster_encoded', None)
                if emb is None:
                    continue
                emb_all.append(emb.detach().cpu().numpy())

                # marker score: 用选中的 top genes 的 z-score 均值（越大 -> 抗病力越高）
                x_concat = torch.cat([batch[f'level_{i}'] for i in range(num_levels)], dim=1)
                if marker_indices is not None and len(marker_indices) > 0:
                    score = x_concat[:, marker_indices].mean(dim=1)
                else:
                    score = x_concat.mean(dim=1)
                marker_score_all.append(score.detach().cpu().numpy())

        if not emb_all:
            raise RuntimeError(f"[{split_name}] 未能提取 cluster_encoded")
        emb_all = np.concatenate(emb_all, axis=0)
        marker_score_all = np.concatenate(marker_score_all, axis=0)
        marker_z = (marker_score_all - np.mean(marker_score_all)) / (np.std(marker_score_all) + 1e-8)
        emb_marker = np.concatenate([emb_all, marker_z.reshape(-1, 1)], axis=1)
        marker_1d = marker_z.reshape(-1, 1)

        n_clusters = 3

        def _min_frac(labels_arr):
            """返回最小簇占比，用于衡量聚类是否过度不均衡。"""
            uniq, cnts = np.unique(labels_arr, return_counts=True)
            if len(uniq) < n_clusters:
                return 0.0
            counts = np.zeros(n_clusters, dtype=np.float64)
            for u, c in zip(uniq.tolist(), cnts.tolist()):
                counts[int(u)] = float(c)
            p = counts / (np.sum(counts) + 1e-10)
            return float(np.min(p))

        def _kmeans_best_on(Z, split_tag):
            # 多次随机初始化，选择“均衡性评分”最优的结果
            best_l = None
            best_sc = None
            best_sz = None
            for t in range(args.kmeans3_trials):
                km = KMeans(n_clusters=n_clusters, n_init=10, random_state=args.seed + t)
                labels = km.fit_predict(Z)
                uniq, cnts = np.unique(labels, return_counts=True)
                if len(uniq) < n_clusters:
                    continue
                counts = np.zeros(n_clusters, dtype=np.float64)
                for u, c in zip(uniq.tolist(), cnts.tolist()):
                    counts[int(u)] = float(c)
                p = counts / (np.sum(counts) + 1e-10)
                entropy = -np.sum(p * np.log(p + 1e-12))
                entropy_norm = float(entropy / (np.log(n_clusters) + 1e-12))
                min_frac = float(np.min(p))
                score = entropy_norm * args.kmeans3_balance_weight + min_frac
                if best_sc is None or score > best_sc:
                    best_sc = score
                    best_l = labels
                    best_sz = {int(u): int(c) for u, c in zip(uniq.tolist(), cnts.tolist())}
            if best_l is None:
                km = KMeans(n_clusters=n_clusters, n_init=10, random_state=args.seed)
                best_l = km.fit_predict(Z)
                uniq, cnts = np.unique(best_l, return_counts=True)
                best_sz = {int(u): int(c) for u, c in zip(uniq.tolist(), cnts.tolist())}
                best_sc = None
            return best_l, best_sz, best_sc, split_tag

        # 默认在 embedding 上聚类
        emb_labels, emb_size, _, _ = _kmeans_best_on(emb_all, "emb")
        best_labels = emb_labels
        best_cluster_size = emb_size
        chosen = "kmeans_emb"
        mf = _min_frac(best_labels)

        if mf < args.kmeans3_min_frac:
            # 若 embedding 结果过于不均衡，尝试加入 marker 信息纠偏
            em_labels, em_size, _, tag_em = _kmeans_best_on(emb_marker, "emb+marker_z")
            mf_em = _min_frac(em_labels)
            m1_labels, m1_size, _, tag_m1 = _kmeans_best_on(marker_1d, "marker_z1d")
            mf_m1 = _min_frac(m1_labels)
            # 优先选择 min_frac 更大的方案；这里直接比较 min_frac
            trips = [(mf_em, em_labels, em_size, tag_em), (mf_m1, m1_labels, m1_size, tag_m1)]
            trips.sort(key=lambda x: x[0], reverse=True)
            if trips[0][0] > mf:
                _, best_labels, best_cluster_size, chosen = trips[0]
                mf = trips[0][0]
                print(
                    f"[KMeans3] {split_name}: embedding clusters too imbalanced "
                    f"(min_frac={_min_frac(emb_labels):.4f}), switch to {chosen}, min_frac={mf:.4f}"
                )

        tertile_fallback = False
        if mf < args.kmeans3_min_frac:
            # 当 1D marker 的 KMeans 也不稳定时，回退到 marker 三等分
            # cluster 0/1/2 固定为 low/mid/high，保证近似 1:1:1
            n = int(marker_score_all.shape[0])
            order = np.argsort(marker_score_all)
            best_labels = np.zeros(n, dtype=np.int64)
            i0 = n // 3
            i1 = 2 * n // 3
            best_labels[order[:i0]] = 0
            best_labels[order[i0:i1]] = 1
            best_labels[order[i1:]] = 2
            best_cluster_size = {0: int(i0), 1: int(i1 - i0), 2: int(n - i1)}
            mf = _min_frac(best_labels)
            tertile_fallback = True
            chosen = "marker_tertile_equal_thirds"
            print(
                f"[KMeans3] {split_name}: still imbalanced after KMeans "
                f"(threshold {args.kmeans3_min_frac}), fallback to marker tertile, min_frac={mf:.4f}"
            )

        if tertile_fallback:
            risk_map = {0: "low", 1: "mid", 2: "high"}
            risk_labels = np.array([risk_map[int(c)] for c in best_labels], dtype=object)
        else:
            # 将 cluster_id 按 marker_score_mean 排序映射为 high/mid/low
            cluster_mean_score = {}
            for k in range(n_clusters):
                mask = best_labels == k
                if np.any(mask):
                    cluster_mean_score[k] = float(np.mean(marker_score_all[mask]))
                else:
                    cluster_mean_score[k] = -1e18

            order_keys = sorted(
                cluster_mean_score.keys(), key=lambda x: cluster_mean_score[x], reverse=True
            )
            risk_map = {order_keys[0]: "high", order_keys[1]: "mid", order_keys[2]: "low"}
            risk_labels = np.array([risk_map[int(c)] for c in best_labels], dtype=object)

        risk_counts = {r: int(np.sum(risk_labels == r)) for r in ["low", "mid", "high"]}
        print(f"[KMeans3] {split_name} cluster_size: {best_cluster_size} | risk_counts: {risk_counts}")
        post_meta = {
            "split": split_name,
            "kmeans3_postprocess_route": chosen,
            "used_marker_tertile_fallback": bool(tertile_fallback),
            "min_frac_final": float(mf),
            "cluster_size": {str(k): int(v) for k, v in best_cluster_size.items()},
            "risk_counts": risk_counts,
        }
        return best_labels, risk_labels, risk_map, post_meta

    # 分别对 val/test 执行同样的后处理流程
    k_val, k_val_risk, k_val_risk_map, k_val_post = assign_kmeans3(val_loader, "val")
    k_test, k_test_risk, k_test_risk_map, k_test_post = assign_kmeans3(test_loader, "test")

    # 保存 cluster assignments
    try:
        import pandas as pd

        # 主结果 CSV：以 risk_unsup / tier_paper 作为主汇报列
        pd.DataFrame({
            "cluster": results_val["cluster_predictions"],
            "risk": val_risk_unsup,
            "risk_unsup": val_risk_unsup,
            "marker_score": val_marker_scores,
            "risk_tertile": val_risk_tertile,
            "tier_paper": val_risk_unsup,
            "tier_aux_marker_tertile": val_risk_tertile,
        }).to_csv(args.results_val_path, index=False)
        pd.DataFrame({
            "cluster": results_test["cluster_predictions"],
            "risk": test_risk_unsup,
            "risk_unsup": test_risk_unsup,
            "marker_score": test_marker_scores,
            "risk_tertile": test_risk_tertile,
            "tier_paper": test_risk_unsup,
            "tier_aux_marker_tertile": test_risk_tertile,
        }).to_csv(args.results_test_path, index=False)
        print(f"[OK] 保存 val cluster: {args.results_val_path}")
        print(f"[OK] 保存 test cluster: {args.results_test_path}")

        # 保存 KMeans 3 结果
        base_val, _ = os.path.splitext(args.results_val_path)
        base_test, _ = os.path.splitext(args.results_test_path)
        pd.DataFrame({
            "cluster": k_val,
            "risk": k_val_risk,
            "marker_score": val_marker_scores,
            "matches_risk_tertile": (k_val_risk == val_risk_tertile),
            "matches_risk_unsup": (k_val_risk == val_risk_unsup),
        }).to_csv(f"{base_val}_kmeans3.csv", index=False)
        pd.DataFrame({
            "cluster": k_test,
            "risk": k_test_risk,
            "marker_score": test_marker_scores,
            "matches_risk_tertile": (k_test_risk == test_risk_tertile),
            "matches_risk_unsup": (k_test_risk == test_risk_unsup),
        }).to_csv(f"{base_test}_kmeans3.csv", index=False)
        print(f"[OK] 保存 val KMeans3: {base_val}_kmeans3.csv")
        print(f"[OK] 保存 test KMeans3: {base_test}_kmeans3.csv")
        summary = {
            # summary JSON 用于复现实验配置与结果归档
            "risk_standard": {
                "scheme": "pure_unsupervised",
                "primary_columns": ["risk_unsup", "tier_paper"],
                "aux_columns": ["cluster", "risk_tertile", "tier_aux_marker_tertile", "marker_score"],
            },
            "run": {
                "device": str(device),
                "hyperparams": {k: getattr(args, k) for k in sorted(vars(args)) if not k.startswith("_")},
            },
            "deep_cluster_eval": {
                "val": {
                    "cluster_size": ({str(k): int(v) for k, v in results_val["cluster_size"].items()} if results_val.get("cluster_size") else None),
                    "silhouette": (float(results_val["silhouette"]) if results_val.get("silhouette") is not None else None),
                },
                "test": {
                    "cluster_size": ({str(k): int(v) for k, v in results_test["cluster_size"].items()} if results_test.get("cluster_size") else None),
                    "silhouette": (float(results_test["silhouette"]) if results_test.get("silhouette") is not None else None),
                },
            },
            "risk_tertile_counts": {
                "val": {r: int(np.sum(val_risk_tertile == r)) for r in ["low", "mid", "high"]},
                "test": {r: int(np.sum(test_risk_tertile == r)) for r in ["low", "mid", "high"]},
            },
            "kmeans3_postprocess": {"val": k_val_post, "test": k_test_post},
            "output_files": {
                "main_val": args.results_val_path,
                "main_test": args.results_test_path,
                "kmeans3_val": f"{os.path.splitext(args.results_val_path)[0]}_kmeans3.csv",
                "kmeans3_test": f"{os.path.splitext(args.results_test_path)[0]}_kmeans3.csv",
                "checkpoint": args.save_path,
            },
        }
        os.makedirs(os.path.dirname(args.research_summary_path) or ".", exist_ok=True)
        with open(args.research_summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, ensure_ascii=False, indent=2)
        print(f"[OK] Saved research summary: {args.research_summary_path}")

        print("\n" + "=" * 72)
        print("[Research Output Mapping]")
        print("-" * 72)
        print("  - Primary unsupervised tiers: risk_unsup / tier_paper")
        dom_note = (
            f"lambda_domain={args.lambda_domain} (domain adversarial active)."
            if args.lambda_domain and args.lambda_domain > 0
            else "Domain adversarial is not active (domain_k=0 or --no_domain_adapt)."
        )
        print(f"  - Domain adaptation: {dom_note}")
        print("  - Main reporting columns: risk_unsup / tier_paper")
        print("  - Auxiliary columns: cluster / risk / risk_tertile")
        print("  - KMeans3 route: val={0}, test={1}".format(
            k_val_post["kmeans3_postprocess_route"],
            k_test_post["kmeans3_postprocess_route"],
        ))
        print("=" * 72 + "\n")
    except Exception as e:
        print(f"[WARN] 保存 CSV 失败: {e}")


if __name__ == "__main__":
    main()


