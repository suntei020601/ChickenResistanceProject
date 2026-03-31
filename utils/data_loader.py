"""
数据加载模块：
负责将 10x 单细胞 mtx 数据转换为模型可用的多层级输入。
"""
import torch
import numpy as np
import os
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import random


def set_seed(seed=42):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class MultiLevelDataset(Dataset):
    """多层级数据集"""
    
    def __init__(self, x_levels, domain_labels=None, resistance_labels=None, return_index=False):
        self.data = {}
        for i, x in enumerate(x_levels):
            self.data[f'level_{i}'] = x
        if domain_labels is not None:
            self.data['domain'] = domain_labels
        if resistance_labels is not None:
            self.data['resistance'] = resistance_labels
        self.length = x_levels[0].size(0)
        self.return_index = return_index

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        item = {key: self.data[key][idx] for key in self.data}
        if self.return_index:
            item["index"] = torch.tensor(idx, dtype=torch.long)
        return item


def load_scRNA_mtx_data(
    mtx_path,
    barcodes_path,
    features_path=None,
    n_levels=5,
    n_genes=30,
    val_size=0.2,
    test_size=0.2,
    seed=42,
    max_cells=5000,
    domain_k=4
):
    """
    从 10x scRNA 稀疏计数矩阵（mtx + barcodes + features）构建多层级输入。

    设计原则：
    - 先按方差选 top-n_genes，再均分成 n_levels 路输入；
    - 聚类任务不返回 resistance 标签；
    - domain 标签由表达空间 KMeans 伪造，用于域对抗分支训练。
    """
    import numpy as _np
    from scipy.io import mmread
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler as _StandardScaler

    set_seed(seed)

    # 读取 barcodes（细胞 ID）
    with open(barcodes_path, "r", encoding="utf-8") as f:
        barcodes = [line.strip() for line in f if line.strip()]
    n_cells_total = len(barcodes)

    # 读取稀疏矩阵：行=基因，列=细胞
    X = mmread(mtx_path)  # scipy 稀疏矩阵
    # mmread 通常返回 coo_matrix，这里转 csr 便于高效切片
    X = X.tocsr()
    if X.shape[1] != n_cells_total:
        raise ValueError(f"mtx cell 数({X.shape[1]}) 与 barcodes 数({n_cells_total}) 不一致")

    # 为了加速训练：先对细胞做子采样（后续方差选择基于该子集）
    rng = _np.random.default_rng(seed)
    if max_cells is not None and n_cells_total > max_cells:
        cell_idx = rng.choice(n_cells_total, size=max_cells, replace=False)
        cell_idx = _np.sort(cell_idx)
        X = X[:, cell_idx]
        barcodes = [barcodes[i] for i in cell_idx]
    n_cells = len(barcodes)

    if n_genes % n_levels != 0:
        raise ValueError("n_genes 必须能被 n_levels 整除，才能形成等维 level 切分")
    level_dim = n_genes // n_levels

    # 读取 features：用于记录 gene symbol（后处理映射 marker 时使用）
    gene_symbols = None
    if features_path is not None and os.path.exists(features_path):
        # features.tsv 格式：gene_id <tab> gene_symbol <tab> gene_type
        # 注意顺序必须与 matrix.mtx 的行顺序一致
        gene_symbols = []
        with open(features_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    gene_symbols.append(parts[1])
                else:
                    gene_symbols.append(parts[0])
        if len(gene_symbols) != X.shape[0]:
            raise ValueError(
                f"features 行数({len(gene_symbols)})与 matrix 行数({X.shape[0]})不一致"
            )

    # 按方差选择 top genes（包含零表达）
    X_csr = X.tocsr()
    gene_sum = _np.asarray(X_csr.sum(axis=1)).reshape(-1)
    gene_sumsq = _np.asarray(X_csr.power(2).sum(axis=1)).reshape(-1)
    mean = gene_sum / float(n_cells)
    mean_sq = gene_sumsq / float(n_cells)
    var = mean_sq - mean * mean
    top_gene_idx = _np.argsort(var)[-n_genes:]
    if gene_symbols is not None:
        top_gene_symbols = [gene_symbols[i] for i in top_gene_idx.tolist()]
    else:
        top_gene_symbols = None

    # 构建表达矩阵：cells x n_genes
    X_top = X_csr[top_gene_idx, :].T  # cells x n_genes (still sparse)
    X_top_dense = X_top.toarray().astype(_np.float32, copy=False)

    # 标准化：对每个基因做 z-score
    scaler = _StandardScaler()
    X_top_dense = scaler.fit_transform(X_top_dense).astype(_np.float32, copy=False)

    # 切分成 n_levels 路视图（对应多层级输入代理）
    X_levels = []
    for i in range(n_levels):
        start = i * level_dim
        end = (i + 1) * level_dim
        X_levels.append(torch.tensor(X_top_dense[:, start:end], dtype=torch.float32))

    # 生成伪域标签：在标准化表达上做聚类
    if domain_k is not None and domain_k > 0:
        km = MiniBatchKMeans(n_clusters=domain_k, random_state=seed, n_init=10)
        domains = km.fit_predict(X_top_dense).astype(_np.int64)
        domains_t = torch.tensor(domains, dtype=torch.long)
    else:
        domains_t = None

    # 划分 train/val/test
    indices = list(range(n_cells))
    trainval_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed
    )

    val_fraction_of_trainval = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=val_fraction_of_trainval,
        random_state=seed
    )

    def _subset_levels(idx_list):
        return [lvl[idx_list] for lvl in X_levels]

    train_levels = _subset_levels(train_idx)
    val_levels = _subset_levels(val_idx)
    test_levels = _subset_levels(test_idx)

    train_domains = domains_t[train_idx] if domains_t is not None else None
    val_domains = domains_t[val_idx] if domains_t is not None else None
    test_domains = domains_t[test_idx] if domains_t is not None else None

    train_data = (train_levels, train_domains, None)
    val_data = (val_levels, val_domains, None)
    test_data = (test_levels, test_domains, None)

    level_dims = [level_dim] * n_levels
    print(f"  scRNA: cells={n_cells}, genes_total={X.shape[0]}, top_genes={n_genes}")
    print(f"  划分: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    return (
        train_data,
        val_data,
        test_data,
        level_dims,
        barcodes,
        (train_idx, val_idx, test_idx),
        top_gene_symbols,
    )
