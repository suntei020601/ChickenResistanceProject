# Chicken Resistance Unsupervised Clustering

Standard entrypoint: `main.py`

中文完整使用文档：`使用说明.md`

This project runs end-to-end unsupervised training on GSE202739 single-cell data, with:
- learnable masks
- multi-level encoders
- tensor fusion
- optional domain-adversarial training
- DeepCluster (K=3)

## Default data directory

`data/GSE202739/`

Required files:
- `GSE202739_barcodes.tsv/barcodes.tsv`
- `GSE202739_features.tsv/features.tsv`
- `GSE202739_matrix.mtx/matrix.mtx`

## Run

```bash
python main.py --max_cells 8000 --epochs 35 --patience 15
```

Or double-click `run.bat` on Windows.

## Main outputs

- `results/risk_cluster_val.csv`
- `results/risk_cluster_test.csv`
- `results/risk_cluster_summary.json`

Key output columns:
- `risk_unsup` / `tier_paper`: primary unsupervised risk tiers
- `risk_tertile`: marker-based auxiliary comparison
- `cluster` / `risk`: discrete deep-cluster outputs

