# Quick Start

## 1) Open project and interpreter

- Project path: `E:\ChickenResistanceProject`
- Python: `D:\Anaconda\envs\chicken\python.exe`

## 2) Check data path

Default:

`data/GSE202739/`

Must contain:
- `GSE202739_barcodes.tsv/barcodes.tsv`
- `GSE202739_features.tsv/features.tsv`
- `GSE202739_matrix.mtx/matrix.mtx`

## 3) Run training

```bash
python main.py --max_cells 8000 --epochs 35 --patience 15
```

## 4) Check outputs

- `results/risk_cluster_val.csv`
- `results/risk_cluster_test.csv`
- `results/risk_cluster_summary.json`

## 5) Primary result columns

- primary: `risk_unsup` / `tier_paper`
- auxiliary: `risk_tertile`
- cluster behavior: `cluster` / `risk`

