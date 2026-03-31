# Project Structure

- `main.py`: standardized main entrypoint
- `run.bat`: Windows quick run script
- `models/`: model architecture and loss
- `utils/`: data loader, trainer, evaluator
- `data/GSE202739/`: dataset files
- `results/`: generated outputs

Main execution chain:

`main.py` -> `utils/data_loader.py` -> `models/*` -> `utils/trainer.py` -> `utils/evaluator.py`

