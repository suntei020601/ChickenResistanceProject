@echo off
chcp 65001 >nul
echo =========================================
echo   Chicken Resistance - Quick Start
echo =========================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.8+ not found.
    pause
    exit /b 1
)

echo [1/3] Checking environment...
python -c "import torch, numpy, pandas, sklearn" 2>nul
if errorlevel 1 (
    echo [INFO] Installing dependencies...
    pip install torch numpy pandas scikit-learn matplotlib -q
)

echo [2/3] Running unsupervised training...
echo.

python main.py

echo.
echo =========================================
echo [3/3] Done
echo =========================================
echo.
echo Output files:
echo   - model: models\\risk_cluster_best.pth
echo   - results: results\\risk_cluster_*.csv
echo.
pause
