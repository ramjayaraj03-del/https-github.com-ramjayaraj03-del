@echo off
:: ============================================================
::  Telecom Churn Predictor — Windows Launcher
::  Double-click this file to run
:: ============================================================

echo.
echo  Telecom Churn Prediction App
echo  ==============================

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  ERROR: Python not found. Install Python 3.9+ from python.org
    pause
    exit /b
)
echo  Python OK

:: Create venv if missing
if not exist "venv\" (
    echo  Creating virtual environment...
    python -m venv venv
)

:: Activate
call venv\Scripts\activate.bat
echo  Virtual environment activated

:: Install
echo  Installing packages...
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo  Packages ready

:: Check CSV
if not exist "telecom_churn.csv" (
    echo  ERROR: telecom_churn.csv not found in this folder!
    pause
    exit /b
)
echo  Dataset found

:: Run
echo.
echo  Starting app at http://localhost:8501
echo  Press Ctrl+C to stop
echo.
streamlit run app.py --server.port 8501
pause
