@echo off
title RetainIQ - Customer Churn Predictor Launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Create it with: python -m venv .venv ^&^& .venv\Scripts\pip install -r backend\requirements.txt
    pause
    exit /b 1
)

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "RetainIQ Backend (FastAPI)" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload"

echo Starting Frontend server on http://127.0.0.1:5500 ...
start "RetainIQ Frontend (HTTP)" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend"

timeout /t 3 /nobreak >nul
echo Opening http://127.0.0.1:5500 in your browser...
start http://127.0.0.1:5500
