@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CYQ Chip Warning Assistant (Renovate)
set "PYTHONUTF8=1"
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python not found in PATH. Please install Python 3.10+.
    pause
    exit /b 1
)
python run.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Startup failed. Run: pip install -e .
    pause
)
