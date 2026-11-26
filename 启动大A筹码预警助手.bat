@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 大A筹码分析与防情绪交易预警助手 (Renovate)
echo ============================================================
echo   大A筹码分析与防情绪交易预警助手 - 正在启动...
echo   启动后将自动打开浏览器，请勿关闭本窗口
echo ============================================================
python run.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [错误] 启动失败，请确认已安装 Python 3.10+ 并执行: pip install -e .
    pause
)
