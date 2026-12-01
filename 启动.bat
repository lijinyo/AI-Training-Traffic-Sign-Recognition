@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "AUTO_OPEN=1"

set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run

set "PY=D:\pycharm\.venv\Scripts\python.exe"
if exist "%PY%" goto run

echo 未找到现成的 Python 环境，正在创建 .venv 并安装依赖（首次需要几分钟）...
python -m venv .venv
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo 依赖安装失败，请检查网络后重试。
  pause
  exit /b 1
)

:run
echo ============================================
echo   交通标志识别系统  http://127.0.0.1:5000
echo ============================================
"%PY%" app.py
pause
