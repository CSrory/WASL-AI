@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo Training ArASL model... (log: train_log.txt)
powershell -NoProfile -Command "& 'app\.venv\Scripts\python.exe' train.py --epochs 8 2>&1 | Tee-Object -FilePath train_log.txt"
echo Done. Restart run_wasl.bat or refresh the app page.
pause
