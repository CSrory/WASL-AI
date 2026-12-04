@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
"app\.venv\Scripts\python.exe" extract_sentences.py
if errorlevel 1 goto end
"app\.venv\Scripts\python.exe" train_sentences.py
:end
echo.
echo Done. Refresh the app page.
pause
