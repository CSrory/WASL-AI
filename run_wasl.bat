@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  >"%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >>"%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
echo Starting Wasl... the browser will open at http://localhost:8501
echo Keep this window open while you use the app.
"app\.venv\Scripts\python.exe" -m streamlit run app\main.py --server.port 8501 --browser.gatherUsageStats false
echo.
echo Streamlit stopped. If you see an error above, take a screenshot.
pause
