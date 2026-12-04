@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Installing MediaPipe and OpenCV for sentence signs...
"app\.venv\Scripts\python.exe" -m pip install "mediapipe>=0.10.14" "opencv-contrib-python>=4.8"
if not exist "data\sentences" mkdir "data\sentences"
if not exist "data\sentences\عندي صداع" mkdir "data\sentences\عندي صداع"
if not exist "data\sentences\أبغى دواء" mkdir "data\sentences\أبغى دواء"
echo.
echo Put the videos in data\sentences\^<sentence^>\ then run prepare_sentences.bat
start "" "data\sentences"
pause
