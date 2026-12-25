@echo off
title LipSense AI Demo - Group ID14
cd /d "%~dp0"
echo ===================================================
echo   LipSense Visual Speech Recognition (Group ID14)
echo ===================================================
echo.
python -c "import flask, torch, cv2, PIL, matplotlib, mediapipe, numpy" 2>nul
if errorlevel 1 (
    echo [1/2] Installing missing Python packages...
    pip install -r requirements.txt
)
echo [2/2] Starting LipSense... Browser will open in 3 seconds.
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"
python demo.py
pause
