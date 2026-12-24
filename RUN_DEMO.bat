@echo off
title LipSense AI Stage - Group ID14
cd /d "%~dp0"
echo ===================================================
echo   LipSense Visual Speech Recognition (Group ID14)
echo ===================================================
echo.
python -c "import flask, torch, cv2, PIL, matplotlib, numpy" 2>nul
if errorlevel 1 (
    echo [1/2] Eksik Python kutuphaneleri kuruluyor...
    pip install -r requirements.txt
)
echo [2/2] LipSense baslatiliyor... Tarayici 3 saniye icinde acilacak.
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"
python demo.py
pause
