@echo off
echo ========================================================
echo   Starting VisionAI Backend (FastAPI Python)
echo ========================================================
cd /d "%~dp0backend"
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)
python run.py
pause
