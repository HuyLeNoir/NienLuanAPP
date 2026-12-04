@echo off
echo ========================================================
echo   Starting VisionAI Frontend (Next.js + Tailwind + shadcn)
echo ========================================================
cd /d "%~dp0frontend"
npm run build
pause
