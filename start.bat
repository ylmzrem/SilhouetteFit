@echo off
chcp 65001 > nul
echo =====================================================================
echo           SilhouetteFit - Parametric Virtual Fitting Platform
echo =====================================================================
echo.
echo [1/3] Starting Backend (FastAPI and TPS Engine) on Port 8000...
start "SilhouetteFit Backend (FastAPI)" cmd /k "cd backend && set PYTHONPATH=. && python -m uvicorn main:app --host 127.0.0.1 --port 8000"

echo [2/3] Starting Frontend (React + Vite) on Port 5173...
start "SilhouetteFit Frontend (Vite)" cmd /k "cd frontend && npm run dev -- --host 127.0.0.1 --port 5173"

echo.
echo [3/3] Opening Browser: http://127.0.0.1:5173
timeout /t 3 > nul
start http://127.0.0.1:5173

echo.
echo Application started successfully!
echo Backend API Documentation: http://127.0.0.1:8000/docs
echo Frontend Application:      http://127.0.0.1:5173
echo.
pause
