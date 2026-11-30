@echo off
REM Starts the backend and the frontend in two windows, then opens the browser.
cd /d "%~dp0"
start "VocaSight backend" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000"
start "VocaSight frontend" cmd /k "cd frontend && npm run dev"
timeout /t 5 /nobreak >nul
start http://localhost:5173
