@echo off
title Dhaka Mixed-Traffic Analytics Dashboard
cd /d "%~dp0"

echo ============================================================
echo   Starting Dhaka Mixed-Traffic Analytics Web Application
echo ============================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:5000"
python web_app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
)
