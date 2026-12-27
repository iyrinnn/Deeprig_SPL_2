@echo off
cd /d "%~dp0"
docker compose up --build --wait deeprig
if errorlevel 1 (
    echo Check that Docker Desktop is running and the dashboard port is available.
    pause
    exit /b 1
)
if not defined DEEPRIG_PORT set DEEPRIG_PORT=8000
start "" "http://127.0.0.1:%DEEPRIG_PORT%"
