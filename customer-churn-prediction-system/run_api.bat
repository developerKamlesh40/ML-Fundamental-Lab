@echo off
cd /d "%~dp0src"
"%~dp0..\venv\Scripts\uvicorn.exe" main:app --reload
pause
