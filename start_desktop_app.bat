@echo off
cd /d "%~dp0"
echo Starting yt-tech-dubber v2 Desktop Studio...
".venv\Scripts\python.exe" desktop_app.py
if errorlevel 1 pause
