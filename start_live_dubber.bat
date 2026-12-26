@echo off
cd /d "%~dp0"
echo Starting yt-tech-dubber v2 Local Server (Browser + Chrome Extension)...
".venv\Scripts\python.exe" live_server.py --open
pause
