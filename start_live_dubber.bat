@echo off
cd /d "%~dp0"
echo Starting yt-tech-dubber Live Server (Local Synced Player + Chrome Extension Backend)...
".venv\Scripts\python.exe" live_server.py --open
pause
