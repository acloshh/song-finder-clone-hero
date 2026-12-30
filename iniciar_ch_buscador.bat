@echo off
cd /d "%~dp0"
echo Iniciando CH AI Studio V12 (by acloshh) - Guitar V12 + Pro Drums V12 (v12_clean) + Bass V1...
start "" http://127.0.0.1:8080
"ml\.venv\Scripts\python.exe" "ml\server.py"
pause
