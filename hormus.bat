@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m src.geo.hormuz
if exist "cloud.env" ".venv\Scripts\python.exe" -m src.cloud.sync --only geo
pause
