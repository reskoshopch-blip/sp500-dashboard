@echo off
rem BTC Boden- und Top-Finder berechnen und in die Cloud laden.
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m src.crypto.boden_top
if exist "cloud.env" ".venv\Scripts\python.exe" -m src.cloud.sync --only geo
pause
