@echo off
rem Nasdaq / S&P 500 Boden- und Top-Finder berechnen und in die Cloud laden.
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m src.markets.idx_boden_top
if exist "cloud.env" ".venv\Scripts\python.exe" -m src.cloud.sync --only markets
pause
