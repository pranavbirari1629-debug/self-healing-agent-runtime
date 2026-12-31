@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" launch.py --open
) else (
  python launch.py --open
)
if errorlevel 1 pause
