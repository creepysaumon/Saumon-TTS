@echo off
cd /d "%~dp0"
if not exist "python\pythonw.exe" (
  echo Lance d'abord install.bat
  pause
  exit /b 1
)
start "" "python\pythonw.exe" main.py
