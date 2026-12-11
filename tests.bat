@echo off
rem Lance les tests automatiques (aucun son joue, aucun modele telecharge).
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo Lance d'abord install.bat
  pause
  exit /b 1
)
"python\python.exe" -m pytest --version >nul 2>nul || "python\python.exe" -m pip install --disable-pip-version-check --no-warn-script-location -r requirements-dev.txt
"python\python.exe" -m pytest %*
pause
