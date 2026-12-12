@echo off
rem Met a jour Saumon-TTS vers la derniere version publiee sur GitHub.
rem Ta personnalisation (dossier config : reglages, voix, sons) et le modele (dossier data) sont conserves.
rem Tout est dans un seul bloc entre parentheses : cmd le lit en entier avant de
rem l'executer, ce fichier peut donc etre remplace pendant la mise a jour.
(
  setlocal
  cd /d "%~dp0"
  title Saumon-TTS - Mise a jour
  if not exist "python\python.exe" (
    echo Lance d'abord install.bat
    pause
    exit /b 1
  )
  echo === Saumon-TTS : mise a jour ===
  echo Ferme Saumon-TTS avant de continuer.
  echo.
  "python\python.exe" -m saumon_tts.updater
  if errorlevel 10 (
    echo.
    call install.bat
  ) else (
    pause
  )
  exit /b
)
