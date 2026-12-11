@echo off
setlocal
cd /d "%~dp0"
title Saumon-TTS - Installation

rem Python est embarque dans le dossier "python" de l'application :
rem rien n'est installe sur le systeme, rien a installer avant.
set "PYVER=3.11.9"
set "PYDIR=%~dp0python"
set "PY=%PYDIR%\python.exe"
set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"

echo === Saumon-TTS : installation ===
echo.

if exist "%PY%" if not exist "%PYDIR%\Lib\site-packages\pip" (
  echo Installation precedente incomplete, on recommence Python.
  rmdir /s /q "%PYDIR%"
)
if exist "%PY%" goto :have_python

echo [1/4] Telechargement de Python %PYVER% portable...
if not exist "%PYDIR%" mkdir "%PYDIR%"
%PS% "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-embed-amd64.zip' -OutFile '%PYDIR%\python.zip'; Expand-Archive -Force '%PYDIR%\python.zip' '%PYDIR%'; Remove-Item '%PYDIR%\python.zip'" || goto :error
rem Active site-packages et ajoute le dossier de l'application au chemin Python
%PS% "Set-Content -Encoding ASCII '%PYDIR%\python311._pth' -Value @('python311.zip','.','..','Lib\site-packages','import site')" || goto :error

echo [2/4] Installation de pip...
%PS% "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%PYDIR%\get-pip.py'" || goto :error
"%PY%" "%PYDIR%\get-pip.py" --no-warn-script-location || goto :error
del "%PYDIR%\get-pip.py"

:have_python
set PIP="%PY%" -m pip --disable-pip-version-check
%PIP% install --no-warn-script-location --upgrade pip setuptools wheel || goto :error

where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  echo [3/4] Carte NVIDIA detectee : installation de PyTorch avec CUDA 12.8 ^(~3 Go^)
  set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
) else (
  echo [3/4] Pas de carte NVIDIA : installation de PyTorch CPU ^(la synthese sera lente^)
  set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
)
%PIP% install --no-warn-script-location torch==2.8.0 torchaudio==2.8.0 --index-url %TORCH_INDEX% || goto :error

echo [4/4] Installation des autres dependances...
rem docopt n'existe qu'en source : compile sans isolation (limite du Python portable)
%PIP% install --no-warn-script-location --no-build-isolation docopt==0.6.2 || goto :error
%PIP% install --no-warn-script-location -r requirements.txt || goto :error

echo Creation du raccourci Saumon-TTS...
%PS% "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('%~dp0Saumon-TTS.lnk'); $s.TargetPath='%PYDIR%\pythonw.exe'; $s.Arguments='main.py'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0saumon_tts\assets\icon.ico'; $s.Description='Saumon-TTS'; $s.Save()"

echo.
echo Installation terminee. Lance l'application avec le raccourci Saumon-TTS ^(ou lancer.bat^)
echo ^(le modele XTTS-v2, ~1,8 Go, sera telecharge au premier lancement^).
pause
exit /b 0

:error
echo.
echo *** L'installation a echoue (voir le message ci-dessus). Corrige puis relance install.bat : les etapes deja faites ne sont pas refaites. ***
pause
exit /b 1
