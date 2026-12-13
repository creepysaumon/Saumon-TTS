@echo off
setlocal
cd /d "%~dp0"
title Saumon-TTS - Installation

rem Python est embarque dans le dossier "python" de l'application :
rem rien n'est installe sur le systeme, rien a installer avant.
set "PYDIR=%~dp0python"
set "PY=%PYDIR%\python.exe"
set "PS=powershell -NoProfile -Command"
set "ROCM=https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"

echo === Saumon-TTS : installation ===
echo.

set "DL=curl.exe -fL --retry 3 --progress-bar"
where curl.exe >nul 2>nul || (
  echo curl.exe et tar.exe sont introuvables : il faut Windows 10 ^(version 1803 ou plus recente^) ou Windows 11.
  goto :error
)

rem Carte graphique -> variante de PyTorch (cuda, rocm, xpu ou cpu).
rem Pour forcer : set SAUMON_TORCH=cpu (ou cuda, rocm, xpu) avant de lancer install.bat
set "GPU_KIND=cpu"
set "GPU_NAME="
for /f "usebackq tokens=1* delims=|" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\detect-gpu.ps1"`) do (
  set "GPU_KIND=%%A"
  set "GPU_NAME=%%B"
)

rem PyTorch pour AMD sous Windows n'existe que pour Python 3.12 (et PyTorch 2.9.1).
if "%GPU_KIND%"=="rocm" (
  set "PYVER=3.12.10"
  set "PYTAG=312"
  set "TORCH_TAG=rocm7.2.1"
) else (
  set "PYVER=3.11.9"
  set "PYTAG=311"
  set "TORCH_TAG=%GPU_KIND%"
)
if "%GPU_KIND%"=="cuda" set "TORCH_TAG=cu128"

if exist "%PY%" if not exist "%PYDIR%\python%PYTAG%._pth" (
  echo Changement de version de Python pour cette carte graphique : on reinstalle Python.
  rmdir /s /q "%PYDIR%"
)
if exist "%PY%" if not exist "%PYDIR%\Lib\site-packages\pip" (
  echo Installation precedente incomplete, on recommence Python.
  rmdir /s /q "%PYDIR%"
)
if exist "%PY%" goto :have_python

echo [1/4] Telechargement de Python %PYVER% portable...
if not exist "%PYDIR%" mkdir "%PYDIR%"
rem Telechargement et decompression avec curl.exe et tar.exe, fournis avec Windows 10 et 11
%DL% -o "%PYDIR%\python.zip" "https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-embed-amd64.zip" || goto :error
tar.exe -xf "%PYDIR%\python.zip" -C "%PYDIR%" || goto :error
del "%PYDIR%\python.zip"
rem Active site-packages et ajoute le dossier de l'application au chemin Python
(
  echo python%PYTAG%.zip
  echo .
  echo ..
  echo Lib\site-packages
  echo import site
) > "%PYDIR%\python%PYTAG%._pth" || goto :error

echo [2/4] Installation de pip...
%DL% -o "%PYDIR%\get-pip.py" "https://bootstrap.pypa.io/get-pip.py" || goto :error
"%PY%" "%PYDIR%\get-pip.py" --no-warn-script-location || goto :error
del "%PYDIR%\get-pip.py"

:have_python
set PIP="%PY%" -m pip --disable-pip-version-check
%PIP% install --no-warn-script-location --upgrade pip setuptools wheel || goto :error

rem Si un autre PyTorch est deja la (autre carte graphique), on le remplace.
"%PY%" -c "import sys, torch; sys.exit(0 if torch.__version__.endswith('+%TORCH_TAG%') else 1)" >nul 2>nul
if errorlevel 1 %PIP% uninstall -y torch torchaudio >nul 2>nul

if "%GPU_KIND%"=="cuda" goto :torch_cuda
if "%GPU_KIND%"=="rocm" goto :torch_rocm
if "%GPU_KIND%"=="xpu" goto :torch_xpu
echo [3/4] Pas de carte graphique prise en charge %GPU_NAME%
echo       Installation de PyTorch pour le processeur ^(la synthese sera lente^)
%PIP% install --no-warn-script-location torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu || goto :error
goto :deps

:torch_cuda
echo [3/4] Carte NVIDIA detectee %GPU_NAME% : installation de PyTorch avec CUDA 12.8 ^(~3 Go^)
%PIP% install --no-warn-script-location torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto :error
goto :deps

:torch_xpu
echo [3/4] GPU Intel Arc detecte %GPU_NAME% : installation de PyTorch pour Intel ^(~2 Go^)
%PIP% install --no-warn-script-location torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/xpu || goto :error
goto :deps

:torch_rocm
echo [3/4] Carte AMD detectee %GPU_NAME% : installation de PyTorch avec ROCm 7.2.1 ^(~2,5 Go^)
echo       Pilote AMD Adrenalin 26.2.2 ou plus recent necessaire.
%PIP% install --no-warn-script-location "%ROCM%/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" "%ROCM%/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" "%ROCM%/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" || goto :error
%PIP% install --no-warn-script-location --no-build-isolation "%ROCM%/rocm-7.2.1.tar.gz" || goto :error
%PIP% install --no-warn-script-location "%ROCM%/torch-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "%ROCM%/torchaudio-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" || goto :error
rem Moteur classique (coqui-tts) : exige torchcodec a partir de PyTorch 2.9 (Saumon-TTS lit l'audio sans lui)
%PIP% install --no-warn-script-location "torchcodec>=0.8,<0.9" || goto :error

:deps
echo [4/4] Installation des autres dependances...
rem docopt (moteur classique) n'existe qu'en source : compile sans isolation (limite du Python portable)
%PIP% install --no-warn-script-location --no-build-isolation docopt==0.6.2 || goto :error
%PIP% install --no-warn-script-location -r requirements.txt || goto :error
rem Moteur expressif : sans ses dependances superflues. L'ancien (Chatterbox, 0.3.0) est retire.
%PIP% uninstall -y chatterbox-tts s3tokenizer conformer resemble-perth >nul 2>nul
%PIP% install --no-warn-script-location --no-deps -r requirements-modele.txt || goto :error

echo Creation du raccourci Saumon-TTS...
%PS% "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('%~dp0Saumon-TTS.lnk'); $s.TargetPath='%PYDIR%\pythonw.exe'; $s.Arguments='main.py'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0saumon_tts\assets\icon.ico'; $s.Description='Saumon-TTS'; $s.Save()"

rem Rappel laisse par la mise a jour (voir saumon_tts/pending.py) : c'est fait.
if exist "data\installation-a-finir" del "data\installation-a-finir"

echo.
echo Installation terminee. Lance l'application avec le raccourci Saumon-TTS ^(ou lancer.bat^)
echo ^(les modeles de voix, ~1,8 Go et ~5 Go, seront telecharges au premier usage^).
pause
exit /b 0

:error
echo.
echo *** L'installation a echoue (voir le message ci-dessus). Corrige puis relance install.bat : les etapes deja faites ne sont pas refaites. ***
pause
exit /b 1
