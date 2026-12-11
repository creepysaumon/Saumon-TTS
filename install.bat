@echo off
setlocal
cd /d "%~dp0"
title Saumon-TTS - Installation

rem Python est embarque dans le dossier "python" de l'application :
rem rien n'est installe sur le systeme, rien a installer avant.
set "PYDIR=%~dp0python"
set "PY=%PYDIR%\python.exe"
set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"
set "ROCM=https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"

echo === Saumon-TTS : installation ===
echo.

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
%PS% "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-embed-amd64.zip' -OutFile '%PYDIR%\python.zip'; Expand-Archive -Force '%PYDIR%\python.zip' '%PYDIR%'; Remove-Item '%PYDIR%\python.zip'" || goto :error
rem Active site-packages et ajoute le dossier de l'application au chemin Python
%PS% "Set-Content -Encoding ASCII '%PYDIR%\python%PYTAG%._pth' -Value @('python%PYTAG%.zip','.','..','Lib\site-packages','import site')" || goto :error

echo [2/4] Installation de pip...
%PS% "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%PYDIR%\get-pip.py'" || goto :error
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
rem coqui-tts exige torchcodec a partir de PyTorch 2.9 (Saumon-TTS lit l'audio sans lui)
%PIP% install --no-warn-script-location "torchcodec>=0.8,<0.9" || goto :error

:deps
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
