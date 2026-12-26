@echo off
setlocal
title SinForge setup
cd /d "%~dp0"

echo.
echo  SinForge setup
echo  Checks your graphics card and gets the models that suit it: 45 to 60 GB the first time. You can close this and run it again to resume.
echo.

where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo  No NVIDIA graphics card or driver was found. This version needs an NVIDIA card.
  echo  If you have one, install the latest driver from nvidia.com and run this again.
  goto failed
)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if not exist "tools\uv.exe" (
  echo.
  echo  [1/4] Getting the installer tool...
  set "UV_UNMANAGED_INSTALL=%~dp0tools"
  powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
if not exist "tools\uv.exe" (
  echo  Could not download the installer tool. Check the internet connection.
  goto failed
)

echo.
echo  [2/4] Setting up Python...
if not exist ".venv\Scripts\python.exe" (
  "tools\uv.exe" venv --python 3.12 .venv
  if errorlevel 1 goto failed
)

echo.
echo  [3/4] Installing the image libraries...
"tools\uv.exe" pip install --python ".venv\Scripts\python.exe" --torch-backend=auto torch -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo  The libraries installed, but they can't see the graphics card.
  echo  Update the NVIDIA driver, restart, and run setup again.
  goto failed
)

echo.
echo  [4/4] Downloading the models...
".venv\Scripts\python.exe" download_models.py
if errorlevel 1 goto failed

echo.
echo  Finished. Double-click start.bat to open SinForge.
echo.
pause
exit /b 0

:failed
echo.
echo  Setup did not finish. Read the message above, then run setup.bat again.
echo.
pause
exit /b 1
