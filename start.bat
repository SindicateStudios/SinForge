@echo off
title SinForge
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo  Run setup.bat first.
  pause
  exit /b 1
)
echo  Starting. Your browser opens by itself. Keep this window open while you use it.
:run
".venv\Scripts\python.exe" app.py
if errorlevel 76 goto problem
if errorlevel 75 (
  set IMAGE_STUDIO_NO_BROWSER=1
  goto run
)
if errorlevel 1 goto problem
exit /b 0

:problem
pause
