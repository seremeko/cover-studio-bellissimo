@echo off
title Meko Cover Studio
set "APP_DIR=%~dp0"
for %%I in ("%APP_DIR%..") do set "PROJECT_ROOT=%%~fI"
set "PYTHON=%PROJECT_ROOT%\venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Python environment not found: "%PYTHON%"
    echo Follow the setup instructions in the project README, then run this launcher again.
    pause
    exit /b 1
)

pushd "%APP_DIR%"
"%PYTHON%" -u app.py
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
