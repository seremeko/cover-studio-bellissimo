@echo off
title Meko Cover Studio
set "APP_DIR=%~dp0"
for %%I in ("%APP_DIR%..") do set "PROJECT_ROOT=%%~fI"
set "PYTHON=%PROJECT_ROOT%\venv\Scripts\python.exe"
if exist "%PYTHON%" goto python_found

set "PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if exist "%PYTHON%" goto python_found

set "PYTHON=%PROJECT_ROOT%\..\venv\Scripts\python.exe"
if exist "%PYTHON%" goto python_found

set "PYTHON=%PROJECT_ROOT%\..\.venv\Scripts\python.exe"
if exist "%PYTHON%" goto python_found

echo Python environment not found.
echo Expected a venv or .venv in the project root or its parent folder.
echo Follow the setup instructions in the project README, then run this launcher again.
pause
exit /b 1

:python_found
pushd "%APP_DIR%"
"%PYTHON%" -u app.py
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
