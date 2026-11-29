@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   TraceLab
echo ==========================================
echo.

REM If already set up, launch immediately
if exist "venv\Scripts\python.exe" goto :launch

echo First-time setup detected...
echo.

REM 1. Check if Python 3 is already installed
set "PY_CMD="
python --version >nul 2>&1
if %errorlevel%==0 set "PY_CMD=python"
if "%PY_CMD%"=="" (
    py -3 --version >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" goto :install_portable_python

echo Found system Python. Creating environment...
%PY_CMD% -m venv venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)

echo Installing required packages -- this may take 1-2 minutes...
"venv\Scripts\python.exe" -m pip install --upgrade pip
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)
goto :launch

:install_portable_python
echo Python is not installed. Downloading a portable Python environment automatically...
echo No installer popups or admin rights needed -- this takes 1-2 minutes.
echo.

set "UV_EXE="
where uv >nul 2>&1
if %errorlevel%==0 set "UV_EXE=uv"
if "%UV_EXE%"=="" if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if "%UV_EXE%"=="" if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"

if "%UV_EXE%"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
    if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
)

if "%UV_EXE%"=="" (
    echo.
    echo [ERROR] Automatic portable Python download failed.
    echo Please install Python manually from https://www.python.org/downloads/
    echo and check "Add Python to PATH".
    pause
    exit /b 1
)

echo Creating portable Python 3.12 environment...
"%UV_EXE%" venv venv --python 3.12
if errorlevel 1 (
    echo [ERROR] Failed to create portable Python environment.
    pause
    exit /b 1
)

echo.
echo Installing TraceLab packages...
"%UV_EXE%" pip install --python "venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)

:launch
REM Ensure 3MF dependency networkx is installed in existing venvs
"venv\Scripts\python.exe" -c "import networkx" >nul 2>&1
if not errorlevel 1 goto :start_app

echo Installing missing 3MF dependency networkx...
"venv\Scripts\python.exe" -m pip install networkx >nul 2>&1
if not errorlevel 1 goto :start_app

set "UV_FIX="
where uv >nul 2>&1
if %errorlevel%==0 set "UV_FIX=uv"
if "%UV_FIX%"=="" if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_FIX=%USERPROFILE%\.local\bin\uv.exe"
if "%UV_FIX%"=="" if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_FIX=%USERPROFILE%\.cargo\bin\uv.exe"
if not "%UV_FIX%"=="" "%UV_FIX%" pip install --python "venv\Scripts\python.exe" networkx

:start_app
echo.
echo Starting TraceLab...
"venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo [ERROR] TraceLab closed unexpectedly. See the message above for details.
    pause
)
endlocal
