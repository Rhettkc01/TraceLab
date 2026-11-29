@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   Building Standalone TraceLab.exe
echo ==========================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo Run Start_TraceLab.bat at least once first to set up the environment.
    pause
    exit /b 1
)

echo Installing PyInstaller...
"venv\Scripts\python.exe" -m pip install pyinstaller
if errorlevel 1 (
    echo [ERROR] Failed to install PyInstaller.
    pause
    exit /b 1
)

echo.
echo Packaging standalone TraceLab.exe with icon (this takes 1-2 minutes)...
"venv\Scripts\pyinstaller.exe" --noconsole --onefile --name "TraceLab" --icon "icon.ico" --add-data "icon.png;." app.py
if errorlevel 1 (
    echo [ERROR] Build failed.
    pause
    exit /b 1
)

if exist "profiles.json" (
    copy /y "profiles.json" "dist\profiles.json" >nul
)

echo.
echo Done! Your standalone app is in the "dist" folder:
echo   dist\TraceLab.exe
echo.
pause
endlocal
