@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   Diebstahlueberwachung - Auto-Starter
echo ============================================
echo.

if exist ".venv312\Scripts\python.exe" goto check_packages

echo [1/4] Suche kompatible Python-Version 3.10 bis 3.13...
set "PY_CMD="

where py >nul 2>&1
if errorlevel 1 goto check_plain_python

py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.12"
if defined PY_CMD goto create_venv

py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.11"
if defined PY_CMD goto create_venv

py -3.10 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.10"
if defined PY_CMD goto create_venv

py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.13"
if defined PY_CMD goto create_venv

:check_plain_python
python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto create_venv

echo Kein Python 3.10 bis 3.13 gefunden. OpenCV/MediaPipe benoetigen Python 3.12.
where winget >nul 2>&1
if errorlevel 1 goto no_python

echo Versuche Python 3.12 automatisch ueber winget zu installieren...
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto no_python

py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.12"
if defined PY_CMD goto create_venv

echo.
echo Python 3.12 wurde installiert. Bitte dieses Fenster schliessen und start.bat erneut starten.
pause
exit /b 0

:no_python
echo.
echo FEHLER: Bitte Python 3.12 von https://www.python.org/downloads/ installieren.
echo Wichtig: Bei der Installation "Add Python to PATH" aktivieren.
pause
exit /b 1

:create_venv
echo Gefunden: %PY_CMD%
echo [2/4] Erstelle virtuelle Umgebung .venv312...
%PY_CMD% -m venv .venv312
if errorlevel 1 (
    echo FEHLER: Konnte .venv312 nicht erstellen.
    pause
    exit /b 1
)

:check_packages
echo [3/4] Pruefe benoetigte Pakete...
".venv312\Scripts\python.exe" -c "import fastapi, uvicorn, cv2, mediapipe, ultralytics, onnxruntime" >nul 2>&1
if not errorlevel 1 goto start_server

echo Installiere Pakete aus requirements.txt - dies kann beim ersten Start einige Minuten dauern...
".venv312\Scripts\python.exe" -m pip install --upgrade pip
".venv312\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo FEHLER bei der Paketinstallation!
    pause
    exit /b 1
)

:start_server
echo [4/4] Suche freien Port und starte Server...
".venv312\Scripts\python.exe" run_server.py

echo.
echo Server wurde beendet.
pause
