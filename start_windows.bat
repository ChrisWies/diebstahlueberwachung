@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   Diebstahlueberwachung - Windows Starter
echo ============================================
echo.

if exist ".venv\Scripts\python.exe" goto venv_ready

echo [1/3] Suche Python 3.10 - 3.12 und erstelle virtuelle Umgebung...
set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.12"
)
if not defined PY_CMD (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.11"
)
if not defined PY_CMD (
    py -3.10 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.10"
)
if not defined PY_CMD (
    py -3.13 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.13"
)

if not defined PY_CMD (
    echo FEHLER: Python 3.10 bis 3.13 wurde nicht gefunden.
    echo Hinweis: Python 3.14t wird von OpenCV/MediaPipe noch nicht unterstuetzt.
    echo Bitte Python 3.12 installieren: winget install Python.Python.3.12
    echo.
    pause
    exit /b 1
)

echo Verwende: %PY_CMD%
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo FEHLER: Virtuelle Umgebung konnte nicht erstellt werden.
    pause
    exit /b 1
)

echo [2/3] Installiere benoetigte Pakete - dies dauert beim ersten Start etwas...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo FEHLER bei der Paketinstallation.
    pause
    exit /b 1
)
goto start_server

:venv_ready
echo Virtuelle Umgebung gefunden.

:start_server
echo [3/3] Starte Webserver auf http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo.
    echo FEHLER: Der Webserver wurde mit einem Fehler beendet.
)

echo.
pause
