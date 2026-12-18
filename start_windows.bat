@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   Diebstahlueberwachung - Windows Starter
echo ============================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Erstelle virtuelle Python-Umgebung...
    python -m venv .venv
    if errorlevel 1 (
        echo FEHLER: Python wurde nicht gefunden. Bitte Python 3.10 - 3.12 installieren und "Add Python to PATH" aktivieren.
        pause
        exit /b 1
    )
    echo [2/3] Installiere benoetigte Pakete (kann beim ersten Start einige Minuten dauern)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo FEHLER bei der Paketinstallation.
        pause
        exit /b 1
    )
) else (
    echo Virtuelle Umgebung gefunden.
)

echo [3/3] Starte Webserver auf http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

pause
