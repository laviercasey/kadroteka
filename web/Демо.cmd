@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import flask, waitress, openpyxl" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" app.py --db data/demo.sqlite3 import examples/suggestions.csv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" app.py --db data/demo.sqlite3 serve --port 8766 --open
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
