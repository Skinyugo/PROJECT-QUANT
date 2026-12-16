@echo off
rem One-time setup for Windows: creates .venv and installs the packages.
rem Needs internet this once; everything afterwards runs offline.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if errorlevel 1 (echo Could not create the environment. Install Python 3.10-3.13 from python.org first. & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 exit /b 1
python -m pytest -q
echo.
echo Done. In VS Code: Ctrl+Shift+P, "Python: Select Interpreter", choose .venv
