@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || goto :failed
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" start.py
    goto :done
)
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 start.py
    goto :done
)
py -3.11 -V >nul 2>&1
if not errorlevel 1 (
    py -3.11 start.py
    goto :done
)
python -V >nul 2>&1
if errorlevel 1 goto :missing
python start.py
:done
if errorlevel 1 goto :failed
exit /b 0
:missing
echo Please install Python 3.12 x64 and enable Add python.exe to PATH.
:failed
echo See README.md for troubleshooting.
pause
exit /b 1
