@echo off
setlocal
cd /d "%~dp0"

set "PY_BIN="
if exist ".venv\Scripts\python.exe" set "PY_BIN=.venv\Scripts\python.exe"
if not defined PY_BIN if exist "venv\Scripts\python.exe" set "PY_BIN=venv\Scripts\python.exe"
if not defined PY_BIN (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_BIN=python"
)

if not defined PY_BIN (
    echo [ERROR] Python was not found in .venv, venv, or system PATH.
    echo         Please install Python 3.10+ and run:
    echo           pip install -r 01_CDPR_Core\python_host\requirements.txt
    pause
    exit /b 1
)

if /I "%~1"=="tests" (
    "%PY_BIN%" run_gravitas.py --tests
    goto :END
)
if /I "%~1"=="montecarlo" (
    shift
    "%PY_BIN%" run_gravitas.py --montecarlo %*
    goto :END
)
if /I "%~1"=="install" (
    "%PY_BIN%" run_gravitas.py --install-deps
    goto :END
)
if /I "%~1"=="check" (
    "%PY_BIN%" run_gravitas.py --check
    goto :END
)

"%PY_BIN%" run_gravitas.py %*

:END
if errorlevel 1 (
    echo.
    echo [GRAVITAS] Exited with error code %errorlevel%.
    pause
)
endlocal
