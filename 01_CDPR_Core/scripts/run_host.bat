@echo off
setlocal
cd /d "%~dp0.."
echo ===================================================================
echo   GRAVITAS Host PC CDPR Controller (50 Hz)
echo ===================================================================
python -m python_host %*
endlocal
