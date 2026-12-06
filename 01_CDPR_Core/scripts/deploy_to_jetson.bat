@echo off
setlocal

set JETSON_USER=%1
if "%JETSON_USER%"=="" set JETSON_USER=istc

set JETSON_IP=%2
if "%JETSON_IP%"=="" set JETSON_IP=192.168.55.1

set DEST_DIR=%3
if "%DEST_DIR%"=="" set DEST_DIR=~/fcc_runner

cd /d "%~dp0.."

echo ===================================================================
echo   Deploying 01_CDPR_Core\ibvs_fcc to NVIDIA Jetson Orin Nano
echo   Target: %JETSON_USER%@%JETSON_IP%:%DEST_DIR%
echo ===================================================================
echo.

ssh %JETSON_USER%@%JETSON_IP% "mkdir -p %DEST_DIR%"
scp ibvs_fcc\*.py %JETSON_USER%@%JETSON_IP%:%DEST_DIR%/
scp ibvs_fcc\*.sh %JETSON_USER%@%JETSON_IP%:%DEST_DIR%/
scp ibvs_fcc\*.npz %JETSON_USER%@%JETSON_IP%:%DEST_DIR%/ 2>nul

echo.
echo ===================================================================
echo   Deploy complete. On the Jetson, run:
echo     cd %DEST_DIR%
echo     bash setup_jetson.sh
echo     bash run_fcc_web.sh
echo ===================================================================
endlocal
