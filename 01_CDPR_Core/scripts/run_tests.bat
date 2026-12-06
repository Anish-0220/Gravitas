@echo off
setlocal
cd /d "%~dp0..\.."

echo ======================================================================
echo  GRAVITAS Automated Verification Suite
echo ======================================================================
echo.
echo [1/4] Analytical Kinematics and Dynamics Verification...
python 03_Verification_and_Simulation\verification\verify_analytical.py
if errorlevel 1 exit /b 1

echo.
echo [2/4] MATLAB Reference Verification...
python 03_Verification_and_Simulation\verification\verify_against_matlab.py
if errorlevel 1 exit /b 1

echo.
echo [3/4] Gamepad, Homing and Landing Verification...
python 03_Verification_and_Simulation\verification\test_gamepad.py
if errorlevel 1 exit /b 1

echo.
echo [4/4] Jetson FCC End-to-End Pipeline Tests...
python 01_CDPR_Core\ibvs_fcc\test_end_to_end_pipeline.py
if errorlevel 1 exit /b 1

echo.
echo All core verification suites passed.
endlocal
