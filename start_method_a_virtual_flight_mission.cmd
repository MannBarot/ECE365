@echo off
setlocal
cd /d "%~dp0"
if defined MODEL_PYTHON goto run
set "MODEL_PYTHON=python"
if exist "D:\Dowload\anaconda\envs\rainforest-method-a\python.exe" set "MODEL_PYTHON=D:\Dowload\anaconda\envs\rainforest-method-a\python.exe"
:run
"%MODEL_PYTHON%" -X utf8 -B "%~dp0tools\method_a_virtual_flight_mission.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
