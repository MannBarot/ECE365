@echo off
setlocal
cd /d "%~dp0"
if defined PROBE_PYTHON goto run
set "PROBE_PYTHON=python"
if exist "D:\Dowload\anaconda\envs\rainforest-method-a\python.exe" set "PROBE_PYTHON=D:\Dowload\anaconda\envs\rainforest-method-a\python.exe"
:run
"%PROBE_PYTHON%" -X utf8 -B "%~dp0tools\virtual_flight_key_probe.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
