@echo off
setlocal DisableDelayedExpansion
set "PYTHON_EXE=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if defined ORIGIN_PYTHON set "PYTHON_EXE=%ORIGIN_PYTHON%"
if not "%~1"=="" goto args
"%PYTHON_EXE%" "%~dp0transfer.py" menu
set "RUN_EXIT=%ERRORLEVEL%"
pause
exit /b %RUN_EXIT%
:args
"%PYTHON_EXE%" "%~dp0transfer.py" %*
exit /b %ERRORLEVEL%
