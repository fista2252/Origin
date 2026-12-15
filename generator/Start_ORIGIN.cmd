@echo off
setlocal DisableDelayedExpansion
set "ORIGIN_DIR=%~dp0"
set "ORIGIN_PY="
set "ORIGIN_PY_ARGS="
set "ORIGIN_CANDIDATE_ARGS="
set "ORIGIN_SETUP_PY="
set "ORIGIN_SETUP_ARGS="

if not defined FORGE_PYTHON goto local_venv
set "ORIGIN_CANDIDATE=%FORGE_PYTHON%"
call :probe
if defined ORIGIN_PY goto launch

:local_venv
if not exist "%ORIGIN_DIR%.venv\Scripts\python.exe" goto path_python
set "ORIGIN_CANDIDATE=%ORIGIN_DIR%.venv\Scripts\python.exe"
call :probe
if defined ORIGIN_PY goto launch

:path_python
set "ORIGIN_CANDIDATE=python.exe"
call :probe
if defined ORIGIN_PY goto launch

set "ORIGIN_CANDIDATE=py.exe"
set "ORIGIN_CANDIDATE_ARGS=-3"
call :probe
if defined ORIGIN_PY goto launch

if not defined ORIGIN_SETUP_PY goto missing_python
if not "%~1"=="" goto missing_dependencies
echo ORIGIN requires NumPy and SciPy. Setup installs them into .venv beside this launcher.
choice /c YN /n /m "Create or update the local Python environment now? [Y/N] "
if errorlevel 2 exit /b 1
if not errorlevel 1 exit /b 1
"%ORIGIN_SETUP_PY%" %ORIGIN_SETUP_ARGS% -m venv "%ORIGIN_DIR%.venv"
if errorlevel 1 goto setup_failed
"%ORIGIN_DIR%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%ORIGIN_DIR%requirements.txt"
if errorlevel 1 goto setup_failed
set "ORIGIN_PY=%ORIGIN_DIR%.venv\Scripts\python.exe"
set "ORIGIN_PY_ARGS="

:launch
"%ORIGIN_PY%" %ORIGIN_PY_ARGS% "%ORIGIN_DIR%desktop.py" %*
set "ORIGIN_EXIT=%errorlevel%"
if not "%ORIGIN_EXIT%"=="0" if "%~1"=="" pause
exit /b %ORIGIN_EXIT%

:missing_python
echo ORIGIN could not find Python 3.10 or newer with Tk installed.
echo Install Python from python.org with Tcl/Tk enabled, or set FORGE_PYTHON to a compatible python.exe.
if "%~1"=="" pause
exit /b 1

:missing_dependencies
echo ORIGIN needs NumPy and SciPy. Open Start_ORIGIN.cmd without arguments to set up the local environment.
exit /b 1

:setup_failed
echo ORIGIN setup failed. See the error above or follow the manual steps in DESKTOP.md.
pause
exit /b 1

:probe
"%ORIGIN_CANDIDATE%" %ORIGIN_CANDIDATE_ARGS% -c "import sys, tkinter; assert sys.version_info >= (3, 10)" >nul 2>&1
if errorlevel 1 exit /b 0
"%ORIGIN_CANDIDATE%" %ORIGIN_CANDIDATE_ARGS% -c "import numpy, scipy" >nul 2>&1
if not errorlevel 1 goto use_candidate
if defined ORIGIN_SETUP_PY exit /b 0
set "ORIGIN_SETUP_PY=%ORIGIN_CANDIDATE%"
set "ORIGIN_SETUP_ARGS=%ORIGIN_CANDIDATE_ARGS%"
exit /b 0

:use_candidate
set "ORIGIN_PY=%ORIGIN_CANDIDATE%"
set "ORIGIN_PY_ARGS=%ORIGIN_CANDIDATE_ARGS%"
exit /b 0
