@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
if not exist "app.py" goto missing_files
if not exist "requirements.txt" goto missing_files
if exist ".venv\Scripts\python.exe" goto check_environment

rem Prefer python: the Windows py launcher is optional.
set "FM_BASE_PYTHON=python"
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto create_environment
set "FM_BASE_PYTHON=py -3"
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto missing_python

:create_environment
echo [Force Monitor] Creating .venv for this PC...
%FM_BASE_PYTHON% -m venv ".venv"
if errorlevel 1 goto setup_failed

:check_environment
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto broken_environment
if not exist ".venv\force_monitor_requirements.txt" goto install_dependencies
fc /b "requirements.txt" ".venv\force_monitor_requirements.txt" >nul 2>&1
if errorlevel 1 goto install_dependencies
call :check_dependencies >nul 2>&1
if errorlevel 1 goto install_dependencies
goto launch

:install_dependencies
echo [Force Monitor] Installing or updating required libraries...
".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if not errorlevel 1 goto install_with_pip
".venv\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 goto setup_failed
:install_with_pip
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto setup_failed
call :check_dependencies
if errorlevel 1 goto setup_failed
copy /y "requirements.txt" ".venv\force_monitor_requirements.txt" >nul
if errorlevel 1 goto setup_failed

:launch
echo [Force Monitor] Starting application...
rem New bundles initialize shared defaults through bootstrap; older ones run directly.
if exist "bootstrap.py" (
    ".venv\Scripts\python.exe" bootstrap.py run %*
) else (
    ".venv\Scripts\python.exe" app.py %*
)
set "FM_RESULT=%ERRORLEVEL%"
if not "%FM_RESULT%"=="0" pause
exit /b %FM_RESULT%

:check_dependencies
".venv\Scripts\python.exe" -c "import numpy, matplotlib, scipy, tkinter; from importlib.metadata import version; from packaging.requirements import Requirement; from pathlib import Path; reqs=[Requirement(s) for s in Path('requirements.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.lstrip().startswith('#')]; raise SystemExit(0 if all(r.specifier.contains(version(r.name)) for r in reqs) else 1)"
exit /b %ERRORLEVEL%

:missing_files
echo [Force Monitor] Keep this BAT beside app.py and requirements.txt.
goto failed

:missing_python
echo [Force Monitor] Python 3.10 or later was not found.
echo Install Python and make the python or py command available, then run again.
goto failed

:broken_environment
echo [Force Monitor] Existing .venv cannot run on this PC or uses an old Python.
echo Rename .venv to .venv_old, then run this BAT to create a new environment.
goto failed

:setup_failed
echo [Force Monitor] Setup failed. See the error above.
echo Check the internet connection and retry. Python must include pip and Tcl/Tk.

:failed
pause
exit /b 1
