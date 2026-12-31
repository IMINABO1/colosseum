@echo off
rem Simulates the rover of doc\closed-loop-robot from its design to a release, without the app and without a robot. Usage: quickstart.bat [a new folder for the results]
setlocal
set TO=%~1
if "%TO%"=="" set TO=%~dp0build\rover-demo
set PY="%ATLAS_PYTHON%"
if not defined ATLAS_PYTHON set PY=py -3.13
%PY% -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" >nul 2>nul || (
  echo This needs Python 3.13 for Windows, 64 bit: https://www.python.org/downloads/windows/
  exit /b 1
)
%PY% "%~dp0atlas_deps\setup.py" --headless || exit /b 1
%PY% "%~dp0doc\closed-loop-robot\demo.py" "%TO%"
