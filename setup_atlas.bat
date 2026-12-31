@echo off
rem Gets what Colosseum needs beside itself, in fixed versions. Usage: setup_atlas.bat [--look] [--yes]
setlocal
set PY=%ATLAS_PYTHON%
if not defined PY set PY=%~dp0build\bin\5.2\python\bin\python.exe
if not exist "%PY%" (
  echo Colosseum isn't built here yet, and this needs the Python that comes with it. See Setting up in ATLAS.md.
  exit /b 1
)
"%PY%" "%~dp0atlas_deps\setup.py" %*
