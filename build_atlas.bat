@echo off
rem Builds Colosseum. Usage: build_atlas.bat [jobs]
setlocal
set ROOT=%~dp0
set JOBS=%1
if "%JOBS%"=="" set JOBS=12
set VS=C:\Program Files\Microsoft Visual Studio\2022\Community
set PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer
for /f "usebackq delims=" %%i in (`vswhere -products * -version "[17,18)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath 2^>nul`) do set VS=%%i
if not defined VSCMD_VER call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set PATH=%ROOT%build_tools_venv\Scripts;%PATH%
if not exist "%ROOT%build\build.ninja" cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -C "%ROOT%build_files\cmake\config\atlas.cmake" -S "%ROOT%." -B "%ROOT%build" || exit /b 1
ninja -C "%ROOT%build" -j %JOBS% install
