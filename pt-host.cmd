@echo off
setlocal
cd /d "%~dp0"
rem Serialize jobs to bound peak host memory. Run in this process so failures propagate.
if /i "%~1"=="--check" exit /b 0
if /i "%~1"=="--check-failure" exit /b 9
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 1
for /f "usebackq tokens=*" %%A in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%A"
if not defined VSROOT exit /b 1
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
set "VSCMAKE=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%VSCMAKE%\CMake\bin;%VSCMAKE%\Ninja;%PATH%"
where cl.exe || exit /b 1
set "CXX=cl.exe"
set "OUT=build/pt-host"
if /i "%~1"=="verify" set "OUT=build/pt-win-host"
if /i "%~1"=="baseline" set "OUT=build/m0-host"
cmake -G Ninja -DCMAKE_CXX_COMPILER=cl.exe -DRUN_FROM_DART=ON -DCMAKE_MAKE_PROGRAM:FILEPATH="%VSCMAKE%/Ninja/ninja.exe" -S Argo -B "%OUT%" -DARGO_HOST_ONLY=ON -DBUILD_TESTING=ON -DARGO_BUILD_BINDINGS=OFF -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build "%OUT%" --config Release -j 1 || exit /b 1
if /i "%~1"=="build-only" exit /b 0
ctest --test-dir "%OUT%" -C Release -L "^host$" --output-on-failure --no-tests=error || exit /b 1
