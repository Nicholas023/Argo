@echo off
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :noVS
for /f "usebackq tokens=*" %%A in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%A"
if not defined VSROOT goto :noVS
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "VSCMAKE=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%VSCMAKE%\CMake\bin;%VSCMAKE%\Ninja;%PATH%"
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%WISH_CUDA%\lib\x64\cublas.lib" goto :noCuda
set "CUDA_PATH=%WISH_CUDA%"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
if not exist build mkdir build
ninja -f native.ninja -j 2 || exit /b 1
if /i not "%~1"=="test" exit /b 0
build\check_layout.exe || exit /b 1
build\check_supply.exe || exit /b 1
build\check_wish.exe || exit /b 1
build\check_decoder.exe tiny.cfg || exit /b 1
build\check_decoder.exe compact.cfg || exit /b 1
exit /b 0
:noVS
echo Install Visual Studio 2022 Build Tools: Desktop development with C++ and CMake.
exit /b 1
:noCuda
echo Install CUDA 12.6 with cuBLAS or set WISH_CUDA to the toolkit directory.
exit /b 1
