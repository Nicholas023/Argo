@echo off
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :noVS
for /f "usebackq tokens=*" %%A in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%A"
if not defined VSROOT goto :noVS
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%WISH_CUDA%\bin\nvcc.exe" goto :noCuda
set "CUDA_PATH=%WISH_CUDA%"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
if not exist build mkdir build
set "FLAGS=-std=c++17 -O3 -arch=sm_86 -Isrc -Xcompiler=/MD -cudart=shared"
nvcc %FLAGS% --lib src/optim.cu -o build/pem16.lib || exit /b 1
nvcc %FLAGS% tests/check.cpp tests/optim_test.cu build/pem16.lib -o build/check_pem16.exe || exit /b 1
if /i not "%~1"=="test" exit /b 0
build\check_pem16.exe || exit /b 1
exit /b 0
:noVS
echo Install Visual Studio 2022 Build Tools: Desktop development with C++.
exit /b 1
:noCuda
echo Install CUDA 12.6 or set WISH_CUDA to the toolkit directory.
exit /b 1
