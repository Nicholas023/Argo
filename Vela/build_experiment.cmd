@echo off
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :noVS
for /f "usebackq tokens=*" %%A in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%A"
if not defined VSROOT goto :noVS
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not defined VELA_CUDA set "VELA_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
if not exist "%VELA_CUDA%\bin\nvcc.exe" goto :noCuda
set "CUDA_PATH=%VELA_CUDA%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not exist build mkdir build
call "%~dp0ampere.cmd" || exit /b 1
set "NVFLAGS=-std=c++17 -O3 %VELA_ARCH% -Xcompiler=/EHsc,/MD -Iinclude"
nvcc %NVFLAGS% --shared benchmarks\nik_fused.cu benchmarks\nik_qkv.cu -o build\nik_fused.dll || exit /b 1
exit /b 0
:noVS
echo Visual Studio 2022 C++ Build Tools are required.
exit /b 1

:noCuda
echo CUDA toolkit not found. Set VELA_CUDA to CUDA 12.6 or 13.0.
exit /b 1
