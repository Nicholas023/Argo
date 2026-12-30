@echo off
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :noVS
for /f "usebackq tokens=*" %%A in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%A"
if not defined VSROOT goto :noVS
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not defined WISH_TORCH_CUDA set "WISH_TORCH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
if not exist "%WISH_TORCH_CUDA%\bin\nvcc.exe" goto :noCuda
set "CUDA_PATH=%WISH_TORCH_CUDA%"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
if not exist build\torch mkdir build\torch
pushd build\torch || exit /b 1
if /i "%~1"=="reference" (
    nvcc -std=c++17 -O3 -arch=sm_86 -I../../src -Xcompiler=/MT -cudart=static ../../src/optim.cu ../../tests/torch_reference.cu -o torch_reference.exe || exit /b 1
    popd
    exit /b 0
)
nvcc -std=c++17 -O3 -arch=sm_86 -I../../src -Xcompiler=/MT -cudart=static -shared -Xlinker=/IMPLIB:_wish_cuda.lib ../../src/optim.cu ../../src/torch_bridge.cu -o ../../wishtrain/_wish_cuda.dll || exit /b 1
popd
exit /b 0
:noVS
echo Install Visual Studio 2022 Build Tools: Desktop development with C++.
exit /b 1
:noCuda
echo Install CUDA 13.0 or set WISH_TORCH_CUDA to the toolkit directory.
exit /b 1
