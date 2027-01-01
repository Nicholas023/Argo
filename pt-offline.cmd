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
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%WISH_CUDA%\lib\x64\cublas.lib" exit /b 1
set "CUDA_PATH=%WISH_CUDA%"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
cd Argo || exit /b 1
if /i "%~1"=="verify" goto verify
ninja -f native.ninja -j 1 build/argo.exe build/check_decoder.exe build/argo_pt.exe build/check_pt_accum.exe build/check_pt_stream.exe build/check_pt_freeze_cuda.exe build/check_pt_nf4.exe build/check_pt_distill.exe build/check_pt_nll.exe || exit /b 1
exit /b 0
:verify
ninja -f pt-verify.ninja -j 1 ../build/pt-win-build/argo.exe ../build/pt-win-build/check_decoder.exe ../build/pt-win-build/check_wish.exe ../build/pt-win-build/legacy_fixture.exe ../build/pt-win-build/argo_pt.exe ../build/pt-win-build/check_pt_accum.exe ../build/pt-win-build/check_pt_stream.exe ../build/pt-win-build/check_pt_freeze_cuda.exe ../build/pt-win-build/check_pt_nf4.exe ../build/pt-win-build/check_pt_distill.exe ../build/pt-win-build/check_pt_nll.exe || exit /b 1
