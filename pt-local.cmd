@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "PATH=%WISH_CUDA%\bin;%WISH_CUDA%\bin\x64;%PATH%"
if "%~1"=="" exit /b 2
%*
exit /b %ERRORLEVEL%
