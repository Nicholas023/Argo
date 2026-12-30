@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0" || goto fail
title WishTrain - local text
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "PATH=%WISH_CUDA%\bin;%WISH_CUDA%\bin\x64;%PATH%"
if "%~1"=="" goto help
if not "%~2"=="" goto help
if /i not "%~x1"==".txt" goto help
if not exist "%~f1" goto help
if not exist build\train.exe call build.cmd
if not exist build\train.exe goto fail
set "CKPT=runs\text-%RANDOM%-%RANDOM%.ckpt"
echo   只在本机读取一个文本文件，用约 646 万参数的小模型训练 200 步。
echo   这是短试训，不会修改原文。存档可能记住原文，请妥善保管。
echo   输入："%~f1"
echo.
build\train.exe train --data "%~f1" --model small --optim pem --steps 200 --save "%CKPT%" || goto fail
echo.
echo   训练完成。存档：%CKPT%
echo   想再训练 200 步？在本目录的终端里粘贴下一行：
echo   .\build\train.exe train --data "%~f1" --resume "%CKPT%" --steps 200 --save "%CKPT%.next"
echo   想生成文字？把下一行的“开头”换成原文中的几个字：
echo   .\build\train.exe generate --load "%CKPT%" --prompt "开头" --length 90
pause
exit /b 0
:help
echo   请把一个 UTF-8 编码的 .txt 文本文件拖到此图标上，至少 129 字节。
echo   第一次体验请双击 demo.cmd。
pause
exit /b 1
:fail
echo   运行失败，请保留上面的错误提示。
pause
exit /b 1
