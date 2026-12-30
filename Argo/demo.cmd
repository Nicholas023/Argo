@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0" || goto fail
title WishTrain - PEM-16
if not defined WISH_CUDA set "WISH_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "PATH=%WISH_CUDA%\bin;%WISH_CUDA%\bin\x64;%PATH%"
echo.
echo   WishTrain   /   第一次训练
echo   本次只用 13.5 万参数的小模型，学习四句重复的中文对话。
echo   不下载数据，不启动 120M 训练。
echo.
if not exist build\train.exe call build.cmd
if not exist build\train.exe goto fail
set "CKPT=runs\demo-%RANDOM%-%RANDOM%.ckpt"
echo   [1/2] 训练 360 步。loss 表示预测误差，越低越好。
build\train.exe train --data data\story.txt --model tiny --optim pem --steps 360 --accum 4 --lr 0.0015 --save "%CKPT%" || goto fail
echo.
echo   [2/2] 重新读取存档。只给它“小猫问”的一句，看看它会怎样接话。
echo.
build\train.exe generate --load "%CKPT%" --prompt "小猫问：太阳从哪里升起？" --length 37 || goto fail
echo.
build\train.exe generate --load "%CKPT%" --prompt "小猫问：太阳从哪里落下？" --length 37 || goto fail
echo.
echo   训练完成。模型记住了例句，不等于已经学会通用问答。
echo   本次模型：%CKPT%
echo   想换自己的文本？打开 README.md 查看下一步。
if /i not "%~1"=="--auto" pause
exit /b 0
:fail
echo.
echo   运行失败。请保留上面的错误提示，参考 README.md 或交给我排查。
if /i not "%~1"=="--auto" pause
exit /b 1
