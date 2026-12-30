# PEM16 · 原生 CUDA 优化器

本目录维护 PEM-16、作为对照的 AdamW、两者的数值回归和可选的 PyTorch 适配。C++17 / CUDA 核心可以独立构建，不依赖训练框架、Python 或 cuBLAS。

## 构建和测试

在 `PEM16` 目录运行。Windows 本机默认使用 VS 2022 C++ Build Tools、CUDA 12.6、SM 8.6；可设置 `WISH_CUDA` 指向其他 CUDA 工具包。

```powershell
.\build.cmd       # 生成 build/pem16.lib 和 build/check_pem16.exe
.\build.cmd test  # 编译并运行 GPU 回归
```

[CMake 配置](CMakeLists.txt) 提供 `PEM16::pem16`，允许其他 C++ 工程用 `add_subdirectory` 引用。独立配置时启用 `BUILD_TESTING` 可构建 `check_pem16`。

## 原生接口

[头文件](src/optim.cuh) 和 [CUDA 内核](src/optim.cu) 是优化器的唯一源码。`wish::pem` 与 `wish::adam` 接收连续 BF16 权重、梯度和调用方管理的状态。缓冲区首次使用前清零，第一步传入 1。续训时应保留参数顺序、步数、种子、优化器状态和权重补偿。

PEM-16 每参数用 2 字节存储方向与尺度，另用 1 字节存储权重补偿。[原生回归](tests/optim_test.cu) 覆盖两种优化器的数值参考和舍入。

## 可选适配层

`wishtrain` 0.1.0 维持原包名、API 和状态格式。详见 [Nik 接入与重建说明](PYTORCH.md)。绑定默认不构建；在独立配置或 `add_subdirectory` 的父工程中传 `-DARGO_BUILD_BINDINGS=ON` 才会生成共享库。Linux 产物是 `wishtrain/_wish_cuda.so`，Windows 的 CMake 产物是 `wishtrain/_wish_cuda.dll`；Windows 也可继续用 `build_torch.cmd` 单独构建（默认 CUDA 13.0）。安装前需自行构建。

本机的 `dist/`、wheel、共享库（`.so`/`.dll`）和 `build/` 不纳入 Git。仅从源码检出时，原生使用不需要这些预编译文件。
