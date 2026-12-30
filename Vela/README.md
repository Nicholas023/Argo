# Vela · 原生训练注意力引擎

[固定批量提速复测](benchmarks/NIK_12K.md)：Nik-120M 在 3 × 8192 下连续 32 步平均 12,282 词元/秒。融合 QKV 与跳过调试预填充均为可选实验，未切换正式训练。

**独立原型。** 已实现 BF16 因果 GQA 的前向、dQ、dK 与 dV，已在 RTX 3050 Ti Laptop 上验证。使用原生 C++17 和 CUDA，不依赖 Python、PyTorch、cuDNN 或第三方注意力库。Argo 原生解码器已接入 Vela，参见[四批实测](../Argo/AMPERE.md)。未切换 Nik 正式训练。

## 在 Windows 上运行

使用 VS 2022 C++ Build Tools 和 CUDA Toolkit，默认包含 SM 8.0 与 8.6 机器码，仅实机验证了 8.6。构建脚本默认从 CUDA 13.0 目录查找工具包，可用 `VELA_CUDA` 指向其他兼容安装。在仓库的 `Vela/` 目录运行：

```powershell
.\build.cmd test
.\build\vela_bench.exe 3 8192 50
```

第一条命令编译静态库 `build/vela.lib`、测试和基准，随后执行所有原生回归。第二条使用合成输入测单层注意力，不加载模型或启动训练。详见 [正确性报告](tests/README.md) 和 [性能记录](benchmarks/README.md)。

## 计算路径

- [公开接口](include/vela/README.md)：`AttentionPlan` 固定形状，调用方持有连续张量、工作区和 CUDA 流。
- [分块内核](src/kernels/attention.cu)：每块处理 64 行，按 32 列流式遍历。前向在线归一化；反向从 O、行 LSE 与输入重建分块概率。
- [张量核心原语](src/primitives/tile.cuh)：`cp.async` 双缓冲、`ldmatrix` 和 `mma.sync`。BF16 乘法，FP32 累加；参与矩阵乘法的概率权重和分数梯度在指令边界舍入为 BF16。
- [逐行前向参考](src/kernels/forward_baseline.cu)：独立的 FP32 归约路径，供短序列核对。

每个查询块独占 dQ，每个 KV 块按固定顺序遍历所属查询头并独占 dK、dV，不做跨块浮点原子累加。这样会重算部分分数，换取固定归约顺序和小工作区。

历史基准形状 B=3、T=8192、H=12、KV=4、D=64。直接按 `h/3` 选取 KV 头，K 和 V 共 24 MiB，不展开为 72 MiB，也不分配 4608 MiB 的完整分数矩阵。

## 可选训练适配

[PyTorch 绑定](bindings/pytorch/vela_torch.py) 使用当前 CUDA 流、支持一阶自动求导和选择性重算。Windows 可先执行 `build.cmd` 更新静态库，再执行 `build_binding.cmd` 构建 `build/vela_ops.dll`；Linux 或跨平台 CMake 构建使用 `-DARGO_BUILD_BINDINGS=ON`（默认 OFF）：

```bash
# 在 Vela/ 目录；顶层 Argo/ 配置时传同一个开关，产物仍写回各自组件目录
cmake -S . -B build -DARGO_BUILD_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Linux 产物为 `build/vela_ops.so`，[Python 绑定](bindings/pytorch/vela_torch.py) 会按平台加载 `build/vela_ops.so` 或 `build/vela_ops.dll`。绑定默认不参与原生构建，不改变原生静态库依赖。更新绑定后可运行 `python tests/test_binding.py`；该测试需要 CUDA 版 PyTorch 和兼容 GPU。

[Nik-120M 隔离训练对照](benchmarks/NIK120M.md) 包含单层结果、整模吞吐、峰值、算力口径与复测命令。门控与词表融合另用 `build_experiment.cmd` 构建，只用于基准。未替换 Argo 或 Nik 的正式训练路径。
