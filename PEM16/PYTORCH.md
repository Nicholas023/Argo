# Nik-120M 接入说明 · WishTrain for PyTorch 0.1.0

这是可选的 PyTorch 适配。原生 Argo 不需要安装 Python 包。建议先用合成梯度自检，不要替换运行中任务所用的库。

## 1. 安装（Linux x64 / Windows x64，已安装 CUDA 版 PyTorch）

本仓库不含二进制包。请先按第 5 节在 `PEM16/` 构建对应平台的共享库和 wheel，再切换到仓库根目录并激活目标 Python 环境，避免从源码目录导入。下面的命令只安装本地文件，不下载或更换 PyTorch。

Linux x64（wheel 平台标签随构建主机生成，x86_64 为 `linux_x86_64`）：

```bash
python -m pip install --no-index --no-deps ./PEM16/build/wheels/wishtrain-0.1.0-py3-none-linux_x86_64.whl
python -c "import torch,wishtrain; print(wishtrain.__file__,wishtrain.__version__,torch.__version__,torch.cuda.get_device_name())"
```

Windows x64（保留原 PowerShell 路径）：

```powershell
python -m pip install --no-index --no-deps .\PEM16\build\wheels\wishtrain-0.1.0-py3-none-win_amd64.whl
python -c "import torch,wishtrain; print(wishtrain.__file__,wishtrain.__version__,torch.__version__,torch.cuda.get_device_name())"
```

Windows 已测：Windows x64、Python 3.12.14、PyTorch 2.11.0+cu130、RTX 3050 Ti Laptop（计算能力 8.6），动态库使用 CUDA 13.0、目标 sm_86。Linux 使用 CMake 生成 ELF 共享库并打入 wheel；wheel 标签是构建主机的 `py3-none-<platform>`，默认产物为 `linux_x86_64`，不是 manylinux 认证包。打包后 `_wish_cuda.so`/`_wish_cuda.dll` 内置于 wheel，安装该 wheel 不要求编译器或 CUDA Toolkit，但仍需可用的 NVIDIA 驱动和 CUDA 版 PyTorch。嵌入式 Python 若不使用 pip，可将整个 `wishtrain` 目录（含对应平台的 `_wish_cuda.so` 或 `_wish_cuda.dll`）复制到自己的版本目录，把其**父目录**加到 `sys.path` 最前面再导入。不要把工作区开发版混入固定版本。

### 先跑一遍最小自检（无语料、不训练模型）

```python
import torch
from wishtrain import PEM16, NativeAdamW

for cls in (PEM16, NativeAdamW):
    p = torch.nn.Parameter(torch.ones(2, device="cuda", dtype=torch.bfloat16))
    opt = cls([p], lr=0.125, weight_decay=0, seed=2026)
    p.float().sum().backward()
    opt.step()
    assert p.tolist() == [0.875, 0.875]
    print(cls.__name__, opt.last_grad_norm, opt.last_clip_scale, opt.stats()["count"])
    opt.zero_grad(set_to_none=True)
```

## 2. 正式接入的调用约定

```python
import torch
from wishtrain import PEM16, NativeAdamW

# 先转换、绑定共享权重，再创建优化器。仅 autocast 不够。
model = model.to(device="cuda", dtype=torch.bfloat16)
groups = [
    {"params": [(n, p) for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2],
     "weight_decay": 0.01},
    {"params": [(n, p) for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2],
     "weight_decay": 0.0},
]
groups = [g for g in groups if g["params"]]  # 无偏置等结构可能有空组
opt = PEM16(groups, lr=1e-4, beta=0.5, rho=0.98, eps=1e-9, seed=2026)
# 另一炉重新初始化同一模型、重新创建 groups；不要同时更新同一份权重。
# opt = NativeAdamW(groups, lr=1e-4, beta=0.9, rho=0.98, eps=1e-8, seed=2026)

# 也可以直接用 PEM16(model.parameters(), lr=1e-4, seed=2026)。
opt.zero_grad(set_to_none=True)
for batch in micro_batches:
    (compute_loss(model, batch) / len(micro_batches)).backward()
opt.step()                         # 所有累积完成后只调用一次
# scheduler.step()                  # 如果使用 PyTorch 调度器，放在成功更新之后
opt.zero_grad(set_to_none=True)
print(opt.last_grad_norm, opt.last_clip_scale)
```

- 例中 `model`、等权微批列表 `micro_batches`、`compute_loss` 由训练方提供。各组可独立设置 `lr`、`weight_decay`、`beta`、`rho` 和 `eps`。若用调度器，只调学习率；不要启用假设有 `betas` 元组的动量调度。支持直接修改 `opt.param_groups[i]["lr"]`，允许为 0。`lr=0` 仍更新状态；`grad=None` 则不更新该张量，不做衰减、不推进其步数。
- **裁剪二选一**：通常只用 `opt.step()`，有效梯度跨所有组计算一个 FP32 L2 范数，默认系数 `min(1, 1/norm)`，零范数取 1。若外部已算好系数但尚未缩放梯度，改用 `opt.step(clip_scale=c)`，其中 `0 ≤ c ≤ 1`；只用这个系数一次。若外部已原地裁剪，只传 `1.0` 且确认全局范数不超过 1。不要先原地裁剪又传原系数。系数不是 AMP 损失缩放值。
- 两种路径均检查原始范数，非有限抛出 `FloatingPointError`，外部系数无法保证范数 ≤ 1（容差 1e-4）则抛出 `ValueError`，均在更新前停止。`last_grad_norm` 是输入范数，`last_clip_scale` 是实际系数。缩放在 CUDA 内核中进行，不修改 `.grad`。范数检查每步读取一个标量并同步；外部系数不会消除这次检查。
- v0.1 限单张 CUDA 显卡、普通 eager 模式、连续且非空的稠密 BF16 权重与梯度；单张量元素数小于 2³¹。不接收 FP32 参数、稀疏梯度、重叠权重、CUDA Graph 捕获。权重绑定只传同一个参数一次。跨不同流生产和消费张量时，调用方仍需用事件或 `wait_stream` 建依赖。未验证分布式、编译捕获和分片状态。
- PyTorch 负责模型、反向、调度及分配。适配层用 C ABI 直接传 GPU 指针与当前 CUDA 流给原生实现，无 Python 公式副本或 CPU 状态卸载。原生训练引擎无需安装此包。

## 3. 状态与断点

训练更新完成后保存。下面的 `scheduler` 是可选项，不用时去掉相关行。

```python
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(), "step": step}, path)

# 重建同结构的 BF16 模型、同类型优化器、同分组和调度器，再加载。
ckpt = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model"])
scheduler.load_state_dict(ckpt["scheduler"])
opt.load_state_dict(ckpt["optimizer"])
step = ckpt["step"]
```

- 保留整个优化器字典（含 `wishtrain` 元数据），不要对状态执行 `.bfloat16()`。PEM 的 `packed` 是 INT16 容器，存放 16 位原始编码；`residual` 是 INT8。原生 AdamW 的一二阶矩保持 FP32，补偿同样是 INT8。没有 FP32 主权重。
- 保持组数、参数顺序和名字不变；推荐传命名参数，以便拒绝顺序变化。未命名时无法识别同形状交换。舍入使用基础种子加固定参数序号及该参数更新计数；每个参数的首步为 1。不能把原生引擎的整机存档与 PyTorch 字典混用。
- `map_location="cpu"` 只用于读档，不是训练卸载。完整重现实验还需由训练端保存数据位置、随机数、采样状态等，建议在一次更新结束后存档。

## 4. 按需统计与实验反馈

`opt.stats()` 才会启动统计内核、同步并返回当前所有已初始化状态的全局快照。关闭方式就是不调用：更新内核中没有统计分支、没有常驻统计缓冲。建议每几百步采样一次，测速窗口内不要采样。

| 字段 | 解释 |
|---|---|
| `count` | 已经初始化的元素总数，不只本步有梯度的元素 |
| `residual_hist`、`residual_zero_rate`、`residual_edge_rate` | 256 桶，索引减 128 即补偿码；零占比和端点 −128/127 占比 |
| `direction_hist`、`direction_saturation_rate` | 仅 PEM；索引减 128 即方向码，饱和率为码值 ±127 的占比 |
| `scale_hist`、`scale_saturation_rate` | 仅 PEM；按无符号码 0…255 计数，饱和率为码 255（尺度 3.75）的占比 |

这是**存储码端点占比**，不是截断事件次数。首步出现较多 ±127 并不自动表示异常。所有比例范围 0…1。

出现问题时请转交：版本号、PyTorch/CUDA/GPU、优化器与各组配置、实际步数及学习率、裁剪前范数和系数、异常前后训练及验证 loss、吞吐量和峰值显存、可选统计快照、完整报错或最小复现。无需转交语料或整份模型。对照实验请固定初始化、数据顺序、有效批量、训练预算和评测窗口，分别记录最优超参数。

## 5. 验收与重建

- 9 项适配测试通过，另有原生 5 组回归通过。单张量 259 个元素、6 组更新（含零学习率和外部系数），两个优化器每步的权重、补偿、打包状态或一二阶矩均与独立的 CUDA 12.6 原生直接调用逐字节一致。对照用相同输入与系数，不等价于任意分组与原生扁平池整体随机序列相同。
- 多组测试在第 3 步保存，经过 CPU 加载后再做 6 步，每步与不中断路径逐字节核对。另覆盖非默认流、学习率调度、损坏状态、空梯度和错误输入。
- 用 2,097,152 个元素实测张量存储（有梯度、状态已初始化）：PEM-16 为 2+2+2+1 = **7 B/参数**；NativeAdamW 为 2+2+4+4+1 = **13 B/参数**。不含激活、缓存、上下文、Python 元数据等。它不是 `torch.optim.AdamW` 的显存对比，未验证正式预训练质量或吞吐量。

以下 Linux 构建依赖 CMake 3.24+、CUDA Toolkit（含静态 `libcudart_static.a`）、C++17 编译器、现有 PyTorch、pip、setuptools 和 wheel。绑定默认不构建，只在配置时传 `-DARGO_BUILD_BINDINGS=ON` 才启用；常规 CUDA 配置可能探测 GPU，无卡回归请参照[Ubuntu 指南](../UBUNTU.md)的主机测试。在 `PEM16/` 目录：

```bash
cmake -S . -B build -DARGO_BUILD_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
# 产物：wishtrain/_wish_cuda.so（供直接从源码导入）
python -B tests/test_torch.py  # 需要显卡；Linux 验收同样以第 1 节合成自检为准
# 离线打包到 build/wheels/wishtrain-0.1.0-py3-none-linux_x86_64.whl
python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir build/wheels .
```

从仓库顶层原生工程一并开启两个可选绑定（在仓库根目录执行；任意 `add_subdirectory` 父工程传入同一缓存变量也有效）：

```bash
cmake -S Argo -B build -DARGO_BUILD_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
# 产物仍在各组件目录：PEM16/wishtrain/_wish_cuda.so、Vela/build/vela_ops.so
```

Linux wheel 的平台标签由 `sysconfig.get_platform()` 决定（x86_64 为 `py3-none-linux_x86_64`），不生成 manylinux 标签；它面向同架构、兼容 glibc 的 Ubuntu 本机环境，不能当作 manylinux 分发包上传 PyPI。重新构建的二进制哈希可能变化；对外发布时请另起版本，保留已用于训练的包。

Windows 原构建路径保留。在 `PEM16/` 目录需 VS 2022 C++ Build Tools、CUDA 13.0、现有 PyTorch、pip 和 setuptools（实测 81.0.0）：

```powershell
.\build_torch.cmd
$env:WISH_TORCH_CUDA = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
.\build_torch.cmd reference
Remove-Item Env:WISH_TORCH_CUDA
python -B tests/test_torch.py
python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir build/wheels .
```

Windows 也可用同一 CMake 开关生成 `wishtrain/_wish_cuda.dll`（如 `-G Ninja`）；`build_torch.cmd` 默认使用 CUDA 13.0，无该版本时仍按原说明设置 `WISH_TORCH_CUDA`。只装有 CUDA 13.0 时可省略设置和清除环境变量两行，同版本编译参考程序。
