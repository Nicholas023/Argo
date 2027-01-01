# 在 Ubuntu 上构建和验证 Argo

**[新版训练操作手册](TRAINING.md)** · [预训练步骤](PRETRAINING.md) · 后训练请先按手册第 1、2 节准备主机与设备程序。两个教程中的默认输出目录不同。

面向 Ubuntu 22.04 / 24.04 x86_64。原生训练器直接链接 Vela 和 PEM16，不需要 PyTorch。本文以 RTX 3080 Ti（12 GiB，计算能力 8.6）为例，**没有把编译通过当成实卡测试**。

| 目标 | 在仓库根目录执行 | 是否需要显卡 |
| --- | --- | --- |
| 只检查主机代码 | `bash Argo/build.sh host` | 不需要 CUDA、驱动或显卡 |
| 编译原生训练器和测试 | `bash Argo/build.sh cuda` | 需要完整 Toolkit；CMake 可能探测显卡 |
| 另编译可选 Python 绑定 | `bash Argo/build.sh bindings` | 同上，不自动运行训练或设备测试 |

如果显卡正忙，只执行第 1 节。`host` 是默认模式，不是 CPU 训练后端。

## 1. 无显卡构建与回归

需要 Bash、C++17、Ninja、CMake 3.24 或更高版本。Ubuntu 22.04 默认的 CMake 通常是 3.22，可以用虚拟环境安装新版；已具备工具链则跳过安装。Python 在这里用于安装工具和运行可选测试，不是原生训练依赖。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential ninja-build python3-venv
git clone https://github.com/Nicholas023/Argo.git
cd Argo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "cmake>=3.24,<4"
cmake --version
bash Argo/build.sh host
```

以下命令也从仓库根目录执行（这里能同时看到 `Argo/`、`Vela/` 和 `PEM16/`）。换终端后重新激活虚拟环境。

成功时 `Argo/build/host` 的主机测试全部通过，包括新增的后训练主机数值检查。其中 `layout_checks`、`supply_checks`、`snapshot_checks` 分别检查内存布局、分片边界与数据签名、原生快照的读写及损坏处理。快照测试只将设备复制替换为主机复制，不能验证 CUDA 内核或实际显存传输。

## 2. 在独立的 CUDA 机器上编译

以下步骤只在允许使用的空闲机器上做。预装 NVIDIA 驱动不等于已安装 CUDA Toolkit。`nvidia-smi` 显示的是驱动可支持的 CUDA 版本，不是当前编译器版本；用 `nvcc --version` 确认实际工具链。

```bash
nvidia-smi
nvcc --version
```

需使用兼容驱动、NVCC、CUDA 头文件、运行库及 cuBLAS 开发库。若镜像只有驱动，请按 [NVIDIA Linux 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) 为对应的 Ubuntu 版本配置软件源，选择与驱动及主机编译器兼容的 **Toolkit**。例如使用 CUDA 12.6 时可选择 `cuda-toolkit-12-6`，不要为了编译覆盖云镜像的驱动。使用其他版本时替换下面的目录。

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc --version
ARGO_CUDA_ARCHS=86 ARGO_JOBS=2 bash Argo/build.sh cuda
```

默认生成 `Argo/build/linux/argo`（固定形状解码器）和 `Argo/build/linux/train`（旧版字节演示），两者的数据和存档不通用。脚本默认目标是 SM 8.6；同时面向 SM 8.0 和 8.6 可设置 `ARGO_CUDA_ARCHS="80-real;86"`。切换编译器或 Toolkit 时，用 `ARGO_BUILD_DIR` 指定新的构建目录，后文的程序及测试路径也要相应调整。不要与 `host` 共用构建目录。

如需 Python 接口，改用 `bash Argo/build.sh bindings`。两个动态库分别写入 `PEM16/wishtrain/_wish_cuda.so` 和 `Vela/build/vela_ops.so`。另见 [PEM16 的安装与自检](PEM16/PYTORCH.md) 和 [Vela 的绑定说明](Vela/README.md)。运行绑定需要匹配的 CUDA 版 PyTorch。

## 3. 在空闲显卡上做最小验收

先运行合成用例，不需要正式语料、已有存档或 PyTorch：

```bash
ctest --test-dir Argo/build/linux -L "^gpu$" --output-on-failure --no-tests=error
python3 -B Argo/tests/integration.py Argo/build/linux/argo
Argo/build/linux/argo plan --config Argo/nik120m-b4.cfg
```

- 检查 `decoder_checks`、`accum_checks` 和 `native_checks` 均通过。
- [集成测试](Argo/tests/integration.py) 在临时目录中进行短训，比较同一环境连续 4 步与 2 步后恢复再跑 2 步的快照，还覆盖中文路径、多分片、停止标记和损坏输入。不要用 `python -O` 关闭断言。
- `plan` 给出训练内存池规划，不包含 CUDA 上下文、库工作区及其他进程。规划通过不代表一定能分配成功。

### 可选：35 步合成吞吐测试

下面的 Bash 示例新建独立临时目录，生成恰好够 35 次更新的合成数据，不写模型快照。它只用于核对吞吐、内存池和计时口径，不能用于评估模型效果。

```bash
(
  set -eu
  work=$(mktemp -d)
  echo "本次测试目录：$work"
  python3 - "$work/train.bin" <<'PY'
import random, struct, sys
rng = random.Random(2026)
with open(sys.argv[1], "xb") as data:
    for _ in range(35):
        data.write(struct.pack("<32768H", *(rng.randrange(36864) for _ in range(32768))))
    data.write(struct.pack("<H", rng.randrange(36864)))
PY
  Argo/build/linux/argo train --config Argo/nik120m-b4.cfg \
    --train "$work/train.bin" --updates 35 --warmup-steps 3 \
    --perf "$work/steps.jsonl"
)
```

[四批配置](Argo/nik120m-b4.cfg) 每步为 4 × 8192 × 1 = 32,768 个目标。检查标准输出最后的 `summary`：`updates=35`、`tokens=1146880`、`timed_tokens=1048576`。`--warmup-steps 3` 只排除前三步计时，不会更改学习率预热。记录 `tokens_per_s` 和 `peak_mib`，后者是训练内存池大小，**不是整卡显存峰值**。逐步记录写入新的 `--perf` 文件。

## 4. 正式数据与恢复

- 使用普通、不可变的无头小端 `uint16` 文件；词元 ID 必须小于配置的 `vocab`。按顺序重复 `--train` 或 `--dev`，同一集合相邻分片的末尾与开头要重叠一个相同词元。Linux 只读映射使用协作式共享锁，不能阻止忽略锁的写入者；训练期间禁止截断或改写输入。
- 在已核验的数据上生成一次 `manifest`，后续用 `--manifest` 复核原清单，不要重新生成来掩盖变化。快照建议保存在持久化的本地 ext4 文件系统上，需要支持硬链接和同步写入。
- `--resume` 需要原生完整快照（`ARGOSNP1`），必须匹配配置签名、数据和游标；`--init` 只导入权重，不恢复进度。不能直接使用 PyTorch 检查点。跨系统迁移先保留原件，在目标显卡上用原参数和 `--resume`、`--updates 0` 校验加载，不传 `--out`；再用新目录短跑并检查损失和游标。不同显卡、驱动和工具链之间不保证逐字节复现。
- 每次运行使用新的 `--out` 目录和独立的 `--stop-file` 路径。需要安全停止时创建该标记，等程序完成整步并保存后再关机。续训不要复用已存在的停止标记。详见[原生训练指南](Argo/NATIVE.md)。

## 验证范围

以下是原 Ubuntu 构建引入时的历史记录。新增后训练功能的测试入口、选择设备的方法及结果判读见[操作手册第 6 节](TRAINING.md)。

已在 WSL Ubuntu 24.04 x86_64（GCC 13.3、CMake 3.31.6）通过 3 项主机回归；用 CUDA 13.0.88 离线编译并链接 SM 8.6 的训练器、测试程序和两个动态库，检查导出符号，完成 PEM16 Linux wheel 的离线构建与安装。离线构建指定了目标架构并跳过设备探测。未在 Ubuntu 22.04 或 RTX 3080 Ti 上实跑训练，也未在本轮复测 Windows 或执行 PyTorch 更新。[已有性能记录](Argo/AMPERE.md)来自 Windows，不是 Ubuntu 测速。
