# Argo

**Native C++17 / CUDA pre-training and post-training for a single GPU.** Argo combines a fixed-shape Transformer trainer, Vela causal attention and the PEM-16 optimizer. The native path does not require Python or PyTorch. [Noncommercial license](LICENSE).

Argo 是原生 C++17 / CUDA 单卡语言模型训练框架，使用 Vela 因果注意力和 PEM-16 优化器。`argo` 负责预训练，`argo_export` 负责从快照提取权重，`argo_pt` 负责后训练。原生训练不依赖 PyTorch。

**[打开中文操作手册 → 从零构建、训练、暂停、续训到导出](TRAINING.md)**

| 我想做什么 | 从这里开始 |
|---|---|
| 没有显卡或权重，先看完整流程 | [微型 CPU 示例：两步暂停、两步恢复，比较候选分数](TRAINING.md) |
| 自备语料训练语言模型 | [预训练指南：规划显存、分片、验证、停止与恢复](PRETRAINING.md) |
| 学习教师答案、补全中间、排序和检索 | [SFT、SKD、FIM、评分、多任务、Ranking、对比和向量](SUPERVISED.md) |
| 只更新部分参数或学习教师分布 | [冻结、LoRA、NF4 QLoRA、Logits 软蒸馏](ADAPTATION.md) |
| 学习回答偏好或在线采样 | [DPO、ORPO、SimPO、RM、PPO、GRPO、生成](ALIGNMENT.md) |
| 有标准答案，不想先训练奖励模型 | [可验证奖励强化学习（RLVR）：用 PPO 或 GRPO 学习](RLVR.md) |

后训练提供 20 项合成用例、[分词后 JSONL 打包工具](Argo/pack_pt.py)与可复测的主机和 CUDA 入口。`argo_pt_cpu` 是小模型数值对照，不是通用 CPU 推理引擎。通过合成用例不等于特定权重或业务数据已经验证。

[快速上手](#快速上手) · [Ubuntu 部署与验收](UBUNTU.md) · [训练和续训](Argo/NATIVE.md) · [换卡与批量规划](Argo/AMPERE.md) · [数值验证](Argo/VALIDATION.md) · [许可](LICENSE)

## 快速上手

下方是原有构建与预训练入口。后训练请按[操作手册](TRAINING.md)在仓库根目录执行，先跑无需显卡的示例。

### Ubuntu x86_64

在仓库根目录使用 C++17、Ninja 和 CMake 3.24+。默认只运行主机回归，不需要 CUDA 或显卡。

```bash
bash Argo/build.sh host
```

在有兼容驱动和完整 CUDA Toolkit 的空闲机器上，用 `bash Argo/build.sh cuda` 编译原生训练器（默认 SM 8.6）。详见 [Ubuntu 22.04 / 24.04 指南](UBUNTU.md)，含可选 Python 绑定、合成短训与恢复检查。

### Windows x64

以下是经过验证的 Windows x64 构建路径。需要 VS 2022 Build Tools（桌面 C++、Windows SDK、CMake 工具组件中的 Ninja）、CUDA Toolkit 12.6（含 cuBLAS）及兼容驱动。GPU 测试需要支持 BF16 的 NVIDIA 显卡。主构建包含 SM 8.0 和 8.6 机器码，实机验证在 8.6 上完成。

```powershell
git clone https://github.com/Nicholas023/Argo.git
cd Argo
cd .\Argo
./build.cmd test
if ($LASTEXITCODE) { throw "Build or GPU checks failed" }
./build/argo.exe plan --config nik120m-b4.cfg
```

首次 `cd` 进入仓库，第二次进入训练器目录。三个组件都在仓库内，无需拉取子模块。若 CUDA 不在默认目录，构建前设置 `$env:WISH_CUDA`，并确保所用工具包的 `bin` 已加入当前终端的 `PATH`。只想查看内存布局时，将 `./build.cmd test` 改为 `./build.cmd`；`plan` 不分配 GPU 显存，也不启动训练。

- **跑一次训练与恢复**：按[原生示例](Argo/NATIVE.md)生成合成词元，用小模型训练两步，再恢复并追加两步。无需下载模型或语料。
- **直接试一段文本**：[字节模型演示](Argo/README.md)使用随附的短文本。它和原生解码器的语料、配置与存档格式不同。
- **调整显存**：从[四批配置](Argo/nik120m-b4.cfg)或[三批配置](Argo/nik120m.cfg)开始。`budget` 只限制训练内存池，需另给驱动、库和其他应用预留空间。

## 组件

| 目录 | 内容 |
| --- | --- |
| [Argo](Argo/README.md) | 固定形状解码器、手写前反向、显存规划、分片读取和快照恢复 |
| [Vela](Vela/README.md) | BF16 因果注意力、分组查询注意力（GQA）、确定性反向及可选 PyTorch 绑定 |
| [PEM16](PEM16/README.md) | PEM-16、AdamW 对照、原生测试与可选 [WishTrain 适配](PEM16/PYTORCH.md) |

## 单卡实测

下表是已有的预训练基准，不是后训练吞吐或显存承诺。

Windows x64，Nik-120M 配置，129,002,240 个参数，RTX 3050 Ti Laptop 4 GiB，序列长度 8192，梯度累积 1 次。每组预热 3 步、计时 32 步。

| 微批量 | 目标词元/步 | 词元/秒 | 训练内存池 | 整卡计时采样峰值 |
| ---: | ---: | ---: | ---: | ---: |
| [3](Argo/tests/nik120m.json) | 24,576 | 12,226 | 2,462.82 MiB | 2,848.09 MiB |
| [4](Argo/tests/nik120m-b4.json) | 32,768 | 12,241 | 2,994.87 MiB | 3,398.48 MiB |

四批每步处理的词元多三分之一，吞吐基本持平。整卡采样包括其他进程，也可能错过瞬时峰值。短测不能说明长期收敛性；其他批量的[离线规划](Argo/AMPERE.md)不是硬件实测。

仓库提供源码、测试、配置、演示文本和基准记录，不分发预训练权重、正式语料或预编译二进制文件。历史 Nik 对照脚本需要外部模型模块和相应数据，详见[复测条件](Argo/VALIDATION.md)。原生构建和合成数据示例不需要它们。

## 许可

本仓库中的 Argo、Vela 和 PEM16 采用 [PolyForm Noncommercial License 1.0.0](LICENSE)（SPDX：`PolyForm-Noncommercial-1.0.0`）。源码公开，使用、修改与分发须遵守许可条款。本许可不授予商业使用权，不属于 OSI 批准的开源许可。外部依赖遵循各自许可。
