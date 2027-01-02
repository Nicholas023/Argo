# Argo 操作手册：从预训练到后训练

**第一次来？** 有一台 Windows 或 Ubuntu 电脑就能先跑通第 1 节：用合成数据做两步，退出，再恢复两步，看到导出的权重和评分。无需显卡、外部模型或在线服务。想直接训练自己的模型，请按下表选入口，不必按编号跑完所有算法。

| 你的起点 | 下一步 | 产物 |
|---|---|---|
| 只有语料和分词器，想从零开始，或接着预训练 | [预训练：配置、数据、显存预算、启动、验证与恢复](PRETRAINING.md) | 完整预训练快照 |
| 已有 Argo 预训练快照，想换任务 | 见下文第 3 节，先核验并导出，不要直接把快照传给后训练器 | 纯 BF16 权重 |
| 想用自己的分词结果做一次微调 | 第 4 节，先照做四行 JSONL 的例子，再换成自己的数据 | 可续训状态、可复用权重 |
| 想学答案、补中间内容、给候选打分、做排序或检索 | [监督、蒸馏、评分与向量：PT01–08](SUPERVISED.md) | 语言模型、逐词分数或编码器 |
| 只改部分参数、挂适配器或模仿教师概率 | [冻结、LoRA、QLoRA 与软蒸馏：PT09–12](ADAPTATION.md) | 权重、适配器或教师缓存 |
| 想学偏好、训练奖励模型、生成或在线优化 | [DPO、ORPO、SimPO、奖励、PPO、GRPO 与采样：PT13–19](ALIGNMENT.md) | 策略、奖励模型或采样结果 |
| 让模型作答，再用标准答案判分 | [无需奖励模型的 RLVR：PT20](RLVR.md) | 在线训练状态、策略纯权重 |

**三个概念先分开。** `argo` 用连续词元流预训练；`argo_pt` 用有角色、有监督范围的独立样本做单卡后训练；`argo_pt_cpu` 是只跑小形状的数值参考。`argo_export` 在主机上把预训练快照转成后训练可用的纯权重。另有 [旧字节演示](Argo/README.md) 的 `train` 程序，数据和存档不通用。

**先选一个任务，不用按顺序跑完各章。** 各章节都有本章所需的前置步骤，切换章节后请重新设置变量（尤其是程序 `PT`、配置 `CFG`、起点 `BASE`）。同一节的 Bash 和 CMD 命令二选一。`>` 重定向会覆盖同名日志，重复实验要换新目录。

| 如果你需要… | 从哪里开始 | 跑通标志 |
|---|---|---|
| 快速确认环境能工作 | 下方第 1 节；无需下载权重、无需 GPU | `PAUSED step=2` → `DONE step=4` |
| 从零预训练再迁移 | [预训练](PRETRAINING.md)第 2–6 节 → 本页第 3 节 | 第 2 步完整档 → 导出、复读 → 同结构微调 1 步 |
| 准备可直接查看的样本 | [合成数据工具](Argo/guide_data.py)，按分章选 `pretraining`、`supervised`、`adaptation` 或 `alignment` | 预训练为两个 1,024 词元分片；后训练为可读 JSONL 和 `.pt` |

示例使用三套不同架构：`compact.cfg`（预训练）、`pt-ime.cfg`（输入法等）、`pt-micro.cfg`（适配器、偏好等）。**它们的权重不能互换。** 真正跨阶段使用时，按原模型结构和原分词器重新准备后训练配置和数据，不要直接套用演示配置。

## 1. 先跑一个能暂停、恢复和评分的例子

下载完整仓库。下文所有命令从**同时看得到 `Argo/`、`PEM16/`、`Vela/` 的仓库根目录**执行。已下载则直接进入这个目录，不要再次克隆。每条命令成功后再运行下一条。

```text
git clone https://github.com/Nicholas023/Argo.git
cd Argo
```

需要 64 位系统和 Python 3.10+。示例只用标准库，不能开 `-O` 或 `PYTHONOPTIMIZE`。原生程序本身不需要 Python 或 PyTorch。教程的 `first` 是实验名，只能用新的短英文名、数字、下划线或连字符。

### Windows x64：命令提示符（CMD，不是 PowerShell）

安装 Visual Studio 2022 或 Build Tools，勾选桌面 C++、Windows SDK、C++ CMake 工具（含 Ninja）。确认 `python --version` 指向可用的 Python 3。

```bat
call pt-host.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
python -B -X utf8 Argo/tests/pt_ime_demo.py start first
```

构建末尾应显示 `100% tests passed`。看到 `PAUSED step=2` 后进程已退出。可在同一窗口继续；若换窗口，回仓库根目录并重新设置环境变量。

```bat
set "ARGO_PT_HOST_DIR=build/pt-win-host"
python -B -X utf8 Argo/tests/pt_ime_demo.py resume first
```

### Ubuntu x86_64：Bash

需要支持 C++17 的 g++、Ninja、Python 3.10+（参考环境 Ubuntu 24.04、g++ 13）。下列 Ninja 构建不需要 CUDA。

```bash
ninja -f pt-linux.ninja -j1
python3 -B -X utf8 Argo/tests/pt_ime_demo.py start first
# 看到 PAUSED step=2 后再执行：
python3 -B -X utf8 Argo/tests/pt_ime_demo.py resume first
```

### 看懂输出

成功标志是 `DONE step=4`。打开 `build/pt-win-host/ime-demo-first/`（Windows）或 `build/pt-linux/ime-demo-first/`（Ubuntu）：

| 文件 | 能回答什么问题 |
|---|---|
| `data/manifest.json`、`data/train.pt` | 用了哪些合成数据，训练器实际读取了什么？ |
| `start.json`、`resume.json`、`pause.json` | 第二段是否从第 2 步开始？基座与程序是否一致？ |
| `two.state`、`four.state` | 含进度和优化器，分段训练用它们续训。 |
| `base.weights`、`final.weights` | 初始与最终纯权重，用来评分或初始化新任务。 |
| `before/evaluation.json`、`after/evaluation.json` | 首选命中、纠回、误改与信息不足时的干预。先看各项分母，不能当作产品准确率。 |

这是微型因果模型配合演示字节词表的流程验证。**不能把演示数据直接喂给另一套分词器的权重。** 重做时将两条命令中的 `first` 换成相同的新名字；不要删除上一次结果来消除报错。

## 2. 选择后端，定位可执行程序

| 本手册使用的目录 | 主机导出与小模型 | 单卡后训练 |
|---|---|---|
| Windows | `build/pt-win-host/argo_export.exe`、`argo_pt_cpu.exe` | `build/pt-win-build/argo_pt.exe` |
| Ubuntu | `build/pt-linux/argo_export`、`argo_pt_cpu` | `build/pt-cuda/argo_pt` |

先按第 1 节完成主机构建，设备套件也需要主机导出器。训练专章的 `$PT` 是你选定的程序路径，`$CFG` 是模型配置，`$BASE` 是初始权重；这些是 Bash 变量，不是 Argo 开关。CMD 使用 `%PT%` 等形式。正式配置要用 `argo_pt`，不要指望 CPU 参考后端自动接替。

**仅在有目标显卡环境、准备执行设备测试时用下面这组。** 参考配置是支持 BF16 的 NVIDIA 单卡、CUDA Toolkit 12.6（含 cuBLAS）和匹配的驱动。编译与设备执行分开；不带 `--cuda` 的 Python 套件不测试设备。

Windows CMD：`pt-offline.cmd verify` 只编译。Toolkit 不在默认目录时先将 `WISH_CUDA` 设为安装根目录。`pt-local.cmd` 为子进程添加 CUDA 运行库路径。

```bat
call pt-offline.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
set "ARGO_PT_GPU_DIR=build/pt-win-build"
call pt-local.cmd python -B -X utf8 Argo/tests/pt_suite.py --cuda --case PT01
```

Ubuntu Bash：需要 CMake 3.24+。例子指定 SM86，按目标卡选择受支持的架构；参见 [Ubuntu 工具链](UBUNTU.md) 和 [显存、批量与架构](Argo/AMPERE.md)。

```bash
cmake -S Argo -B build/pt-cuda -G Ninja -DARGO_HOST_ONLY=OFF -DBUILD_TESTING=ON -DARGO_BUILD_BINDINGS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/pt-cuda -j1
python3 -B -X utf8 Argo/tests/pt_suite.py --cuda --case PT01
```

这套路径与预训练教程里的 `Argo/build/` 是**不同输出目录**。`--case PT01` 只跑指定的联合样例，完整验收见第 6 节。`argo_pt_cpu` 限制：`batch × seq ≤ 1024`、`vocab ≤ 4096`、`layers ≤ 4`、`width ≤ 256`、`ffn ≤ 1024`、`accum ≤ 64`，并受配置合法性检查。CPU 和 CUDA 的训练状态不能互换。

## 3. 怎样把已有的预训练模型交给后训练器

**继续原任务**用 `--resume` 恢复该任务的状态。**换任务**用 `--init` 加载与新任务架构兼容的纯权重，重建优化器、进度和学习率调度。不能把 `.argo` 改名成 `.weights`，也不能直接读 PyTorch、safetensors 或旧 `train` 字节模型的检查点。

### 从完整预训练快照导出

下面是路径模板，不是下载仓库后就存在的文件。先按 [预训练章](PRETRAINING.md) 准备好**原配置、原训练分片、原验证分片和原快照**。以原来只有一份训练分片和一份验证分片为例，`runs/` 已存在，两个输出文件必须不存在。

```bash
build/pt-linux/argo_export export --config runs/pre.cfg --source runs/a/step-2.argo --train runs/train.bin --dev runs/dev.bin --out runs/base.weights --again runs/check.weights
build/pt-linux/argo_export identity --config runs/pre.cfg --snapshot runs/base.weights
```

```bat
build\pt-win-host\argo_export.exe export --config runs/pre.cfg --source runs/a/step-2.argo --train runs/train.bin --dev runs/dev.bin --out runs/base.weights --again runs/check.weights
build\pt-win-host\argo_export.exe identity --config runs/pre.cfg --snapshot runs/base.weights
```

- 多分片按**原顺序**重复 `--train` 和 `--dev`。原来没有验证集就省略 `--dev`。完整状态必须给训练数据，导出器会重新验证签名和游标；不用重新训练。仅有清单无法取代分片。若已有兼容的纯权重，直接做 `identity --snapshot` 检查即可。
- 核对导出 JSON 中 `source_step` 是所选快照的步号、`output_signature` 是 `argo.weights.v1`、`output_step` 和 `output_cursor` 都是 0、`file_equal` 和 `readback_verified` 都为 `true`。`--again` 必填，写第二份纯权重供一致性校验，预留足够主机内存和磁盘空间。原件不动。
- **记录整文件摘要**：`identity` 的 `file_sha256`，或 `export` 的 `out_sha256`。不是 `weights_sha256`、`identity`、数据摘要或训练状态摘要。后续 `--base-sha` 用实际初始化文件的 64 位小写十六进制摘要。
- 新建后训练配置时保留模型结构、词表及 ID 含义、位置编码等语义；再单独制定 `seq`、`batch`、`accum`、`chunk`、预算和学习率计划。能读出权重只证明格式和布局通过，不证明分词器匹配。先做固定样本的零更新评分，与来源端同一词元和相同计分范围对照，再做一次限步实验。

### 把刚才导出的基座用于一次后训练

这一步专门演示**同一结构跨阶段交接**。只有按预训练章用 `compact.cfg` 合成示例、并且已经在上一节导出 `runs/base.weights` 时，才能直接照抄。它不会修改原快照。不要对自己的模型使用这里的合成词元和演示学习率。

Ubuntu Bash：

```bash
python3 -B -X utf8 Argo/pack_pt.py Argo/tests/pt_rows.jsonl runs/bridge.pt --vocab 512 --seq 33 --tokenizer-id toy512-v1 --template-id qa-v1
build/pt-linux/argo_pt_cpu train runs/pre.cfg runs/bridge.pt --init runs/base.weights --updates 1 --out runs/bridge.state --export runs/bridge.weights
```

Windows CMD：

```bat
python -B -X utf8 Argo/pack_pt.py Argo/tests/pt_rows.jsonl runs/bridge.pt --vocab 512 --seq 33 --tokenizer-id toy512-v1 --template-id qa-v1
build\pt-win-host\argo_pt_cpu.exe train runs/pre.cfg runs/bridge.pt --init runs/base.weights --updates 1 --out runs/bridge.state --export runs/bridge.weights
```

示例里的第 2 步预训练快照现在变成后训练的起点。`--init` **重新从 0 计步**，末行应为 `{"event":"saved","step":1,"samples":2}`。继续这次微调用 `bridge.state`；另开任务用 `bridge.weights`。这一步验证接口和格式，并不评估语义质量。

## 4. 换成自己的数据：从四行 JSONL 开始

### 跑通最小 SFT

本节只需第 1 节的主机构建，使用 [示例行](Argo/tests/pt_rows.jsonl)、[微型配置](Argo/pt-micro.cfg) 和 [数据打包器](Argo/pack_pt.py)。程序不下载模型。`make-old --kind weights` **只用于生成测试初值**，不是导出你已训练好的模型。下列实验独立于 `first`；重做时换一套全新的输出文件名。

Windows CMD：

```bat
python -B -X utf8 Argo/pack_pt.py Argo/tests/pt_rows.jsonl build/pt-win-host/rows.pt --vocab 64 --seq 12 --tokenizer-id toy64-v1 --template-id qa-v1
build\pt-win-host\argo_export.exe make-old --config Argo/pt-micro.cfg --kind weights --out build/pt-win-host/toy.weights
build\pt-win-host\argo_pt_cpu.exe train Argo/pt-micro.cfg build/pt-win-host/rows.pt --init build/pt-win-host/toy.weights --updates 1 --out build/pt-win-host/one.state --export build/pt-win-host/one.weights
```

Ubuntu Bash：

```bash
python3 -B -X utf8 Argo/pack_pt.py Argo/tests/pt_rows.jsonl build/pt-linux/rows.pt --vocab 64 --seq 12 --tokenizer-id toy64-v1 --template-id qa-v1
build/pt-linux/argo_export make-old --config Argo/pt-micro.cfg --kind weights --out build/pt-linux/toy.weights
build/pt-linux/argo_pt_cpu train Argo/pt-micro.cfg build/pt-linux/rows.pt --init build/pt-linux/toy.weights --updates 1 --out build/pt-linux/one.state --export build/pt-linux/one.weights
```

成功时先看到 `ARGOPT01 rows=4`，再看到 `start → update → saved`。本例第 1 步是 **4 个样本、48 个物理位置、9 个监督目标，权重和 9**。这些数比不同机器上最后几位浮点值更适合核对流程。`--out` 是续训状态，`--export` 是新任务可用的权重。

### 再做一步，确认没有重头来过

从上一步 `start` 行复制 `base_sha256`，用实际值替换 `HEX`（不保留占位词）。也可用第 3 节的 `identity` 加本节的配置和 `toy.weights` 查回。两端任选一条：

```bat
build\pt-win-host\argo_pt_cpu.exe train Argo/pt-micro.cfg build/pt-win-host/rows.pt --resume build/pt-win-host/one.state --base-sha HEX --updates 1 --out build/pt-win-host/two.state
```

```bash
build/pt-linux/argo_pt_cpu train Argo/pt-micro.cfg build/pt-linux/rows.pt --resume build/pt-linux/one.state --base-sha HEX --updates 1 --out build/pt-linux/two.state
```

第二次的 `start.step` 应为 1，`saved.step` 为 2。`--updates` 是本段**追加量**，必须为正，累计不能超过配置的 `steps`。本例普通监督数据按行循环，第二步又用了同一批样本，不代表有独立的验证收益。验证用单独编译的留出数据，训练时加 `--dev dev.pt`。

### JSONL 每行怎么写

使用 `--rlvr` 时改用[三字段题目与答案格式](RLVR.md)。其余模式的输入为 UTF-8，每行一个六元素数组，无表头、无空行。先用**和模型一致的分词器**把原文变成 token ID。打包器只负责结构转换，不会分词、截断、插入 EOS、补标签或判断偏好。

```json
[0, 1, 0, 0, [1, 9, 4, 10, 2], [0, 0, 0, 1, 1]]
```

按顺序是 `[样本唯一编号, 角色, 组号, 组内索引或类别, 词元数组, 目标权重数组]`。本行只学 `10` 和 `2`，前 3 个词元仍作条件。**权重直接对齐要预测的词元**，程序内部会右移标签；不要手动再移一次。若不希望学最后的 EOS，其权重设为 0。

| 角色 | 用途 | 对齐与分组规则 |
|---|---|---|
| 1、2 | SFT / 硬标签、FIM | 1 可有多个监督区间；2 只允许一段。首项权重必须为 0。 |
| 3 | 序列评分 | 同组候选索引不重复；权重是 0 或 1，只有一段 1。 |
| 4、5、6 | 好回答、坏回答、忽略候选 | 组内共用提示，回答区是连续的 1；偏好对只用 4 和 5。 |
| 7、8、9；10 | 查询、正例、困难负例；独立编码 | 权重全零；训练和编码分文件。组号与类别按向量章定义。 |
| 11 | 生成与在线训练提示 | 权重与索引都为 0，长度 `1..seq−1`，要给生成留位置。 |

每个文件只放上表中同一用途的行。其余任务的每行长度 `2..seq`，两个数组等长；词元在 `[0,vocab)` 内，权重是有限、非负的 float32。普通 SFT 一整步监督权重和为 0 会被拒绝。`--seq` 和 `--vocab` 必须与配置一致。不要把 `.pt` 后缀误认成 PyTorch 文件。

`--tokenizer-id` 和 `--template-id` 分别对输入的 UTF-8 标识字符串计算 SHA-256。建议填词表与分词规则的版本指纹、模板及特殊标记的版本指纹；同一任务的训练、验证、评分都用相同定义，内容变化时更换标识，不能仅按词表大小复用。与自有编译器协作时核对**写入头部的摘要字节**，传入十六进制文字会再次散列。

打包器检查行、角色与基础掩码，不代替原生训练器的组容量、类别、同提示和目标组合检查。当前语料按文件读入内存，上限 1 GiB、400 万行；工具也需要足够的主机内存。自写转换器可对照 [二进制读取实现](Argo/src/pt_data.cpp) 和 [格式测试](Argo/tests/pt_pack_test.py)：小端 `ARGOPT01`，含词表、序长、行数、两份描述摘要、记录与尾部 SHA-256。

## 5. 二十项能力如何选择

每一项都能按编号跑随附的微型样例，指令见第 6 节。表中给的是**入口或选项**，不是完整命令；点击章名查看输入、参数示例及产物。一次训练只选一个主目标。

| 编号 | 你要完成的事 | 原生入口或选项 | 操作章 |
|---|---|---|---|
| PT01 | 只学回答，不把提示当标签（SFT） | `train + 角色 1` | [监督与向量](SUPERVISED.md) |
| PT02 | 学习教师给出的离散答案（SKD） | `离线硬标签 → train` | [监督与向量](SUPERVISED.md) |
| PT03 | 看到左右文后补中间（FIM） | `重排输入 → train + 角色 2` | [监督与向量](SUPERVISED.md) |
| PT04 | 给一组候选逐条打分 | `score` | [监督与向量](SUPERVISED.md) |
| PT05 | 混合监督任务，区分采样比与权重 | `train --mix` | [监督与向量](SUPERVISED.md) |
| PT06 | 学习两两或整组排序（Ranking） | `train --rank pair / list` | [监督与向量](SUPERVISED.md) |
| PT07 | 训练查询和文档的相似性（InfoNCE） | `train --embed` | [监督与向量](SUPERVISED.md) |
| PT08 | 导出向量模型并编码检索（Embedding） | `encode --encoder` | [监督与向量](SUPERVISED.md) |
| PT09 | 冻结参数，只更新选中块 | `train --trainable` | [适配与蒸馏](ADAPTATION.md) |
| PT10 | 训练低秩增量、装载或合并（LoRA） | `train --lora bf16:…` | [适配与蒸馏](ADAPTATION.md) |
| PT11 | 在压缩基座上训练适配器（QLoRA） | `train --nf4 … --lora nf4:…` | [适配与蒸馏](ADAPTATION.md) |
| PT12 | 学习教师完整概率分布（软蒸馏） | `logits → 缓存 → train --kd` | [适配与蒸馏](ADAPTATION.md) |
| PT13 | 带固定参考的偏好优化（DPO） | `train --pref dpo:…` | [偏好与在线](ALIGNMENT.md) |
| PT14 | 正例监督结合偏好（ORPO） | `train --pref orpo:…` | [偏好与在线](ALIGNMENT.md) |
| PT15 | 带长度归一及间隔的偏好（SimPO） | `train --pref simpo:…` | [偏好与在线](ALIGNMENT.md) |
| PT16 | 训练与调用奖励模型（RM） | `train --pref rm → reward` | [偏好与在线](ALIGNMENT.md) |
| PT17 | 用价值估计做在线优化（PPO） | `ppo` | [偏好与在线](ALIGNMENT.md) |
| PT18 | 用组内相对奖励做在线优化（GRPO） | `grpo` | [偏好与在线](ALIGNMENT.md) |
| PT19 | 从当前策略生成、采样、查看轨迹 | `generate / 在线训练内部采样` | [偏好与在线](ALIGNMENT.md) |
| PT20 | 让策略在线作答，按独立答案表判分（RLVR） | `ppo` 或 `grpo` 加 `--rlvr KEY` | [可验证奖励](RLVR.md) |

**操作边界：**

- `--mix`、`--rank`、`--embed`、`--kd`、`--pref` 不能互相叠加。LoRA 不与投影、软蒸馏或偏好目标叠加。PPO / GRPO 会自行采样，不能把任意离线聊天记录当在线轨迹继续更新。
- 离线 `train` 的 `--out` 是一个新状态文件，不是预训练的输出目录。用短段 `--updates` 控制停点；在线用 `--rounds`，只在完整轮次边界恢复。不要假设强杀能留档。状态和导出文件分开写；若导出失败，先核实状态已保存到哪一步，避免重复更新。
- 续跑时保留原训练数据、模板、分词器、目标参数、冻结选择、优化器、调度、后端与辅助模型。用新输出路径，`--resume` 代替 `--init`。从训练态评分还需 `--train-data` 与相应原目标选项。适配器、量化基座、编码器、奖励头不是普通语言模型权重。
- `argo plan` 估算的是预训练主干的内存池，不是后训练整卡峰值。初测优先减小样本长度、批量和分块，在新配置中验证。生成与软蒸馏要求 `vocab × chunk ≤ 67,108,864`；如词表 36,864、chunk 2048 的 FP32 分块为 288 MiB，超出 256 MiB 限制。改为 512 为 72 MiB，还必须满足 `chunk ≤ batch × seq`。这不保证其他缓冲或多角色总显存足够。

## 6. 复测、排错和交接

### 跑测试，不是跑正式训练

先完成第 1 节的构建。在仓库根目录运行。Windows CMD 先执行 `set "ARGO_PT_HOST_DIR=build/pt-win-host"`，下方 `python3` 换成 `python`。

```bash
# 检验 JSONL 打包、掩码与防覆盖
python3 -B -X utf8 Argo/tests/pt_pack_test.py
# 单项：换成 PT01 至 PT20，复用同一夹具的编号会一并执行
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT11
# 完整主机套件：不要带 --case、--units 或 --integration
python3 -B -X utf8 Argo/tests/pt_suite.py
```

完整主机套件包含 13 项 C++ 检查、导出检查和 10 组集成实验。完整设备套件需要第 2 节的设备环境，去掉该节最后一条命令的 `--case PT01`，**保留 `--cuda`**。目标是退出码 0、`passed` 有 1–20、`failed [] missing []`。打开最后打印的 `suite-…/index.json`，核对 `scope=all`、`ok=true` 和 `backend`；`checks` 中有程序、参数、退出码和各组结果路径。单项通过不代表全部通过。

| 症状 | 先检查 |
|---|---|
| 找不到程序，或示例不在仓库根 | 区分外层仓库和内层 `Argo/`；检查构建是否成功、路径环境变量是否在当前终端设置。Windows 默认 `pt-host` 和本教程的 `pt-win-host` 不是同一目录。 |
| `already exists`、`File exists` | 输出必须是新名字，父目录需已存在。先查是否上一段已完成，不要删掉已有快照。 |
| `corpus shape mismatch` 或 `token outside vocabulary` | 核对数据的 `seq/vocab`、分词器、特殊 ID 与配置。不要为消除报错直接改模型词表。 |
| 目标为空、报分组错误 | 先打印一行词元与权重，首项为 0；检查角色、候选唯一性、同提示、组容量及正负例。 |
| `--resume` 被拒 | 先分清预训练状态、后训练状态和导出物。核对原始基座文件摘要、数据顺序、参数和后端，不要篡改签名。 |
| 设备运行库缺失或显存不够 | 核对 GPU 架构和驱动、CUDA 与 cuBLAS 动态库；先用微型配置确认设备路径，再测目标配置。主机通过不能证明设备可用。 |

### 交给另一位训练者时，请一并提供

```text
代码提交号、操作系统、构建方式、后端与显卡：
准备做哪种任务、使用哪个命令和配置：
原始基座来源、整文件 SHA-256、分词器及模板版本：
训练和验证数据身份、顺序、角色、监督区间：
最近完整状态、绝对步号或轮次、下一段允许追加多少：
评估基线、关注的指标、上限和停止条件：
已实际验证 / 尚未验证 / 新的输出位置：
```

用获准的私有渠道传递必要资料。**不要向公开仓库或 Issue 提交真实语料、权重、输入记录、完整路径、密钥或原始训练日志。** 本仓库发布框架、合成示例与测试，不分发正式权重。单卡合成验证不代表特定基座、业务效果、其他显卡或长时间运行已经验收。代码使用受 [PolyForm Noncommercial 1.0.0](LICENSE) 约束。
