# 预训练：配置、数据、显存预算、启动、验证与恢复

**返回总入口：[操作手册](TRAINING.md)** · [原生训练指南](Argo/NATIVE.md) · [Ubuntu 指南](UBUNTU.md) · [换卡与批量规划](Argo/AMPERE.md)

本章只用单卡预训练程序 `argo` 说明操作：把**已经分词**的语言模型词元流，用固定形状的因果解码器训练成完整状态，再交给导出器。它不训练分词器，也不负责后训练；后训练使用另一个程序 `argo_pt`，见[操作手册](TRAINING.md)。仓库不发布预训练权重、正式语料、分词器或预编译程序。下文全部是**合成示例**，用来核对命令、文件、保存和恢复；不代表任何模型质量或真实训练效果。

所有命令都在**同时能看到 `Argo/`、`PEM16/`、`Vela/` 的仓库根目录**执行。示例以 Ubuntu Bash 为主；Windows 使用**命令提示符 CMD**（不是 PowerShell）。Bash 的 `$PT` 在 CMD 中要写成 `%PT%`，并在同一个窗口先赋值；两端的路径分隔符也不同。

## 1. 程序、变量和产物

| 程序 | 用途 | 与本章的关系 |
|---|---|---|
| `argo` | 预训练、验证、保存、续训固定形状解码器 | 本章主角；原生 CLI 是 `argo plan`、`argo manifest`、`argo train` |
| `argo_pt` | 有角色和监督区间的后训练 | 数据、配置和状态格式与 `argo` 不同，见操作手册 |
| `argo_export` | 主机上的格式转换和导出 | 把完整预训练快照转成纯权重，供后训练或新的预训练初始化；不访问显卡 |
| `train` | 旧的字节模型演示 | 仅作可选入门，数据、配置和存档都与 `argo` 不通用 |

`argo` 的原生命令先定义一组**终端变量**。它们不是 Argo 的开关，只有 `--` 开头的才是参数；名字由你任选，下面是本教程的约定：

| 变量 | 谁提供、如何产生 | 用途 |
|---|---|---|
| `$PT` | 构建产物：本章例为 `Argo/build/linux/argo`；Windows 为 `Argo\build\argo.exe` | 执行程序 |
| `$CFG` | 你提供：复制 [compact.cfg](Argo/compact.cfg) 或自写配置；第一次保存后不要再改训练相关值 | `--config` |
| `$TRAIN` | 你提供：训练用的已分词词元分片；可以有多个，按顺序重复传入 | `--train` |
| `$DEV` | 你提供：留出的验证分片；启用验证或希望写入签名时提供 | `--dev` |
| `$MANIFEST` | 你一次性运行 `manifest` 产生的清单文件 | `--manifest` |
| `$BASE` | 你提供：**纯权重**文件（`argo.weights.v1`、步数和游标为 0），由 `argo_export export` 导出；测试可用导出器的 `make-old --kind weights` 生成初值 | `--init` |
| `$STATE` | 训练器保存的**完整状态** `step-<绝对步号>.argo`（保存时含权重、PEM 状态和残差） | `--resume` |
| `$OUT` | 你指定的**新目录名**，必须尚不存在 | `--out` |
| `$PERF` | 你指定的**新文件名**，必须尚不存在；父目录要存在 | `--perf` |

Bash 中先赋值，例如 `PT=Argo/build/linux/argo`；之后写 `"$PT"`，路径带空格也安全。CMD 中写 `set "PT=Argo\build\argo.exe"`（整条赋值用一对双引号，等号两边不要留空格），引用时写 `"%PT%"`。下文 Bash 命令假定变量已经在当前终端设置；CMD 变量替换规则见各节示例。

原生命令的选项和值必须分开写（例如 `--config "$CFG"`），不支持 `--config=...`；带空格的路径要放在双引号里。除了可重复的 `--train`、`--dev`，同一选项不能重复出现；未知选项、缺少值或拼写错误会直接报错。

## 2. 构建预训练程序

### Windows x64（CMD）

需要 Windows x64、Visual Studio 2022 或 Build Tools（勾选桌面 C++、Windows SDK，以及 CMake 工具组件中的 Ninja）、带 cuBLAS 的 CUDA Toolkit 12.6（或兼容版本）和匹配的 NVIDIA 驱动。GPU 需支持 BF16。默认构建包含 SM 80 和 SM 86 机器码，仓库实机验证在 SM 86；其他架构不在默认保证范围。

```bat
call Argo\build.cmd
```

- 上面只构建，不运行测试。要运行主机检查、tiny/compact 的设备检查和旧字节模型检查，使用 `call Argo\build.cmd test`；需要空闲、可用的显卡。
- `build.cmd` 会临时切到 `Argo` 目录并把产物放进 `Argo\build`，但你在教程中仍从仓库根目录运行随后的命令。
- CUDA Toolkit 不在脚本默认位置时，先在同一个 CMD 窗口设置 `set "WISH_CUDA=你的 CUDA Toolkit 根目录"`，然后重新构建。`WISH_CUDA` 是构建脚本和 `pt-local.cmd` 使用的环境变量，不是 Argo 参数。
- 运行时报找不到 CUDA 动态库时，把该 Toolkit 的 `bin` 与 `bin\x64` 加入当前 CMD 的 `PATH`，或临时用仓库里的 `pt-local.cmd` 为子进程设置路径。例如 `call pt-local.cmd Argo\build\argo.exe --help`。

### Ubuntu x86_64（Bash）

需要支持 C++17 的 g++、Ninja、CMake 3.24+、含开发头文件、cuBLAS 和运行库的 CUDA Toolkit，以及兼容的 NVIDIA 驱动。先确认 `nvcc --version` 可用，并让动态库可被加载。

```bash
export ARGO_CUDA_ARCHS=86        # 目标显卡的计算能力；同时支持 8.0 和 8.6 时可写 "80-real;86"
export ARGO_JOBS=2
bash Argo/build.sh cuda
```

- 产物默认在 `Argo/build/linux/argo`，即本章的 `$PT`；同一目录还会生成 `train` 等程序。`build.sh cuda` 只编译，不自动运行设备测试。
- `ARGO_CUDA_ARCHS` 省略时默认 86；如果设置了 `ARGO_BUILD_DIR` 指定别的目录，要同步修改 `$PT`。
- `bash Argo/build.sh host` 只运行不需要 CUDA 的主机回归，**不生成 `argo`**，也不是 CPU 版预训练器。
- 若运行时报动态库缺失，把 CUDA Toolkit 的 `lib64` 加入 `LD_LIBRARY_PATH` 后再运行。

### 确认程序可用

以下检查需要显卡；`--help` 和 `plan` 不申请显存，但程序启动仍要能找到 CUDA 运行库，实际训练、验证和 `--init`/`--resume` 会初始化并占用设备显存。

Ubuntu：

```bash
PT=Argo/build/linux/argo
"$PT" --help
ctest --test-dir Argo/build/linux -L "^gpu$" --output-on-failure --no-tests=error
python3 -B -X utf8 Argo/tests/integration.py Argo/build/linux/argo
```

Windows CMD：

```bat
set "PT=Argo\build\argo.exe"
"%PT%" --help
python -B -X utf8 Argo\tests\integration.py Argo\build\argo.exe
```

若 Windows 运行时找不到 CUDA 动态库，最后一条用 `call pt-local.cmd python -B -X utf8 Argo\tests\integration.py Argo\build\argo.exe`。

[integration.py](Argo/tests/integration.py) 只在临时目录里使用小型合成数据和临时配置，覆盖清单校验、中文路径、验证、性能日志、停止标记、同一平台 4 步与 2+2 快照逐字节一致、损坏和错序拒绝等。它需要真实 GPU 跑小模型，不是 CPU 测试；不要用 `python -O` 运行。

## 3. 准备微型合成示例

下面让 `runs/pre.cfg`、`runs/train.bin`、`runs/dev.bin` 和稍后生成的 `runs/a/step-2.argo` 与[操作手册](TRAINING.md)交接示例中的文件名一致，便于直接把成果交给导出和后续步骤。假定仓库根目录下还没有这些文件；如果已有同名文件，**不要覆盖**，换一个新的工作目录并相应替换下文的 `runs/`。

`runs/pre.cfg` 是 [compact.cfg](Argo/compact.cfg) 的原样副本：3 层、宽度 192、词表 512、`batch=1`、`seq=33`、`accum=2`、`steps=5`、`warmup=1`、`seed=37`。每步更新需要 `1 × 33 × 2 = 66` 个预测目标；配置的 `steps=5` 是总共最多 5 步，所以后面演示的 2+2 不会超过上限。

任选一组。使用 [合成数据生成器](Argo/guide_data.py) 复制配置并写入两份小端 `uint16` 分片。不需要 CUDA。输出同名时会拒绝覆盖，请使用新目录。

Ubuntu Bash：

```bash
python3 -B -X utf8 Argo/guide_data.py pretraining runs
```

Windows CMD：

```bat
python -B -X utf8 Argo/guide_data.py pretraining runs
```

成功时两个分片都显示 `1024 synthetic tokens`。`train.bin` 与 `dev.bin` 各有 1,024 个词元、2,048 字节，无文件头，ID 是 0–511 的合成序列。训练与验证使用不同的算术模式，只用来核对程序行为。

- `argo` 只接受已经分词的小端无符号 16 位词元流，程序不会替你读 `.txt`。每个 ID 必须小于配置的 `vocab`；分片不能为空，字节数必须为偶数。
- 一个 1,024 词元的单分片有 `1024 - 1 = 1023` 个预测目标。每次更新需要 66 个目标，4 步共 264 个目标，所以本例的 1,024 词元足够。
- 验证分片同样有 1,023 个目标；每次评估批需要 `batch × seq = 33` 个目标，所以 `--eval-batches 2` 可以执行，评估不会推进训练游标。

然后在 Ubuntu 终端设置本章变量：

```bash
PT=Argo/build/linux/argo
CFG=runs/pre.cfg
TRAIN=runs/train.bin
DEV=runs/dev.bin
MANIFEST=runs/data.txt
```

Windows CMD：

```bat
set "PT=Argo\build\argo.exe"
set "CFG=runs\pre.cfg"
set "TRAIN=runs\train.bin"
set "DEV=runs\dev.bin"
set "MANIFEST=runs\data.txt"
```

换窗口或新开终端后要重新设置这些变量。

## 4. 先规划，再生成并保存清单

Bash：

```bash
"$PT" plan --config "$CFG"
"$PT" manifest --config "$CFG" --train "$TRAIN" --dev "$DEV" > "$MANIFEST"
```

CMD：

```bat
"%PT%" plan --config "%CFG%"
"%PT%" manifest --config "%CFG%" --train "%TRAIN%" --dev "%DEV%" > "%MANIFEST%"
```

### 读懂 `plan` 和预算

- `plan` 只读取配置、检查形状与上限并计算静态布局，**不分配显存、不开始训练**。它仍需要能找到 CUDA 运行库。成功时先打印配置签名，然后给出 `parameters`、`slots`、`instructions`、`arena_bytes`、`arena_mib`；`layout ...` 行给出规划总量、峰值存活字节、峰值所在指令步骤、预算和余量；之后是 `largest_live` 和逐项存储表（名称、字节、对齐、首次/末次使用步骤、偏移、结束地址、复用来源）。
- `budget` 是配置里的十进制字节数，只限制**训练内存池**（arena）；不写或写 `0` 表示不设上限。它不包含 CUDA 上下文、驱动、cuBLAS 工作区和其他进程。规划通过不代表实际一定分配成功，训练前应给整卡显存留出余量。[四批配置](Argo/nik120m-b4.cfg)和[换卡与批量](Argo/AMPERE.md)给出了不同显存下的规划示例；不要只照抄体积数字，要在自己的卡上先 `plan`。
- 实际需求超过预算时，`plan` 以非零状态退出，并报告 `Layout exceeds budget`、所需字节、预算、差值以及峰值时最大的活对象。此时应调小形状、`batch`、`keep` 或 `chunk`，或者把 `budget` 改为你的卡确实能容纳的值；不要靠删除检查绕过。
- 预算和配置签名：配置签名用于恢复核对，**不包含 `budget`**；只调整 `budget` 不会使旧完整状态失配。但修改模型、重算、优化器、种子和调度字段（包括 `batch`、`seq`、`chunk`、`keep`、`accum`、`steps`、`warmup`、`lr`）会改变签名。改预算后仍要重新 `plan`。
- 运行输出的 `peak_bytes`/`peak_mib` 是进程规划并申请的训练内存池大小，不是整卡显存峰值；`plan` 不检测整卡实际余量。

### 读懂并使用清单

`manifest` 只打印清单到标准输出；上面的 `>` 把它写入文件。清单首行是 `argo-data-v1 vocab=512`，随后先列 `train`，再列 `dev`，每行是集合名、从 0 开始的分片序号、原始字节数和小写 SHA-256；**不含路径**：

```text
argo-data-v1 vocab=512
train 0 2048 填入该文件真实摘要
dev 0 2048 填入该文件真实摘要
```

- 用同一个清单训练时，`--train`/`--dev` 的**数量、顺序、每个分片内容**都必须与生成清单时一致，否则报清单不匹配、截断或多余条目；修改了数据却重新生成清单来掩盖变化是错误做法。
- 清单只用于核对；训练器在没有 `--manifest` 时仍会检查分片边界、词元范围和长度，并把内容指纹写入快照签名。建议保留原始清单，跨机器传输时用它核对相同文件。
- 清单接受可选的 UTF-8 BOM 和 LF 或 CRLF 行尾。`>` 会覆盖已有文件，所以不要把基线清单写到已有文件名上；先确认目标名是新文件。
- 清单中包含 `dev` 条目时，训练命令必须同时传入相同的 `--dev` 列表；没有验证分片就在生成和训练时都省略 `--dev`。

## 5. 从零训练两步：验证、日志和保存

这条命令没有 `--init` 或 `--resume`，所以用配置的 `seed=37` 随机初始化，优化器状态为空；`runs/a` 必须是新目录。

Bash：

```bash
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --eval-every 2 --eval-batches 2 \
  --updates 2 --out runs/a --save-every 2 --perf runs/a-steps.jsonl
```

CMD（写成一行以避免续行符错误；引用时用 `%变量名%`）：

```bat
"%PT%" train --config "%CFG%" --train "%TRAIN%" --dev "%DEV%" --manifest "%MANIFEST%" --eval-every 2 --eval-batches 2 --updates 2 --out runs\a --save-every 2 --perf runs\a-steps.jsonl
```

成功的一次应该有：

- 标准输出依次出现第 1、2 步的 `step` 事件，随后是 `save`、`eval` 事件和最后一行 `summary`。
- `runs/a/step-2.argo`：完整训练状态。保存日志里的路径按你传入的 `--out` 前缀显示。
- `runs/a-steps.jsonl`：只有第 1、2 步的 `perf` 记录。
- `summary` 中 `reason` 为 `updates`、`start_step` 为 0、`step` 为 2、`updates` 为 2、`tokens` 为 132、`evaluations` 为 1。`tokens` 是本段的预测目标数：`2 × 66`；不是累计所有运行的步数。

### 事件、指标和日志

- **`step` 行**（标准输出，每更新一次一行）：`step` 是绝对步号；`loss`、`norm`、`lr`、`scale`（全局梯度裁剪倍率）对应本次更新；`tokens` 是本次更新的目标数 `batch × seq × accum`；`timed` 表示是否计入吞吐统计；`elapsed_ms` 是读取词元加前反向和更新的时间。`peak_bytes`/`peak_mib` 是训练内存池大小，不是整卡采样峰值。
- **`eval` 行**：按绝对步号在 `step` 能被 `--eval-every` 整除时触发；每次从验证集起点取最多 `--eval-batches` 个完整批，`loss` 是这些批的平均损失（平均负对数似然），不推进训练游标。`batches` 是实际批数，`requested_batches` 是请求批数，`exhausted` 表示验证集不足；验证集不足时可能少于请求批数甚至 0 批。必须同时给出正数 `--eval-every` 和 `--eval-batches`，且要有 `--dev`；两者都省略即关闭验证。验证不选最佳模型，也不早停。
- **`save` 行**：文件名固定为 `step-<绝对步号>.argo`。`--out` 目录必须尚不存在；`--save-every N` 要求有 `--out`，在绝对步号为 N 的倍数时保存；正常结束、达到 `--updates`、触发 `--stop-file`、达到 `cfg.steps` 或数据 `exhausted` 时，若最后一步还没保存，会补存最终状态。不传 `--out` 就完全不写快照。
- **`--perf`**：每次更新写一行 `event=perf`，含 `step`、`timed`、`tokens`、`elapsed_ms`、`rate_tokens_per_s`、`forwards`、`backwards`、`peak_bytes`。文件以独占方式新建，必须不存在，父目录必须存在；它不会和标准输出混在一起。计时不包括初始化、评估和保存。`--warmup-steps N` 只把**本次调用**前 N 步排除在吞吐统计外，不改变学习率预热。
- **`summary`** 是最后一行、整段运行的汇总：`reason` 为 `updates`（达到 `--updates`）、`target`（达到配置总步数 `steps`）、`stop`（停止标记）、`exhausted`（剩余目标不足一次更新）；`start_step`/`step` 是本次开始和结束的绝对步号；`updates`、`tokens`、`timed_tokens`、`evaluations` 都只统计本次调用；`stopped`、`exhausted` 为布尔值；`remaining_targets` 是训练游标之后剩余的目标数。

注意区分：配置里的 `steps` 是**总步数上限和学习率日程长度**；命令行的 `--updates` 是**本次最多追加多少次更新**，不会扩展 `steps`。没有 `--updates` 时会跑到总步数上限、遇到停止标记或数据耗尽为止。

## 6. 续训、安全停机与分段保存

### 从完整状态继续

第二段更换新的输出目录 `runs/b` 和新的性能文件名，其余配置、数据顺序、清单和验证列表保持原样；用 `--resume` 读取上一段保存的完整状态：

```bash
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --eval-every 2 --eval-batches 2 \
  --resume runs/a/step-2.argo --updates 2 --out runs/b \
  --save-every 2 --perf runs/b-steps.jsonl
```

```bat
"%PT%" train --config "%CFG%" --train "%TRAIN%" --dev "%DEV%" --manifest "%MANIFEST%" --eval-every 2 --eval-batches 2 --resume runs\a\step-2.argo --updates 2 --out runs\b --save-every 2 --perf runs\b-steps.jsonl
```

这时 `summary` 应为 `start_step=2`、`step=4`、`updates=2`、`reason=updates`，并保存 `runs/b/step-4.argo`。恢复时即使关闭验证（省略 `--eval-every`/`--eval-batches`），也**仍要传入原来的 `--dev` 列表**：它参与快照签名。`--resume` 不能和 `--init` 同时使用，也不能把纯权重文件当作完整状态。

同机同构建下还可以核对这一步没有“重头开始”：用全新目录独立跑到 4 步，再比较两份最终快照的字节。

```bash
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --updates 4 --out runs/c --save-every 2 --perf runs/c-steps.jsonl
cmp runs/b/step-4.argo runs/c/step-4.argo && echo "same bytes"
```

```bat
"%PT%" train --config "%CFG%" --train "%TRAIN%" --dev "%DEV%" --manifest "%MANIFEST%" --updates 4 --out runs\c --save-every 2 --perf runs\c-steps.jsonl
fc /b runs\b\step-4.argo runs\c\step-4.argo
```

在同一构建、同一后端和同一设备上应显示相同字节（`FC: no differences encountered`）；这是随附集成测试检查的同平台性质，不保证跨操作系统、显卡、驱动或工具链逐字节一致。

### 停止标记与边界保存

`--stop-file` 接收一个路径；程序只在**每次更新开始前**检查它是否存在。发现后不删除标记，结束本次调用，并在有 `--out` 时保存最后一个未保存的完整状态。它不会在更新中途打断，但强杀或按 Ctrl+C 不能保证存档。

下面的合成示例先放好标记，演示确定性的边界停止。Ubuntu：

```bash
echo stop > runs/stop-a.request
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --out runs/stopped --stop-file runs/stop-a.request
```

CMD：

```bat
echo stop> runs\stop-a.request
"%PT%" train --config "%CFG%" --train "%TRAIN%" --dev "%DEV%" --manifest "%MANIFEST%" --out runs\stopped --stop-file runs\stop-a.request
```

启动前标记已经存在，所以不执行更新，`summary` 的 `stopped=true`、`reason=stop`、`step=0`，并保存 `runs/stopped/step-0.argo`；标记文件仍保留。现在用新的输出目录，从保存的状态重新开始（这里不传 `--stop-file`，也不复用标记路径）：

```bash
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --resume runs/stopped/step-0.argo \
  --updates 2 --out runs/stopped-next --save-every 2
```

实际长训练中，先启动训练，再在另一个终端创建停止标记（`echo stop > 新标记路径`，CMD 用 `echo stop> 新标记路径`）；程序完成手头这次更新后，在下一次更新前退出，`summary.stopped` 为 `true`。看到 `summary` 后再关机或移动文件。下一次运行使用新的 `--out`、新的 `--perf`（若用）和新的标记路径，或删掉旧标记后再启动；不要把旧标记带到下一段，否则新进程可能立即停在第 0 步或当前步。

`--updates` 本身也能按步数精确分段：到达指定更新数后正常保存并退出。`--save-every` 提供周期快照；不要假设被强杀时已经保存，只有完整写完的快照才能恢复。恢复时选最后一个完整保存的 `step-N.argo`；若想保留更早的检查点，用程序实际生成的文件名。

## 7. 纯权重初始化、预算调整与迁移

| 场景 | 初始化参数 | 读取的文件 | 步数、优化器 | 关键要求 |
|---|---|---|---|---|
| 从零训练 | 都不传 | 无 | 从 0 开始，优化器为空 | 配置合法、预算通过 |
| 新调度/新任务初始化 | `--init "$BASE"` | 纯权重 `argo.weights.v1`，`step=0`、`cursor=0` | 重新从 0 开始，优化器为空 | 权重块名称、顺序、大小与当前配置一致 |
| 同一训练续训 | `--resume "$STATE"` | 完整状态 | 从保存的绝对步号和游标继续，恢复 PEM 和残差 | 配置值、训练与验证分片列表及内容完全一致 |

`$BASE` 是用户提供的纯权重，不是 `argo train` 直接写出的 `.argo` 完整状态。先把完整预训练快照用 `argo_export export` 导出为纯权重（命令和 JSON 字段核对见[操作手册](TRAINING.md)的交接一节），再用 `--init` 开始一轮新的训练。`--init` 不延续旧进度，只导入有序 BF16 权重：旧的优化器状态、绝对步号和学习率进度都丢弃。

如果你想把同一份权重用于**不同的批量、序列长度、累积次数或学习率日程**，复制配置文件（例如 `runs/pre2.cfg`），保留模型结构字段一致：`vocab`、`layers`、`width`、`heads`、`kv_heads`、`ffn` 决定权重张量的名称与形状；即使权重形状偶然能匹配，也不能据此认定架构或注意力分组兼容。调度和显存相关字段可在新配置里调整，但要重新 `plan`。下面假设你已按主手册导出 `runs/base.weights`，并另存了结构相同的 `runs/pre2.cfg`：

```bash
"$PT" plan --config runs/pre2.cfg
"$PT" train --config runs/pre2.cfg --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --init runs/base.weights \
  --updates 2 --out runs/new --perf runs/new-steps.jsonl
```

这里的 `runs/base.weights` 是 `$BASE` 的一个具体名字，必须由导出器生成且尚未被别的输出占用；上例假设清单仍对应 `runs/train.bin` 和 `runs/dev.bin`，且新配置没有改变 `vocab`。`--init` 不检查分词器或 ID 语义是否匹配，权重格式通过不代表你的词表和训练数据正确，这一层必须由你核对。

### 迁移到另一台机器或另一系统

1. 保留原目录作为备份。把**原始配置值、有序训练分片、验证分片、完整状态和清单**一起复制到目标机器；不要改写分片、重排列表或把清单重新生成来掩盖差异。
2. 在目标机器重新构建 `argo`，先运行 `plan`。快照和清单都不记录绝对路径；只要配置解析后的值、分片列表顺序和字节内容相同，文件可以换目录。
3. 用 `--updates 0` 做加载核验：不传 `--out` 和 `--perf`，不写文件，但仍会初始化 GPU 内存。Ubuntu 例子：

```bash
"$PT" train --config "$CFG" --train "$TRAIN" --dev "$DEV" \
  --manifest "$MANIFEST" --resume runs/a/step-2.argo --updates 0
```

CMD 把变量换成 `%PT%`、`%CFG%` 等并把路径改回反斜杠。加载通过时 `summary` 的 `start_step` 和 `step` 都是 2、`updates` 为 0；`reason` 通常是 `updates`，若快照已经达到 `cfg.steps` 则是 `target`。加载会校验文件头、版本、块名称与顺序、长度、文件总大小、SHA-256、签名、`step ≤ steps`、`cursor = step × (batch × seq × accum)` 以及游标不超过训练目标数；校验失败会直接退出。校验通过后再选一个**新的** `--out` 短跑几步，核对损失和游标是否接上。
4. `--resume` 允许改的配置值只有 `budget`（它不在签名中）；模型形状、批量、序列、累积、重算、学习率、种子、步数、预热和验证分片列表等任一变化都会让签名失配。要改变这些值，先导出纯权重，再按上文的 `--init` 开始新运行；要增加或替换数据也同样不能直接续接旧完整状态。
5. 不要把本机实跑结果当作跨机器保证：同一平台、同一构建下已有 4 步与 2+2 的逐字节一致性测试；不同操作系统、显卡、驱动、工具链或并行环境之间，加载成功也不保证训练轨迹逐字节相同。迁移后先验证和短跑，保留原快照。

## 8. 换成自己的语料和配置

### 1. 先分词，再生成分片

- `argo` 不包含分词器训练，也不读纯文本。用你自己的分词器把训练文本转为词元 ID；确定词表大小和 ID 规则后，后续验证、后训练都必须沿用同一映射。把 ID 以小端 `uint16` 紧凑写入文件（每个词元 2 字节），不加任何头。
- 配置里的 `vocab` 必须大于最大 ID，并且是 8 的倍数（8 到 65,536）；每个分片不能为空，字节数必须是偶数，每个 ID 都要小于 `vocab`。奇数字节数、空文件或越界 ID 会在加载时被拒绝。
- 训练和验证应是分开的词元流。训练流可以切成多个有序分片供 `--train` 重复传入，**相邻分片的最后一个词元和下一个分片的第一个词元必须相等**，交点只算一次；否则加载报边界错误。例如整条流的词元列表为 `t[0] … t[409]`，可以在 `a=97` 处切成 `t[0..97]` 和 `t[97..409]` 两个文件，再按此顺序传入 `--train 第一片 --train 第二片`。总预测目标数是各片词元数之和减去分片数。
- 训练期间保持分片只读、不可变。Windows 以只读方式映射，Linux 使用共享锁；不要依赖锁阻止其他程序改写数据。每个集合的 `--train` 或 `--dev` 可以重复出现，顺序就是逻辑顺序；训练集和验证集各自维护列表。

### 2. 写自己的配置并先规划

从 [compact.cfg](Argo/compact.cfg) 或 [tiny.cfg](Argo/tiny.cfg) 复制一份，改成自己的值；保存为**不带 BOM 的 UTF-8（或纯 ASCII）**。配置每行是 `key=value`，`#` 之后是注释；未知键、重复键、非法值和不支持的形状都会拒绝。用 Windows 记事本等工具时注意不要留下 UTF-8 BOM，否则第一行可能被当成未知键（程序会报错指出键名，但不会替你猜测意图）。

| 键 | 含义和主要限制 |
|---|---|
| `vocab` | 词表大小：8–65,536 且为 8 的倍数；词元 ID 必须小于它 |
| `layers` | 层数 1–1,024 |
| `width`、`heads`、`kv_heads` | `width = heads × 64`；`heads` 1–12；`kv_heads` 是 `heads` 的正因数 |
| `ffn` | 前馈宽度，8 的正倍数，另受内部溢出检查限制 |
| `seq` | 序列长度，当前上限 8,192 |
| `batch`、`accum` | 批量和梯度累积次数；每步目标数为 `batch × seq × accum`；批量还受网格、索引上限和显存预算约束，交给 `plan` 检查 |
| `chunk` | 词表投影每次处理的行数，1 到 `batch × seq` |
| `keep`、`full` | 反向重算保留的层数 0 到 `layers`；`full=1` 要 `keep=layers`，省略 `keep` 时自动补齐 |
| `steps`、`warmup` | 总步数 ≥1；学习率预热步数不超过 `steps`；日程按绝对步号到 `steps` 结束 |
| `lr`、`decay`、`beta`、`rho`、`opt_eps`、`clip`、`eps`、`theta`、`seed` | 学习率、衰减、优化器、裁剪、归一化和位置/初始化设置；有默认值，详见[原生训练指南](Argo/NATIVE.md) |
| `budget` | 训练内存池字节上限；省略或 0 为不限；不包含 CUDA 上下文和库开销 |

默认值包括 `lr=1e-4`、`decay=0.01`、`clip=1`、`beta=0.5`、`rho=0.98`、`opt_eps=1e-9`、`seed=2026`、`eps=1e-6`、`theta=10000`。学习率先线性预热到峰值，再余弦衰减到峰值的 10%；`warmup` 等于 `steps` 时没有衰减段。`steps` 是日程总长度，改它会使旧完整状态失配。

按目标词元数估算步数：每次更新消耗 `batch × seq × accum` 个预测目标。若训练流的有效目标总数为 `T`，完整更新数最多是 `floor(T / 每次目标数)`；要跑的 `cfg.steps` 不应超过它，否则末尾会以 `exhausted` 停止。训练流不够时不要事后追加数据再想恢复旧状态：快照签名绑定了分片列表；应提前准备足够数据，或导出纯权重后用新配置 `--init` 开始新训练。先用 `Argo/tiny.cfg` 或 `Argo/compact.cfg` 这类小形状做流程验证，再放大。

### 3. 生成清单并启动

为你的新分片列表生成一份新清单（文件名也不要复用旧基线）：

```bash
"$PT" manifest --config "$CFG" --train "$TRAIN" --dev "$DEV" > runs/data-mine.txt
```

如果用了多个分片，就把对应的 `--train`/`--dev` 按顺序重复，并在 `manifest`、`train` 里使用完全相同的列表。然后先 `plan`，再启动一次有限步数的试验。下面是 Bash 模板；`$PT`、`$CFG`、`$TRAIN`、`$DEV`、`$MANIFEST` 等是**你提供或生成的路径/编号**，`--train "$TRAIN2"` 只在有第二个训练分片时保留，其他可选参数同理：

```bash
"$PT" train --config "$CFG" \
  --train "$TRAIN" --train "$TRAIN2" --dev "$DEV" \
  --manifest "$MANIFEST" --eval-every "$EVAL_EVERY" --eval-batches "$EVAL_BATCHES" \
  --updates "$UPDATES" --out "$OUT" --save-every "$SAVE_EVERY" \
  --perf "$PERF"
```

续训模板只改来源：把 `--updates`/`--out`/`--perf` 换成新值，使用 `--resume "$STATE"`，并保留原有配置、训练分片、验证分片和清单：

```bash
"$PT" train --config "$CFG" \
  --train "$TRAIN" --dev "$DEV" --manifest "$MANIFEST" \
  --resume "$STATE" --updates "$UPDATES" \
  --out "$OUT" --perf "$PERF"
```

新调度或新数据的初始化模板使用 `--init "$BASE"`，其中 `$BASE` 是导出器产出的纯权重，不能是旧的完整 `.argo` 文件；配置若改变模型结构字段，必须先确认与新权重兼容并重新 `plan`：

```bash
"$PT" train --config "$CFG" \
  --train "$TRAIN" --dev "$DEV" --manifest "$MANIFEST" \
  --init "$BASE" --updates "$UPDATES" \
  --out "$OUT" --perf "$PERF"
```

这些模板中的 `$EVAL_EVERY`、`$EVAL_BATCHES` 是正整数，二者要么都写、要么都省略；`$SAVE_EVERY` 也是正整数且需要 `--out`，不需要周期保存就省略 `--save-every`；`$UPDATES` 可省略以跑到日程末尾；`--stop-file "$STOP_FILE"` 可选。Windows CMD 中把 `$PT` 等换成 `%PT%` 等，路径用反斜杠并保留双引号；前文的完整 CMD 示例可直接照搬。

### 4. 评估和检查真实任务

先用一组留出的验证分片和少量 `--eval-batches` 检查损失趋势，再决定是否扩大训练；`eval` 只在指定绝对步号触发，固定从验证集开头取批，适合前后比较。训练损失降低不等于泛化变好；这份教程只提供流程和日志，不提供某个任务的超参数、数据规模或收敛保证。保存前检查 `summary` 的 `reason`、绝对步号、剩余目标和文件是否落在新的 `--out` 下；不要把 `--perf` 文件或导出的纯权重当成可续训状态。

## 9. 交给 `argo_export`

完成一个完整快照（例如第 5 节的 `runs/a/step-2.argo`，或第 6 节任一完整 `step-N.argo`）后，先按[操作手册](TRAINING.md)第 1 节准备主机版 `argo_export`（不访问显卡），再用它把完整状态导出为后训练可读的纯 BF16 权重。完整命令、参数和 JSON 核对见[操作手册](TRAINING.md)的导出交接一节；本节合成示例使用的 `runs/pre.cfg`、`runs/train.bin`、`runs/dev.bin`、`runs/a/step-2.argo` 与那里的例子一致，可按原样继续。

- 导出完整状态时必须给出**原配置、原调用的有序训练分片列表和（如果原运行带验证）验证分片列表**；导出器重新核对签名、游标和数据，不重新训练。原来的运行用了 `--dev`，导出时不能省略它；原来没有验证分片就省略 `--dev`。清单 `--manifest` 不是导出器参数，保留它用于记录和核对即可。
- 输出是 `argo.weights.v1`、步数 0、游标 0，只含有序 BF16 权重；旧的 PEM 和残差会被丢弃，源文件不被修改。两个输出文件路径都必须不存在，且都要提供；导出在主机内存中展开权重（完整状态来源还包含优化器块）并写两份文件，大模型前先估算内存和磁盘。
- 导出后可向 `argo train --init` 提供纯权重，或按操作手册把它作为后训练基座。后训练继续训练或评分时需要的整文件 SHA-256、`identity` 检查与配置语义要求，请以操作手册为准；不要把导出物误当作 `--resume` 的完整状态。

## 10. 可选字节演示及其与 `argo` 的区别

只想在显卡上先体验“喂一段中文文本、看它续写”，可以使用旧的字节模型演示入口：[Argo 的字节演示说明](Argo/README.md)。Windows 上双击 [demo.cmd](Argo/demo.cmd)（先训练随附的 [story.txt](Argo/data/story.txt)，再生成），或把 UTF-8 的 `.txt` 拖到 [train_text.cmd](Argo/train_text.cmd) 上；Ubuntu 构建后可运行 `Argo/build/linux/train`，终端参数见该说明。它只用于尝鲜，不是本章的预训练入口。

| 对比项 | 本章的 `argo` | 字节演示 `train` |
|---|---|---|
| 输入 | 你已分词的小端 `uint16` 分片；训练/验证可多片，带清单核对 | 一个 UTF-8 文本文件；按 UTF-8 字节学习和生成 |
| 配置 | `.cfg` 固定形状、优化器、调度和预算；先 `plan` | `--model tiny/small/120m` 等预设和命令行参数；无 `.cfg`/`plan`/`manifest` |
| 训练方式 | 单卡固定形状因果解码器，连续词元流，下一步目标右移 | 旧的字节模型，独立前后向与上下文，PEM-16 或 AdamW 对照 |
| 进度与恢复 | `cfg.steps` 是总日程；`--updates` 是本次追加数；`--resume` 读完整 `step-N.argo` | `--steps` 是本次步数，`--resume` 表示再训练多少步；要求同一文本字节 |
| 保存 | `--out` 新目录中的 `step-N.argo` 完整状态，`--save-every` 周期保存 | `--save` 指定的 `.ckpt` 文件，`--every` 周期另存带步号后缀的文件 |
| 互通 | `argo_export` 导出纯权重，供后训练或新任务 | 与 `argo`、`argo_pt` 的数据、配置和存档都不通用，不能作为本章后训练基座 |

不要把 `.txt` 直接传给 `argo train --train`，也不要把 `.argo` 交给字节模型的 `--load`/`--resume` 或 `argo_pt --resume`。两套程序的参数名也不同（例如 `argo` 没有字节演示的 `--data`、`--model`、`--save`、`--steps`）。

## 11. 复测、常见错误与边界

复测入口见第 2 节的 `ctest` 和 [integration.py](Argo/tests/integration.py)；第 3–6 节的命令本身就是合成流程的手动复跑。所有测试都要在已构建程序的对应平台上运行，不要用 `-O`/`PYTHONOPTIMIZE` 关闭 Python 断言。随附测试验证的是本仓库原生程序在同一构建、同一平台的行为，不代表任何真实任务效果。

| 症状 | 先检查什么 |
|---|---|
| 报输出目录已存在，或 `performance record`/`perf` 已存在 | `--out` 目录、`--perf` 文件必须是新名字；不要删除旧实验来掩盖报错，换新目录/新文件名。 |
| 报 `data manifest mismatch`、`truncated` 或 `contains extra entries` | 清单与本次 `--train`/`--dev` 的顺序、数量或字节不一致；恢复了旧清单或漏传/多传了 `dev`/分片；确认用的是同一次训练的清单。 |
| `boundary token mismatch between shards` | 相邻分片没有恰好共享相同的交界词元；按训练流顺序重切分片，或不要直接拼接无关文件。 |
| `token out of vocabulary`、`odd byte length`、`data shard is empty` | 分片不是小端 `uint16`、有空文件或奇数字节，或者 ID 超出 `vocab`；回头检查分词和写入方式。 |
| 报签名不符、`signature` 等错误 | 恢复时配置值、批量/序列/累积/词表、步数/预热/学习率/种子、验证分片列表或训练分片内容/顺序发生了变化；保持原始值。只调整 `budget` 不需要重新导出，其余变化改为导出纯权重后用 `--init` 开始新训练。 |
| `--init` 报签名或读取错误，`--resume` 不接受纯权重 | `--init` 只收 `argo.weights.v1`、零进度的纯权重；`--resume` 只收同一配置和数据的完整状态；两者互斥，不能互换。 |
| `Layout exceeds budget` | 预算小于规划布局；调大 `budget`（确认整卡有足够余量）或调小形状/批量/`keep`/`chunk` 后重新 `plan`。改形状后不能用旧完整状态续训。 |
| 配置报未知键、坏键或重复键 | 检查是否有错字、重复行或 UTF-8 BOM；配置值必须是 `key=value`，模型形状和取值遵守第 8 节约束。`plan` 会指出具体键。 |
| 运行时找不到 CUDA DLL/共享库 | 把 Toolkit 的 `bin`（Windows）或 `lib64`（Linux）加入运行时搜索路径；`plan` 也要加载运行库；先用 `--help` 排除程序或路径问题。 |
| 训练中途非有限损失/梯度、损坏快照或数据错误 | 保留失败目录和旧的好快照；核对程序、配置、分片和路径身份后，从上一个完整步用新目录重跑。不要把残缺文件或报错目录当作检查点继续覆盖。 |

**边界和限制**：

- 预训练器是单卡、固定形状、手写前反向的 C++17/CUDA 程序，不支持动态图、多卡合并显存、PyTorch 检查点直接导入或导出；需要这些时请使用相应工具，不要把其他格式改后缀。
- 本章不提供分词器、真实数据、训练效果、最佳超参数或收敛保证；合成数值和流程结果只能说明命令能运行、文件能读写与恢复。
- `plan` 只计算训练内存池，不包含 CUDA 上下文、库和桌面占用；训练输出里的 `peak_bytes`/`peak_mib` 不是整卡峰值。`budget` 通过也不保证实际分配成功。
- 完整状态、纯权重和导出物的用途不同；恢复成功只说明原生格式和绑定通过，不说明分词器、词表 ID 或模型语义与你的任务一致。本仓库不分发预训练权重、正式语料或预编译程序；使用和再分发请遵循 [许可](LICENSE)。

**返回总入口：[操作手册](TRAINING.md)**
