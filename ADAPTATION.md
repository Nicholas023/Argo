返回总入口：[操作手册](TRAINING.md)。

# 后训练：冻结、LoRA、NF4 QLoRA 与软蒸馏

本页所有命令都从仓库根目录执行（就是能看到 `Argo/` 子目录的目录），不要先 `cd Argo`。示例使用微型合成模型 [Argo/pt-micro.cfg](Argo/pt-micro.cfg) 与合成数据，只用来验证流程；第一次接触后训练请先跑通，再换成自己的配置、语料和权重。原生后训练入口有两个后端：主机版 `argo_pt_cpu` 和 CUDA 版 `argo_pt`（构建与设备要求见总入口）；本页以可以离线运行的主机 CPU 版为主。

| 想做的事 | 主要参数 | 合成验收用例 |
|---|---|---|
| 只更新选中的参数 | `--trainable` | PT09 |
| BF16 低秩适配器 | `--lora bf16:R:α:目标` | PT10、PT11 |
| 四位基座 + 低秩适配器 | `--nf4` 搭配 `--lora nf4:R:α:目标` | PT10、PT11 |
| 同词表全分布软蒸馏 | `--kd T:λ --cache CACHE --teacher-sha H` | PT12 |

## 0. 先构建、设置变量并自检

Ubuntu（bash；已有 g++、Ninja 与 Python 3.10+）：

```sh
ninja -f pt-linux.ninja -j1
```

Windows（CMD；在仓库根目录，已有 VS 2022 C++ 构建工具和 Python）：

```bat
call pt-host.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
```

`build/pt-linux`（Ubuntu）和 `build\pt-win-host`（Windows）是主机版输出目录。`call pt-host.cmd verify` 成功后再执行后面的 `set`；完整构建说明、CUDA 版构建和运行库设置见 [操作手册](TRAINING.md)。

先用微型合成套件检查安装（不访问网络，也不读取你的数据；不带 `--cuda` 时是 CPU 主机后端）：

Ubuntu：

```sh
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT09
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT10
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT11
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT12
```

Windows：

```bat
python -B -X utf8 Argo/tests/pt_suite.py --case PT09
python -B -X utf8 Argo/tests/pt_suite.py --case PT10
python -B -X utf8 Argo/tests/pt_suite.py --case PT11
python -B -X utf8 Argo/tests/pt_suite.py --case PT12
```

- 不带 `--cuda` 时运行合成数据的 CPU 主机测试：PT09 冻结；PT10/PT11 低秩适配器与 NF4（同一脚本覆盖两种基座精度）；PT12 软蒸馏。对应脚本是 [pt_freeze.py](Argo/tests/pt_freeze.py)、[pt_adapter.py](Argo/tests/pt_adapter.py)、[pt_kd.py](Argo/tests/pt_kd.py)，总调度见 [pt_suite.py](Argo/tests/pt_suite.py)。通过只说明这台机器上的格式、命令和数值回归可用，不能代替用你自己的数据做的评估。
- 必须保留 `-B -X utf8`，不要加 `-O`（会关闭断言）。测试会在 `build/` 下建立自己的运行目录和合成文件；这里是命令自检，不是你项目的输入。
- **CPU 限制**：`argo_pt_cpu` 是微型配置的参考后端。它会拒绝 `batch × seq > 1024`、`vocab > 4096`、`layers > 4`、`width > 256`、`ffn > 1024` 或 `accum > 64` 的配置；超出时改用 CUDA 后端，不要误以为 CPU 在大模型上可用。微型样例 [Argo/pt-micro.cfg](Argo/pt-micro.cfg) 在限制之内。
- **CUDA 选择**：按总入口准备好 CUDA 版 `argo_pt` 和 CUDA 运行环境后，可在同样的测试命令后加 `--cuda`，例如 `python3 -B -X utf8 Argo/tests/pt_suite.py --cuda --case PT10`。`--cuda` 不会回退到 CPU；CPU（`cpu-f64-v1`）和 CUDA（`cuda-bf16-v1`）的数值、容差和状态签名不同，不能相互恢复，也不要逐字节比较。第 1–6 节的原生子命令和选项模板同样适用于 CUDA 版；把 `$PT` 换成 CUDA 可执行文件后，先按目标模型形状验证内存、数值和恢复，不保证任意模型都能装下，转换、反量化和合并仍由主机版 `argo_export` 完成。

## 1. 变量约定与起始权重

下面约定 Bash 变量，后续命令直接复用。Bash 区分大小写；Windows CMD 用 `set "名字=值"` 设置，用 `%名字%` 展开。所有训练输出、适配器、合并结果、转换结果和缓存都必须是**尚不存在的新路径**，并且父目录已存在；每次换新名字，保留旧文件。

| 变量 | 含义 | 谁提供 / 怎么来 |
|---|---|---|
| `PT` | 主机原生训练/评分程序 | 主机版构建产物：Ubuntu `build/pt-linux/argo_pt_cpu`；Windows `build\pt-win-host\argo_pt_cpu.exe` |
| `E` | 主机转换与合并工具 | 主机版构建产物：Ubuntu `build/pt-linux/argo_export`；Windows `build\pt-win-host\argo_export.exe` |
| `CFG` | 模型、优化器和数据形状配置 | **你提供**；先复制 [Argo/pt-micro.cfg](Argo/pt-micro.cfg) 跑通，再按自己模型改尺寸 |
| `DATA`、`DEV` | 训练语料、可选验证语料（`ARGOPT01`） | **你提供**；见第 2 节构造方法 |
| `SCORE` | 候选评分语料（`ARGOPT01`，任务号 3） | **你提供**；见第 2 节构造方法 |
| `BASE` | 纯 BF16 权重（`argo.weights.v1`，step=0、cursor=0） | 你已有的纯权重要先导出；演示时可用下面 `make-old` 生成合成起点 |
| `BASE_SHA` | `BASE` 整个文件的 SHA-256（64 位小写十六进制） | `sha256sum`，或训练 `start` 事件中的 `base_sha256` |
| `PACKED` | 由 `BASE` 压成的 NF4 基座（`argo.nf4.v1`） | `$E pack-nf4` 生成；见第 5 节 |
| `SPEC`、`QSPEC` | 适配器配方：`bf16:R:α:目标` 或 `nf4:R:α:目标` | **你提供**；秩 R、缩放分子 α、目标列表 |
| `STATE` | 可 `--resume` 的训练状态；有适配器时只含 A/B 等因子及其优化器槽 | `$PT train --out` 生成；不能当作 `--init` 的基座 |
| `WEIGHTS` | 纯权重（导出或合并结果），`argo.weights.v1` | 不带 LoRA 的 `train --export`，或 `merge` / `dequantize` |
| `ADAPTER` | LoRA 的 A/B 因子快照，`argo.adapter.v1` | `train --lora ... --export` 生成；只给 `--adapter` 或 `merge` 用 |
| `TEACHER`、`CACHE` | 教师纯权重、编译后的教师缓存 `ARGOKD01` | 教师权重你提供；缓存由第 6 节命令生成 |

以下是 Ubuntu Bash 的准备命令。`WORK` 选一个新的目录名；如果同名演示已经跑过，换一个名字，不要覆盖。

```bash
PT=build/pt-linux/argo_pt_cpu
E=build/pt-linux/argo_export
CFG=Argo/pt-micro.cfg
WORK=runs/adapt-demo1
mkdir -p "$WORK"
BASE="$WORK/base.weights"
"$E" make-old --config "$CFG" --kind weights --out "$BASE"
BASE_SHA=$(sha256sum "$BASE")
BASE_SHA=${BASE_SHA%% *}
```

`make-old --kind weights` 只做演示/从零起步的准备：它按 `$CFG` 的尺寸和种子生成一份零进度的随机初始化纯 BF16 权重，并打印包含 `file_sha256`、配置签名等内容的 JSON。真正做自己的任务时，把 `$BASE` 换成你的纯权重（例如之前完整训练导出的 `--export` 文件；来源方向和格式见第 8 节）。不要把训练状态文件、适配器文件或 NF4 压缩文件当作 `BASE`。`BASE_SHA` 取的是 `BASE` 整档 SHA-256；`--base-sha` 只收 64 位小写十六进制。

Windows CMD 对照（先在 PowerShell 里算 SHA-256，再在 CMD 中设置 `BASE_SHA`）：

```bat
set "PT=build\pt-win-host\argo_pt_cpu.exe"
set "E=build\pt-win-host\argo_export.exe"
set "CFG=Argo\pt-micro.cfg"
set "WORK=runs\adapt-demo1"
mkdir "%WORK%"
set "BASE=%WORK%\base.weights"
%E% make-old --config "%CFG%" --kind weights --out "%BASE%"
set "BASE_SHA=粘贴上一步输出的file_sha256值"
```

PowerShell 计算可用 `(Get-FileHash -Algorithm SHA256 "$env:WORK\base.weights").Hash.ToLower()`，或直接抄 `make-old` 输出的 `file_sha256`。后面的 Windows 示例把 `$PT`、`$E`、`$CFG`、`$WORK` 分别换成 `%PT%`、`%E%`、`%CFG%`、`%WORK%`，路径使用反斜杠；Bash 的 `"$VAR"` 对应 CMD 的 `"%VAR%"`。不要在 CMD 中直接运行 `VAR=...` 这种 Bash 赋值。

换一个新的终端窗口时，变量不会自动保留；重新进入仓库根并重新设置变量即可，`$WORK` 中的文件仍在原处。

## 2. 构造你自己的训练与评分数据

原生程序读取小端 `ARGOPT01`，不直接读文本。使用[示例生成器](Argo/guide_data.py)在第 1 节的输出目录里生成训练与评分数据，每份同时保留可读 JSONL 和二进制 `.pt`。每个平台只执行自己的一组。

Ubuntu Bash：

```bash
python3 -B -X utf8 Argo/guide_data.py adaptation "$WORK"
DATA="$WORK/train.pt"
SCORE="$WORK/score.pt"
```

Windows CMD：

```bat
python -B -X utf8 Argo/guide_data.py adaptation "%WORK%"
set "DATA=%WORK%\train.pt"
set "SCORE=%WORK%\score.pt"
```

两次 `ARGOPT01 rows=2` 表示写出了两行训练样本和两行评分样本。打开 `train.jsonl`，第一行如下。前两个词元只作条件，后三个词元参与监督。第二行还示范了 0.5 的权重。

```json
[1, 1, 0, 0, [1, 2, 3, 4, 5], [0, 0, 1, 1, 1]]
```

**换成自己的数据**：按[操作手册](TRAINING.md)第 4 节准备六列数组，两个文件分别装训练和评分行，不能混装。下面用示例原文另存两份验证打包结果，非必需。换数据时改输入文件和两个描述标识，并把 `DATA` 和 `SCORE` 指向新的输出。

```bash
python3 -B -X utf8 Argo/pack_pt.py "$WORK/train.jsonl" "$WORK/repacked-train.pt" --vocab 64 --seq 12 --tokenizer-id demo-tokenizer-v1 --template-id sft-v1
python3 -B -X utf8 Argo/pack_pt.py "$WORK/score.jsonl" "$WORK/repacked-score.pt" --vocab 64 --seq 12 --tokenizer-id demo-tokenizer-v1 --template-id sft-v1
```

需要记住的约束：

- 训练和验证（`DATA`、`DEV`）的任务号是 `task=1`（SFT）或 `task=2`（FIM）。任务 1 允许多个非零目标区间，也允许全零监督行；任务 2 只允许一个连续非零区间。权重必须有限且非负，`weights[0]` 必须为 0（第一个词没有被前文预测）；权重位置 `j` 对应“用前 `j` 个词预测第 `j` 个词”。每个更新周期取到的样本总权重必须大于 0，否则该次更新会被拒——不能所有参与样本都是全零监督。
- 评分语料 `SCORE` 用 `task=3`：权重只能是 0 或 1，且只有一个连续非零区间；`(group, candidate)` 在同一文件里不能重复。`score` 按输入行顺序逐行输出 JSON（含 `sample_id`、`group_id`、`candidate_index`、`logp`、`sum`、`count`、`mean`），平均分只统计权重大于 0 的位置；需要排序或组合打分由调用方自己做。`--serial` 让评分按单行批处理以便对照，不改变目标数学定义。
- 词表 ID 必须落在 `[0, vocab)`，所有样本长度在 `[2, seq]`，文件记录数不超过 4,000,000，文件大小在 `[120 B, 1 GiB]`；`sample_id` 在整个文件中唯一。文件末尾的 SHA-256 覆盖前面所有字节，加载器会校验；改 JSONL 后要重新运行脚本，不能直接改 `.pt` 文件。
- `--tokenizer-id` 和 `--template-id` 文本会分别哈希成两个 32 字节的数据契约标识；同一任务的训练、验证、评分和教师缓存要使用同样的分词器/模板描述，不要全零。它们不是分词器本身：真正的分词由你在脚本外部完成，并保证 ID 与 `vocab` 一致。由于模型是共享输入输出的固定词表模型，词表越大，配置和显存/磁盘需求越大。
- 数据按行号循环读取；每个更新从当前游标起读取 `batch × accum` 条记录，再由配置里的 `batch/accum` 组成微批。记录的排列会影响每一步看到的样本集合；改了数据或顺序后，已有训练状态不能恢复。
- [打包器](Argo/pack_pt.py) 按行读 JSONL，但会在主机内存中保存完整的二进制数据。原生程序也会读入整份语料。切换到显卡不会消除这些限制。

## 3. 冻结部分参数：`--trainable`

如果不使用适配器，只想更新模型的一部分参数，使用 `--trainable`。**不传**它时是原始的全量更新行为；**一旦传入**，默认全部参数冻结，只更新被选中的那部分。规则用逗号分隔、从左到右写在同一个参数里：

- 精确名称，如 `embedding`、`layer.0.qkv`、`layer.0.down`、`norm`。
- 前缀通配以 `.*` 结尾，如 `layer.0.*` 选第 0 层全部参数。
- `!名称` 是显式冻结规则，如 `!norm`；同一参数既有允许又有冻结规则会报冲突；没有匹配到任何参数的规则也被拒。
- `lm_head` 和 `token_embedding` 都解析为同一个 `embedding`。重复的同方向规则不重复计数。
- 最终没有任何可训练参数、空规则、空片段都会报错。实现与校验见 [pt_select.hpp](Argo/src/pt_select.hpp)。

原生解码器的有序参数名是：`embedding`；每一层 `layer.i.attn_norm`、`layer.i.qkv`、`layer.i.q_norm`、`layer.i.k_norm`、`layer.i.out`、`layer.i.ffn_norm`、`layer.i.gate_up`、`layer.i.down`；最后是 `norm`（参数注册在 [decoder.cpp](Argo/src/decoder.cpp)）。先看 `start` JSON 里的 `parameters`、`trainable_count` 和 `unique_count`，确认选择器真的选中了想要的参数。冻结不压缩存储：仍反传激活并保留全套梯度和优化器空间；裁剪归约和 PEM-16 只访问活动参数，被冻结参数及其已有优化器块保持不变。想减少可训练状态看第 4/5 节。

微型合成例子：从 `$BASE` 开始训练 2 步，再恢复追加 2 步，不安装 LoRA。

```bash
FREEZE_RULE="embedding,lm_head,layer.0.qkv,layer.0.down,!norm"
"$PT" train "$CFG" "$DATA" --init "$BASE" --trainable "$FREEZE_RULE" --updates 2 --out "$WORK/freeze-2.state" --export "$WORK/freeze-2.weights"
"$PT" train "$CFG" "$DATA" --resume "$WORK/freeze-2.state" --base-sha "$BASE_SHA" --trainable "$FREEZE_RULE" --updates 2 --out "$WORK/freeze-4.state" --export "$WORK/freeze-4.weights"
"$PT" score "$CFG" "$SCORE" --init "$WORK/freeze-4.weights" > "$WORK/freeze-4.score.jsonl"
```

- 上面有效集合是 `embedding`、`layer.0.qkv`、`layer.0.down`；`lm_head` 是 `embedding` 的同向重复规则，`!norm` 明确冻结最后的归一化。按你要更新的参数改规则；例如 `pt-micro.cfg` 只有第 0 层，写 `layer.1.*` 会因匹配不到而被拒。
- 恢复时必须给出相同的**有效集合**（最稳妥原样复用 `$FREEZE_RULE`）；状态签名存的是选中位图，规则文字的别名/排列变化只要得到同一集合也可以。只读评分要带训练数据：`"$PT" score "$CFG" "$SCORE" --resume "$WORK/freeze-4.state" --base-sha "$BASE_SHA" --train-data "$DATA" --trainable "$FREEZE_RULE" > "$WORK/freeze-4-state.score.jsonl"`。
- 导出的 `freeze-4.weights` 是纯权重，`score --init` 直接可用；以 init 为初始化评分时不再需要、也不能传 `--trainable`。纯权重也不携带掩码，从它重新训练时若想冻结要重新给规则。
- `--trainable` 可以和 `--kd` 的显式冻结组合；与 `--lora` 组合时规则只认因子名，见下一节。

## 4. BF16 低秩适配器（LoRA）

`--lora bf16:R:α:TARGETS` 给每层指定投影挂 A/B 因子，基座冻结。原生入口没有默认适配器，必须显式写 `--lora`。规则在 [pt_adapter.hpp](Argo/src/pt_adapter.hpp)，参数注册和计划在 [decoder.cpp](Argo/src/decoder.cpp)。

- `TARGETS` 是 `qkv`、`out`、`gate_up`、`down` 的非空、无重复逗号列表；同名投影在**所有层**生效。`qkv` 是整体打包的 Q/K/V 投影，`gate_up` 是整体 gate/up 投影，不支持只挂其中某一片。
- `R`（秩）必须在 `1..min(1024, width)`；目标中含 `gate_up` 或 `down` 时还要 `R ≤ ffn`。`α` 必须是正的有限数且 `α/R > 0`。有效矩阵是 `W + (α/R)·B·A`；`A` 按配置种子随机初始化，`B` 初始为零，所以未训练时增量为零。`pt-micro.cfg` 的 width=64、ffn=32，下面 `R=4` 合法；例如只想适配 `out` 可以用 `bf16:1:2:out`。
- `--export` 在 LoRA 模式下只导出 A/B 因子（不是基座），签名绑定基座整档 SHA、模型架构、配方和目标。恢复时必须带同一基座、同一 `--lora` 配方（最稳妥原样复用同一字符串，包括目标顺序和数字写法）。
- 适配器和 `--embed` 互斥；要同时使用会直接报错。

基础流程（用 `$BASE` 建立、训练 2 步、恢复再训练 2 步、评分、合并）：

```bash
SPEC="bf16:4:8:qkv,out,gate_up,down"
"$PT" score "$CFG" "$SCORE" --init "$BASE" > "$WORK/lora-before.score.jsonl"
"$PT" train "$CFG" "$DATA" --init "$BASE" --lora "$SPEC" --updates 2 --out "$WORK/lora-2.state" --export "$WORK/lora-2.adapter"
"$PT" train "$CFG" "$DATA" --resume "$WORK/lora-2.state" --base-sha "$BASE_SHA" --frozen "$BASE" --lora "$SPEC" --updates 2 --out "$WORK/lora-4.state" --export "$WORK/lora-4.adapter"
"$PT" score "$CFG" "$SCORE" --init "$BASE" --lora "$SPEC" --adapter "$WORK/lora-4.adapter" > "$WORK/lora-after.score.jsonl"
"$E" merge "$CFG" "$BASE" "$WORK/lora-merged.weights" "$SPEC" "$WORK/lora-4.adapter"
"$PT" score "$CFG" "$SCORE" --init "$WORK/lora-merged.weights" > "$WORK/lora-merged.score.jsonl"
```

- 第一次训练用 `--init "$BASE" --lora "$SPEC"`；恢复改为 `--resume ... --base-sha "$BASE_SHA" --frozen "$BASE" --lora "$SPEC"`。`--frozen` 只在“带 `--lora` 的恢复”时给；新的 LoRA 段不给，非适配器恢复也不给。`--base-sha` 是原基座文件整档 SHA；不要在恢复前修改基座或重新压缩。
- 评分装适配器时用 `--init "$BASE" --lora "$SPEC" --adapter "$WORK/lora-4.adapter"`；去掉 `--adapter` 就是零增量的基座；BF16 基座甚至可以省略 `--lora`，直接 `score ... --init "$BASE"`。`--adapter` 只允许在“以纯权重或 NF4 初始化”的评分中使用，不能和 `--resume` 同时给；从状态评分用：`"$PT" score "$CFG" "$SCORE" --resume "$WORK/lora-4.state" --base-sha "$BASE_SHA" --frozen "$BASE" --lora "$SPEC" --train-data "$DATA" > "$WORK/lora-state.score.jsonl"`。
- 合并后的 `lora-merged.weights` 是普通纯 BF16 权重，可直接 `--init`；它不回写 `BASE` 或适配器。合并不会产生一个带 LoRA 的状态；要继续做 LoRA，就用合并后的权重作新的 `--init` 基座，并重新起一套状态。`merge` 的输出路径不能已存在，配方或基座摘要不匹配会被拒。
- 可选：只更新某几个因子。`--trainable` 在 LoRA 模式下只看到本次注册的 A/B，例如 `layer.0.out.B`；写基座参数名或层名会被当作未匹配报错。一旦给了 `--trainable`，其余因子默认冻结；恢复和从状态评分必须重抄相同的有效集合；从导出的 `ADAPTER` 评分不带 `--trainable`。例如：`"$PT" train "$CFG" "$DATA" --init "$BASE" --lora "$SPEC" --trainable "layer.0.out.B" --updates 2 --out "$WORK/lora-b-2.state" --export "$WORK/lora-b-2.adapter"`。
- 适配器评分和 `merge` 都必须带与训练时一致的 `--lora` 配方（`ADAPTER` 签名绑定它）。把 `bf16:` 适配器套到另一个修改过的基座，或改成不同秩/α/目标，都会失败，不会静默加载。

Windows CMD 的同一段 BF16 LoRA 写法（假设已按第 1 节设置 `%PT%`、`%E%`、`%CFG%`、`%WORK%`、`%BASE%`、`%BASE_SHA%`，并把 `%DATA%`、`%SCORE%` 设为第 2 节生成的文件）：

```bat
set "SPEC=bf16:4:8:qkv,out,gate_up,down"
%PT% train "%CFG%" "%DATA%" --init "%BASE%" --lora "%SPEC%" --updates 2 --out "%WORK%\lora-2.state" --export "%WORK%\lora-2.adapter"
%PT% train "%CFG%" "%DATA%" --resume "%WORK%\lora-2.state" --base-sha "%BASE_SHA%" --frozen "%BASE%" --lora "%SPEC%" --updates 2 --out "%WORK%\lora-4.state" --export "%WORK%\lora-4.adapter"
%PT% score "%CFG%" "%SCORE%" --init "%BASE%" --lora "%SPEC%" --adapter "%WORK%\lora-4.adapter"
```

Windows CMD 运行第 1 节后无需再建目录。变量用 `%SPEC%`，Python 命令用 `python`。与 Bash 示例二选一，不能覆盖已生成文件。

## 5. NF4 QLoRA：压缩基座上的低秩适配器

NF4 QLoRA 把每层的 `qkv`、`out`、`gate_up`、`down` 四个投影保存为 `argo.nf4.v1` 压缩基座，再挂低秩因子 A/B；`embedding` 和归一化参数仍是 BF16。训练时临时把所需矩阵解码成 BF16 再计算，不做四位矩阵乘、双重量化或分页优化器。压缩主要节省基座存储和加载量，不代表全部激活内存都会消失。

先把自己的纯 BF16 基座转成 NF4（两条命令都要求输出是新文件）：

```bash
"$E" pack-nf4 "$CFG" "$BASE" "$WORK/base.nf4"
PACKED="$WORK/base.nf4"
PACKED_SHA=$(sha256sum "$PACKED")
PACKED_SHA=${PACKED_SHA%% *}
"$E" dequantize "$CFG" "$PACKED" "$WORK/base.dequant.weights"
```

`pack-nf4` 要求 `BASE` 是零进度的 `argo.weights.v1` 纯权重；它输出新 NF4 文件并打印一行 JSON，含 `base_sha256`、`quantized_values`、`max_abs`、`rmse`（后两项用于观察本次量化误差）。`dequantize` 把压缩基座还原为新的纯 BF16 权重，方便与压缩基座对照；它输出的仍是 `argo.weights.v1`，不是训练状态。每个 64 值分组用 FP32 尺度，码本和尺度会被严格检查；不要手动改压缩文件，损坏时从 `$BASE` 重新打包（校验实现见 [pt_adapter.hpp](Argo/src/pt_adapter.hpp) 与 [pt_export.cpp](Argo/src/pt_export.cpp)）。

训练与恢复：

```bash
QSPEC="nf4:4:8:qkv,out,gate_up,down"
"$PT" train "$CFG" "$DATA" --nf4 "$PACKED" --lora "$QSPEC" --updates 2 --out "$WORK/qlora-2.state" --export "$WORK/qlora-2.adapter"
"$PT" train "$CFG" "$DATA" --resume "$WORK/qlora-2.state" --base-sha "$PACKED_SHA" --frozen "$PACKED" --lora "$QSPEC" --updates 2 --out "$WORK/qlora-4.state" --export "$WORK/qlora-4.adapter"
```

- `--nf4 "$PACKED"` 必须和 `--lora nf4:...` 成对出现。第一次训练用 `--nf4`；恢复时改为 `--resume`，传 `--base-sha "$PACKED_SHA"` 和 `--frozen "$PACKED"`，再带同一 `--lora "$QSPEC"`；不要在恢复时再传 `--nf4` 或 `--init`。直接把 NF4 文件传给 `--init` 会被拒。
- 不带 `--adapter` 时，压缩基座和反量化基座的分数相同（都是零增量；`model_sha256` 会因基座文件身份不同而不同）；但 `--nf4` 必须配 `--lora`，所以下面第一条要写 `--lora "$QSPEC"`，第二条使用 BF16 反量化权重则可直接省略 `--lora`：`"$PT" score "$CFG" "$SCORE" --nf4 "$PACKED" --lora "$QSPEC" > "$WORK/qlora-base.score.jsonl"`；`"$PT" score "$CFG" "$SCORE" --init "$WORK/base.dequant.weights" > "$WORK/bf16-base.score.jsonl"`。
- 装训练好的 NF4 适配器评分，必须仍指向同一个 `$PACKED` 和同一 `$QSPEC`：`"$PT" score "$CFG" "$SCORE" --nf4 "$PACKED" --lora "$QSPEC" --adapter "$WORK/qlora-4.adapter" > "$WORK/qlora-after.score.jsonl"`。
- 合并到普通 BF16 权重时，精度必须匹配：`nf4:` 配方配压缩基座 `$PACKED`，`bf16:` 配方配普通 `$BASE`。不要拿 `nf4` 适配器配 `--init` 权重，也不要拿 `$BASE` 去做 `nf4:` 合并：`"$E" merge "$CFG" "$PACKED" "$WORK/qlora-merged.weights" "$QSPEC" "$WORK/qlora-4.adapter"`；`"$PT" score "$CFG" "$SCORE" --init "$WORK/qlora-merged.weights" > "$WORK/qlora-merged.score.jsonl"`。合并结果是一个新的纯 BF16 文件（`argo.weights.v1`），不写回压缩基座，也不改动适配器；它可以直接用于 `score --init`，也可作为下一轮全量或新 LoRA 训练的起点。
- 因子冻结与第 4 节相同：`--trainable` 只看 A/B 因子名（如 `layer.0.out.B`），恢复和从状态评分要带相同有效集合；从导出的 `ADAPTER` 评分不带它。把第 4 节的训练命令改成 `--nf4 "$PACKED" --lora "$QSPEC"`，恢复时把基座换成 `--frozen "$PACKED" --base-sha "$PACKED_SHA"` 即可。
- 若看到 `NF4 codebook`、`NF4 scale`、`nonfinite BF16 base` 等诊断，通常表示压缩文件/纯权重损坏或精度混错；从原始 `$BASE` 重新 `pack-nf4`，不要尝试修字节。`pack-nf4`、`dequantize`、`merge` 是主机离线工具，不需要显卡；训练和评分是否用 CUDA 取决于 `$PT` 使用哪个后端。

## 6. 软蒸馏：同词表教师到学生

软蒸馏分两步离线进行：先用教师纯权重对训练语料做只读前向（`logits`），输出每个预测位置的全词表原始 logit；打包为 `ARGOKD01` 缓存；学生训练时从缓存中按位置读取教师分布，因此教师和学生不需要同时放在显卡里。

教师和学生必须使用同一套词表 ID、序列长度、分词器描述、模板描述和同一份训练语料；最稳妥是直接使用同一个 `$CFG` 与同一个 `$DATA`。教师权重必须是纯 BF16 权重（零进度的 `argo.weights.v1`，通常由训练 `--export` 得到）；不能用训练状态、适配器或 NF4 文件直接做 `logits`。下面的合成例子把同一个 `$BASE` 微调 3 步作为教师，再训练学生 2+2 步；真实任务把 `TEACHER` 换成你自己的教师纯权重，学生起始权重用你自己的 `$BASE`。

```bash
# 1) 生成教师纯权重；若已有教师，跳过这一行并直接设置 TEACHER 为你的纯权重文件
"$PT" train "$CFG" "$DATA" --init "$BASE" --updates 3 --out "$WORK/teacher-3.state" --export "$WORK/teacher.weights"
TEACHER="$WORK/teacher.weights"
TSHA=$(sha256sum "$TEACHER")
TSHA=${TSHA%% *}

# 2) 只读教师前向，保留未缩放的全词表 logit（输出可能很大）
"$PT" logits "$CFG" "$DATA" --init "$TEACHER" > "$WORK/teacher.jsonl"

# 3) 把 JSONL 编译为 ARGOKD01；缓存目标必须是新文件
python3 -B Argo/tests/pt_pack_teacher.py "$WORK/teacher.jsonl" "$WORK/teacher.cache"

# 4) 学生训练 2 步，保存可恢复状态并导出纯权重
"$PT" train "$CFG" "$DATA" --init "$BASE" --kd 1.75:0.625 --cache "$WORK/teacher.cache" --teacher-sha "$TSHA" --updates 2 --out "$WORK/kd-2.state" --export "$WORK/kd-2.weights"

# 5) 恢复学生再训练 2 步；--base-sha 是学生初始 BASE 的 SHA
"$PT" train "$CFG" "$DATA" --resume "$WORK/kd-2.state" --base-sha "$BASE_SHA" --kd 1.75:0.625 --cache "$WORK/teacher.cache" --teacher-sha "$TSHA" --updates 2 --out "$WORK/kd-4.state" --export "$WORK/kd-4.weights"

# 6) 导出的是纯权重，按普通模型评分
"$PT" score "$CFG" "$SCORE" --init "$WORK/kd-4.weights" > "$WORK/kd-4.score.jsonl"
```

- `--teacher-sha` 是 `$TEACHER` 整个文件的 SHA-256，**不是**缓存文件或缓存链摘要。可以用 `sha256sum` 独立计算，也可用 `logits` 第一行 JSON 的 `teacher` 字段（两者应一致）；`pt_pack_teacher.py` 输出的 `teacher` 字段也来自缓存头部。打包脚本的 `digest` 是缓存链摘要，不需要手动传给 `train`；训练会在 `start` 事件记录 `cache_sha256` 并校验内部链。
- `logits` 第一行是 JSON 头，含 `schema=argo.logits.v1`、`teacher`、`backend`、`data`、`tokenizer`、`template`、`mapping`、`seq`、`vocab`、`rows`；其后每行是 `[样本ID, 目标位置, 标签ID, logit_0, ..., logit_(V-1)]`。它按词表原样输出全分布，不做 top-k，也不做异词表重映射；目标位置从 1 到每条样本有效长度减 1，包括被掩码的位置。所以教师缓存必须以同一份 `$DATA` 构造（行顺序和位置顺序也一致）；换数据、换词表/序列长度、换分词器或模板描述都会导致打包或加载失败。
- 打包工具 [pt_pack_teacher.py](Argo/tests/pt_pack_teacher.py) 是纯 Python 标准库脚本。它先写同目录临时文件，再以同卷硬链接发布到 `$WORK/teacher.cache`；目标已存在或文件系统不支持硬链接会报错，不要手动改缓存或用其他文件覆盖。磁盘估算：缓存大小为 `344 + 记录数 × (12 + 4 × vocab) + 64` 字节，其中记录数是 `DATA` 中所有行的 `(长度 − 1)` 之和；词表大或目标位置多时要预留磁盘。`teacher.jsonl` 本身还可能更大。
- `--kd T:λ` 中温度 `T ∈ [0.01, 100]`，混合系数 `λ ∈ [0, 1]`。硬标签交叉熵始终使用温度 1；软项是教师到学生在温度 T 下的 KL 散度乘以 `T²`。逐位置的混合梯度为 `(1-λ)(softmax(z) - one_hot(y)) + λT(softmax(z/T) - softmax(t/T))`，其中 `z` 是学生 logit，`t` 是缓存教师 logit（不缩放）。每个目标的权重乘在损失上，按本次更新的总目标权重归一一次。`λ=0` 退化为普通加权硬标签监督，`λ=1` 只用软目标；示例的 `1.75:0.625` 只是参数展示，不是推荐超参数。
- 可选 `--dev "$DEV"`：验证语料也必须是与训练语料同 `vocab/seq`、同分词器/模板描述且至少有一个非零权重的训练型语料（任务 1/2）。它在本次训练段结束后评估并报告普通硬标签 NLL，不是教师 KL；训练日志中 `update` 事件的 `loss` 是混合目标，所以不要把两个数直接比较。
- 恢复和只读评分：带软蒸馏的状态签名绑定 `T:λ`、教师 SHA、缓存摘要、学生初始 `BASE`、训练数据摘要和配置（以及后端）。恢复时原样重传 `--kd`、`--cache`、`--teacher-sha` 和 `--base-sha`，不能再传 `--init`；每次给新的 `--out`/`--export`。不能通过改这些参数来换温度、换教师、换缓存或换数据。只从状态评分需要 `--resume "$WORK/kd-4.state" --base-sha "$BASE_SHA" --train-data "$DATA"` 再加相同的三个 KD 选项；若已导出纯权重，评分只需 `--init WEIGHTS`；`--kd` 等选项只用于带 `--resume` 的评分。
- 兼容性：软蒸馏不能与 `--lora`、`--embed`、`--rank`（pair/list 排序）、`--mix`（多任务调度）或偏好选项叠加，会按参数校验拒绝；它可以与显式 `--trainable` 冻结叠加（此时仍要带相同冻结规则恢复）。如果既要低秩适配又要蒸馏，当前原生入口不支持同时使用，需要拆成两个独立流程。
- 约束：缓存记录数最多 `2^22`，每个教师 logit 绝对值不超过 `1e6`；暂存块 `4 × chunk × vocab` 字节不得超过 256 MiB（每个缓存文件只按微批和词表块读取）。主机还需要每条记录的索引/摘要、样本表和单个块的内存，但不会把整份 logits 常驻内存。教师缓存生成后用校验链检测改动；不要拿 `--teacher-sha` 填缓存摘要，也不要把 `--cache` 填成 `teacher.jsonl`。

## 7. 保存、加载、恢复与合并速查

| 你要做的事 | 命令参数 | 关键约束 |
|---|---|---|
| 保存可续训状态 | `train ... --out STATE` | 新路径且父目录存在；写完本段才出现；只给 `--resume` 用 |
| 导出纯权重 | 非 LoRA：`train ... --export WEIGHTS`；或 `merge`、`dequantize` | 零进度的 `argo.weights.v1`；给 `--init` 用 |
| 导出适配器因子 | `train ... --lora SPEC --export ADAPTER` | 只含 A/B，`argo.adapter.v1`；给评分 `--adapter` 或 `merge` 用 |
| 压缩基座 | `E pack-nf4 CFG BASE PACKED` | BASE 必须是纯 BF16 零进度；输出 `argo.nf4.v1`，新路径 |
| 新训练或评分加载基座 | `--init WEIGHTS` 或 `--nf4 PACKED` | NF4 必须配 `--lora nf4:...`；不能把状态或适配器当基座 |
| 恢复训练 | `--resume STATE --base-sha BASE_SHA` | 同一后端；状态配方和基座不变；LoRA 还要 `--frozen BASE --lora SPEC`；KD 还要 KD 三项；带 `--trainable` 要相同有效集合 |
| 合并适配器 | `E merge CFG BASE OUT SPEC ADAPTER` | 精度匹配；新路径；输出纯 BF16，不写回基座和适配器 |
| 只读评分 | `score CFG SCORE --init WEIGHTS ...` 或 `--nf4 PACKED ...`；从状态加 `--resume ... --train-data DATA` | 用 init/nf4 时不能带 `--trainable`；状态评分必须重传该状态的配方、掩码和基座信息 |

- 每次 `train` 调用成功后，在结束时写入 `--out`，并在给了 `--export` 时写入导出文件；它不会在训练中途按固定步数写状态。长训练请拆成多个 `--updates` 段（例如 2+2）：上一段成功结束后，下一段用新输出名从 `--resume` 继续。如果进程在结束前失败或被中止，不要猜半成品是否可用；用新的输出名重跑该段。
- 同一后端、同一配置/数据/选项时，合成套件的已验证分段（如 2+2）与一次 4 步可得到一致的状态和导出权重；不要把它外推到跨后端或改过数据/选项的情况。训练结束的 `saved` 事件里的 `step`、`samples` 可核对进度；`start` 事件的 `step` 不为 0 说明确实从状态继续。
- 输出预检：`--out`、`--export` 以及 `merge`/`pack-nf4`/`dequantize` 的目标必须不存在，父目录存在；`--out` 和 `--export` 不能是同一个路径。不要把它们指向输入基座或已有实验目录。
- 所有训练/评分命令都把 JSON 事件写到标准输出（`score` 是每个候选一行），诊断错误写到标准错误并返回非零；需要留日志可自行重定向标准输出。原生快照以临时文件加原子发布写入，校验摘要/签名后再加载；校验不通过时应回到原文件，不要把校验关掉。
- `--base-sha` 是基座**文件内容**的 SHA-256，不是配置摘要、不是 `train` 导出的 `weights_sha256` 或适配器摘要。以 `--init BASE` 开始的新训练在初始化时不能传它；之后恢复所需的 `--base-sha` 等于 `sha256sum "$BASE"`。对 NF4 适配器恢复，它等于 `sha256sum "$PACKED"`；KD 同样是学生初始 `BASE` 的 SHA-256。`start` 事件的 `base_sha256` 可用于核对。

## 8. 兼容边界与排错

### 文件、签名与后端

- 数据是第 2 节的 `ARGOPT01`：小端头部 `ARGOPT01`、`0x01020304`、`vocab`、`seq`、样本数、两个 32 字节摘要，随后是记录和末尾 32 字节 SHA-256。加载器严格检查大小（120 B 到 1 GiB）、记录数、ID 范围、权重、任务掩码、评分 `(group,candidate)` 唯一性和末尾摘要；细节在 [pt_data.cpp](Argo/src/pt_data.cpp)。
- 原生快照使用 `ARGOSNP1` 格式的有序命名块和末尾 SHA-256。纯权重 `argo.weights.v1` 必须 step=0、cursor=0；NF4 基座签名 `argo.nf4.v1`；适配器签名 `argo.adapter.v1`；状态按训练配方和基座生成签名。`--init` 只收纯权重，`--resume` 只收状态，`--adapter` 只收适配器，`--nf4` 只收 NF4；扩展名只是习惯，实际靠内容、头部和签名校验，错误文件会被拒。摘要用于一致性和损坏检测，不是可信发布者签名。
- 配置由文本键值组成，决定模型形状、优化器、学习率调度、训练步数和随机种子等，也会进入签名。需要不同形状/步数/学习率时复制样例改出新文件；从旧状态恢复时配置必须相同，`--updates` 不能超过 `steps` 减去当前步数。改 `budget` 这类纯分配限制不改变配置签名，但改变模型/优化器/调度字段会导致旧状态不可恢复；不确定时直接用 `--init` 的纯权重开新一轮。
- CPU 主机是 `cpu-f64-v1`，CUDA 是 `cuda-bf16-v1`；状态签名包含后端，不能跨后端恢复。CPU 的尺寸限制见第 0 节；正式规模需要 CUDA 版。两个后端只保证各自套件的数值验收，不能要求逐字节一致。
- 这里的原生入口不读取 PyTorch 或其他训练框架的权重文件；需要先转换为 Argo 的纯权重快照（本页不提供 PyTorch 转换器）。旧格式 `ARGOSNP1` 快照可以用主机工具迁移成纯权重（见下）。

### 迁移旧的 `ARGOSNP1` 快照（可选）

如果你手上的模型是旧 runner 的快照而不是 `argo.weights.v1`，可先用主机版 `$E` 的 `export` 子命令输出新的纯权重。源文件不会改写，输出必须是两个互不相同的新文件，并且会被相互核对为字节一致：

```bash
"$E" export --config "$CFG" --source "$OLD" --out "$WORK/old-weights.weights" --again "$WORK/old-weights-2.weights" --train "$OLD_TRAIN_SHARD" --dev "$OLD_DEV_SHARD"
```

- 若 `OLD` 是旧纯权重快照（签名 `argo.weights.v1`，step/cursor 为 0），不需要 `--train`/`--dev`；若 `OLD` 是旧 runner 的完整状态，则需要按旧快照生成时的顺序给出原来的 `--train` 分片，必要时还给出 `--dev` 分片，让工具重算旧签名。旧 `.pem`/`.residual` 优化器块会被校验后丢弃，只导出有序纯权重。
- 旧快照训练分片是旧 runner 的连续小端 `uint16` 词元文件，不是本页的 `ARGOPT01`；迁移成纯权重后，才按本页第 1–6 节做新的后训练。`$E --help` 和 [pt_export.cpp](Argo/src/pt_export.cpp) 有完整选项；导出失败时不会留下损坏目标（目标路径原本必须不存在）。

### 常见报错

| 现象或诊断关键词 | 原因与处理 |
|---|---|
| `choose exactly one initial source or --resume` | 没有给 `--init`/`--nf4`/`--resume`，或同时给了多个。新段恰好给一个 `--init` 或 `--nf4`；续训只给 `--resume`。 |
| `NF4 base requires --nf4 and --lora nf4:...` | `--nf4` 没配 `nf4:` 适配器，或 `nf4:` 适配器配了 `--init`。检查二者成对。 |
| `--frozen required only for adapter resume` 或 `frozen base digest mismatch` | `--frozen` 只用于带 `--lora` 的 `--resume`；必须给原基座文件，`--base-sha` 必须是它的整档 SHA。 |
| `invalid adapter rank or alpha` 或 `invalid or repeated adapter target` | 秩超出 `1..min(1024,width)`、目标含 FFN 投影时秩超过 `ffn`、α 非正/非有限，或目标名称不在允许列表/重复。 |
| `signature`、`digest mismatch` 或 `adapter ... signature` | 恢复/只读评分时改过配置、数据、掩码、适配器配方文本、基座或 KD 选项，或适配器配了另一个基座；用原来一整套文件重试，输出用新名字；不要关闭校验。 |
| `output already exists or parent missing` | 输出路径已存在（包括目录）或父目录不存在。换新名并先建目录；所有保存/导出/合并都不会覆盖旧文件。 |
| `unmatched trainable rule`、`conflicting trainable rules` 或 `no trainable parameters` | 选择器匹配不到、互相冲突或最终为空；LoRA 模式只认因子名（如 `layer.0.out.B`）。先看 `start` 事件的 `parameters`/`trainable_count`。 |
| `corpus shape mismatch`、`corpus SHA-256 mismatch`、`trailing corpus bytes` 或 `first token has no causal predictor` | `vocab`/`seq` 与配置不匹配、尾部摘要未重算或格式不对、`weights[0]` 非零；用第 2 节方式重建 `.pt`。 |
| `kd requires --kd T:LAMBDA --cache PATH --teacher-sha HEX` 或 `incompatible kd options` | 软蒸馏三个选项要同时给；不能与 `--lora`、`--mix`、`--rank`、`--embed` 或偏好选项混用。 |
| `teacher data`、`teacher schema or shape`、`teacher source mismatch` 或 `teacher cache changed during run` | 缓存不是用当前 `DATA`、同分词器/模板、同 `vocab/seq`、正确教师权重生成，或后来被改动。用同一份 DATA 重新 `logits` 并打包，重新核算教师 SHA。 |
| `invalid NF4 codebook`、`NF4 scale` 或 `nonfinite BF16 base` | 压缩基座、纯权重或适配器损坏、精度混错或不是零进度权重。从干净的 `$BASE` 重新 `pack-nf4`；不要修补字节。 |
| `updates exceed remaining schedule` | 当前步数加 `--updates` 超过配置的 `steps`。规划更大 `steps` 的新运行，或本次减少步数；不能只改旧状态的配置。 |
| `CPU oracle accepts tiny synthetic configs only` | 当前配置超出第 0 节的 CPU 限制。用微型样例做功能测试；真实尺寸改用 CUDA 后端。 |

把示例换成自己的任务时，按“小数据小步数 → 检查 `start`/`saved` JSON 和评分输出 → 再扩大规模”的顺序做。第 0 节的合成测试只验证当前构建、格式、调度和优化器/RNG 一致性；真实数据效果、显存需求和训练质量需要在自己的数据与配置上另行评估。
