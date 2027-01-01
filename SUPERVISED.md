[操作手册](TRAINING.md) ← 返回总入口

# 后训练：监督、填充、候选评分、排序与向量检索（PT01–PT08）

本章面向第一次接触 Argo 后训练的读者，逐项说明：仅答案监督的 SFT（PT01）、符号知识蒸馏 SKD（PT02）、FIM（PT03）、候选评分（PT04）、SFT/FIM 混合（PT05）、成对/列表排序（PT06）、对比学习（PT07）以及向量模型训练与导出（PT08）。这些命令都在公开仓库的**根目录**执行，即能看到 `Argo/`、`pt-host.cmd` 和 `pt-linux.ninja` 的那一层，不是 `Argo/` 子目录。

> 先读这一条：本章的快速验收都是**小型合成夹具**，用微型模型验证“数据格式、目标函数、保存/恢复、拒错和指标”是否成立，不是模型效果或性能的证明。真正换成自己的任务，必须换掉数据、配置、基线和评估集，见各节的“换成自己的任务”。

## 0. 环境和变量约定

### 0.1 先完成平台构建

按 [操作手册](TRAINING.md) 的说明构建即可。Linux 主机版在仓库根执行：

```sh
ninja -f pt-linux.ninja -j1

export PT=build/pt-linux/argo_pt_cpu
export EXPORT=build/pt-linux/argo_export
export CFG=Argo/pt-ime.cfg
mkdir -p runs
```

Windows 在 CMD 中先执行总入口的验证构建，再保留输出目录变量（下面的 Windows 示例都假设这些设置已执行）：

```bat
call pt-host.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
set "PT=build\pt-win-host\argo_pt_cpu.exe"
set "EXPORT=build\pt-win-host\argo_export.exe"
set "CFG=Argo\pt-ime.cfg"
if not exist runs mkdir runs
```

下文以 bash 为主。Windows CMD 把 `$VAR` 换成 `%VAR%`，`python3` 换成 `python`（或你的 Python 3 启动器），路径分隔符按 CMD 习惯书写；Git Bash 也要换成 Windows 构建产物路径与本机 Python 命令。`$PT` 和 `$EXPORT` 不是第三方下载物，而是你刚构建出来的程序。

### 0.2 本章会用到的变量

| 变量 | 来源与含义 |
|---|---|
| `$PT` | 构建得到的主机后训练程序 `argo_pt_cpu`（Windows 另有 `.exe`）。它也可由 `--resume` 读取状态。 |
| `$EXPORT` | 构建得到的 `argo_export`；本章用它生成一个可复现的微型初始权重。 |
| `$CFG` | 模型和训练配置。示例使用 [Argo/pt-ime.cfg](Argo/pt-ime.cfg)（512 词表、序列 128、单层、宽 64）。你自己的任务应复制并修改配置，而不是直接使用示例形状训练正式模型。 |
| `$BASE` | 用户提供的纯权重文件 `argo.weights.v1`，必须是 step=0、cursor=0。可由预训练导出，也可用 `make-old` 生成合成起点。 |
| `$BASE_SHA` | `$BASE` 整份文件的 SHA-256，64 位小写十六进制。恢复训练、从状态评分、从状态编码都要用它。 |
| `$DATA`、`$DEV`、`$SCORE` | ARGOPT01 数据集：训练集、可选验证集、候选评分集。用户自行编译或由 `pt_ime.py prepare` 生成。 |
| `$STATE` | 训练输出的完整状态（含优化器、步数、签名）。新路径，不能是已有文件。 |
| `$WEIGHTS` | 训练同时导出的纯权重（SFT/FIM/混合/排序），或 `--embed` 模式下导出的 `argo.encoder.v1`。不要把它当成可继续训练的状态。 |
| `$EMBED` | 向量训练规格 `维度:温度:L2`，例如 `16:0.7:1`。 |

几条硬规则：

- 输出文件和状态路径在开始时必须**不存在**，父目录必须存在；程序不会覆盖旧结果。每次实验取新名字。
- `--init WEIGHTS` 从纯权重开始新训练；`--resume STATE --base-sha BASE_SHA` 精确续训。不要把完整状态当纯权重，也不要用纯权重去 `--resume`。
- 配置参与状态签名。`steps` 是整条学习率/恢复时间表的总上限，不是本次要跑的步数；`--updates` 是本次增加步数，累计不能超过 `steps`。要在旧状态上“多跑几步”，必须一开始就把 `steps` 设大；事后改配置会因签名不符被拒。
- 不要关闭 Python 断言（不要给测试传 `-O`）。本章的 Python 工具只用标准库。
- CPU 程序 `argo_pt_cpu` 是**小型合成参考实现**，在启动时拒绝 `vocab > 4096`、`batch*seq > 1024`、`layers > 4`、`width > 256`、`ffn > 1024` 或 `accum > 64` 的配置，错误为 `CPU oracle accepts tiny synthetic configs only`。它用双精度逐层计算，仅适合验证格式和数学路径；真实尺寸的模型要用 CUDA 程序，并遵守配置校验和硬件预算，具体构建与设备路径见 [操作手册](TRAINING.md)。

### 0.3 先用 CPU 套件确认命令和夹具

在 Ubuntu，直接用仓库根的下列命令即可；Windows 在 `ARGO_PT_HOST_DIR` 已设为 `build/pt-win-host` 的 CMD 窗口中把 `python3` 换成 `python`：

```sh
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT01
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT02
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT03
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT04
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT05
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT06
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT07
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT08
```

这些编号共用三个联合夹具：

| 编号 | 联合夹具 | 每次运行的进程输出 |
|---|---|---|
| PT01–PT04 | `Argo/tests/pt_m1.py` | 同一个 SFT/SKD/FIM/评分联合夹具，成功后 `passed` 会包含 1、2、3、4 |
| PT05–PT06 | `Argo/tests/pt_m2.py` | 混合与成对/列表排序联合夹具，成功后 `passed` 包含 5、6 |
| PT07–PT08 | `Argo/tests/pt_vectors.py` | 对比学习与编码器联合夹具，成功后 `passed` 包含 7、8 |

套件需要从仓库根运行、Python 未用 `-O`。每次运行都会在主机版输出目录（默认 / 环境变量所指定的 `build/...` 目录）下新建独立的套件目录和夹具目录，**不覆盖以前的目录**。成功时运行器打印每组 `OK` 及结果路径，末行类似 `passed [...] failed [] missing [] .../index.json`；请按末行给出的 `index.json` 查看 `passed`、`failed`、`missing`、`ok`、`backend`、`scope` 和每条子命令的记录。退出码为 0 只表示该编号的联合夹具通过；`--case` 不做平台单元测试，完整回归请去掉 `--case` 或按总入口运行全套。`--units`、`--integration` 与 `--case` 不能混用。

**CPU 与 CUDA 的选择**：上面的默认命令只走 CPU 主机后端（`cpu-f64-v1`）。加 `--cuda` 会改用原生 CUDA 可执行文件和设备检查，**不会自动回退 CPU**；需要已按总入口构建并配置好运行库。Windows 上一般先执行 `call pt-offline.cmd verify`，再设 `set "ARGO_PT_GPU_DIR=build/pt-win-build"`，并用 `call pt-local.cmd python -B -X utf8 Argo/tests/pt_suite.py --cuda --case PT01` 这种方式调用。Ubuntu 的 CUDA 构建目录若与默认的 `build/pt-cuda` 不同，设置 `ARGO_PT_GPU_DIR` 指向它；运行时需要 CUDA 工具链的动态库路径。未知的具体设备分支不要假定存在；没有设备就先完成 CPU 学习路径。

## 1. 数据格式：ARGOPT01 与任务编号

Argo 原生后训练读取的是二进制语料 `.pt`，**不读取 JSONL 文本**。文本转词元由你或 `pt_ime.py` 这样的编译器负责。文件是小端 `ARGOPT01`：

1. 8 字节 ASCII 魔数 `ARGOPT01`。
2. 4 个 uint32：加速标记 `0x01020304`、`vocab`、`seq`、记录数。
3. 32 字节原始 SHA-256：分词器/词表描述指纹。
4. 32 字节原始 SHA-256：模板描述指纹。
5. 每条记录：5 个 uint32 `sample_id, task_id, group_id, candidate_index`，一个 uint32 `length`，随后 `length` 个 uint16 词元 ID，随后 `length` 个 float32 目标权重。
6. 文件末尾 32 字节原始 SHA-256，覆盖此前的全部字节。

权重按**目标词元**对齐：`weights[j]` 只作用于“由位置 `j-1` 预测 `tokens[j]`”的损失；`weights[0]` 必须为 0（第一个词元没有前文可预测）。运行时还会检查：词元在 `[0, vocab)` 内；权重有限且非负；记录长度在 `[2, seq]` 内；`sample_id` 全文件唯一；记录数不超过 4,000,000；文件大小在 120 字节到 1 GiB 之间；末尾 SHA-256 必须匹配；两个 64 位十六进制指纹都不能全为零，并且训练、验证和评分文件配合使用时必须一致。详细的实现检查见 [Argo/src/pt_data.cpp](Argo/src/pt_data.cpp)。

### 1.1 任务编号与约束

| task_id | 含义 | 权重和结构要求 | 可用位置 |
|---|---|---|---|
| 1 | SFT / 符号蒸馏的目标行 | 首权重 0，非负有限；允许多个正权重区间 | 训练、训练时的 `--dev` |
| 2 | FIM 训练行 | 首权重 0；恰好一个连续的非空正权重区间 | 训练、训练时的 `--dev` |
| 3 | 候选评分行 | 权重只能为 0 或 1；恰好一个连续的非空目标区间；同组候选下标不得重复 | 仅 `score` 评分数据 |
| 4、5、6 | 排序候选：正例、负例、屏蔽项 | 权重只能为 0 或 1；目标是从某个前缀起的连续后缀并一直到行尾；同组共享完全相同的提示前缀；同组候选下标不重复 | `--rank pair/list` 的训练集和 `--dev` |
| 7、8、9 | 对比学习查询、正类文档、显式困难负例 | 所有权重必须为 0；7/8 的 `candidate_index` 是正类编号且非零；9 的类编号必须为 0 | `--embed` 的训练集和 `--dev` |
| 10 | 向量编码输入 | 所有权重必须为 0 | 仅 `encode` |

补充：

- `task_id` 为 4、5、6 时，一个 `group_id` 是一个排序组，所有行的词元前缀必须逐词元相同；每组最多容纳 `batch * accum` 行（例如 pt-ime 配置是 4 行）。角色 6 的屏蔽项不进入损失和分母，但其行也必须满足和同组相同的提示前缀、唯一候选下标和连续后缀规则。
- `task_id` 为 7、8、9 时，`group_id` 是一个对比池，池大小同样不能超过 `batch * accum`。7 的 `candidate_index` 是查询所属正类；8 的 `candidate_index` 是它所属正类；9 是显式困难负例，类固定为 0。所有查询的正类集合必须与所有正类文档的类集合相等；池中必须有至少一个非查询文档之外的负例条件（正类文档至少两个类，或至少有一个 9）。同一段词元不能同时标成不同类。
- `task_id` 为 10 的编码文件只检查词元、长度、全零权重、指纹和文件摘要；组号和候选下标留给你在外部检索评估时使用。
- 本章不涉及 `task_id` 11 的生成提示，也不涉及偏好对优化和在线采样。

一份 ARGOPT01 文件只有**一个**训练分词器指纹和一个模板指纹。`--mix` 混合的 SFT 和 FIM 行必须共享同一个模板指纹（`pt_ime.py` 的 SFT 行和 FIM 行都使用同一套 FIM 模板）；不能把两种不同模板的行直接塞进一个训练文件。

### 1.2 准备本章的五个示例文件

[示例生成器](Argo/guide_data.py) 同时写出可读 JSONL 和可直接交给程序的 `.pt`。在仓库根目录执行一次，下面各节共用这批合成数据。只想做输入法演示可以跳过这一步，直接从第 2 节开始。

```sh
python3 -B -X utf8 Argo/guide_data.py supervised runs
```

Windows CMD：

```bat
python -B -X utf8 Argo/guide_data.py supervised runs
```

| `runs/` 下的文件 | 行数 | 用途 |
|---|---:|---|
| `my-sft.pt`、`my-fim.pt` | 各 1 | 只学答案、填补中段 |
| `rank-train.pt` | 2 | 同一提示的正负候选 |
| `vec-train.pt` | 3 | 一个查询、一个正例和一个困难负例 |
| `vec-encode.pt` | 3 | 对查询与两篇文档编码 |

**换成自己的数据**：打开同名 `.jsonl`，每行是 `[样本号, 角色, 组号, 候选或类别号, 词元数组, 权重数组]`。参考[通用打包器](Argo/pack_pt.py)和[操作手册](TRAINING.md)第 4 节。下面用 SFT 示例行重打包，生成的文件应与 `my-sft.pt` 完全相同；换数据时也要替换词表大小、序列长度和两个描述标识。

```sh
python3 -B -X utf8 Argo/pack_pt.py runs/my-sft.jsonl runs/repacked-sft.pt --vocab 512 --seq 128 --tokenizer-id my-byte-tokenizer-v1 --template-id prompt-answer-eos-v1
```

标识符的 SHA-256 只检查两次描述是否一致，不检查真实分词器。训练、验证和评分要使用同一套分词器与模板。第 2.2 节的输入法教师文件是**另一种带元数据的文本格式**，不能直接给这个打包器。

## 2. 初始权重和 IME 数据准备

### 2.1 生成或提供 `$BASE`

`make-old` 是离线工具，按配置和种子生成一个可复现的**合成初始权重**，不是训练过的模型；它不访问设备或网络：

```sh
"$EXPORT" make-old --config "$CFG" --kind weights --out runs/ime-base.weights
BASE=runs/ime-base.weights
BASE_SHA=$(sha256sum "$BASE" | awk '{print $1}')
```

`make-old` 拒绝已存在的输出。Windows CMD 在第 0 节设置变量后执行下方命令，把程序打印的 `file_sha256` 复制给 `BASE_SHA`：

```bat
"%EXPORT%" make-old --config "%CFG%" --kind weights --out runs\ime-base.weights
set "BASE=runs\ime-base.weights"
set "BASE_SHA=把输出的64位小写十六进制粘贴到这里"
```

换自己的模型时，跳过 `make-old`，用 `argo.weights.v1`、step=0、cursor=0 的纯权重，替换后文 `runs/ime-base.weights` 和 `$BASE_SHA`。同时换配置与分词数据。**预训练章的 compact 示例是三层，本章示例只有一层，不能拿前一章的 `runs/base.weights` 直接初始化。**

`$BASE_SHA` 是初始权重文件整份的 SHA-256，不是状态文件或导出权重的 SHA-256。

### 2.2 用 JSONL 编译 IME 夹具或你自己的 IME 数据

`pt_ime.py prepare` 创建一个全新的（或空的）数据目录，写出原生 `.pt`、清单和报告：

```sh
# 先用随附的合成样例
python3 -B -X utf8 Argo/tests/pt_ime.py prepare runs/ime-data
python3 -B -X utf8 Argo/tests/pt_ime.py verify runs/ime-data
```

以下是**可选模板**，先准备两份自己的文本样本。只跑随附示例时跳过本段。

```sh
python3 -B -X utf8 Argo/tests/pt_ime.py prepare runs/my-ime \
  --teacher-fixtures my_teacher.jsonl --fim-fixtures my_fim.jsonl
python3 -B -X utf8 Argo/tests/pt_ime.py verify runs/my-ime
```

默认固定为 512 词表、UTF-8 字节映射（字节 `b` 映射到词元 `8+b`；控制词元 0..7；264..511 保留），默认 `seq=128`；`--seq` 可改到 16..2048，但必须同时把配置的 `seq` 改成完全相同的值。编译结果和目录规则：

| 生成物 | 用途 |
|---|---|
| `train.pt`、`dev.pt` | 训练和验证；SFT 行（task 1）与 FIM 行（task 2）按轮转顺序放在 `train.pt` 中 |
| `score.pt`、`score_dev.pt` | 留出集和开发集的候选评分行（task 3）；每组的候选共享最长候选给定的条件预算 |
| `score_right.pt`、`score_dev_right.pt` | 以左文、拼音和候选为条件预测右文（task 3，但模板指纹不同），仅单独报告，不进入候选排序 |
| `manifest.json`、`*_manifest.json` | 清单、指纹、行与组映射、清单绑定 |
| `teacher_import_report.json`、`fim_report.json`、`split_report.json` | 被保留、丢弃、隔离的记录、来源统计和家族切分 |

`prepare` 打印一段汇总 JSON。`verify` 不训练，只重算所有产物、清单绑定和夹具的字节和 SHA-256；任何改动或不一致都会失败。`evaluate` 只读已验证的清单和原生评分 JSONL，并且只往全新输出目录写文件。工具在清单里固定写入 `synthetic: True`，它是离线夹具编译器；如果你要把这套 IME 流程用于正式数据，请审核并改写它的固定词表、模板和标记，而不是把“文件能编译”当成数据质量保证。随附样例见 [Argo/tests/pt_ime_fixtures.jsonl](Argo/tests/pt_ime_fixtures.jsonl) 和 [Argo/tests/pt_ime_fim_fixtures.jsonl](Argo/tests/pt_ime_fim_fixtures.jsonl)。

**教师 JSONL（每行一个对象）**。一行可以长这样：

```json
{"id":"t-001","task":"ime_rank","left":"请输入","right":"。","pinyin":"gongshi","candidates":["公司","公式"],"original_top1":0,"family":"demo","split":"train","category":"demo","teacher":{"action":"KEEP"},"source":"rule-label"}
```

字段要点：

- 必填：`id`、`task`（固定 `ime_rank`）、`left`、`pinyin`（只允许 a-z，可空串）、`candidates`（非空且不重复的非空文本）、`original_top1`（0 起候选下标）、`family`、`split`（`train` / `dev` / `holdout`）、`category`、`teacher`、`source`。`right` 可选，缺失按空串；`external_priors` 可选对象，只记录、从不参与排序。
- `source` 只能是 `synthetic-fixture`、`rule-label`、`offline-teacher`、`text-derived` 之一；报告会按来源分桶统计。
- `teacher.action`：`KEEP` 表示保持 `original_top1`；`RERANK` 必须带非空、无重复、在候选范围内的 `preferred` 下标列表；`ABSTAIN` 不能带目标，作为信息不足组；`NO_RECALL` 缺候选，会被隔离，不会伪造标签。可选 `answer` 必须在候选里，并且在 `RERANK` 时属于 `preferred`；可选 `ranking` 若有，必须是候选下标的完整排列。
- `family` 是预注册的防泄漏家族：同一家族的所有记录必须留在同一个 split。跨 train/dev/holdout 的家族、记录、内容或编译后共用前缀重复都会被拒绝或隔离；导入报告会给出 `DUPLICATE_LEAKAGE`、`FAMILY_SPLIT_CONFLICT`、`CONFLICTING_TEACHER_LABEL`、`ANSWER_NOT_IN_CANDIDATES` 等原因。`prepare` 要求 train、dev、holdout 都有可用评分/训练组。

**FIM JSONL** 的一行例如：

```json
{"id":"f-001","task":"fim","left":"前面的","right":"后面的","pinyin":"","middle":"答案","family":"demo-fim","split":"train","source":"rule-label"}
```

`id`、非空 `middle`、`family`、`split`、`source` 必填；`split` 只能是 `train` 或 `dev`，holdout 留给 IME 候选评分；`left`/`right`/`pinyin` 可省略或为空串，`pinyin` 仍只允许 a-z。相同条件（左文、右文、拼音）出现不同 `middle` 会冲突隔离；同家族同 split 的重复丢弃；跨家族或 split 的重复作为泄漏隔离。

IME 编译器的布局（词元号）：SFT/FIM 训练行为 `BOS(1) + 可选 PINYIN(6)+拼音字节 + FIM_PREFIX(3)+左文 + FIM_SUFFIX(4)+右文 + FIM_MIDDLE(5)+目标字节 + EOS(2)`，只有目标字节和 EOS 权重为 1；超长时只从完整 UTF-8 字符的左文前端、拼音、右文依次裁，目标绝不裁，目标本身超长就隔离。候选评分行为同一布局但不含 EOS，目标只有候选字节，权重 1。具体实现见 [Argo/tests/pt_ime.py](Argo/tests/pt_ime.py) 中的 `build_fim_row`、`compile_sft`、`compile_fim`、`compile_score`；运行时的模板和词元检查见 [Argo/src/pt_data.cpp](Argo/src/pt_data.cpp)。

## 3. PT01 SFT、PT02 SKD、PT03 FIM

这节先把常用训练命令、两种纯权重检查方式和恢复讲清楚。三种目标在命令行上没有“SFT 开关”或“SKD 开关”：**任务语义由数据行决定**；FIM 行是 `task_id=2`，SFT 和符号蒸馏行是 `task_id=1`。

### 3.1 用合成的 IME 数据跑第一个训练

`runs/ime-data` 是上一步 `prepare` 生成的目录。下面的命令从仓库根执行；它用 `train.pt` 中的 SFT+FIM 行训练 4 步，并导出纯权重、打印验证损失：

```sh
"$PT" train "$CFG" runs/ime-data/train.pt --init runs/ime-base.weights \
  --updates 4 --out runs/ime-4.state --export runs/ime-4.weights \
  --dev runs/ime-data/dev.pt
```

Windows CMD 对应示例（先完成 2.1，若还没有准备 IME 数据则先执行前两条；已准备的目录不重复生成）：

```bat
python -B -X utf8 Argo/tests/pt_ime.py prepare runs/ime-data
python -B -X utf8 Argo/tests/pt_ime.py verify runs/ime-data
%PT% train %CFG% runs\ime-data\train.pt --init runs\ime-base.weights --updates 4 --out runs\ime-4.state --export runs\ime-4.weights --dev runs\ime-data\dev.pt
```

这会打印 JSONL 事件到 stdout、错误到 stderr（错误前缀是 `argo_pt:`）。主要事件：

| 事件 | 关键字段 |
|---|---|
| `start` | `backend`、`base_sha256`、`data_sha256`、`tokenizer`、`template`、`seed`、初始 `step/samples/physical/targets`、`model_bytes` |
| `update` | 本次 `step`、`samples`、`physical`、`targets`、`mass`、`lr`、`loss`、`norm`、`scale`、`forwards`、`backwards`、`next_sample_id` |
| `validation` | 仅 `--dev` 时出现：`step`、`count`、`mass`、`loss`、`data_sha256` |
| `saved` | 最后一行：保存的 `step` 与 `samples` |

产物：

- `runs/ime-4.state` 是完整训练状态（参数、优化器、进度和签名），可用于 `--resume`。
- `runs/ime-4.weights` 是纯权重 `argo.weights.v1`（step=cursor=0、无优化器），可用于 `--init` 继续一个新实验，或用于 `score` 评估。它不能直接 `--resume`。

训练记录的 `loss` 是本次更新所有微批中“目标权重 × 逐词元 NLL”之和除以本次更新的总目标质量 `mass`；验证 `loss` 同样按全部正权重归一，而不是对多个批次均值再平均。验证损失和更新损失不是同一个抽样，不能只凭一步下降就宣称效果提升。PT01–04 的合成夹具（[Argo/tests/pt_m1.py](Argo/tests/pt_m1.py)）会独立重算首步损失、验证损失、检查参数块变化、验证恢复字节一致，并检查损坏/越界/重复等输入被拒绝；它只证明路径和数值一致性。

### 3.2 换成自己的 SFT 数据（PT01）

真实任务的流程是：①选定/实现分词器，把文本变成固定词表 ID；②把提示词权重设为 0、只把希望模型学习的答案词元（以及你的结束标记）权重设为 1；③用 `Argo/pack_pt.py` 写 ARGOPT01，或修改 `pt_ime.py` 这样的编译器；④用与数据 `vocab`、`seq` 一致的配置训练。

第 1.2 节的 `my-sft.jsonl` 用 `8 + UTF-8 字节值` 编码，把 `[1] + 问题 + [2]` 的权重全部设为 0，仅对 `Hello` 和末尾的 `[2]` 赋权 1。对应程序见 [supervised()](Argo/guide_data.py)。

这里的词元编号和模板完全由你的任务约定：`1` 作为开始、`2` 作为分隔/结束，模型只看到 ID。不同任务要换描述字符串并保证训练、验证、评分一致。然后训练你的数据（新输出名）：

```sh
"$PT" train "$CFG" runs/my-sft.pt --init runs/ime-base.weights \
  --updates 4 --out runs/my-sft.state --export runs/my-sft.weights
```

若数据含有多个 SFT 目标区间，加载器允许它们共存；`pt_ime.py` 的编译结果则每个目标（候选）单独一行，权重为候选字节加训练 EOS。无论哪种写法，`weights[0]` 都必须为 0。若只有一条样本，训练会循环读取它；这只是格式演示，真实训练需要足够多且去重的样本。

如果你把提示和答案换成自己的模板，请让分词器、`vocab`、`seq`、描述指纹保持一致；运行时不会自动切词或截断你的文本。原生程序也不提供通用的 SFT 生成质量评估：`--dev` 给出的是加权逐词元 NLL，真正的任务指标（翻译质量、匹配率等）要你在留出集上用自己的评估器计算，注意不要用训练样本当验证。

### 3.3 换成自己的符号蒸馏数据（PT02）

SKD 在本实现中是**离散符号/标签监督**，不是离线全词表 logits 软蒸馏。它没有独立的 `--kd` 选项：教师决定哪些候选或答案是目标，编译器把目标转成 `task_id=1` 的行，训练仍然走 SFT 命令。用 `pt_ime.py` 时，教师 JSONL 的 `teacher` 字段负责表达：

| 教师动作 | 编译后的含义 |
|---|---|
| `KEEP` | 以原首选 `original_top1` 作为任务 1 的监督目标（保持当前首选） |
| `RERANK` + `preferred` | 对每个首选候选生成一个任务 1 目标行；只有一个首选时是唯一修正，多个首选时是并列可接受目标 |
| `ABSTAIN` | 信息不足，不进入 SFT 训练；留出评估时单独统计，任何改动都算过度干预 |
| `NO_RECALL` | 正确候选不在候选表，被隔离并记入缺失召回，绝不伪造目标 |

因此，换成自己的 SKD 任务就是：让你的教师/规则产出可追溯的 `source` 和 `action`，把选中的答案/候选文本编译为目标词元、权重 1；只把通过标签完整性和家族去重检查的记录编入训练。用 `pt_ime.py` 时不需要额外参数，执行 `prepare` 后仍用 3.1 的同一条训练命令（或用 `--mix`，见 PT05）。训练效果的评价在留出评分集上用 4 节的候选评分与指标；不要用训练集上的教师一致性冒充泛化效果。离线全词表软蒸馏（`--kd`）是另一条机制，不在本章 PT01–PT08 的范围，不能和这里的 SKD 混用参数。

### 3.4 换成自己的 FIM 数据（PT03）

FIM 行的 `task_id=2` 必须恰好有一个连续的正权重区间。用 `pt_ime.py` 时，`middle` 就是要预测的中间文本，布局、裁切和可见目标约束见 2.2；运行构建后 `train.pt` 里已经有 task 2 行，3.1 的命令会同时训练它们。若你只想训练 FIM 或只训练 SFT，请准备只含相应任务行的一个 ARGOPT01 文件（一份文件只能有一个模板指纹）。

第 1.2 节的 `my-fim.jsonl` 按 `[1] + 左文 + [4] + 右文 + [3] + 中间答案 + [2]` 排列，只监督中间答案和最后的结束标记。这种顺序让因果模型在预测答案时已经看过右文。

这里的 `[4]`、`[3]` 只是这个自建模板约定使用的普通词元 ID；如果改用 IME 编译器，就遵循它固定的控制词元。训练命令同 3.1，把数据文件名换成 `runs/my-fim.pt` 并使用新的输出名；例如：

```sh
"$PT" train "$CFG" runs/my-fim.pt --init runs/ime-base.weights \
  --updates 4 --out runs/my-fim.state --export runs/my-fim.weights
```

FIM 的训练效果同样看留出验证损失或你自己的填空准确率/生成评估；本节的原生 `--dev` 只报加权 NLL。若同时要 SFT 和 FIM，请使用合并后的同一模板文件配合 `--mix`（PT05），或像 IME 的 `train.pt` 那样在同一模板下混合排列（不用 `--mix` 时按文件行序循环读取并按总目标权重归一）。

### 3.5 精确恢复训练

把 4 步拆成 2+2，要用**完整状态**和**初始纯权重**的摘要：

```sh
# 先跑 2 步（新输出名）
"$PT" train "$CFG" runs/ime-data/train.pt --init runs/ime-base.weights \
  --updates 2 --out runs/ime-2.state --export runs/ime-2.weights

# 同一平台、同一配置、同一数据文件、同一目标选项下再跑 2 步
"$PT" train "$CFG" runs/ime-data/train.pt \
  --resume runs/ime-2.state --base-sha "$BASE_SHA" \
  --updates 2 --out runs/ime-2plus2.state --export runs/ime-2plus2.weights \
  --dev runs/ime-data/dev.pt
```

在联合夹具覆盖的配置和选项下，连续 4 步得到的最终状态和导出权重与 2+2 逐字节相等；第二段首行的进度等于第一段最后的进度，第二段从第 2 步继续，不会重放前 2 步。恢复 `--mix`、`--rank`、`--embed` 路径时，也必须带相同的目标选项（例如相同的 `--mix` 串、相同的 `--rank pair/list`、相同的 `--embed` 串）。`--dev` 可以附加用来观察验证损失，验证不改变参数更新；它不参与状态签名。CPU 状态不能拿到 CUDA 程序上恢复，反过来也一样：后端写进了签名。

## 4. PT04 候选评分与效果评估

### 4.1 原生 `score` 命令

评分数据用 `task_id=3`，每个人工候选一行；组内候选下标唯一。对于 IME 编译结果，候选评分文件是 `score.pt`、`score_dev.pt` 和单独的右文条件文件。评分命令的两种初始化来源：

```sh
# 从纯权重评分（可以是初始权重，也可以是训练导出的权重）
"$PT" score "$CFG" runs/ime-data/score.pt --init runs/ime-base.weights --serial > runs/before-score.jsonl
"$PT" score "$CFG" runs/ime-data/score.pt --init runs/ime-4.weights --serial > runs/after-score.jsonl

# 从完整训练状态评分：必须给 --base-sha 和 --train-data（状态签名需要原训练数据）
"$PT" score "$CFG" runs/ime-data/score.pt \
  --resume runs/ime-4.state --base-sha "$BASE_SHA" \
  --train-data runs/ime-data/train.pt > runs/from-state-score.jsonl
```

从状态评分的分数应与从该状态导出的纯权重评分一致（夹具逐行检查 `mean` 等数值）；`--serial` 让每批只放一行，`logp` 值不变，但每行 `elapsed_ms` 的批大小语境会变，比较延迟时前后要使用同一选项。每行一个 JSON 对象，包含 `sample_id`、`group_id`、`candidate_index`、`backend`、`model_sha256`、`data_sha256`、`logp` 数组、`sum`、`count`、`mean`、`batch_rows` 和 `elapsed_ms`。`logp` 是该候选权重为 1 的目标区间的逐词元条件对数概率，`mean` 是它们的算术平均。原生 `score` 按输入顺序逐行输出；比较候选时使用 `mean` 降序、同分按 `candidate_index` 升序，排序由你的聚合代码或 IME 评估器完成。评分权重只能为 0 或 1，目标区间连续；评分行不自动加 EOS，要在数据里按你的目标定义写出来。IME 候选的约定是不含 EOS。

对一批普通候选数据，你可以直接用标准库聚合原生输出，而不依赖 IME 的评估器：

```python
import collections, json
by_group = collections.defaultdict(list)
with open("runs/after-score.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        by_group[r["group_id"]].append(r)
for gid, rows in sorted(by_group.items()):
    rows.sort(key=lambda r: (-r["mean"], r["candidate_index"]))
    print(gid, [(r["candidate_index"], r["mean"]) for r in rows])
```

换成自己的候选任务：自己准备 `task_id=3` 的评分文件，保证同组候选的提示条件一致（原生 `score` 不替你检查组前缀），将候选目标词元权重设为 1、其余为 0；然后用导出权重跑 `score`，按上面的方式聚合。没有现成的通用标签评估器：需要你拿留出集的人工正确候选或可接受候选列表，按同一规则计算 Top-1、纠错率、误改率等，不能只报训练损失。

### 4.2 IME 候选评估流程和产物

用 `pt_ime.py` 的编译器时，可以用它自带的只读评估器。下面给出**训练前**和**训练后**的完整一轮；每条命令的输出名都要全新，评估目录也要全新：

```sh
# 训练前的三个评分文件
"$PT" score "$CFG" runs/ime-data/score.pt --init runs/ime-base.weights > runs/before-candidates.jsonl
"$PT" score "$CFG" runs/ime-data/score_right.pt --init runs/ime-base.weights > runs/before-right.jsonl
"$PT" score "$CFG" runs/ime-data/score_dev.pt --init runs/ime-base.weights > runs/before-dev.jsonl
python3 -B -X utf8 Argo/tests/pt_ime.py evaluate \
  --manifest runs/ime-data/score_manifest.json \
  --scores runs/before-candidates.jsonl \
  --right-scores runs/before-right.jsonl \
  --dev-manifest runs/ime-data/score_dev_manifest.json \
  --dev-scores runs/before-dev.jsonl \
  --device cpu-f64-v1 --version before --out runs/eval-before

# 训练后（runs/ime-4.weights 是 3.1 导出的权重；输出名另取）
"$PT" score "$CFG" runs/ime-data/score.pt --init runs/ime-4.weights > runs/after-candidates.jsonl
"$PT" score "$CFG" runs/ime-data/score_right.pt --init runs/ime-4.weights > runs/after-right.jsonl
"$PT" score "$CFG" runs/ime-data/score_dev.pt --init runs/ime-4.weights > runs/after-dev.jsonl
python3 -B -X utf8 Argo/tests/pt_ime.py evaluate \
  --manifest runs/ime-data/score_manifest.json \
  --scores runs/after-candidates.jsonl \
  --right-scores runs/after-right.jsonl \
  --dev-manifest runs/ime-data/score_dev_manifest.json \
  --dev-scores runs/after-dev.jsonl \
  --device cpu-f64-v1 --version after --out runs/eval-after
```

评估器只用开发集（`score_dev_manifest.json` + 上例的 `before-dev.jsonl` / `after-dev.jsonl`）校准阈值；只给 `--threshold` 而不给开发集清单和分数会被拒绝，输出中的 `calibration.holdout_used` 应为 `false`，且 `metrics.verification.passed` 应为 `true`。`score_right.pt` 的右文条件分数单独报告，不参与候选均值、排序或阈值；`external_priors` 也从不参与排序。评估目录中会写出：

| 文件 | 内容 |
|---|---|
| `evaluation.json` | 候选召回、Top-1/3/5、修正/误改、干预率、信息不足统计、并列组、时间统计、校准信息、输入摘要和协议 |
| `calibration.json` | 开发集阈值搜索网格和选中的 `tau`；留出集不参与选择 |
| `interventions.jsonl` | 每组原首选、每个候选分数、最终顺序、干预动作及原因 |
| `miscorrections.jsonl` | 仅在唯一可判组中发生的误改 |
| `other_incidents.jsonl` | 并列组误改和信息不足组的过度干预等其它事件 |

### 4.3 如何读指标和阈值

对一组候选，评估器先算每个候选的 `mean`，按 `-mean`、`candidate_index` 升序排序得到 `best` 和 `delta = mean(best) - mean(original_top1)`。只有同时满足“不是无上下文（`left` 和 `right` 都为空时绝不改）”“`best` 不是原首选”“`delta > tau`（严格大于）”才改选 `best`；否则保持原首选，最终顺序为原首选在前、其余候选按原下标。未评分的组（例如候选被跳过或原首选无法评分）单独列为 `UNSCORED`。

指标定义（唯一可判组数记为 `N`；原正确 `C`、原错误 `W`、纠对 `F`、误改 `H`）：

- `original_top1_rate = C/N`；`new_top1_rate = (C - H + F)/N`；`net_gain = (F - H)/N`；评估器会验证 `original_top1_rate + net_gain == new_top1_rate`。
- `correction_rate_F_over_W = F/W`（分母为 0 时为 `null`）；`miscorrection_rate_H_over_C = H/C`（同样可能为 `null`）；`intervention_rate = intervened_groups / scored_groups`。
- 并列组单独计 `ties.groups` 及原/新可接受数，不混入 `N/C/W/F/H`；`ABSTAIN` 组单独计 `insufficient`，如果被干预则计入 `over_intervened`，也排除在上述分母外。`NO_RECALL` 组被隔离，显示在 `candidate_recall.missing_ids` 中。
- 阈值 `tau` 只在开发集上的候选正增量网格中选择；选择目标是按“先最大化 `F-H`，再最小化 `H` 加信息不足过度干预，再最大化保留组数，最后最小化 `tau`”的字典序。不要把留出集用来调 `tau`。
- 原始顺序没有完整排名时，Top-3/Top-5 的“原顺序”按原首选在前、其余按候选下标递增的约定计算；候选很少时 Top-5 不代表排序能力。时间统计来自原生评分行的 `elapsed_ms`，是按候选经历的整批时间，不是交互延迟或吞吐。

随附的 IME 演示（[Argo/tests/pt_ime_demo.py](Argo/tests/pt_ime_demo.py)）和联合夹具只使用少量合成样本；运行结果中的召回 9/10、原首选 1/8 到训练后 3/8、纠回 2/7、误改 0/1、信息不足 2 组中 1 次过度干预等，都是**合成自测数字**，只能说明评估路径能区分修正和误改，不能推断真实输入法质量。你自己的任务请保持留出集独立、按类别和上下文分层，并把误改/过度干预和召回一起看。

## 5. PT05 多任务混合（SFT + FIM）

### 5.1 规格和真实命令

`--mix S:F:WS:WF` 中 `S`、`F` 是 SFT（task 1）与 FIM（task 2）的非负整数配比（每个不超过 1,000,000），和必须大于 0；`WS`、`WF` 是对应的非负有限任务权重（0 到 1,000,000），不能都为 0。语法必须正好四段冒号分隔，不能有负号或省略数字。用 `pt_ime.py prepare` 生成的 `train.pt`/`dev.pt` 已包含两个任务且模板一致，因此可以直接试运行：

```sh
"$PT" train "$CFG" runs/ime-data/train.pt --init runs/ime-base.weights \
  --mix "1:1:2:0.5" --updates 4 \
  --dev runs/ime-data/dev.pt \
  --out runs/mix-4.state --export runs/mix-4.weights
```

`--mix` 只接受 `task_id` 1 和 2 的训练行；不能与 `--rank`、`--embed`、`--kd` 或 `--pref` 组合。恢复时必须提供同一个 `--mix` 字符串和同一份数据。若某个比例为正但对应任务在训练集里没有行，会报 `missing sampled task`；比例或权重写错（负数、非数字、总目标权重为零）也会被拒绝。

### 5.2 调度与加权规则

- 每个优化步由 `accum` 个微批组成，微批按固定周期从任务流中取值；`S:F` 决定周期内两个任务的配额，起始相位由配置的 `seed` 对周期取余决定，不是随机抽样。每个任务有自己的数据流，按文件顺序循环；某个流耗尽后会从头继续，因此 SFT 行和 FIM 行的行序都会影响被抽到的样本。
- 每个任务的目标质量与任务权重相乘后进入本次更新的总分母；因此 `loss` 是这次更新全部任务、全部目标加权后的综合损失。`sample` 事件逐微批记录任务、权重和样本 ID；`task_train` 每步按任务报告该任务在原始目标权重下的 `count`、`mass`、`loss`，**不含任务权重**，用于观察各任务自身是否在学；`update` 报告综合 `loss` 和质量。不要把没有乘任务权重的任务损失直接拿来和综合损失比较。
- 带 `--dev` 时，验证按任务分别报告 `task_validation`；验证集也必须由同样分词器和模板编译、只含 task 1/2。比例为零的任务不会被抽样；比例为正但任务权重为零的任务仍可能被抽样并出现在日志里，却不贡献综合损失和梯度；两种情况下目标选项都进入状态签名，恢复时不能更改。全步分母为零会报错。

### 5.3 换成自己的混合任务

准备一个同模板的 ARGOPT01：SFT 行与 FIM 行都必须有相同的分词器/模板指纹；例如可以把答案作为 FIM 的 `middle` 来构造 SFT 候选目标行，这正是 `pt_ime.py` 中 SFT 和 FIM 共用模板的原因。两边的样本量可以不同，程序会分别循环各自的流；建议两个流都放入足够多、去重后的样本。比例和权重是超参数：先用较小的比例验证两个任务都确实被抽样、综合损失和分任务损失都在动，再在自己的验证集上比较选择；单一合成夹具（如 `Argo/tests/pt_m2.py` 中用几行合成数据检查首步混合损失、零权重任务、零比例跳过和恢复一致性）不是你的任务效果结论。若只训练一个任务，不要加 `--mix`，用对应的单任务数据即可。

## 6. PT06 成对与列表排序

### 6.1 数据和打分规则

排序数据使用 `task_id=4`（正例）、5（负例）、6（屏蔽项）。同一个 `group_id` 是一个排序组，组内所有行的前缀词元必须逐字相同；后缀权重是从某一位置开始到行尾的连续 1，后缀不能再出现 0（即 `weights.back() == 1`）。同一组内的 `candidate_index` 不得重复，组大小不能超过 `batch * accum`。`--rank pair` 要求每组恰有一个正例和一个负例（被 6 屏蔽的行不计入正负数量）；`--rank list` 允许每组有多个正例和多个负例，以及可选屏蔽项；两种模式都必须有正例和负例。

每个更新只训练一个组：组按 `group_id` 升序循环，组内行按 `candidate_index` 规范排序以减少输入行顺序造成的差异。程序先对每个候选做前缀条件的前向，取后缀的**平均条件 logp**作为分数，再计算组级损失：

- 对非屏蔽项，损失等价于“正例的均匀分布目标”的 softmax 交叉熵：`loss = -mean(正例分数) + logsumexp(所有非屏蔽候选分数)`。有且只有一个正例和一个负例时，它等于 `softplus(负例分数 - 正例分数)`。
- 屏蔽项（role 6）不进入 softmax 分母，梯度恒为 0；对正例，损失导数是 softmax 概率减 `1/正例数`，对负例是 softmax 概率。正例的均匀目标已经表达在公式里；因此整组有多少负例都可以，但不会把多负例当作多级有序标签——`list` 是“一正多负/多正多负”的候选列表，不是 NDCG 式的多级排序。
- 组内候选分数由算出的梯度反传到后缀词元，再经模型更新；损失与参数更新在同一组上完成。没有单独的分类头，导出的仍是普通 `argo.weights.v1` 权重。

### 6.2 命令

先完成第 1.2 节和第 2.1 节，确认 `runs/rank-train.pt` 与 `runs/ime-base.weights` 已生成。命令从仓库根执行：

```sh
# 列表排序示例；成对排序另见 6.3
"$PT" train "$CFG" runs/rank-train.pt --init runs/ime-base.weights \
  --rank list --updates 4 \
  --out runs/rank-list.state --export runs/rank-list.weights
```

若有单独的排序验证集，加 `--dev runs/rank-dev.pt`；验证集也必须是合法的 role 4/5/6 组，并且不能有漏掉正/负例、前缀不一致、组超限或重复候选。训练输出中 `update` 事件会带 `group`、`loss` 和 `candidates` 数组（每项含 `index`、`score`、`gradient`、`role`）；带验证集时会为每个组打印 `rank_validation`，最后打印含 `groups` 和平均 `loss` 的 `validation`。该路径不会自动打印准确率，需要你用候选分数与你的标签自行计算。

### 6.3 生成自己的成对/列表数据

第 1.2 节生成的 `rank-train.jsonl` 含一组两行。提示前缀 `prefix` 相同，首选“数学”使用 role 4、候选号 0，另一回答“游泳”使用 role 5、候选号 1。仅用于验证分组和更新方向，不表示其中一个回答在现实中一定更好。

同一个组的前缀必须完全一致；上例的所有行都使用 `prefix`。角色 6 的行也要有相同前缀和一个连续的答案后缀，并且候选下标要唯一。列表模式可以有第三个及以后的正例、负例或屏蔽行，但总行数不能超过 `batch * accum`；用 `pt-ime.cfg` 时是 4 行。排序训练数据的 `weights` 只能是 0.0 或 1.0，且正区间不能被 0 打断；FIM/向量等其它任务的文件不能直接混入排序文件。换成自己的任务时，标签质量比组大小更重要：同一组候选应从同一个提示生成，负例可包含模型或检索给出的困难负例，屏蔽项用于你明确不想评价的候选。

成对训练与恢复示例（独立于上面的列表排序，不要提前复用这组文件名）：

```sh
"$PT" train "$CFG" runs/rank-train.pt --init runs/ime-base.weights \
  --rank pair --updates 4 --out runs/rank-pair.state --export runs/rank-pair.weights
"$PT" train "$CFG" runs/rank-train.pt \
  --resume runs/rank-pair.state --base-sha "$BASE_SHA" \
  --rank pair --updates 2 --out runs/rank-pair-more.state --export runs/rank-pair-more.weights
```

恢复时不能用 `--rank list` 替换 `--rank pair`，也不能换数据或换初始权重摘要。联合夹具（[Argo/tests/pt_m2.py](Argo/tests/pt_m2.py)）用独立评分核对每个候选的均分与损失、检查梯度与数值导数、屏蔽项零梯度、并列正负例、反例拒绝、输入行重排不改权重，以及 4 步与 2+2 恢复后的状态和权重逐字节一致。其合成微型夹具记录到的成对间隔约从 `-0.24455` 到 `2.49623`、列表间隔从 `-0.17871` 到 `1.67195`（四步内），只用于确认优化方向和数值路径，不是你的真实排序收益。

效果指标：训练日志里比较不同组/更新前后的候选分数和间隔。成对时常用 `正例分数 - 负例分数`，多正/多负列表可用 `正例均分 - 负例均分`（或在你的留出集上按候选均分算 Top-1/NDCG 等你自己的指标）。对一个已导出的排序模型，要做新候选推理时，把提示+每个候选后缀写成 `task_id=3` 的评分文件（权重只标候选后缀为 1，同组前缀必须一致），运行 `score`（`--init runs/rank-list.weights`）后按 `mean` 降序、同分按 `candidate_index` 升序聚合。不要用 `--rank` 去调 `score`，两种命令接受的数据行编号不同。

## 7. PT07 对比学习与 PT08 向量模型导出

### 7.1 数据：查询、正类和显式负例

这一节训练一个共享的模型，输出向量的位置是每条有效输入序列的最后一个实际词元的位置（不是 PAD，也不是某个被监督的目标）。数据全部使用 `weights=0`（没有逐词元标签），任务编号如下：

- `task_id=7`：查询行；`candidate_index` 是查询的正类编号（非零）。
- `task_id=8`：正类文档；`candidate_index` 必须和同类的查询相同。一个类可以有多篇正文档，同一类内的正文档在目标分布里均分。
- `task_id=9`：显式困难负例；`candidate_index` 必须为 0。
- `group_id` 是一个对比池。池内查询类集合必须等于正类文档的类集合；池中必须有负例，即正类文档至少涉及两个类，或池内至少有一行 task 9；池大小不超过 `batch * accum`；同一段词元不得被标成互相冲突的类。池内每个查询对池内所有非查询文档做 softmax，正类文档是目标类，其余（含同组其它类的正文档和显式困难负例）作为负例。

`--embed DIM:TEMP:L2` 指定投影到 `DIM` 维（1..4096）、训练温度 `TEMP`（`1e-6` 到 `1e6`）以及是否做 L2 归一化（`L2` 只能为 0 或 1）。示例 `16:0.7:1` 表示 16 维、温度 0.7、单位长度。L2=1 时查询和文档都先归一化，再以点积除以温度做交叉熵；L2=0 时直接用投影后的点积。损失对查询平均，正类内均分；反向传播同时回到查询端和文档端，并穿过投影头和主干；投影头在训练模型中新增，导出时随编码器一起保存。每步取一个池并按 `group_id` 升序循环（池内按样本 ID 规范排序）；必须隐含池内有正例和负例，否则数据校验就会拒绝。

第 1.2 节生成的 `vec-train.jsonl` 使用 `group_id=1`，查询“苹果”和正例“苹果是一种水果”的类别号都是 1。困难负例“苹果手机”是 role 9、类别号 0。三行的词元权重全为零。

这个池只有一个查询类 1、一个正类文档和显式困难负例，满足“至少一个负例”的要求。要训练更丰富的对比任务，请增加更多查询/正文档类和负例，或者把 `batch * accum` 配大，使每个池的容量足够；也可以把不同池放在不同 `group_id`。验证集`--dev` 也必须是合法的池结构，并使用和训练相同的分词器/模板指纹。

### 7.2 命令和产物

```sh
"$PT" train "$CFG" runs/vec-train.pt --init runs/ime-base.weights \
  --embed "16:0.7:1" --updates 4 \
  --out runs/vec.state --export runs/vec.encoder
```

这里 `--export` 写出的不是普通纯权重，而是带投影头的编码器 `argo.encoder.v1`，签名绑定原主干、配置、模板、分词器、投影规格和训练方式；不能拿它当普通 `argo.weights.v1` 去 `--init` 普通训练。训练可加 `--dev runs/vec-dev.pt` 检查每个对比池；输出 `update` 事件包含 `group`、`loss`、`gap`、`queries`、`docs`、`pool_rows`、`samples`、`physical`、`targets` 等，验证时会输出 `contrast_validation`。`gap` 是每个查询的正例平均相似度减负例平均相似度（L2=1 时是余弦相似度的点积；温度不用于 gap）；训练 `loss` 的相似度会除以温度。`targets` 统计查询数而不是文档数。

### 7.3 编码器导出与检索编码（PT08）

`encode` 需要与训练相同的 `--embed` 规格、分词器/模板指纹和配置，并且读取 `--encoder` 导出的编码器，或从完整状态恢复（后者还要给初始权重的 `--base-sha` 和训练数据）：

```sh
# 使用第 1.2 节已生成的 task_id=10 编码输入
"$PT" encode "$CFG" runs/vec-encode.pt --embed "16:0.7:1" \
  --encoder runs/vec.encoder --serial > runs/vec.jsonl

# 从训练状态读同一组向量（状态还必须绑定原训练数据和初始权重摘要）
"$PT" encode "$CFG" runs/vec-encode.pt --embed "16:0.7:1" \
  --resume runs/vec.state --base-sha "$BASE_SHA" \
  --train-data runs/vec-train.pt > runs/vec-from-state.jsonl
```

`encode` 的输出第一行是 `{"event":"encoder",...}`，包含 `backend`、`model_sha256`、`data_sha256`、`tokenizer`、`template`、`dtype`（`float64`）、`pool`（`last-valid`）、`dim`、`l2`、`temperature`；其后每个输入一行 `{"event":"vector","sample_id":...,"length":...,"values":[...]}`。编码输出不除以训练温度；当 `l2=1` 时向量已归一化。编码输入行编号必须是 `task_id=10`，所有权重为 0，长度 2..`seq`，并通过相同的分词器和模板指纹校验。第 1.2 节的 `vec-encode.jsonl` 给出了三行样例：一个查询和两份文档。它与 `vec-train.jsonl` 共用分词器与模板标识。

导出的编码器和状态都能输出同一条输入对应的相同向量（夹具检查 `values` 一致）；状态输出头的 `model_sha256` 是状态文件摘要，导出编码器的是编码器文件摘要。换成自己的任务：用你真实的查询和文档（以及留出查询/文档）构造 task 7/8/9 的训练池和 task 10 的编码输入；训练、验证、编码必须使用同样的分词器/模板约定，尽量把困难负例放在 task 9，评测时不要用训练查询或近重复文档。检索时对编码输出做点积排序（常用约定：分数降序、同分按文档 ID 升序），计算你自己的 Recall@K、MRR 或业务命中率。本例有意复用训练文本检查编码流程，不能作为留出质量评测。

恢复和互斥：向量训练恢复要带同一个 `--embed` 规格和相同数据；夹具确认连续 4 步与 2+2 恢复的状态/编码器逐字节一致，并且翻转输入行顺序不改变权重。`--embed` 不能和 `--mix`、`--rank`、`--kd`、`--pref`、`--lora` 或适配器组合；`score` 不接受向量任务，`encode` 必须带 `--embed`。若把编码器的规格、模板或分词器改动，加载会报签名不符；损坏编码器文件会报快照完整性摘要错误，不要手工改导出文件。

## 8. 恢复、产物与排错清单

### 8.1 通用恢复模板

```sh
"$PT" train "$CFG" "$DATA" \
  --resume "$STATE" --base-sha "$BASE_SHA" \
  <与首次训练完全相同的目标选项，例如 --mix ...、--rank ...、--embed ...> \
  --updates <新增步数> --out <新的状态路径> --export <新的导出路径>
```

恢复检查的是：同一程序后端、同一配置（包括 `steps`、`lr`、`warmup`、`seed` 等，它们都在配置签名里）、同一份位置参数训练数据文件的字节摘要、同一初始纯权重文件的 SHA-256、相同的目标选项和模板/分词器；新增步数不能超过配置剩余步数。输出路径必须是全新的。`--dev` 是观察项，不是状态恢复条件的一部分。对本章覆盖的 SFT/FIM/混合/排序/向量路径，测试断言了 2+2 与连续 4 步的最终状态和导出文件逐字节一致；真实任务仍建议保留每一步日志和输入摘要，出现不一致时不要绕过检查。

评分/编码从完整状态开始时，规则略有不同：`score` 和 `encode` 的状态模式必须再加 `--train-data TRAIN`（让状态签名能找到原训练数据），并且仍然要 `--base-sha BASE_SHA`；它们的输出数据文件可以是另一个同模板的评分/编码集。纯权重模式只给 `--init WEIGHTS`（`encode` 则为 `--encoder ENCODER`），不需要 `--base-sha` 或 `--train-data`。

### 8.2 常见错误

| 诊断文本（原生程序在 `argo_pt:` 之后，`pt_ime.py` 在 `ERROR` 之后） | 原因和处理 |
|---|---|
| `output already exists or parent missing` | 输出文件已存在或父目录不存在。换新名字，先创建父目录；不要删除已有实验。 |
| `snapshot signature mismatch` | 把状态当纯权重、改过配置/数据/目标选项、换过后端，或恢复了不同规格的编码器。核对并恢复原来的成套输入。 |
| `--resume requires --base-sha (64 lowercase hex digits)` | 忘了传初始权重的全文件 SHA-256，或格式不是 64 位小写十六进制。 |
| `updates exceed remaining schedule` | 本次新增步数超过 `steps - 已训练步数`。用一开始就设置足够大 `steps` 的配置重开实验。 |
| `corpus SHA-256 mismatch` / `snapshot integrity digest mismatch` | 数据尾部或状态/编码器文件损坏或被修改。保留原文件，按原始输入重新生成，不要关闭校验。 |
| `duplicate sample id` / `duplicate candidate index in group` | 样本 ID 重复，或同组候选下标重复。重新编号；样本 ID 必须全文件唯一。 |
| `expected one nonempty contiguous target` / `nonbinary candidate mask` | 该任务只允许一个连续目标区间，或评分/排序权重不是 0/1。检查 `weights` 与任务类型。 |
| `ranking prompt mismatch` / `ranking requires positive and negative candidates` | 排序组前缀不一致，或缺少正/负例；pair 模式还要恰好各一个。 |
| `missing sampled task` / `invalid mix syntax` / `invalid mix ratio or weight` / `empty mix objective` | `--mix` 比例对应的训练流没有数据；语法或数值越界；或者任务权重全为 0、没有目标。 |
| `zero or invalid update weight` | 本次更新所有目标权重质量之和为 0，归一化后的更新分母无效；至少给一些正权重。非有限/负权重会在读数据时更早拒绝。 |
| `contrastive pool has no negative` / `bad vector class` | 对比池没有负例，或 7/8/9 行的 `candidate_index` 不符合类编号规则。 |
| `encode requires --embed; score uses token heads` | 混用了 `encode` 与 `score` 的参数；`encode` 要带 `--embed`，普通候选评分不能带。 |
| `MISSING_SAMPLE` / `OUTDIR_NOT_EMPTY`（`pt_ime.py`） | 评分 JSONL 缺清单中某些候选，或目标目录已有文件；补全原生评分输出，另选空目录。 |
| `DEV_CALIBRATION_REQUIRED` | `evaluate` 只给 `--threshold` 不给开发集，或开发集输入不完整；必须同时提供 `--dev-manifest` 和 `--dev-scores`。 |
| `CPU oracle accepts tiny synthetic configs only` | 配置超出了 CPU 合成参考的小尺寸限制；缩小实验形状，或按总入口使用 CUDA 构建与设备程序。 |

### 8.3 如何确认真的换成了自己的任务

1. 有自己的配置（`vocab`、`seq` 与数据一致；不是只改文件名），有自己的初始权重 `$BASE` 和它的 SHA-256，而不是继续拿夹具输出当结果。
2. 有自己的 ARGOPT01 或自己的 IME JSONL：训练、验证、留出集按家族/来源切分，没有把留出样本或近重复样本编进训练；`weights` 按任务类型合法，评分集和训练集不混用任务编号。
3. 自己的任务指标来自留出集（SFT/FIM 的 NLL 之外的业务指标、候选评分的纠错/误改/召回、排序的命中或间隔、向量的 Recall@K 等），同时报告样本量、基线分数和失败样例。随附套件的 `index.json` 通过只证明命令与夹具路径没问题。
4. 保留原始 stdout JSONL、状态、纯权重/编码器、评分配置和摘要；需要复现时从同一份配置、数据、基础权重和选项开始，按 `--resume STATE --base-sha BASE_SHA` 续训，不要手改二进制产物。

### 8.4 实现与样例索引

- 套件入口：[Argo/tests/pt_suite.py](Argo/tests/pt_suite.py)；SFT/SKD/FIM/评分联合夹具 [Argo/tests/pt_m1.py](Argo/tests/pt_m1.py)；混合与排序 [Argo/tests/pt_m2.py](Argo/tests/pt_m2.py)；对比与向量 [Argo/tests/pt_vectors.py](Argo/tests/pt_vectors.py)。
- 数据格式和运行校验：[Argo/src/pt_data.cpp](Argo/src/pt_data.cpp)；命令行解析和全部原生选项：[Argo/src/pt_runner.cpp](Argo/src/pt_runner.cpp)；混合与排序目标：[Argo/src/pt_objectives.hpp](Argo/src/pt_objectives.hpp)；对比目标：[Argo/src/pt_vectors.hpp](Argo/src/pt_vectors.hpp)；配置字段和签名：[Argo/src/config.cpp](Argo/src/config.cpp)。
- IME JSONL 编译器、清单和评估器：[Argo/tests/pt_ime.py](Argo/tests/pt_ime.py)；合成样本和 FIM 样本：[Argo/tests/pt_ime_fixtures.jsonl](Argo/tests/pt_ime_fixtures.jsonl)、[Argo/tests/pt_ime_fim_fixtures.jsonl](Argo/tests/pt_ime_fim_fixtures.jsonl)；两进程入门演示 [Argo/tests/pt_ime_demo.py](Argo/tests/pt_ime_demo.py)；测试数据编译参考 [Argo/tests/pt_fixture.py](Argo/tests/pt_fixture.py)。
- 配置文件样例：[Argo/pt-ime.cfg](Argo/pt-ime.cfg)（512 项的字节词表、序列 128，本章的 IME/自建示例使用）和 [Argo/pt-micro.cfg](Argo/pt-micro.cfg)（64 词表、序列 12，CPU 套件 PT05–PT08 的微型夹具使用）。

本章的范围是 PT01–PT08 及其直接 CLI。冻结、适配器、离线 logits 软蒸馏、偏好对优化和在线采样等其它能力，请按 [操作手册](TRAINING.md) 的总目录继续阅读对应的独立章节。
