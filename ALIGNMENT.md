[操作手册](TRAINING.md)

# 偏好对齐与在线强化学习

本章覆盖 DPO、ORPO、SimPO、奖励模型（RM）、本地生成、PPO 与 GRPO。所有命令都在仓库根目录执行。请先按主手册完成本机构建和环境变量设置；下面以 Ubuntu bash 为主，Windows CMD 的变量替换和示例另行标明。

## 1. 先准备环境和文件

### 1.1 主机构建与变量

Ubuntu（先按主手册执行 `ninja -f pt-linux.ninja -j1`）：

```bash
PT=build/pt-linux/argo_pt_cpu
EXPORT=build/pt-linux/argo_export
PY=python3
```

Windows CMD（先按主手册执行 `call pt-host.cmd verify`，并设置 `ARGO_PT_HOST_DIR=build/pt-win-host`）：

```bat
call pt-host.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
set "PT=build\pt-win-host\argo_pt_cpu.exe"
set "EXPORT=build\pt-win-host\argo_export.exe"
set "PY=python"
```

每开一个新终端都要重新设置这些变量。Python 不要加 `-O`，测试依赖 Python 断言。

上面的 `argo_pt_cpu` 是仅用于小形状合成验证的主机实现，只接受微型配置：`batch*seq <= 1024`、`vocab <= 4096`、`layers <= 4`、`width <= 256`、`ffn <= 1024`、`accum <= 64`。真实规模训练使用按主手册 CUDA 路径构建的 `argo_pt`（Windows 为 `argo_pt.exe`）；原生命令本身不接受 `--cuda`，CPU 与 CUDA 的区别是启动的程序和运行库环境。没有可用设备时，本章的主机示例仍可完整跑通，但不代表真实任务效果。

### 1.2 文件和变量

| 变量 | 含义 | 如何得到 |
|---|---|---|
| `RUN` | 本次实验的输出目录 | 新建目录；每次实验换新目录，或至少换新的输出文件名 |
| `CFG` | Argo 配置 | 用户提供；合成示例用 `Argo/pt-micro.cfg` |
| `BASE` | 基座策略纯权重，`argo.weights.v1`，进度计数为 0 | 用户从预训练导出；合成示例用 `argo_export make-old --kind weights` |
| `BASE_SHA` | `BASE` 整个文件的 SHA-256，64 位小写十六进制 | bash 可计算；或从首次 `start`/`online` 日志的 `base_sha256` 复制 |
| `DATA`、`DEV` | 训练与留出的偏好对 ARGOPT01 文件，task 4/5 | 用户按第 2 节生成 |
| `SCORE` | 打分用 ARGOPT01 文件，task 3 | 用户按第 2 节生成 |
| `PROMPTS` | 在线提示数据，task 11 | 用户按第 2 节生成 |
| `REF` | DPO 或在线 KL 的参考策略纯权重 | 用户提供；常直接使用 `BASE` |
| `RM` | 奖励模型权重，`argo.reward.v1` | 由 `train ... --pref rm --export` 生成 |
| `STEPS`、`ROUNDS` | 本次新增的更新步数 / 新增的完整轮数 | 用户选择的正整数 |

训练状态和导出权重不是同一种文件。偏好训练和 RM 训练的 `--out` 都写入含优化器进度的完整状态，用来 `--resume`。偏好训练 DPO、ORPO、SimPO 的 `--export` 写入进度为 0 的策略纯权重，可供后续 `--init`、`--reference` 或 `score` 使用；`train ... --pref rm --export` 写入的是奖励模型 `argo.reward.v1`，只能用于 `reward` 或在线训练的 `--rm`，不能当作策略 `--init`/`--reference`。在线 PPO/GRPO 的 `--out` 也是完整状态，`--export` 只导出策略纯权重。不要把状态当作纯权重加载。`--out` 和 `--export` 指定的文件都必须尚不存在，父目录必须已经存在，两个文件名也不能相同。

### 1.3 一个合成基座

下面的命令生成随机初始纯权重，只用于把流程跑通。换成自己的任务时，`BASE` 应改用预训练章节导出的纯权重，仍须为 `argo.weights.v1` 且进度计数为 0（导出的纯权重即使已训练过，进度也会清零）。

```bash
RUN=runs/align-demo-1
mkdir -p "$RUN"
CFG=Argo/pt-micro.cfg
"$EXPORT" make-old --config "$CFG" --out "$RUN/base.weights" --kind weights
BASE="$RUN/base.weights"
BASE_SHA=$(sha256sum "$BASE" | cut -d " " -f 1)
```

Windows CMD（先做第 1.1 节，后续可直接看第 5.6 节的 CMD 示例）：

```bat
set "RUN=runs\align-demo-1"
mkdir "%RUN%"
set "CFG=Argo\pt-micro.cfg"
set "BASE=%RUN%\base.weights"
"%EXPORT%" make-old --config "%CFG%" --kind weights --out "%BASE%"
set "BASE_SHA=粘贴上一步输出的file_sha256值"
```

`CFG` 可以是自己的配置，但其中 `vocab`、`seq`、模型形状等必须与权重和数据一致。临时实验从 `Argo/pt-micro.cfg` 开始最省事；它的 `steps` 决定一次运行最多能做多少次更新。偏好训练的累计总更新数不能超过 `steps`；在线训练的总轮数乘以 `epochs` 不能超过 `steps`。恢复时不能靠改大 `steps` 来续命，因为配置签名会变。

## 2. 数据：ARGOPT01 文件

原生程序不读文本、不分词、不套聊天模板，只读 ARGOPT01 二进制文件。文件内容均为小端：

- 8 字节 `ARGOPT01`；随后 4 个 `uint32`：`0x01020304`、`vocab`、`seq`、记录数；
- 32 字节分词器描述摘要、32 字节模板描述摘要；
- 每条记录：5 个 `uint32`（`sample_id`、`task`、`group`、`candidate_index`、长度），随后是“长度”个 `uint16` 词元 ID 和“长度”个 `float32` 目标权重；
- 末尾 32 字节是前面所有字节的 SHA-256。

`vocab` 和 `seq` 必须与配置完全相等。两个 32 字节摘要只是稳定的标识符，程序不会验证它们对应的真实分词器或模板；请在训练、验证、打分和提示文件中对同一套分词器/模板使用相同的字符串，之后保持它们不变。全零摘要会被拒绝。`sample_id` 在一个文件内必须唯一；`length` 不能超过 `seq`，权重必须有限且非负，第一个词元的权重必须为 0。

本章使用的 `task` 和权重约定：

| task | 用途 | 分组与掩码 |
|---|---|---|
| 3 | 打分 / 奖励推理输入 | 每个回答一条；同组 `candidate_index` 唯一；二进制权重，只有一段连续非零区间；`reward` 还要求该区间延续到最后一个词元（最后权重为 1） |
| 4 | 偏好对中的首选回答 | 同组恰好两条：一条 task 4、一条 task 5；共享同一段提示词元；提示权重全 0，回答后缀全 1，一直到最后 |
| 5 | 偏好对中的非首选回答 | 与 task 4 成对；同组两个候选的 `candidate_index` 各不相同 |
| 11 | 在线提示 | 每条一个候选，`candidate_index=0`；同组号在文件内唯一；权重全 0；长度从 1 到 `seq-1` |

**准备一次，供本章全部算法使用。** 第 1.3 节已创建目录和基座。运行[示例生成器](Argo/guide_data.py)，它只生成合成数据，不会替换已有文件。

Ubuntu Bash：

```bash
"$PY" -B -X utf8 Argo/guide_data.py alignment "$RUN"
```

Windows CMD：

```bat
"%PY%" -B -X utf8 Argo/guide_data.py alignment "%RUN%"
```

成功时依次看到 `ARGOPT01 rows=8`、`rows=4`、`rows=4`、`rows=6`。用 `pairs.pt` 的四对回答训练策略或奖励模型，用 `dev.pt` 的两对留出回答验证；`score.pt` 是同一批留出回答的角色 3 版本；`prompts.pt` 有六条不含答案的提示。每份都附带对应 `.jsonl`，便于检查。

**换数据时**，按照[操作手册](TRAINING.md)的六列 JSONL 格式准备。第一对回答如下：样本 10、11 共享提示 `[1,2,3]`；回答是 `[4,5]` 与 `[6,7]`，同组不同序号。

```json
[10, 4, 1, 0, [1, 2, 3, 4, 5], [0, 0, 0, 1, 1]]
[11, 5, 1, 1, [1, 2, 3, 6, 7], [0, 0, 0, 1, 1]]
```

用以下命令把示例重新打包到新文件（可选）。其余三个输入也各自打包，替换输入与输出名，保留同一分词器和模板标识。自己的数据用自己的标识、词表与序列长度。

```bash
python3 -B -X utf8 Argo/pack_pt.py "$RUN/pairs.jsonl" "$RUN/repacked-pairs.pt" --vocab 64 --seq 12 --tokenizer-id align-tokenizer-v1 --template-id align-template-v1
```

换成自己的数据时，先用自己的分词器把提示和回答转成词元 ID，再按上面的规则组装每一行。偏好对的两个回答必须共享逐词元相同的提示前缀，并且掩码在提示处为 0、回答后缀连续为 1。程序不会自动追加 EOS；如果希望把 EOS 算进回答分数或奖励位置，就把 EOS 作为回答的最后一个词元并把对应权重写为 1。回答为空、回答不是后缀、长度超过 `seq`、同组提示不一致都会被拒绝。

在线提示必须至少留出一个生成位置，即长度小于 `seq`；`--limit` 是新增生成词元数的上限，提示越长，可生成到 `seq` 的词元越少。训练提醒：留出一份不参与训练的数据作为 `DEV`/`SCORE`，不要用训练对来报告留出效果。

## 3. 偏好对齐训练：DPO、ORPO、SimPO、RM

这四种方法读取同一份偏好对文件（`DATA`，可另给 `DEV` 做留出验证）。先定义 `PT`、`CFG`、`BASE`、`RUN`；下面的命令假设文件由第 2 节生成，`--updates 4` 在 `pt-micro.cfg` 的 `steps=12` 之内。若没有留出文件，删掉 `--dev` 参数。

```bash
# DPO：必须提供参考纯权重
"$PT" train "$CFG" "$RUN/pairs.pt" --init "$BASE" --updates 4 \
  --pref dpo:.7 --reference "$BASE" --dev "$RUN/dev.pt" \
  --out "$RUN/dpo.state" --export "$RUN/dpo.weights" > "$RUN/dpo.log"

# ORPO
"$PT" train "$CFG" "$RUN/pairs.pt" --init "$BASE" --updates 4 \
  --pref orpo:.8 --dev "$RUN/dev.pt" \
  --out "$RUN/orpo.state" --export "$RUN/orpo.weights" > "$RUN/orpo.log"

# SimPO
"$PT" train "$CFG" "$RUN/pairs.pt" --init "$BASE" --updates 4 \
  --pref simpo:1.3:.35 --dev "$RUN/dev.pt" \
  --out "$RUN/simpo.state" --export "$RUN/simpo.weights" > "$RUN/simpo.log"

# RM：导出的是奖励模型，不是策略权重
"$PT" train "$CFG" "$RUN/pairs.pt" --init "$BASE" --updates 4 \
  --pref rm --dev "$RUN/dev.pt" \
  --out "$RUN/rm.state" --export "$RUN/rm.reward" > "$RUN/rm.log"
```

### 3.1 方法参数和目标

| 方法 | `--pref` 写法 | 参考权重 | 目标和约束 |
|---|---|---|---|
| DPO | `dpo:BETA` | 必须提供 `--reference` | 记两个回答的掩码内 logp 之和为 `l+`、`l-`，参考为 `ref+`、`ref-`；损失 `softplus(-BETA*((l+ - l-) - (ref+ - ref-)))`，`BETA>0` |
| ORPO | `orpo:LAMBDA` | 禁止提供 | 记回答平均 logp 为 `u+`、`u-`，令 `odds(u)=u-ln(1-exp(u))`（要求 `u<0`）；损失 `-u+ + LAMBDA*softplus(odds(u-)-odds(u+))`，`LAMBDA>=0` |
| SimPO | `simpo:BETA:GAMMA` | 禁止提供 | 用回答平均 logp `u+`、`u-`；损失 `softplus(GAMMA-BETA*(u+-u-))`，`BETA>0`，`GAMMA` 有限 |
| RM | `rm` | 禁止提供 | 在最后输入位置读取标量奖励；损失 `softplus(r- - r+)`；同分记为平局而非正确 |

- `dpo:BETA` 必须同时给 `--reference`；ORPO、SimPO、RM 传 `--reference` 会被拒绝，其他缺少/多余的冒号参数也会被拒绝。`--reference` 必须是进度为 0 的纯权重 `argo.weights.v1`；常用 `$BASE`，也可以是另一个策略参考。参考文件在进程开始时读取并冻结，其整档 SHA-256 会绑定到状态签名；恢复时必须继续给同一个参考文件。
- DPO 用回答总 logp 的差，ORPO 和 SimPO 用回答平均 logp。掩码外的提示和填充位置不参与回答分数。精确的 `logp=0` 会使 ORPO 的 log odds 无定义而被拒绝；`LAMBDA=0` 时 ORPO 退化为只优化首选回答的监督项，而不是偏好项。
- RM 的 `--export` 写入 `argo.reward.v1`；DPO、ORPO、SimPO 的 `--export` 写入普通策略纯权重 `argo.weights.v1`。不论哪种，`--out` 都是可恢复的完整训练状态。
- `--updates N` 是本次新增的更新步数，不是累计步数；必须为正数，且不超过配置剩余的 `steps`。每次更新只训练一组偏好对，组按 `group_id` 升序循环；样本数不足一个 `accum` 时用零掩码填充。
- `--trainable` 是可选的参数筛选，例如 `--trainable "embedding,layer.*"`：逗号分隔，`.*` 结尾表示前缀通配，`!` 表示排除，`lm_head` 和 `token_embedding` 是 `embedding` 的别名；一旦提供，默认冻结其余参数。筛选规则必须匹配至少一个参数且不能冲突。与 RM 一起用筛选时记得把标量头 `pt.projection` 包含进去；恢复时筛选必须与首次相同。不熟悉时不要加这个选项，让所有参数参与训练。
- 偏好训练不能和 `--mix`、`--rank`、`--kd`、`--embed`、`--lora` 或 `--nf4` 组合。先跑偏好方法，再按需要导出纯权重做别的阶段。

### 3.2 日志、验证和单模型打分

每个命令输出 JSONL 日志。首行 `start` 含 `base_sha256`（恢复时使用它）、`objective`（DPO 还有 `ref_sha256`）；每个 `update` 行含 `method`、`step`、`loss`、`plus`、`minus`、`npos`、`nneg`、`dplus`、`dminus`、`norm`、`lr`、`samples`、`targets` 等。`plus`/`minus` 是排序后的首选/非首选回答的原始分数（DPO 和 RM 为总和或标量，ORPO 和 SimPO 的损失会再按回答长度取均值），比较模型时不要只看原始 `loss` 的绝对值。给了 `--dev` 时还会逐组输出 `pair_validation`，最后输出 `validation` 汇总（`groups`、`loss`、`mean_gap`、`accuracy`、`ties` 等）。末行 `saved` 表示状态已经写入。

要单独查看某个导出策略对回答的分数，可另建一份 task 3 的评分文件 `SCORE`。它的二进制掩码要求和训练回答后缀一致，且只有一段连续非零区间：

```bash
"$PT" score "$CFG" "$RUN/score.pt" --init "$RUN/dpo.weights" --serial > "$RUN/dpo.score.jsonl"
```

`score` 按输入顺序逐行输出含 `sample_id`、`group_id`、`candidate_index`、`logp`、`sum`、`count`、`mean` 的 JSON；`logp` 只包含掩码为 1 的位置。`--serial` 是可选参数，一次只前向一行，便于核对。

## 4. 奖励模型打分

训练完 `--pref rm` 并导出 `rm.reward` 后，用 `reward` 在 task 3 数据上做推理。输入文件每行是一条带提示和回答的记录，权重必须是二进制 0/1、只有一段连续非零后缀，且最后一个权重必须为 1；`candidate_index` 在同组内不能重复。

```bash
"$PT" reward "$CFG" "$RUN/score.pt" --rm "$RUN/rm.reward" --serial > "$RUN/reward.jsonl"
```

每个输出 JSON 行含 `event`、`sample_id`、`position`（最后输入词元的零基下标）、`reward`、`model_sha256`、`data_sha256`。奖励在最后有效输入位置由标量头读出；如果希望 EOS 作为最后输入，按第 2 节把 EOS 放进回答并掩码为 1。`--serial` 可省略，省略时按配置的批大小批量读取。`reward` 只读模型并打印分数，不训练、不修改 RM。

RM 的权重、配置和数据契约必须与在线 PPO/GRPO 使用的配置和提示文件一致：训练配置的签名字段要相同（合成示例使用同一个 `CFG`），提示文件的 `vocab`、`seq`、分词器描述摘要和模板描述摘要也要相同。更换这些会得到签名或加载错误，此时应重新训练/导出 RM，而不是修改已签名状态。

## 5. 在线生成、PPO 与 GRPO

**先选奖励来源。** 有明确答案的题目可以跳过第 4 节，直接按 [PT20 可验证奖励训练](RLVR.md) 使用 `--rlvr KEY`。需要模型判断偏好时用 `--rm MODEL`，下方示例演示这条路径。两者不能同时使用。

这里的“在线”是在本机由当前策略实时采样，不联网，也没有外部轨迹导入入口。每一轮先生成轨迹，再在旧策略采样的轨迹上做若干遍优化；奖励来自冻结的 RM。先看图看采样，再看训练命令。

### 5.1 提示文件与槽位

提示文件是 task 11 的 ARGOPT01（见第 2 节）。每条提示的权重全为 0、`candidate_index=0`、长度小于 `seq`，并且 `sample_id` 与 `group` 在文件内都唯一。记录数少于每轮上限时只使用已有提示；按轮偏移循环读取，不会补齐到满槽位。每轮提示数必须大于 0（例如 `group` 大于总槽位时会被拒绝）。

设配置有 `batch*accum` 个槽位，组大小为 `group`。一轮使用的不同提示数为：

```text
prompts_per_round = min(记录数, floor(batch * accum / group))
```

该值必须大于 0，否则拒绝（例如 `group` 大于总槽位）。每轮会为每条提示生成 `group` 个成员，共 `prompts_per_round * group` 条轨迹。若从第 r 轮（零基）开始，提示按游标从第 `(r * prompts_per_round) mod 记录数` 条开始取所需的连续记录并绕回文件头；因此多放一些提示可让不同轮次看到不同提示。`pt-micro.cfg` 的槽位是 `2*2=4`：`group=2` 时每轮最多 2 条提示、共 4 条轨迹；`group=1` 时最多 4 条提示。`group` 的上限为 256，GRPO 至少为 2。

在线训练还有其他容量限制：暂存要求 `batch*seq*accum <= 2^19`；CPU 主机还会检查约 512 MiB 的工作区预算以及 `vocab*chunk <= 2^26` 的 logits 暂存上限。真实模型形状需要 CUDA 原生路径和相应资源，不能拿 CPU 微型配置的结果推断显存或速度。

### 5.2 只读生成 `generate`

`generate` 从 `--init` 读取纯权重，用采样器生成并检查轨迹；它不训练、不计算奖励（输出中的 `reward` 为 `null`）。用一个合成提示文件演示：

```bash
"$PT" generate "$CFG" "$RUN/prompts.pt" --init "$BASE" \
  --seed 13 --temperature .55 --top-k 11 --top-p .67 \
  --limit 4 --eos 2 > "$RUN/generate.jsonl"
```

采样参数（可省略，省略时使用默认值）：

- `--sampling random` 是默认；`greedy` 取首个最大 logit（同值按词表 ID 升序），行为 logp 为 0，不与过滤或变温组合。
- `--temperature` 默认 1，范围 `[0.01, 100]`；`--top-k` 默认 0（不裁剪），范围 `[0, vocab]`；`--top-p` 默认 1，范围 `(0, 1]`。先按 logits 降序（同值按 ID 升序）取前 k，再按温度归一后的累计概率保留达到 p 的最短前缀，最后重新归一。无过滤且不调温时按 ID 顺序抽样。
- `--limit` 是每条回答最多新增的词元数，默认 4，范围 `[1, 8192]`；`--eos` 默认 2，必须在词表内；`--seed` 默认取配置中的 `seed`。
- 停止条件按优先级依次为：生成了 EOS（`stop` 为 `eos`）、达到上下文上限（`context`）、达到 `--limit`（`length`）。

输出首行是 `generate`（含 `backend`、`seed`、`base_sha256`、`data_sha256` 等），中间每条轨迹是 `trajectory` 行，最后一行是 `generated`。轨迹中的 `begin`/`end` 是回答在整条词元序列中的半开区间；每个 `actions` 元素含 `id`、`logp`（原始模型分布 logp）、`behavior`（带温度/过滤后的抽样分布 logp）、`support`（候选支持集大小）和 `counter`（随机计数器）。`--sampling greedy` 或带温度/过滤的随机采样只适合检查生成；**在线更新只接受无过滤、T=1 的随机行为策略轨迹**。`generate` 写出的轨迹仅用于查看，不能导入 PPO/GRPO；后者只消费当前进程本轮刚刚生成的轨迹。

### 5.3 PPO 和 GRPO 命令

先在同一个 `CFG` 和数据契约下训练并导出 `RM`。用第 3、4 节的合成流程得到 `rm.reward` 后，下面两条命令分别从同一个 `BASE` 开始；`--kl .1 --reference "$BASE"` 是开启 KL 的例子。若不需要 KL，必须把 `--kl` 和 `--reference` 一起省略（默认 `kl=0`）；只要其中一项单独出现就会被拒绝。

```bash
# PPO
"$PT" ppo "$CFG" "$RUN/prompts.pt" --init "$BASE" --seed 2026 \
  --rm "$RUN/rm.reward" --reference "$BASE" \
  --rounds 2 --epochs 2 --group 2 --clip .05 \
  --limit 4 --eos 2 --kl .1 --entropy .01 \
  --out "$RUN/ppo.state" --export "$RUN/ppo.weights" > "$RUN/ppo.log"

# GRPO：不能带 PPO 专属的 --discount/--gae/--value
"$PT" grpo "$CFG" "$RUN/prompts.pt" --init "$BASE" --seed 2026 \
  --rm "$RUN/rm.reward" --reference "$BASE" \
  --rounds 2 --epochs 2 --group 2 --clip .05 \
  --limit 4 --eos 2 --kl .1 --entropy .01 --epsilon 1e-6 \
  --out "$RUN/grpo.state" --export "$RUN/grpo.weights" > "$RUN/grpo.log"
```

必填项是奖励来源（`--rm MODEL` 或 `--rlvr KEY` 二选一）、`--rounds`（本次新增完整轮数）、`--out`，以及 `--init BASE` 或 `--resume STATE --base-sha BASE_SHA` 二选一。`--export` 可选，只导出策略纯权重。选择奖励模型时，`--rm` 必须是可由 `reward_id` 匹配的奖励权重；`--reference` 只在 `--kl > 0` 时必填，且必须是进度为 0 的策略纯权重。

主要参数：

| 参数 | 适用 | 默认 | 范围 / 说明 |
|---|---|---|---|
| `--rounds` | 两者 | 必填 | 正整数；本次新增的完整轮数 |
| `--epochs` | 两者 | 2 | `[1, 32]`；每轮对同一批轨迹重放的遍数，每遍计入一次可能的参数更新 |
| `--group` | 两者 | PPO 为 1，GRPO 为 2 | 最大 256；GRPO 至少 2；两者都不能超过 `batch*accum` |
| `--clip` | 两者 | .15 | `(0, 1)` |
| `--kl` | 两者 | 0 | `[0, 100]`；大于 0 时必须给 `--reference` |
| `--entropy` | 两者 | 0 | `[0, 100]`；熵奖励系数，不需要参考模型 |
| `--max-reward` | 两者 | 10000 | `(0, 1e10]`（RLVR 至少为 1）；奖励非有限或绝对值超过此上限时中止，不会裁剪奖励 |
| `--discount` | 仅 PPO | .99 | `[0, 1]`；折扣因子 |
| `--gae` | 仅 PPO | .95 | `[0, 1]`；GAE 的 lambda |
| `--value` | 仅 PPO | .5 | `(0, 100]`；价值损失系数 |
| `--epsilon` | 仅 GRPO | `1e-6` | `[1e-12, 1]`；组标准差的稳定项 |
| `--seed` | 两者 | 配置的 `seed` | 采样随机流的种子，写入状态签名 |
| `--limit` | 两者 | 4 | 每条轨迹最多新增词元数，范围 `[1, 8192]` |
| `--eos` | 两者 | 2 | 终止词元 ID，范围 `[0, vocab-1]` |

采样参数对在线更新有额外约束：只有 `--sampling random`、`--temperature 1`、`--top-k 0`、`--top-p 1`（也就是默认值，可以省略）才是无过滤的 T=1 行为策略；给其他值或 `greedy` 会被拒绝。`--limit`、`--eos`、`--seed` 可以和默认值不同，但它们都属于状态签名，恢复时必须保持不变。PPO 的 `--discount/--gae/--value` 和 GRPO 的 `--epsilon` 不要混用；未知选项会报错。

### 5.4 目标和输出

- 使用 `--rlvr` 时只对生成部分判分，精确命中得 1，否则得 0。使用 `--rm` 时，奖励模型对每条完整回答在最后有效输入位置给出一个标量；`--max-reward` 只是异常中止阈值，奖励不会截断或缩放。没有额外的终止奖励或长度惩罚。
- 两种方法都用行为策略 logp `o`、当前策略 logp `l` 组成重要性比值 `rho=exp(l-o)`，对每个动作使用裁剪的替代目标（正优势只裁上侧、负优势只裁下侧），先在一个回答的动作间平均，再对所有回答等权平均；提示位置和填充位置的权重为 0。
- PPO 另有一个同基座的标量评价器。它缓存采样时的旧价值，对每个完整回答从末尾倒推 GAE 优势；仅最后动作有环境奖励，遇到 EOS 后下一状态价值为 0，因长度/上下文截断时，奖励模型路径从末状态价值 bootstrap；RLVR 路径按已判分的终局处理，末状态价值为 0。`--value` 控制价值损失的梯度权重，日志会输出 `value_loss`。
- GRPO 不使用评价器，按同一提示的 `group` 个成员归约奖励：优势为 `(r - 组均值) / (组总体标准差 + epsilon)`。同组奖励完全相等时优势严格为 0；`group_variance` 和 `flat_fraction` 会记录零方差情况。若所有组都为零方差且没有 KL/熵项，策略没有信号。
- `--kl` 权重把旧策略状态上的重要性加权 KL 估计加入损失；`--entropy` 权重加入熵项。两者默认 0；提高 KL 权重就必须固定一个参考策略并保持它不变。

日志首行是 `online`（含 `method`、`backend`、`base_sha256`、`reward_sha256`、`reference_sha256`、`seed`、`round`、`step`、`critic_step`、`targets` 等）。每一轮依次输出 `trajectory`、`round`、`timing`；每个 epoch 输出 `epoch`（含 `loss`、`policy_loss`、`value_loss`、`kl`、`entropy`、`clip_fraction`、`norm`、`critic_norm`、`step`、`critic_step`、`active`）。`round` 的 `before`/`after` 是策略权重张量摘要，不是文件哈希；下一轮开始时 `before` 应等于上一轮 `after`，但不保证输出文本一定变化。`step` 和 `critic_step` 只统计真正发生更新的优化器时钟。最后一行 `saved` 才表示本次调用的状态和导出已经写入。

### 5.5 在线训练组合

选择 `--rm` 时，先训练 RM（`train ... --pref rm --export "$RM"`），再让 PPO 或 GRPO 在相同配置和分词器/模板契约下使用它。两者可以共享同一个 `BASE` 和 `RM`，但各自的状态、策略指纹和日志独立，不能把 PPO 状态交给 `grpo` 恢复，也不能给 GRPO 传 PPO 专属参数。若要用 KL，参考策略通常是原始 `BASE`（也可以换成另一个进度为 0 的纯权重），但同一轮训练及恢复期间不能换参考文件。在线导出的 `--export` 是纯权重，可作为新一次运行（或下一阶段）的 `--init`；继续当前在线训练只能使用 `--resume` 和对应的完整状态。

### 5.6 Windows CMD 对照（示例）

Windows 下把 `$VAR` 写成 `%VAR%`，路径有空格时用双引号。先执行第 1 和第 2 节的 CMD 命令。下面依次训练 RM、PPO 和 GRPO，各在线算法只跑一轮。**与前面 Bash 示例二选一**，相同目录不可重复写入。

```bat
set "PT=build\pt-win-host\argo_pt_cpu.exe"
set "CFG=Argo\pt-micro.cfg"
set "RUN=runs\align-demo-1"
set "BASE=%RUN%\base.weights"
"%PT%" train "%CFG%" "%RUN%\pairs.pt" --init "%BASE%" --updates 4 --pref rm --dev "%RUN%\dev.pt" --out "%RUN%\rm.state" --export "%RUN%\rm.reward"
"%PT%" ppo "%CFG%" "%RUN%\prompts.pt" --init "%BASE%" --seed 2026 --rm "%RUN%\rm.reward" --reference "%BASE%" --rounds 1 --epochs 2 --group 2 --clip .05 --limit 4 --eos 2 --kl .1 --entropy .01 --out "%RUN%\ppo.state" --export "%RUN%\ppo.weights"
"%PT%" grpo "%CFG%" "%RUN%\prompts.pt" --init "%BASE%" --seed 2026 --rm "%RUN%\rm.reward" --reference "%BASE%" --rounds 1 --epochs 2 --group 2 --clip .05 --limit 4 --eos 2 --kl .1 --entropy .01 --epsilon 1e-6 --out "%RUN%\grpo.state" --export "%RUN%\grpo.weights"
```

Windows 恢复时，从首次 `start`/`online` 日志复制 64 位小写 `base_sha256` 到变量（不要用大写 `certutil` 输出直接代替，也不要使用策略张量指纹），然后使用 `--resume "%RUN%\ppo.state" --base-sha "%BASE_SHA%"` 并换新的输出文件名。其余选项与首次保持一致。

## 6. 恢复、分次运行与排错

每次调用只在全部请求的更新或轮数完成后才发布一次状态。中途被杀或进程中断时，未提交的工作会丢弃并回到上一个有效文件；因此需要逐轮可恢复时，在线训练用 `--rounds 1`，偏好训练用较小的 `--updates` 分多次调用。不要把进程被强杀理解为任意时刻都已经存档。

### 6.1 偏好训练和 RM 恢复

下面从基座单独跑两步，再从 `dpo1.state` 新增两步。与第 3 节的连续四步使用不同的文件名。

```bash
"$PT" train "$CFG" "$RUN/pairs.pt" --init "$BASE" --updates 2  --pref dpo:.7 --reference "$BASE" --dev "$RUN/dev.pt"  --out "$RUN/dpo1.state" --export "$RUN/dpo1.weights" > "$RUN/dpo1.log"
"$PT" train "$CFG" "$RUN/pairs.pt" --resume "$RUN/dpo1.state" --base-sha "$BASE_SHA" \
  --updates 2 --pref dpo:.7 --reference "$BASE" --dev "$RUN/dev.pt" \
  --out "$RUN/dpo2.state" --export "$RUN/dpo2.weights" > "$RUN/dpo2.log"
```

把 `--init "$BASE"` 换成 `--resume STATE --base-sha BASE_SHA`，`--updates` 写新增步数，`--out`/`--export` 用尚不存在的新文件名。`--pref` 方法及全部超参、`DATA`、配置、分词器/模板契约、`BASE`、DPO 的参考文件以及可选的 `--trainable` 选择必须与首次一致；`--dev` 只影响本次验证输出，可以不提供或换留出文件。ORPO、SimPO、RM 同样处理，只是不要给参考参数（RM 的导出仍是 `--export "$RUN/rm.reward"` 形式的新文件）。状态签名或参考摘要不一致等校验失败会非零退出；这类拒绝不会创建新输出，已有状态保持原样。

### 6.2 在线训练恢复

同理，PPO 先运行一轮再续一轮。两轮都用相同的基座、奖励模型、参考、提示和采样参数，第二轮恢复使用的是第一轮更新后的策略。

```bash
"$PT" ppo "$CFG" "$RUN/prompts.pt" --init "$BASE" --seed 2026  --rm "$RUN/rm.reward" --reference "$BASE"  --rounds 1 --epochs 2 --group 2 --clip .05  --limit 4 --eos 2 --kl .1 --entropy .01  --out "$RUN/ppo1.state" --export "$RUN/ppo1.weights" > "$RUN/ppo1.log"
"$PT" ppo "$CFG" "$RUN/prompts.pt" --resume "$RUN/ppo1.state" --base-sha "$BASE_SHA" --seed 2026 \
  --rm "$RUN/rm.reward" --reference "$BASE" \
  --rounds 1 --epochs 2 --group 2 --clip .05 \
  --limit 4 --eos 2 --kl .1 --entropy .01 \
  --out "$RUN/ppo2.state" --export "$RUN/ppo2.weights" > "$RUN/ppo2.log"
```

恢复时去掉 `--init`，给出 `--resume` 和 `--base-sha`（原始基座 `BASE` 的整档 SHA-256，应取首次日志的 `base_sha256`；不是 `round.before/after` 张量指纹，也不是导出权重或旧状态的哈希）。`--rounds` 是新增轮数，`--out`/`--export` 必须是新文件。算法、后端、配置（包括 `steps`）、`--epochs`、提示数据、RM、参考权重、种子、采样参数（`--limit`、`--eos` 以及保持为 T=1 无过滤的设置）、`--group`、`--clip`、`--kl`、`--entropy` 和方法的超参都必须保持不变。`--rounds`、输出文件名和 `--max-reward` 安全上限可以在恢复时改变；`--max-reward` 只是超限即中止的阈值，不会改写奖励。GRPO 恢复同理，把命令换成 `grpo` 并保留 `--epsilon`，不要加 PPO 专属参数。

### 6.3 常见诊断

| 诊断或现象 | 原因与处理 |
|---|---|
| `output already exists or parent missing`、`state and export paths collide` | 输出文件已存在、父目录不存在，或 `--out` 与 `--export` 指向同一路径。新建目录并换新文件名，不要删除旧检查点来绕过。 |
| `signature`、`digest`、`base changed` | `--base-sha` 不对，或配置、数据、模板/分词器描述、方法超参、RM、参考或种子变了。回到首次一致的文件和参数；换任务应开始新实验。 |
| `choose exactly one initial source or --resume`、缺少 `--base-sha` | 同时给了 `--init` 和 `--resume`，或恢复时漏了 64 位小写十六进制 `--base-sha`。 |
| `--reference requires dpo`、`--reference required exactly when KL is enabled` | 参考参数用错位置：偏好训练中只有 DPO 需要；在线训练中只有 `--kl > 0` 时才需要，且必须同时出现。 |
| `updates require unfiltered random T=1`、`unfiltered` | PPO/GRPO 只能使用默认的无过滤 T=1 随机采样；不要给 `greedy`、非 1 温度、非 0 top-k 或非 1 top-p。 |
| `unsafe reward`、`round discarded` | RM 输出非有限值或绝对值超过 `--max-reward`；检查 RM 和输入，必要时调整安全上限；该轮不会提交，程序非零退出。 |
| `updates exceed remaining schedule`、`rounds exceed remaining schedule` | 超过配置 `steps` 允许的步数/轮数。减小本次 `--updates`/`--rounds`，或在新配置下从头开始。 |
| `bad sampling parameters`、`invalid ... number`、`unexpected ... option` | 采样参数超范围、数值格式不对，或把 PPO/GRPO 专属选项传给了错误的方法，或传了不存在的选项（例如企图导入外部轨迹）。 |
| `duplicate prompt`、`invalid prompt`、`capacity` | 提示文件的 `group` 不唯一、候选非 0、权重非全 0、长度不小于 `seq`，或槽位/暂存超限。按第 2、5.1 节检查。 |
| `CPU oracle accepts tiny synthetic configs only` | 主机程序只接受小型合成配置；真实规模改用 CUDA 构建的原生程序与足够资源，或按 1.1 节缩小合成配置。 |

## 7. 测试套件：合成验证怎么跑

默认运行 CPU 主机套件。它从仓库根执行，需要先按第 1 节完成主机构建并设置 Windows 的 `ARGO_PT_HOST_DIR`；Ubuntu 默认使用 `build/pt-linux`。测试使用合成词元、微型模型和独立参考，不是对真实任务效果的评估。

```bash
# 偏好方法联合测试（DPO、ORPO、SimPO、RM）
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT13
# 在线训练联合测试（PPO、GRPO）
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT17
# 生成与采样测试
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT19
# 无奖励模型的在线训练与恢复
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT20
# 整套测试（包括其他章节的编号）
python3 -B -X utf8 Argo/tests/pt_suite.py
```

- `PT13` 到 `PT16` 对应同一个偏好对夹具 `Argo/tests/pt_pairs.py`；运行其中任意一个编号都会执行这个联合夹具，并把 PT13–PT16 全部记入本次 `passed`（具体范围以生成的 `index.json` 为准）。它验证 DPO、ORPO、SimPO、RM 的同一对数据、2+2 恢复一致性、参考绑定、异常拒绝和奖励打分。
- `PT17` 和 `PT18` 对应同一个在线夹具 `Argo/tests/pt_online.py`；运行其中任意一个都会执行 PPO 和 GRPO，并记入 PT17–PT18。它验证本地生成的策略轨迹、RM 打分、优势/裁剪/梯度、两轮与 1+1 恢复一致性，以及换种子、换 RM、换参考、外部选项等拒绝。
- `PT19` 对应 `Argo/tests/pt_generate.py`，验证随机、贪心、温度/top-k/top-p、停止原因和拒绝采样参数。
- `PT20` 对应 [pt_rlvr.py](Argo/tests/pt_rlvr.py)，验证换答案不改变首次采样、两种算法更新与恢复、终止规则、同分跳步和错配拒绝。
- 每次运行都会在主机构建目录下新建 `suite-*` 目录，末行打印路径。查看该路径的 `index.json`：整套通过时应退出 0，且 `failed`、`missing` 为空；单个 `--case` 只期望它对应的联合夹具结果。`--units` 只跑底层 C++ 单元/回归检查，`--integration` 只跑命令级闭环，两者都不能代替整套。测试必须从仓库根执行，Python 不要用 `-O`。

Windows 上把 `python3` 换成 `python`，例如：

```bat
set "ARGO_PT_HOST_DIR=build/pt-win-host"
python -B -X utf8 Argo/tests/pt_suite.py --case PT13
```

**CUDA 选择**：上面的主机命令不带 `--cuda`，只使用 `argo_pt_cpu`。要用真实设备程序复跑，先按主手册完成 CUDA 构建，然后在同一条套件命令末尾加 `--cuda`，并把 `ARGO_PT_GPU_DIR` 指向设备版构建目录（该目录应包含 CUDA 版 `argo_pt`/`argo_pt.exe`；不同平台的默认查找目录见构建说明，Windows 通常要显式设置）。加了 `--cuda` 后只使用 CUDA 程序，设备或运行库缺失会直接失败，不会自动回退到 CPU。原生 `train`、`generate`、`ppo`、`grpo` 子命令不接受 `--cuda`；在命令行手工调用时，直接选择对应的 CPU 或 CUDA 可执行文件。

## 8. 换成自己的任务

1. **确定分词、模板和形状**：选定分词器与模板标识字符串，固定 `vocab` 和 `seq`；训练、验证、评分、提示文件以及 RM/在线使用的 `CFG` 都要一致。先从一个小的 `--updates` 或 `--rounds 1` 开始验证链路。
2. **构造数据**：偏好数据按组放一正一负两条回答（task 4 与 task 5 各一条，同组两个 `candidate_index` 不能重复），共享相同提示；在线提示用 task 11 且留出上下文；单独留出 `DEV`/`SCORE`，不要把训练样本当留出集。真实文本需要你自己的分词与提示拼接；本框架只消费词元 ID。
3. **准备基座和配置**：`BASE` 用进度为 0 的策略纯权重；配置的 `steps` 要容纳计划的总更新步数或 `总轮数*epochs`。预算 `budget` 和批/序列形状要按实际硬件调整；主机微型配置只用于合成验证。
4. **训练并检查**：偏好训练先看 `--dev` 的 `validation`（准确性、平局、loss 与 gap），RM 用留出数据跑 `reward`，再以 `--rm` 接到在线 PPO/GRPO。保存每次命令的日志和输出文件；不要覆盖旧状态。
5. **保留边界**：偏好训练不与排序、混合监督、软蒸馏、向量头或 LoRA/NF4 组合；在线训练不能用 `generate` 的贪心/过滤轨迹或外部轨迹；KL 参考、RM 和基座一旦绑定就不能在同一状态链中替换；`--max-reward` 仅中止异常奖励而不改奖励；停止/中断后的可恢复点只有已保存的状态。合成套件验证的是这些机制与数值参考，不是你的业务数据质量；上线前请用独立留出集评估。

## 9. 源码与样例索引

- 配置和入口：[Argo/pt-micro.cfg](Argo/pt-micro.cfg)、[Argo/src/pt_runner.cpp](Argo/src/pt_runner.cpp)
- 数据格式与批处理：[Argo/src/pt_data.cpp](Argo/src/pt_data.cpp)
- 偏好对、RM 和奖励打分：[Argo/src/pt_pairs.hpp](Argo/src/pt_pairs.hpp)、[Argo/src/pt_preference.hpp](Argo/src/pt_preference.hpp)
- 在线计划、签名和恢复：[Argo/src/pt_online.hpp](Argo/src/pt_online.hpp)、[Argo/src/pt_policy.hpp](Argo/src/pt_policy.hpp)
- 采样与轨迹：[Argo/src/pt_sampling.hpp](Argo/src/pt_sampling.hpp)、[Argo/src/pt_generate.hpp](Argo/src/pt_generate.hpp)
- 导出与合成基座：[Argo/src/pt_export.cpp](Argo/src/pt_export.cpp)
- 夹具和套件：[Argo/tests/pt_pairs.py](Argo/tests/pt_pairs.py)、[Argo/tests/pt_online.py](Argo/tests/pt_online.py)、[Argo/tests/pt_generate.py](Argo/tests/pt_generate.py)、[Argo/tests/pt_suite.py](Argo/tests/pt_suite.py)
