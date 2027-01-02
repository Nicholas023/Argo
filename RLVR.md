# Argo · PT20 可验证奖励强化学习（RLVR）

[操作手册](TRAINING.md) · [PPO、GRPO 与奖励模型](ALIGNMENT.md) · [合成验收](Argo/tests/pt_rlvr.py)

**如果正确答案能列出来，就可以跳过奖励模型。** 让模型看题、自己作答，再用独立答案表判分：完整命中任一标准答案得 1 分，否则得 0 分。`--rlvr` 决定如何打分，`grpo` 或 `ppo` 决定如何更新策略。它们不是三种互斥的算法。

| 场景 | 选择 |
|---|---|
| 分类、选择题、唯一答案或少量等价答案 | `grpo ... --rlvr KEY`，同题采样多次，在组内比较 |
| 需要价值估计，或每题只采一个回答 | `ppo ... --rlvr KEY`，另有可训练的价值模型 |
| 开放式写作、风格等不能穷举答案的偏好 | 沿用 [奖励模型流程](ALIGNMENT.md)，以 `--rm MODEL` 代替 `--rlvr KEY` |

两种奖励来源必须且只能选一个。RLVR 不加载、不分配奖励模型，也不需要外部服务。这里比较的是**完整回答的词元 ID**，不自动提取最后一行、理解数学等价式、忽略空格或执行代码。需要过程推理再核对最后一个数的任务，不能直接当作只比最终答案。

## 1. 先跑通微型示例

在同时包含 `Argo/`、`Vela/`、`PEM16/` 的仓库根目录操作。先按[主手册](TRAINING.md)准备编译环境。下面两组命令只选一组。使用新的输出目录 `runs/vr01`，不要覆盖同名文件。只想自动验收时，执行到 `--case PT20` 即可。

### Windows CMD

```bat
call pt-host.cmd verify
set "ARGO_PT_HOST_DIR=build/pt-win-host"
python -B -X utf8 Argo/tests/pt_suite.py --case PT20

set "PT=build\pt-win-host\argo_pt_cpu.exe"
set "CFG=Argo/pt-micro.cfg"
set "RUN=runs/vr01"
python -B -X utf8 Argo/guide_data.py rlvr "%RUN%"
build\pt-win-host\argo_export.exe make-old --config "%CFG%" --kind weights --out "%RUN%/base.weights"
"%PT%" grpo "%CFG%" "%RUN%/quiz.pt" --init "%RUN%/base.weights" --rlvr "%RUN%/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 2 --out "%RUN%/g2.state" --export "%RUN%/g2.weights"
```

### Ubuntu Bash

```bash
ninja -f pt-linux.ninja -j1
export ARGO_PT_HOST_DIR=build/pt-linux
python3 -B -X utf8 Argo/tests/pt_suite.py --case PT20

PT=build/pt-linux/argo_pt_cpu
CFG=Argo/pt-micro.cfg
RUN=runs/vr01
python3 -B -X utf8 Argo/guide_data.py rlvr "$RUN"
build/pt-linux/argo_export make-old --config "$CFG" --kind weights --out "$RUN/base.weights"
"$PT" grpo "$CFG" "$RUN/quiz.pt" --init "$RUN/base.weights" --rlvr "$RUN/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 2 --out "$RUN/g2.state" --export "$RUN/g2.weights"
```

`PT20` 成功时显示 `passed [20] failed [] missing []`。它使用自己的临时目录。后续手动示例中，[示例生成器](Argo/guide_data.py) 写出四道奇偶题。提示 `[1,8]` 要求回答一个偶数 ID，`[1,9]` 要求一个奇数 ID，且都不能回答结束符 `2`。例如第一题回答 `[4]` 得 1，回答 `[5]` 或 `[2]` 得 0。`make-old` 创建的只是合成基座，示例验证程序行为，不代表真实任务效果。

## 2. 续训或改用 PPO

沿用刚才的终端变量。第一次 `online` 日志里的 `base_sha256` 是初始纯权重文件的 64 位小写摘要。下方 Windows 命令执行前，先把 `HEX` 替换成这个值。不要使用 `g2.state`、`g2.weights` 的摘要或 `before` 张量指纹。

Windows CMD：

```bat
set "BASE_SHA=HEX"
"%PT%" grpo "%CFG%" "%RUN%/quiz.pt" --resume "%RUN%/g2.state" --base-sha "%BASE_SHA%" --rlvr "%RUN%/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 2 --out "%RUN%/g4.state" --export "%RUN%/g4.weights"
"%PT%" ppo "%CFG%" "%RUN%/quiz.pt" --init "%RUN%/base.weights" --rlvr "%RUN%/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 4 --kl 0.1 --reference "%RUN%/base.weights" --out "%RUN%/p4.state" --export "%RUN%/p4.weights"
```

Ubuntu Bash：

```bash
BASE_SHA=$(sha256sum "$RUN/base.weights" | cut -d " " -f 1)
"$PT" grpo "$CFG" "$RUN/quiz.pt" --resume "$RUN/g2.state" --base-sha "$BASE_SHA" --rlvr "$RUN/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 2 --out "$RUN/g4.state" --export "$RUN/g4.weights"
"$PT" ppo "$CFG" "$RUN/quiz.pt" --init "$RUN/base.weights" --rlvr "$RUN/quiz.rlvr" --limit 1 --eos 2 --seed 2026 --group 4 --epochs 2 --rounds 4 --kl 0.1 --reference "$RUN/base.weights" --out "$RUN/p4.state" --export "$RUN/p4.weights"
```

第一条训练命令在原来的两轮后**追加两轮**，最后应看到 `saved` 的 `round=4`。第二条从同一基座另起 PPO 实验，不读取 GRPO 状态。示例用原始基座作为固定参考；仅当 `--kl` 大于 0 时才提供 `--reference`。不需要 KL 时同时去掉这两个选项。

- `--out` 写完整状态，含优化器及进度；仅在一次命令成功完成后使用该档续训。`--export` 只写策略权重，用于开始新任务，不保留训练进度。
- 恢复须保持算法、后端、基座、配置、提示、答案表、参考权重、种子、分组、采样和目标参数一致。改题、改答案或从规则切换到奖励模型时，请用纯权重 `--init` 新开实验。
- 累计轮数乘 `epochs` 不得超过配置的 `steps`。微型配置 `steps=12`，每轮 2 个 epoch 时最多 6 轮。不要修改 `steps` 强行恢复。

## 3. 换成自己的题目

准备 UTF-8 JSONL，每行是 `[题号, 提示词元列表, [可接受答案列表, ...]]`，无表头、无空行。先用与模型一致的分词器和提示模板转换为 ID。**不要把标准答案拼进提示，也不要在答案里写 EOS。** 这是 `pack_pt.py --rlvr` 专用的三字段输入，普通六字段格式不变。

例如在第 1 节的目录里新建 `runs/vr01/tasks.jsonl`：

```jsonl
[701,[1,8],[[4],[6,7]]]
[702,[1,9,3],[[5]]]
```

第一题接受 `[4]` 或 `[6,7]`。若结束符是 `2`，生成 `[6,7,2]` 得 1，`[6,2]`、`[6,7,8,2]`、立即结束或未生成结束符均得 0。下面示例把这份数据编成一对文件，并用新的输出名跑一轮。

Windows CMD：

```bat
python -B -X utf8 Argo/pack_pt.py "%RUN%/tasks.jsonl" "%RUN%/tasks.pt" --rlvr "%RUN%/tasks.rlvr" --vocab 64 --seq 12 --tokenizer-id demo-tokenizer-v1 --template-id answers-v1 --termination eos --limit 4 --eos 2
"%PT%" grpo "%CFG%" "%RUN%/tasks.pt" --init "%RUN%/base.weights" --rlvr "%RUN%/tasks.rlvr" --limit 4 --eos 2 --group 4 --rounds 1 --out "%RUN%/tasks.state"
```

Ubuntu Bash：

```bash
python3 -B -X utf8 Argo/pack_pt.py "$RUN/tasks.jsonl" "$RUN/tasks.pt" --rlvr "$RUN/tasks.rlvr" --vocab 64 --seq 12 --tokenizer-id demo-tokenizer-v1 --template-id answers-v1 --termination eos --limit 4 --eos 2
"$PT" grpo "$CFG" "$RUN/tasks.pt" --init "$RUN/base.weights" --rlvr "$RUN/tasks.rlvr" --limit 4 --eos 2 --group 4 --rounds 1 --out "$RUN/tasks.state"
```

`tasks.pt` 是只有提示的 `ARGOPT01` 语料（role 11、全零监督权重）；`tasks.rlvr` 是独立的 `ARGOVR01` 答案表。答案表绑定整份提示语料的内容摘要，包含顺序、题号、词表大小、序列长度、分词器与模板描述摘要。加载时先核对这些信息，采样结束后才按题号判分。描述字符串不会替你验证真实词表的含义。原始 JSONL、答案表和包含提示及生成内容的日志都应按训练数据保护。

| 打包时选择 | 什么算完整回答 | 示例用途 |
|---|---|---|
| `--termination eos`（默认） | 必须以指定 EOS 结束，去掉最后一个 EOS 后精确比对。每个答案都要同时给 `--limit` 与剩余上下文留出一位 EOS。 | 可变长度短答 |
| `--termination fixed` | 恰好生成 `--limit` 个非 EOS 词元，完整匹配才得分。刚好用完上下文也算完整；中途 EOS 得 0。 | 单词元分类、固定长度编码 |

`--termination` 只用于打包；`--limit`（1–8192）和 `--eos` 必须在打包时指定，并与训练端一致。题号是唯一的无符号 32 位整数。每题接受 1–256 个不重复的非空答案；所有 ID 在词表内。整份答案表不超过 128 MiB、总答案数不超过 200 万。新增文件要用不同的新路径。

## 4. 判断训练是否有效

1. `online`：确认 `rlvr_sha256` 和打包时打印的摘要一致，`termination` 正确，`reward_sha256` 为空。只有使用奖励模型时后者才有值。
2. `trajectory`：逐项看 `sample_id`、`prompt`、`actions[].id`、`stop` 和 `reward`。判分只看本次生成部分；PPO 按本回合最终得分计算，规则模式下即便超时也没有未来价值补偿。
3. `round`：`correct / attempts` 是**本轮生成回答**的命中率，等于 `mean_reward`，不是独立测试集准确率。`before` 与 `after` 比较策略权重，`step` 只在实际更新时前进。
4. GRPO 看 `flat_fraction`：若每组全对或全错，组内没有相对优劣。未启用 KL 和熵项时不会更新策略。先检查答案编码、结束符和难度，再考虑增加同题采样数或先做[监督微调](SUPERVISED.md)。随机基座在第 3 节的短答题上可能全错。

GRPO 的 `--group` 至少为 2，PPO 至少为 1；都不能超过 256 或 `batch × accum`。在线训练固定为无过滤、温度 1 的随机采样。`--max-reward` 在 RLVR 下不得小于 1。更多参数和显存限制见[在线训练说明](ALIGNMENT.md)。真实规模使用按[主手册](TRAINING.md)构建的 `argo_pt` 和匹配的配置及基座；本章的微型 CPU 合成结果不是设备性能或真实模型效果证明。
