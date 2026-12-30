# Argo 原生解码器使用指南

在 `Argo` 目录下运行。`argo.exe` 是单卡、固定形状、手写前反向的训练器。它只接收已分词的二进制语料。要直接处理文本，请使用[字节演示](README.md)。两者都不调用 Python；下文的参考验证和基准脚本是可选测试。

## 1. 构建与检查

Ubuntu 用户请先看[构建与验收指南](../UBUNTU.md)。下文使用 Windows PowerShell；Linux 从本目录调用 `./build/linux/argo`，训练参数和数据格式相同。

Windows x64、VS 2022 Build Tools（桌面 C++、Windows SDK、CMake 工具组件中的 Ninja）、带 cuBLAS 的 CUDA 12.6。[PEM16](../PEM16/README.md) 和 [Vela](../Vela/README.md) 已随仓库提供，需保留与 `Argo/` 同级的布局。主构建包含 SM 8.0 和 8.6 机器码，实机验证为 8.6。`WISH_CUDA` 可指定完整 Toolkit 根目录，若运行时 DLL 不可见，将其 `bin` 加入当前终端 PATH。

```powershell
.\build.cmd test
.\build\argo.exe --help
.\build\argo.exe plan --config compact.cfg
.\build\argo.exe plan --config nik120m.cfg
```

`plan` 不申请 GPU 显存，但运行程序仍需能找到依赖 DLL。前几行是配置签名、参数数、存储槽数、指令数、申请字节、峰值步骤、最大存活对象及预算余量。后面逐项列出名称、字节、对齐、闭区间、偏移和复用来源。`budget` 单位是字节，0 为不设上限。超限直接报错，不会自动缩短序列或改批量。要给驱动、库及其他进程留余量。

## 2. 从头训练和续训

这个 PowerShell 示例会在 `build` 下建一个独立试验目录，生成两份各 1,024 个词元的合成数据。它只演示流程，不评价模型质量。先训练 2 步，再恢复并追加 2 步。最后一行 `summary` 的 `start_step` 应为 2、`step` 为 4，最终快照在 `$job/b/step-4.argo`。改用自己的语料时，跳过生成数据的几行并替换 `$data` 中的路径；本例至少需要训练 265 个词元、验证 67 个，词元编号均须在 0–511 之间。

```powershell
$exe = ".\build\argo.exe"
$job = Join-Path (Get-Location) ("build/trial-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $job | Out-Null
$buf = [byte[]]::new(2048)
for ($i = 0; $i -lt 1024; $i++) { $buf[2*$i] = [byte](($i*37 + 11) % 256) }
[IO.File]::WriteAllBytes("$job/train.bin", $buf)
for ($i = 0; $i -lt 1024; $i++) { $buf[2*$i] = [byte](($i*17 + 5) % 256) }
[IO.File]::WriteAllBytes("$job/dev.bin", $buf)
$data = @("--config", "compact.cfg", "--train", "$job/train.bin", "--dev", "$job/dev.bin")
& $exe manifest @data | Set-Content -Encoding ASCII "$job/data.txt"
if ($LASTEXITCODE) { throw "manifest failed" }
$opts = @("--manifest", "$job/data.txt", "--eval-every", 2, "--eval-batches", 2)
& $exe train @data @opts --updates 2 --out "$job/a" --save-every 2 --perf "$job/steps.jsonl" --stop-file "$job/stop.request"
if ($LASTEXITCODE) { throw "training failed" }
& $exe train @data @opts --resume "$job/a/step-2.argo" --updates 2 --out "$job/b"
if ($LASTEXITCODE) { throw "resume failed" }
```

- **分片**：每个文件是连续的小端 `uint16`，没有头部。重复 `--train` 或 `--dev` 指定同一集合的有序分片。前片末词元必须等于后片首词元，交点只算一次。不要直接拼接互不相干的文件。训练和验证分开只读映射，加载时扫描词元范围、长度和边界。
- **身份**：`manifest` 不创建解码器。首行是 `argo-data-v1 vocab=…`，其后依次列出集合、从 0 开始的分片编号、原始字节数和小写 SHA-256。清单不含绝对路径。为已知正确的语料生成一次，保留该清单；训练时用 `--manifest` 严格核对，不要每次重建基准。可选 UTF-8 BOM，支持 LF 和 CRLF。不传时仍会检查格式和范围，并用有序长度及内容的 FNV-64 指纹比对续训身份；该指纹不是加密校验。
- **更新**：每次读取 `batch × seq × accum + 1` 个词元，目标右移一位；只在完整更新成功后推进 `batch × seq × accum`。各序列独立进行因果注意力。剩余目标不足一次时以 `exhausted` 结束，不循环或补齐。`--updates` 是本次最多追加的更新数，不能越过配置的 `steps`。
- **评估**：同时提供 `--dev`、正数 `--eval-every` 和 `--eval-batches`。按绝对步号触发，每次从验证集起点读取可用完整微批，不推进训练游标。验证不足时记录实际批数与耗尽标记。续训即使关掉评估也要保留原有 `--dev` 列表。
- **保存**：不传 `--out` 不写快照；传入时目录必须不存在。`--save-every N` 指定中途间隔，正常结束、到达上限、停止或耗尽时还会保存最后一个未保存的完整状态。文件名为 `step-<绝对步号>.argo`。每次续训用新目录。
- **停止**：在另一个终端创建传给 `--stop-file` 的独立标记。程序只在完整更新边界检查，不删除文件。若启动前已存在且仍有步数可运行，可保存第 0 步；这种情况下用实际生成的文件名恢复。不要将训练输出指向其他项目的运行目录。
- **指标**：标准输出为每行一个 JSON 对象，包含 `step`、`eval`、`save`、`summary` 等事件。`--perf` 独占新建逐步性能日志。`--warmup-steps` 只从本次吞吐统计排除前几步，不改变学习率。`peak_bytes` 是本进程规划并实际申请的设备缓冲区大小，不是整卡占用。

## 3. 配置与适配

每行 `key=value`，`#` 开头为注释。未知键、重复键、非法值和不支持的形状均拒绝。先复制最接近的配置，修改模型尺寸，执行 `plan` 再用小样本更新。

| 配置 | 层数 / 宽度 | Q / KV 头 | FFN / 词表 | 批量 × 长度 × 累积 | 用途 |
|---|---:|---:|---:|---:|---|
| [tiny.cfg](tiny.cfg) | 2 / 128 | 2 / 1 | 320 / 256 | 2 × 65 × 1 | GQA、梯度与尾块对照 |
| [compact.cfg](compact.cfg) | 3 / 192 | 3 / 3 | 448 / 512 | 1 × 33 × 2 | 等头数 MHA、跨片续训 |
| [nik120m.cfg](nik120m.cfg) | 16 / 768 | 12 / 4 | 2048 / 36864 | 3 × 8192 × 1 | 129,002,240 参数整模 |
| [nik120m-b4.cfg](nik120m-b4.cfg) | 16 / 768 | 12 / 4 | 2048 / 36864 | 4 × 8192 × 1 | [四批实测与换卡指南](AMPERE.md) |

- `layers` 为 1–1024；`width = heads × 64`，`kv_heads` 为 `heads` 的正因数。当前 Vela 限制为 `heads ≤ 12`、`seq ≤ 8192`，批量取决于[网格和元素索引](../Vela/include/vela/limits.hpp)，训练端还检查前馈大小和显存预算。`vocab` 与 `ffn` 为 8 的正倍数，词表最多 65,536。底层索引和大小运算另有溢出检查。后端能力见[统一定义](src/capabilities.hpp)，不能只放宽配置校验就认为内核支持了新形状。
- `chunk` 为 1 到 `batch × seq`，表示每次词表投影处理的行数；不要求整除，不裁剪词表。`keep` 为 0 到层数，保存前 `keep` 层的注意力输出与 LSE；其余层反向时重算。`full=1` 保留全部层激活，要求 `keep=layers`，省略 `keep` 时自动补齐。大模型先看预算。
- `accum` 默认 1，多个微批求均值再按全模型梯度范数裁剪。`steps` 是总步数，`warmup` 是学习率预热步数，之后余弦衰减至峰值的 10%。预热等于总步数时没有衰减段。改变有效批量需按目标词元数重新制定调度，不会自动换算。
- 默认 `lr=1e-4`、`decay=0.01`（矩阵衰减，向量不衰减）、`clip=1`、`beta=0.5`、`rho=0.98`、`opt_eps=1e-9`、`seed=2026`、`eps=1e-6`、`theta=10000`。原生解码器用 PEM16；AdamW 对照在字节入口。

## 4. 接入代码与存档契约

[Config 与 Decoder](src/decoder.hpp) 是固定形状接口。`update` 的输入至少有一次完整更新的目标数加一，`evaluate` 至少有一个微批的目标数加一。`weights()`、`gradients()`、`state()` 返回有序的设备内存借用视图，不能自行释放或在模型销毁后使用。模型内部使用一条非阻塞 CUDA 流，不支持并发调用。

现有结构使用带权 RMSNorm、Q/K 按头归一化、RoPE、因果注意力、SwiGLU 和共享输入输出嵌入。权重、激活和梯度为 BF16，矩阵乘法和关键归约用 FP32 累加。词表投影按行分块，以 FP32 合并各块权重梯度，再和输入嵌入梯度合并。同一个共享参数只更新一次。

同一架构换尺寸只需调整配置。要增加不同的层结构：

1. 在[模型构建器](src/decoder.cpp)中用 `param` 登记参数、共享关系和初始化，按需要用 `reserve` 或 `temp` 声明存储。
2. 为新增算子实现前向和反向，用 `emit` 标明读写集合。计划构建时检查先读后写，[张量视图](src/tensor.hpp)检查类型和切片，[规划器](src/layout.hpp)按闭区间、对齐和复用关系计算偏移。当前视图是连续二维表示，高阶维按算子约定展平。
3. 若变更参数语义、顺序或更新规则，更新[签名版本](src/config.cpp)，补充同权重数值、重算和恢复测试。不要把模型名判断加进[训练循环](src/runner.cpp)。原生入口没有动态图、自动微分、多卡或 CUDA Graph 捕获。

- 不指定 `--init` 或 `--resume` 时原生随机初始化。`--init` 仅接受签名 `argo.weights.v1`、步号和游标为 0 的有序 BF16 权重，开始新调度并使用空优化器状态；示例写入器见[基准脚本](tests/benchmark.py)。导入时检查名称、顺序和字节数，不携带完整架构语义，调用者需确认维度和配置匹配。
- `--resume` 恢复完整状态，与 `--init` 互斥。配置签名包含模型、重算、优化器、种子和调度，排除纯分配限制 `budget`。参数按注册顺序保存，随后每组保存 PEM16 状态和残差。确定性舍入按矩阵优先、向量随后分组，用种子、组序号和绝对步号重建。全局目标游标可定位到分片及片内位置。
- [快照实现](src/snapshot.cpp)使用 `ARGOSNP1` 版本头、有序命名块和末尾 SHA-256。先排他写入同目录临时文件并刷盘，再以不替换已有目的文件的方式发布。恢复先校验签名、元数据、长度和摘要，再复制至设备并复核；失败直接退出。不能加载 PyTorch、旧字节模型或其他项目的正式训练存档。

[验收结果与复测命令](VALIDATION.md) · [项目首页](README.md)
