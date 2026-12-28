# 本地 RSI Agent 的候选实验

本页记录原有实验和策略。新运行采用 [RFC 0014](binding-evidence.md) 的 `rsinfra.experiment.v2`。重放需保留完整实验目录，旧版记录缺少新验证字段。受控晋升测试与实际计时仍分开。

[Qwen3.5 权重与输入](../examples/qwen35/README.md) · [融合契约](qwen35-fusion.md) · [Agent 入口](../examples/qwen35/rsi_agent.py) · [生成策略与门槛](../examples/qwen35/rsi_policy.py)

当前实现针对 `Qwen/Qwen3.5-0.8B` 文本模型的单行 CPU Decode。Agent 读取观测，生成受限制的 MLIR 变体，在私有执行器完成构建、校验和配对测量，决定是否采用候选。它不访问外部生成服务、不下载权重、不写回默认绑定，也不负责发布。

## 运行和重放

在仓库根目录执行。`MODEL` 是[固定官方快照](../examples/qwen35/README.md#复现)的路径。`uv` 首次运行需要获取脚本中的依赖，缓存就绪后可附加 `--offline`。真实权重全量回归在 Apple M5 上需数分钟。

```bash
out=$(mktemp -d)
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" --output "$out/first"
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" \
  --replay "$out/first/experiment.json" --output "$out/replay"
uv run --no-project --python 3.12 examples/qwen35/test_rsi.py
```

默认从[已有实验摘要](../examples/qwen35/rsi_observations.json)起步。已有融合证据时可改用 `--history build/fusion`，直接读取 `confirmed/result.json` 与 `rounding.json`。`--proposal`、`--replay`、`--history` 三者互斥。只验一个提案可以用以下命令。

```bash
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" \
  --proposal "$out/first/trial-3/proposal.json" --output "$out/single"
```

示例中的 `trial-3` 对应本次 Apple M5 轨迹。编译器或机器不同，搜索可能提前停止。读取 `experiment.json` 的 `record.attempts` 可核对生成顺序和每轮状态。每次必须指定新的输出目录，以保留旧证据。

## Agent 能改什么

唯一站点是 `decoder.layers[*].linear_attention.update_readout`，对应 18 个共享调用。契约 `qwen35.update_readout_fp32@1` 接受连续、64 字节对齐的 FP32 衰减状态、K、校正向量和 Q，返回不覆盖输入的新状态和读出乘积。两个输出必须互不重叠，读出前后的规约顺序和舍入规则保持原样。未融合的 `split.update_readout@1` 为回退基线，`fused.update_readout@1` 是变换起点。

- 允许的提案来自 `rsi_policy.proposal(axis, tile)`。`head` 的 tile 可选 2、4、8，`key` 可选 16、32、64。Agent 用 IREE MLIR bindings 构造受限的 `transform.structured.tile_using_for` 配方，在可信模板上重放，确认 `scf.for` 包围严格舍入的 `linalg.generic`。每个新实现有自己的 Registry ID 和实际全模型绑定。
- `counterexample` 只允许参数 0。该负例把先舍入的 `math.fma(K,C,+0)` 改回普通乘法，复现旧编译器将乘法及状态加法收缩后的误差。该分支永远不能入选。如果数值检查未按预期拒绝，策略保守停止。
- 规则读取历史错误和中位耗时。出现舍入反例时先检查负例。如果负例被拒且上一版融合慢于基线，沿 K 轴按 32 行分块。遇到多个编译 dispatch 定义时，把相同的 tile 数据量改为按 4 个连续 head 分块。最多三次，完成一次合格候选的计时后停止。没有任意算子生成、开放式搜索或在线学习。

## 验证和选择

候选进入私有 MLIR 副本与独立请求缓存。先用 18 个真实层输入的副本校验 ABI、结果、别名和只读性，再检查整模单步。随后对照独立 HF 模型的 22、37、80 行提示，逐步比较 logits、第 0 层线性注意力和第 3 层全注意力的输出，以及 28 个 greedy token。分解与候选每步的全部状态必须相同，每条请求最后的 48 个状态张量还要对照 HF。另以固定 token 继续 96 步，从 22 行推进到 118 行，核对每步 logits、所有状态、旧前缀不变和实际执行次数。所有同路径数值检查沿用 `torch.equal`。连续段只比较两种执行器。失败时保留原因，不给失败候选写性能成绩。

通过验证后，无 profiler 地交替测 A/B。子图以 18 层真实输入为一组，预热 5 轮、重复 32 轮，包含调用及 DLPack 交接。整模用相同 37 行前缀和第一步输入，预热 3 轮、重复 12 轮。编译、校准、差分和采样不计入稳态。所有样本须为正数、有限且成对完整。预设条件如下。

| 条件 | 最低中位延迟降幅 | 最低配对胜率 |
|---|---:|---:|
| 18 层子图 | 5% | 75%，至少 24/32 |
| 整模单步 | 3% | 75%，至少 9/12 |

只在两项均通过时切换当前实验对象的执行器引用。切换后以保留的独立前缀再验一次，若状态、结果或实际调用不符则回退。最终使用实际选中的执行器跑一步，`active_calls` 必须包含 18 次对应绑定。实验不会修改其他请求或长期配置。受控测试仅为检查正向分支提供构造的时间样本，实际执行同一套 MLIR 与 IREE，并用错误缓存检查回退。

## 证据与风险边界

`trial-N` 保存 JSON 提案、生成的 `payload.mlir`、适用时的 `transform.mlir`、完整绑定、编译中间结果与单次结果。`experiment.json` 保存模型 revision、六份文件摘要、工具链和源文件摘要、CPU 与线程、提案来源、输入 ID、输出、实际调用、原始样本和门槛判断。`--replay` 校验记录摘要、环境、候选身份、变换摘要与原决策，再按同样策略重建、重验和重新测量。`reproduced` 比较生成 IR、绑定、用例和连续状态记录，不要求计时或入选结论相同。

只解析有上限的 JSON。提案字段必须精确匹配固定契约与参数集合。重放时从当前可信源码生成，不加载记录关联的可执行文件、脚本或任意 MLIR。摘要用于发现意外修改，不能证明记录来自可信发布者。构建与试跑共享本机 Python 进程，仅面向受控模板，不能隔离任意不可信 native 代码。

本机实验中 `key32` 产生两个编译 dispatch 定义，超过既有适配器支持范围。`head4` 只有一个定义，但 16 个 head 需要执行四次该定义。它通过了数值验收，未通过性能条件，因此继续使用 `split.update_readout@1`。这些数据不代表 H20 性能。

| Apple M5 的 CPU 中位耗时 | 首轮基线 / 候选 | 独立重放基线 / 候选 | 每轮胜数 |
|---|---:|---:|---:|
| 18 层子图一组 | 2.055 / 10.361 ms | 2.142 / 10.730 ms | 0 / 32 |
| 相同前缀的整模单步 | 1118.384 / 1129.581 ms | 1115.658 / 1127.114 ms | 3 / 12 |

复测的 `reproduced` 为真，两次均确认最终绑定实际执行 18 次基线调用。不同输出目录会进入 VMFB 调试信息，因此重放检查的是生成 IR、绑定和正确性记录。此次两个 VMFB 内的 ELF 机器码段也一致。
