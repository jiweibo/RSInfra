# RFC 0012 · 完整前缀命中与推测验收

[RFC 0021](model-families.md) 把 `prefix.longer@1` 的固定槽数改为 `prefix.longer@2` 的完整性布尔量。Store 按实际页表与替换槽逐项检查，原 Qwen 的验收数量保持 48。

[RFC 0019](speculation.md) 在保留本文 greedy 验收的基础上增加独立候选生成、路径掩码、单项随机验收和消费回执。

[RFC 0016](multi-lora.md) 在缓存身份的权重项加入有效参数版本。`None`、不同适配器和同名新版本不得共享旧前缀，分支和显式 pin 也需检查实际归属。

当前 [RFC 0014](binding-evidence.md) 定义 v2 证据格式、真实站点检查与重放入口。旧版结果继续由原版本检查，不能作为新版实调凭据。

当前规则与发布行为以 [RFC 0013](rule-publication.md) 为准。试算与重放必须经 Session 准入，取消会同步更新等待队列和历史。

**P1 规范与确定性参考**　[Issue #7](https://github.com/jiweibo/RSInfra/issues/7) · [共同术语与接口图](storage.md) · [逐轮调度表](scheduling.md) · [计划与依赖](execution-plan.md) · [模型入口](model-ir.md) · [状态组](state-ir.md) · [Engine 步骤](engine-ir.md)

## 1. 设计目标

命中一个共享前缀和接受一段草稿都要回答同一个问题。给定下一次输入的位置 p，是否能为它提供同一目标模型、同一数值约定下**已经处理前 p 行**的全部 48 个状态？只命中 K/V、只知道字符串长度或只保留试算终态，都不足以推出该结论。本轮支持精确前缀快照、确定性 greedy 验收和从旧快照重放。没有独立 draft 网络、树形候选、随机拒绝采样或概率分布等价性证明。

## 2. 可共享的最小对象

[Session](../examples/qwen35/prefix_spec.py) 建立本进程内的版本化 `History`，只有已成功发布的序列可以 `remember`。命中需要以下全部条件，任意不兼容就选择更短的完整快照或从零开始。

| 字段 | 表示与单位 | 要求 |
|---|---|---|
| 模型 | `model.digest` | Model IR 导出摘要相同，含算子契约、状态声明和非形状常量 |
| 参数 | 已验证 checkpoint revision，运行中为同一模型持有的权重对象序列 | 保持内容只读，重载或变更必须建立新代际。不把内存身份持久化 |
| 位置和输入 | 纯文本零起点、因果 mask、完整 token ID 元组 | 比较实际前缀 ID，不能只比长度。位置、模态和可见性不同需新契约 |
| 存储与状态 | `storage.mlir` 摘要、`qwen35.stage@1` 和 Store 的完整 pin | 要求相同布局、设备与 24 组状态，所有槽在同一位置。无法转换的页表不跨 Store 复用 |
| 数值与切分 | Plan 的版本、绑定、BF16/FP32 规则、各次已提交输入行数 `cuts` | `sum(cuts)=c`，命中点必须在已验证切分边界上。禁止将 `[4,3,3]` 的结果直接当成 `[10]` 的结果 |
| 可选预测 | `prediction` 是已读出末行的 greedy ID | 用于检验下一位置，未读出时为 `None`。可继续普通已知输入，不能虚构验证首行所需分布 |

[实际 MLIR](../examples/mlir/prefix-spec.mlir) 的 `@compatible` 合取模型、参数、位置、布局、状态和数值策略六个谓词。`@longer(length,matched,best,slots,identity,same_cuts)` 只在完整、精确且严格更长时替换候选。运行时遍历已保存的有限快照，查找成本与记录数和前缀比较长度成正比。只在最后选中的快照上增加引用。返回 `(child_view, remaining_tokens)`，子序列长度继承 c、版本从 0 开始。匹配表按插入顺序淘汰，默认最多两条；重复保存同一个键不多占引用。关闭原序列或淘汰只释放相应引用，其他读者保留页与独立的固定状态视图。精确比较便于复核，代价是没有大规模 radix 索引的查询效率。

## 3. 草稿、目标与决定

`draft[0:k]` 是待验证的外来 token，`0<k≤4`。`target` 为固定的 Qwen3.5 `@extend`。基础快照长度为 c，上一末行预测 `g[-1]` 已知。一次试算实际输入 k 行，取 `readouts=[0,…,k−1]`，返回每行后的预测 `g[i]`。第 i 个草稿与 `g[i−1]` 比较，不用自身之后的输出检验自己。`@compare` 在 MLIR 中折叠一个匹配前缀，初始 `(accepted,open)=(0,true)`。以下摘自可执行规则。

```mlir
%same = arith.cmpi eq, %draft, %target : index
%take = arith.andi %open, %same : i1
%inc = arith.addi %accepted, %one : index
%count = arith.select %take, %inc, %accepted : index
return %count, %take : index, i1
```

`@resolve(base,trial,accepted,cancel,can_replay)` 以 `index` 表示输入行数或位置，以 `i1` 表示能力与决定，返回 `(publish_terminal,replay_rows,end,emit_next)`。下表令 `a=accepted`。`emit_next` 仅表示允许在恢复成功后确定下一输入，尚未向客户端发送。

| 条件 | 试算处理 | 可见状态 | 下一步输入及开销 |
|---|---|---|---|
| `a=0` | 整体丢弃 | 仍为 c，保持版本 | 取旧预测作为修正输入。计 k 行 |
| `0<a<k`，仅有终态且可重放 | 整体丢弃，保留基础快照和前 a 个 ID，另轮准确重放 | 重放成功才一次到 `c+a` | 使用重放末行的预测作为修正输入。两次分别计 k、a 行 |
| `0<a<k`，无法重放 | 明确 `rejected`，不发布 | 仍为 c | 无新输入。计 k 行，调用方可退回正常 target 步骤 |
| `a=k` | 发布完整终态 | 到 `c+k` | 最后一行预测是额外 token，下一步才计算它。计 k 行 |
| 活跃调用中取消、决策失败、设备失败 | 取消使 epoch 失效，未决结果丢弃，失败不自动重试 | 不得从失败的终态续跑 | 不产生可见输入，已发射按实际行数计费 |

若未来有第 a 步的准确 GDN 中间检查点，且各层 KV 前缀、数值顺序、输入和基础版本都与该切分兼容，可考虑直接恢复。当前禁止通过改元数据或只裁 K/V 绕过检查。`Trial` 只允许一个单独的在途提案。等待时使用同一个 `Trial.tick` 重新尝试，只有额度足够才能发射。`cancel=True` 表示发射后的取消决定，单独的等待队列撤销与活跃决定不可混用。外部使基础 view 失效后，原提案被拒绝，应销毁过期提案并从有效历史重建。这里没有自动迁移或并行草稿。

该协议定义目标验证所用的**具体切分**。接受的 ID 按试算行的目标预测决定，增量状态按已接受输入的重放结果恢复。如果要求和另一种逐 token 算法生成的完整序列一致，还需额外证明不同切分下每个接受点的预测等价，或逐行重验。相同设备、相同切分仍要求逐元素相等。

## 4. 同一批输入如何贯穿四份规范

下面延续 [RFC 0010](scheduling.md) 的 13 页、每页 4 行、每轮预算 4。测试用真实提示，前 10 轮为 A 的 4+3 与 B 的 8×4。页表各项按 pool 中的页号表示，所有 bank 共享同一索引。`c/v` 表示已计算长度/版本，C 的快照 pin 由 A 建立。表中的 Graph 只指解释器的守卫，不代表实际图提交。

| 轮 | 输入和读出 | 临时页与决定 | 提交后，空闲页数 |
|---|---|---|---|
| 11 | `[11316,13,357,279]`，位置 `[7,8,9,32]`，段 `[0,3,4]`，读 `[2,3]` | A 占 10、11，B 占 12。B 取消，丢弃 B 的结果，A 的末行预测 248046 | A 10/3，B 32/8 且 epoch 2，F=2 |
| 12 | C 命中 A 的 `[4,3,3]`，再输入 `[3618]`，读 `[0]` | C 从 `[0,10,11]` 分支，尾页写到页 1，预测 314 | C 11/1，A 未改，F=1 |
| 13–14 | 待试算 4 行 | 第 13 轮缺页，关闭 B 释放 8 页。第 14 轮临时额度 3，两轮都未发射 | C 11/1，F 先 1 后 9 |
| 15 | `[314,220,17,42]`，位置 `[11,12,13,14]`，读四行 | 使用页 2、3。首两项吻合，第三项不符，试算到 15 后丢弃 | C 11/1，F=9，无输出 |
| 16 | `[314,220]`，位置 `[11,12]`，读 `[1]` | 页 2、3 以新代际复用，发布 48 个槽。旧页 1 释放 | C 13/2，F=8，下一输入 16 |
| 17 | C 输入 `[16]`，读 `[0]` | 页 1 作新尾页，预测 15 | C 14/3，F=8 |
| 18 | A 独立输入 `[248046]`，读 `[0]` | 复制尾页到页 3，预测 198。旧快照仍有 pin | A 11/4，F=7 |

最后淘汰索引并关闭 A、C，F 回到 13。第 15 轮的已计算行数为 4、读出为 4、接受为 2、本次实际提交为 0。第 16 轮额外计算 2 行、读出 1 行、实际提交 2 行。整个调度累计 52 个目标行，18 轮中 2 轮延期，16 次 `@step` 各调用一次模型，15 条序列成功发布，另有取消 B 和试算 C 两条丢弃。第 11 轮后额外用 B 原快照做一次独立的只读续跑探针，验证下一步和 48 槽，不计入调度预算且不发布。

## 5. 验证边界与命令

[verify_flow.py](../examples/qwen35/verify_flow.py) 从固定快照导入真实 `Qwen/Qwen3.5-0.8B`，复用 RFC 0006 的 packed 程序和 RFC 0008 的步骤，版本与依赖见[环境说明](../examples/qwen35/README.md#复现)。`@step` 和 `@extend` 的内容摘要必须与前序基线一致。逐请求检查可见 logits、greedy ID、每次发布的 48 个状态和下一步。HF 仅接收实际提交的输入，另克隆缓存验证试算预测。旧独立执行器提供末行及状态对照。固定失败样例用独立目标执行产生前两个草稿，再故意给出一个错误的第三项。该操作只构造输入，不计入目标工作预算。

CPU arm64 与单张 NVIDIA H20 均完成本轮真实权重差分。模型文件 SHA-256 为 `4280a2653039643747783ef617b8720b6cd9c5cf46789eeaee87767bdda6aae3`，步骤为 `413b5af74c49ccc9c87be8ef41be3b1ee58f66ce98523d14265aa695c59f4371`。每次均记录 101 个实际模型调用点，3+1 的 24 次 MLP 输入为 `[4,1024]`。`trace-replay` 在第 12、17、18 轮成立，其余 13 次发射为形状或容量失配。模型和状态拷贝走原生 eager，未运行 CUDA Graph 或原生分页 attention。

### 实测证据与边界

| 检查 | CPU arm64 | H20，CUDA 13.0 | 能够说明的结论 |
|---|---|---|---|
| 四层联动，固定切分 | 18 轮，15 次发布 | 18 轮，15 次发布 | 两端分别与同设备独立执行器及 HF 对照，每次 48 个状态相等，读出 logits 最大绝对差 0，greedy ID 一致 |
| 试算 4 行并接受 2 行 | 修正 ID 16 | 修正 ID 16 | 试算的四行预测另与 HF 比较，原状态未变，重放后 C 和父序列 A 均能独立续跑 |
| [只裁 KV](../examples/qwen35/check_prefix.py)，独立长度 8 的反例 | 下一步最大绝对差 11.375 | 下一步最大绝对差 11.390625 | K/V 相等，18 个窗口和 18 个递归槽错误。重放后下一步差值 0 |
| [整段 11 行与 8+3](../examples/qwen35/explain_cut.py)，另测 | 末行最大绝对差 0.1484375 | 末行最大绝对差 0.125 | 固定相同投影输入仅改变分块归约即可复现第 0 层矩阵差异。缓存键不能抹掉切分信息 |

两个反例单独运行，不计入上面的 18 轮。相同切分逐元素一致没有放宽为容差比较。真实设备的四层用例执行部分接受，零接受和全部接受由缩小模型另测。干净 CPU 导出也复测了 RFC 0008 的 36 步连续存储路径，逐步记录与基线相同。

### 复现

```bash
# 已按仓库说明构建 MLIR 21.1.8 的 rsi-opt，先做无权重验证
MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt" bash examples/check.sh cpu
ctest --test-dir build/native --output-on-failure
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace
uv run --no-project --python 3.12 examples/qwen35/verify_flow.py "$MODEL" --device cpu --output build/flow-cpu
python3.12 examples/qwen35/check_flow.py build/flow-cpu --rsi-opt build/native/rsi-opt
# 已有环境且仅暴露一张获分配的 GPU，使用新目录
python examples/qwen35/verify_flow.py "$MODEL" --device cuda --output build/flow-gpu
python examples/qwen35/explain_cut.py "$MODEL" --device cuda
python examples/qwen35/check_prefix.py "$MODEL" --device cuda
```

[规则测试](../examples/qwen35/test_prefix_spec.py) 用缩小模型覆盖最长匹配、键不兼容、只有 12 个 KV 槽、FIFO 淘汰后读者继续、接受 0/部分/全部、取消、无重放、过期与故障。`flow.json` 存储生成的帧、额度、页事件、模型实调及轨迹。离线 [check_flow.py](../examples/qwen35/check_flow.py) 验证记录与 MLIR 文件，不重新执行权重。若遇 `rule ABI mismatch`、`stale history`、`need verified previous prediction`，分别要求重新绑定、作废提案或重建末行预测，不能继续使用旧命中。未来支持概率采样、持久化索引或精确任意切点时需要新契约并重新验证。
