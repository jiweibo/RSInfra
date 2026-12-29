# RFC 0024 · 让请求、存储效果和预测记录对应同一次执行

[Issue #22](https://github.com/jiweibo/RSInfra/issues/22) · [冻结复审 A–E](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/docs/ir-system-review.md#反例与修订条件) · [一步执行](engine-ir.md) · [规则与发布](rule-publication.md) · [绑定与证据](binding-evidence.md)

**实现修订。** 一条序列从已提交前缀出发，实际执行了哪些 token、读出了哪些行、使用了谁的写权，这三件事必须能从输入一直核对到下一步。本文收紧五处边界。模型数值、`@extend`、`@step`、原有存储 MLIR 和 `rsinfra.flow.v2` 文件格式都保持不变。

复审针对 #19。#21 只增加导读、示例和复审文档。本次先在 #21 的 `5ef61bb` 导出上运行原附录，再对照修订版。下面的“原版”都指该导出，A–D 使用仓库缩小模型，E 使用真实权重的归档副本。

| 项目 | 触发条件 | 原版观察 | 修订后的验收条件 |
|---|---|---|---|
| P1 A　请求失效 | A 获批，决定回调关闭延期的 B | A 已发布却抛 `KeyError`。若回调另抛错，旧 A 还会再次执行 | 只保留未失效的延期项，原结果或原异常交给调用方 |
| P1 B　执行输入 | 回调复用工作列表或改变读出顺序 | 以另一串 token 命中，48 槽均与冷执行不符。错误首项 58 被接受 | 用同一份固定输入建帧、记历史、取末预测、验草稿 |
| P1 C　传递效果 | 仅替换存储规则，令 `@gather` 再调用 `@scatter` | 丢弃子分支仍改写父页 12 个 bank，续输入 7 的预测 16 变成 1 | 错误调用树在绑定时拒绝。合法分解与内联保留原始页及正确续跑 |
| P2 D　前缀身份 | 用 `(True,)` 或 `(1.0,)` 查整数 `(1,)` | 直接计算拒绝，查表命中 | 先检查整串，非法输入不查表、不加引用、不开分支 |
| P2 E　离线预测 | 只把重放后的预测 16 改成 17 | `check_flow` 仍通过 | 对应末行预测、修正项和同一新版本的下一输入必须一致 |

## 1. A · 发布以后为什么还可能报错

[跟跑示例](ir-walkthrough.md#只改-b-的决定)中，A、B **同时获批**。决定回调取消 B 并返回 `None`，所以 Engine 丢弃 B 的私有写入。这里考察另一种顺序。A、B、C 各排三行，额度只有三行，B、C **没有获批**。此时 B 没有在途写者，可以被关闭。

```mermaid
flowchart TD
    Q["等待 A、B、C"] --> S["选中 A，延期 B、C"]
    S --> X["仅 A 获得写权并执行"]
    X --> D["决定回调取消并关闭 B"]
    D --> Y["A 成功发布，保留输出"]
    D --> N["决定抛错，丢弃 A 的私有更新"]
    Y --> F["按当前 view 筛选延期项"]
    N --> F
    F --> R["只留 C，返回 A 或传播原异常"]
```

[Store.is_current](../examples/qwen35/state_ir.py) 用 `seq` 查目录，并按对象身份比较当前 `view`。名称不存在或同名重开都返回假。它只回答引用是否仍是当前版本。实际读取与发布仍需 `_check_view` 验证模型代次和设备可用性。

[Session._invalidate](../examples/qwen35/prefix_spec.py) 继续在取消或关闭时同步处理等待项、History 和试算票据。它无法修改已经保存在 [Scheduler.tick](../examples/qwen35/schedule.py) 栈上的 `deferred`。因此 `tick` 现在在 `finally` 中从这份延期列表筛出仍持有当前 `view` 的项，两条退出路径共用这一判断。异常传播前从实际保留项构造 `next`。成功时再将未处理完的普通输入以新视图追加到队尾，执行 `retire`，最后记录 `next`。

| 回调对 B 的动作 | A 的结果 | 下一轮 |
|---|---|---|
| 只取消 | A 正常返回，B 保留旧内容并换 epoch | C 一次 |
| 直接关闭，或取消再关闭 | A 正常返回，B 的独立 pin 仍可读 | C 一次 |
| 关闭后同名重开 | A 正常返回，新的 B 从独立身份开始 | C 一次，旧 B 不得写入 |
| 取消、关闭后抛错 | 原异常对象传出，A 未发布。已经进入模型的三行照常计费 | C 一次，无 A 的隐式重试 |

[同步和事件入口回归](../examples/qwen35/test_safety.py)还给 B 预先写入一行并建立 pin。这样能检验旧写者失效、已提交状态仍可被合法读者引用、全部关闭后八组页归还。它与 [RFC 0017](streams.md) 的排空或隔离规则共同生效。这里仍是单宿主所有者，提交单位仍为一条序列。

## 2. B · 从同一份输入得到状态和历史

[Session.step](../examples/qwen35/prefix_spec.py) 现在先遍历一次外部 `work`，为每个条目保存 `Work(原 view, tuple(tokens), 原 ticket)`，并固定 `tuple(readouts)`。输入生成器仅消费一次。只有小型宿主列表需要物化，已有元组可以复用。模型参数、KV、GDN、设备事件不做额外深拷贝。`view` 和票据保留原对象身份，不能通过复制相同字段重新获得许可。

```text
本轮固定的 work、tokens、readouts
    ├─ 准入 → Plan → Engine._pack → @extend → 暂存与决定 → Store 发布
    └─ 原段顺序 + 发布结果 → History.tokens / cuts / prediction → pin 或试算票据
```

对新行区间 `[l,r)`，在原始读出顺序中过滤属于它的索引。只有其中含 `r−1` 时，才从返回给该序列的分数中提取这一行的预测。空读出、重复行、重排或省略末行都合法。省略末行仍可提交状态，不能凭空提供下次 greedy 验收所需的首项。

- 计算 `(2,5,7)` 时，回调把工作列表改成 `(1,4,8)`。原版把前者的真实状态记在后者名下。修订后只有原串命中。对照使用独立连续 Store 直接执行 `Engine.step`，对子分支再输入 7，比较完整 logits、48 槽和未修改的父快照。
- 读出 `[0,2]` 的首选分别是 58、16。回调倒序复用列表后，末行预测仍为 16，草稿 `(58,)` 接受 0 项，原视图不动。此前 [acceptance.verify](../examples/qwen35/acceptance.py) 能复算最长匹配，但无法从本轮 logits 恢复上一步丢失的行序。
- [双序列对照](../examples/qwen35/test_prefix_spec.py)还把工作表和读出都作为一次性迭代器，回调清空原工作表和嵌套 token 列表。逐序列对照全行结果的相应行、History 及所有槽。

## 3. C · 读页不能经另一次调用变成写页

[存储 ABI](../examples/mlir/storage.mlir) 的五个参数依次是页表、逻辑位置、行宽、物理 bank、调用方行缓冲区。以下按从零开始的根形参编号描述权限。

| 根契约 | 允许的唯一复制 | 额外约束 |
|---|---|---|
| `storage.gather@1` | `3 → 4`，物理行到输出行 | 不能覆盖已提交池，哪怕外层决定丢弃 |
| `storage.scatter@1` | `4 → 3`，输入行到物理行 | 目的页必须在本次租约内且独占 |

### 静态检查与真实解释共用同一条规则

旧版按每个函数的名字和局部计数判断 copy。对 `gather` 先复制再调 `scatter`，两个函数各自有一次复制，根调用却多了一次写。更换辅助函数名不应改变判断。下图的两行均为调用关系示意，`bank` 和 `row` 指入口实参。

```text
允许   gather → read(bank,row,i,n) → move(row,subview(bank)) → copy(bank切片,row)
拒绝   gather → copy(bank切片,row) → scatter(table,0,width,bank,row) → copy(row,bank切片)
```

1. [项目 pass 的 verifyStorage](../compiler/rsi-opt.cpp) 从带上述契约的入口出发。每次直接调用按当前实参映射形参，子视图继承来源，返回别名沿结果回到调用者。同一辅助函数有两个调用点时，分别按该处的实参统计效果。检查只遍历可达调用，拒绝未知效果、递归、无法解析的外部调用、错误方向、同根复制、零次或多次复制。
2. [rules.bind](../examples/qwen35/rules.py) 在真正执行模型的 Python 路径上独立执行检查。把可达单块直线调用按 SSA 映到同一组寄存器，子调用的返回值直接映回调用者。标量运算继续按 [RFC 0013](rule-publication.md) 的位宽解释。页表只允许 `memref.load`，数据视图只允许受支持的一维单位步长 `memref.subview`。复制方向按根契约和实际来源判断，不在每个 helper 重新授权。
3. 不需要给每个 helper 加新 op。已有 `func.call`、`memref` 和契约就能表达这一子集。静态检查不推断任意符号地址等价性，地址和真实重叠仍要在调用时核实。

### 单行复制的最后一道检查

对根逻辑位置 `p`、页宽 `P`、元素行宽 `W`，物理起点应为 `pool.storage_offset() + (table[p div P] × P + p mod P) × W`，单位是元素。先执行所有标量计算、页表读取和子视图检查，再核对根 bank 的底层存储、真实 offset、行起点和宽度。`copy_row` 核对形状、dtype、设备，并按两份底层分配的字节区间排除重叠。即使两个存储对象持有不同起始地址，也可能覆盖相同的外部字节。

这个子集只有一次行复制，没有可在复制后观察目标数据的其他读操作，因此允许把实际 `copy_` 推迟到上述检查之后。即使原程序在 copy 后还有会失败的除法，也不能先改写目标行。检查边界是**单次根调用**。[PagedStore._transfer](../examples/qwen35/paged.py) 仍核对整张页表的代次、独占引用和写租约。一批私有写入中途出错仍沿用等待、丢弃与回收协议。

[存储回归](../examples/qwen35/test_storage.py) 对原规则、合法多层分解、九种非法变体分别检查原始与 `--inline --canonicalize` 后的模块。合法分解包含形参重排、子视图和返回别名。错误变体包含复审中的附加写、反向复制、同根别名、丢失和重复复制。另测运行时错误偏移、跨对象内存重叠和复制后的除零。父页的直接观察绕过被测 gather。检查分支丢弃前后的 12 个 bank、父子视图、引用计数、余页和独立连续执行的下一步。

## 4. D · 匹配前先验证完整输入

[Frame.validate 和 validate_tokens](../examples/qwen35/packed_model.py) 与 [Session.lookup](../examples/qwen35/prefix_spec.py) 共享文本 token 的类型、范围和保留标记检查。先将查询序列固定为元组，要求每个 ID 都满足 `type(x) is int` 和 `0 ≤ x < vocab_size`，再检查当前模型禁止的标记。单序列查询还必须满足上下文上限，切分必须由正整数构成且总和等于串长。批帧仍按各自的历史长度检查上下文。

检查覆盖整个查询串，包括可能命中的前缀之后尚待处理的部分。非法输入在查找、增持页引用和打开子序列之前拒绝，不能退成一次普通 miss。`branch` 使用已经固定的同一串计算剩余 token，避免重复消费迭代器。[测试](../examples/qwen35/test_prefix_spec.py)将兼容性规则临时设为一调用就失败，确认 `True`、`1.0`、负数、越界与超长在此之前被拒绝，并检查原 pin、引用和后续整数命中。另有词表内保留标记反例。

## 5. E · 离线证据怎样独立核对修正项

[verify_flow](../examples/qwen35/verify_flow.py) 已经在实跑时逐值比较预测，并用独立 HF 缓存核对可见状态。旧的 [check_flow.audit](../examples/qwen35/check_flow.py) 只比对结果中的 token 数量，再把摘要里的修正项与下一输入比较。结果本身出现单字段错误时，两处未变的记录仍能相等。

| 来自哪条记录 | 检查者从中推导什么 |
|---|---|
| `timeline.grants` | 按这个固定负载的读出约定，试算取所有行，部分 prefill 不读，完成段取末行。重建整个有序读出向量 |
| `execution` 与 `timeline` 的帧、视图、发布结果 | 核对两份观察与上面的独立行序。按段校验序列、epoch、提交前后版本和长度。丢弃的段不能消费一条成功检查记录 |
| `checks` | 每个成功发布恰好取一条，按序列、端点和局部行号核对身份及 ID 值域。与该次发布的完整新视图关联 |
| `draft`、`accepted`、`correction` 和实际后继输入 | 验证试算首项来自此前已读出的同一视图。试算丢弃后重放相同基础视图的已接受切片。从新视图继续 Decode 必须消费刚核对过的修正项 |

本轮验收中，C 从长度 11、版本 1 试算四行，重放两行才到长度 13、版本 2。重放局部末行索引是 1。这里的预测、`correction` 和从该新视图实际消费的单项都为 16。新判据通过工作类型和视图关系寻找这条链，不按 C、长度 13 或常数 16 找结果。[独立小样例](../examples/qwen35/test_flow.py)改用另一序列、epoch、长度、接受数和修正值，保留不消费上一预测的普通 prefill。

**证据能力边界。** `rsinfra.flow.v2` 仍描述固定的 18 轮验收，并不携带一般请求的读出策略。未消费的末项不能靠档案自身证明是正确的 argmax。若多个互相印证的字段被一致改写，重新计算外层校验和也不能证明其来源。完整数值验证仍要重跑真实权重和独立参考。既有合法 v2 可以继续核验、重放。缺少实调证据的更早格式仍需使用对应旧版工具，不能冒充 v2。本次没有改写旧记录。

## 6. 复现和兼容性

### 6.1 无权重检查

在本修订的仓库根目录运行。按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)设置 MLIR 21.1.8、CMake 和 Ninja。显式设置两个工具路径，避免跳过注册方言检查或内联变体。

```bash
cmake -S compiler -B build/native -G Ninja \
  -DMLIR_DIR="$PWD/build/llvm/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
ctest --test-dir build/native --output-on-failure
export RSI_OPT="$PWD/build/native/rsi-opt"
export MLIR_OPT="$(command -v mlir-opt)"
bash examples/check.sh cpu
```

只看五项变更时可运行下列子集。另按[跟跑示例](ir-walkthrough.md#只改-b-的决定)原样提取 `mixed.py`，在当前修订上分别运行默认和 `--keep-b` 两种模式。示例开头的版本切换命令用于回看旧版，复测修订时留在本次提交。

```bash
for t in test_safety test_prefix_spec test_storage test_flow; do
  uv run --no-project --python 3.12 "examples/qwen35/$t.py" || exit 1
done
```

### 6.2 同切分真实模型验收

先按[模型说明](../examples/qwen35/README.md#复现)设置 `MODEL`，固定 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`。用新的输出目录，不覆盖已有记录。以下为 CPU 入口。

```bash
export HF_HUB_OFFLINE=1
OUT="$(mktemp -d)"
uv run --no-project --python 3.12 examples/qwen35/verify_revision.py "$MODEL" --device cpu --output "$OUT/revision"
uv run --no-project --python 3.12 examples/qwen35/check_evidence.py --flow "$OUT/revision/candidate"
uv run --no-project --python 3.12 examples/qwen35/verify_streams.py "$MODEL" --device cpu --output "$OUT/streams"
uv run --no-project --python 3.12 examples/qwen35/verify_matrix.py "$MODEL" --device cpu --output "$OUT/matrix"
```

`verify_revision.py` 在相同设备上跑基线、第 0 层 MLP 替换和从头重放，再测连续 Store。`verify_matrix.py` 另验 LoRA、前缀、取消、部分接受、同机双进程交接和目标本地续跑。已有完整合法目录时，`verify_matrix.py` 可追加 `--replay` 指向该目录。离线检查只在临时副本中制造错误。

在已准备好依赖并独占一张获分配设备的环境里，真实权重验证可用相同脚本的 CUDA 入口。只在当前 shell 已正确隔离设备后执行。

```bash
OUT="$(mktemp -d)"
python examples/qwen35/verify_revision.py "$MODEL" --device cuda --output "$OUT/revision"
python examples/qwen35/check_evidence.py --flow "$OUT/revision/candidate"
python examples/qwen35/verify_streams.py "$MODEL" --device cuda --output "$OUT/streams"
python examples/qwen35/verify_matrix.py "$MODEL" --device cuda --output "$OUT/matrix"
```

### 6.3 迁移边界

- 现有合法的 `Work`、帧、同步与事件入口、已发布前缀和读出排序保持兼容。依赖回调事后修改本步历史的调用方应显式提交下一步。关闭、取消或重开后要使用当前授权。
- 继续使用原 `storage.gather@1` 和 `storage.scatter@1`。重新构建 `rsi-opt` 并用新解释器重新绑定。若候选有隐藏写入、别名或不能证明的效果，应在发射前保留已核验的原绑定。多次复制、一般控制流和任意动态步长不属于此子集。
- 非整数查询、非法后缀、越界 ID、上下文超限和矛盾的归档现在会被明确拒绝。旧证据仍按原版本留存。纠正矛盾记录应重建并重放，不能靠改摘要代替复测。

## 7. 本次验证

以下是修订版的实跑结果。软件版本为 PyTorch 2.11.0、Transformers 5.14.1、IREE 3.15.0，CPU 为 arm64，单张 H20 使用 CUDA 13.0。文档提交与被测代码之间只有本文和 README 导航的差异。

| 路径 | 检查方式 | 观察 |
|---|---|---|
| 干净导出，CPU | 独立构建 `rsi-opt`，启用 `RSI_OPT`、`MLIR_OPT` 跑 CPU 检查 | CTest 1/1，61 个拒绝诊断，26 个 Python 测试文件共 198 项，5 组 BF16，16 份固定 MLIR 在验证、规范化、CSE 后再验证 |
| [3+1 混合批](ir-walkthrough.md#只改-b-的决定)，CPU | 只切换 B 的决定 | 均计费 4 行、读出 `(2,3)`，A 从 7 到 10。默认只返回 A，B 保留 32 行，余 2 组页。保留 B 时返回两条，B 到 33，余 1 组页 |
| 缩小模型，CPU 和 H20 | A 的同步与事件入口、B 的两个列表反例、C 的共享页、D 的冷热输入 | 旧 A 未重发，C 能完成。错误历史不命中，非末行草稿不被接受。分支丢弃不改原页，非法查询不建立新读者。H20 只重跑这五个定向测试方法，静态工具检查在 CPU 上完成 |
| 真实 Qwen 分页，CPU 和 H20 分别对照 | 每端各跑默认、替代、替代重放三组，每组 18 轮 | 每组 16 个调度步骤、15 次发布、1 次额外只读检查。试算 `[314,220,17,42]` 接受两项并重放，修正 16。逐次对照同设备、同切分的 HF 与单请求参考，所选 logits 和全部 48 槽相等，回收 13 组页 |
| 真实 Qwen 连续 Store，CPU 和 H20 | 另一组独立的 36 步验收 | 各 45 次序列发布、6 次丢弃。同切分核对通过。整段 11 与 `8+3` 的末行 logits 最大绝对差分别为 `0.1484375` 和 `0.125`，未放宽同切分的检查 |
| 真实双流步骤 | 同步 Store 与事件入口逐步比较 | 两端 `3+1+1` 的预测均为 `220、220、16`，各步 48 槽相同。CPU 走宿主协议，H20 每步观察到两次跨流等待 |
| 真实同机交接 | 分别在 CPU、单张 H20 上执行 19 项组合检查 | `4/kv → 2/vk`，安装及后续两个边界为 `220 → 16 → 13`。同设备 HF 逐槽一致，源、目标各回收 12 组页。CPU 两步均 eager，H20 目标本地计划两步各记录 7 次图段提交 |
| 离线检查和独立重放 | [归档变异](../examples/qwen35/check_evidence.py)包括原有 10 项和新增 14 项 | 逐份检查两端基线、替代和重放记录，每份均拒绝 24 项。CPU 另从既有 v2 候选目录直接 `--replay`，输出 JSON 与七份 MLIR 逐字节相同 |

其中 A 的独立扩展对照从三条空历史开始，比较两种入口、四种取消或关闭方式、是否抛错，共 16 个组合。C 还直接从原始物理行恢复三行输入状态，验证错误候选和其内联版均在写前被拒，12 个 bank 变化元素数为 0，续输入 7 的预测仍为 16。E 额外对结果记录逐对交换相邻项，14 种交换均被拒绝。反向对照是把重放预测、修正项与下一输入的所有副本同时改成一致的其他合法值。仅凭这些记录无法否定这一组值，仍须用独立参考验证。

这些运行验证的是给定实现的语义和回收。双流与目标 Graph 分开测试，设备提交数来自本次执行记录。本次没有采集新的设备时间线、测量性能或测试多 GPU、跨主机交接和崩溃恢复。
