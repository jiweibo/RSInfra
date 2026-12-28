# RFC 0005 · Model IR 与 State IR 如何约定一步推理

**提案，待评审**　[Issue #3](https://github.com/jiweibo/RSInfra/issues/3) · [运行时契约](ir-runtime.md) · [RFC 0002](model-engine-ir.md) · [RFC 0003](mlir-model-compiler.md) · [RFC 0004](qwen35-implementations.md) · [MLIR 样例](../examples/mlir/packed-extend.mlir)

**建议把“算出新状态”和“让新状态可见”分开。** 模型只需一个增量入口 `@extend`。它读已提交前缀，计算全部有效输入，按要求返回预测行和待验收的状态。Engine 按序列决定保留到哪里，Runtime 验证后一次发布该序列全部层的状态。一个批次可以只提交 A，A 却不能只提交其中几层。

本文先确定三件事。用显式状态张量作为可执行参考，用 `view / lease / delta` 表达有外部存储时的权限，保留同一套行和位置语义。先限制为每条序列至多一个在途步骤。只保留 Gated DeltaNet 终态的实现遇到部分接受时，从原视图重放接受的输入，无法重放就拒绝该路径。

后续的 [RFC 0006](model-ir.md)、[RFC 0007](state-ir.md) 和 [RFC 0008](engine-ir.md) 已分别实现 24 层 packed Model IR、状态协议和驱动真实混合批的 Engine IR。本文保留最初的设计和当时的证据。

## 1. 从一次调用推导边界

以下是**目标逻辑签名**，多槽参数按模型静态展开。文中的 `text` 块说明语义，不能输入 `rsi-opt`。对应的两份可验证 MLIR 见第 3 节。

```text
@extend(tokens[T], positions[T], segments[B+1], readouts[R],
        weights..., view..., lease...)
    → (selected_logits[R,V], pending...)

某一序列的已提交快照  (seq, epoch, version, c, S_c)
本次输入              X[0:q] 对应逻辑区间 [c,c+q)
保留 a 个输入          keep_until = c+a，0 ≤ a ≤ q
成功发布 (a > 0)      (seq, epoch, version+1, c+a, S_{c+a})
丢弃或 a = 0          本次调用不推进版本、长度或任何状态槽
```

`S_{c+a}` 必须等价于在同一快照上仅执行 `X[:a]` 得到的完整状态。`keep_until` 是已计算输入的右开端点。读出位置 `p` 的 logits 预测位置 `p+1`，预测得到的 token 通常还没有对应的模型状态。一次 prefill 可以推进几千行而不生成 token。同样，取出很多行 logits 并不授权多提交任何一行。

沿用 [RFC 0002](model-engine-ir.md) 的 Program 和 Plan 两级。单序列 `B=1` 给出参考行为。打包是保持该行为的一种执行方式，按序列拆开后的预测和状态必须分别符合参考。下表中的前三行是同一份程序的不同职责。

| 对象 | 声明或决定 | 对下一层的约束 |
|---|---|---|
| Model IR | 入口、模型常量、权重槽、层与调用点、位置和数值语义、哪些行读出 | 每层收到自己的状态，所有有效行参与因果计算 |
| State IR | 同一 MLIR 中的槽类型、组、访问权限、可见范围、更新方式和效果 | 只有合法的视图可读，只有独占权限可写，更新可丢弃 |
| 未来 Engine IR | 单请求的输入历史、采样、停止和取消规则，决定接受的前缀和输出事件 | 可调度的动作满足请求顺序与提交条件 |
| Plan | 在 Program 副本绑定实现，选择组批、分块、状态布局、形状桶、后端和回退 | 发布前检查组合能力，固定读写 ABI 和同步依赖 |
| Runtime | 构造本次 `StepFrame`，解析真实权重和页表、租约、stream、完成事件，执行并发布 | 校验动态值、所有权、版本及设备完成，维护资源寿命 |

`StepFrame` 是一次调用的数据。模型符号不随请求或 batch 顺序变化。可变换的模型、算子和将来的引擎 handler 复用 MLIR，运行时请求表和设备地址留在 ABI 外围。无需额外的图语言或每步重编译。

## 2. Model IR 的静态形状和动态输入

### 2.1 现在就能运行的入口

[导入器](../examples/qwen35/hf_import.py) 固定 `Qwen/Qwen3.5-0.8B` 的纯文本配置，核对六份文件摘要、参数名、形状、源 dtype 与绑定关系。320 个文本权重槽以 `rsi.weight` 指向 checkpoint 键。按当前 HF 加载策略一律以 BF16 执行，包括 36 个源 FP32 参数。embedding 和输出头共用同一个 `248320 × 1024` 权重 SSA 值。绑定时解析参数顺序，权重在模型版本内只读常驻。预打包副本随该版本失效，外部请求不传新权重。

[model_ir.program](../examples/qwen35/model_ir.py) 生成 `builtin.module` 中的 `func.func @extend`。现有入口接收 `tensor<1x?xi64>` 的 token、`tensor<?xi64>` 的位置、320 个参数和 48 个状态，共 370 个参数。返回 `tensor<1x1x248320xbf16>` 的末行 logits 和 48 个**完整的新状态张量**。`Executor.extend(ids, cache)` 校验单条非空无填充序列、设备、长度及 `Cache.owner`，从 `cache.length` 生成位置。`owner` 标识执行器，同一执行器下两个请求还需要独立的身份和版本。

层数 24，hidden 宽 1024，MLP 中间宽 3584。embedding 后，每层执行输入 RMSNorm、对应 mixer、残差、第二次 RMSNorm、MLP 和残差，最后归一化并调用 tied head。`func.call` 引用符号，`rsi.contract` 识别算子语义，`rsi.site` 识别具体调用点，例如 `decoder.layers[3].full_attention`。层号与槽角色来自模型，SSA 临时名和执行次序不充当身份。候选可内联、分解或融合，必须保留同样的有效输入、状态读写、输出和舍入规则。现有 [Executor](../examples/qwen35/executor.py) 在绑定阶段解析调用和 SSA，宿主执行固定计划并调用原生适配器。

### 2.2 建议扩展的 packed ABI

以下约束适用于该模型的纯文本因果路径。`B` 为本步序列数，`T` 为本步有效行数，`R` 为读出行数，`V=248320`。`segments` 对应已有文档的 `row_splits`，`readouts` 对应 `readout_rows`。首版一个序列只占一个非空连续段，空工作留在引擎侧。

| 值 | 逻辑类型 | 调用前必须成立 |
|---|---|---|
| `sequence` | `StepFrame` 中 B 项绑定 | 第 i 项记录 `(seq, epoch, base_version, c_i)` 和本次资源引用。`seq` 在帧内唯一，绑定覆盖每个状态组 |
| `tokens` | `i64[T]` | `0 ≤ token < V`，`T ≥ B > 0`，只包含实际送入 target 的行 |
| `segments` | `i32[B+1]` | 从 0 严格递增到 T。`q_i = segments[i+1] - segments[i]`，所有和与下标在窄化前检查溢出 |
| `positions` | `i64[T]` | 对 `0 ≤ j < q_i`，`positions[segments[i]+j] = c_i+j`。`0 ≤ c_i` 且 `c_i+q_i ≤ 262144`，还须满足 Plan 的容量限制 |
| `readouts` | `i32[R]` | 有序索引，每项在 `[0,T)`，允许空列表和重复读。结果按列表顺序返回，每个索引都能反查所属序列 |
| `selected_logits` | `bf16[R,V]` | 第 k 行来自有效行 `readouts[k]`。`R=0` 时可跳过 head，仍须产生完整更新 |
| `view, lease → pending` | 每个静态组的一组权限和结果 | 绑定到相同段表和基础快照。按序列可分别解析，所有组覆盖同一批有效输入 |

举例，打包行 `r=3` 可能属于 B 的逻辑位置 32。该位置可能落在某个 KV 页的第 0 格。`r` 用于选行，32 用于 RoPE 和因果顺序，页内偏移只供存储实现使用。Plan 可以扩为 `P ≥ T` 个物理行，必须维护有效行映射，禁止 padding 参与注意力、递归、写状态、读出或采样。MLIR 的两个 `?` 没有相等保证，帧构造器在发射前检查维度关系和实际索引。

## 3. State IR 与 MLIR 的对应

### 3.1 每个槽记录哪段历史

按从 0 开始的层号 `i`，第 `2i` 和 `2i+1` 槽属于同一层。每个槽有静态名称、元素类型、逻辑形状和更新规则。运行时实例由模型版本、序列身份、epoch、快照版本、层和角色共同定位。`c` 是这条序列所有组共同代表的已处理输入数，即使某个张量没有长度轴也必须记录。

| 层号 | 状态槽 | 当前单序列形状 | 一步后的含义 |
|---|---|---|---|
| 0–2、4–6、8–10、12–14、16–18、20–22 | `layer{i}.conv` × 18 | `bf16[1,6144,4]` | 初始全零。旧窗口和新投影按时间拼接，保留末 4 列，整槽替换 |
| 同上 18 层 Gated DeltaNet | `layer{i}.recurrent` × 18 | `f32[1,16,128,128]` | 初始全零。按本序列顺序衰减、校正、读出，保留最后的 FP32 矩阵，整槽替换 |
| 3、7、11、15、19、23 | `layer{i}.k`、`layer{i}.v` 各 6 个 | 每个 `bf16[1,2,c,256]` | 初始长度 0。K 已按位置旋转，K/V 成对追加本段 `q` 行 |

合计 `18×2 + 6×2 = 48` 个逻辑张量，按层组成 24 组。全注意力有 8 个 Q 头、2 个 KV 头、每头 256 维，部分 RoPE 覆盖 64 维。段内第 j 行只看到本序列已提交前缀和本段 `[0,j]` 的 K/V。GDN 每段从自己的卷积窗口和递归矩阵起步，计算后续行可以使用本段先前的私有结果。其他序列、下一次调用和外部消费者都看不到暂存写入。

### 3.2 两种表示共用一个状态转移

1. **显式张量**适合作为参考。当前 [原生实现](../examples/qwen35/native.py) 的 eager 路径为 KV 拼接完整前缀，为 GDN 返回新窗口和矩阵。保留原 `Cache` 即可重放。代价是复制历史，普通 `tensor` 类型也不携带外部存储的读写权限。
2. **带权限的状态操作**允许 lowering 只写私有增量，把 KV 页复用、布局和回收交给 Runtime。保留原快照与完整状态等价的义务不变。先只对确实访问外部资源的边界引入此表示。GDN 可以继续返回两个新张量，由受信任的适配器把它们纳入同一组 `pending`。

[packed-extend.mlir](../examples/mlir/packed-extend.mlir) 是第一种表示的**缩小样例**。仅保留第 0 和第 3 层的状态及一个共享权重，`@layers` 与 `@head` 为私有声明。`@layers` 处理所有行并返回归一化后的 hidden、两个替换值和两段新增 KV。`@select` 在此后按索引选行，`@head` 只接收选中行和原 embedding。`rsi.state` 和样例的 `rsi.update` 标注角色，由样例测试读取。它们没有注册新的操作或效果。

样例将 GDN 首维扩为 B，旧 KV 展平成 `[L,2,256]`，`L = Σ c_i`，用 `past_splits = [0,c_0,c_0+c_1,…,L]` 划分。新 KV 为 `[T,2,256]`，按 `segments` 划分。空历史允许相邻 `past_splits` 相等。这里显式返回新增行，当前单序列实现返回完整 KV，两者通过按段追加得到同一逻辑结果。页式实现可从视图读取前缀，无需实际拼出长度 L 的张量。

[attend-append.mlir](../examples/mlir/attend-append.mlir) 是第二种表示的**独立正例**。它使用已注册的 `rsi.attend_append`、`#rsi.mask<"causal">` 及下列类型。其 28 个 Q 头、4 个 KV 头和 128 维 head 仅用于演示通用 GQA，不能当成上表的模型配置。

| 已注册类型 | 允许的操作 | 目标协议中的寿命 |
|---|---|---|
| `!rsi.view<"g0">` | 只读已提交前缀，允许多个读取者 | Runtime 持有快照引用，所有读取完成才能释放 |
| `!rsi.lease<"g0">` | 唯一写入本步预留的私有区域 | 模型调用消费一次。未发射时可由 Runtime 撤销，禁止并行复制写权 |
| `!rsi.delta<"g0">` | 表示待验收的写入，不能当作新 view 或另一个 lease | 交回调用者，按所有权恰好处理一次，提交或丢弃后失效 |

`g0` 是静态逻辑组。序列、版本、预留区间、设备地址均为运行时绑定。现有 [ODS](../compiler/RSI.td) 通过 `MemoryEffectOpInterface` 声明 `Read(CommittedKV, view)` 与 `Write(TentativeKV, lease)`。禁止标为纯操作，不能因预测结果无人使用而删除更新。交换、融合或 bufferization 前需证明效果与别名相容，未知依赖保守排序。SSA 只描述值流，天然允许重复使用，无法单凭 use-def 证明唯一所有权、真实内存不重叠或设备已完成。

**演进限制**　现有 [rsi-verify-program](../compiler/rsi-opt.cpp) 对带这些类型的函数只接受一条直线 `rsi.attend_append` 和直接返回。尚不能把 24 组类型直接塞进现有 `@extend`。未来可将每个组的一次写权按不重叠的序列切片绑定到同一次调用，由可信边界将每组返回值消费一次，按帧的反向映射分别交给各序列。每个切片仅属于一条序列。需要先增加跨函数效果、组覆盖及所有路径上的所有权验证，再开放这种 lowering。当前示例无需允许未注册 op。

## 4. Engine 如何组织一次执行

以下为**未来的执行协议伪代码**。沿用 RFC 0002 的 `Work`、`Decision` 和 `state.finish`。`acquire`、`launch`、`finish` 描述能力和控制顺序，当前方言没有这些 op。

```text
work  = plan(ready_requests, budget, capabilities)
frame = pack_and_validate(work)                 # 固定段与序列的双向映射
for item in frame.sequence:
    acquire(item.seq, item.epoch, item.base_version, item.c, item.q)
        → view[item], lease[item]               # 先登记在途工作，再派发

launch @extend(frame.tokens, frame.positions, frame.segments, frame.readouts,
               weights..., view..., lease...) → (scores, pending...), completion
await completion                               # 所有依赖成功后才能读结果
for item, delta in unpack_once(frame, pending):
    decision = resolve(item, scores_for(item))  # 含取消、停止、接受长度和输出事件
    if cancelled_or_stale(item) or decision.keep_until == item.c:
        state.finish(delta, discard)
    else if not in_reserved_range(item, decision.keep_until):
        state.finish(delta, discard)
        fail(item, "outside lease")
    else if exact_prefix_available(delta, decision.keep_until):
        state.finish(delta, decision)           # 再查版本，校验整组，原子发布或丢弃
    else:
        state.finish(delta, discard)
        replay_from_original_or_reject(item, decision)
```

### 4.1 谁能使更新生效

1. **取得一致视图。** `epoch` 隔离取消、抢占后重建和序列 ID 复用，`version` 区分同一代的已提交快照。Runtime 在单序列互斥区内核对二者及 `c`，固定模型版本、槽集合、写入区间 `[c,c+q)` 和本次唯一租约。GDN 的区间表示经过哪些输入，实际写入是新的整槽。任何一组或一条序列预留失败，撤销该次未发射的预留，缩批时重新生成整帧。
2. **隔离内存。** 允许多个序列共享不可变前缀。只共享模型、权重、位置、mask、前缀内容和数值语义匹配的状态，另查布局兼容性和共享权限。每条序列持自己的引用和版本。新写区不能重叠任何仍可见的读区或其他写区。共享尾页需要写时复制或独立追加区，GDN 也不能覆盖仍供重放的原矩阵。不能证明隔离时使用独立副本或拒绝绑定。
3. **区分提交设备工作和提交状态。** 发射前再校验一次快照及容量。发射后，Runtime 保留读引用、临时区、输出和租约直到相关 stream 的读写都完成。`completion` 是运行时依赖，可用事件串联。取消可立即使 epoch 失效并抑制输出，不能提前复用仍在写的内存。设备失败使受影响的更新全部作废，无法确定影响范围时丢弃整批，完成或安全隔离后再回收。
4. **一次发布一个序列。** 先检查结束位置、阶段完成、每个槽的身份与精确状态。确认 `pending` 来自同一调用、同一基础快照、没有重复或缺失，且所有 48 个槽都能代表同一个 `keep_until`。再在同一临界区比对当前 `(seq, epoch, version, c)` 并交换完整状态引用、长度和新版本。并入该次已接受历史、采样器与停止状态的变化，登记待输出事件。任何检查失败均不写入其中一部分。重复完成通知不能再次推进版本或重复发送。
5. **处理迟到的结果。** 取消与发布共用同一个序列化点。取消先发生，旧结果只能丢弃。提交先发生，取消约束后续工作与尚未发送的事件，已经发出的内容不能撤回。对外输出只能来自已提交且仍有效的事件，按请求顺序交付。不同序列可以独立推进，未来跨 rank 的同一序列则须所有参与者同意后才发布。

回退也受相同的提交规则约束。发射前 guard 不匹配，可改选已验证的等价实现。写入已经开始时，先隔离或丢弃整次尝试，等待读写结束，确认原快照仍有效并重新取写权后才能重试。重放不再次采样或输出。设备异常导致快照可信性不明时终止请求，禁止把可能损坏的缓存交给另一条路径。

### 4.2 同一个入口如何覆盖不同工作

| 工作 | 本轮输入与读出 | 必要条件 |
|---|---|---|
| Prefill | 从空状态或命中前缀接续，通常只读最后一行 | 初始 KV 为空，GDN 为零或同一命中点的完整快照 |
| Decode | 输入上一步已选择但尚未计算的一个 token，读该行 | 新位置等于已计算长度，所有层看到同一版本 |
| Chunked prefill | 如把 A 的 3 行拆成位置 `[8,9]` 和 `[10]`，第一块 `readouts=[]`，第二块 `[0]` | 先发布长度 10 的全部状态，再从 10 继续。只在该实现证明切分前后符合精度契约时启用 |
| Prefix 复用 | 跳过可恢复的共同前缀，剩余行位置连续 | 需要同一位置的 KV、卷积和递归状态。全命中且缺末行预测时，退到可恢复的更早前缀重算，或使用已验证的缓存预测 |
| Speculative verify | 输入未计算的已知 token 与草稿，读取校验所需行 | 保留草稿前的预测或读出最后一个已知位置。须能精确恢复各个允许的接受点，或者有合法重放路径 |

数值条件属于**实现与形状的组合**。例如 [native.delta](../examples/qwen35/native.py) 对单行用递归，对多行用分块计算。即使两个算法数学等价，改变切分、规约顺序或补齐长度仍可能改变结果。不能仅从“支持 prefill 和 decode”推导出任意切分、组批和部分提交都合法。

## 5. 两个推演

### 5.1 混合批、重排和取消

令 `A=(epoch=1, version=7, c=8)`，`B=(epoch=1, version=4, c=32)`。A 追加三个 token，B 追加一个。下表保持对上层返回的预测顺序为 A、B。

| 输入顺序 | `segments` | `positions` | `past_splits` | `readouts` | 两行结果的来源 |
|---|---|---|---|---|---|
| A0 A1 A2 B0 | `[0,3,4]` | `[8,9,10,32]` | `[0,8,40]` | `[2,3]` | A@10，B@32 |
| B0 A0 A1 A2 | `[0,1,4]` | `[32,8,9,10]` | `[0,32,40]` | `[3,0]` | A@10，B@32 |

`T=4, B=2, R=2`，返回 `[2,248320]` 的 logits。A@10 预测位置 11，B@32 预测位置 33。A 的三行都更新状态，包括未读出的 A0、A1。若重排后按段的顺序取 `[0,3]`，结果顺序也变成 B、A，必须相应地还原。任何重排都要同步置换 token、视图、写权、位置、段边界和反向映射。若两个长度相同，形状检查甚至无法察觉身份错配。

- 都成功时，发布 `A=(1,8,11)` 和 `B=(1,5,33)`。即使 `readouts=[]`，只要决定接受，状态推进量仍为 3 和 1。
- B 在发射后、发布前取消时，先令 B 的 epoch 失效。待设备完成，丢弃 B 的结果和输出，旧 B 的已计算前缀停在 32，资源按引用回收。A 可独立发布到 11。迟到的 `B=(1,4,32)` 更新不能覆盖重建后的 B。

### 5.2 试算四个输入，只保留前两个

从另一条长度 8 的快照出发，试算 `x0,x1,x2,x3`，位置为 `[8,9,10,11]`。现在决定只保留 `x0,x1`。这里数的是**实际输入模型的行**。若四个都是草稿，验证第一项还需要位置 7 的预测。若四行中首行是未计算的已知 token，则只接受一个草稿也会保留两行。采样算法如何给出决定独立于状态恢复。

| 检查对象 | 长度 12 的试算结果 | 长度 10 必须可见的状态 |
|---|---|---|
| 6 层全注意力 | 12 个 K/V 张量各多 4 行 | 只暴露最前 2 行增量，拒绝尾部不可见。须验证该前缀与直接运行一致 |
| 18 层 GDN 卷积 | 18 个处理到 `x3` 的窗口 | 18 个处理到 `x1` 的窗口 |
| 18 层 GDN 递归 | 18 个处理到 `x3` 的矩阵 | 18 个处理到 `x1` 的矩阵 |

若实现为第 2 步保留了经过验证的精确检查点，可将它与对应 KV 前缀一起提交。只有第 4 步终态时，先丢弃试算，确认 `S_8` 仍是当前快照并重新取得两行写权，按原数值约定重放 `x0,x1`，再一次发布 `S_10`。修正 token 从位置 10 继续。若原视图已失效或不支持重放，拒绝此次提交。只改元数据中的 48 个结束位置也无法构造缺失的窗口和矩阵。

## 6. 证据和复现

### 6.1 各检查能发现什么

| 检查位置 | 已能发现的错误 | 仍由其他环节负责 |
|---|---|---|
| 标准 MLIR 解析与 verifier | 未定义符号、调用签名错误、把 `view` 用作 `lease` 或把 `lease` 当作 `delta` 返回 | 同类型参数互换、动态索引值、真实别名 |
| [方言和 CTest](../compiler/test_dialect.py) | KV 组不一致、非法 GQA、非因果 mask、写权重复使用、丢失唯一返回、效果不符 | 仅覆盖独立的单操作 Attention 边界，不能证明外部实现确实写了数据 |
| [导入测试](../examples/qwen35/test_import.py)和[样例接线检查](../examples/mlir/test_packed_extend.py) | 真实生成的 24 层 MLIR 中 48 个槽的名称、输入和返回顺序错误。样例中 K/V 交换、把 `readouts` 接成 `segments`、更新种类错误 | 针对给定结构的断言，不能代替通用跨函数验证 |
| 同一测试内的单线程协议模型 | 段表非法、越界读出、错位 position、重排后旧 KV 边界、冲突写权、过期版本、完成前回收、二次提交、缺槽和伪造部分提交 | 只模拟权限、完成与结束位置，不分配页，不验证实际并发 |
| IREE CPU | 从样例克隆闭合的 `@select`，实际运行 BF16 四行取两行、重排和空读出 | 没有执行外部 `@layers` 和 `@head`，没有运行 packed 整模 |
| [真实权重检查](../examples/qwen35/check_prefix.py) | 比较原前缀、重放结果、HF 各层状态及下一步 logits，捕获只裁 KV 的错误 | 单请求 eager，无调度器、共享页、真实取消或草稿采样 |

### 6.2 本次新增的单序列实验

使用固定[模型版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，Python 3.12、PyTorch 2.11.0、Transformers 5.14.1，H20 使用 CUDA 13.0。两端均使用原始 `torch.mlp`、BF16 权重、FP32 递归状态，HF 使用 eager attention 与 PyTorch GDN。取 [第二条提示](../examples/qwen35/reference.py) 的前 13 个 ID，前 8 个是前缀，接下来 `[13,357,3618,5435]` 是试算输入，`1330` 作为不同于 `3618` 的固定修正输入。

先用快照副本直接执行两行。再从原快照试算四行并重放前两行，检查原快照未变、重放与直接执行一致。独立 HF 仅运行 `8 → 2 → 1`，在长度 10 对照 48 个状态及末行预测，再比较同一修正输入后的 logits。反例将试算 KV 裁到 10、沿用第 4 步 GDN 终态。它通过现有 `check_cache` 的形状和 dtype 检查。

| 设备 | 重放与同设备 HF 相等的槽 | 重放后下一步 logits 最大绝对差 | 只裁 KV 后不同的 K / V / 卷积 / 递归槽数 | 只裁 KV 后下一步 logits 最大绝对差 |
|---|---:|---:|---|---:|
| CPU，arm64 | 48/48 | 0 | 0 / 0 / 18 / 18 | 11.375 |
| NVIDIA H20 | 48/48 | 0 | 0 / 0 / 18 / 18 | 11.390625 |

比较均在同一设备和相同切分下逐元素进行。该输入的 KV 前缀恰好一致，36 个 GDN 槽全部错位。结论只涉及这次重放的正确性与一个具体反例，未测性能，也未证明不同切分总能得到相同的浮点结果。

### 6.3 已有 H20 证据

[RFC 0004](qwen35-implementations.md) 记录了三条提示共 28 个生成 token、逐步 logits、两处 mixer 输出和最终 48 个状态的单请求对照。另有 96 步 Graph 连续差分和原执行器的 106 次回放、4 次容量回退。这些历史数据没有覆盖本次的部分接受反例，也不能证明多序列隔离、跨层原子发布或取消已实现。

### 6.4 复现命令

在仓库根目录运行。前两条只需要 `uv`，完整 CPU 回归也不需要模型权重。

```bash
uv run --no-project --python 3.12 examples/mlir/test_packed_extend.py
uv run --no-project --python 3.12 examples/qwen35/test_import.py
bash examples/check.sh cpu
```

按 [MLIR 21.1.8 构建说明](../examples/mlir/README.md#构建独立的-rsi-opt) 准备 `rsi-opt`，运行标准检查、注册方言检查和变换前后回归。CTest 同时检查非法输入的预期诊断。

```bash
ctest --test-dir build/native --output-on-failure
build/native/rsi-opt examples/mlir/packed-extend.mlir \
  '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)'
RSI_OPT="$PWD/build/native/rsi-opt" bash examples/check.sh cpu
```

真实权重检查另行执行。按[快照与环境说明](../examples/qwen35/README.md#复现) 设置 `MODEL`。CUDA 命令在已准备环境、仅暴露一张已分配的 GPU 时执行。脚本退出 0 表示重放符合参考且观测到错误路径偏差，最后一行输出逐类计数与误差。

```bash
uv run --no-project --python 3.12 examples/qwen35/check_prefix.py "$MODEL" --device cpu
python examples/qwen35/check_prefix.py "$MODEL" --device cuda
```

## 7. 最小迁移顺序

1. **先把单请求接到新边界。** 在现有入口外固定 `segments=[0,T]`、`readouts=[T-1]`，将新 `Cache` 暂存到调用者，保留旧快照到验收完成。引入带版本的按序列提交检查，复用上面的直接执行与重放对照。保持原入口和权重绑定可用。
2. **再开放多读出与分段。** 先让每段分别跑单序列参考，接入可执行的选行和输出头。对每个候选逐项验证 `unpack(pack(...))` 后的逐行预测、所有槽、下一步续跑、批次重排和取消。通过后才允许共享一次设备调用。
3. **最后引入外部存储。** 在确有复制成本的组上扩展有类型的权限和效果验证，先验证单序列单组，再做多组共同发布、异步释放和共享前缀。分页、CUDA Graph 地址绑定、完整 Engine IR、分布式提交和推测采样算法均留待后续。每一步保留显式状态路径作为对照和适用域内的回退。
