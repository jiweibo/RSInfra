# RFC 0002 · 如何用上层 IR 组合推理优化

**Draft，设计提案。** [总览](../README.md) · [基础契约](ir-runtime.md) · [混合批次样例](../examples/mixed-step.json)

本文定义未来 Engine IR 需要表达的行为。当前先做 [RFC 0003 · MLIR 模型编译器](mlir-model-compiler.md) 和 [RFC 0005 · Model IR 与 State IR](model-state-engine-ir.md)，用混合批次、取消和部分接受检查调用边界。下文伪 IR 是语义说明，不是另起一套语法或要求先实现调度器。

不要把整个引擎表示成一张不断长大的算子 DAG。**模型是带显式状态输入输出的增量函数；引擎是由到达、完成、取消等事件驱动的状态机；一次提交给设备的工作才是有限 DAG。** 三者的生命周期分别是模型版本、服务进程、一次在途任务。

本文以 decoder-only、自回归、线性 draft 为例。目标是兼容表达 vLLM 类优化，而非复制其内部 API。伪 IR 中的 `@` 是静态符号，`%` 是有类型的值；运行时数据不生成新的 IR 模块。

## 1. 仍然只有 Program 和 Plan 两级

```text
Program IR                                        不随设备和负载变化
  model  @decoder.extend  单条序列对模型状态的增量计算（MLIR）
  serve  @generate        单条请求允许的事件、采样、终止、可见性
                │ Implementation 精化 + 组合检查
Plan IR                                           按部署版本编译
  serve  @loop            选取工作、组批、验证、结果提交的事件处理模板
  state  @storage         状态分组、所有权、物理布局、回收策略
  dist   @placement       张量分片、层到 stage、上下文分工、消息依赖
                │ 编译                            │ 每次调度填入值
  host handlers + rank-local DAG templates  ←  StepFrame（数据，不是 IR）
                │
  MLIR tensor regions → IREE / 原生库       通信和状态操作 → Runtime
```

`model / serve / state / dist` 是同一套类型系统里的四类操作，不是四个独立编译器，也不是每个特性一个 dialect。**Program 给出单请求参考行为，Plan 解释如何让多请求、多 token、多设备的并发执行等价于它。**

| 优化 | 改写哪个对象 | 必须保持的条件 |
|---|---|---|
| Continuous batching | 每次重新选择可执行的请求片段，合并为 segmented batch | 按请求拆开后结果不变，不依赖批次行号 |
| Chunked prefill | 同一请求的一段输入拆成多次增量调用 | 切分处的状态足以继续，位置和 mask 不重置 |
| Prefix cache | 以匹配的已计算状态替代部分输入计算 | 可观测输出和后续所需状态都可恢复 |
| Speculative decoding | 多次生成转移改成 propose → verify → resolve | 只提交有效前缀，满足原采样及停止契约 |
| TP / PP / CP | 改写值、层和逻辑位置的映射，插入通信 | 还原全局计算，所有参与者同意同一个请求结果 |
| Paged KV / offload | 改写逻辑状态的存储与移动 | 地址可变，逻辑读视图、隔离与生存期不变 |

## 2. Model IR：先定义一条序列能做什么

不要以 `forward(input_ids[B,S], block_tables, tp_rank, is_prefill, ...)` 作为模型契约。这里既没有固定的 B，也不要求所有工作都读写标准 K/V。以一族简化的 GQA 模型为例：

```text
model @decoder(weights = @checkpoint) {
  axes  layer=24, q_head=8, kv_head=2, head_dim=128, hidden=1024, vocab=V
  state @history[layer] : CausalKV<kv_head,head_dim> {visibility = prefix_inclusive}

  fn @extend(%x: Token[N], %pos: Position[N], %s: StateView<@history>,
             %select: RowSet<N>) -> (Scores[|select|,V], StateDelta<@history>) {
    %h0 = embed @weight.embedding(%x)
    %h, %d = model.layers [0,24) carry(%h0) collect(delta) {
      ^layer(%l, %in):
        %q, %k, %v = model.qkv @weight[%l](norm1(%in), %pos)
        %a, %dl = model.attend_append(%q, %k, %v, %s[%l], %pos)
                  {head_map = floor(q_head_id / 4), causal = true}
        %r = add %in, project_o(%a)
        yield add(%r, mlp(norm2(%r))), %dl
    }
    return lm_head(final_norm(gather(%h, %select))), %d
  }
}
```

`qkv` 包含本模型的位置处理；层内权重按 `%l` 绑定。`%select` 只约束需要返回哪些位置的预测，不影响哪些行更新状态。`StateDelta` 是逻辑增量，不要求复制 KV 张量，编译后通常是私有写区的句柄。`@extend` 不采样、不向客户端输出、不持有调度器。若某个 drafter 需要中间层 hidden states，给模型声明具名的可选输出端口和取行规则，禁止隐式读取已被融合或回收的 buffer。

### 模型必须声明可用的变换条件

令 `F(S, X)` 表示用 `@extend` 计算 X 后应用其 delta 所得的状态。以下是实现需要满足的语义性质，不是只凭标记就自动成立的保证：

- **可切分**：`F(S, X ++ Y) ≃ F(F(S, X), Y)`，且相同逻辑位置上的预测等价。Y 的 position 和 mask 沿用原序列。双向视觉前缀可能只能整段计算，需声明 `legal_cut`，不能套用纯因果规则。
- **可组批**：`unpack(batched_extend(pack(items)))[i] ≃ extend(items[i])`。同一请求不同分段不得相互越权；不同请求不能相互注意。数值等价由固定的精度契约定义。
- **可截断**：验证 `X ++ D` 后能取出与仅运行 `X ++ D[:a]` 等价的状态。对逐位置 KV 可截有效长度；对只保留末态的 SSM，需要中间检查点或重算。没有恢复路径就禁用该 spec 实现。

因此 HF 导入器的产物除了权重映射，还要包括 **状态模式、合法切分点、位置语义、可选输出和恢复能力**。可在同一模型里声明 `CausalKV`、`WindowKV(W)`、`Recurrent` 或只读的 `EncoderMemory`；不要让全局 `kv_len` 成为所有状态类型的物理定义。

## 3. Engine IR：调度的是 token 区间，不是阶段

### 3.1 单请求的参考语义

对线性自回归请求，定义 `H = prompt ++ 已接受的生成 token`，`n = len(H)`，`c` 为 target 已提交计算的逻辑前沿。初始可以从合法缓存命中处开始。`extend(H[c:n])` 使状态追上 H，末行分布产生下一个 token，检查停止条件并按流式协议发布。新 token 加入 H 时，**它本身通常还没有 KV**。这是参考语义，不要求线上真的逐 token 调这个函数。

```text
Request   = (id, epoch, version, H, c, state_refs, sampler, stop_state, emit_seq)
Proposal  = (base_version, draft_ids, proposal_evidence, draft_state_ref?)
Work      = (request_ref, base_version, known=[c,e), draft_count=k, readout)
Decision  = (request_ref, base_version, keep_until, append_ids,
             sampler_delta, stop_delta, output_events, terminal)
```

`request_ref = (id, epoch)`，其中 `epoch` 隔离取消、抢占和重建；`version` 标识一次请求状态快照。候选绑定同一个请求和版本，不能复用旧前缀上的提案。`keep_until` 是 target 状态保留的右开端点，不是要发送的 token 数。`append_ids` 和 `output_events` 分开，因为 EOS、停止字符串和流式分词可能使已接受 token 并不立刻对外可见。

同步首版的 `Work` 静态形状为上述记录，值由每轮策略填入。运行时验证：

```text
0 ≤ c < e ≤ n                  # 本次从已知历史接着算
0 ≤ k ≤ len(proposal)          # 未使用的候选不计入本次验证
k > 0 ⇒ e == n                 # 不能跳过尚未处理的已知输入
actual_input = H[c:e] ++ proposal[:k]
q = e - c + k                  # target 本次计算行数，不是输出数
```

若 `e<n`，只推进状态，不生成新 token，仍可能需要返回 prompt logprobs；若 `e=n`，读出最后一个已知位置和 k 个候选位置的预测。此时 `k=0` 自然退化为普通生成。完全命中且没有可用末行预测时，先缩短复用前沿以重算末行；已有可信 scores 时可走独立 `sample_only`，不伪造空 forward。

### 3.2 有界事件处理模板

```text
serve.loop @continuous {
  on arrive(r)          { install(r, state.lookup_compatible_prefix(r)); wake() }
  on cancel(r)          { invalidate_epoch(r); suppress_output(r); retire_after_fences(r) }
  on ready_or_credit()  {
    %w = policy.pick(snapshot, budgets)                // Work[]，不是页号
    %tx = state.try_reserve(validate(%w))             // 失败返回背压或缩批，不推进 c
    %frame = serve.bind(%w, %tx)                     // pack、读出行、设备视图
    %ticket = track(%tx, versions(%w))               // 先登记在途工作，防止重复派发
    dist.submit @step(%ticket, %frame)               // 立即返回，不阻塞其他请求
  }
  on complete(ticket, evidence) {
    %ds = serve.resolve(evidence)                    // 每请求一个 Decision
    for_each_request(ticket) {
      commit_if_current_or_abort(%ds, ticket)        // 一次决定覆盖所有状态组
    }
    release_credit(); wake()
  }
  on failure(ticket)    { quarantine_or_abort(ticket); wake_when_safe() }
}
```

`submit` 到 `complete` 之间可以有别的批次。`resolve` 是逻辑操作，采样和验收可在末级 GPU 完成，不把全量 logits 拷回 CPU。`policy.pick` 可以改变优先级、分块、抢占和 draft 长度，但受 token、请求数、各状态池可用页、encoder 工作量、在途槽位及公平性约束。没有可执行工作时等待事件，而非空转。

**Continuous batching** 就是每次有可用执行槽位时重新填 `Work[]`。输入行的 pack 顺序不等于请求身份。可以保留常驻 worker 请求表，只传新增、更新和删除项。若某 backend 不支持混合形状，可按能力拆成两个物理 launch；逻辑工作和提交规则不变。

### 3.3 静态计划和动态值的界线

| 构建时固定 | 每轮 `StepFrame` 填入 |
|---|---|
| 事件处理程序、可选分块策略、预算上限 | `ticket`、请求版本、segment 顺序、实际长度 |
| 形状桶、是否允许混合、可用采样与 spec 路径 | `row_splits`、全局逻辑位置、候选数量、`readout_rows` |
| 状态 ABI、页规格、owner 映射、group 拓扑 | 各 group 的 block table 增量、slot mapping、租约 |
| 各 rank 的 DAG 模板与通信顺序 | 激活的模板、microbatch 编号、依赖事件、有效行 mask |

不需要让 Agent 每轮生成一张图。可用常驻结构化数组和 GPU buffer 表示 frame，只更新变化字段。padding 行必须屏蔽状态写入、验收、RNG 和输出；只屏蔽最终 logits 不够。

### 3.4 哪些地方使用 SSA，哪些不用

一次 handler 或一次 step 内，普通值使用 SSA，异步结果用 `Future<T>` 和 `Event`，写权限用只能消费一次的 `Lease<W>`。跨事件的队列、请求表和页池是**具名持久资源**，不是把全局状态串成一个 SSA 值。操作声明精确到请求、状态组和区间的 effect：

```text
state.bind     reads committed(r,g,[0,c))  borrows tentative(r,g,[c,e+k)) for_write
serve.resolve  reads scores, proposal      produces Decision(r,version)
state.finish   consumes txn(r,version)     commits(valid_prefix) | aborts
serve.emit     requires committed(r,version+1,emit_seq)
```

这里的区间针对全因果 KV。不同请求的非别名写区可以并发，只读前缀可共享；同一暂存区的读必须依赖其写完成。静态 verifier 检查所有资源路径都以 `finish` 结束、无重复消费、发流受提交支配；动态页号别名、当前版本和设备完成状态由 Runtime 再检查。**不要给整个引擎串一条全局 effect 链**，否则 IR 会禁止原本合法的异步重叠。

## 4. 用一次混合批次检验这个抽象

[样例数据](../examples/mixed-step.json) 使用从 0 开始的行号、右开区间；只要求生成读出，无 prompt logprobs。A 命中 32 个前缀 token，B 正常 decode，C 要验证三个草稿。假设本轮 target 有 9 行预算。

| 请求 | `(c,n)` | 已知输入 `[c,e)` | k | 打包后行号 | 必要的预测行 | 目标 |
|---|---|---|---:|---|---|---|
| A | (32,48) | `[32,36)` | 0 | 0–3 | 无 | 继续 prefill |
| B | (9,10) | `[9,10)` | 0 | 4 | 4 | 生成一个 token |
| C | (31,32) | `[31,32)` | 3 | 5–8 | 5–8 | 验证 `d0,d1,d2` |

```text
row_splits   = [0, 4, 5, 9]
positions    = [32,33,34,35 | 9 | 31,32,33,34]
readout_rows = [4,5,6,7,8]
```

`readout_rows` 是逻辑上需要的行，后端也可计算额外行再丢弃。C 的第 5 行输入是位置 31 的已知 token，预测 `d0`；第 6 行输入是 `d0`，预测 `d1`。假设接受 `d0`，拒绝 `d1`，并产生修正 token `z`：

| 请求 | 计算了几行 | `keep_until` | `append_ids` | 新 `(c,n)` |
|---|---:|---:|---|---|
| A | 4 | 36 | `[]` | (36,48) |
| B | 1 | 10 | `[b]` | (10,11) |
| C | 4 | 33 | `[d0,z]` | (33,34) |

C 保留位置 31 和 32 写入的 KV，丢弃位置 33、34 的候选写入。**`z` 是位置 33 的新历史，不是位置 33 上已写入的 `d1`，下一次必须用 `z` 重算该位置。** 如果 B 此时完成，下一次可以直接用新请求 D 替换 B，不等待 A 或 C 结束。

### Spec decode 是生成协议的实现，不是模型的布尔开关

```text
impl @linear_spec : @generate {
  proposal = propose(history, optional_aux)                  // 独立 draft / n-gram / MTP 等
  scores, tentative = target.extend(known ++ proposal[:k])
  a, extra = verify(scores, proposal_evidence, sampling_policy)
  return resolve_prefix(tentative, a, extra, stop_policy)
}
```

对于已处理到 `e=n`、无提前停止的经典线性验证，接受 `a ∈ [0,k]` 个草稿，`keep_until=n+a`，`append_ids=draft[:a] ++ [extra]`。全接受时 `extra` 来自末行 target 分布；部分接受时是修正结果。若先遇到 EOS、停止条件或长度上限，按逐 token 参考顺序截断，不能多提交 bonus、状态或随机数进度。draft 的状态单独按其协议对齐或重建，不假定它和 target 拥有同样的前沿。

- Greedy 路径逐位置比较 target 的选择。经典随机 speculative sampling 需知道实际提案分布 `q` 与按正确前缀处理过的 target 分布 `p`，以 `min(1,p(d)/q(d))` 接受，拒绝时按归一化的 `(p-q)⁺` 采样；不能简单改成重新从 `p` 采样。其他验收算法需独立约定。
- `proposal_evidence` 的类型由 verifier 决定，可能是 logits、可重建分布或确定性建议。只给 token ID 不足以兼容所有验收算法。分布等价不自动保证同 seed 与非 spec 路径逐 token 一致。
- 树状候选以后扩成 `parent[] + branch_visibility + selected_path`，按路径提取状态。**线性的 `keep_until` 不能直接表示树上选择**，首版拒绝这类计划。

## 5. State IR：同一逻辑状态可以有不同存储方式

```text
model.state  @history[layer] : CausalKV                 // 语义：哪些位置可读
state.group  @g0 = layers[0:12]  on @stage0             // 计划：哪些层共用块表
state.group  @g1 = layers[12:24] on @stage1
state.layout @g0,@g1 = paged(local_page_tokens=16,
                             head_owner=@kv_heads, position_owner=@dcp, stripe=1)
```

把**逻辑可见范围、物理驻留、在途写入**分开。逻辑状态可以包含不在本卡的页；已预留的页也不一定有任何可读 token。每个 group 独立指定存储、分片和恢复方式。共享块表不表示层间共享 KV 内容。

| 操作 | 语义要求 | 允许替换的实现 |
|---|---|---|
| `lookup / attach` | 同一隔离域与语义身份，所有必需的层均可恢复到共同边界 | 前缀索引、远端命中、窗口检查点 |
| `reserve / fork` | 固定读依赖并给出独占的暂存写权限 | 页池、尾页 COW、预留深度 |
| `bind / move` | 从逻辑位置生成设备视图；复制完成前不能读新位置 | block table、重排、offload、跨实例传输 |
| `resolve / abort` | 各组应用同一个决定，未验收尾部永不对请求可见 | 截短有效区、选取快照、重算 |
| `publish / retire` | 只有可安全复用的状态才能跨请求共享；引用和设备依赖全部结束后才可复用内存 | 保留、淘汰、异步回收 |

三个常见错误：

1. **把容量当成有效长度**。lookahead 可只分配不计算；拒绝时可保留物理容量，但不能把旧值当作有效 KV。若保留与丢弃的位置同页，不能释放整页。
2. **把抢占当成回滚输出**。抢占保留 H 和已发布序号，使旧票据失效，之后从安全检查点恢复或重算。重算不得重复采样或发出旧 token。
3. **把 KV 迁移当成指针赋值**。P/D 分离需要版本化 `export → transfer/reshard → ready → attach` 依赖；发送侧在接收确认或安全失败前保留源数据。布局不兼容且没有转换器时拒绝直连。

## 6. Dist IR：先描述全局值，再描述谁算、谁存、谁通信

不设计 `tp_forward`、`pp_forward`、`cp_forward` 三套模型。用命名轴、值布局、stage 和 group 映射来组合。区分 **物理 mesh 轴** 与 **已有 rank 上的通信子组**。

```text
mesh @replica = [pp=2, pcp=1, tp=4]             // 共 8 个 rank，编号 4*pp+tp
stage @stage0 = layers[0:12]  at pp=0
stage @stage1 = layers[12:24] at pp=1
layout @q_heads  = shard(q_head, tp)            // 每 rank 两个 Q heads
layout @kv_heads = owner(kv_head = tp // 2)     // 每两个 TP rank 需要同一个 KV head
group @dcp = within_stage(group_by = tp // 2)   // [0,1] [2,3] [4,5] [6,7]
layout @history = shard(position, @dcp, stripe=1) per @kv_heads
```

这是一个用于解释布局的假想 GQA 计划，不是 Qwen2.5-7B 配置，也不是某个版本 vLLM 已验证支持该组合的声明。

### TP：值的分片与归约

`Replicated`、`Shard(axis)`、`Partial(reduce_op)` 是不同的值类型。例如 QKV projection 按输出通道切分，输出投影沿输入通道切分后得到 `Partial(sum)`。后继若要求复制的残差流，就插入 `all_reduce(sum)`；若允许分片，可以用 `reduce_scatter` 并继续传播分片。不能将局部部分和直接拿去加完整 residual。权重加载、Q/KV head 映射和 tied weights 必须与切分一致。

### PP：区域放置、通道和反馈边

`stage0 → stage1` 传的是跨切分点仍然活跃的全部值，例如 hidden 与独立的 residual，不是固定一个 tensor。各 stage 在自己的层上持有状态。通道携带 `(bundle, ticket, microbatch, edge, layout)`，上下游对齐行序和形状；队列有 credit 上限。

```text
时隙          0                1                2
stage 0       forward μ0       forward μ1       ...
stage 1       -                forward μ0       forward μ1
反馈          -                resolve μ0 →     下一次依赖 μ0 的 decode 才可用其结果
```

`μ0/μ1` 可来自独立请求。末级产生采样/验收结果，权威提交点校验请求版本和必要的完成依赖，将同一决定传给各 stage。前级不能因本地 forward 完成就把整段草稿发布为有效前缀。依赖可由设备事件和有序消息兑现，不要求每请求一次全局 CPU barrier。若部分 rank 失败且状态不明，隔离整个相关执行组。

### CP：计算分工和持久存储是两件事

- **PCP（prefill）**：划分 query 位置的工作量。局部行必须保留全局 position 和因果边界，通过 KV 交换、分块 attention 或其他实现获得所需历史，并恢复全局读出顺序。切了计算不代表 KV 也按同样方式分片。
- **DCP（decode）**：划分持久 KV 的逻辑位置。在上例中复用 TP 中需要同一 KV head 的两个 rank，并不再乘一次设备数。即使由 prefill 写入，也必须遵守后续读取的布局或执行显式转换。
- **归并规则**：对于同一个 query/head，先保证对应 owner 有可用 Q。若局部计算给出归一化的 `oᵢ` 和 `lᵢ = logsumexp(scoresᵢ)`，全局为 `L=logsumexp(lᵢ)`、`o=Σ exp(lᵢ-L)·oᵢ`。不能直接把局部 softmax 输出求和。无有效 key 的分片贡献为零；全空行按 mask 契约处理。最后恢复 TP 期望的 head 布局。通信算法和是否融合属于 Implementation。

把第 4 节的 C 放到这里。对于每个 KV head，在所属 DCP 子组中，位置 `p` 的组内 owner 为 `p % 2`，owner 上的局部序号为 `p // 2`。再用局部块表解析真实页：

| 全局位置 | 组内 rank | 局部页序号 : offset | 验收后 |
|---:|---:|---|---|
| 31 | 1 | 0:15 | 保留已知 token |
| 32 | 0 | 1:0 | 保留 d0 |
| 33 | 1 | 1:0 | d1 失效，后续写 z |
| 34 | 0 | 1:1 | d2 失效，**不能释放仍含 d0 的页** |

这就是为何 `Decision` 使用**全局逻辑位置**，不能使用“每张卡删掉两个 slot”。PP 各 stage、每个 head 和每个 owner 都从同一个 `keep_until=33` 推导本地有效区。

### 编译阶段的拒绝条件

- `mesh` 与 `group` 分开校验，不能写死 `world_size=TP×PP×CP`。在下述 vLLM 快照中，单副本物理规模为 `PP×PCP×TP`，DCP 复用 rank；没有 PCP 时 DCP 必须整除 TP。仍需验证 head 映射、模型、后端和通信算法，整除只是必要条件。
- 若并行实现需要的值布局不同，必须存在已计入资源和延迟的 `reshard`。按 group 校验 collective 的参与集合、顺序和相容 shape，验证跨 group 的等待依赖无环；空工作 rank 也不能擅自跳过其他 rank 需要的 collective。
- 不把 `supports_spec && supports_cp` 推导为 `supports(spec+cp)`。能力匹配以 `(model, state_groups, algorithm, mesh, shape_domain, backend_version)` 的组合为单位。已发起通信后不能由单 rank 临时改走另一条分支。

## 7. 异步与 RSI 的边界

首版沿用 [RFC 0001](ir-runtime.md) 的限制：同一请求最多一个未提交 step，不同请求批次可以并发。若要表达同请求的异步调度，增加 `pending[] = (ticket, parent_version, reserved_span, output_future, leases)`。**已派发前沿不是已提交前沿。** 后续工作可以预留、打包，依赖的 token 或状态尚未就绪时用 future；执行前需兑现依赖，或明确具备分支隔离和撤销能力。父任务拒绝、取消或被抢占时，修正或废弃依赖它的后续工作，迟到的旧结果不能再次回退新版本。

Agent 的最小补丁应标注变换对象、前提和需重验的依赖，例如：

```text
replace @loop.pick   by @latency_aware_chunks   requires legal_cut
replace @generate    by @linear_spec(k<=3)      requires recover_prefix, verifier_abi
replace @placement   by @tp4_pp2_dcp2           requires compatible_head_groups
rebind  @storage, @step, @channels, @dispatch     // 根据依赖自动计算，不能由候选省略
```

先用串行参考执行器验证 `unpack` 后的逐请求状态与输出，再测真实后端。优先尝试反例：重排 A/B/C、让 `a=0..k`、跨页拒绝、EOS 出现在草稿中、PP 末级前取消、共享前缀抢占后收到旧完成事件、给空工作 rank 注入不匹配的 collective。**引擎部分先用 `Work → StepFrame → Decision` 的 CPU 参考语义和这些守恒检查验证模型边界**，不急于实现分布式 runtime。验证方法参见 [RSI 验证计划](rsi-validation.md)。

## 8. 与 vLLM 的对照依据

只读静态追踪（TRACE / working），本地 vLLM checkout `bbeefbde4d0914d96e92674cce4458e0bcce4b22`，相对路径以下均从该仓库根目录起算。这里只核对机制，未启动 vLLM，未验证特定模型、后端和并行组合是否可运行。上文的显式事务、IR 类型及示例是 RSInfra 提案，不是 vLLM 接口。

| 源码定位 | 在设计中采用的事实 |
|---|---|
| `vllm/v1/engine/core.py:706,768` · `step / step_with_batch_queue` | 调度、异步执行、处理取消及结果回填可以在不同时间发生 |
| `vllm/v1/core/sched/scheduler.py:809,915,2122,2809` · `schedule / _update_after_schedule / update_from_output` | 按 token 进度安排工作；可先推进计数，再按拒绝量修正。RSInfra 显式区分 pending 与 committed |
| `vllm/v1/core/sched/output.py:278`、`vllm/v1/worker/gpu/model_runner.py:1574,1646,1696` | 请求增量、scheduled token 和 draft 信息进入 worker，再产生行边界和读出索引 |
| `vllm/v1/core/kv_cache_manager.py:406,519,801`、`vllm/v1/kv_cache_interface.py:801` | 前缀命中、lookahead 分配、可缓存范围和 cache group 是不同问题 |
| `vllm/v1/worker/gpu_worker.py:1636,1659`、`vllm/v1/worker/gpu/model_runner.py:2422,2455,2461,2564` | PP 的中间值前向传输、末级采样反馈、下一轮提案是不同依赖 |
| `vllm/model_executor/layers/linear.py:1152,1888`、`vllm/config/parallel.py:597,826,1291`、`vllm/distributed/parallel_state.py:2360` | KV head 可复制，投影可归约；物理规模和 DCP 组分开构造 |
| `vllm/v1/worker/gpu/pcp_manager.py:166,469`、`vllm/v1/worker/gpu/block_table.py:404`、`vllm/v1/attention/ops/dcp.py:480,544` | PCP 能力与行划分、DCP 本地 slot 映射、基于 LSE 的结果合并需要独立表达 |
