# IR 与运行时契约

[架构总览](../README.md) · [MLIR 模型编译器](mlir-model-compiler.md) · [实验与发布](rsi-validation.md)

本文描述语义契约，以下 `Contract`、`Implementation` 等是概念类型，不是要求另写一套 Python 图 IR。模型编译顺序和 MLIR 表示以 RFC 0003 为准。

要回答的核心问题是：**给定一个 IR 区域，换掉它以后，调用者凭什么还能使用相同的输入、状态和结果？** 对于无状态算子，答案是张量和数值契约；对于推理引擎，还必须约束状态变化、资源生命周期和可观察事件。

## 1. 一个语义层，一个计划层，多个后端

| 表示 | 回答的问题 | 包含 | 不包含 |
|---|---|---|---|
| **Program IR** | 模型和服务必须做什么？ | 具有类型的 SSA 计算区域、符号维度、状态句柄、effect、请求状态机和可选能力 | 页地址、具体 kernel、GPU 数量 |
| **Plan IR** | 在给定设备和负载上怎样做？ | 区域与实现的绑定、物理表示、调度策略、工作区、依赖和同步、有限的形状分派 | 某条线上请求的内容、真实指针、Python 回调 |
| **后端产物** | 哪些代码真正执行？ | 库入口、已编译 kernel、runner、可重建的 CUDA Graph 捕获配方 | 在线搜索、任意候选动态加载 |

`Implementation` 是连接两层的**精化规则**。同一计算既可以直接降低到外部库，也可以先展开成更小的 Program 区域。调度策略也是实现，但其输入是只读快照，输出是建议动作。所有实现经过同一套匹配、验证和版本管理，不要求用同一种语言编写。

```text
Contract       = (id@version, inputs, outputs, shape_constraints,
                  state_and_effects, observable_rules, numeric_policy)
Implementation = (id@revision, implements, requires, provides,
                  resource_bound, body, schedule?, dependencies)
body           = Decompose(mlir_region) | MLIR(module_ref, symbol)
               | Policy(bounded_rules) | Kernel(artifact_ref) | External(adapter_ref)
schedule       = Transform(module_ref, entry)
Plan           = (program_id, target, bindings, state_layouts,
                  step_dag, memory_plan, dispatch, fallback)
Bundle         = (plan_id, locked_dependencies, artifacts, capture_recipes,
                  validation_record, release_signature)
```

这些是设计类型，不是某个框架的 API。`requires` 声明适用域，例如 dtype、stride、设备能力、对齐及页面格式；`provides` 声明实际输出、布局和可观察 effect。`resource_bound` 是按形状计算的资源上界，不是性能预测。成本预测和测试证据单独存放，不能由候选自报后直接生效。

### 递归展开到哪儿为止

```text
Generate@1
 ├─ External(vllm.stock)                         整个引擎由 vLLM 执行
 ├─ External(vllm.adapter, slot = nn.silu_mul)   只暴露已适配位置
 └─ Decompose(native.generate)                   自有运行时
      ├─ Schedule(snapshot) → intents
      ├─ Step(batch, state) → logits, tentative_state
      │    └─ DecoderBlock × L
      │         ├─ Attention → QKV / RoPE / KV write / KV read + attention / O
      │         └─ MLP → gate_up / silu_mul / down
      └─ Sample + Commit → events, next_state
```

这是三种可选绑定，不是三个串行环节。一个 `Attention` 实现可以覆盖整个区域，不必保留拆分后的 kernel 边界。`Decompose` 只能替换具有明确输入、输出和副作用的闭合区域；不能跳过其他使用者的中间结果。展开要有终止条件，拒绝循环依赖和超出搜索预算的规则。生成循环是显式的状态机，不靠递归展开 token 数实现。

### 什么必须保持不变

- **计算**：在声明的输入域内符合参考算子的精度规则；形状、stride、dtype、别名、padding 和 workspace 均满足调用方契约。数学公式相同不保证不同舍入顺序可接受。
- **状态**：给定逻辑等价的初态，执行后解读出的可见状态和输出仍等价。物理页号可以不同，不能改变 token 对应的位置、有效长度或可见范围。状态 effect 用线性写句柄和可共享的只读视图表达；DAG 不得越过相冲突的读写重排。
- **策略**：新调度器不要求输出相同批次，而要满足合法转移、预算、公平性、每请求的顺序和最终进展。参考测试比较允许的事件序列，不逐项比较 batch ID。采样随机数按请求和逻辑位置管理，不按 batch 行号管理。
- **近似变换**：量化、KV 降精度、丢弃上下文、近似采样不是默认等价替换。必须有单独的质量契约和显式许可。精确模式不静默降级。

## 2. Planner 如何生成能执行的组合

先过滤不可行组合，再优化可行组合。不能独立挑出最快的 scheduler、allocator 和 attention kernel 后直接拼接。

1. **确认需求**：输入为固定的 `Program`、硬件与软件指纹、请求能力、SLO、历史负载分布。生成最保守的可行基线。没有完整覆盖时拒绝加载，而不是留下空分支。
2. **先绑定长生命周期状态**：确定 owner、并行切分、KV 格式与页大小、权重布局。把这些约束传给所有使用者。转换若必要，必须显式进入 DAG，计入时间、额外显存和同步。
3. **选择区域覆盖**：枚举少量可行的融合/拆分，再按预期收益筛选。每个 effect 恰好执行一次，每个输入有来源，每个输出有消费者或明确释放点。结合实际 step 回放选择，而非累加孤立的 microbenchmark 时间。
4. **编排执行**：按内存生存期规划 buffer、stream 和 event，确定形状桶、padding、capture 与 eager 路径。为每个可达输入证明存在兼容分支；不能证明的动态条件在产生副作用前检查。
5. **构建与封存**：固定模型内容、契约、编译参数、backend ABI、设备能力、驱动/运行库兼容范围和候选依赖。加载时检查指纹，在本进程分配实际地址并 capture。CUDA Graph 实例和设备指针不能跨进程复用。

首版不做全局组合求解。每轮从一个已验证计划出发，修改一个区域或一组有共同状态 ABI 的区域，重新验证依赖闭包。缓存键至少包含语义版本、实现及依赖内容、设备和输入域；对旧计划的补丁不能自动套到另一个基线上。

### 实例 A：不改变状态的替换

[候选 JSON](../examples/gate-candidate.json) 描述的是一个补丁，不是发布物。假设在 TP=1 下已从 checkpoint 核实 `I=18944`，`P` 是物理 token 行数，含 graph padding。语义为：

```text
nn.silu_mul@1(x: bf16[P, 2I]) → fresh bf16[P, I], effects = ∅
    y[p, i] = silu(x[p, i]) * x[p, I+i]    // 舍入由引擎的数值契约指定
```

- Planner 展开 `layers[*]`，核实每个站点的真实布局、输入域和别名。若实际为交错排列、TP 切分或有 in-place 依赖，拒绝这个补丁。候选不能自己缩窄原契约。
- 对 `P ∈ {1,2,4,8,16}` 的静态图，构建时把候选绑定到对应图；其他图保留原实现。动态 eager 路径若不能低成本确定条件，继续走原实现。不是每层经过一次 Python 注册表查询。
- 例如 7 个有效 token 被 pad 到 8 行，应按 8 行选择；17 行被 pad 到 32 行则走基线。padding 不能触发额外的 KV 提交或采样。
- `source_ref` 和 `transform_ref` 分别指向 [MLIR 实现](../examples/mlir/silu-mul.mlir) 与 [变换配方](../examples/mlir/tile-silu.mlir)。独立执行算子不代表通过模型验证；还要检查数值策略是否匹配、是否打断原有融合及其端到端影响。

### 实例 B：带状态的 Implementation 如何用 IR 表示

以单层、全因果 GQA 为例。输入 Q、K 已按逻辑位置做完 RoPE。`%rows` 把每个有效行映射到请求和逻辑位置，`%tx` 是该层的暂存写权限。下面两种实现都必须返回注意力结果和更新后的暂存状态，均无权对请求提交。

```text
contract @attend_append(%q, %k, %v, %rows, %tx) -> (%out, %next_tx)
  effects: read committed_kv; write tentative_kv[rows]

impl @split : @attend_append = Decompose {
  %t1 = kv.append %tx, %rows, %k, %v
  %view = kv.borrow %t1, visibility = same_request_and_pos_le_query
  %out = attn.gqa %q, %view, %rows, head_map = model.gqa_map
  kv.end_borrow %view
  yield %out, %t1
}

impl @paged_decode : @attend_append = Kernel {
  requires: one_row_per_request, page_tokens = 16, head_dim = 128,
            kv_layout = paged_v1, dtype = bf16, padding_mask_supported
  call @append_and_attend_v1(%q, %k, %v, %rows, %tx) -> (%out, %next_tx)
  yield %out, %next_tx
}
```

`@split` 还能继续绑定不同的 `kv.append` 和 `attn.gqa` 实现。`@paged_decode` 示意覆盖整个区域的候选，不代表已有该 kernel。两个实现都要让当前行看到自己的 K/V；若一次追加位置 6 和 7，位置 6 不能看到位置 7。此时 `one_row_per_request` 不成立，必须在写入前选可处理多行的实现。只验证单 token decode 无法发现这个错误。

假设从 16 token/page 改到 32，Program 的 `kv.append` 和逻辑视图不变。Plan 必须同时绑定容量估算、预留/释放、block table 编码、前缀命中粒度、尾页复制、读写 kernel 和 graph 输入缓冲区。若启用跨设备传输，还要绑定传输格式。缺一个兼容读者就拒绝组合。**不能在新布局上把旧 reader 当成 `otherwise`**。没有同布局通用路径时，应缩小整个 worker 的接入域或放弃候选。

以 `L=28, Hkv=4, D=128, BF16, TP=1` 的标准全注意力 GQA 模型为例，每个 token 的理论 KV 占用为 `2 × L × Hkv × D × 2 = 57,344 B`，即 56 KiB。跨全部层的 16-token 页组为 896 KiB；8,192 token 为 448 MiB。增大页不会减少每个有效 token 的字节数，但会改变元数据开销、尾页浪费和可共享前缀长度。这是容量推导，不是 H20 性能数据；还需计入权重、工作区、graph 池、碎片与安全余量。

## 3. 自有运行时：把一次 step 定义清楚

以下为 `native.generate` 的设计，不要求 vLLM 内部采用相同流程。首版每个请求至多有一个未提交的 step。单一状态所有者维护请求版本、可见 KV、采样计数器、页租约和已发布的输出序号。Agent 和策略均不能直接修改这些对象。

### 逻辑状态与物理状态

```text
Req = (id, generation, status, H, c, rng_cursor, emit_seq, bundle_id)
H   = prompt token + 已接受的生成 token
c   = 已有可用 KV 的逻辑前缀长度，0 ≤ c ≤ len(H)
KV  = logical_view(request, layer, positions) → 只读的 K/V 语义视图
Lease = (pool, block, generation, access, completion_fence)
```

`c` 不一定等于已接受 token 数。示例：prompt 有 10 个 token，先算 6 个，则 `c=6, len(H)=10`，不能采样；再算 4 个并采出一个 token，则 `c=10, len(H)=11`。下一步将这个新 token 写入 KV，再得到后一个 token 的 logits。若前缀全部命中但没有保存最后位置 logits，必须保留至少一个待重算的位置，不能凭空采样。窗口注意力等布局需要独立的逻辑可见范围规则。

### 调度也是候选，但不能持有页指针

```text
impl @chunked : @schedule = Policy {
  order    = aged_priority(ready, max_wait_steps = W, tie = arrival)
  take(r)  = min(len(H[r]) - c[r], is_prefill(r) ? C : 1, remaining_tokens)
  propose  = bounded_pack(order, take, max_sequences = B, token_budget = T)
}
```

`C/W/B/T` 在发布时确定取值或有限分派表。`bounded_pack` 的遍历上限由运行时约束。策略可优化分块和排序，不能绕过独立的等待上限、取消、页容量和每请求进度检查。若连续返回空批次且仍有可执行请求，运行时使用已验证的保底策略并上报；若没有可用页，则进入背压而非忙等。

### Step IR（伪代码）

```text
snapshot = runtime.snapshot(ready, budgets, cache_summary)
intents  = policy.choose(snapshot)                 # 只返回请求、范围、优先级等建议
batch    = runtime.validate(intents, snapshot.version)
leases   = runtime.reserve(batch)                  # pin 读页、分配私有写区；失败则撤销预留
views    = runtime.bind(batch, leases)             # 已提交前缀 + 本 step 的因果可见区
ticket   = executor.submit(plan, views, tokens, positions)
result   = runtime.await_completion(ticket)         # event/回调；不要求设备全局同步
for req in batch:
    if failed(result, req) or stale_or_cancelled(req):
        runtime.abort(req, leases)                 # 不可见，所有访问结束后才允许复用
    else:
        delta = validate_result(req, result)       # 包含可选采样结果及 RNG 增量
        runtime.commit_if_current(req, delta)       # 原子推进可见状态，成功后才发布输出
```

`commit_if_current` 与取消必须串行化；若版本检查失败按 abort 处理。提交的最小单位是请求的一次状态转移，不是整个 batch。只有当整个 batch 的执行状态可信时才允许按请求提交；设备错误影响范围不明则隔离 worker。优化后可用异步队列或双缓冲实现这些依赖，不要求 CPU 每步读取全部 GPU 结果。

### 四个不可破坏的条件

1. **已共享内容不可变**。仅发布已提交的完整共享块；可写尾页必须独占，复用部分共享内容时先做 copy-on-write。未提交的写入只能落在私有页或独占页的无效区。
2. **取消不等于 GPU 已停止**。取消使请求 generation 失效，禁止输出；页引用归零且所有读写 fence 完成后才能重新分配。页 generation 防止迟到的回调修改新租户的元数据，但不能替代 fence。
3. **前缀命中要有上下文**。键包含隔离域、模型/权重及 adapter 身份、位置与 mask 语义、多模态输入标识、前驱前缀与 token 段。物理池另按布局、精度、并行切分与版本隔离。首版不同 Bundle 不共享页。
4. **fallback 不是重复执行**。只有在产生副作用前才允许改选实现；已写入后必须先完成或隔离未决工作，撤销私有状态，再从最后提交点按明确的恢复策略处理。已流式输出的 token 不可撤回。首版不承诺在设备崩溃后透明续跑。

## 4. vLLM 特性怎样进入 IR

[RFC 0002：模型与引擎 IR](model-engine-ir.md) 将上面的单次 step 展开为事件处理模板，给出增量模型、请求片段、推测验收和跨 rank 状态映射的组合规则。`StepFrame` 是模板的运行时输入，而不是新的编译层。

| 特性 | 必须表达的语义 | 可替换的计划部分 |
|---|---|---|
| Continuous batching / chunked prefill | 请求进度、依赖、上下文边界、无饥饿 | token 预算、队列、分块、prefill 与 decode 混排 |
| Paged KV / prefix caching | 逻辑位置、前缀等价、引用与失效 | 页大小、索引、淘汰、物理寻址和读写 |
| CUDA Graph / 异步调度 | 输入形状、可变数据、依赖顺序与地址生存期 | 桶、padding、capture 边界、stream/event |
| Speculative decoding | draft 与 target 的暂存状态、验收规则、拒绝后回收、RNG | 草稿来源、候选长度、验证批次；需要单独的多 token 提交契约 |
| LoRA / 多模态 | adapter 身份、预处理、位置映射、缓存隔离 | 分组、常驻策略、编码和投影子图 |
| TP / PP / EP | 全局张量到分片的映射、通信顺序、跨 rank 一致提交 | 并行度、拓扑、collective 实现与计算重叠 |
| Context parallelism | 全局位置、因果可见性、按正确权重归并 attention 结果 | PCP 划分 query 工作，DCP 分布持久 KV；分别绑定计算和存储映射 |

这是能力映射，不是首版功能清单。`vllm.stock` 只承诺外部 `Generate` 契约；`vllm.adapter` 必须对一个锁定版本证明静态替换点真实可用，仍由 vLLM 独占调度和缓存。只有 `native.generate` 拥有上述 step 和页租约。**同一请求不能由两套 scheduler 调度，也不能由两套 allocator 管理同一批页。**

## 5. 编译与运行时的分界

需要变换的模型和算子从导入时就使用 MLIR。Program 是未绑定的模块，Plan 的可编译部分是在其副本上完成选型、变换和目标转换的结果。Python 可以构图和组织搜索，不在推理时解释这些操作。详见 [RFC 0003](mlir-model-compiler.md)。

未来需改写的调度程序和通信模板也优先用 MLIR；实际请求、页、设备事件与输出提交由 Runtime 管理。涉及 KV 的区域必须保留 effect、别名与顺序约束，不能当作纯函数交给消除或重排 pass。
