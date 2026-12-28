# RFC 0003 · 用 MLIR 表达模型、算子和可替换实现

**Draft · 当前优先方案**　[总览](../README.md) · [运行时契约](ir-runtime.md) · [未来的引擎接口](model-engine-ir.md) · [MLIR 样例](../examples/mlir/README.md)

**决定：从模型导入开始使用 MLIR，不先实现另一套图 IR 再翻译。** Model IR 与 Operator IR 是同一份 MLIR 在不同粒度的表示。先让一个 HF 模型能够独立执行、验证和替换局部实现，之后再实现完整的 Engine IR。本文取代早期“需要变换时才引入 MLIR”和“先接管 vLLM 内部算子”的顺序，不改变请求状态和发布契约。

第一个验收问题：同一个 `@extend`，不改 HF 导入规则和调用者，能否把一处 `nn.silu_mul@1` 从参考实现换成 MLIR 实现，重放一次变换，观察其正确性、命中范围和对整层的影响？第二个问题：把替换点换成**带状态**的 Attention，编译器能否拒绝丢失 KV 写入的候选？

## 1. 什么进 MLIR，什么不进

```text
HF snapshot ── family resolver + weight mapper ──► Program (MLIR ModuleOp)
                                                         │ clone
Implementation Registry ── legal candidates ──► bind / expand / specialize
Transform module ─────────────────────────────► transform selected regions
                                                         │ verify
                                                Plan (bound MLIR + ABI)
                                                 ├─ tensor regions → IREE
                                                 └─ approved imports → native adapters
                                                         │
                                                ModelExecutor + StepFrame
```

| 对象 | 表示 | 谁可以改它 |
|---|---|---|
| Program | `builtin.module`、`func.func`、标准 op 和少量 `rsi` 语义 op | 导入器生成，校验后封存；优化不原地修改基线 |
| Implementation body | 带符号的 MLIR 函数/子图，或带签名和 ABI 的外部声明 | Agent 提出候选，Registry 管版本和适用域 |
| 变换策略 | 单独的 Transform dialect 模块；复杂语义变换由受信任的 rewrite/conversion pass 实现 | Agent 选择已批准的操作、参数和作用范围 |
| Plan | 在克隆上完成绑定、特化和布局决策的 MLIR；导出入口、权重槽位、guard 与资源 ABI 一起封存 | Planner 和编译器 |
| 运行时值 | 实际 token、行边界、读出索引、页租约、设备地址、完成事件 | Runtime。它们是 ABI 参数，不是每步重新编译的图 |
| 证据与发布 | checkpoint 来源、测量分布、审批与回退版本 | 外部 manifest / 实验库，不参与 SSA 重写 |

Python 负责 HF 解析、通过 MLIR bindings 构图、发起编译和实验。**不再用 Python 节点类维护第二份可改写的模型图**。需要注册的语义 op、类型、验证与转换用 MLIR ODS/TableGen 和 C++ 扩展；首版不自造 parser、SSA、use-def、pass manager 或 Transform 解释器。项目自定义的 `rsi` dialect 由[独立工具](../compiler/rsi-opt.cpp)注册。普通 `iree-opt` 和 IREE Python wheel 没有该注册。

## 2. Model IR：先保持能被识别的层次

### 2.1 一套符号，三个粒度

```text
@extend(tokens, positions, segments, readout, state, weights)
  ├─ embedding
  ├─ call @decoder_layer(site=0, weights[0], state[0])
  │    ├─ rms_norm → qkv_bias_rope → attend_append → output_proj → residual
  │    └─ rms_norm → gate_up → silu_mul → down_proj → residual
  ├─ … 同一函数体，不同权重、状态与调用点 …
  └─ gather(readout) → final_norm → lm_head → scores, state_delta
```

- **模型**是具名入口，**层**是可复用的函数/区域，**算子**是 SSA 操作或具名调用。先保留这些边界，允许整层实现直接命中；只有选中分解或需要跨边界融合时，才在候选副本上内联。
- 首个模型使用静态层数、动态行数。若 28 层共用一个函数体，但只优化第 7 层，先按调用点特化一份 `@decoder_layer`，只重定向那次 `call`。不能修改共享函数体后声称只动了一层。
- 稳定站点由模型路径、调用点与角色确定，如 `decoder.layers[7].mlp.gate_mul`。SSA 临时名、文本行号和 `loc` 不作绑定键。跨层融合保留来源集合；候选若引用已消失或不唯一的站点，回到原始 Program 重新匹配。

[单层 MLIR](../examples/mlir/decoder-layer.mlir) 用标准 `func.call`、`arith.addf` 和私有签名表达一个 GQA decoder 层。它是**可检查的结构样例**，不是可执行的完整模型。`rsi.contract` / `rsi.site` 是项目元数据，普通 MLIR verifier 只会检查调用签名等通用规则，不会理解这些字段。`i64` 是样例中的句柄占位符，不能进入正式状态编译路径。

### 2.2 提前固定模型与引擎的边界

[RFC 0005 · Model IR 与 State IR](model-state-engine-ir.md) 将以下逻辑签名细化为 Qwen3.5 的 48 个状态槽和按序列提交的执行协议，附可检查的分段与读出样例。

| 量 | 逻辑含义及约束 |
|---|---|
| `T, B, R` | 有效 token 行数、序列数、需要预测的行数；允许 `R=0`，例如中间 prefill 分块 |
| `tokens[T], positions[T]` | token 和原序列位置，不能由扁平 batch 下标替代 |
| `row_splits[B+1]` | 单调、首项 0、末项 T。样例为按请求连续排列的有效行，分段与请求身份由 frame 关联 |
| `readout[R]` | 指向有效行，返回 `scores[R,V]`，不能影响哪些行写入模型状态 |
| `state` / `state_delta` | 输入已提交读视图与暂存写权限；返回按请求、状态组可解析的增量，**不含提交权** |
| `P` | 执行计划中的物理行数，`P ≥ T`。按桶 padding 时必须给出有效行映射，屏蔽无效状态写入，不能把 P 用成上下文长度 |

`tensor<?x...>` 仅表示动态维，不代表两个 `?` 相等。导入时推导静态约束，发布时校验各 shape bucket，动态长度和索引在派发前由可信 frame 构造器保证。不要为校验再从 GPU 逐步同步读回整批数据。第一版允许只做单请求执行，但接口必须能表示 [9 行混合样例](../examples/mixed-step.json) 的 `T=9, B=3, R=5`。

### 2.3 哪些操作值得自定义

| 对象 | 优先选用 | 原因 |
|---|---|---|
| 层、入口、静态调用、权重参数 | `builtin` / `func` / `tensor` | 现有符号表、函数签名和 SSA 足够 |
| 残差、切片、矩阵乘、逐元素、规约 | `arith` / `math` / `tensor` / `linalg` | 复用已有分析、组合与 lowering |
| 高层 RMSNorm、RoPE、SwiGLU 等纯语义 | 先用有契约的具名函数；确实需要专门推导、匹配或 verifier 时再升为 `rsi` op | 避免为每个模型和每个 kernel 创建 dialect |
| 有状态 Attention | 首个正式自定义 op `rsi.attend_append`，配套状态类型和 effect | 仅靠 Tensor shape 无法描述写权限、读取范围和状态可见性 |
| 调度、分布式 | 本阶段只留逻辑轴、状态和边界。将来可编译的 handler、分片和通信变换继续使用 MLIR | 暂不实现完整事件循环或一套新的图语言 |

**判断标准**：如果一个普通函数加标准 op 已足以表达、验证并变换，就不要新增 op；如果正确性依赖藏在字符串、Python 回调或指针别名里的语义，就应把它提升成类型、接口或 verifier。

不强制将模型先完全展开成 StableHLO 或 ATen 图。它们可以作为已支持前端的交换格式或纯计算区域的来源，但提前把 `attend_append` 整体拆散，会迫使后续 pass 再从底层算子猜测位置、mask 和状态边界。

## 3. Operator IR 与状态安全

以下为逻辑签名。实际拼写见 [ODS 定义](../compiler/RSI.td) 和[带类型的正例](../examples/mlir/attend-append.mlir)。

```text
rsi.attend_append(q, k, v, segments, positions,
                  view: !rsi.view<G>, write: !rsi.lease<G>)
    -> (context, pending: !rsi.delta<G>)
  reads  committed(G, request, prefix)
  writes tentative(G, request, rows)
```

1. **类型和形状**：ODS 声明 operand/result、属性与约束，额外 verifier 验证 head 映射、dtype、位置规则和状态组一致性；适用时实现 `InferTypeOpInterface`。`G` 标识逻辑状态模式，不是物理 GPU 或页号。
2. **副作用和别名**：通过 `MemoryEffectOpInterface` 暴露读写，按资源和值区分已提交只读区与私有写区。不标为 `Pure`。无法证明不同句柄无别名时保守排序。只给 op 加一个 `effects` 字符串属性不能阻止错误重排。
3. **所有权**：MLIR SSA 默认允许多次使用，并不会自动提供线性类型。另设状态 verifier 验证每条路径的写权限只被消费一次、返回的 delta 归属正确、取消与正常路径互斥。首版只允许直线模型体和明确的函数边界，未知控制流拒绝绑定。运行时另查 epoch、页别名和 fence。
4. **Lowering**：可分解为 `append → causal_view → attention`，也可直接调用已批准的 fused backend。后者仍要返回等价 delta，并把 stream/完成事件交给 Runtime。不要让通用 bufferization 猜测 KV 页所有权；原生路径可先隔离纯张量区域，只有契约完整时才为自定义操作实现 `BufferizableOpInterface`。

负例：一个候选输出正确的 `context`，却不写入当前位置的 K/V。单次 forward 对比可能通过，后续 decode 却可能读到错误的历史。静态检查拒绝缺少 effect 或 delta 的实现；对**声称写入但实际不写**的外部实现，还必须进行连续两步差分及截断重跑。MLIR verifier 不能证明任意外部代码的语义。

### 3.1 原型已实现的静态边界

- `!rsi.view<"g0">`、`!rsi.lease<"g0">`、`!rsi.delta<"g0">` 区分已提交读视图、私有暂存写权限和待验收结果。`#rsi.mask<"causal">` 是有 verifier 的属性。ODS 在操作数上声明 `MemRead<CommittedKV>` 与 `MemWrite<TentativeKV>`，生成 `MemoryEffectOpInterface`。验证 pass 通过接口核对资源和值，操作没有提交权限。
- `rsi.attend_append` verifier 检查 BF16、rank、静态 head 和 GQA 整除关系、输出宽度、行维声明与 KV 组。`rsi-verify-program` 进一步要求状态函数只含一次直接调用该 op 和一次原样返回。lease 只消费一次，pending 只能交给该返回。现阶段不接受间接调用、额外状态操作和控制流。
- `rsi.site` 与 `rsi.contract` 沿用字符串元数据。pass 检查站点在函数内唯一、标记的调用指向有契约的函数，以及样例 `nn.silu_mul@1` 的签名。测试执行 `builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)` 并验证反例的诊断。旧 decoder 的 `i64` 状态声明会被正式 pass 拒绝。
- 动态行数相等、`splits` 的值、真实可见前缀、租约 epoch 与设备写入仍需执行器保证。`InferTypeOpInterface`、bufferization、KV lowering、连续 decode 和撤销测试留待后续。允许解析未知 op 无法提供这些语义检查。

## 4. Implementation：分开决定“算什么”和“怎样调度”

| 层次 | 例子 | 是否改变原始 Program |
|---|---|---|
| Contract | `nn.silu_mul@1`，含 shape、别名、数值和状态要求 | 不允许 |
| Body | 展开成 `linalg.generic`；或调用已注册 Triton/CUDA 入口 | 只在候选副本替换 |
| Schedule | 对所选 `linalg` 区域 tile、fuse、vectorize | 只重写该 body，不能把调度脚本当成数学定义 |
| Binding | 某个站点、目标环境和输入域选择哪个 body + schedule | 编译成 Plan 的入口或有限分派 |

[候选补丁](../examples/gate-candidate.json) 将站点与 [MLIR body](../examples/mlir/silu-mul.mlir) 和 [Transform 配方](../examples/mlir/tile-silu.mlir) 关联。JSON 只表达选择条件与引用，不承载计算图。body 把逻辑 `[gate | up]` 切成两个张量，在 FP32 中计算 `gate / (1 + exp(-gate)) * up`，最后转到 BF16。若参考契约要求 SiLU 之后先舍入 BF16，这个 body 不能仅凭公式和 shape 相同就通过匹配。

### 4.1 绑定与重放

```text
基线 Program → 定位调用路径 → 克隆目标 → 核对输入域和效果
             → 选外部实现或展开 → 对选中区域执行 Transform
             → 重新验证 → 目标转换 → 正确性与费用测量 → 保留或丢弃
```

- 先验证 `base_program`、站点数、符号签名、输入布局、数值策略、依赖版本及资源上界。多 op 区域还要查中间结果的外部使用者和所有 effect。不能为了融合丢掉 drafter 所需的 hidden state。
- 先尝试整区域绑定，再按需展开未绑定部分。规则以剩余层次、展开深度和编译预算限制递归；一个操作不得被两个重叠候选同时覆盖。首版每轮只改一个区域或一组共享状态 ABI 的区域。
- Transform 脚本是独立 MLIR 模块。限定匹配范围和数量，使用转换返回的新 handle，不持久化已消费的 handle。变换失败、目标消失、合法性检查失败时丢弃副本；不能把“没有匹配到操作”算作成功优化。线上候选限于批准的模板和参数域，不让候选自行加载插件或任意调用已注册 pass。
- 对 `P ∈ {1,2,4,8,16}` 的候选可将每个小桶预绑定到独立入口，其他形状保留兼容基线。实际派发检查在写入状态前完成。不要把 MLIR 解释器或 Registry 查询放在每层 forward 内。

### 4.2 建议的编译顺序

以下是 pass 的**职责和顺序**，不是已存在的 `rsi-opt` 命令。

| 阶段 | 产出 | 不通过时 |
|---|---|---|
| Import + verify | 未绑定 MLIR Program、权重清单、能力与来源记录 | 拒绝误识别，允许整模型回退 |
| Resolve + specialize | 针对站点和输入域的调用图、权重视图与状态 ABI | 拒绝不完整覆盖或不可转换布局 |
| Decompose + transform | 高层区域展开到标准张量 op 或可信外部调用；保留来源映射 | 丢弃失败的候选副本 |
| Legalize | 通过 `ConversionTarget`、转换 patterns、必要的 `TypeConverter` 明确目标允许的 op、类型和调用边界 | 目标区域仍含非法 op、未绑定符号或类型桥接则构建失败 |
| Build + link | 设备产物、导出入口、参数与资源绑定、构建记录 | 不允许无声改用未计时路径 |
| Load + validate | 实际设备上的预热、差分、回放与基线对照 | 不晋升，保留旧 Bundle |

`canonicalize`、CSE 和内联只在语义、精度与 effect 已明确的边界内使用。编译器负责合法变换，Planner 用实测数据选优；不把 rewrite 的 pattern benefit 当成延迟预测器。

## 5. 两条后端路径，不重复做代码生成

**IREE 路径**：把已经合法化、支持的 tensor 区域交给 IREE，复用其 dispatch、资源调度和目标代码生成。先用 CPU 验证接口，再评估 CUDA。不要先把所有东西降低到 LLVM IR、再期望 IREE 恢复张量融合机会。

**原生路径**：MLIR 保留外部调用签名，构建时解析到批准的库、Triton 或 CUDA 适配器。原生 executor 负责工作区、stream、设备地址、依赖和状态。不能把带未解析 `func.call` 的模型直接交给 IREE，也不能假设 IREE 和 vLLM 的 allocator、stream、graph 或 KV 天然兼容。跨路径调用必须证明互操作并单独测量复制与同步；首个实验只在单一路径内比较。

**第一个可执行模型的选择**：先以连续存储的参考 Attention 作为边界。模型层只看读视图和写租约；首个参考实现可将历史 K/V 作为显式 tensor 输入，输出本轮新增 K/V，由执行器在提交时合入。用这个慢但易比对的实现校验增量语义，不要求第一个版本就有高效 PagedAttention。等换成原地私有写区时，必须保留同样的可见性和撤销语义。

**可复现性**：构建键包括 Program 内容与契约版本、checkpoint/权重绑定、站点与 guards、实现及 Transform 内容、目标、编译选项和工具链版本。保留变换前后 IR、诊断、实际命中和产物清单。若构建自定义 dialect，固定 IREE 对应的 LLVM/MLIR 修订；不要混用不同版本的 Python bindings、插件和 C++ 对象。文本/bytecode 是交换和调试格式，不是永久稳定的运行时 ABI。

### 5.1 本轮选用独立工程

| 集成方式 | 能力与代价 | 使用时机 |
|---|---|---|
| 独立 MLIR 工程，当前选用 | [CMake](../compiler/CMakeLists.txt) 构建带项目 dialect 和 pass 的 `rsi-opt`。通过进程间文本验证闭合张量区域，IREE wheel 负责 Transform、编译与执行。需测试双方都能解析的标准 MLIR 子集 | 验证自定义语义和纯张量实现替换，无需重编 IREE |
| IREE 编译器插件 | 可把注册和 conversion 放进同一编译流程。需匹配宿主提供的插件入口、构建选项与 LLVM/MLIR ABI，不能假设 wheel 能加载任意动态库 | 需要在 IREE pipeline 内保留 RSI 语义时再评估 |
| IREE 源码集成 | 可直接修改 dispatch、HAL 或 codegen，需锁定源码修订、构建整套工具链并维护升级差异 | 上游接口确实无法承载 lowering 或资源协同时再采用 |

[原型](../examples/mlir/framework.py)在 IREE bindings 的 MLIR 上克隆并绑定模型，抽取闭合的 `@run` 和其私有定义。`--rsi-opt` 将带站点和契约的导出模块送给独立进程做额外检查，通过后在原上下文检查允许的标准 op、删除已消费的元数据并交给 IREE。两套进程不交换 C++ 对象、插件、上下文或 bytecode。独立工具实测为 MLIR 21.1.8，wheel 为 IREE 3.15.0。省略该参数可只跑纯张量实验，状态正例始终需要 `rsi-opt`。

## 6. 首个开发周期

1. **HF → Program**：按 [HF 导入契约](hf-import.md) 导入一族模型，建立 `@extend` 和权重来源，先用小权重与独立参考核对单层，之后才上真实 checkpoint。
2. **ModelExecutor**：单卡、单请求、连续存储，先支持 prefill 和增量 decode。验证不同切分与同一逻辑输入的预测、KV 及下一步一致，保留多段和部分提交的接口。
3. **最小 RSI**：同一站点、同一后端、同一输入，比较默认 body、仅经过绑定的原 body、变换后的 body。需要看到具体改变的 IR 和命中证据；变慢时拒绝发布也是合格结果。
4. **泛化后再做 Engine IR**：同族新 checkpoint、第二族、异构状态依次验证。若 Work / StepFrame / Decision 的样例无需改模型定义即可表达，再开始实现调度、分页和多卡策略。参见 [验证与发布](rsi-validation.md)。

[CPU 复现步骤](../examples/mlir/README.md)覆盖最小方言静态验证和单个纯张量调用点的候选选型。[Qwen3.5-0.8B 文本原型](../examples/qwen35/README.md)从固定的 HF 快照生成全模型 `@extend`，绑定后从 MLIR 的 SSA 关系生成一次性的调用计划。48 个状态张量通过入口显式传递。默认由 PyTorch 执行基线，CUDA 单行路径还可绑定 Triton、手写 CUDA 和 IREE 编译的 GPU dispatch。独立 VMFB 校验、模型中的 PTX 调用和分段 Graph 之间的边界见 [RFC 0004](qwen35-implementations.md)。多模态、通用 HF 导入、完整 Engine IR 和发布服务仍在设计中。
