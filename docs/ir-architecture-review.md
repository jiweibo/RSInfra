# RFC 0003–0012 统一架构评审

[Issue #9](https://github.com/jiweibo/RSInfra/issues/9) · 冻结 [PR #8 的 2e5634b](https://github.com/jiweibo/RSInfra/tree/2e5634bfb7b396fc3db5c842f72e32116a0242e0) · VERIFY + TRACE，audit 深度。覆盖 #2 → #4 → #6 → #8 的完整树。下文是评审意见，原有规范和运行行为保持不变。

**保留一个 packed `@extend`，先修正确性，再开放更多候选。** 在本次真实权重混合批中，同切分下发布的 48 个状态槽与 HF 逐元素相等。两个反例决定了优先级。等价的 `i1` 表达式可以导致相反的提交决定。取消延期试算还可能阻塞另一条请求。

```mermaid
flowchart LR
    M[HF 导入的 Model 与原生适配器]
    Q[Session 与 Scheduler] -->|Work 和读出| P[Plan 守卫]
    P --> E[Engine 的 step]
    E -->|一次 extend| M
    E -->|预留与按序列验收| S[Store 与分页池]
    S -->|连续历史| M
    M -->|48 个更新经 Engine 暂存| S
    S -->|新视图或丢弃| Q
    A[Agent 与 Registry] -. 核对已有 MLP 绑定 .-> P
    A -->|私有单请求实验| L[旧 Executor 的单行 GDN]
```

图示调用关系据源码绘制。前缀命中与试算由 Session 驱动。虚线只核对资格。单请求实验和 packed 执行各自有一条绑定路径。

| 五问 | 结论 | 最短证据 |
|---|---|---|
| 1. 重复在哪里 | 0005 是历史协议，0006–0008 给出当前细节。真正会分叉的是更新模式、页宽、行数限制、取消后的身份和绑定来源。保留独立安全检查 | [状态决定](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L158-L197)、[行数分派](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L256-L274)、下文 B/D |
| 2. 哪些要进 MLIR | 纯计算、形状和依赖用标准 SSA。跨变换的读写能力、效果与更新种类保留现有 ODS，补跨边界 verifier。无需新增 dialect | [注册项](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/compiler/RSI.td#L12-L69)、[效果和覆盖](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/compiler/rsi-opt.cpp#L113-L167) |
| 3. 谁持有动态事实 | Runtime 独占快照、页、事件和发布权。Registry 持有实现与可用域。实验记录保存输入、实际命中与反例 | [页引用](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/paged.py#L72-L141)、[匹配](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/framework.py#L61-L116)、[实验上下文](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_policy.py#L80-L133) |
| 4. Lowering 到哪一步 | `@step`、`@extend` 和规则确实读 SSA。`@stage` 独立验证，Plan 的事件和 Graph 为轨迹。规则解释丢失 `i1` 位宽会改变接受结果 | [解释器](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rules.py#L44-L118)、[最终决定](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L169-L217)、B |
| 5. Agent 能替换什么 | 能生成并真实际调用用受限的 CPU 单行 `update_readout`。packed Plan 只能确认预绑定的叶子。调度、存储和验收有可执行片段，尚无通用生成与准入 | [候选链接](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L73-L96)、[Plan 执行](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/plan.py#L208-L237)、C/D |

## 先确定怎样推翻这些判断

在读实现和运行探针前固定预期。A 用相同切分的独立 Transformers 对照每个已发布前缀。B 要求等价的整数表达式给出相同决定，取消只能影响所属序列。C 要求修改可执行绑定能改变行为，错误连线或所有权不能写入。D 要求候选有独立调用证据，拒绝后旧路径仍能给出正确结果。只有结构通过或日志标签相同，证据均不足。

下文 `SOURCE` 表示固定源码或规范，`RUNTIME` 表示本次 CPU 观察，`CONTRADICTED` 指被反例推翻的具体主张，`INFERRED` 表示由观察推导的风险，`UNKNOWN` 给出未测边界。A–D 对应文末复现入口。测试脚本用于驱动，独立判据还包括 HF、位宽恒等式、真实函数返回、槽值和引用守恒。环境为 arm64 CPU、Python 3.12.13、Torch 2.11.0、Transformers 5.14.1、IREE 3.15.0、MLIR 21.1.8，单宿主所有者，未测 GPU 和服务性能。

## 十份 RFC 的有效范围

表中定义方负责确定意义，生成方可以派生多个表示。读取与执行分开看。均为 `SOURCE`。

| 定义方与当前效力 | 生成什么，谁生成 | 谁读与检查 | 谁执行或改变状态 |
|---|---|---|---|
| [0003](mlir-model-compiler.md) 仍定义 Program、Operator、契约与候选。编译顺序是目标，具体 ABI 见 0004/6 | 导入器建 `func`，Registry 提供 body，Transform 生成副本 | [tagged_request、materialize](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/framework.py#L188-L254) 查角色、签名和唯一调用 | [link、export_plan](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/framework.py#L257-L343) 只导出闭合样例给 IREE。带效果 attention 单独验证 |
| [0004](qwen35-implementations.md) 单请求 Decode 的实现与回退，仍可走旧 ABI | [variants](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/decay_ir.py#L18-L79) 展开共享 GDN，`fusion.programs` 展开读出 | Registry 解析候选，[Candidates](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/decay_backends.py#L231-L297) 检查设备 | `Executor`、适配器与单请求 `DecodeSession`。0011 的 packed 轨迹不能继承其 GPU 结论 |
| [0005](model-state-engine-ir.md) 先算后发布、完整前缀和 `keep_until` 仍有效，伪代码由 0006–8/12 细化 | 导入器生成旧入口，缩小 [packed 样例](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/packed-extend.mlir#L1-L22) 只展示接线 | 样例测试读角色与选行 | IREE 运行样例选行，[check_prefix](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/check_prefix.py#L28-L81) 在旧模型重放。样例私有声明没有整模实现 |
| [0006](model-ir.md) 当前 packed v1 计算与值 ABI | [program](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/model_ir.py#L77-L136) 生成 5 个帧参数、权重、槽、站点及结果 | [verify_model](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/packed_model.py#L76-L174)、`Frame.validate` | `lower` 固定调用序列，`PackedModel.extend` 调原生函数，返回更新 |
| [0007](state-ir.md) 状态组、能力、单写者与按序列发布。0009 扩展介质 | [stage_module](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L17-L44) 投影 24 组，Store 发 view，Batch 产生 delta | `verifyStage` 查静态效果，Batch 查对象与实际存储 | `Batch.stage/finish` 物化和交换完整快照。提交点归 Store |
| [0008](engine-ir.md) 一次有限步骤，0010 扩展轮次 | 手写 [engine-step](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/engine-step.mlir#L7-L26)，调用者填 Work | [verify_step](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/engine_ir.py#L28-L80) 查票据流与导入 | Engine 的五个宿主函数经 `lower` 执行，调用者提供接受策略 |
| [0009](storage.md) 定义四行分页表示、寻址和回收，保留连续参考 | 手写 [storage](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/storage.mlir#L3-L35)，PagedStore 建表 | `Rules` 读地址 SSA，Store 查代际、独占和费用 | `_transfer` 与 `copy_` 真搬运，PagedBatch 完成写时复制 |
| [0010](scheduling.md) 额度与排队，0012 接手实际验收 | 手写 [grant/read_count](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/schedule.mlir#L3-L36)，调用者提交工作 | [Scheduler._select](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/schedule.py#L60-L99) 解析建议并核对 | `tick` 轮转、延期、计费，交一步执行。16 轮样例的接受数由调用者给定 |
| [0011](execution-plan.md) 复用条件与守卫，覆盖 0003 目标中的一部分 | 手写 [plan](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/plan.mlir#L3-L38)，`bind_plan` 与模型声明配对 | `verify_memory`、`_match`、`choose` | `step` 记录模板后走 eager。尚无按模板分配或捕获 |
| [0012](prefix-spec.md) 完整命中和确定性 greedy，补足 0005 的恢复 | 手写 [prefix-spec](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/prefix-spec.mlir#L3-L53)，Session 记 History，外部给 draft | `lookup` 和 `Trial.tick` 读规则 | Session 管 pin 与预测，Scheduler 另轮重放，最终仍由 Batch 发布 |

## 一个事实归谁，什么值得正式化

**判据**　先找消费者。参与改写、改变合法性或影响重排的事实必须能在变换前后检查。值和静态形状优先用标准类型与 SSA。需要禁止能力互换才用自定义 Type。多个 pass 要理解同一有限取值时用带 verifier 的 Attribute。只有具备独立效果或特殊验证的动作才需要自定义 Op。跨多种 Op 查询读写用 Interface，跨调用的线性、覆盖与唯一性用程序 verifier。单纯记录一个字符串不会产生效果。

下表的“现状”区分注册的 ODS、标准 MLIR 上的普通属性和宿主协议。“权威”是建议收敛点，保留独立的拒绝逻辑。

| 概念与现状 | 唯一权威和最小表达 | 静态、绑定与执行边界 | 持有期和失效 |
|---|---|---|---|
| 入口和 shape，`tensor`、`tuple`、`func` | 0006 的签名和 [FRAME](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/model_ir.py#L28-L61)。保留标准类型，`?` 不推出轴相等 | 导入验 dtype/rank，帧验 `T=Σq`、`L=Σc`、分段、位置和 `R` 个合法索引，空和重复读合法 | 模型期固定 ABI，每步重建帧。padding 需有效行映射 |
| 参数、常量，`rsi.weight/input/config` 为 String/Dict 等普通属性 | [specs](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/hf_import.py#L82-L145) 定名字和顺序，SSA 定共享，静态常量从同一冻结配置投影 | 查索引、源 dtype、布局与 tied 引用。Runtime 只读加载，依赖该配置的适配器一起封存 | 模型代际。权重、theta、epsilon 或布局变化重绑并清缓存，地址不作持久 ID |
| site、契约、实现，`rsi.site/contract/impl/native` 为普通元数据 | 语义键取 Program 版本、完整调用路径、角色和 `contract@版本`，callee 用 `func.call` 符号。`impl` 只作已解析绑定或默认值 | 验唯一、签名、参数角色、舍入和生效域。共享函数只改一个站点前先特化，融合保留来源集合 | Program 内稳定，克隆后重验。改名、消失或一对多无法解释就重新匹配 |
| 状态槽、更新，`rsi.state/update` 字符串与 ODS `#rsi.update` 并存 | 0007 的组、槽、模式从模型族声明一次，派生两种拼写。`append` 取 T 轴，`replace` 取 B 轴 | verifier 将 48 个返回与 24 对输入逐项比对。Runtime 验数量、别名、当前段与终点 | 组定义随模型，数据随序列。槽序、类型、可恢复点变化拒用旧快照 |
| 读写能力和效果，ODS `!rsi.view/lease/delta<G>`、`#rsi.mask`、`attend_append/stage_pair` | 保留注册 Type/Attr/Op 和 `MemoryEffectOpInterface`，读 CommittedState，写 TentativeState。图中无提交权 | [op verifier](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/compiler/rsi-opt.cpp#L46-L111) 查组、mask、形状，pass 查一次消费与直接返回。真实地址、完成和身份由 Store 再验 | view 到最后读，lease 一次发射，delta 一次解决。丢弃也要等完成 |
| `@step` 的 `index` 票据与版本 | 0008 的局部表只做 ABI。保持白名单和直线 verifier。允许跨过程移动能力时才要求携带已有类型或等价效果摘要 | 票据验具体 use-def。Store 认当前对象，`(seq,epoch,version,c)` 只用于描述，复制字段不获权 | 表随 step 清空。取消或重用增 epoch，发布增 version。页 generation、捕获代际和契约版本互不替代 |
| 存储、地址与预算，`memref`、`index`、`arith` | 0009 定义布局、宽度和代价函数，0010 消费。池容量用 `pages`，物理行用 `physical_rows`，避免两代 `P` 混用 | 验 stride、溢出和 ABI。Store 验有效范围、代际、写独占、真实地址与方向，Runtime 保管表和指针 | 布局随 Plan，页在引用归零且访问完成后释放。页宽或 bank 顺序变更需同步替换读写、估算和捕获 |
| 调度，标量 SSA 与 Python 队列 | 0010 定预算和可拆分性，调度策略可提出 q，读取意图来自 Request。保留 `arith` 与宿主循环 | 运行前核余量、busy、不可分与页成本，未获批不发射。行额度不保证设备总内存充足 | 每轮计费，队列跨轮。旧 view 撤销或从新历史重建 |
| 计划、内存与 Graph，普通 `rsi.scratch/effect/segments` 和 `@guard` | 0011 只描述约束。由实际 Engine 顺序派生事件。需要真实重排时才引入可查询的效果与别名证明 | 绑定验活跃区间、依赖与站点，派发再验目标、形状和基址。真实分配、流、捕获对象属 Runtime | 计划随模型、引擎、规则和绑定。地址变化使捕获失效，语义变化使整份计划失效 |
| 前缀和候选 token，`@compatible/longer/compare/resolve` 为纯函数 | 0012 定接受语义。Runtime 维护已发布 ID、实际 cuts、预测、pin 和排队阶段。用标准 `i1/index` | 规则给建议，可信端验精确键、连续命中、可恢复点及取消优先级。草稿没有直接提交权 | pin 到淘汰或 clear。变更权重、布局、位置、切分或数值规则即失配。试算结束销毁提案 |
| 实现候选、外部 ABI 和实验 | Registry 管版本、body/Transform 引用与适用域。适配器管 entry、设备、对齐、别名和返回值寿命。实验库管输入、源与产物摘要、实际调用、样本、失败、选择和回退 | 匹配后仍须链接、实际调用、数值和状态差分。证据目录只供复核，不能直接加载旧代码 | 每次构建绑定不可变版本。工具链、目标、契约或代码变更重建复验，旧结果仅作历史 |

### 哪些重复应消除

- **历史和 ABI 投影可保留。** 0003 的模型和算子是同一 MLIR 的不同粒度。0004 的单请求入口有 370 个输入，返回末行和完整 KV。0006 有 373 个输入，返回选中行与新增 KV。`row_splits` 与 `segments` 指本步，`past_splits` 切历史。0003 样例在乘法后舍入，Qwen3.5 的 [MLP](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/native.py#L154-L156) 在 SiLU 后已舍入。两份契约不可按算子名直接合并。
- **多层检查应保留。** `grant` 给出的页数还要过 [cost](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/paged.py#L59-L70)，复制地址还要过 [实际 storage 与 offset 检查](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rules.py#L96-L116)。这些检查保护执行方。真正易漂移的是 `PAGE=4`、两份 MLIR 和复制检查中的常数 `4`，以及按槽名后缀、`layer_types` 和 C++ `i%4` 分别决定的更新模式。生成参数和投影，独立检查结果及不变量，避免生成器和判据共用同一个错误。
- **重复决策与缺位要分开处理。** `rsi.rows`、Registry 的 rows 与 `dispatch[1]` 各自存在，后者实际分派。`@resolve` 返回四项，宿主只在 publish 时用 end，重放由 [Trial](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L173-L217) 另算终点。等待取消缺少把队列、History 与 pending 一起更新的执行方。详见 B、D。

## 路径一 · 从 HF 到同一批请求的可见状态

按下表的源码链接即可顺序复查。`SOURCE` 给出控制关系，`RUNTIME A` 给出本次观察值。以下 c 是已处理长度，q 是本段新增行数，v 是已发布版本，F 是空闲页数。以 [verify_flow.run](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/verify_flow.py#L28-L100) 第 11 轮为准，0005/8 的 A 从 8 开始，本例从 7 开始。不要拼接两组记录。日常 [run_engine.generate](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/run_engine.py#L18-L58) 另有自己的 prompt 循环，直接调 Engine，未串起以下所有层。

| 顺序与执行性质 | 实际消费和产物 | 失败边界 |
|---|---|---|
| 1. [load](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/hf_import.py#L148-L164)，宿主导入 | 固定 Qwen3.5-0.8B `2fc0636`，先查 [配置](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/hf_import.py#L23-L79)、索引与 header，再核六份摘要。488 个键取 320 个文本参数，36 个源 FP32 转 BF16。每四层前三层 GDN，末层 GQA | 未知权重、非绑定头、摘要或形状不符在执行前拒绝 |
| 2. [program](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/model_ir.py#L138-L186) → [PackedModel](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/packed_model.py#L214-L272)，生成与绑定 | `%arg5` 既给 embedding 又给 head。101 个站点、48 个残差加法，49 个返回。`rsi.config` 与配置比对，适配器捕获 Python 配置，权重按 `specs` 顺序传入 | `verify_model` 逐项核对 SSA 和角色。互换同型 gate/up 可过通用验证，族 verifier 拒绝 |
| 3. [Scheduler.tick](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/schedule.py#L101-L148)，规则解释与宿主选队 | A 的 `(epoch,v,c)=(1,2,7)` 来自 4+3，B 为 `(1,8,32)`。余 3 页、4 行。`@grant` 给 A 3 行 2 页、B 1 行 1 页。`@read_count` 各取末一行。队列顺序和具体索引由 Python 确定 | 额度不足延期。发射前失败计 0，发射后失败计本批，移除已选项，无隐式重试 |
| 4. [Session.step](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L60-L84) → [Plan.choose](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/plan.py#L148-L206)，宿主检查和标量解释 | `T=4,B=2,R=2,L=39,max(c+q)=33`，`@guard` 不匹配，走 `torch-eager`。核对兼容性后 Plan 调一次 `Engine.step` | 不兼容实现或过期计划直接拒绝，只有捕获条件失配可继续 eager |
| 5. [Engine](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/engine_ir.py#L86-L137) → [Frame](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/packed_model.py#L29-L73)，SSA 绑定的宿主调用 | `@pack` 得到 tokens `[11316,13,357,279]`，positions `[7,8,9,32]`，segments `[0,3,4]`，readouts `[2,3]`，past_splits `[0,7,39]`。`@acquire` 以 Work 原顺序取当前 view | 非法位置、过期 view 或重复写者在模型调用前拒绝。票据只在本次 `_objects` 有效 |
| 6. [Batch](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L121-L156) → [PagedStore](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/paged.py#L143-L182)，真实页读与预留 | 先读历史，再分配私有页，`extend` 又复核 view。`@offset` 得到元素偏移 `(table[p//4]*4+p%4)*512`。`memref.load/subview/copy` 解释为查页、`narrow` 和 `copy_`。池为 BF16 `[12,13,4,512]`，12 个 bank 分别汇成 `[39,2,256]` 的连续 K/V | 核代际、引用和范围。整批预留中途失败归还已分页面。计划中的 reserve→gather 只给逻辑依赖，不能据此还原实际读次数 |
| 7. `@invoke` → [lower](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/executor.py#L25-L79) → [mix](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/packed_model.py#L177-L206)，宿主计划和原生计算 | `func.call` 按 callee 与 `rsi.impl` 解析，SSA 位置取参，`addf` 调 Torch。一次 `[4,1024]` 主干，mixer 内分两段。A 的 GDN 走 [chunked](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/native.py#L77-L107)，B 走 [recurrent](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/native.py#L137-L141)。GQA [拼连续 KV](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/native.py#L26-L54) 后只返回新增行。`index_select` 得 `[2,1024]`，tied head 得 `[2,248320]` | 旧状态和权重不授写权。检查形状与设备。输入段界和历史界在 CPU，分支和归约顺序由原生适配器决定 |
| 8. `@stage` → [Batch.stage](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L158-L183) → [PagedBatch](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/paged.py#L184-L217)，宿主写入 | 每个 K/V 更新 `[4,2,256]` 依段切片。每个窗口 `[2,6144,4]` 和递归矩阵 `[2,16,128,128]` 按序列复制。旧尾 4–6 搬到页 10，A 的 7、8、9 写 `(10,3),(11,0),(11,1)`，B 的 32 写 `(12,0)` | 只认本次 pending，查实际别名、写独占与完成。写失败清未发布区。CUDA 同步异常会 [停用 Store](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L75-L105)，本次未在 CUDA 验证 |
| 9. [Engine._finish](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/engine_ir.py#L139-L201) → [Batch.finish](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/state_ir.py#L185-L197)，可见性改变 | 读出反向归属后先收齐决定。回调取消 B 并返 `None`，A 返 10。A 变 `(1,3,10)` 且输出 248046，B 变 `(2,8,32)` 无输出。页 1、12 释放，F=2。B 另做只读续跑 | 旧 view 和部分终点拒绝，未决 delta 由作用域清理。原子单位是一条序列，不能依赖全批回滚 |

**真正发生的 lowering。** `mlir-opt --inline --canonicalize` 将 `@offset` 内联，保留两个 `memref.copy`。原版和变换版在缩小模型的 12 个 bank 上跨页值相同。`rules.bind` 随后将允许的指令编成 Python 闭包。模型和步骤也各自绑定一次。独立 `@stage` 的 97 个参数、24 个 delta 经过 CSE 后仍有 24 个 `stage_pair`，但 [导出点](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/verify_engine.py#L244-L250) 位于执行证据生成阶段。`Engine._stage` 直接调 Batch，未消费该文件。尚缺 `@extend` 结果 → 类型化 `@stage` → 实际存储 ABI 的逐槽对应验证与转换。这里没有整模设备代码生成或原生分页 attention。

### 后续轮次与接受点

- `RUNTIME A`　[第 12–18 轮](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/verify_flow.py#L96-L144)，`remember` 的键含实际 tokens、`cuts=(4,3,3)` 和 [进程内身份](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L39-L53)。`lookup` 将 pin 仍存在折算为 48 槽，再用 [兼容和最长规则](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L86-L132) 筛选并复核。C 在 c=10、v=0 共享 `[0,10,11]`，追加 3618 后尾页换到第 2 代页 1，A 不变。缩小模型相同 ID 换成 `(10,)` 时未命中。
- `RUNTIME A`　C 到 11 后需两页，余一页时延期。关闭 B，再因额度 3 延期。试算 `[314,220,17,42]`，第 i 项对比前缀末行或试算前一行的预测。接受 2，丢弃试算页 2、3，另轮重新取得写权重放 `[314,220]`，发布到 `(1,2,13)`。修正输入 **16** 来自重放，下一轮才进入状态。只给定候选，未运行 draft 网络。
- `RUNTIME A`　18 轮合计 52 个目标行，16 次调度步骤另加 B 的 1 次只读探针，15 次发布、2 次丢弃，释放 13 页。[逐序列参考](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/verify_engine.py#L74-L112) 同切分下检查已发布的 48 槽与 HF、旧 Executor 相等，选中行与 HF 相等。旧 Executor 与 packed 共用部分原生函数，独立判据以 HF 为主。
- `CONTRADICTED`　“相同 ID 必有相同状态”。[固定投影改变切分](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/explain_cut.py#L36-L78)，11 与 8+3 的第 0 层递归矩阵最大绝对差 `4.76837e-7`，末行 logits 差 `0.1484375`。另一个长度 8 的 [4 取 2 对照](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/check_prefix.py#L45-L80) 仅裁 KV 会错 36 个 GDN 槽，下一步差 `11.375`，重放差 0。跨切分逐 token greedy 等价仍为 `UNKNOWN`，须逐接受点重验。

## 路径二 · 一个提案怎样真正命中

1. `SOURCE`　[rsi_agent.run_trial](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_agent.py#L128-L171) 由 [propose 和 generate](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_policy.py#L163-L241) 限定在 CPU、单行、FP32 `decoder.layers[*].linear_attention.update_readout`。只允许六种 tile 和一个负例，最多三次。`head4` 把 `linalg.generic` 分块并检查 `scf.for` 与 `math.fma`。负例将先舍入的乘积改写为普通乘法。适用范围不包含 packed 的 `[T,H]` 入口。
2. `SOURCE`　[fusion.programs](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L28-L96) 展开旧 `@linear_attention` 的 `@decode_finish`，形成唯一 `@update_readout` 调用。四个输入为 `[1,16,128,128]` 和三个 `[1,16,128]`，返回两块不别名的矩阵。Registry 同时登记 split 分解和 native 声明，`matching` 查契约、site、symbol、目标、行数，[resolve/link](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/framework.py#L257-L300) 在副本递归解析两个子调用或换成叶子。这里 `[*]` 是共享函数的一次静态调用，覆盖 18 层，不能只改其中一层。
3. `SOURCE`　Registry 枚举合法项，`requested` 选择私有试跑项。[build/validate](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L123-L197) 另收生成的 payload，IREE 编译 CPU VMFB，经 DLPack 调用。候选 ID 把模型里的外部声明连到 [bind](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L222-L274) 安装的闭包。只有 [prepare](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/fusion.py#L312-L351) 的 18 份输入、原始缓存与单步都通过，候选才可进入后续测量。split 尚未建好时默认保留 original，之后失败回 split。运行时布局不符直接执行 `split`，已发射错误不应盲重试。
4. `RUNTIME D`　另取真实权重，前缀 `[2,5,7]`，再输入固定 `42`。按策略核对三次提案顺序，在 `prepare` 后用相同旧快照执行。负例虽生成一个 dispatch 定义，FP32 不等而被拒。`key32` 因两个 dispatch 定义超出适配器限制被拒。这两次均实际调用 split 18 次。`head4` 通过且 **IREE 包装函数 18 次正常返回两个张量**。三次预测的下一 token 均为 8，logits 和 48 槽逐元素等于 HF。将一个连续输入偏移 1 个 FP32 元素，触发 `fallback_layout/alignment` 且输出等于 split。函数返回数不等于 kernel 数。
5. `SOURCE`　[全量准入](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_agent.py#L173-L201) 另要求三条 prompt 的 HF 差分和 96 步连续对照。[计时](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/verify_fusion.py#L49-L110) 与 [verdict](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_policy.py#L244-L271) 分别看 32 对子图与 12 对固定整模单步，中位数降幅至少 5% 和 3%，两项配对胜率均至少 75%。[Experiment](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_agent.py#L37-L59) 只切私有引用，canary 失败即回退，应读 `active_calls/selected`。`--replay` [校验上下文](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_agent.py#L66-L112) 后重建，[reproduced](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rsi_agent.py#L267-L283) 只比源、绑定、用例和连续记录，不能推出相同计时或最终选择。本次仅复现功能和受控回退，未重跑整套性能实验。

### 哪条路径可以改，哪条只会检查

`RUNTIME C`　packed 的 [bind_plan](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/plan.py#L47-L123) 确认 `decoder.layers[0].mlp` 唯一，且 callee、contract、impl 与模型一致。默认 Registry 只登记这一个站点。将它改为现有的 `[1].mlp` 被拒为 `unavailable implementation`，改为不存在的 `[24].mlp` 被拒为 `unknown model site`。保留 ID 和适用域，仅把 Registry 的 `source` 换成 `module {}`，仍执行 24 次 `native.mlp`，logits 与 48 槽不变。因为 `PackedModel` 已绑定适配器，此路径只调用 `matching`。**从 `selected.id` 推出 Registry body 被执行的判断为 `CONTRADICTED`**。这符合 0011 的限定，若当成可替换机制就会误报命中。

`RUNTIME C`　将 hidden 的偏移从 8192 改到 0，普通 MLIR 合法，[verify_memory](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/plan.py#L22-L44) 拒绝活跃区间重叠。改到 16384，`scratch_bytes` 从 16384 变 24576，结果不变。只移动表基址，单行从 `trace-replay` 变 `address-changed`，或把 guard 容量改到 0 得 `shape-or-capacity`。三者后端均为 eager。轨迹的 7 段与 6 个 context 由 Python 填表，没有使用 scratch 切片。旧 [DecodeSession](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/decode_graph.py#L152-L234) 才检查真实流与绑定、跨桶迁移和超界回 eager。[0004 的 H20 记录](https://github.com/jiweibo/RSInfra/blob/0655da5fc369d2c4aa3509e0ac3a2979e330acdd/docs/qwen35-implementations.md#L31-L43) 仅作该版本单请求历史证据。

## Agent 能力逐层判定

以仓库实际提供的入口为准。“可读”只表示机器能取得该信息。手写替换或测试注入归入验证手段。`SOURCE` 结合 A–D，未观察到可以跨层自动搜索和发布的 Agent。

| 层 | 机器能读 | 能生成合法候选 | 独立替换并命中 | 数值、状态、性能 | 重放与回退 |
|---|---|---|---|---|---|
| 0003 纯算子 | 签名、站点、清单和 Transform | 样例分解与白名单配方 | [闭合 `@run`](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/mlir/framework.py#L316-L375) 可绑定，整层未闭合 | NumPy、BF16、CPU 桶计时，无状态 | 配方重放，桶外原实现 |
| 0004 单行实现 | GDN 子调用、布局及 Registry | Agent 只生成上述读出模板，衰减后端为预置 | D 证明 18 次。[CUDA 选择](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/decay_backends.py#L45-L82) 另有路径 | HF、48 槽、私有计时门槛。本次无性能结论 | 按记录重建、canary 回退。无在线发布 |
| 0005/6 模型 | 权重、残差、依赖和状态角色 | 固定族导入器，无任意 HF 语义生成 | 旧 [calibrate](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/executor.py#L207-L261) 有逐层选择。packed verifier 固定 `torch.*` | A 同切分差分，无混合批性能门槛 | 可重新导入。不能把不同 ABI 当透明回退 |
| 0007 状态 | 组、效果和唯一消费 | 固定投影，无完整候选连接 | 没有从 ODS 切换实际暂存实现 | C 结构和身份反例，A 逐槽检查 | 失败丢弃，从有效 view 重放 |
| 0008 步骤 | 五个调用和局部票据 | 固定直线模板，无通用生成 | C 可手选 `host.discard`，无任意控制流替换 | A 逐请求核对，未测性能 | 显式丢弃或重试，不能重用旧写权 |
| 0009 存储 | 地址 SSA 与 MemRef | 标准内联可行，布局组合无搜索器 | 内联后实际复制。页池与布局仍绑定 | 跨页、COW、别名、失败回收，无吞吐数据 | 连续路径是参考，不能原位切换布局 |
| 0010 调度 | 额度函数 | 可手改标量规则，无队列策略生成器 | C 改动 q 生效，轮转仍属宿主 | 预算可验，切分须另验数值，未测公平延迟 | 固定到达流可重放，失败无自动重发 |
| 0011 Plan | 依赖、scratch、绑定与 guard | 固定描述，无自动内存规划 | 可改守卫，不能据此替换 MLP 或捕获 Graph | 验模板和 eager 结果，轨迹无性能含义 | 捕获条件失配走 eager，语义失配拒绝 |
| 0012 前缀与试算 | 布尔谓词、比较和恢复 | 外部给 ID，无 draft 网络或策略合成 | B 证明比较能改发布，尚不能安全接纳任意规则 | A 同切分成立，B 有错误接受反例，无概率或速度结论 | 精确命中、重放或拒绝，等待取消有缺口 |

## 反例、边界和最小演进顺序

| 预期 | 观察与影响 | 证据和限制 |
|---|---|---|
| 等价 `i1` 改写保持同一接受点 | `true + true` 在一位整数中为 0。将它与原 `%take` 按位或后，原版和 canonicalize 版的 `compare(0,1,0,true)` 都返回 `(0,false)`，改写版返回 `(1,2)`。同一个错误草稿使长度 3→4、版本 1→2 | `CONTRADICTED B`。[BINARY](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/rules.py#L11-L30) 用 Python 加法，`checked` 只看非负上界，`select` 按真值分支。三份都通过静态检查。只在接纳变体时触发，未发现默认规则触发此算术错误 |
| 结构合法即可允许验收候选 | 只将 `@compare` 的 `eq` 改成 `ne`，同一错误草稿也被发布。`0≤accepted≤k` 不能证明 greedy 相等。直接向队列提交 `kind="trial"` 且不给决定函数也会全收 | `CONTRADICTED B`。[校验条件](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L169-L192) 未独立核对最长匹配和 replay 能力。`kind` 只约束组批，[默认决定](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/engine_ir.py#L142-L157) 是全收。默认 `Session.trial` 正常路径另见 A |
| 未发射撤销后，旧写权失效且其他序列能继续 | 普通等待项取消后 Store epoch 已更新，`Session.current` 仍报 `stale history`。延期 Trial 取消后 `pending` 仍占用，B 被拒且从队列移除，实际调用为 0 | `CONTRADICTED B`。[cancel](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/schedule.py#L54-L58) 只更新 Store 和队列，[tick 前置检查](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/prefix_spec.py#L155-L167) 失败早于清理。未修改任何规则。与 A 在 `decide` 内取消不同 |
| Program 摘要相同就可复用数值历史 | 绑定后仅在缩小模型把借入配置的 `rope_theta` 改为 1。计划和键仍相等，旧前缀仍命中。同输入 logits 最大差 `0.50390625`，41 槽变化 | `RUNTIME C`。[positions](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/native.py#L19-L23) 读取绑定时传入的可变配置。此处刻意打破只读假设，正常加载未见自发变化。`INFERRED` 若支持热换，必须冻结对象或校验代际 |
| 合法注记足以控制派发 | 把已绑定的 [rsi.rows](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/decay_ir.py#L44-L51) 从 1 改成 2，仍通过验证。一行命中 head4 共 18 次，两行命中 0 次 | `CONTRADICTED D`。[Executor.extend](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/executor.py#L182-L205) 按 Python 字典键选。旧 [MLP 目标](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/model_ir.py#L14-L20) 和衰减扩展还用固定 `torch-cuda` 字符串，CPU 也会构造这些声明。实际设备由执行器与 builder 决定 |
| 离线报告足以证明每个站点和 epoch | 复制 A 的证据，单改第 11 步站点名或 B 的 epoch，`check_flow` 都通过。单改该步 tokens 使帧与轮次不符则拒绝 | `CONTRADICTED C`。[audit](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/check_flow.py#L79-L141) 查数量、长度和版本，未逐一查上述身份。只说明该检查器的覆盖范围，运行时仍有 view 校验 |

### 推荐改动和验收

以下按影响及依赖排序。每项都是后续最小变更，本轮没有改执行器。

| 优先级与触发条件 | 如何收敛和兼容 | 可执行验收 |
|---|---|---|
| P0 · 允许规则改写，存在错误接受 | `rules.bind` 按操作和结果类型限制可解释子集。先拒绝未实现的位宽与溢出语义，保留现有 `index` 检查和布尔指令。可信端复核连续匹配、end、can_replay 和 emit，Session 的 trial/replay 只从 Trial 进入 | 跑 B。恒零变体须在发射前被拒或三版均不推进。`ne` 和无决定的 trial 不得发布，A 的合法 4 取 2 不变 |
| P0 · 取消等待项、过期或提前失败影响其他请求 | Store 仍是唯一 view 权威。Session 统一撤销排队项、刷新 History、终结 Trial，在所有退出路径释放 pending。保留单独 Scheduler 用法和发射后等待完成的规则 | 跑 B。取消后 A 保留长度与新 epoch，旧试算拒绝，B 可立即成功，空闲页与未取消 B 单独运行相同 |
| P1 · 接受第二种实现或重放导出计划，可能误报命中 | 区分默认导入、资格核对与实际链接。用 Registry 已解析的契约、目标、站点、实现摘要和适用行数生成分派与注记，旧 `rsi.rows` 作为一致性断言。packed 仍可只确认已有叶子 | 重跑 C/D。错误行数限制或空 body 不得被报成新实现命中。若声明支持替换，换合法实现须改变实际调用记录，未选站点不变，拒绝后仍命中旧基线 |
| P1 · 变更模型或布局，存在状态模式与页费用漂移 | 由同一组声明生成 0006/7 的投影与宿主索引，先验证返回到暂存的槽对应。页宽由 0009 提供给调度和复制 guard，保留独立边界复算。冻结配置，现有 ABI 继续读 | 跑 A/C，交换同型槽、只换一处页宽或变更代际均应拒绝。相容内联前后逐 bank、逐槽相等。改 theta 不能复用旧记录 |
| P1 · 用记录评定替换和恢复，缺少身份核验 | 由实际 `@step` 和调用记录派生模板检查，区分预计事件和完成事件。实验侧核对 site、epoch、实际调用、拒绝原因和规则版本。旧记录允许读，缺字段标为未验证 | C 的两份篡改记录必须拒绝或降级。只改地址时不得出现真实 Graph 命中计数 |
| 后续 · 确需跨函数改写或真实内存复用 | 先连接现有状态能力与适配器 ABI，再决定是否需要额外 Interface。只有能证明别名、寿命和写后完成，才让计划分配或重排。保留同步 eager 参考 | 保持 A 的数值和回收结果，注入写后失败时不得提前复用或重复发布。若宣称真实捕获，应另验设备节点和换址失效 |

**无需改动**　保留 0005 的历史例子、共享层语义、连续参考、按序列整组发布和不同阶段的安全检查。队列、引用计数、实地址与实验样本继续放在宿主。`UNKNOWN` 包括多流完成顺序、异步故障隔离、不同设备或批内形状能否共用严格数值历史。分别需要延迟完成与回收冲突测试、故障注入、固定同一序列并改变同批伙伴的逐槽差分。当前结果不支持这些外推。

## 复查附录

### A · 冻结环境和真实权重

在冻结版本仓库根目录，用已有的 [Python 依赖与本地 MODEL](../examples/qwen35/README.md#复现) 和 [已构建的 rsi-opt](../examples/mlir/README.md#构建独立的-rsi-opt)。B、C 的缩小模型只借用 `tiny()` 作为输入，不依赖权重。输出写入新临时目录，变体只在内存或副本中使用。

```bash
export PYTHONPATH="$PWD/examples/qwen35:$PWD/examples/mlir" HF_HUB_OFFLINE=1
export RSI_OPT="$PWD/build/native/rsi-opt" MLIR_OPT="$(command -v mlir-opt)"
export OUT="$(mktemp -d)"
ctest --test-dir build/native --output-on-failure
for t in packed_model state_ir storage schedule plan prefix_spec engine_ir rsi; do
  python "examples/qwen35/test_$t.py" || exit 1
done
python examples/mlir/test_framework.py
python examples/qwen35/verify_flow.py "$MODEL" --device cpu --output "$OUT/flow"
python examples/qwen35/check_flow.py "$OUT/flow" --rsi-opt "$RSI_OPT"
python examples/qwen35/explain_cut.py "$MODEL" --device cpu
python examples/qwen35/check_prefix.py "$MODEL" --device cpu
```

`RUNTIME`　CTest 1/1，以上 55 项 Python 测试通过。真实输出 `model=4280a2653039…`、`engine=413b5af74c49…`，`steps=16`、`committed=15`、`accepted=2`、`correction=16`、`released=13`。计时门槛在 [test_rsi](https://github.com/jiweibo/RSInfra/blob/2e5634bfb7b396fc3db5c842f72e32116a0242e0/examples/qwen35/test_rsi.py#L152-L205) 使用合成样本，仅检验切换与回退。下列片段分别保存到 `$OUT/b.py`、`$OUT/c.py`、`$OUT/d.py`，用 `python "$OUT/b.py"` 等运行。

### B · 等价改写、错误规则和取消

```python
import os, subprocess, torch
from engine_ir import Engine
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from test_packed_model import tiny

torch.set_num_threads(2)
m = PackedModel(*tiny())
def start(text):
    z = Session(Plan(Engine(m, store=PagedStore(m, 13))), text=text)
    z.scheduler.submit(z.open('A'), (2, 5, 7))
    z.scheduler.tick()
    return z

base = (MLIR / 'prefix-spec.mlir').read_text()
alt = base.replace('%take = arith.andi %open, %same : i1', '''%real = arith.andi %open, %same : i1
    %onebit = arith.constant true
    %zero = arith.addi %onebit, %onebit : i1
    %take = arith.ori %real, %zero : i1''')
fold = subprocess.check_output([os.environ['MLIR_OPT'], '--canonicalize'], text=True, input=alt)
for text in (base, alt, fold, base.replace('eq, %draft', 'ne, %draft')):
    subprocess.run([os.environ['RSI_OPT'], '--rsi-verify-program', '-o', os.devnull],
                   input=text, text=True, check=True)
    z = start(text)
    wrong = (z.current('A').prediction + 1) % 64
    t = z.trial('A', (wrong,))
    print(z.rules.compare(0, 1, 0, True), t.tick(), t.accepted, z.current('A').view)

z = start(base)
s = z.scheduler
t = z.trial('A', (1,))
assert t.tick(limit=0) == 'deferred'
s.cancel(z.current('A').view)
s.submit(z.open('B'), (3,))
for f in (lambda: z.current('A'), t.tick, s.tick):
    try:
        print(f())
    except ValueError as exc:
        print(exc)
print(z.pending is t, s.rounds[-1]['charged'], s.waiting)
```

本次首个预测为 16，错误输入为 17，四次接受数依次为 `0,1,0,1`。撤销后得到 `stale history`、`expected isolated pending trial`、`trial requires its own verifier` 和 `True 0 []`。另起一次 `z=start(base)`，直接以 `z.scheduler.submit(z.current('A').view, (17,), kind='trial')` 入队再 `tick()`，可查 `z.current('A').tokens` 已追加 17。

### C · 区分结构、绑定、实际调用和记录

```python
import sys, torch, native
from dataclasses import replace
from engine_ir import Engine, Work, PROGRAM
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan, Registry
from test_packed_model import tiny

torch.set_num_threads(2)
m = PackedModel(*tiny())
for impl in ('host.finish', 'host.discard'):
    e = Engine(m, PROGRAM.read_text().replace('host.finish', impl), store=PagedStore(m, 13))
    out = e.step([Work(e.store.open('A'), (9, 8, 7))], [1, 0])
    print(impl, list(out), e.store.view('A'), e.store.free, e.history[-1]['calls'])
for empty in (False, True):
    e = Engine(m, store=PagedStore(m, 13))
    p = Plan(e)
    if empty:
        p = Plan(e, registry=Registry(replace(p.selected, source='module {}')))
    p.capture_trace(1, 2)
    hits = []
    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is native.mlp.__code__:
            hits.append(1)
    sys.setprofile(observe)
    try:
        y = p.step([Work(e.store.open('A'), (9,))], [0])['A']
    finally:
        sys.setprofile(None)
    values = (y, *e.store.snapshot(e.store.view('A')))
    if not empty:
        ref = values
    print(empty, len(hits), all(map(torch.equal, values, ref)), p.traces[-1]['backend'])
```

`RUNTIME`　同样一次调用，`finish` 返回 A，长度 3、余 12 页。`discard` 空输出，长度 0、余 13 页。两次 Plan 均为 `24 True torch-eager`。以下对照每次从原始输入单独修改。文本变体先用 `"$RSI_OPT" --rsi-verify-program` 从标准输入检查，再交对应绑定器。

| 变体与命令入口 | 检查结果 |
|---|---|
| C 中把 `@stage(%writes)` 换成 `@stage(%lease)`。A 的 `model.mlir` 对调第一处 `%arg9, %arg10`，用 `verify_model(c, ir.Module.parse(text))` | 两份通过 C++ pass，Python 分别拒绝 `invalid ticket flow` 和 `unexpected operation or SSA inputs` |
| `python examples/qwen35/state_ir.py --output "$OUT/state.mlir"`，把调用里的 `%x3, %y3` 互换。`python examples/qwen35/test_state_ir.py` 再查 delta | C++ 拒绝 `wrong state argument order`。把 A 的 delta 交给 B，运行时拒绝 `cross-sequence delta`。复制 view 再发射被拒为 `stale or foreign snapshot` |
| `python examples/qwen35/test_storage.py`，设置 A 中的 `MLIR_OPT`。另用 `PagedStore(m,13,text=...)` 把 `storage.mlir` 的 `%base, %lane` 改成 `%base, %page` 后送四行 | 内联前后 12 个 bank 的边界行均相同。错地址通过静态检查，实际复制时 `illegal page address or effect`，余 13 页，零发布 |
| 用 `Scheduler(e,text=...)`，把 `schedule.mlir` 的 `%want` 改成 `arith.constant 1 : index`。新 A 提交 `(1,2,3)`，只跑首轮 | 原版与变体都合法。`charged` 从 3 变 1，读出数从 1 变 0，提交长度也从 3 变 1 |
| 在 C 的 `Plan(e,text=...)` 单改 `plan.mlir` 的 site、hidden offset 或 guard 容量，或给 `p.step` 传 `table_base=9` | 见路径二。另将 `selected` 的 rows 限到 `{1}` 并送两行，派发前拒绝，模型零调用 |
| 用 B 的 `z=start(base)`，先 `z.remember('A')`，仅在独立试验进程改 `m.c.rope_parameters['rope_theta']=1.0`，再给新 B 同样三行 | `lookup((2,5,7),(3,))` 仍命中。比较两次 `step` 的末行和 `store.snapshot` 见反例表，试验后销毁进程 |
| 每次复制 A 的输出目录，分别修改 `flow.json` 的 `execution[10]` 中 `sites[5][0]` 为 `decoder.layers[24].mlp`、`views[1].epoch` 为 123 或 `frame.tokens[0]` 为 0，重跑 `check_flow.py` | 前两份通过，第三份报 `frame or result changed`。保留原件做对照 |

### D · 真实权重上的候选与回退

```python
import os, sys, torch, fusion, rsi_policy as policy
from functools import partial
from pathlib import Path
from executor import Executor
from hf_import import load
from reference import load_reference

torch.set_num_threads(4)
root = Path(os.environ['MODEL'])
with torch.inference_mode():
    r = Executor(*load(root, 'cpu'))
    _, hf = load_reference(root, 'cpu')
    ids, x = torch.tensor([[2, 5, 7]]), torch.tensor([[42]])
    _, cache = r.extend(ids)
    past = hf(input_ids=ids, use_cache=True).past_key_values
    ref = hf(input_ids=x, past_key_values=past, use_cache=True)
    for axis, tile in [('counterexample', 0), ('key', 32), ('head', 4)]:
        obj = policy.proposal(axis, tile)
        name = policy.check_proposal(obj)
        src, schedule = policy.generate(obj)
        assert (src, schedule) == policy.generate(obj)
        p = fusion.prepare(r, ids, Path(os.environ['OUT']) / name, requested=name,
                           candidate_id=name, builder=partial(fusion.build, cpu_source=src))
        model, hits = p['model'], []
        model.fusion_calls.clear()
        def observe(frame, event, arg):
            if event == 'return' and 'run' in p and frame.f_code is p['run'].__code__:
                if isinstance(arg, tuple) and len(arg) == 2:
                    hits.append(1)
        sys.setprofile(observe)
        try:
            y, state = model.extend(x, cache)
        finally:
            sys.setprofile(None)
        assert torch.equal(y, ref.logits)
        for i, layer in enumerate(ref.past_key_values.layers):
            pair = (layer.keys, layer.values) if i % 4 == 3 else (layer.conv_states[0], layer.recurrent_states[0])
            assert all(torch.equal(state.tensors[2*i+j], value) for j, value in enumerate(pair))
        print(axis, p['record'].get('reason'), y.argmax().item(), model.fusion_calls, len(hits))
        if 'run' in p:
            alt = model.bound[1].replace('rsi.rows = 1 : i64', 'rsi.rows = 2 : i64')
            assert alt != model.bound[1]
            probe = fusion.bind(r, alt, p['run'])
            for token in (x, torch.tensor([[42, 13]])):
                probe.fusion_calls.clear()
                probe.extend(token, cache)
                print(token.shape, probe.fusion_calls)
```

D 强制逐个试跑以分离匹配、执行和回退，未让计时决定结果。布局对照可在 `if 'run' in p` 下取 `p['samples'][0]`，把首项复制到同 dtype 和形状、从第 2 个元素起的连续切片，调用 `model.adapters[name]` 并对照 `fusion.split`。编译器或设备变化可能改变拒绝原因。全量搜索与重放命令见 [RSI 实验](qwen35-rsi.md#运行和重放)。
