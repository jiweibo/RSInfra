# RFC 0032 · 从语义 IR 到执行计划与设备调用

[RSInfra IR Specification 第四章](ir-specification.md#第四章--lowering-pipeline) · [#35](https://github.com/jiweibo/RSInfra/issues/35) · [两组状态的 MLIR](../examples/mlir/private-stage.mlir) · [双计划重放](../examples/qwen35/lowering_demo.py) · [离线核对](../examples/qwen35/check_lowering.py)

## 1. 换一个 MLP 实现，再交换 K 和 V 的物理位置

同一条请求先计算 3 行，在行 2 读出下一项。命中前缀以后，将这 3 行安装到空序列，再逐行续跑。我们允许执行器交换两次独立投影的计算顺序、改变页大小和物理存放顺序。它仍得回答三个问题。

1. `decoder.layers[0].mlp` 最终调用了哪个实现，其他层有没有一起改掉？
2. 第 3 层注意力的两个结果同型，怎样证明下一次读取的 K 没被 V 覆盖？
3. 计划声明支持 CUDA Graph。如果提交到一半失败，哪一行可以继续，谁还持有写权？

[真实文本对照](../examples/qwen35/verify_lowering.py)把一次模型导入交给两份独立的计划。下表记录各计划在默认候选目录里的选择。

| 维度 | baseline | candidate |
|---|---|---|
| 输入 | 同一份 `@extend`、`@stage`、`@step` | 三个输入逐字节相同 |
| 第 0 层 MLP | `torch.mlp` | `torch.mlp.up_first@1`，先算 up，保留 BF16 SiLU 舍入点 |
| 其余 MLP | 23 个默认调用点 | 仍为 23 个默认调用点 |
| 每页行数与物理顺序 | 4，KV | 2，VK |
| `layer3.k` 与 `layer3.v` | `@extend` 返回值 7、8，物理区 0、1 | 返回值仍为 7、8，物理区 1、0 |
| 发射 | PyTorch eager | 可准备单行 CUDA Graph。CPU 全程走 eager |

同一设备、同一切分的选中 logits、每个逻辑槽和下一次预测都要对照。只看预测会漏掉 K/V 错位或递推状态提前更新。换设备、改变切分或改精度策略要单列。这里的两份合法计划都没有授权改变这三件事。

## 2. 转换顺序与职责

适用范围是现有 Qwen3.5 packed 计划入口，包括文本、动态 LoRA 的既有域和完成提示后的图文 Decode。图文 Prefill 沿用视觉编码和 [ImageFrame](../examples/qwen35/image_model.py) 的实现。它向目标移交逻辑历史，目标重新选择布局与实现。独立的 Engine、NeoX 和合成单头记忆保留各自的入口。

```mermaid
flowchart TD
  M["Model · @extend"] --> L["核对状态槽与结果来源"]
  S["State · @stage"] --> L
  E["Engine · @step"] --> L
  F["布局与 storage.mlir"] --> P["MLIR 内联和规范化"]
  P --> L
  L --> W["@stage_private · 仅写私有结果"]
  W --> B["@plan · 校验依赖并选择实现"]
  B --> C["@extend 副本 · 绑定后的执行程序"]
  C --> G["可选的本地捕获和发射前检查"]
  G -->|eager 可用| A["调用 PyTorch 实现"]
  G -->|图已就绪| D["提交分段 CUDA Graph"]
  A --> T["执行私有写入并确认完成"]
  D --> T
  T --> R["校验决定与写权后发布或丢弃"]
  D -->|部分发射后失败| X["中止并排空，完成未知则隔离"]
```

图里有两条可以独立准备的输入。语义程序的模型、槽和步进关系来自前三章，物理布局是目标端选择。`PagedStore` 可先于 `Engine` 构造。以下编号是依赖顺序和导出文件名，同号输入之间没有时钟关系。`00` 到 `06` 都能单独解析。一个步骤的输出在下一步被重新核对。

| 阶段 | 输入与实际产物 | 允许做的事 | 核对者与失败行为 |
|---|---|---|---|
| `00-model` | 模型族、参数和 `Entry` 生成 `@extend` | 建立字段到真实 SSA 消费者、结果到槽的关系 | [模型导入与验证](../examples/qwen35/packed_model.py)核对形状、来源、代次。角色交换、输入变化或过期拒绝 |
| `00-state` | 同一个 schema 生成 `@stage`，契约 `state.packed@1` | 将每组的两个更新、视图和写许可接到唯一 `rsi.stage_pair`，返回有序 delta | [注册验证器](../compiler/rsi-opt.cpp)检查分组、类型、顺序和唯一消费。绑定时还要逐槽接上模型的精确结果 |
| `00-engine` | 同步或双流的 `@step` | 固定 pack、acquire、invoke、stage、可选 await、finish 的票据传递 | [verify_step](../examples/qwen35/engine_ir.py)检查精确 ABI、实参来源与依赖。错票据不能进入运行时 |
| `01-layout → 02-storage` | [存储模板](../examples/mlir/storage.mlir)与页长、物理顺序生成可执行的 reserve、gather、scatter | 只在已识别的模板上跑标准 Pass。保留检查过的自定义规则 | [PagedStore](../examples/qwen35/paged.py)和 [Rules](../examples/qwen35/rules.py)限制页长、算术、复制和地址范围。非法布局拒绝 |
| `03-private` | 前三项语义输入和物理槽映射生成 `@stage_private` | 将逻辑更新变为顺序调用，重用当前批次已取得的许可 | [lower_stage](../examples/qwen35/lowering.py)核对结果索引、类型、更新方式和实际物理顺序。缺组、交叉接线或错区拒绝 |
| `04-plan` | 模型调用点与[计划模板](../examples/mlir/plan.mlir)生成 `@plan` 和 `@guard` | 写入选定符号、契约、实现和注意力分段。检查工作区寿命与依赖 | [bind_plan](../examples/qwen35/plan.py)拒绝跳过事件、重叠活跃工作区和无效调用点。显式计划与实现参数不能同时指定 |
| `05-bound` | 计划、目标、行数、资源效果与 Registry 生成 `@extend` 副本 | 物化匹配声明，只替换选中的调用点，生成可执行调用表 | [build](../examples/qwen35/packed_binding.py)检查 ABI、效果、来源、目标及实现摘要，再验消费者。能力缺失不静默替换 |
| 可选 `06-graph` | 本地存储与绑定结果接入 [@prepare 和 @submit](../examples/mlir/cuda-plan.mlir) | 先校验 recipe，再通过可用 CUDA 设备预热、捕获、重放 | [CudaPlan](../examples/qwen35/cuda_plan.py)复查行数、容量、代次、对象与地址。仅能在提交前改走已验证的 eager 路径 |
| 运行与发布 | 当前 `Work`、选行、视图和计划产生 `execution.json` 中的一次观测 | 实际 dispatch 一次。暂存、核对完成、按请求决定和发布 | [Batch](../examples/qwen35/state_ir.py)和具体存储检查授权与共同终点。返回一次模型结果不等于可见状态已经改变 |

`Plan` 是这里的执行入口。它保存已经绑定的模型、私有写入函数、存储程序和守卫。`@plan` 中的事件链约束 `reserve → gather → dispatch → scatter → complete → resolve` 的依赖。实际动作由 `@step` 的宿主实现、私有写入程序和存储执行器完成。单独遍历事件不会分配页面、调用模型或发布状态。

## 3. 精确看一次改写

以下摘录来自真实 Qwen3.5-0.8B 的 candidate。保留每行原有的 SSA 编号以便与导出文件对照。跨文件连接取决于版本、符号、`rsi.site` 和结果编号。

### 3.1 布局特化与实际复制

在 `01-layout` 中，`@scatter` 调用共用的地址函数。

```mlir
    %0 = call @offset(%arg0, %arg1, %arg2) : (memref<?xindex>, index, index) -> index
    %subview = memref.subview %arg3[%0] [%arg2] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    memref.copy %arg4, %subview : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
```

`02-storage` 中的同一段被 `builtin.module(inline,canonicalize,cse)` 改写。页长 2 已进入计算。先用位置商查页表，再用余数选页内行，最后乘行宽。

```mlir
    %c2 = arith.constant 2 : index
    %0 = arith.divui %arg1, %c2 : index
    %1 = arith.remui %arg1, %c2 : index
    %2 = memref.load %arg0[%0] : memref<?xindex>
    %3 = arith.muli %2, %c2 : index
    %4 = arith.addi %3, %1 : index
    %5 = arith.muli %4, %arg2 : index
    %subview = memref.subview %arg3[%5] [%arg2] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    memref.copy %arg4, %subview : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
```

这里运行了 IREE Python bindings 提供的 MLIR Pass Manager，每个 Pass 开启 verifier。`Rules` 重新取得变换后的符号表，再将有限的算术、`memref.load`、`subview` 和 `copy` 绑定给宿主解释器。解释器验证范围，并在实际复制点对 Tensor 执行读写。KV 先经过当前页对象及代次校验。`@reserve` 只计算需求，真正的页面所有权由存储层颁发。

有一个容易忽略的差异。若自定义程序在位置 0 执行未使用的 `arith.divui %position, %position`，原解释器会拒绝除零。删除这个表达式会让失败变为成功。只允许规范打印后与已知特化模板一致的程序进入上述 Pass。其他支持的程序走 `checked-interpreter`，保留原有检查。执行期复制失败时弃用该次私有结果。该用例已经调用一次模型，不能记作发射前拒绝。

### 3.2 逻辑更新如何写入对应的物理区

下面是 `00-state` 的一组输入，`%v3` 是视图，`%w3` 是写许可。两者都属于 `layer3`。

```mlir
    %d3 = "rsi.stage_pair"(%segments, %x3, %y3, %v3, %w3) {update = #rsi.update<"append">} : (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>, !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
```

`@extend` 的第 0 个结果为选中 logits。第 7、8 个结果来自 `decoder.layers[3].full_attention` 的第 1、2 个结果，分别为 K、V。`03-private` 仍按 K、V 的逻辑次序传参。

```mlir
    %3 = call @write_layer3(%2, %arg1, %arg8, %arg9) {rsi.banks = array<i64: 1, 0>, rsi.effect = "write.private", rsi.results = array<i64: 7, 8>, rsi.site = "layer3"} : (index, tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>) -> index
```

`rsi.results` 使用从零开始的完整函数返回值编号。`rsi.banks` 按逻辑槽列出所在物理区。将 logits 排除后，逻辑下标是 6 和 7，`PagedStore.kv` 在 VK 布局下以 `(7,6,...)` 开始。故 K 写到区 1，V 写到区 0。替换型卷积窗口与递推状态以 `(-1,-1)` 表示不占 KV 区。索引从模型 schema 推导，规则没有写死 24 层或 48 槽。

`@stage_private` 使用 `plan.stage@1`。参数依次为批次票据、`segments` 和全部更新。每个 `@write_layerN` 消费上一张票据，最后返回唯一末票据。`index` 是宿主 ABI 的票据占位。运行时[调用表](../examples/qwen35/executor.py)传递当前批次的写入回调。该回调封装已经校验过的基准视图、私有写许可与当前请求下标。它只允许本次 `segments` 对象和相同顺序的原更新对象。每个请求执行一遍调用链，append 取当前行段，replace 取该请求的终态副本。`PagedBatch` 按已经核对的 `kv` 顺序执行真正的 scatter。单独改一个 `banks` 数字不能重定向写入。

[ODS](../compiler/RSI.td) 已有 `rsi.stage_pair`、view、lease、delta。注册的 `rsi-opt` 检查逻辑和私有两种形式。IREE wheel 没有注册 RSI 方言，Python 绑定只在读取逻辑状态时允许通用语法，要求整个模块与当前 schema 重建的结构逐项对应，随后关闭该选项。可等价重排但不在此形式内的状态程序仍拒绝。`state.packed@1` 目前要求 BF16 KV，替换对为 BF16 窗口与 F32 递推。旧 `qwen35.stage@1` 与 F32 的 `state.kv@1` 继续按原规则校验。

### 3.3 计划选择和可执行的模型副本

`00-model` 和 `05-bound` 中，实参与结果类型相同。`04-plan` 的 `dispatch` 指定哪一个调用点应改变。

```mlir
// 00-model
    %6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
// 04-plan
    %2 = call @event(%1) {rsi.bind = "decoder.layers[0].mlp", rsi.effect = "produce.updates", rsi.impl = "torch.mlp.up_first@1", rsi.operator = "qwen35.packed.mlp@1", rsi.site = "dispatch", rsi.symbol = "mlp"} : (index) -> index
// 05-bound
    %6 = call @mlp_selected(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
```

原声明仍被其他层引用。`@mlp_selected` 携带允许的行数、目标、契约、选中调用点与实现摘要。摘要来自受信任的适配器源码，不验证驱动、库版本或依赖闭包。`Registry` 使用 [Resource 与 Effect](resource-effects.md) 从实际操作数得到的访问要求进行匹配。默认目录只对 1、2、3、4 行开放 `up_first`。第 5 行必须用另一个明确选择且合法的计划。图文 Decode 选择单行的 `torch.segment_mlp`，LoRA 选择带适配器读取效果的 `torch.lora_mlp`。

`executor.lower` 把已验证的直线 SSA 与 native imports 固化成宿主操作表，`Plan._dispatch` 将 `bound.execute` 或 `Launch.invoke` 连同 `stage.execute` 送入同一个 `Engine.step`。两种路径共享私有写入与最终决定。只有进入可执行调用表的副本能影响计算。导出的 MLIR 和 JSON 没有加载任意动态库、注册实现或颁发写许可的权限。

## 4. 哪些转换会真的发射设备工作

| 动作 | 实际执行 | 能证明的范围 |
|---|---|---|
| 构建 `rsi-opt` 并执行 `rsi-verify-program` | 将 ODS 和 C++ 验证器编译为本地主机工具，对输入模块执行注册 Pass | 静态约束在规范化前后成立。尚未运行模型 |
| `01 → 02` | MLIR 标准 Pass 真正改变 IR，宿主解释变换后的内存规则 | 可观察 `call @offset` 消失、复制目标和实际页内容。没有产生目标机器码 |
| `00 → 03/04/05` | 通过 MLIR Python API 构造与校验函数、调用、声明和 SSA，再解析有限操作并绑定宿主函数 | `@stage_private` 和绑定副本参与执行。native 适配器进一步调用 PyTorch 与其所选的后端库 |
| `Plan.capture_trace` | 仅保存地址条件与代次，命中时仍走 eager | `graph_trace` 为真也没有 Graph 发射。实际 `replays` 为 0 |
| `CudaPlan.prepare` | 校验准备程序、分配目标端静态张量、预热，支持的 CUDA 设备捕获分段图 | 有捕获代次和就绪条件。训练权重、Python 解释器或不可见的库实现不会因此变成 RSI 编译产物 |
| `CudaPlan.step` | `Launch` 更新本地内容，依次回放各段并填入中间上下文，记录和等待完成事件 | 返回的 `submit` 站点和计数能证明运行时代码走到哪里。物理发射另取 CUDA API 与 kernel 活动互证 |

[图文特化](../examples/qwen35/image_plan.py)复用同一 `specialize_plan` 和 `decode_recipe`，保留图文位置、单行接口和目标容量。现有图程序以六处 full attention 为边界，有七段，不能据此推断任意模型也有七段。`Recipe` 在接受当前实现前检查分段与调用依赖。一个正式步骤的 `@submit` 开头与末尾如下。

```mlir
    %0 = call @update(%arg0) {rsi.site = "update"} : (index) -> index
    %1 = call @segment(%0) {rsi.site = "segment.0"} : (index) -> index
    %2 = call @context(%1) {rsi.site = "context.3"} : (index) -> index
// 中间还有 context.7 到 context.23 及相邻的 segment
    %13 = call @segment(%12) {rsi.site = "segment.6"} : (index) -> index
    %14 = call @record(%13) {rsi.site = "record"} : (index) -> index
    %15 = call @wait(%14) {rsi.site = "wait"} : (index) -> index
    return %15 : index
```

图回放期间没有重新进入每个 Python MLP 函数。准备时的 Python 返回、正式回放计数、GPU kernel 事件是不同观测。一个 `segment` 也可以启动很多 kernel。不能把某个图节点的编号直接解释为某个模型调用点。

## 5. 失效、回退与唯一发布

模型与状态的逻辑版本、页面代次、捕获代次是不同的数。视图的 `(seq, epoch, version, length)` 约束这一次请求。没有捕获时仍可能有完全可用的模型与页池。只有 Graph 专属的条件失效且 eager 自身能通过全部校验时，才允许在本次调用里改选 eager。

| 时间点 | 故障或守卫 | 处置和可观察结果 |
|---|---|---|
| 计划构造 | 同型实参互换、连接了旧票据、换了 `state.packed` 版本、遗漏更新、工作区重叠 | 诊断可见 `state.packed@1 signature or wiring`、`invalid ticket flow`、`wrong state result or bank` 等。没有模型调用或可见发布 |
| 选型 | 目录缺少指定实现、行数超域、参数效果不符 | `unavailable implementation` 或绑定诊断。显式重建合法计划，不在失败的请求中偷偷更换语义 |
| 发射前 | 权重或模型换代，规则、bound、stage 或精度改变 | `stale model`、`stale plan` 或 `stale numeric policy`。失效计划不能继续复用旧页与旧权重 |
| 校验请求 | 段、位置、当前视图或首个读出不合法 | `pack` 拒绝错误位置。测试将 `acquire` 设为一经调用就报错，确认未进入页面预留。即使已有宿主历史行也没有模型返回 |
| 存储身份 | 页池换对象但保留地址，或对象不变而底层地址变化 | `unavailable or rebound pool`。不准借助 eager、快照分支或本地安装绕开。不得新增引用、写者或恢复回执 |
| Graph 专属 | 缺捕获、代次过期、已捕获输入地址变化、形状或容量不符 | `not-captured`、`address-changed`、`shape-or-capacity` 等。在第一次提交前重验 eager。图文守卫探针各调用一次 eager，决定丢弃，图提交零次 |
| 调用以后 | 私有写入失败、决定抛错，或首段已提交、下一次上下文更新报错 | 当前调用抛错并中止。保留部分返回与计数，旧边界继续有效。图标记失效，禁止同一次调用里重放或改走 eager |
| 排空与回收 | 无法证明读者都已结束 | 隔离相关资源和图对象。不能重新分配，也不能声称可恢复。确认排空、撤销未发布写权后，调用者可从最后一次成功提交显式再发起一步 |

异常前已经建立的 `last_execution` 只描述相应的那一次 dispatch。进入新一步时先清空它。若静态检查或前置守卫直接拒绝，不得拿上一次成功的记录冒充本次观测。例程对**已经调用模型**的完成和中止步骤做离线核对，建模前拒绝通过异常和资源不变量测试。

发送方和接收方继续遵守[状态交接](state-transfer.md)。前缀只读命中和分支不转移原写权。PD 交接不能传递本地页表、工作区票据或图对象。对原会话切换浮点矩阵乘法策略后，即便在新策略下重建的 `Plan` 可以独立通过 `validate`，旧会话的 freeze、prepare、grant、install、claim 仍应各自拒绝。恢复原策略后才能完成原协议。此检查独立于新 Plan 的精度字段。

## 6. 怎样复查一个调用点

每个计划归档包含八个阶段文件。若计划带 recipe，则加 `06-graph.mlir`。有此文件的 CPU 归档仍可能完全没有图回放。另有两份由[记录器](../examples/qwen35/lowering_evidence.py)生成的 JSON。

| 文件和字段 | 如何连接 |
|---|---|
| `origins.json` 的 `schema=lowering@1` 与 `stages` | 每项记录文件名与原文 SHA-256，按依赖顺序排列。保留模型代次、精度、目标、实现摘要、布局和实际 Pass 名称 |
| `fields` 与 `extend` | 字段以角色、名称连接到 `(site, operand)`，按真实 use-def 提取。`extend[site]` 同时保留绑定前后符号、契约和实现。空使用列表不能捏造独立算子 |
| `stage_private` | 对每个更新列出生产者的站点和结果号、逻辑槽、完整返回值编号、物理区和写入效果。重复执行按视图顺序区分 |
| `step`、`plan`、可选 `prepare` 和 `submit` | 由各自函数中的 `func.call` 提取，保留调用点、契约和已有的效果或流名。函数名是站点命名空间的一部分 |
| `execution.json` | 数组下标是本例内的步骤顺序。以 `bound` 连接 `05-bound` 的摘要。`views` 和 `frame` 保存版本、段、位置、读出和可选三轴坐标 |
| `host_returns`、`model_returns`、`selected_returns`、`private_returns` | 仅在相应操作实际返回时记录。真实文本对照另用 `sys.setprofile` 数返回张量的适配器函数，得到 `independent_returns` |
| `backend`、`guard`、`generation`、`submit_returns`、`replays`、`waited` | 描述实际路径、图守卫、捕获代次和已返回的提交动作。eager 的 `waited` 为 null，Graph 未到达 `wait` 时为 false。该字段不表示异常处理是否排空成功 |
| `abort`、`quarantined`、`published` | 分别记录中止、隔离和真正发布的序列及终点。空发布可以来自主动丢弃，应结合中止标志判断 |

例如查 `layer3.k`，先定位 `stage_private.layer3.from[0]`，得到 `decoder.layers[3].full_attention` 的结果 1。再查该组的 `results[0]=7` 和 `banks[0]=1`，在 `03-private` 复核调用参数。最后按 `execution.json` 的 `views` 顺序检查 `private_returns` 和 `published`。一次混合批中两条请求都可完成暂存，只有 A 出现在发布集合。若 Graph 仅完成 `update, segment.0`，本步没有 `layer3` 的私有返回，也就没有新的已提交 K。

[离线检查器](../examples/qwen35/check_lowering.py)重新执行布局变换、逆向撤销唯一的站点替换并比较语义模块、检查槽和物理顺序、逐步核对调用返回与发布。设置 `RSI_OPT` 时，额外对每个阶段执行注册验证。它面向本章示例的整段发布、丢弃与中止记录。任意记录者可以重写 JSON，因此文件摘要只用于一致性检查。检查器不能证明设备真的运行、某个 kernel 的算子归属、模型身份的真实性或未记录请求的结果。归档不保存指针、权重、原始图片或可重用的权限。实际请求标识、绝对位置和路径仍需发布者自行脱敏。

## 7. 可复现实验

在仓库根目录按顺序运行。使用 Python 3.12 和 `uv`，先准备 [LLVM/MLIR 21.1 的构建环境](../examples/mlir/README.md#构建独立的-rsi-opt)。`MLIR_DIR` 为安装目录的 `lib/cmake/mlir`，`MLIR_OPT` 为同一版本的 `mlir-opt`。只运行无权重示例不要求 CUDA。

```bash
set -euo pipefail
mkdir -p build
OUT=$(mktemp -d "$PWD/build/lowering-XXXXXXXX")
export MLIR_OPT="${MLIR_OPT:?set MLIR_OPT}"
cmake -S compiler -B "$OUT/native" -G Ninja -DMLIR_DIR="${MLIR_DIR:?set MLIR_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/native" -j2
ctest --test-dir "$OUT/native" --output-on-failure
export RSI_OPT="$OUT/native/rsi-opt"
python3 compiler/test_dialect.py "$RSI_OPT" > "$OUT/diagnostics.txt"
py=(uv run --no-project --python 3.12)
"${py[@]}" examples/qwen35/lowering_demo.py --output "$OUT/first"
"${py[@]}" examples/qwen35/lowering_demo.py --output "$OUT/second" --replay "$OUT/first"
diff -qr "$OUT/first" "$OUT/second"
"${py[@]}" examples/qwen35/check_lowering.py "$OUT/first/baseline" "$OUT/first/candidate"
"${py[@]}" examples/qwen35/test_lowering.py
bash examples/check.sh cpu
```

[无权重例程](../examples/qwen35/lowering_demo.py)使用固定的合成参数。第二次从存档读取状态和引擎输入，按当前受信任的模型与布局重新生成两份计划，在任何一步调用前核对全部 MLIR。实际执行后再比较来源、执行记录和摘要。只改 `03-private` 中的物理区会导致 `replay mismatch`，还没有进入 `Plan.step`。单独改 `origins.json` 中的生产者结果号也能被检查器识别。

真实权重使用[固定文本快照](../examples/qwen35/README.md#复现)和[对应的预处理器](image-language.md#6-可复制的命令)。`MODEL` 指向 Qwen3.5-0.8B 的 `2fc06364715b967f1860aea9cf38778875588b17`。`PROCESSOR` 指向同版 `preprocessor_config.json`。下面沿用上一段的 `OUT`、`py` 和验证器。

```bash
export HF_HUB_OFFLINE=1
"${py[@]}" examples/qwen35/verify_lowering.py "$MODEL" --device cpu --output "$OUT/text"
"${py[@]}" examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
  --device cpu --output "$OUT/bridge" --lowering "$OUT/image"
"${py[@]}" examples/qwen35/check_lowering.py "$OUT/text/baseline" "$OUT/text/candidate" "$OUT/image"
"${py[@]}" examples/qwen35/verify_recovery.py "$MODEL" --device cpu --output "$OUT/recovery"
"${py[@]}" examples/qwen35/verify_chunks.py "$MODEL" --processor "$PROCESSOR" \
  --device cpu --output "$OUT/chunks"
```

图文交接的 `--lowering` 目录与协议归档分开。另一次运行可使用新的输出目录及 `--replay "$OUT/bridge"` 做同端校验。跨版本验证沿用[上一章的两进程方法](state-transfer.md)，让两个导出的 Prefill 与 Decode 互换。未请求阶段归档时沿用原有的子进程参数列表。旧版目标不认识新选项。

设备实验需要单张已分配的可见 GPU。环境应预装两个验证脚本开头列出的依赖和支持 CUDA 的 PyTorch。下列脚本调用当前环境的 `python` 和 `nsys`。可设置 `NSYS` 为可执行文件路径。使用各自独立的新目录。

```bash
bash examples/qwen35/trace_media.sh "$MODEL" "$PROCESSOR" "$OUT/device-image"
"${py[@]}" examples/qwen35/check_lowering.py "$OUT/device-image/lowering"
bash examples/qwen35/trace_lowering.sh "$MODEL" "$OUT/device-text"
"${py[@]}" examples/qwen35/check_lowering.py "$OUT/device-text/probe/baseline" "$OUT/device-text/probe/candidate"
```

[图文采集](../examples/qwen35/trace_media.sh)只打开目标端预热后的后两步。读取 NVTX 区间、同线程的 CUDA API 和同一进程中 correlation ID 对应的 kernel，按每次 launch 比较图节点集合。[文本采集](../examples/qwen35/trace_lowering.sh)要求交替出现两个 eager 和两个 Graph 窗口，eager 必须有 kernel 且无图调用，Graph 的物理调用数要与成功回放计数相同。查询失败、缺少收据或没有窗口时，该项设备结果为未知。实际回放次数不能由静态段数补齐。

## 8. 验收结果和证据边界

### 同一程序，两条合法路径

| 检查 | 观测 | 明确边界 |
|---|---|---|
| 合成权重 CPU | `3+1` 计算四行，读出 `[2,3]`。A 发布 3，B 取消。前缀命中，C 从 3 续跑到 4。两份计划逐步 logits 和 48 槽逐元素相同，资源全部释放 | 每份八个 MLIR，连同来源、步骤和摘要共 21 个文件。重建运行后逐字节相同 |
| Qwen3.5-0.8B 真实文本 CPU | 在长度 3、4、5、6 依次得到 `3710 → 369 → 279 → 1379`。先比较两计划，再与同切分 HF 和单序列读出对照。四个终点全量状态相等 | 基线每步 24 次默认 MLP 返回。候选每步 23 次默认、1 次 up-first。单独的失败探针不计入四步。未借用图文结果验证文本 GPU |
| [#38](https://github.com/jiweibo/RSInfra/pull/38) 后两项保护的 CPU 补验 | 同地址换对象、同对象换地址时，分支和安装均拒绝。`highest → medium` 时，五个交接动作逐一拒绝。策略恢复后正确领取，整个探针只调用一次模型 | [文本设备脚本](../examples/qwen35/verify_lowering.py)包含相同检查。本章未取得该次独立设备回执，这两项只报 CPU 结果 |
| 真实图文 CPU 与单张 H20 | 同机两个进程。已提交 34 行时保留 `[32,64)` 和 `(2,6,2)`。完整提示按 `[1,9,24,24,9,4]` 到 KV 71 和旋转位置 15。目标编码 0 次，ACK 丢失后只安装一次 | 各端同切分逐次核对选中 logits 和全部 48 槽。旧版 7 个交接文件分别与 #38 对应端归档相同。CPU 两个版本交换职责，两个方向各 7 份相同 |
| 兼容性 CPU | 试算 4 项只接受 2 项时，丢弃 12 的末态，从 8 重放到 10，再续到 11。独立记忆 7 行查 64 行。Pythia-14m 分支消费 187 得 42，12 个 KV 槽与 HF 相同 | 记忆仍为合成单头。Pythia 走原有纯 KV 路径。不同切分另外量化，单图整段与分块在 CPU 的末行 logits 最大绝对差为 `0.140625` |

### 在图文路径区分三步、两步和一次中止

H20 设备验证对应[执行源码](https://github.com/jiweibo/RSInfra/commit/6b3b258c65238debff736a95c43febfd40c043f5)。环境为 PyTorch 2.11.0+cu130、CUDA 13.0、Transformers 5.14.1、IREE 3.15.0、Nsight Systems 2026.1.1。后续 [子进程参数兼容修改](https://github.com/jiweibo/RSInfra/commit/ec7eb7e71f24b59637bed082b1b3aa160ad2ee5d)在 CPU 双向验证，设备本次开启归档，入参和运行时逻辑相同。分别核对以下三类证据。

1. 设备端运行记录中正式三步均走 Graph，`71 → 72 → 73 → 74`，每步返回七段、六次上下文更新、record 和 wait。预测为 `2438 → 13 → 561 → 1822`。每步随后完成 24 组私有更新。两个前置守卫探针走 eager 且没有发布。
2. 独立的 Nsight 采集只覆盖后两步。两个 `rsi.image.submit` 区间各有 7 次 `cudaGraphLaunch`。关联 3,912 条图内 kernel 活动，1,956 个不同图节点 ID。两步每段的活动数均为 `[316,321,321,321,321,321,35]`，对应段的节点集合相同。这个结果验证发射，不评估性能。
3. 在位置 74 消费 1822，故障注入使首段后的上下文更新抛错。记录只有 `update, segment.0`，模型调用一次，未进入私有写入，发布集合为空。旧 48 槽未变。排空后显式调用 eager 得到 1829，长度为 75。这个故障点在采集区间之外，首段计数来自运行记录。CPU 对应故障点在私有写入后，图提交为零。

### 负例必须能说明副作用发生到了哪里

[专项测试](../examples/qwen35/test_lowering.py)用同型输入交换、票据错接、状态偏移、图守卫轨迹、错误位置、过期模型、替换规则、页池和工作区地址变化、删除能力、过域请求、抛错、归档篡改与伪造发射覆盖边界。[注册测试](../compiler/test_dialect.py)另验物理区、写入效果、返回末票据和精确更新类型。判据包括实际模型调用次数、页面余量、视图对象、写许可、可见版本和异常后的显式续跑。一个实现若只打印了正确的阶段文本，却没有消费它，双流测试中观察到的真实写入回调序列和页内容就无法同时匹配。

## 9. 兼容性、替代方案和未覆盖范围

- **现有调用者**继续构造 `Plan(engine)` 或传入既有 `text=`。`state=` 允许提供同一 schema 的显式状态程序，`implementation=` 可指定合法候选。标准计划无需编辑时保留原模板字节。本地执行的阶段摘要不进入缓存身份或 PD 协议。跨端只发送已验证的逻辑内容，接收端在当前目标上重新 Lowering。
- **接入下一种实现**要先声明支持的算子契约、调用点、目标、行数与资源效果，通过 Registry 和实际绑定检查，再独立验证数值、状态、失效和恢复。源代码摘要只覆盖当前受信任目录中的实现。引入新 ABI 或新资源约束应显式升版，旧绑定继续被拒绝复用。
- **保留现有工具的理由**。确定性的布局内联交给 MLIR Pass Manager。带权属的私有更新通过 ODS 和 `func.call` 表达，目标确认与本地授权留在 Runtime。当前按一个稳定调用点改写，不需要新的匹配语言。若将来一条语义调用要跨多个匹配模式融合，可用 Pattern Rewrite 或 Transform 表达候选和失败传播，同时保留多对多来源。
- **未选用的办法**。只保存一条 JSON 计划无法约束真正的调用与复制。将整份宿主控制流一次编成设备代码，需要先定义远端写权、异步完成和失败排空的设备 ABI。把任意算术都交给 DCE 会破坏上面的除零拒绝。重跑整步则可能重复消费私有许可或执行已经发射的工作。
- **范围**。未验证整模型生成原生 GPU 二进制、任意 shape、任意外部方言、任意动态 Graph、多卡、跨机、持久故障恢复或性能收益。图文 LoRA、视频与音频执行仍拒绝。诊断归档为后续可视化保留输入，缺失的设备证据应显示为未知。
