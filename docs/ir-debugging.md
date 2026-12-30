# RFC 0033 · 沿一次请求查看 IR、提交与回退

**状态**　[Issue #35](https://github.com/jiweibo/RSInfra/issues/35) 的第二项 P1。基于 [PR #39](https://github.com/jiweibo/RSInfra/pull/39) 的 [`500d305`](https://github.com/jiweibo/RSInfra/commit/500d305bd1f6049cf9a49751a523e95d1c065498)，对应[统一规范第五章](ir-specification.md#第五章--离线调试)。[上手指南](../examples/ir-debug/README.md) · [生成器](../examples/qwen35/ir_debug.py) · [导入校验](../examples/qwen35/debug_archive.py) · [页面](../examples/ir-debug/viewer.js) · [CPU 测试](../examples/qwen35/test_ir_debug.py)。

一次图文 Decode 已经提交第一个 Graph 分段，为什么找不到 `layer3.k` 的新值？打开示例的「图文 · H20」，选 `#05` 和「执行与发布」。本步的 `@submit` 只返回 `update` 和 `segment.0`，`@step` 只返回 `pack` 和 `acquire`，私有返回数为 0。`layer3.k` 在计划中有物理区，执行却还没有走到暂存。请求 B 的已提交长度仍为 74。下一条记录 `#06` 是调用方从 74 出发的单独恢复。

这个问题需要同时查模型结果、布局、执行进度和可见历史。页面让读者从任一请求沿同一条证据链查看其余三项，并保留独立采集没有覆盖的空白。

## 1. 打开示例

在仓库根目录运行。只需要 Python 3.9 以上的标准库和现代浏览器。`-I -S` 隔离当前目录、用户包与启动脚本。没有设备、权重或网络也能生成并打开页面。

```bash
set -eu
mkdir -p build
out=$(mktemp -d "$PWD/build/ir-debug-XXXXXXXX")
python3 -I -S examples/qwen35/ir_debug.py --output "$out/index.html" --ir-dir "$out/ir"
printf '%s\n' "$out/index.html"
```

直接打开 `index.html`，可单独复制此文件。`--ir-dir` 另存逐字节核对过的阶段 MLIR，目录号与页面从左到右的顺序一致。输出为 **4 份计划、18 条执行记录、19 个请求视图**。第 2 份目录编号为 `1`。下文均从 0 编号。

| 目录 | 来源 | MLIR | 步骤 | 重点 |
|---|---|---:|---:|---|
| `ir/0` | [真实文本 CPU](../examples/qwen35/verify_lowering.py) 的 `candidate` | 9 | 5 | `2/vk`，只有第 0 层 MLP 替换实现，含暂存后注错与恢复 |
| `ir/1` | 同一验证程序的 `baseline` | 8 | 4 | `4/kv`，四次正常调用，用于逐站点对照 |
| `ir/2` | [固定合成参数的 CPU 混合批](../examples/qwen35/lowering_demo.py) 的 `candidate` | 8 | 2 | `3+1` 行，先取消 B，再从 A 的前缀分支出 C |
| `ir/3` | [真实图文交接](../examples/qwen35/verify_media_transfer.py) 的历史 H20 目标端 | 9 | 7 | 两个发射前守卫探针、三次正式 Graph 回放、一次中止、一次显式恢复 |

页面展开了每份计划的所有站点。文本各 101 个，图文增加一次特征注入，共 102 个。搜索 `layer3.k`、`full_attention`、`up_first` 或权重名均可定位。「层」按模型实际站点生成，入口和读出单列。`←`、`→` 在当前请求的步骤中导航。`Tab` 和 `Enter` 可打开对应 IR 与源码，`Esc` 返回。原始编号始终不因筛选改变。

## 2. 哪份记录有权解释一个值

[RFC 0032](lowering-pipeline.md) 的 `lowering@1` 仍是输入格式。读者侧没有另设执行方言、调度接口或设备日志协议。调试工具只消费这一批导出，并用原来的绑定器、Recipe 和验证器复查。下表中的来源可相互核对，但不能互相替代。

| 问题 | 权威来源 | 连接与边界 |
|---|---|---|
| 哪个调用产生了逻辑 K | `00-model.mlir`、`05-bound.mlir` 中的真实 SSA，`origins.json` 的 `extend` 和 `stage_private` | 在一个程序内用 `(函数, rsi.site)`，再取该调用的结果号。跨程序先看阶段摘要。打印的 `%21` 只在相应文本内有意义 |
| 从哪个输入读 | `fields[].uses`、函数参数角色及 operand number | 用真实 `arg.uses` 复查每条边。只列直接函数入参。中间 SSA 继续查原文。字段的使用点不能给出设备访存次数 |
| 状态写往何处 | `00-state` 的 `rsi.stage_pair`、`01-layout`、`02-storage`、`03-private` | `layout[3]` 按物理区列逻辑下标。`results` 为完整返回号。`banks=-1` 表示固定替换状态，没有分页区 |
| 实现如何选中 | `04-plan` 的 `dispatch`、`05-bound` 的调用和声明、[受信目录](../examples/qwen35/packed_binding.py) | 复核站点、原符号、契约、目标、实现摘要与行域。借助 `execution[].bound` 连接绑定副本 |
| 哪一步属于谁 | `execution.json` 数组下标、`views[i]`、`frame` | 全键含归档、步骤、批内视图序号。`(seq,epoch)` 标识该归档内的请求实例，`version` 和 `length` 是本步开始前的值 |
| 哪些调用已经返回 | [observation](../examples/qwen35/lowering_evidence.py) 记录的 `host_returns`、`model_returns`、`selected_returns`、`private_returns`、`submit_returns` | 只消费实际回调。`independent_returns` 若存在，另列独立 Python 函数返回数。模型调用按整批计一次 |
| 等待、发布和恢复 | [Engine._finish](../examples/qwen35/engine_ir.py)、[Launch.wait](../examples/qwen35/cuda_plan.py)、`waited`、`abort`、`quarantined`、`published` | 正常事件等待、宿主完成、发布、异常排空各有边界。没有查询到的事件保持未知 |
| 硬件是否发射 | [trace_media.sh](../examples/qwen35/trace_media.sh) 的窗口、`probe/bridge.json`、`observed.json`、CUDA API 与 NVTX 汇总 | 仅在协议、顺序、窗口和计数一致时显示逐窗独立观测。运行时提交依旧单列 |

三份 `00` 是并列语义输入。`01 → 02` 是存储规则的实际标准 Pass 变换。`00-model + 00-state + 布局 → 03` 生成写入链，`04` 描述效果顺序与选择，`05` 绑定执行副本，`06` 是可选准备和提交程序。并列打开 `00-engine` 与 `04-plan` 是对读两种职责，不能由文件编号推出前者被一个 Pass 编译为后者。

```mermaid
flowchart LR
  M[Model 的调用结果] --> B[绑定副本]
  M --> S[私有写入链]
  L[布局与页地址] --> S
  T[State 的有序状态组] --> S
  P[Plan 的选择] --> B
  E[Engine 一次调用] --> R[运行记录]
  B --> R
  S --> R
  G[可选的提交程序] --> R
  R --> V[请求可见历史]
  R --> C[按已知窗口比对]
  N[Nsight 独立采集] --> C
```

## 3. 从同一个站点对比两份真实计划

### 3.1 追踪 `layer3.k`

在「文本 · 候选」点击第一行的四个节点。下面是从 `ir/0` 和 `ir/1` 逐行取出的原文。每块均为模块中的片段，完整模块在 `--ir-dir` 输出内。

```mlir
// ir/0/00-model.mlir
    %21:3 = call @full_attention(%20, %arg2, %arg4, %arg331, %arg332, %1#0, %1#1, %arg54, %arg55, %arg56, %arg57, %arg58, %arg59) {rsi.site = "decoder.layers[3].full_attention"} : (tensor<?x1024xbf16>, tensor<?xi32>, tensor<?xi64>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>, tensor<?x64xbf16>, tensor<?x64xbf16>, tensor<4096x1024xbf16>, tensor<512x1024xbf16>, tensor<512x1024xbf16>, tensor<256xbf16>, tensor<256xbf16>, tensor<1024x2048xbf16>) -> (tensor<?x1024xbf16>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
// ir/0/00-state.mlir
    %d3 = "rsi.stage_pair"(%segments, %x3, %y3, %v3, %w3) {update = #rsi.update<"append">} : (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>, !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
// ir/1/03-private.mlir
    %3 = call @write_layer3(%2, %arg1, %arg8, %arg9) {rsi.banks = array<i64: 0, 1>, rsi.effect = "write.private", rsi.results = array<i64: 7, 8>, rsi.site = "layer3"} : (index, tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>) -> index
// ir/0/03-private.mlir
    %3 = call @write_layer3(%2, %arg1, %arg8, %arg9) {rsi.banks = array<i64: 1, 0>, rsi.effect = "write.private", rsi.results = array<i64: 7, 8>, rsi.site = "layer3"} : (index, tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>) -> index
```

`@full_attention` 结果 0 是隐藏状态。结果 1 和 2 是同型的 K、V。`@extend` 首位是读出，因此完整返回 7 的逻辑状态下标为 6。默认计划的物理列表以 `[6,7]` 开头，候选以 `[7,6]` 开头，K 的物理区从 0 变为 1。`@stage_private` 前两个形参为票据和分段，返回 7 的更新参数为 `%arg8`。将 `%arg8`、`%arg9` 互换再重新计算文件摘要，普通类型仍相同，[检查器](../examples/qwen35/check_lowering.py) 会在私有实参与票据链处拒绝。

在「IR 对比」选「布局 → Storage」。[PagedStore](../examples/qwen35/paged.py) 对标准模板运行 `builtin.module(inline,canonicalize,cse)`。候选的 `scatter` 由调用 `@offset` 变为以下行内计算。表中存的是页号，`%arg2` 是每行元素数。页面没有任何一次真实分配的裸地址。

```mlir
// ir/0/01-layout.mlir
    %0 = call @offset(%arg0, %arg1, %arg2) : (memref<?xindex>, index, index) -> index
// ir/0/02-storage.mlir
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

回到「调用追踪」，可看到 `layer3.k`、`layer3.v` 作为旧状态的读入位置。`packed_model.mix`、`native.attention`、`Batch._private_values`、`PagedStore._transfer` 分别解释分段计算、产生新值、追加与分页复制。私有返回证明该组回调返回，`published` 才回答这次更新是否可见。

### 3.2 只改第 0 层 MLP

选择「比较 MLP」。真实 CPU 候选首步计算 3 行，选中第 2 行，`selected_returns` 报告 `torch.mlp.up_first@1` 返回一次，`rows=3`。同一站点的三段原文如下。

```mlir
// ir/0/00-model.mlir
    %6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
// ir/0/04-plan.mlir
    %2 = call @event(%1) {rsi.bind = "decoder.layers[0].mlp", rsi.effect = "produce.updates", rsi.impl = "torch.mlp.up_first@1", rsi.operator = "qwen35.packed.mlp@1", rsi.site = "dispatch", rsi.symbol = "mlp"} : (index) -> index
// ir/0/05-bound.mlir
    %6 = call @mlp_selected(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
```

默认计划也使用 `@mlp_selected`。只有检查其声明、实现摘要和独立返回，才能分辨两个计划。「跨计划 · 绑定」高亮声明所在行。默认的 4 个观测步骤各有 24 次 `torch.mlp`。候选的 4 个观测步骤各有 23 次 `torch.mlp` 和 1 次 `torch.mlp.up_first@1`。候选另有 `#03` 在私有暂存后失败，记录了选择站点的实际返回，没有该步独立计数。`#04` 从版本 3、长度 5 继续到长度 6。

[Registry 和绑定器](../examples/qwen35/packed_binding.py) 保持原来各层的调用，候选只允许 1 至 4 行。`torch.mlp.up_first@1` 调整独立投影的先后顺序。不能从 IR 行数或调用数得出延迟收益。

## 4. 一次计算如何分成两种可见结果

[混合批例程](../examples/qwen35/lowering_demo.py) 输入 A 的 `(1,2,3)` 和 B 的 `(4,)`。`execution.json[0]` 的相关字段为

```json
{
  "frame": {"positions": [0,1,2,0], "segments": [0,3,4], "readouts": [2,3]},
  "host_returns": ["pack","acquire","invoke","stage","finish"],
  "calls": 1, "replays": 0, "abort": false, "published": {"A": 3}
}
```

`segments[i:i+2]` 给出视图的批内半开区间。A 使用 `[0,3)`，B 使用 `[3,4)`。两者都从历史 0 开始。第 3 行属于 B，其 KV 位置为 0。`readouts` 用批内行号，顺序和重复有意义，不做排序去重。

本例每个视图有 24 个私有组，每组写回两个槽。检查器按 `views` 的顺序检查 `private_returns`。B 对应返回序列的后 24 项。决策回调调用 `db.cancel(b)` 并返回 `None`，`finish` 只发布 A。切到 `#01`，C 从命中的 3 行前缀出发，最终长度为 4。两个正常读出预测均为 17。

通用导入只报告某视图已发布或未发布。未发布的原因可能是主动丢弃、取消、试探或整个步骤失败。只有经过核对的固定例程才展示“取消 B”。`abort=true` 时整步不得发布。`quarantined=true` 时本归档不得继续复用该计划。`quarantined=false` 单独不能证明排空已完成。

## 5. 图文位置和设备窗口

### 5.1 历史长度与旋转坐标

第 34 行的本地分支仍需 `[32,64)` 的视觉特征和 `(2,6,2)`，不能按图文提示已结束来交接。这个断点由 [verify_chunks.py](../examples/qwen35/verify_chunks.py) 验证，未混入目标端的七条记录。完整提示的切分为 `1+9+24+24+9+4=71`。已安装快照的 `length=71`，`next=15`，`epoch=2`，`version=3`。在目标端 `frame.positions=[71]` 决定 K/V 索引，`frame.axes=[[15,15,15]]` 决定多轴旋转。一次单行发布后分别变为 72 和 16。此处的差值 56 只属于这个输入。

通用归档提供帧中的轴值。导入器检查单行三轴的形状与连续性，无法从 `positions` 推出首次旋转坐标。完整图文采集还核对源端终点、移交回执 `transfer.restored`、目标的 `steps` 和 `continuation`。未发布时两个起点都保持原值。文本位置直接跟随各段的已提交长度。

### 5.2 三次正式回放与两次独立采集

[目标进程](../examples/qwen35/verify_media_transfer.py) 在正式循环的 `i=1` 开始采集，在 `i=2` 结束。它在循环前运行两次守卫探针。因此按整个 `execution.json` 编号，采集覆盖 `#03`、`#04`。只凭两个值恰好等于 7，不能判断它们属于哪两步。

| 步骤 | KV 起点 / 旋转轴值 | 结果与运行记录 | 独立 `cudaGraphLaunch` |
|---|---|---|---|
| `#00` | 71 / 15 | `not-captured`，捕获代次不符，eager 1 次，提交 0 段，丢弃 | 未知 |
| `#01` | 71 / 15 | `address-changed`，地址变化，eager 1 次，提交 0 段，丢弃 | 未知 |
| `#02` | 71 / 15 | 7 段，`record`、`wait` 均返回，发布到 72 | 未知 |
| `#03` | 72 / 16 | 7 段，等待完成，发布到 73 | 7 次 |
| `#04` | 73 / 17 | 7 段，等待完成，发布到 74 | 7 次 |
| `#05` | 74 / 18 | 首段后注错，提交 1 段，无正常等待，未发布 | 未知 |
| `#06` | 74 / 18 | 显式恢复，eager 1 次，发布到 75 | 未知 |

`06-graph.mlir` 声明 `update`、7 个 `segment` 和 6 个交替的 `context`，末尾为 `record`、`wait`。正常步骤的 `model_returns` 是空数组，Graph 路径没有逐个进入 Python 模型操作表。页面在逐算子处显示未知，另列 24 个宿主私有组返回。失败步的证据摘录为

```json
{
  "backend": "cuda-graph", "calls": 1, "guard": "graph", "generation": 1,
  "host_returns": ["pack","acquire"], "private_returns": [],
  "submit_returns": ["update","segment.0"], "replays": 1,
  "waited": false, "abort": true, "quarantined": false, "published": {}
}
```

[Launch.segment](../examples/qwen35/cuda_plan.py) 在图调用返回后递增提交数。首段已经提交，`CudaPlan.step` 使捕获失效，禁止自动改走第二次模型调用。原例程在 `fail_and_recover` 检查写者、页数、完成栅栏与旧快照，释放后显式再调用。独立设备采集没有覆盖这一清理过程。CPU 对应注错发生在私有暂存之后，不能用它替代设备上的首段注错。

窗口的每次发射关联图内活动数均为 `[316,321,321,321,321,321,35]`。每窗 1,956 次活动，合计 3,912 次，两个窗口共 1,956 个不同图节点。`observed.json` 来自原采集的 SQLite 查询，按进程与 correlation ID 匹配，另用 NVTX 同线程范围检查调用归属。本次离线核对的是保留下来的聚合与两份 CSV，未重新查询原始 SQLite。无逐层 kernel 归因。不能把三次成功步的 21 段、一次中止的 1 段和独立窗口的 14 次发射相加。

## 6. 导入边界和拒绝条件

### 6.1 数据流

1. [debug_archive.load](../examples/qwen35/debug_archive.py) 只读取固定文件名，按阶段和可选 Graph 的存在关系检查清单。每个 MLIR 或 CSV 上限 1 MiB，每份 JSON 上限 8 MiB。一个页面最多 8 份计划，每份最多 512 条执行记录。这是离线工具的资源限制。拒绝重复键、非有限数、超出浏览器精确整数范围的值、非法 UTF-8、非普通文件及归档内的文件链接。
2. 当前支持 [Qwen3.5 packed](../examples/qwen35/model_ir.py) 的 0.8B 与固定 tiny 形状、普通文本和已交接的单行图文 Decode。用仓库中的形状定义重建语义模型和状态。校验标准页布局或其特化文本后，只给存储规则解释器传入本地生成的模板。自定义存储规则即使在运行时可解释，本版查看器也拒绝导入。
3. [check_lowering.verify](../examples/qwen35/check_lowering.py) 在同一份内存快照上校验阶段顺序及摘要、MLIR、绑定前后差异、字段、状态链和返回。设定受信任的 `RSI_OPT` 可执行文件后，额外在注册验证前后运行 `canonicalize,cse`。`bind_plan`、`Recipe` 和 `Registry` 核对计划、提交链与适配器行域。不实例化模型执行器，不调用归档内的入口。
4. `check_history` 按同一请求实例的连续日志检查长度、版本、轴值与完成条件。初始长度和版本可以非零。相邻记录之间允许穿插其他请求，同一实例若有漏步需拆成两个连续区间单独导入。`epoch` 增加可开始新实例。中止的捕获代次不得再次发射。`media_trace` 在图文完整采集上另查协议和终点，`windows` 只核对已定位的两个窗口。
5. `project` 只带入浏览需要的字段、完整阶段文本和来源。自有归档请求按首次出现映射到 `Q1`、`Q2` 等。示例保留例程中的 `A/B/C/R`。`example.json.gz` 是确定性 JSON 的压缩副本，原文 SHA-256 为 `4f76d7f31b67e2d23e83e65ded1dd3def780fb26c6c1d9a03f582f1d3bf3d07e`。标准库模式先核对内置摘要，读取已经审阅的投影，不会再次运行原始验证器。用 `python3 -c 'import gzip,json; print(json.load(gzip.open("examples/ir-debug/example.json.gz"))[3]["profile"])'` 可直接审阅第 4 份的独立汇总。
6. [ir_debug.render](../examples/qwen35/ir_debug.py) 以应用内 JSON 写入，转义 `<`、`>`、`&` 与非 ASCII 字符，DOM 只插入文本节点。CSP 只允许生成时摘要吻合的脚本与样式，禁用网络连接、外部资源、表单和基地址。页面不使用 `eval`、第三方脚本、外部字体或遥测。源码由固定符号表和本地 AST 提取，标签指向**生成器所在版本**，用于查职责。历史设备程序可能来自较早提交。

原始导入要求信任本地工具、Python 环境、MLIR 解析器与可选验证器。归档没有指定这些可执行文件的权力。摘要能检查关联和损坏，无法证明一整套一致伪造的记录真实发生。页面没有提供数字签名验证或任意原生解析器的沙箱。外来 HTML 不属于输入格式。生成自有归档的页面可能包含业务名称、IR 中的常量、注释和位置，应在本地检查后再分享。

### 6.2 失败矩阵

| 输入或矛盾 | 处理 |
|---|---|
| 没有 `execution.json` | 仅展示计划与 IR，调用、等待、发布和设备观测为未知 |
| 存在空的或损坏的执行文件，版本未知，缺少必需阶段 | 拒绝，不能静默降级为计划 |
| 两次改动恰好保持相同类型，重算了摘要 | 从结果、操作数、角色和票据重新核对。交换同型的 K/V 或跳过写入会被拒绝 |
| CPU 自称 Graph、eager 携带等待、只有部分提交却发布、未等待先写入 | 拒绝该报告。完整成功记录要求完整宿主和私有链 |
| 同一代请求取消后凭空增长，或者重放旧版本与轴值 | 拒绝，按日志顺序定位断点。缺失区间不能用静态计划补齐 |
| 只导入设备的 `lowering/` | 保留提交次数，独立设备观测未知 |
| 指定 `--media-trace` 却缺少聚合、CSV 或交接记录，或记录冲突 | 拒绝，不能将不匹配的报告标作硬件已观测 |
| 归档内容含 `</script>`、事件属性或脚本文件名 | 合法文本只按文字显示，额外脚本不会被加载，请求标识先替换 |

## 7. 复现与核对

### 7.1 无权重 CPU 与注册验证

第一节即可查看四份历史示例。要重新运行真实执行器的无权重双计划，按[上手指南](../examples/ir-debug/README.md#带入自己的归档)的命令执行。Python 3.12 的脚本元数据固定 PyTorch 2.11.0、IREE 编译器和运行时 3.15.0，另需 ml-dtypes 与 NumPy。缓存齐备时可用 `UV_OFFLINE=1`。

准备 LLVM/MLIR、CMake、Ninja，参见[独立构建](../examples/mlir/README.md#构建独立的-rsi-opt)。沿用第一节的 `out`，`MLIR_DIR` 指向 MLIR CMake 配置目录，`MLIR_OPT` 为同版 `mlir-opt`。本次使用 LLVM 21.1.8。

```bash
set -eu
cmake -S compiler -B "$out/native" -G Ninja -DMLIR_DIR="$MLIR_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/native" -j2
ctest --test-dir "$out/native" --output-on-failure
export RSI_OPT="$out/native/rsi-opt"
python3 compiler/test_dialect.py "$RSI_OPT" > "$out/diagnostics.txt"
for module in "$out"/ir/*/*.mlir; do
  "$RSI_OPT" "$module" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
bash examples/check.sh cpu
```

[专项测试](../examples/qwen35/test_ir_debug.py) 使用实际执行的 tiny 计划和历史投影，还构造只用于验证算术的汇总反例。可以不依赖浏览器运行。要复核交互，先打开标准库生成的页面，再用浏览器测试工具在该标签页执行仓库中审阅过的 [test-viewer.js](../examples/ir-debug/test-viewer.js)。该测试按页面数据逐站点及逐视图比对，返回 `sites=405`、`requests=19` 和 18 组 `receipts`，期间不加载外部资源。另用真实点击和按键检查模态框、焦点恢复、切换请求与窗口缩放。

### 7.2 已有真实权重和历史设备证据

`MODEL` 使用 [Qwen3.5-0.8B 的固定快照](../examples/qwen35/README.md#复现) `2fc06364715b967f1860aea9cf38778875588b17`，`PROCESSOR` 对应同版预处理文件。沿用第一节的 `out`。独立图文采集只在已有文件的情况下导入。

```bash
set -eu
export HF_HUB_OFFLINE=1
py=(uv run --no-project --python 3.12)
"${py[@]}" examples/qwen35/verify_lowering.py "$MODEL" --device cpu --output "$out/text"
"${py[@]}" examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
  --device cpu --output "$out/bridge" --lowering "$out/image"
"${py[@]}" examples/qwen35/ir_debug.py --archive "$out/text/candidate" \
  --archive "$out/text/baseline" --archive "$out/image" --output "$out/cpu.html"
if test -n "${TRACE:-}"; then
  "${py[@]}" examples/qwen35/ir_debug.py --media-trace "$TRACE" --output "$out/trace.html"
fi
```

`TRACE` 应包含 `lowering/`、`probe/bridge.json`、`observed.json`、`stats_cuda_api_sum.csv` 和 `stats_nvtx_pushpop_sum.csv`。它来自 [RFC 0032 的图文采集](lowering-pipeline.md#7-可复现实验)。用户只打开随附示例时不需要这些原始文件。维护者有相同的三份历史输入并启用注册验证时，可从 `ir_debug.example_bytes(mixed, text, trace)` 重建未压缩 JSON，并和 `EXAMPLE` 固定的摘要比对。此接口不自动更新内置数据。

## 8. 结果和未覆盖范围

| 范围 | 结果 |
|---|---|
| 无权重检查 | 干净导出的 35 组 Python 单测共 334 项，其中包含 13 项离线调试专项。5 组 BF16 参考对照、CTest 1/1、123 项预期拒绝通过。新增 `--ir-dir` 后另行重跑专项并核对导出字节 |
| 原始文件与页面 | 从 #39 的归档重新提取公共示例，摘要相同。34 份阶段 MLIR 均通过注册验证与往返检查。两份 tiny 计划共 21 个文件逐字节重放一致 |
| 浏览器 | 本地 `file://` 打开。320、390、768、820、1024、1360 CSS 像素宽度各查 405 个站点、18 条记录和 19 个视图。另与原始 `execution.json` 及 `observed.json` 比对整批行数、读出和逐步发射。无页面级横向溢出。实际点击、方向键、Tab、Enter、Esc、缩放、只读计划、恶意标签均复验。网络记录仅含本地文件 |
| 错误证据 | 专项覆盖重复键、数值类型、错误版本、同型错接、越权发布、错误回放及独立窗口计数。在历史 H20 图文副本上另改动 34 组记录，全部拒绝 |
| 真实文本 CPU | 两个计划的四个成功终点为 3、4、5、6，输出 `3710 → 369 → 279 → 1379`。选中 logits 和全部 48 个状态槽按同切分逐元素核对。22 份产物与 #39 相同 |
| 真实图文 CPU | 11 份阶段与执行文件、7 份交接文件与 #39 相同。两个进程分别使用新旧代码交换 Prefill 和 Decode，两个方向各 7 份相同。交接后 `2438 → 13 → 561 → 1822`，显式恢复得到 `1829`。同端同切分逐槽对照。跨切分的提示末行 logits 最大绝对差 `0.140625`，后两步各 `0.171875` |
| 关联回归 | CPU 的 10 项真实模型回归共 66 份产物与 #39 相同，涵盖文本多轮、双流路径、Multi-LoRA、历史、试算恢复、组合、模型族、图文切分、交接与图片。Pythia-14m 与独立视觉记忆的回归不代表查看器支持导入这些模型 |
| 历史硬件 | 只读复核 [`6b3b258`](https://github.com/jiweibo/RSInfra/commit/6b3b258c65238debff736a95c43febfd40c043f5) 的 H20 图文记录。未运行新 GPU 任务，未使用待核实的独立文本作业。没有跨机、多 GPU、全模型原生编译或性能结论 |

## 9. 取舍、版本与迁移

- **静态图与交互页面**。静态图适合解释依赖关系。取消、部分返回、复用前缀和采集缺口都需要切换动态步骤，本版将已验证数据一次性放进本地页面。没有在线服务、持续采集或长时间线分片。
- **完整源码与符号定位**。阅读入口使用固定符号及生成时的本地行号，便于离线查找。函数源码的存在只说明静态职责。查看绑定时仍需核对 `artifact` 和执行证据，历史脚本可按提交链接查阅。
- **文本差异与语义差异**。差异面板按完整行和重复次数着色，移动行不着色。定位依赖验证后的站点与来源。默认跨计划只比较三份语义输入摘要一致的对象。相同的模型 IR 不能证明请求、权重内容、调用环境或数值相等。
- **版本迁移**。旧 `lowering@1` 的生产者、MLIR ABI、状态和交接格式不变。没有增加通用 Debug IR。压缩示例是与本版前端配套的投影，不能当作新的运行时协议。未来增加模型族、异步回执或带步骤标识的设备采集，应先在生产者声明版本和关联键，再增加明确的读侧适配、反例和脱敏固定样本。对未知版本、未获支持的模型形状、图文 LoRA 或任意无窗口映射的 profiler 输出均不推测执行路径。
