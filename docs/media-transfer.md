# RFC 0028 · 图文请求从视觉缓存到另一进程的 Decode

[总问题 #31](https://github.com/jiweibo/RSInfra/issues/31) · [融合](media-fusion.md) · [分块](media-chunks.md) · [交接 MLIR](../examples/mlir/media-transfer.mlir) · [无需权重的例子](../examples/qwen35/media_transfer_demo.py) · [双进程验证](../examples/qwen35/verify_media_transfer.py)

## 1. 收到 2438，要写第几行

一条真实 Qwen3.5-0.8B 输入由 `A`、一幅红底图片、`The main color is` 组成。处理器生成 256 个 patch，投影得到 64 行视觉特征。文本和控制标记占 7 行。Prefill 末行预测 `2438`（` red`），但尚未把它作为输入执行。下表列出 Decode 进程在第一次调用前必须确认的三个值。全文行号、页表下标从 0 开始，区间左闭右开。

| 交接时的值 | 下一步如何使用 | 混用的后果 |
|---|---|---|
| 已提交长度 **71** | 读取 KV `[0,71)`，把输入 `2438` 的新 K/V 追加在行 71，上下文长 72 | 用 15 会覆盖历史并丢掉大部分上下文 |
| 下一组三轴 **(15,15,15)** | 给新输入计算 M-RoPE。`7 + max(16,16)/2 = 15` | 用 71 虽能通过形状检查，但旋转相位不再与已写入的 K 相容 |
| 待消费的首项 **2438** | 源端按最后一行 logits 做一次 greedy。目标端安装后领取一次并作为第一步输入 | 源端多算一次或目标端重复领取，都会使输出与状态错位 |

**跨进程传逻辑值，写权单独移交，图在目标进程本地准备。** 视觉特征命中、语言前缀命中、写入许可和图可重放是四种不同的判断。拿到任何一种都不能替代其余三种。以下例子只有一个 Prefill 宿主和一个独立 `spawn` 的 Decode 宿主，使用同一台机器、同一种设备和同一份固定权重。没有跨机、跨精度或多卡性能结论。

### 1.1 顺着一条执行记录读

```mermaid
flowchart TB
  A[一次组编码] --> B[A 命中投影 从 0 开始]
  B --> C[已提交 34 行]
  C --> D[A 本地续跑作为对照]
  C --> E[B 从精确检查点分支]
  E --> F[B 完成 71 行并驱逐投影]
  F --> G[冻结并发送 48 槽]
  G --> H[目标私有恢复和回读]
  H --> I[源让权 目标安装]
  I --> J[领取 2438]
  J --> K[本地计划续跑]
  D --> L[逐步对照 HF]
  K --> L
```

`A` 和 `B` 是不同的序列名。只有 `B` 跨进程迁移。`A` 留在本地，使用自己的状态对照 `B` 的续跑结果。先让同图的冷请求执行并关闭，留下投影。随后 `A` 在 **0 个新增 patch、0 个新增特征字节** 的额度下从第 0 行计算。检查点不依赖自动最长前缀搜索，只有源端 Store 签发的票据能打开 `B`。

| 已提交的区间 | 本段读投影 | 下一行三轴 | 谁实际计算 |
|---|---|---|---|
| `[0,1)` | 空 | `(1,1,1)` | `A` 首次输入 token 32，无历史 |
| `[1,10)` | `[0,8)` | `(2,3,2)` | `A` 读开始标记和一整行合并网格 |
| `[10,34)` | `[8,32)` | `(2,6,2)` | `A` 在这里保存检查点 |
| `[34,58)` | `[32,56)` | `(2,9,2)` | `A` 和恢复后的 `B` 各一次 |
| `[58,67)` | `[56,64)` | `(11,11,11)` | 两条分支各读最后一行网格和结束标记 |
| `[67,71)` | 空 | `(15,15,15)` | 两条分支分别读出 `2438` |

在 34 行处虽然已经消费了一半投影，仍持有完整 `[64,1024]` BF16 分配，`131072` 字节。检查点覆盖已提交的 48 槽、完整有序输入、已走的切点、未来读出、未消费区间和三轴。`B` 恢复后使用同一份投影，不再需要原始 patch。读完视觉区间、释放检查点和最后的引用后，驱逐投影，再交接。交接只接受已完成的提示，不支持把第 34 行处的本地票据直接跨进程发送。

这里每段最后一行都请求读出，以便检查中间结果。`B` 的 `cuts = (1,9,24,24,9,4)`，读出历史为 `((0,),(9,),(33,),(57,),(66,),(70,))`。它继承前三段，但只在自己名下提交后三段，故交接前是 `epoch=1, version=3`。**版本号只计当前序列提交的次数。**

### 1.2 每一层承诺什么

| 边界与阅读入口 | IR 中能直接看到的约束 | 谁在运行时检查、执行 |
|---|---|---|
| [Model](../examples/qwen35/model_ir.py) 与 [视觉入口](../examples/qwen35/vision.py) | `@encode` 的有序组、网格与投影，`qwen35.image_extend@1` 中 `@inject`、`@mrope`、每层显式状态输入输出。位置、轴和读出是不同的 SSA 值 | [ImageModel](../examples/qwen35/image_model.py) 验证实际图像占位、来源、网格和词表，生成 Frame。Torch 叶算子执行张量运算，不在图中调用 Transformers |
| [Operator 与 Implementation](../examples/qwen35/packed_binding.py) | `@segment_mlp` 读原始 `segments`。只在计划副本将第 0 层站点绑定为 `@mlp_selected`，声明行域 `[1]` | 注册表检查原声明、目标、实现和摘要，捕获遍历该副本。其他调用点保持原接线。这里没有换精度、LoRA 或运行中更新权重 |
| [可变换的整数规则](../examples/mlir/media.mlir) 与 [预算](../examples/mlir/media-schedule.mlir) | `@extent` 区分行、轴、记忆和字节，`@boundary`、`@window` 约束分段，`@resume` 计算续接需求 | [Budget](../examples/qwen35/media_budget.py) 与 [ImageRoute](../examples/qwen35/media_transfer.py) 在有界非负域解释规则并独立复核结果。导入、内联、规范化及 CSE 不改变相同输入的结果 |
| [State](../examples/qwen35/state_ir.py) 与 [存储](../examples/qwen35/paged.py) | 24 组 `append` 或 `replace`，`@scatter`、`@gather` 分别写入和回读单个 K/V 行 | Prefill 是连续快照。Decode 是私有页表和固定槽。宿主验证长度、类型、设备、页代次、引用数、完成和别名 |
| [Engine](../examples/qwen35/engine_ir.py) 与 [调度](../examples/qwen35/chunk_schedule.py) | Prefill 的 `@round` 由 `@dispatch` 的宿主实现调用一次 `@step`，后者只有一条 `pack → acquire → invoke → stage → finish` 依赖链。Decode 仍走 `@step` | `Chunks` 预留并结算五项额度。`Batch` 验证读写租约，失败时丢弃私有结果或隔离。采样只认已决定提交的读出 |
| [跨进程放置](../examples/qwen35/transfer.py) | `@handoff` 的五个效果、顺序、归属端和布局。`index` 是本地消息票据 | `Route.move` 实际执行 MLIR 调用链。宿主识别请求、校验消息、转换布局、发放许可、重试确认。没有跨进程 SSA 地址 |
| [Execution Plan](../examples/qwen35/image_plan.py) 与 [CUDA 后端](../examples/qwen35/cuda_plan.py) | `@plan` 绑定站点和时序，`@guard` 判断单行与容量，`@prepare` 和 `@submit` 编排捕获与真实发射 | 端点确认许可和当前视图，计划核对本地分配、形状、捕获代次、完成事件。只有 `@submit` 中的设备调用会发射图，计划描述或 CPU 静态计算不会 |

[注册验证器](../compiler/rsi-opt.cpp) 在变换前后检查资源来源、同类型操作数、交接和图效果链。它不能从 `tensor<?xi64>` 推断哪个实例持有写权，不能替代设备完成事件，更不能证明数值正确。后两项分别要看宿主执行证据和独立参考。仍使用已有 `func`、`arith`、`memref`、RSI 资源契约及原有绑定器，没有引入另一套图描述或表达式解释器。

## 2. 两种融合到底要带走什么

[media-transfer.mlir](../examples/mlir/media-transfer.mlir) 的 `@resume` 有五个 `index` 输入。宿主把 [media.mlir](../examples/mlir/media.mlir) 的 `@extent` 返回值按顺序传入，再附上完整提示之后**已经消费**的语言行数 `d`。这两个函数在不同的 MLIR 模块中，`Layout.measure` 和 `ImageRoute.resume` 在各自的调用边界核对结果。刚采样、待领取或已领取但尚未提交的 token 都不增加 `d`。

```mlir
func.func @resume(%language: index, %advance: index, %memory: index,
                  %feature_bytes: index, %decoded: index) -> (index, index, index)
    attributes {rsi.contract = "media.resume@1"} {
  %zero = arith.constant 0 : index
  %keep = arith.cmpi ne, %memory, %zero : index
  %bytes = arith.select %keep, %feature_bytes, %zero : index
  %causal = arith.addi %language, %decoded : index
  %rotary = arith.addi %advance, %decoded : index
  return %causal, %rotary, %bytes : index, index, index
}
```

三个返回值依次给出下一因果行、下一旋转位置、仍要保留的视觉字节数。`%memory` 表示独立记忆行数。只有它非零时，交接后才需要继续保留 `%feature_bytes`。

该旋转公式只适用于当前配置的完整提示边界。图像内部可能仍在 `(2,6,2)` 这样的非对角坐标，不能用一个标量加偏移。这里只在 Qwen 完整注入后，后续纯文本的三轴重合。独立记忆对照用因果查询位置来选择可见区间，没有 Qwen 的旋转实现。

| 消费者 | `@extent` 返回 `(language,advance,memory_rows,feature_bytes)` | 交接后 `@resume(d=0)` | 续跑必需的视觉值 |
|---|---|---|---|
| 真实 Qwen3.5 按行注入 | `(71,15,0,131072)` | `(71,15,0)` | 已进入语言状态，保留身份与边界，不传投影或像素 |
| 合成单头 FP32 cross-attention | `(7,7,64,1024)` | `(7,7,1024)` | 必须恢复 64 行只读 K/V 和两个请求内可见区间 |

### 2.1 图文请求的语义身份

[Intent](../examples/qwen35/media_transfer.py) 在调度端按原始请求签发，只带不可变描述。测试用 `spawn` 的进程参数把预期输入交给 Decode，随后用 `Pipe.send_bytes` 单独传递历史包。接收端可以在读取快照前计算预期的历史边界。两端都重建初始提示的几何和 `@extent`，检查网格、开始与结束标记、占位长度、图片归属和顺序、内容摘要、处理器、切点是否合法，以及最后有没有完整读出。本例的转移配置固定逐段末行读出。`history_only` 仅供重建描述，不能把无像素、无租约的提示直接当作新的 Prefill 执行。

| 不能省掉的条件 | 本实现如何检查 |
|---|---|
| 有序媒体与文本 | 每份 `Span` 含 `[start,end)`、网格 `grid=(t,h,w)`、规范化 patch 内容摘要和处理器标识。入队时绑定 owner 和 ordinal，历史按顺序与预期的完整 token、span 比较。红底换蓝底保留完全相同的 token，接收端仍拒绝 |
| 模型与有效参数 | 固定 HF 版本，加载时校验清单。两端分别对**实际模型张量**和**实际视觉及投影参数**按声明顺序计算内容摘要，不能只看 Program 字符串。还检查 generation、编码器和语言入口、位置规则、数值策略、设备类型、Torch 版本与无适配器模式 |
| 请求边界 | 端点实例对、协议与布局、序列名、epoch、version、有效长度、分段、读出、下一三轴与剩余区间精确匹配。交接时 `pending=None`、`feature=None`、`remaining=(0,0)`。元数据做规范化字节比较，避免布尔值冒充整数 |
| 实际状态 | 恰好 48 个有名张量，逐槽验证角色、类型、尾部形状、批数、有效长度和有限性。缺一个卷积或递推槽也不能用。恢复后再读回核对内容摘要 |
| 本地所有权 | 只认当前 Store 中同一份活视图、同一代页和已安装许可。相同元数据不能替代活租约。延迟副本不能让已经推进的序列回退 |

冻结时的逻辑包使用 [RFC 0018](transfer.md) 的长度前缀、规范 JSON、safetensors 和完整性摘要。`rsi.wire = "qwen35.image@1"` 与纯文本的 `qwen35.logical@1` 分开。有效输入和历史中保留视觉特殊 token，**下一项**必须是合法文本 token。不能放宽旧文本入口对图像占位的拒绝，也不能用文本协议丢掉三轴。内容校验能发现可信同机端点间的损坏和错接。协议未实现对恶意端点的传输认证。模型加载器必须独占参数，常规变更通过版本和对象身份检测，不支持绕过该前提的外部内存写入。

### 2.2 为什么另一种结构不能只传语言游标

[只读记忆迁移](../examples/qwen35/cross_transfer.py) 复用 [RFC 0026 的 `@cross`](../examples/mlir/cross-attention.mlir)、`@visible` 和 [RFC 0027 的字节准入](../examples/qwen35/media_budget.py)。这是一个**独立合成结构对照**，未加载第二个完整 VLM 检查点。它从两块已投影的 `[32,4]` FP32 记忆开始，每行 `K[2]` 和 `V[2]`。位置 0 到 6 先执行 7 个查询，关闭源端后把规范字节送到另一进程。目的端按预期的生产者、网格、次序、内容和窗口检查后重新签发本地引用，恢复到查询 7，不重用源端引用。

| 查询位置 | 第 0 块 `[1,8)` | 第 1 块 `[6,9)` | 实际效果 |
|---|---|---|---|
| 0 | 隐藏 | 隐藏 | 全遮挡，保留残差 |
| 1–5 | 可见 | 隐藏 | 仅从前 32 行读值 |
| 6 | 可见 | 可见 | 首个同时可见的位置 |
| 7 | 可见 | 可见 | 目标端试算并取消，位置仍为 7。再执行时读取同一份记忆 |
| 8 | 隐藏 | 可见 | 后 32 行仍可见 |
| 9 | 隐藏 | 隐藏 | 结果重新等于输入残差 |

`1023` 字节拒绝恢复，`1024` 字节允许。换窗口、漏记忆、翻转行或错精度都要在读之前失败。每步核对独立标量 softmax、可见位置和实际分配，关闭后回到零。这里没有语言自注意力、48 槽、可训练视觉投影或图捕获。它复用交接的规范字节封装。只读记忆无需转移语言写权。

## 3. 把 48 槽放到另一端，不能顺带复制写权

### 3.1 布局转换有两个不同的计量口径

源端沿用 [ChunkStore](../examples/qwen35/image_chunks.py) 的连续张量。预算按每 16 行折算一个单槽页，71 行是 `12 × ceil(71/16) = 60` 个**单槽额度**，没有分配 60 个物理页。交接 IR 的 `prefill_order = "contiguous"`、`prefill_rows = 0` 明确表示根本没有源页表，不能在这里执行除以 0 的寻址。原有纯文本 `4/kv` 配置仍使用它自己的协议。

目标端使用 [RFC 0009](storage.md) 的实际页池。`decode_rows = 2`、`decode_order = "vk"`，一个物理页号同时寻址 12 个 bank。页池为 `[12,64,2,512]` BF16。71 行需要 **36 个页号**，每个 bank 最后一页只提交第一行。第 `i` 行地址是 `table[i // 2]` 和 `i % 2`，表项必须持有正确的分配代次。在每个全注意力层内部，物理顺序为 V 后 K，而包按逻辑槽名 `layerN.k`、`layerN.v` 指定角色。两端页数不能直接比较。

| 值 | 真实 Qwen 形状及精度 | 数量 | 目标端处理 |
|---|---|---:|---|
| 每层 K 或 V | `[71,2,256]` BF16 | 12 | 向各自 bank 私有散写，按逻辑顺序聚读确认 |
| 卷积历史 | `[1,6144,4]` BF16 | 18 | 以序列为单位替换，不按语言行追加 |
| 递推矩阵 | `[1,16,128,128]` FP32 | 18 | 上一次已提交的完整矩阵，不能由末行 K/V 推回 |

恢复期间目标端的 `db.free` 从 64 降到 28。对外仍没有已安装序列。装好之后的第一步先私有复制半满尾页，再写逻辑行 71，即新页表 `table[35]` 对应的页内偏移 1。逻辑行 72 另开新页。每次都在 `finish` 后才把写结果换成可见状态。旧前缀不在原页上就地修改。逻辑包没有页号、池地址、MLIR 解释器对象、CUDA 事件、图句柄或预测 logits。只有测试使用的反向校验通道另传按逻辑序号排列的观测副本和 logits。

### 3.2 实际执行的五步

[交接入口](../examples/mlir/media-transfer.mlir) 的形状和效果沿用 `state.transfer@1`。`Route` 验证唯一的 SSA 依赖链并把调用解析到源或目的端。`ImageSender` 和 `ImageReceiver` 只扩展模型身份和已提交历史检查，不另造一次重试或发布协议。

| 调用与回执 | 对外可见的变化 | 在这里失败或丢包怎么办 |
|---|---|---|
| 源 `freeze` → 规范快照 | 没有未结束的轮次和排队任务。冻结 `B`，拒绝新写入、直接取消和关闭。记录包摘要与许可承诺，保留全部源槽 | 序列化失败解除冻结。发许可之前可走 `cancel → ABORT`，旧代次失效 |
| 目标 `prepare` → `READY` | 先验身份和历史，再为全部槽分配，复制、散写、同步和回读。只有准备记录，没有公开视图 | 空间不够或数据缺失不能留下半份。复制失败、完成已确认则回收。无法确认完成则保留分配并隔离该 Store。相同包重试返回同一 `READY` |
| 源 `grant` → `GRANT` | 匹配摘要、冻结视图和活绑定，交出唯一写入许可。源端仍保留数据但不可写 | 不得因超时自行撤销或让旧 writer 继续。只重发同一份许可 |
| 目标 `install` → `ACK` | 核对许可、端点、当前分配和实际回读结果。一次发布视图和待领取项，`epoch 1 → 2`，长度和 version 不增加 | 首次 `ACK` 故意丢弃。相同 `GRANT` 返回原 `ACK`。已推进后再来副本，也不能覆盖或重复发布 |
| 源 `retire` | 只在匹配 `ACK` 后释放 `B`，保留已退役名字。测试随后清零这份已释放张量，再检查目标端 | 重复 `ACK` 只重复返回回执。`A` 独立前缀和对照路径仍可继续 |

另有两个容易混淆的动作。其一，目标的 `claim` 只成功一次。未领取时连本地捕获也拒绝。领取并不执行模型，`view.length` 仍是 71。其二，`Decode.step` 在准入、取得写租约和最终决定处都检查本次输入及当前写者。传错首项、用过期视图或在回调中取消，不能让新状态可见。取消后不授权另一个旧 `ACK` 重开请求。丢失确认时只重放许可消息，已经写入的模型步骤执行一次。

这里只证明可信单机双进程、一个宿主串行修改一个 Store、进程存活时的语义。`ABORT` 在目标端留下墓碑，可先于快照到达。进程崩溃、跨机分区、持久去重日志、客户端恰好一次送达和超时后的共识恢复，均不在本例保证内。特别是发出 `GRANT` 却无法联系目标时，源端必须停止写入，保留尚未确认可回收的资源。

## 4. 设备计划在目的端重新绑定

### 4.1 为图文入口绑定独立的因果位置和旋转坐标

原 `graph.prepare@1` 的文本入口最多允许 64 行，示例配置容量为 16。`@guard` 也有 64 行上限。本例第一步的 `end = 71 + 1 = 72`，已超过这两个上限。即使扩大容量，旧文本入口的 `@rope` 直接消费因果行号，也会把 71 当作旋转位置。正确执行需要同时保留 `position=71` 和 `axes=(15,15,15)`。这里使用 [ImagePlan](../examples/qwen35/image_plan.py) 对 [计划模板](../examples/mlir/plan.mlir) 和 [设备模板](../examples/mlir/cuda-plan.mlir) 的私有 MLIR 副本做三处特化，分别约束调用点、容量和捕获时机。

1. `@plan` 第 0 层 MLP 的声明是 `qwen35.packed.segment_mlp@1`，读取原始 `segments`。实际执行的是 `qwen35.image_extend@1` 的绑定副本。`@inject` 读空目标和 `[0,1024]` 特征张量。`@mrope` 保留独立的 `[3,1]` 三轴张量。没有调用 `@encode`，也没有把图像占位当作文本词表输入。
2. 设备 `@prepare` 标出 `rsi.model = "qwen35.image_extend@1"`，使用目的端 `2/vk` 与 128 行容量。同步更新 `@guard` 的容量常量，原模板保持不变。普通文本 Recipe 不能接收这个专用入口。128 只限制当前示例的图容量。模型本身支持更长的上下文，长度 144 的双图样例超过该桶。
3. `@prepare` 在已有目标视图并领取首项后执行。绑定程序、布局和规则可以在收包前准备，但图捕获、分配地址及授权都不来自源端。`allocate → warm → capture → seal` 在本地执行，先用独立 dummy 池预热，捕获前后比较 48 槽。CPU 不能产生 `ready` 的图。

`@submit` 真实调用链是 `update → segment.0 → context.3 → … → context.23 → segment.6 → record → wait`。七个分段之间有六处全注意力。使用私有、固定形状的张量做线性计算和间接页读取，六次 `context` 都只计算本步真实有效的 `[0,length+1)`。不把桶剩余行当上下文，不用一个 128 列 softmax 替换较短的归约。`record/wait` 只覆盖模型结果。之后仍要由 Engine 等待私有状态写入并决定是否提交。因此一次模型调用会交替执行图内分段和图外注意力。

### 4.2 准入与错误边界

| 条件 | 判定时机与检查对象 | 失败后的实际行为 |
|---|---|---|
| 语义和写权 | 先检查已安装、已领取、原端点和新 epoch、当前视图、待消费 token、模型参数、布局及任务身份 | 拒绝，不用 eager 去掩盖语义错误 |
| 形状与位置 | `t=b=r=1`、唯一读出行 0、已有正长度历史、`length+1 ≤ capacity`。校验当前 KV 长度、三轴和空目标张量 | 请求不属于单行配置则拒绝。单行合法但超过图桶且模型及页池仍能容纳，可在发射前走 eager |
| 地址和版本 | 捕获代次、实现摘要、图实例、页池、权重、固定槽、索引、三轴、桥接与输出的对象、地址、精度、形状和步幅 | 捕获不存在、代次不匹配、捕获专用三轴地址改变，选用已验证的 eager 路径。页池本身被换掉没有可证明的状态，直接拒绝 |
| 提交和完成 | 取得独占租约后更新输入，检查每段顺序。完成事件属于本次 launch、序号和计划，等待成功后才允许读取结果 | 第一次发射之后无自动重试。失效图不再可用。确认完成后清理私有页。完成未知则保留引用并阻止后续请求 |
| 最终可见 | 写入与输出都来自同一次 `@step`，再次核对当前视图、预测、绑定代次和完成状态 | 丢弃、取消或抛错不得发布分数和新快照。明确排空并释放后，调用方才能从最后一次提交显式恢复 |

[组合验证](../examples/qwen35/verify_media_transfer.py) 在测试发射前回退时主动丢弃 eager 结果，逐项检查图提交次数为零、eager 调用一次、发布次数为零，旧视图、48 槽和空闲页数都保持不变。另在 GPU 的第一段发射后、第一次 `context` 前注入异常。CPU 用私有写入后抛错的独立反例。两者都检查没有第二次调用或发布。最后从同一个旧视图显式调用一次 eager，独立核对下一步。只验证能够安全结束的故障，没有把 GPU 真正失联当成可恢复的普通异常。

## 5. 单行不一定是 Decode

[第二阶段原始版](https://github.com/jiweibo/RSInfra/pull/33) 曾通过 CPU 同切分对照，但 H20 上第一段就失败。问题在第一行，此时还没有任何视觉特征注入。保留相同的 token 和分段，分别执行 Gated DeltaNet（GDN）的两条累积路径，可以复现下表中的差异。

| H20 对照输入 | HF 选择 | 错误选择 | 错误选择的 logits 最大绝对差 | 变化的状态槽 |
|---|---|---|---:|---:|
| 无历史，图文 A 或纯文本 `32` | 分块 | 递推 | 0.248046875 | 42 |
| 已有 `[32,13]`，再输入 `32` | 递推 | 分块 | 0.12890625 | 35 |

无历史时两边 greedy 都是 `220`，但有 212213 个 logits 元素变化。不能只检查首项，也不能无条件让每个单行都走分块。批帧的 `segments` 给出本次输入区间 `[l,r)`，`past_splits` 给出本请求在历史拼接中的区间 `[a,b)`。两者都是已有的 Model IR 输入，不另加容易过期的 `is_decode` 字段。

```text
recurrent ⇔ (r - l == 1) 且 (b > a)
```

例如三个长度为 1 的输入都为 `32`，历史长度分别为 2、0、3。`past_splits = [0,2,2,5]`，中间一段的起点虽非零，`a = b = 2`，仍要执行分块。`rsi-opt` 保证每个 mixer 读取原来的 `segments` 与 `past_splits`。`Frame` 和租约核对每段值与实际可见长度。[mix](../examples/qwen35/packed_model.py) 取相邻边界，[delta](../examples/qwen35/native.py) 决定运算顺序。旧 [单请求入口](../examples/qwen35/executor.py) 没有 `past_splits`，按已有缓存长度为零单独绑定冷首行。[旧静态 Decode](../examples/qwen35/decode_graph.py) 遇空前缀也先回到这个入口。

**只修 `mix` 还不够。** 旧的 [静态图入口](../examples/qwen35/cuda_plan.py) 用 `[0,0]` 作为未使用的历史占位。只接入分支修正会让带历史的静态路径误走分块，在 `test_real_indirect_reads_and_all_updates` 的第 1 号槽复现失败。联合修订要求捕获时 `0 < view.length < capacity`，在分配和更新阶段使用 `[0, view.length]`。图内只特化“历史非空”这一分支。重放不会重新跑 Python 的分支选择，因此每步仍要复核这个前提。

| 依赖实际长度的步骤 | 每次重放如何得到值 |
|---|---|
| 物理行间接寻址 | 从当前 View 取经代次检查的表，按本次 `view.length` 枚举有效行，向固定地址复制实际行号。其余填充指向合法行，仅作安全的读取占位 |
| 写入位置 | `Frame.positions` 的唯一元素等于当前已提交长度。固定地址的索引每步更新，控制私有 K/V 的写入和更新行的提取 |
| 注意力与掩码边界 | `valid = view.length + 1` 每步重算，六次桥接只使用 `:valid`。单行查询没有未来键，不能用桶容量或捕获时的长度替代 |
| 旋转位置 | 文本直接用 `positions`。图文必须另写 `axes`，从独立 `@resume` 和当前 Cursor 双重核对，首步同时有 71 和 15 |

[真实文本反例](../examples/qwen35/verify_history.py) 使用三条前缀，先试空前缀捕获，随后混排冷、热请求。在同一桶内按 `A,C,B,A,C,A,A` 续跑，读取的历史长度分别是 `3,1,4,4,2,5,6`。既有连续增长，也有地址切换、长度回退和同长度不同历史。每次用独立 Transformers 和单请求 Executor 比较选中 logits、token 和全部 48 个槽。这项验证只针对 GDN 分支和旧文本兼容性。图文提交在第 6.3 节单独采集。

## 6. 证据和反例

### 6.1 谁提供独立参考

[验证程序](../examples/qwen35/verify_media_transfer.py) 从同一份 RGB 输入开始，分别运行本地处理器和 Transformers 的 `Qwen2VLImageProcessorPil`、`Qwen3VLProcessor`。先核对展开 ID、模态类型、网格和 FP32 patch。参考模型独立执行一次完整图文输入，通过 hook 取它自己的 merger 输出、融合 embedding、三轴、cos/sin 和位置差。**同切分参考**只把 HF 自己的 embedding 和位置切成六段，按段传递 HF 自己的 cache，训练权重不做修改。它不从被测端读取投影、游标、token 选择结果或槽来组装参考。

- 冷请求对照 HF 整段。`A` 的六次调用与同切分 HF 逐段核对 `@inject` 的源、目标和覆盖结果，`@mrope` 的输入输出、因果区间、读出 logits、greedy 和 48 槽。`B` 在 34 行处直接对照原参考的检查点，后三段使用已保存的同切分 HF 结果，不把重复核对计作三次新的 HF 推理。
- 恢复后，目标端只用自己的已提交预测选下一次输入。独立参考按自身 greedy 续跑，并用原始图文调用取得的 `rope_deltas` 推导位置。本地 `A` 也用相同的参考输入执行，核对目标端、连续存储和 HF 三方。目标端上行结果按参考序号还原，独立于 PD 的槽名映射。
- 所有真实 Qwen 比较都要求同一设备、同一切分、类型形状一致、有限且 `torch.equal`。检查每个选中读出行的整个词表，不只比较 top-1。只在合成单头 FP32 对照使用 `atol=2e-6, rtol=1e-6`。生成的 JSON 记录检查值与摘要，不含权重、全量状态或客户端资料。

### 6.2 贯穿路径的实际提交

设备内独立运行，PyTorch 2.11.0、Transformers 5.14.1、Torchvision 0.26.0、IREE 3.15.0。CPU 采用 Pillow 12.2.0，H20 环境采用 Pillow 12.3.0、CUDA 13.0。两端均使用 BF16 模型、FP32 递推矩阵和 Transformers 的 PyTorch GDN 路径。下表每一行的状态均现场按逻辑次序对照 48 个槽，所有成功读出与同端参考逐元素相等。

| 步骤 | 消费 token | 输入时 KV 行 / 三轴坐标 | 提交后长度 / 下一旋转位置 | 下一 greedy | CPU 实际路径 | H20 实际路径 |
|---|---:|---|---|---:|---|---|
| 恢复与领取 | 无 | 无 | `71 / 15` | 2438 | 0 次模型调用 | 0 次模型调用 |
| Decode 1 | 2438 | `71 / (15,15,15)` | `72 / 16` | 13 | eager | 7 段图、6 次桥接 |
| Decode 2 | 13 | `72 / (16,16,16)` | `73 / 17` | 561 | eager | 7 段图、6 次桥接 |
| Decode 3 | 561 | `73 / (17,17,17)` | `74 / 18` | 1822 | eager | 7 段图、6 次桥接 |
| 故障试算 | 1822 | `74 / (18,18,18)` | **仍为 `74 / 18`** | 不发布 | 私有写入后抛错 | 实发第一段后抛错 |
| 显式恢复 | 1822 | `74 / (18,18,18)` | `75 / 19` | 1829 | eager | 已释放失效图，eager |

CPU、H20 各自运行时，Prefill 端只编码一次，命中和恢复不再编码，Decode 端的编码器调用数为 0。目标端只安装一次，最后 64 个页号全部归还。48 槽净负载是 `20631552` 字节。包含本次清单和封装后 CPU 包为 `20638059` 字节，H20 包为 `20638066` 字节，不能据此估算网络吞吐。合成记忆对照的 7 行加续接 3 行在两端的最大绝对差均为 `1.1920929e-7`。

**CPU** 对前三步另用同一静态张量计算体检查间接页读取、M-RoPE、logits 和更新，结果与正式 eager 提交一致。正式三步共提交 0 段图。目标端共调用模型 6 次，包括 1 次未捕获时的回退并丢弃、3 次成功、1 次故障和 1 次显式恢复。独立启动两个进程再跑一遍，`bridge.json` 和 6 份 MLIR 逐字节一致。

**H20** 在目标进程本地准备，预热 3 次、捕获 7 段，记录 102 个实际图文调用点，固定 437 个直接张量参数及结果引用。目标端共调用模型 7 次，包括 2 次回退并丢弃、3 次完整重放、1 次首段后故障和 1 次显式恢复。两个回退探针分别请求不匹配的捕获代次（当前代次加一）和换掉三轴缓冲区。两次的图提交和可见发布都为 0。首段后故障只有一次模型调用、一次段发射，后续六段没有提交，先排空再恢复。这里没有测量加速比。

### 6.3 物理提交与单功能反例

在另一次独立的 H20 双进程运行里，只采集图文 Decode 第 2、3 步，即 `72 / 16` 和 `73 / 17`。第一步在采集前执行，故障和显式恢复在采集后执行。Nsight Systems 2026.1.1 的命令、SQL 和严格判定见 [trace_media.sh](../examples/qwen35/trace_media.sh)。复现时先运行第 7.3 节的采集命令，再从脚本产物中读取汇总。

```bash
nsys stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_pushpop_sum \
  --format csv --output "$OUT/readback" "$OUT/timeline/trace.sqlite"
cat "$OUT/timeline/observed.json"
```

| 证据来源 | 此次原始计数 |
|---|---|
| `cuda_api_sum` 中 `cudaGraphLaunch` 的 Num Calls | 14 |
| `nvtx_pushpop_sum` 中 `rsi.image.submit` 的 Instances | 2 |
| SQLite 中每个 NVTX 范围、同线程的提交数 | `[7,7]` |
| 按进程及 correlation ID 匹配的图内 kernel 活动 | 每步 `[316,321,321,321,321,321,35]`，两步共 `3912` |
| `graphNodeId != 0` 的不同节点数 | `1956`，两次的对应分段节点集合相同，且只有一个图提交进程 |

两次独立启动所得的 `bridge.json` 和 6 份 MLIR 逐字节相同。采集只验证下发和实际设备活动，不把图外桥接计算计入图节点，不把它当作所有步骤的计时或第一段故障的独立 trace。

| 反例 | 按什么区分 | 最早阻止错误的地方 |
|---|---|---|
| 同提示换蓝底图片、错切点或伪造轴 | 独立核对媒体内容、位置和历史 | `Intent.validate` 或 `ImageReceiver._history`，没有目标页分配 |
| 仅改变语言或视觉参数的一项实际内容，或者改 generation | 有效参数摘要和当前模型身份 | `prepare` 拒绝。运行中代次变化不能继续用旧计划 |
| 漏掉 `layer0.recurrent`、卷积、K 或 V | 槽名集合和逐槽 schema | 没有完整快照就不能 `READY` |
| `READY` 冒充许可、准备后改物理内容、复用旧页 | 许可、页代次和再次回读 | 不发布。分配不足或回读失败也没有半条序列 |
| 确认丢失、延迟许可、取消前后重试 | 端点与包身份、冻结状态、墓碑和领取记录 | 延迟消息只返回原确认或拒绝。不能二次安装、回退历史或领第二项 |
| 提示未完成或当前序列被取消 | 待消费区间、活视图、epoch 与唯一写租约 | 冻结拒绝或丢弃在途步骤。取消期间静态缓冲区的内容不得公开 |
| 图桶只有 8 行，合法单行请求已在第 8 行 | 图容量不足但模型与页池仍有空间 | 无权重测试中发射前回退，零段提交 |
| 完成结果不可知 | 设备同步及私有写入租约 | CPU 注入故障验证相应页和引用被隔离，不能接着提交。未实际断开设备 |

这些反例分别由[单功能测试](../examples/qwen35/test_media_transfer.py)、[前序交接测试](../examples/qwen35/test_transfer.py)、[设备计划测试](../examples/qwen35/test_cuda_plan.py)和[双进程差分](../examples/qwen35/verify_media_transfer.py)覆盖。CPU 的伪发射只用于反例，不用于证明 GPU 图执行。

### 6.4 修订前后的兼容性

| 阶段 | 实际验证的代码 | 可得出的结论 |
|---|---|---|
| 第二阶段原实现 | [#33](https://github.com/jiweibo/RSInfra/pull/33) 的代码版本 `7638033`，与文档提交 `be46fe1` 的执行文件相同 | CPU 通过。H20 原图文和媒体通过，分块第一行失败，不能视为单卡分块已通过 |
| 单独修正冷首行 | 只改 `native.delta` 和 `packed_model.mix` 的分支条件 | H20 的图文、分块和检查点恢复通过。未修静态计划，占位历史导致旧静态测试失败。联合修订另行验证 |
| 联合修订 | [历史边界与静态 Decode](https://github.com/jiweibo/RSInfra/commit/eb3a40fa5434e653464ba5f524bb59b68e292548) 及本 RFC 的交接、验证程序 | 重新运行下表各项。原图文和文本数值验证与跨进程组合分开执行，不用历史文本图替代图文检查 |

| 联合版检查 | CPU | 单张 H20 |
|---|---|---|
| 原文本、双流、交接组合 | 原 37 份结果与 #33 的 CPU 结果逐字节一致 | 原 37 份结果与上一轮单卡文本基线逐字节一致 |
| 三请求历史与同桶续跑 | 12 次 HF 和单请求对照，额外 7 步静态张量核对，0 段图 | 12 次 HF 和单请求对照，7 步续跑各提交 7 段，合计 49 段。这是文本计划的执行记录，未混入上面的图文采集 |
| 原图文和预计算组 | 17 次 HF 对照、特征复用与续接，原 5 份图文和 3 份媒体结果不变 | 同样 17 次与后续检查通过，原 5 份与 3 份结果不变 |
| [单图与双图分块](../examples/qwen35/verify_chunks.py) | 22 次同切分 HF、12 步恢复、2 次中途取消。3 份结果与 #33 的 CPU 结果相同 | 同样 22 次、12 步及 2 次取消。图文、媒体和分块共 11 份与单独修正冷首行的 H20 结果逐字节一致 |
| [图文组合](../examples/qwen35/verify_media_transfer.py) | 两次独立双进程执行，均无图提交 | 普通与独立采集各执行一次，实际发射见 6.2 和 6.3 |

以下比较只描述**同一设备上切分方式改变**造成的 logits 最大绝对差。两条路径都已先按自己的切分独立核对 HF。两列续接结果的输入来自同端整段执行的 greedy。同切分对照仍要求逐元素相等。

| 请求、设备 | Prefill 末行 | 续接 1 | 续接 2 | 三步变化的槽数 |
|---|---:|---:|---:|---|
| A，CPU | 0.140625 | 0.171875 | 0.171875 | 46、46、46 |
| A，H20 | 0.15625 | 0.1875 | 0.21875 | 47、46、46 |
| M，CPU | 0.234375 | 0.46875 | 0.4375 | 46、46、46 |
| M，H20 | 0.21875 | 0.3828125 | 0.40625 | 46、46、46 |

单图 A 的下一因果行与旋转位置为 `71 / 15`，双图 M 为 `144 / 25`。本轮设备图只验 A，M 仅验分块和恢复。干净导出的 CPU 回归另外通过 266 项 Python 测试、5 组 BF16 参考及 CTest 1/1。注册验证器套件包含 77 个按预期诊断拒绝的变体。

## 7. 复现和检查顺序

从仓库根目录执行。每次使用空的新目录。Python 3.12，`uv` 脚本声明运行依赖。固定模型为 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。按 [RFC 0025 的命令](image-language.md#6-可复制的命令) 准备 `MODEL` 和 `PROCESSOR`。处理器文件的 SHA-256 为 `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516`。图片由脚本现场绘制。接收端也会校验完整快照并加载视觉参数核对身份，零次编码**不等于**零视觉权重驻留。

### 7.1 不需要下载模型

先运行缩小例子。这个入口在一个进程里建两个本地所有者，两端走真实的逻辑序列化与物理页读写。模型使用固定种子的缩小权重，24 层、48 槽，输入只有 4 行视觉投影。`restored = [8,6,0]` 分别是因果行、旋转位置、仍需的视觉字节，`tokens = [214155,3719]`，`encodes = [1,0]`，`submitted = 0`。它不证明跨进程或 CUDA。

```bash
OUT=$(mktemp -d)
uv run --no-project --python 3.12 examples/qwen35/media_transfer_demo.py --output "$OUT/small.json"
```

完整检查按 [MLIR 工具说明](../examples/mlir/README.md) 准备 LLVM/MLIR 21.1.8、CMake 和 Ninja。`MLIR_OPT` 须能执行内联、规范化和 CSE，`RSI_OPT` 用于注册契约检查。缺少工具会跳过相应的 Python 检查，不能当作全部通过。

```bash
cmake -S compiler -B build/native -G Ninja \
  -DMLIR_DIR="$PWD/build/llvm/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
export MLIR_OPT="$PWD/build/llvm/bin/mlir-opt" RSI_OPT="$PWD/build/native/rsi-opt"
ctest --test-dir build/native --output-on-failure
"$MLIR_OPT" examples/mlir/media-transfer.mlir --inline --canonicalize --cse -o "$OUT/rules.mlir"
"$RSI_OPT" "$OUT/rules.mlir" --rsi-verify-program -o /dev/null
uv run --no-project --python 3.12 examples/qwen35/test_media_transfer.py -v
uv run --no-project --python 3.12 examples/qwen35/test_cuda_plan.py \
  StaticTests.test_real_indirect_reads_and_all_updates -v
bash examples/check.sh cpu
```

### 7.2 同机两个进程和独立 Transformers 参考

`--replay` 要求第一次的全部文件与重新启动两个进程得到的结果逐字节相等。两次都从加载模型开始独立计算。测试目录不能混入日志或其他文件。顺序运行以限制峰值内存。

```bash
export HF_HUB_OFFLINE=1
uv run --no-project --python 3.12 examples/qwen35/verify_media_transfer.py "$MODEL" \
  --processor "$PROCESSOR" --device cpu --output "$OUT/bridge"
uv run --no-project --python 3.12 examples/qwen35/verify_media_transfer.py "$MODEL" \
  --processor "$PROCESSOR" --device cpu --output "$OUT/replay" --replay "$OUT/bridge"
for f in "$OUT/bridge/"*.mlir; do
  "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
uv run --no-project --python 3.12 examples/qwen35/verify_history.py "$MODEL" \
  --device cpu --output "$OUT/history"
uv run --no-project --python 3.12 examples/qwen35/verify_image.py "$MODEL" \
  --processor "$PROCESSOR" --device cpu --output "$OUT/image" --media "$OUT/media"
uv run --no-project --python 3.12 examples/qwen35/verify_chunks.py "$MODEL" \
  --processor "$PROCESSOR" --device cpu --output "$OUT/chunks"
for name in matrix streams revision; do
  uv run --no-project --python 3.12 "examples/qwen35/verify_${name}.py" "$MODEL" \
    --device cpu --output "$OUT/$name"
done
```

| 问题 | 读哪个文件、看哪些值 |
|---|---|
| 哪一步真的命中特征，哪一步用了前缀 | `bridge.json → source.rounds` 的 `grants`、`patches`、`frame`。先是 `cold`，再是 `hit` 从 0 开始，`B` 的第一段从 34 开始 |
| 为什么首项还没进入历史 | `transfer.restored` 的 `token`、`length`、`next`、`cuts`，对照 `target.steps[0].input`、`frame.positions` 和 `frame.axes` |
| 哪些调用被拒绝或回退 | `target.errors`、`guards`、`failure`、`installs`、`free`、`encodes`。`continuation` 最后一项是显式恢复后的输出 |
| 计划实际绑定了谁 | `handoff.mlir`、`storage.mlir`、`step.mlir`、`decode.mlir`、`plan.mlir`、`graph.mlir`。检查 `@mlp_selected` 的行域和实际段边界、`@mrope` 的操作数、`@prepare` 的 `rsi.model`、容量与目标布局 |
| 两块只读记忆是否续上 | `cross_source`、`target.cross` 的 `first`、`visible`、`bytes` 和 `max_abs`，末行必须回到输入残差 |
| 文本是否还按各自历史执行 | `history/history.json` 第三次派发的 `past` 是 `[0,2,2,5]`。其后七次单行使用同一桶，不同前缀的累计历史不同 |

### 7.3 单卡与独立物理提交核验

需要已经分配的一张兼容 GPU 和准备好的 Python 环境。沿用 [CUDA 依赖](../examples/qwen35/requirements.txt) 并补齐对应版本的 Torchvision、Pillow，以及 Nsight Systems。只向两个进程暴露这一张卡。与 CPU 一样，先做普通差分，再另起进程采集时间线，不将采集开销当作推理时间。

```bash
python examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
  --device cuda --output "$OUT/device"
bash examples/qwen35/trace_media.sh "$MODEL" "$PROCESSOR" "$OUT/timeline"
diff -qr "$OUT/device" "$OUT/timeline/probe"
python examples/qwen35/verify_image.py "$MODEL" --processor "$PROCESSOR" \
  --device cuda --output "$OUT/device-image" --media "$OUT/device-media"
python examples/qwen35/verify_chunks.py "$MODEL" --processor "$PROCESSOR" \
  --device cuda --output "$OUT/device-chunks"
for name in history matrix streams revision; do
  python "examples/qwen35/verify_${name}.py" "$MODEL" --device cuda --output "$OUT/device-$name"
done
```

[trace_media.sh](../examples/qwen35/trace_media.sh) 使用 `cudaProfilerApi` 限定采集区间，跟踪进程树和图节点，禁用系统采样。先通过 `nsys stats` 看 CUDA API、GPU kernel 和 NVTX 汇总，再用导出的 SQLite 按进程、线程和 correlation ID 核实 `rsi.image.submit` 范围内的提交和节点。`observed.json` 仅用于采集汇总。CPU 静态输出、历史文本图、仅有 Python 计数或 `@plan` 事件轨迹都不能代替这项验证。

## 8. 明确不覆盖的部分

- 这里提供同步参考实现，适用于验证契约。两端都加载检查点，协议复制全量状态并同步回读，检测和测试还会额外搬运状态。没有建立吞吐、延迟、显存收益或零拷贝结论。
- 支持完整静态图文提示完成后的普通单 token 续跑。没有跨进程移交图像内部检查点、动态图片追加、多行图捕获、图文 LoRA、图文推测、多卡、跨机故障恢复或不可信网络认证。图特化上限与页池上限分别检查，未实现统一的设备内存规划。
- 仅在当前同构设备、精度、数值策略和明确切分下验证状态兼容。CPU 和 H20 分别对照各自的 HF，不要求两端相互逐元素相等。视频、音频仍只有前序描述和拒绝规则。独立记忆只证明一个合成 cross-attention 结构的恢复要求，不证明第二个完整模型已适配。
