# RFC 0030 · Resource 与 Effect

[RSInfra IR Specification 第二章](ir-specification.md) · [第一章模型入口](model-input.md) · [#35](https://github.com/jiweibo/RSInfra/issues/35) · [可执行 MLIR](../examples/mlir/resources.mlir) · [无权重示例](../examples/qwen35/resource_demo.py)

## 1. 谁能覆盖这 3 行，谁还在用那 32 行

A 已提交 3 行 KV，页长为 4，页的引用计数恰好为 1。现在要追加第 4 行。此时若原地写入，后续取消或发生设备错误就可能损坏仍可见的前缀。即使没有分支，**写者也必须另取私有页**，保留 3 行、追加 1 行，完成后由 Store 切换页表。只剩一个持有者不能证明它拿到了写权。

另一条请求已经消费 34 行图文提示，其中 32 行来自图片。请求取消时，它的分支还要读投影 `[32,64)`。即使分支也执行完了，只要还有一次借用没有确认完成，**缓存仍然不能释放**。取消写者、最后一个逻辑使用者退出、最后一次设备访问完成是三个不同的时刻。

这两件事可以在同一次 [CPU 示例](../examples/qwen35/resource_demo.py)中观察。示例实际运行缩小的 Qwen 模型、分页 Store、双流协议和分块调度。第 7 节给出带权重的 CPU 与设备复验方法，第 8 节列出实测结果。

## 2. 适用范围与权威定义

本章中的“必须”是当前版本的可检查义务。适用于第一章列出的六个模型入口，以及在下表中列明的绑定、状态、媒体和派发路径。原单请求示例和独立算子实验继续使用各自的 ABI。一个引擎实例只有一个宿主所有者，可以同时有多个未结束的只读借用。没有为任意线程并发修改 Store 提供互斥。

**资源**是签发者正在管理的具体对象或分配。描述包含种类、签发者、逻辑键、代次、范围单位和可用区间。**效果**是一次操作对具体资源的访问及其先后条件，包括读、生成新值、独占写、完成、发布或丢弃、释放。身份和权利各有来源。

| 问题 | 当前权威定义 | 沿用或修订的约束 |
|---|---|---|
| 操作数指向什么 | [Entry 与 Field](../examples/qwen35/model_input.py)、实际 `func.call` 的 use-def | [0029](model-input.md) 的字段、输入顺序、状态组和更新方式不变 |
| 这种资源最多允许什么访问 | [resources.mlir](../examples/mlir/resources.mlir) 中 `resource.access@1` 的六项声明和判定 | [0015](core-contracts.md) 的权重、资源和阶段约束扩展到媒体和临时空间。C++ 和 Python 以封闭的 v1 ABI 核对声明，声明本身不可扩权 |
| 这个实现具体读哪一个操作数 | [Registry](../examples/mlir/framework.py) 的 `Request` 与 `Implementation`、[实际绑定](../examples/qwen35/packed_binding.py) | [绑定证据](binding-evidence.md) 的调用点、实现摘要和行域检查继续生效，增加操作数位置、角色、访问方式的精确匹配 |
| 这一次谁能读写 | 原有模型、[AdapterStore](../examples/qwen35/lora.py)、[Features](../examples/qwen35/media.py)、[Store](../examples/qwen35/state_ir.py)、[PagedStore](../examples/qwen35/paged.py)、[Plan](../examples/qwen35/plan.py) | 查询签发者的存活表、租约和实际存储。统一入口 [permit 与 fresh](../examples/qwen35/resources.py) 检查范围、权限和别名 |
| 何时可以发布和复用 | [Engine](../examples/qwen35/engine_ir.py)、[双流实现](../examples/qwen35/streams.py)、[分块调度](../examples/qwen35/chunk_schedule.py) | [异步完成](streams.md) 与 [0024](step-consistency.md) 的发布顺序继续生效。增加整批决定预检、特征读者跟踪和工作区提交检查 |

### 2.1 身份和最小权限

逻辑键用于匹配，活对象或登记的租约证明权限。代次只与**同一个签发者、同一个对象**当前确认的数值比较。序列号、版本号、内存地址、内容摘要都不足以单独证明身份。下表中的区间一律左闭右开。页内物理行与序列逻辑行由对应布局转换。

| MLIR 角色 | 签发者与实例依据 | 本次范围、访问与失效条件 |
|---|---|---|
| `weight` | 模型、族和配置、权重键与模型代次。绑定记录对象、地址、形状、步长、类型、设备和可用的张量版本 | 共享只读，单位为字节。`PackedEntry` 在入口校验整组绑定。tied embedding 和输出头可以共享。改变代次或重绑必须重新构建 |
| `adapter` | 目录中的精确句柄、名称、版本、目标、rank、scale 与有效参数摘要 | 共享只读，单位为字节。同名新版本另行安装，已绑定的旧版可继续读。请求和前缀解除固定后才能释放旧版 |
| `feature` | 缓存的所有者、`Source` 的生产者及代次、媒体顺序、内容与布局、已签发的 `Feature` | 共享只读，单位为行。检查格式、版本、地址、内容和所需窗口。使用者只拿到自己的副本。分块分支、检查点、在途读者和不确定完成都阻止相应回收 |
| `state` | Store 的当前 `View` 对象和 `(seq, epoch, version, length)`，以及每个状态组的 schema | 已提交视图只读，范围 `[0,length)`。分支可以共享页和固定状态。取消使原视图过期，保留已提交内容 |
| `private` | Store 正在处理的批、对应视图和区间。分页时另查页对象、页号、分配代次及原始预留对象 | 独占写，逻辑追加区间为 `[length,end)`。页表写入还包括必须复制的尾页有效行。写授权用一次，随后等待、发布或丢弃 |
| `workspace` | Plan、设备分配、提交序号、区间和阶段 | 当前阶段独占写入，单位为字节。后继阶段按先后关系复用。旧闭包、重入、存储替换或隔离状态下不可借用 |

`private` 和 `workspace` 描述写入授权。创建新结果后在本次提交内消费它，仍受执行顺序约束。发布之后只能经新的已提交视图读取。`write.fresh` 指调用者交给拷贝的独立目标，不能通过它覆盖任何仍存活的源。

### 2.2 判定的输入与输出

[规则解释器](../examples/qwen35/rules.py)从 MLIR 绑定 `@access(issued, current, first, last, extent, write, writable, exclusive) -> i1`。前五个参数是 `index`，后三个是 `i1`。宿主逐项检查 `index` 为 `[0,2^63−1]` 内的整数，拒绝把布尔值当整数、负数和溢出的中间结果。`write` 是本次操作，`writable` 取自已核对的声明，`current`、`extent` 和 `exclusive` 由签发者提供。必要条件为

```text
issued == current > 0
0 <= first <= last <= extent
write == writable
(!write) || exclusive
```

例如 [MLIR 声明](../examples/mlir/resources.mlir)中的两个条目如下。`generation` 表示签发者应提供哪个计数，实际数值从当前调用的 SSA 参数传入。

```mlir
feature = {owner = "cache", generation = "producer", unit = "row", borrow = "shared", access = "read"},
state = {owner = "store", generation = "epoch", unit = "row", borrow = "shared", access = "read"},
```

令特征签发代次为 7，持有者请求第 32 到 63 行。`@access(7,7,32,64,64,false,false,false)` 返回真。若当前生产者改为第 8 代，或请求写入，返回假。对于私有页，`@access(5,5,0,4,4,true,true,false)` 即使代次和范围正确也返回假，签发者还必须证实排他权。

空状态允许 `[0,0)`，实际特征拷贝要求非空。签发者先核对对象，再调用判定。宿主还保留同一权限上限，即便注入的规则返回常量真也不能增加权限。返回真只允许继续检查操作数、布局、实际地址与完成条件。函数不会分配页、增加引用或产生写租约。

## 3. 从声明到真实操作数

### 3.1 两份独立的读集合

`Entry.verify` 从模型入口中确认字段、签名和使用者。`resources.role` 将权重、状态、有效参数表、注入特征及独立记忆映射到相应角色。token、段表和选择编号沿用输入检查。`resources.effects` 把字段对应的 SSA 使用者收缩到指定 `rsi.site`，按零基操作数位置排序。实现端从封闭的原生 ABI 声明自己要读的位置，Registry 在候选选择和派发时逐项匹配。两侧不一致就不允许绑定。默认空集合只兼容没有这些资源要求的旧调用者。

以下是 `resource_demo.py` 输出的 `model.mlir` 和 `bound.mlir` 中同一个调用点。只调整换行，完整函数、入口声明、导入和实现摘要可从第 7 节的输出读取。

```mlir
%6 = call @lora_mlp(%5, %arg9, %arg10, %arg11, %arg2, %arg373, %arg374)
    {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x32xbf16>, tensor<64x32xbf16>,
    tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<?xi32>, tensor<?xi32>,
    tensor<?x64x32xbf16>) -> tensor<?x32xbf16>
```

```mlir
%6 = call @mlp_selected(%5, %arg9, %arg10, %arg11, %arg2, %arg373, %arg374)
    {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x32xbf16>, tensor<64x32xbf16>,
    tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<?xi32>, tensor<?xi32>,
    tensor<?x64x32xbf16>) -> tensor<?x32xbf16>
```

位置 1、2、3 读权重，位置 6 读分段生效的参数表。位置 4 的段表和位置 5 的选择编号都是 `tensor<?xi32>`，交换后会改变路由。绑定必须保持调用点、实参顺序、字段来源和实现摘要。每轮还要检查段对应的句柄、表项和实际值。缺少位置 6、将它改成写、把它换到位置 2 或颠倒序列都不能匹配本实现。新结果必须与调用输入分离。

[注册验证器](../compiler/rsi-opt.cpp)在第一章 use-def 检查之上限制模型调用的外部导入、实现、站点和结果形态。嵌套区域、内部未验证助手和未知有副作用的操作不能继承模型资源权限。允许的 Torch 实现由绑定器按签名、目标和代码摘要复核。原生实现属于信任边界，检查不能证明任意外部内核在运行时一定遵守声明。

### 3.2 经由多层调用和子视图的拷贝

特征源和目标都可以是 `memref<?xi8>`。下面摘自实际 [resources.mlir](../examples/mlir/resources.mlir)，调用者把输出放在助手的第一个位置。`@window` 返回源的子视图，`@move` 消费它。若只检查助手的第一个参数或只看顶层 `func.call`，就无法判定写到了哪个对象。

```mlir
func.func private @extract(%out: memref<?xi8>, %base: memref<?xi8>, %at: index, %n: index) {
  %view = func.call @window(%base, %at, %n) : (memref<?xi8>, index, index) -> memref<?xi8, strided<[1], offset: ?>>
  func.call @move(%out, %view) : (memref<?xi8>, memref<?xi8, strided<[1], offset: ?>>) -> ()
  return
}
func.func @borrow(%source: memref<?xi8> {rsi.resource = "feature", rsi.effect = "read"},
                  %offset: index, %bytes: index,
                  %out: memref<?xi8> {rsi.effect = "write.fresh"})
    attributes {rsi.contract = "resource.borrow@1"} {
  func.call @extract(%out, %source, %offset, %bytes) : (memref<?xi8>, memref<?xi8>, index, index) -> ()
  return
}
```

在标准 `--inline --canonicalize --cse` 后，公开入口只剩一次取视图和一次拷贝。

```mlir
func.func @borrow(%arg0: memref<?xi8> {rsi.effect = "read", rsi.resource = "feature"},
                  %arg1: index, %arg2: index, %arg3: memref<?xi8> {rsi.effect = "write.fresh"})
    attributes {rsi.contract = "resource.borrow@1"} {
  %subview = memref.subview %arg0[%arg1] [%arg2] [1] : memref<?xi8> to memref<?xi8, strided<[1], offset: ?>>
  memref.copy %subview, %arg3 : memref<?xi8, strided<[1], offset: ?>> to memref<?xi8>
  return
}
```

1. `verifyStorage` 沿每次调用的实参传递来源，跨返回值和单位步长 `memref.subview` 继续追踪。用 MLIR `MemoryEffectOpInterface` 取得 `memref.copy` 的读、写对象。要求唯一一次拷贝从入口源指向新目标。`storage.gather@1` 和 `storage.scatter@1` 复用同一检查，并且只准从页表加载索引。递归、无法解析的助手、额外拷贝和未知操作均拒绝。
2. Python 绑定器独立遍历实际 SSA，执行允许的标量运算并推迟唯一写入。特征按已核准的行区间换算字节，实际读取地址必须等于源地址加偏移，长度必须一致。将 `%at` 换为 `%n` 可能仍具有合法静态方向，执行时会在复制前拒绝错误地址。分页路径独立核对物理 bank、页内行和宽度。
3. `fresh` 以设备和实际首尾字节判断读写或写写重叠，包含视图偏移。非连续读按覆盖区间保守判断，写要求连续。两个对象即使各有独立的存储包装也可能重叠。只读重叠可共享。`copy_row` 进一步要求源、目标底层分配互不重叠，可能拒绝同一分配上彼此分离的视图。

单纯改变 `rsi.effect` 文本不能改变实际拷贝方向。反过来，合法的静态读写方向也不能证明两个运行时实参没有重叠。模型调用、拷贝和有状态操作各自使用适合自己的检查。

## 4. 一步执行中的所有权

### 4.1 先检查读者，再拿写权

[原有 ODS](../compiler/RSI.td) 中 `rsi.attend_append`、`rsi.stage_pair` 已通过 `MemoryEffectOpInterface` 把 `!rsi.view` 对应的 `CommittedState` 读和 `!rsi.lease` 对应的 `TentativeState` 写分开。下面是[单组示例](../examples/mlir/stage-pair.mlir)中的操作。`#rsi.update` 区分 `append` 和 `replace`，`!rsi.delta` 只代表待决定的更新。

```mlir
%d = rsi.stage_pair(%segments, %k, %v, %view, %lease) #rsi.update<"append">
    as (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>,
       !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
```

`rsi-opt` 检查组名、操作数、配对和租约的唯一消费。标准 MLIR 的张量入口通过[第一章](model-input.md)提供字段与使用点，`stage_module` 可从同一个 schema 导出带 RSI 类型的状态边界。当前 Torch 路径由宿主执行 [Batch](../examples/qwen35/state_ir.py)，不要求 IREE Python 轮子加载 RSI 方言。三处要满足相同的状态约束。

1. `Store` 先核对模型身份、当前 `View` 对象、历史长度与批中各段边界。读取已提交值，拒绝同一序列重入和重复写者。分页时预留整个批次的新页。若后一个请求无页可用，已预留的新页在完成检查后归还。当前视图和前缀仍可读。
2. 模型只接收输入和读视图。`PackedEntry.extend` 在返回时检查分数和所有更新的形状、设备及地址。`Batch._prepare` 只消费本批返回的对象，复查槽位、别名、当前视图和待追加区间。`append` 产生旧行加本段，`replace` 整组替换卷积与循环状态。连续 Store 保存独立张量，分页 Store 将 KV 复制到私有页并保留固定状态。
3. 对长度 `L`、新增 `N`、页长 `P`，完整页 `[0, floor(L/P))` 继续共享。写者取得 `ceil(((L mod P)+N)/P)` 个新页，只能写 `[L−(L mod P), L+N)`。前 `L mod P` 行是尾页旧内容。`PagedStore._transfer` 检查池绑定、实际页对象、代次、页号互异、独占计数、原始预留对象与精确区间。复制前消费写许可。即使后续复制失败，该许可也不能再用。
4. `Engine._finish` 确认完成，收齐决定，对整批的每个 `(view, delta, keep)` 预检，再逐序列发布。别的序列返回的更新、过期写者、未完成、超出许可或只保留部分末态均不能发布。`keep=None` 丢弃，允许同一批中其余序列正常提交。已取消的序列增加 epoch，保留之前的版本、长度和状态。`Session` 只对实际发布的条目推进 token、切分、预测与可见读出。

例如第 1 节中 `L=3, N=1, P=4`。即使父页引用计数为 1，也没有为它签发写许可。新页上的 `[0,3)` 复制旧值，`[3,4)` 接收本次追加。若旧页另有前缀读者，提交只撤销本序列的那一个旧引用。最后一个读者退出后页号可重用，旧 `Page` 对象随即失效。

这里的原子性是单宿主所有者下，更新作为整组状态和同一个已提交视图对后续请求可见。批中提交前能判断的非法决定会阻止整批发布。没有提供进程崩溃后的持久事务，也没有为宿主内存耗尽或任意回调的外部写入提供回滚。

### 4.2 换代与借用有不同的结束条件

**权重与 Multi-LoRA。** 加载器持有不可变的一代权重。普通张量可核对版本，推理张量没有版本计数，要求加载器保证这一代的内容不被外部修改。`AdapterStore` 对低秩因子做独立复制，从基础权重得到特定目标的有效矩阵。`red` 的第 2 版安装后，第 1 版仍由旧请求和前缀固定。相同输入不能跨版本命中。每批物化自己的表，选择值 0 表示基础权重，正数从 1 开始索引。检查每段的所有者、有效矩阵值和表的独立存储。释放旧版必须等所有请求与前缀解除固定并确认设备完成。模型代次变化需要重新绑定。

**图文特征。** [有分块的缓存](../examples/qwen35/image_chunks.py)以整组来源为键。`Chunks` 保留原有五项预算和调度顺序，容量不够时推迟，超过等待上限时拒绝。命中只免去编码，不能据此跳过语言行。读取时检查 `Source`、实际所有者和 `Feature`，按本段所需的行拷贝，登记独立借用。`Features.release` 同时检查读者和调度器的回收条件，直接调用它也不能跳过活跃游标、检查点与正在执行的轮次。原不分块的原图路径保留 [ImageModel 内部的小缓存](../examples/qwen35/image_model.py)，预计算特征和分块共享缓存走 `Features`。图文入口在编码和模型执行前拒绝额外适配器。

**独立记忆。** [CrossAttention](../examples/qwen35/cross_attention.py) 以请求自己的可见区间与掩码访问特征。7 行查询可以读取 64 行 FP32 记忆。查询继续时长度从 7 推进，不能加上 64。另一个借用仍持有 `[48,64)` 时，关闭请求失败，原视图继续有效。退出最后一次借用后才能释放。该例使用合成单头参考。

### 4.3 工作区何时能重用

[Plan](../examples/mlir/plan.mlir) 用 SSA 串联 `reserve → gather → dispatch → scatter → complete → resolve`。`rsi.scratch` 的记录同时约束字节和事件存活期。下表为默认值。偏移按 256 字节对齐，各段至少 8192 字节。两个区间只有在时间和字节均重叠时才冲突。

| 用途 | 字节范围 | 事件范围 | 当前消费者 |
|---|---|---|---|
| `input` | `[0,8192)` | `[0,3)` | `Batch._join` 拼接本段可容纳的首个非空输入 |
| `hidden` | `[8192,16384)` | `[1,4)` | 声明保留区，当前 Torch 隐层自行分配 |
| `staging` | `[0,8192)` | `[3,5)` | 拼接可容纳的首个 KV 结果，复制到私有页 |

静态检查和 `bind_plan` 都检查生命周期、重叠和整数上界。`workspace_bytes=16383` 无法装下默认布局，构造时即拒绝。Plan 实际分配 16384 字节，`_reserve` 将它固定到一次提交，核对分配对象、首地址、容量和与存活资源的别名。每阶段最多使用一块，`torch.cat(..., out=...)` 直接写入获准的视图。其余张量以及超出单块容量的结果走原有独立分配。这里限制的是声明的工作区，不能当成整个模型的内存上限。

`input` 到 `staging` 的同址复用，要求模型已经消费输入。单流依赖 FIFO。双流依赖下列[实际调用](../examples/mlir/streams.mlir)的 `%done`。工作区要交给**下一个提交**还需宿主确认这次访问结束，旧闭包不能继续申请区间。

```mlir
%scores, %writes, %done = func.call @invoke(%frame, %lease, %read)
    {rsi.site = "invoke", rsi.stream = "s1", rsi.effect = "produce.updates"} : (!frame, index, index) -> (!scores, index, index)
%pending, %stored = func.call @stage(%writes, %done)
    {rsi.site = "stage", rsi.stream = "s0", rsi.effect = "write.private"} : (index, index) -> (index, index)
%ready = func.call @await(%pending, %stored)
    {rsi.site = "await", rsi.effect = "wait.host"} : (index, index) -> index
```

### 4.4 完成与故障

| 路径 | 何时可以继续 | 发生异常时 |
|---|---|---|
| 单流 Store | 当前流完成后才把待决定值标记为就绪，决定后再等宿主选行相关工作完成 | 获取和释放阶段都要处理已经排队的工作。同步失败使 Store 不可继续使用 |
| 双流 `Flight` | 事件必须是本次真实生产者返回的对象。跨流 `wait_event`，宿主等最后一个事件并查询全部事件 | 生产者可能在记录事件前失败。先排空两个流。无法排空就隔离 Store、在途批、事件和工作区，不再分配或重试 |
| `Features.read` | 退出时在发起复制的流上记录、等待并查询事件。CPU 同步返回。消费者取得独立副本 | 即使借用体抛错也执行完成检查。失败时保留源、目标副本和借用，不允许再次读取或驱逐该特征 |
| 两段 CPU 流水 | 两个 rank 完成并收齐结果后，再检查原视图是否仍然有效 | 中途取消仍先排空，随后以 `stale decision` 拒绝暂存，保留原状态 |

单靠 MLIR 中的 `index`、日志里的 `complete` 或一次成功发射都不能证明设备完成。CPU 的 `Flight` 走同一依赖顺序，事件句柄为空。隔离对象的后续恢复由所有者处理，本实现没有假定超时等于资源已经安全。

## 5. 可交给 State Transfer 的事实

现有 [前缀固定与试算](../examples/qwen35/prefix_spec.py)、[检查点](../examples/qwen35/image_chunks.py)和 [PD 接收端](../examples/qwen35/transfer.py)可以按下表查同一份所有权事实。这里列出接口边界，继续沿用已有的恢复与确认协议。

| 使用方式 | 必须核实和保留 | 不能据此获得的权利 |
|---|---|---|
| 只读共享 | `Session._identity_for`、精确的输入和切分、已提交视图、`pin` 与 `covers`、适配器和特征的有效引用 | 命中本身不授予写权。`refs == 1` 也不足以修改一页 |
| 独立分支 | 在原签发者处核对 `View` 或检查点以及全部状态组，建立新序列的视图。保留尚未消费的媒体窗口和游标 | 新分支不继承父写许可。父取消不使子分支的读权失效 |
| 恢复与交接 | 明确模型和实现版本、有效参数、来源、数值条件、槽 schema、`(seq, epoch, version, length)`、历史与切分、待输入 token、读出及位置。源端先确认完成。目标端重新分配，按自己的布局恢复并复核 | 页号、地址、`View` 实例、活动借用、事件和工作区都不能作为跨进程凭据。内容相同也不能跳过安装与写权授予 |

两个切点能说明这个边界。单图的第 34 行仍需 `[32,64)`、下一组三轴 `(2,6,2)` 和对应的未完提示，允许本地分支。把它当作完整提示交接必须拒绝。第 71 行已经完成注入，目标端从 KV 位置 71、旋转位置 15 继续，`Receiver._restore` 用新分配的 `[0,71)` 写许可重建页表，随后验证内容。这里没有新增跨端确认状态机。

试算 4 项、接受前 2 项时，不能将 4 项末态标成 2 项末态。缺少中间检查点时，先丢弃试算页，保持原视图和历史。允许重放才从原前缀重算前两项，选择接受边界那一行得到下一个输入。没有重放能力则拒绝。[专项测试](../examples/qwen35/test_resources.py)对照直接执行前 2 项并读第 2 行，比较完整分数、全槽与接下来一步。测试使用缩小的 CPU 模型。

## 6. 兼容性和取舍

基线为 [#36 的 `ad0ab1b`](https://github.com/jiweibo/RSInfra/commit/ad0ab1babe9d7236992bf974e90ac755a2672b7b)。`@extend`、`@encode`、`@cross`、旧状态和计划入口的参数次序、结果、版本及交接包均未变化。以下是迁移到这次实现所需的改动。

- 部署时将 [resources.mlir](../examples/mlir/resources.mlir) 和 [resources.py](../examples/qwen35/resources.py) 与原模型、规则和执行器一起提供。角色来自第一章，新增 `resource.access@1` 与 `resource.borrow@1`。原程序可保留原字段和站点。原生候选需按调用点重建，请求和实现必须有完全匹配的 `effects`。未声明任何资源的旧 Registry 使用者仍可使用空元组。旧版工具不能为新契约出具检查结论。
- 角色的签发者、代次含义、权限上限、区间单位和借用方式是封闭的 v1 ABI。扩展角色或放宽权限需要新版本，同时更新 MLIR、验证器、绑定器、运行时及双向兼容用例。收紧检查会拒绝旧版能解析的隐式写入、重复使用的许可和重叠视图。
- 不保存活动租约。重新导入模型、换代、换布局或改变运行时后，要重新绑定、分配和取得本地访问权。可持久化的语义身份与足以重建状态的事实见第 5 节。相同设备也可能因不同切分而使用不同数值路径。

**为什么保留现有对象。** 把所有对象改成统一句柄会重复维护加载器、目录、Store 和设备的存活表。仅用引用计数无法判断尾页的写许可，仅用站点字符串无法发现助手内部的反向拷贝。统一声明只表达各角色的上限，原签发者决定本次是否可用，SSA 和实际地址负责验证这次使用。代价是多处必须对同一 ABI 达成一致，更新版本时要同步检查。C++ 静态检查覆盖规定的直线程序、直接调用和单位步长视图，不尝试证明任意控制流、外部代码或所有代数等价变换。未识别的路径不得自动取得资源授权。

**为什么采用复制和等待。** 私有尾页保留旧前缀以便取消和分支。按行复制特征让使用者无法经副本修改缓存。非连续只读视图使用保守范围，可能多拒绝一些实际不相交的访问。特征指纹计算、额外复制、事件等待和保留的工作区都可能带来开销。本章不假设它们能提高吞吐。

## 7. 从干净源码复验

### 7.1 仅用 CPU，无外部权重

在仓库根目录使用 Bash。示例通过 `uv` 读取脚本的依赖声明，使用 Python 3.12、Torch 2.11.0、IREE 3.15.0。第一段无需系统 MLIR。输出目录必须是新目录。

```bash
mkdir -p build
OUT=$(mktemp -d "$PWD/build/resources-XXXXXXXX")
uv run --no-project --python 3.12 examples/qwen35/resource_demo.py --output "$OUT/demo"
cat "$OUT/demo/resources.json"
```

示例输出六份 MLIR 和一份 JSON。文本使用第 1、2 版 `red` 和输入 `A=[1,2,3]`、`B=[4]`，算 4 行，读 `[2,3]`。取消 B 后只有 `[1,2,3]` 可见。伪造写入得到 `no exclusive write lease`，结束时 8 页可用。图文从第 34 行分支，A 取消并关闭，B 续跑至 `[71,15]`。外层借用仍在时驱逐得到 `unknown or busy feature`，退出后特征占用归零，编码一次。缩小模型的 greedy 为 `201921`，仅用于复验这个固定样例。

完整测试按 [构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 LLVM/MLIR 21.1、CMake 和 Ninja，设置 `MLIR_DIR` 和 `MLIR_OPT`。未设置工具变量会跳过相应外部检查。

```bash
cmake -S compiler -B "$OUT/native" -G Ninja -DMLIR_DIR="$MLIR_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/native" -j2
ctest --test-dir "$OUT/native" --output-on-failure
export RSI_OPT="$OUT/native/rsi-opt"
export MLIR_OPT="${MLIR_OPT:?set MLIR_OPT to mlir-opt}"
"$MLIR_OPT" "$OUT/demo/resources.mlir" --inline --canonicalize --cse -o "$OUT/inlined.mlir"
for f in "$OUT"/demo/*.mlir "$OUT/inlined.mlir"; do
  "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
uv run --no-project --python 3.12 examples/qwen35/test_resources.py
bash examples/check.sh cpu
```

[方言测试](../compiler/test_dialect.py)要求出现指定拒绝诊断。[资源专项](../examples/qwen35/test_resources.py)还检查变换前后的方向、实际重叠、错误地址不写入、失效许可、第二条更新错误时第一条仍未发布、跨 dtype 的固定状态别名、换代与两个独立读者。非法写入后，比较父页的有效行、基础权重、适配器、当前视图、token 和切分，再与独立对照的下一步分数和所有槽逐元素比较。

### 7.2 真实权重、两进程与单卡

按 [Qwen 快照](../examples/qwen35/README.md#复现)、[图像处理器](image-language.md#6-可复制的命令)、[Pythia 快照](model-families.md#6-复现与后续)准备 `MODEL`、`PROCESSOR`、`PYTHIA`。Qwen3.5-0.8B 固定为 `2fc06364715b967f1860aea9cf38778875588b17`，Pythia-14m 固定为 `cf967c0a9a04383db6f7b1108d86b2962634b4ac`。CPU 使用脚本依赖，CUDA 使用已分配单卡和准备好的匹配环境。选择 CUDA 时把设备限制在这一张卡上。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
uv run --no-project --python 3.12 examples/models/verify_models.py "$PYTHIA" --device cpu --output "$OUT/models"
uv run --no-project --python 3.12 examples/models/verify_distributed.py "$PYTHIA" --mode both --output "$OUT/ranks"
verify_resources() {
  local device=$1 dst="$OUT/$1"
  local -a py=(uv run --no-project --python 3.12)
  if [[ $device == cuda ]]; then py=(python); fi
  mkdir "$dst" || return 1
  for name in lora streams revision matrix history; do
    "${py[@]}" "examples/qwen35/verify_$name.py" "$MODEL" --device "$device" --output "$dst/$name" || return 1
  done
  "${py[@]}" examples/qwen35/verify_image.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/image" --media "$dst/media" || return 1
  "${py[@]}" examples/qwen35/verify_chunks.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/chunks" || return 1
  "${py[@]}" examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/bridge"
}
verify_resources cpu
# 准备好单卡环境后另行执行 verify_resources cuda
```

用基线 `ad0ab1b` 和本版各建一个新输出根。对同端的 `revision`、`streams`、`matrix`、`history`、`image`、`media`、`chunks`、`bridge` 分目录运行 `diff -qr`。新增的 `lora.json` 包含工作区观察值，独立核对 `steps`，不要求它与旧格式字节相同。要做跨版本 CPU 交接，复用 [第一章 §6.3](model-input.md#63-让旧进程和新进程直接交接) 的 `spawn` 脚本，将 `git archive` 的基线改为 `ad0ab1babe9d7236992bf974e90ac755a2672b7b`，诊断打印用 `hasattr(packed_model, 'resources')` 区分两端。分别以旧版和本版作 Prefill，另一端作 Decode。保存原始日志和设备记录时使用本地私有目录。

## 8. 验收记录与边界

### 8.1 无权重和兼容性

| 检查 | 观察 |
|---|---|
| 干净导出 | LLVM/MLIR 21.1.8，CTest 1/1，96 个预期拒绝诊断，5 组 BF16。全套 289 项 Python 通过。随后只扩充资源专项，从 15 项增至 16 项，重新导出运行这 16 项均通过 |
| 资源程序 | 原程序和内联、规范化、CSE 后的合法程序都把源 `[12,20)` 拷贝到 8 字节独立目标。8 种非法修改在变换前后均由绑定器与注册验证器拒绝。动态地址偏移错误和重叠外部存储均在写入前拒绝 |
| 状态和工作区 | 缩小 CPU 模型实际观测 `input` 和 `staging` 同址。旧借用、重入、容量不足和第二条错误的更新均不能发布。FP32 固定状态伪装成 BF16 的 KV 目标时，第一组数据也没有被写入。试算 4 项仅接受 2 项时，拒绝或重放后结果符合第 5 节 |
| 故障注入 | CPU 注入完成失败后可以排空，重复注入排空失败后隔离并拒绝复用。模拟事件 `query()` 为假，特征借用完成失败保留两端引用。这些测试没有制造物理 GPU 故障 |
| 兼容性 | CPU 与 H20 各自的 38 份文本、11 份图文、7 份交接产物与 #36 同端归档逐字节相等。CPU 上新旧两版互换 Prefill 和 Decode，各 7 份产物仍与同端基线相等 |

### 8.2 真实模型

CPU 使用 Torch 2.11.0、torchvision 0.26.0、Pillow 12.2.0，单张 H20 使用 Torch 2.11.0+cu130、torchvision 0.26.0+cu130、Pillow 12.3.0。两端 Transformers 均为 5.14.1。下列逐元素结论只适用于同设备、同实现数值条件、同切分的对照。真实模型验证从 `1806e28` 导出的执行代码开始。三个设备任务的上传源码与本版对应文件逐一相同。其后新增的 CPU 流水取消检查在本机验证，不在设备命令中。独立的 `rsi-opt` 由更新后的编译器源码构建，在本机回读两端 MLIR。

**文本 Multi-LoRA。** [verify_lora.py](../examples/qwen35/verify_lora.py) 使用真实 Qwen 权重和确定性低秩因子，目标为第一层 `up_proj`。以独立的逐秩外积求和检查有效权重，再对照每段真实投影和独立 HF 缓存。表中输出按照每轮请求的顺序排列。两端共用下列离散结果，工作区观察来自 `Batch._join` 返回值与实际工作区首地址的比较。

| 调用 | 请求顺序 | 选择编号 | 输出 token | `staging` 字节 |
|---|---|---|---|---:|
| 同一提示 | A、B、N | 1、2、0 | 220、1、3710 | 3072 |
| 换序并取消 B | N、B、A | 0、2、1 | 369、丢弃、220 | 4096 |
| B 继续，F 复用 A 的旧前缀 | B、F、N | 2、1、0 | 248046、220、248046 | 4096 |
| 追加 | B、A、N | 2、1、0 | 15、13、248046 | 5120 |
| `red` 第 2 版重建 | A | 1 | 2 | 3072 |

每端 5 次模型调用、12 个已发布结果分别与 HF 核对 logits 和 48 个状态槽。B 被取消时没有新结果，下一轮按旧长度 3、更新后的 epoch 2 继续。新版 `red` 与旧版同输入的 logits 最大绝对差为 CPU `9.875`、H20 `9.8828125`。错误所有者在调用前拒绝，基础权重未变，最终 32 页全部归还。这里实际观察到的是每次提交的暂存区写入，阶段间的同址复用由缩小模型单独验证。

**图文特征。** [verify_chunks.py](../examples/qwen35/verify_chunks.py) 在第 34 行保留分支和独立借用，检查单图 `[32,64)` 与双图 `[32,136)` 的副本和 HF 特征相等。取消原写者，直接释放和队列驱逐均失败，分支状态未变。退出后检查无未完成读者和隔离项。后续检查点仍持有特征，完成恢复后才驱逐。H20 调用真实 CUDA 事件并查询结果，CPU 同步完成。只有外层借用仍在的情形由第 7.1 节 CPU 示例独立覆盖。每端原图 17 个对照、分块 22 个对照、恢复 12 步，分数和全部 48 个槽同切分一致。预计算组不重复编码。合成独立记忆的混排最大绝对差 `3.58e-7` 以内，交接 `1.20e-7` 以内。

**双流和交接。** [verify_streams.py](../examples/qwen35/verify_streams.py) 在 H20 上检查两个真实流和每次 `wait_event` 的事件对象，三步共观察 6 次跨流等待，输出 `220 → 220 → 16`。CPU 只验证协议顺序。在同机双进程图文交接中，源编码一次，目标零次，从 71/15 恢复到每页 2 行、`vk` 顺序的 36 页，输出 `2438 → 13 → 561 → 1822`。H20 正式三步各提交 7 段图，第一段后注入异常不发布，显式恢复得到 `1829`。CPU 在私有暂存阶段注入异常，图提交为零。三组各 18 轮文本调度、36 步连续执行、19 项组合与冷热历史回归通过，每端另拒绝 72 个篡改证据样例。

**另一套状态 schema。** Pythia-14m 在 CPU 上 5 步、8 个逐请求对照的 logits 和 12 个槽与 Transformers 逐元素相同。另用[流水测试](../examples/models/verify_distributed.py)核对模拟和两个真实 CPU 子进程。按 `3+1+2+1` 切分的 7 行 logits 和四步各 12 个 KV 槽最大绝对差为 0。两子进程退出码均为 0。中途取消的诊断和排空顺序由[不依赖外部权重的测试](../examples/models/test_distributed.py)覆盖。

### 8.3 跨切分与未验证范围

下表比较整段提示与分块提示的末行和后两步，给出 logits 最大绝对差，括号内为不同的状态槽数。后两步固定使用相同输入，四组样例各步的 greedy 均相同。

| 平台与输入 | 提示末行 | 第一步 | 第二步 |
|---|---:|---:|---:|
| CPU 单图 | 0.140625 (46) | 0.171875 (46) | 0.171875 (46) |
| CPU 双图 | 0.234375 (46) | 0.46875 (46) | 0.4375 (46) |
| H20 单图 | 0.15625 (47) | 0.1875 (46) | 0.21875 (46) |
| H20 双图 | 0.21875 (46) | 0.3828125 (46) | 0.40625 (46) |

未验证多机、多卡、跨版本设备交接、未消费完图片时的跨端迁移、图文 LoRA 执行或另一个真实视觉语言模型。视频和音频继续只校验描述并拒绝执行。图提交数来自执行记录，没有新增独立设备时间线、性能测量或性能结论。后续 State Transfer 仍须单独验证每种恢复方式的完整性和写权转换。
