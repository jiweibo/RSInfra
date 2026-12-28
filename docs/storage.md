# RFC 0009 · 状态存储与 Lowering

[RFC 0014](binding-evidence.md) 将下文默认宽度 4 与 KV 顺序改为 `storage.layout@1` 实际声明，并验证宽度 8 和 VK 排列。此文的推演保留默认布局。

**P0 规范与可执行参考**　[Issue #7](https://github.com/jiweibo/RSInfra/issues/7) · [调度和逐轮表](scheduling.md) · [模型](model-ir.md) · [状态组](state-ir.md) · [一步执行](engine-ir.md) · [缓存与推测验收](prefix-spec.md)

## 1. 四层接口和共同词汇

目标是固定模型和状态语义，允许独立替换布局、组批与实现。下面这张图供后续三份规范共用。实线为调用或数据传递，虚线为版本和约束。所有位置和区间从零开始，右端不含。后文的 MLIR 块为实际文件或其摘录，公式描述约束，表中的数字是示例或实测。没有定义第二种 IR 语法。

```mermaid
flowchart TD
    I[前缀索引与草稿决策] -->|快照引用、候选与接受长度| Q[调度队列]
    Q -->|有序 Work 与读出| E[Engine 的 @step]
    P[绑定计划] -.站点、资源与分派依赖.-> E
    E -->|按序列预留| S[Store 的 view 和 lease]
    S -->|读取分页 KV 与固定状态| F[连续的帧和 48 槽]
    F --> M[同一份 @extend]
    M -->|选中行与 48 个更新| W[写入私有页和 GDN 替换区]
    W -->|完成后按序列验收| D[提交或丢弃]
    D -->|新版本、可见输出与回收| Q
    D -->|只读的完整检查点| I
```

| 字段与单位 | 定义与责任 |
|---|---|
| `model`、`site`、`contract@版本` | 已验证的 Program 摘要、稳定调用点和版本化语义。checkpoint 与权重身份另行匹配 |
| `seq, epoch, version, c` | Store 内的序列、代际、已发布版本和已处理 token 数。复用名称或取消后增加代际，成功提交才增加版本 |
| `q, T, B, R` | 本段输入数、帧有效行数、序列数和有序读出数。`T=Σq`，试算和重放各自计费。R 与推进量独立 |
| `p, r, n, j` | 原序列逻辑位置、帧内行号、物理页号、页内行号。`readouts` 索引 r，RoPE 用 p |
| `P, F, W` | 本文 P 为池内物理页总数，F 为可分配页数，W 为单个 KV 槽每行的元素数。此前的物理行数在本系列写作 `physical_rows` |
| `view, lease, delta` | 不可变基础快照、一次性私有写权、等待一次验收的结果。状态组的类型与字段继承 RFC 0007 |
| `keep_until` | 已计算输入的接受右端点。下一轮要输入的修正 token 还不在该前缀里 |

编译期验证类型、SSA 连线、状态组和效果。绑定期验证版本、设备、布局、位宽、工作区与候选适用条件。运行时验证实际位置、版本、写区、容量、地址和完成事件。模型不分配页，调度不直接写状态，Plan 不决定接受哪个 token，缓存命中不产生提交权。多卡和性能调优留待后续。

## 2. 逻辑输入到物理表示

[模型入口](../examples/qwen35/packed_model.py) 仍读取 48 个连续张量。对第 i 条序列，历史区间是 `past_splits[i:i+2]` 指定的半开区间，新增行属于 `segments[i:i+2]`。每层对应两个槽。表中轴按从慢到快排列。

| 逻辑表示 | 物理 ABI | 更新和寿命 |
|---|---|---|
| 6 层 K 和 V 各 `bf16[c,2,256]` | 连续实现拼接并得到长度 `c+q`。分页实现为 `bf16[12,P,4,512]` 和每快照一张页表 | 层 3、7、11、15、19、23 的 K、V 依次占 12 个 bank。相同页号同时索引 12 个 bank，分配单位为一组 4 行，合计 49152 字节 |
| 18 个卷积窗口 `bf16[1,6144,4]` 和 18 个递归矩阵 `f32[1,16,128,128]` | 每序列固定大小的连续张量，合计 19759104 字节 | 整对替换。共享旧值只读，写者产生独立新值，不按 token 分页 |
| `(n, generation)` | 宿主页号及分配代际，绑定时投影为 `memref<?xindex>` | 重用页号时增加 generation。页表长度为 `ceil(c/4)`，有效行最多 c，容量不授予额外读权 |
| 工作区 | 帧内连续历史、模型结果、待发布的整段临时值 | 单步私有，运行时分配。完成后仅保留页引用和固定替换值。不将临时指针写入 Program |

`W=2×256=512`，池的元素 stride 为 `[P×4×W,4×W,W,1]`，字节 stride 再乘 2。取 `table[p div 4]=(n,g)`，令 `j=p mod 4`，bank b 内第 h 头第 d 维的元素下标为 `((b×P+n)×4+j)×W+h×256+d`。Host 先核对 g、引用和不同逻辑页的不重叠，再传给 MLIR 每个 bank 的扁平池及页号。要求 `0≤p<c` 才能读取。写入只能覆盖预留私有页中的有效行。分配前对 `12×P×4×W×2` 检查有符号 64 位上界，地址运算检查负数、溢出、连续性和子区间边界。布局变化需要新的绑定。

## 3. Lowering 与实际效果

1. [RFC 0007 的投影](../examples/mlir/stage-pair.mlir) 表达 `rsi.stage_pair` 对 `CommittedState` 的读取和 `TentativeState` 的写入。24 个组按相同层序覆盖 48 个槽。当前通过验证过的固定族规则在宿主选择 append 或 replace。尚无通用的 ODS 到设备代码转换 pass。
2. [storage.mlir](../examples/mlir/storage.mlir) 公开 `@reserve`、`@gather`、`@scatter` 三个 `@1` 契约。前者按 `ceil(((c mod 4)+q)/4)` 算需要改写的页数，后两者在单个 bank 内复制一行。原始 `@scatter` 的实际调用为

```mlir
%address = func.call @offset(%table, %position, %width) : (memref<?xindex>, index, index) -> index
%dst = memref.subview %pool[%address] [%width] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
memref.copy %row, %dst : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
```

3. MLIR 21.1.8 的 `--inline --canonicalize` 实际产生下列访问。`%arg0..4` 依次为页表、位置、宽度、池、行。`@gather` 的 copy 方向相反。

```mlir
%c4 = arith.constant 4 : index
%0 = arith.divui %arg1, %c4 : index
%1 = arith.remui %arg1, %c4 : index
%2 = memref.load %arg0[%0] : memref<?xindex>
%3 = arith.muli %2, %c4 : index
%4 = arith.addi %3, %1 : index
%5 = arith.muli %4, %arg2 : index
%subview = memref.subview %arg3[%5] [%arg2] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
memref.copy %arg4, %subview : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
```

[规则执行器](../examples/qwen35/rules.py) 解析已注册的标准操作，在绑定时按 SSA 固定操作数和直接调用。`index` 使用检查过的宿主整数。`memref.load` 查表，`subview` 取真实张量切片，`copy` 执行 `copy_`，写入前独立核对目标的底层存储、元素偏移和方向。仅接受仓库内可信的直线规则。标准 verifier 不保证数值或资源权限。这里既能执行原文件，也能执行内联后的文件。模型仍使用连续 attention，分页 gather/scatter 会增加复制和同步成本。没有实现 GPU 原生分页 attention。

## 4. 所有权与失败路径

`PagedStore` 复用 [Batch](../examples/qwen35/state_ir.py)。`open` 从空、当前分支或有效 pin 建立独立身份。pin 额外持有不可变图像，直到 `unpin`。申请时先检查段、版本和单写者，按序列一次预留所需私有页，部分成功后失败必须归还全部预留。每次分配取最小空闲页号。已提交的完整页可以原样沿用，未满尾页始终写时复制，包括仅有一个读者时，避免失败污染。连续实现不需要地址翻译但会复制全部历史。另一方案是在确认独占后原位写入，要求额外的回滚和异步读者证明，本版不使用。

暂存阶段复制旧尾页的有效行和全部新行，固定状态则复制每条序列的两个终态。全部 48 槽准备好且当前设备流完成后，`finish` 再查身份和版本，交换完整快照并撤销旧尾页的一次引用。丢弃、写失败或过期时未提交私有页在作用域退出后回收。`close` 拒绝在途写者，`unpin` 等待最后的读操作。页引用为零才可复用。同步失败使 Store 停用。真实多流必须将读写 fence 并入回收条件，当前只支持单所有者单流。`generation` 不能替代 fence。

**贯穿示例**采用 `P=13`。A 的 7 行分两块 4+3，页表 `[0,1]`。B 的 32 行分八块，页表 `[2…9]`。本步 `segments=[0,3,4]`、`positions=[7,8,9,32]`、`readouts=[2,3]`。为 A 预留 10 和 11，旧尾页位置 4–6 搬到 10，位置 7 写 `(10,3)`，位置 8、9 写 `(11,0)`、`(11,1)`。B 的位置 32 暂写 `(12,0)`。取消 B 并保留原快照时，A 发布 `[0,10,11]`，页 1 和 12 可复用。C 从 A 的 10 行分支后追加 1 行，复用整页 0、10，尾页 11 的前两行复制到第 2 代页 1。A 的页表和 GDN 均不变。

## 5. 检查与复现

按[工具说明](../examples/mlir/README.md#构建独立的-rsi-opt)重新构建，`rsi-opt` 本轮注册标准 MemRef 方言，原有 ODS 权限类型不变。设置 `MLIR_OPT` 才会额外执行编译器内联后的差分。

```bash
cmake --build build/native
ctest --test-dir build/native --output-on-failure
build/native/rsi-opt examples/mlir/storage.mlir --rsi-verify-program -o /dev/null
mlir-opt examples/mlir/storage.mlir --inline --canonicalize -o build/lowered.mlir
MLIR_OPT="$(command -v mlir-opt)" uv run --no-project --python 3.12 examples/qwen35/test_storage.py
```

[三项测试](../examples/qwen35/test_storage.py) 使用 24 层缩小模型和实际 12 个 bank。检查跨页实值、取消、共享尾页和连续路径的 48 槽差分，另测 `insufficient pages` 时模型零调用、复制失败回滚、读者延迟回收、旧页号代际、越界、别名、错误 ABI 和篡改地址。页容量或布局变化必须更新 `storage.*@1` 及地址校验，不得把原页表直接交给不同布局。
