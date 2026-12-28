# RFC 0007 · State IR v1 的状态组与发布协议

[RFC 0014](binding-evidence.md) 规定当前槽声明的权威来源。`model_ir.schema` 同时供视图类型投影和宿主执行使用，独立方言验证器仍负责拒绝不合法的组、角色和效果。

**规范草案，有同步原型**　[Issue #5](https://github.com/jiweibo/RSInfra/issues/5) · [Engine IR](engine-ir.md) · [RFC 0006](model-ir.md) · [RFC 0005 的真实反例](model-state-engine-ir.md) · [运行时契约](ir-runtime.md)

[RFC 0009](storage.md) 给出保持本契约的分页存储和连续存储差分。

## 1. 一次写入必须证明什么

Model IR 给出下一批张量。仅有形状无法说明这些值属于谁、是否已完成、能否作为下次调用的历史。State IR 把权限附在模型的存储边界，保留可独立执行的函数式计算。v1 只规定线性前缀、单个宿主所有者和单个设备流。每条序列最多一个未决写者。分页、跨进程持久化、并行事务、无拷贝更新和分布式一致性不在此版本内。

**成功的最小单位是一条序列的完整快照。** 记快照为 `(model, seq, epoch, version, c, slots)`。`c` 是已处理输入数。一次接受 `q` 个输入把 `version` 增一，`c` 增加 q，所有槽替换为同一因果前缀上的结果。其他序列可独立丢弃。模型、算子和候选实现没有发布权限。

## 2. 状态声明和逻辑能力

组名为 `layer{i}`，组内两个槽号为 `2i, 2i+1`。类型参数标识逻辑组，真实序列及代际留在运行时。`B`、`L`、`T` 与 [Model IR](model-ir.md) 一致。

| 0 起算层号 | 槽与初始值 | 分段可见性 | 可恢复位置 |
|---|---|---|---|
| 3、7、11、15、19、23 | `.k` 与 `.v`，各 `bf16[L,2,256]`，空历史 | 读该序列段的旧 K/V，追加其 `bf16[q,2,256]`。注意力只能看此前及当前行 | 已验证逐行等价的实现可裁前缀。当前存储只接受整段 |
| 每四层的前三层，共 18 层 | `.conv` 为 `bf16[B,6144,4]`，初始零 | 本段从旧投影窗口出发，按时间推移后保留末四列 | 只有终态，无任意位置的历史窗口 |
| 同上 18 层 | `.recurrent` 为 `f32[B,16,128,128]`，初始零 | 逐段以自身矩阵为初态，输出整块替换矩阵 | 只有终态，不能通过改长度回退 |

共 6 个追加组和 18 个替换组，12+18+18 个逻辑张量。KV、卷积和递归矩阵必须共同代表同一个 c。每个组的可恢复位置取交集。模型返回 48 个张量，静态边界将它们配成 24 个组。运行时将 **全部组** 按同一段表拆到 B 个互相独立的待发布结果。组数和序列数是两条不同的轴。

| 能力 | 授予与消费规则 |
|---|---|
| `!rsi.view<G>` | 已提交只读视图，引用存活到最后一次读取完成。共享者不能覆盖其内容 |
| `!rsi.lease<G>` | 对该步私有写区的一次写权，绑定同一组、同一顺序的序列和区间。发射前撤销或交给该组的唯一消费者 |
| `!rsi.delta<G>` | 已暂存的结果，必须交回调用者一次。只有 Runtime 可以检查并纳入序列发布，禁止将 delta 当作新 view |
| `#rsi.update<"append">` / `#rsi.update<"replace">` | 分别将新行附加到原前缀或同时替换一对终态。两者均不允许写入已提交资源 |

## 3. 注册方言和验证

[ODS](../compiler/RSI.td) 复用已有三种类型，新增 `UpdateAttr` 和 `rsi.stage_pair`。下例摘自[可直接检查的文件](../examples/mlir/stage-pair.mlir)。`as` 后面是 MLIR 的函数类型。

```mlir
%d = rsi.stage_pair(%segments, %k, %v, %view, %lease) #rsi.update<"append">
    as (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>,
       !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
```

操作代表对旧前缀的读取和一对新值的暂存。`MemoryEffectOpInterface` 将 `Read(CommittedState, view)` 与 `Write(TentativeState, lease)` 暴露给变换。原 `rsi.attend_append` 共用这两种资源，避免分析器将两条路径上的访问误判为独立。操作没有 `Pure` 标记，不能用 CSE 消掉写入。资源名从 KV 扩展至全部状态，原 attention 的类型、语法和效应读写方向保持不变。

[验证 pass](../compiler/rsi-opt.cpp) 在 `state.pair@1` 检查独立的单组样例，在 `qwen35.stage@1` 要求恰好 24 组。完整函数的参数依次为一个段表、每组两个新张量及对应的 view 和 lease，共 97 个参数。入口仅允许一条直线，每个组一个 `stage_pair`，原样按层序返回 24 个 delta。检查组名和槽名、KV/GDN 维度及 dtype、同一段表、参数次序、唯一消费、返回值和接口报告的实际效果。其他入口不能嵌入未建模的暂存操作。普通 MLIR SSA 允许多个使用者，因此需要项目级约束。

| 错误 | 拒绝位置 |
|---|---|
| 用 view 写入或 lease 充当 delta | 注册类型与 MLIR 签名检查 |
| 把 GDN 终态当成 KV 或矩阵改为 BF16 | op verifier 报 `expected a packed KV pair` 或 `FP32 recurrence` |
| 交换同型 K/V、跨层错接、少返回一组 | pass 报 `wrong state argument order`、`unexpected Qwen state group` 或 `incomplete state signature` |
| 复制写权、额外消费 delta | pass 检查唯一使用和直接返回 |
| 旧版本、其他 Store 的句柄、跨请求 delta、重叠存储 | 运行时检查身份及实际 storage，不能靠静态类型证明 |

`stage_module(c)` 从与 Model IR 相同的 `layer_types`、`roles` 和 `state_types` 生成可单独验证的完整存储边界。正式方言由独立的 `rsi-opt` 注册。IREE Python 不加载该插件。当前 [Batch.stage](../examples/qwen35/state_ir.py) 是同一配置下的宿主实现，直接校验模型结果并物化发布候选。该原型没有把 ODS 操作编译成 GPU kernel，也没有在 Python 中放开未注册 op。后续可在同一 MLIR 工具链中显式连接 `@extend` 的结果和 `@stage` 的参数，再用 conversion pass 降到经校验的 Runtime ABI。

## 4. 所有权、分支和失败

`Store` 绑定一个模型。`open` 建立独立身份，空状态可以共享。`open(child, branch=view)` 固定当下的已提交前缀，子序列从同样的 c 和独立的版本 0 开始。父子复用不可变张量引用。`snapshot` 对外给出副本，以免观察者能修改提交内容。只允许同一个 Store 的当前 view 建分支，跨模型、配置、位置或不相容的前缀不得复用。这里没有按文本内容查找前缀的索引。

1. `acquire` 进入上下文时校验帧、段与实际长度，核对 view 对象身份，拒绝重复序列和已有写者。`View` 不按字段相等判断，复制相同字段不能获取写权。预留全批成功后登记占用。
2. `extend` 重新检查每个 view，只能调用一次。按序列顺序打包每个槽，连单请求也复制。模型看不到可改写已提交存储的引用。若内部实现写坏输入，原快照仍可用于重试。
3. `stage` 只接受本次调用返回的原结果，检查 48 个槽的数量、形状、dtype 和设备。保守拒绝非空写张量共用底层 storage、与输入、基础快照或权重重叠。先为每段拼出独立的完整 KV、复制 GDN 终态，再等待当前 CUDA 流完成，最后交出一次性 delta。段内只切新 KV 的 `[segments[i],segments[i+1])`，GDN 按第 i 项索引。此处由可信适配器保证每个值的真实来源，任意外部代码可能伪造正确形状，仍要逐序列差分。
4. `finish(view, delta, keep_until)` 检查同一预留中的归属、唯一性、当前快照及终点。传 `None` 表示丢弃，允许释放已取消的结果。合法提交用一次字典项替换同时发布新 view 和完整 tuple。按单线程所有者的调用顺序串行化，未提供跨线程互斥或跨设备原子性。批次中已发布的其他序列不会因后续序列失败而回滚。
5. `cancel(view)` 增加 epoch，保留原版本与前缀，供显式续跑。旧的写者不能再发布。上下文退出时等待设备完成、清理未决结果和占用。完成失败时将存储标记为不可继续使用。发生故障后不得从不可信的设备状态直接重试。

## 5. 代价、备选方案和恢复

按单序列计算，不计分配器和对齐，六层 KV 每个历史位置共 `6×2×2×256×2 = 12288` 字节。18 组固定状态共 `18×(6144×4×2 + 16×128×128×4) = 19759104` 字节。分支时共享引用，写入时要复制整份更新。连续拼接与分离带来随历史线性增长的 KV 成本。页式写时复制可减少复制，但需要额外证明尾页隔离、有效长度与最后读取事件。原型优先保证丢弃后旧快照可再次执行。

试算 `[8,12)` 仅接受 `[8,10)` 时，`finish(..., 10)` 明确拒绝 `missing GDN checkpoint` 并消费这次尝试。退出上下文后，使用仍有效的旧 view 和前两个输入重新取得写权，执行到 10 再提交。代价是重新执行所有 24 层。若已取消或重放不可用就拒绝。另一方案为每个候选位置保存不可变 GDN 检查点，除 KV 外每个位置还需约 18.84 MiB。v1 不承担该内存成本。[仅裁 KV 的真实反例](../examples/qwen35/check_prefix.py) 仍保留。

## 6. 复现、迁移与限制

按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)更新 `rsi-opt` 后执行以下命令。未设置 `RSI_OPT` 时，Python 仍检查张量协议，但会省略完整投影的 C++ 检查。

```bash
cmake --build build/native
ctest --test-dir build/native --output-on-failure
uv run --no-project --python 3.12 examples/qwen35/state_ir.py --output build/stage.mlir
build/native/rsi-opt build/stage.mlir \
  '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_state_ir.py
uv run --no-project --python 3.12 examples/qwen35/check_prefix.py "$MODEL" --device cpu
```

CTest 覆盖独立组正反例。完整投影在变换后保留 24 次暂存。[六项运行时与结构测试](../examples/qwen35/test_state_ir.py) 在 CPU 使用缩小的 24 层模型和完整 48 槽，含注入别名、缺槽、完成失败和过期版本。最后一条命令另需固定权重，复核真实的 4 取 2 反例。迁移时继续接受旧 attention 测试边界，不能用其单组成功代替完整提交证明。任何改变槽序、格式、可见性或恢复能力的实现必须声明兼容性，未经验证不得复用旧缓存。
