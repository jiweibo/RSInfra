# RFC 0015 · IR 核心契约与资源边界

[RFC 0017](streams.md) 已将这里的完成顺序落实为可选的双流执行，保留本文的同步路径作为参考。

[RFC 0016](multi-lora.md) 用同一批不同权重的请求检验这里的核心约束。

**第一组 P0，沿用原 ABI**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [模型](model-ir.md) · [状态](state-ir.md) · [一步执行](engine-ir.md) · [发布判据](rule-publication.md) · [绑定与证据](binding-evidence.md)

## 1. 一步推理需要什么承诺

`@extend` 能用同一份模型处理不同行数和历史。要进一步支持动态参数和不同的执行者，必须能回答三个问题。这个调用读了哪一版资源？计算结束后哪些值可以成为下一步的输入？谁能让它们可见？本规范用已有的 MLIR、方言效果、Registry 和宿主边界回答这些问题。六个概念是同一条调用链上的职责，不增加六层 IR。本文限定纯文本、可信实现、单一宿主所有者以及同步完成。异步依赖、跨设备交接和新 CUDA Graph 留给后续组。

| 概念 | 权威定义方与表示 | 产生后由谁消费 | 改变后怎么办 |
|---|---|---|---|
| Program | 导入器按固定 checkpoint 和冻结配置产生 `builtin.module`、`func.func @extend` 及 SSA 数据流 | 模型验证器、绑定器和执行器 | 改计算、形状语义或数值配置需新 Program 身份。旧实例继续绑定原代际 |
| Contract | 入口和算子作者定义 `rsi.contract`、签名、角色、数值、效果及失败条件 | `rsi-opt`、族验证器、Registry 与独立参考 | 改变参数顺序、更新模式或可见性需新契约版本。形状相同不足以证明可替换 |
| Resource | `rsi.weight`、`rsi.state`、逻辑槽 schema 和宿主维护的实体 | Plan 选择表示，Runtime 以当前代际取得受限引用 | 逻辑内容、所有权或代际改变使依赖它的授权失效。页号和地址不能代表内容 |
| Effect | 状态操作作者通过 `MemoryEffectOpInterface` 声明，步骤通过 SSA 表达次序 | 验证器与调度、存储实现 | 未证明无冲突则不得交换、复制或删除。候选不能自行发布 |
| Placement | 绑定器选定 `target`、设备、内存空间和布局，宿主在调用时解析 tensor、页和流 | 地址生成、复制、guard 和执行者 | 不兼容时重绑或显式转换。设备迁移需要新地址和完成证据 |
| Implementation | Registry 条目定义 ID、来源、符号、适用域和目标；`materialize` 产生已绑定副本 | `lower`、实际适配器与独立执行检查 | ID 相同但来源、行域或目标不同仍需重验。发射前拒绝，写入后禁止盲重试 |

## 2. 静态定义、SSA 与动态实参

| 实际值 | 静态约束 | 动态值与单位 | 生存期、权限与失败 |
|---|---|---|---|
| 输入行 | `tokens,positions: tensor<?xi64>`，`segments,readouts: tensor<?xi32>`，`past_splits: tensor<?xi64>` | 新行 T、序列 B、读出 R、旧历史 L。位置从零起算，端点右开 | 由帧构造器持有到最后读。`segments` 严增至 T，历史边界非递减至 L，读出在 `[0,T)` |
| 普通参数 | 按 checkpoint 键声明、连续 BF16 的 320 个只读输入。embedding 和输出头共用一个 SSA 实参 | 绑定版本及设备上的 tensor | 生存期跨请求。模型加载者负责只读、版本和释放。版本变化不得复用旧状态 |
| 可变状态 | `Slot(layer,role,mode,tail,dtype)`，每层两槽。类型化边界为 `view, lease → delta` | `seq,epoch,version,c` 对应不可变的已提交前缀，delta 含本步私有更新 | Store 维护身份。读可共享，写权独占且只消费一次。完整状态交换前不允许其他读者观察 |
| 临时空间 | Plan 上的字节区间和事件寿命，MLIR 内的局部 SSA | 真实分配、stride、pool 和设备事件 | 执行者持有到最后一次读写完成。重叠的活跃写区必须拒绝，当前 scratch 只验证区间 |
| 可执行资源 | 已绑定函数、可信 native 入口或已编译产物及 ABI | 实例、设备上下文、捕获代际和稳定基址 | 加载者持有到所有依赖完成。换址可能只使捕获失效，修改实现内容须重新绑定 |

SSA 规定定义和使用关系。参数的类型可有 `?`，每次调用的实际值由 ABI 提供。类型本身不携带运行时版本，也不保证无别名。`@step` 中 `index` 引用一次调用内的宿主对象表，`@plan` 中的 `index` 串起事件依赖。两者都不能伪造 `!rsi.lease`。`rsi.site` 是稳定的语义路径，`%6` 之类的临时编号不能当作缓存键。

## 3. 真实路径与新增检查

```mermaid
flowchart LR
  I[HF 配置与权重] --> M[Program 和槽声明]
  M --> B[按契约和站点绑定]
  B --> G[帧与资源检查]
  V[当前只读快照] --> G
  G --> X[一次 @extend]
  X --> S[私有暂存与完成]
  S --> D[重新核对授权和决定]
  D -->|成功| C[逐序列发布全部槽]
  D -->|失败或取消| R[丢弃并安全回收]
  X --> W[实际函数返回和独立差分]
```

1. [导入](../examples/qwen35/hf_import.py) 先核对六份文件、权重名和 dtype。[model_ir.program](../examples/qwen35/model_ir.py) 生成未绑定的入口，`verify_model` 独立检查各层角色、舍入边界与接线。`PackedModel` 冻结配置，计算 Program 摘要。
2. [Plan](../examples/qwen35/plan.py) 从 `@plan` 取目标、站点和行数 guard。`packed_binding.build` 核对 Registry 条目并特化副本，`executor.lower` 在绑定时解析 SSA 到真实函数。传递给 `Engine.step` 的工作列表只含本轮数据。`@step` 顺序为 pack、acquire、invoke、stage、finish。
3. [Store](../examples/qwen35/state_ir.py) 校验当前视图，分页实现按同一 schema 物化历史。模型输出含按读出列表选取的预测和 48 个更新。6 层全注意力的 K/V 各延长 q 行，18 层 GDN 的卷积窗口和 FP32 矩阵同时替换。`Batch.stage` 校验数量、设备、类型、别名与完成。`Engine._finish` 收齐决定，`Batch.finish` 在交换前再次检查 view 和模型身份。本次新增了 Store 访问时的模型代际复核，未使用 Plan 的直接 Engine 路径也不能发布已经失效的模型结果。
4. [独立验收](../examples/qwen35/verify_revision.py) 在模型外记录函数实际返回和状态，而 [check_flow](../examples/qwen35/check_flow.py) 核验存档。新发行的检查程序不能代替独立重跑，单一摘要不能证明外部实现的数学语义。

### 3.1 同型参数和返回值

下列摘录来自真实 `@extend`。生成命令见第 6 节。省略的变量定义在同一函数内。

```mlir
%0 = call @embed(%arg0, %arg5) {rsi.site = "embedding"} : (tensor<?xi64>, tensor<248320x1024xbf16>) -> tensor<?x1024xbf16>
%148 = call @head(%147, %arg5) {rsi.site = "tied_head"} : (tensor<?x1024xbf16>, tensor<248320x1024xbf16>) -> tensor<?x248320xbf16>
```

新 [verifyResources](../compiler/rsi-opt.cpp) 检查 `qwen35.packed_extend@1` 的形参各自只有一个角色，标识非空且唯一。共享参数必须同时到达上述两个调用的权重位置。状态实参只到达对应层 mixer 的指定 lane，返回值必须来自该次调用的对应结果，名称、类型和更新方式一致。交换 `%arg331, %arg332` 的 K/V 或把两个层的窗口返回互换，普通类型检查仍然能通过，项目 pass 应给出 `state provenance mismatch`。把 GDN 的 `replace` 改为 `append` 应拒绝 `wrong state transition`。这项检查约束现有展开形式，新增融合若改变了边界必须有独立验证和新版本，不能悄悄绕过。

### 3.2 完成依赖

以下是 [plan.mlir](../examples/mlir/plan.mlir) 的实际末端和一个只改变 SSA 输入的反例。

```mlir
%d = func.call @event(%c) {rsi.site = "scatter", rsi.effect = "write.private"} : (index) -> index
%e = func.call @event(%d) {rsi.site = "complete", rsi.effect = "wait.stream"} : (index) -> index
%f = func.call @event(%e) {rsi.site = "resolve", rsi.effect = "consume.delta"} : (index) -> index
```

```mlir
// 非法片段，resolve 绕过了 complete。
%f = func.call @event(%d) {rsi.site = "resolve", rsi.effect = "consume.delta"} : (index) -> index
```

新 `verifyEvents` 验证 `plan.step@1` 的六个事件、实际相邻依赖、唯一消费和最终返回。拒绝漏等、错误 effect 与提前返回。该检查只证明模板的次序。已注册的 [stage_pair](../examples/mlir/stage-pair.mlir) 另由 ODS 生成真正的 `Read(CommittedState,view)`、`Write(TentativeState,lease)`，配套检查唯一写权和 delta。现行宿主 `synchronize` 才负责真实设备完成，不能把 `rsi.effect` 字符串或历史 Graph 轨迹当成完成证明。

## 4. 放置、兼容与失败

编译期校验 MLIR 类型、符号、静态角色、事件依赖和 ODS 效果。绑定期检查模型配置、目标、权重代际、来源、布局和实现域。调用前核对实际行数、设备、地址、页有效长度、代际、独占性与预算。提交前重新检查身份、完成和所有槽的共同右端点。发射前不匹配可以显式重绑兼容基线，发射后错误只能先隔离私有结果并等到安全回收。设备完成不可确认时停止使用对应 Store。取消改变 epoch，不能复用旧决定；已经发出的输出不可撤回。

数值规则沿用同设备、同实现约束和相同切分的严格逐元素检查，包含下一步续跑。整段与分块的差异单列。仅有相同 logits 不足以证明状态等价；仅有相同权重形状也不足以复用历史。缓存匹配至少核对模型、有效参数、切分、位置、数值和状态版本、布局及持有者。当前不允许用不同 Store 之间的相似指针替代兼容检查。

## 5. 替代方案和后续接口

把地址写进模型可以减少绑定步骤，但会让请求重排、换设备和重新捕获改变 Program 身份。只在宿主保存字符串会丢掉 SSA 和 verifier 的可检查性。因此复用模型形参与 ODS 效果，运行时只持有实际资源及授权。不为六个概念各造一个新类型。

后续异步执行必须把生产者的完成依赖传给所有消费者，记录最后读者与写者，重复完成通知不得再次发布。未来 PD 交接需要同时验证源和目的执行者的模型与有效参数、完整 48 槽、位置、切分、可见版本、布局转换及目的端完成确认。确认前源端保留引用，旧写权不得跨代重用。这里仅提出前置约束，未实现异步事件协议或状态传输。

## 6. 直接复核

按 [独立工具说明](../examples/mlir/README.md#构建独立的-rsi-opt) 构建 MLIR 21.1.8。`test_core.py` 在无 `RSI_OPT` 时会显式跳过 C++ 诊断检查。模型导出另需[固定快照](../examples/qwen35/README.md#复现)。

```bash
cmake --build build/native
ctest --test-dir build/native --output-on-failure
build/native/rsi-opt examples/mlir/plan.mlir --rsi-verify-program -o /dev/null
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_core.py
uv run --no-project --python 3.12 examples/qwen35/packed_model.py "$MODEL" --output build/model.mlir
build/native/rsi-opt build/model.mlir --rsi-verify-program -o /dev/null
```

[新增回归](../examples/qwen35/test_core.py) 对真实模型结构制造七种同类型或角色错误，逐项确认标准验证通过、项目验证拒绝。另在缩小模型完成暂存后使模型代际失效，核对一次调用、零发布、原视图和全部页回收。CTest 覆盖三种事件变体。旧 ABI 的默认权重、模型输出和执行顺序不变。
