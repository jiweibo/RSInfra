# RFC 0011 · Execution Plan IR 的绑定、寿命和重放条件

[RFC 0020](cuda-plan.md) 在原绑定与存储协议内增加 `graph.prepare@1` 和 `graph.submit@1`。本文的 `capture_trace` 仍只生成宿主轨迹。

[RFC 0017](streams.md) 增加可选 `engine.streams@1`。Plan 绑定实际流和完成依赖，原 `plan.step@1` 继续用于静态资源检查和守卫。

[RFC 0015](core-contracts.md) 直接检查事件依赖。[RFC 0016](multi-lora.md) 的动态参数实现使用独立的契约和 eager 绑定，禁止复用这里的单行 Graph 轨迹。

关于 v1 的站点检查，下文保留初版设计。[RFC 0014](binding-evidence.md) 已将第 0 层 MLP 的 Registry 选择接入特化后的实际派发，新增真实返回和候选产物核对。七段 Graph 依旧只作轨迹验证。

**P1 规范、可执行守卫与轨迹参考**　[Issue #7](https://github.com/jiweibo/RSInfra/issues/7) · [公共接口和页布局](storage.md) · [轮次表](scheduling.md) · [实现选择](mlir-model-compiler.md) · [原有单行 Graph](qwen35-decode.md) · [缓存与推测验收](prefix-spec.md)

## 1. 哪些决定可以复用

Program 固定语义和权重角色，调度器每轮确定工作集合，Plan 在两者之间将一个已验证的程序绑定到具体实现、存储和执行依赖。只按模型名或行数缓存捕获结果会漏掉权重、地址、生命周期和有效历史的变化。v1 验证一个实际 MLP 调用点、整个步骤的效果次序、一个有限工作区与一个单行 Graph 特化。没有新增 CUDA 捕获后端、内存分配器或自动调优器。

| 对象 | 字段与单位 | 何时改变 |
|---|---|---|
| Program / Engine | 两份 MLIR 的内容摘要、`@extend` 与 `@step` 的已绑定入口 | 重新导入或重新绑定，原计划失效 |
| Plan | `plan.step@1`、目标族 `torch`、实际设备、布局 `storage.scatter@1`、计划与存储规则摘要 | 目标、实现、效果或 ABI 改变时重建 |
| Registry 选择 | `(contract, site, symbol, target, rows) → implementation id` | 固定经过验证的 native 叶子，按真实 T 再查适用域 |
| scratch | 空间、字节偏移、字节数、事件寿命 `[begin,end)` | 绑定时验证，基址由运行时给出 |
| capture | 捕获代际、完成状态、页表和工作区基址、页池与每个参数的实际 `data_ptr` | 地址迁移或捕获配方变化后重新捕获 |
| 每次调用 | `T,B,R,max(c+q)`，实际 ID、位置、页表内容、版本、读写租约 | 来自当前 `Work`，不写回模型或永久计划 |

`Plan` 通过对象绑定同一个 `PackedModel` 和 `PagedStore`。外部权重只允许来自锁定 revision 的只读加载或明确的测试 fixture。修改参数内容必须创建新模型代际。原地恶意修改不会被指针比较发现。设备流由单线程宿主拥有，异步跨流捕获和外部驱动兼容性留待后续。

## 2. 从调用点绑定到分派

[Model IR](model-ir.md) 已含如下调用。MLP 的三个权重次序和舍入规则由模型验证器固定。

```mlir
%6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
```

[plan.mlir](../examples/mlir/plan.mlir) 将稳定站点、声明和实现放在真实步骤的 dispatch 记录中。下列为可检查文件的摘录。额外的 `rsi.*` 字段是由计划绑定器验证的元数据。

```mlir
%c = func.call @event(%b) {rsi.site = "dispatch", rsi.effect = "produce.updates",
    rsi.bind = "decoder.layers[0].mlp", rsi.impl = "torch.mlp", rsi.symbol = "mlp",
    rsi.operator = "qwen35.packed.mlp@1"} : (index) -> index
%d = func.call @event(%c) {rsi.site = "scatter", rsi.effect = "write.private"} : (index) -> index
%e = func.call @event(%d) {rsi.site = "complete", rsi.effect = "wait.stream"} : (index) -> index
%f = func.call @event(%e) {rsi.site = "resolve", rsi.effect = "consume.delta"} : (index) -> index
```

[bind_plan](../examples/qwen35/plan.py) 解析真实 Model IR，要求该站点唯一且确实调用 `@mlp`。查询原 [Implementation Registry](../examples/mlir/framework.py) 的 `matching`，核对符号、目标 `torch-cpu` 或 `torch-cuda`、行数、实现和 native 类型。默认注册的条目来自已有的 `@mlp` 外部声明。预绑定与新请求都必须命中；缺少候选就拒绝派发。当前只允许确认与原适配器一致的实现，没有静默替换后端或重新生成整模。其余站点仍受 RFC 0006 的绑定验证。

## 3. 内存和依赖验证

本轮演示的三块 scratch 以四个 BF16 hidden 行为容量样例，每块 `4×1024×2=8192` 字节。它表达一个计划片段，不能用于估计整模峰值。KV、GDN、模型参数、分数和原生库内部临时存储各有自己的寿命。

| 事件序号 | 输入和效果 | 输出依赖 |
|---|---|---|
| 0 reserve | 检查快照并取得写权 | 独占页与固定替换区的所有权 |
| 1 gather | 只读 view 及页表，填入连续历史 | 必须在模型读取前完成 |
| 2 dispatch | 读取帧、历史和权重，产生 logits 与更新 | 每个模型站点一次，不能覆盖活跃输入 |
| 3 scatter | 将更新写到私有预留区 | 此时尚无新可见版本 |
| 4 complete | 等待所有相关写入 | 成功后才可处理 pending |
| 5 resolve | 每序列一次消费，提交或丢弃 | 提交后暴露新版本，读者退出后才可回收 |

`input` 占 `[0,8192)`，寿命 `[0,3)`。`hidden` 占 `[8192,16384)`，寿命 `[1,4)`。`staging` 在 `[3,5)` 复用 `input` 的字节。绑定检查设备空间、256 字节对齐、整数溢出、最小生存期和两个半开区间是否同时重叠。得到工作区上界 16384 字节。张量执行仍由 PyTorch 管理其实际临时分配，尚未把上述切片交给其分配器。

事件以 SSA token 串行传递，必须恰好一次消费。它为依赖提供保守全序，避免在尚未证明无别名时重排。`@event` 是轨迹记录的外部签名。绑定器检查逐边的实际来源、事件效果和最终返回，不从字符串属性推断真实设备副作用。正式状态效果仍由 RFC 0007 的类型与 `MemoryEffectOpInterface` 表达。本版没有实现并行 DAG 复用。

表中的事件描述强制依赖，不能当作 profiler 时间线。`Batch.__enter__` 会在分配私有页之前先固定并读取只读快照，`extend` 在取得全部写权后复核原 view 并打包模型输入。这些只读检查可能多次 gather。`Plan.traces` 记录验证后的事件模板，实际页写和发布另由 `PagedStore.events` 记录。临时区的字节布局仅做绑定检查，设备真实分配由 PyTorch 管理。

## 4. 捕获、失效与安全回退

[守卫](../examples/mlir/plan.mlir) 是标准 `arith.cmpi` 和 `arith.andi`，绑定为可执行的 `@guard`。当且仅当 `T=B=R=1`、`max(c+q)≤64`、基址稳定、捕获已完成且同代、布局满足捕获约束，才允许单行轨迹。还必须满足当前模型和计划身份、布局语义以及候选适用域。捕获只能在没有在途写者时登记。若实现真的捕获 CUDA Graph，应在私有状态上预热和捕获，并维持输入、输出和中间区地址。不能用补齐后的规约代替 6 个 attention 的实际长度。

| 变化 | v1 结果 | 处理 |
|---|---|---|
| 同一页表基址，更新页号、位置或有效长度，仍满足桶 | `trace-replay` | 先更新内容并确认可见，记录 7 个 segment 和层 3、7、11、15、19、23 的 6 个动态 context |
| 页表、工作区、池或权重基址移动 | `address-changed` | 原捕获不能复用，适配器仍兼容时可 eager，再以新基址捕获 |
| 捕获未完成或代际不同 | `not-captured` | 不使用旧捕获 |
| 多段、空读出或容量 65 | `shape-or-capacity` | 使用可处理实际形状的 eager 计划 |
| 仅捕获布局不兼容 | `graph-layout` | 保持相同逻辑布局，走兼容 eager |
| 模型、程序、存储 ABI 或 Registry 不匹配 | `stale plan` 或 `unavailable implementation` | 发射前拒绝并要求重绑，不能借 eager 绕过语义检查 |
| 已进入实际执行后报错 | `abort` | 不捕获重试。等待安全完成，丢弃未提交值，检查基础版本后由上层显式恢复 |

真实工作由 `Plan.step` 在检查完成后调用既有 `Engine.step` **一次**。`graph_trace` 是事件解释结果，`backend` 记录实际的 `torch-eager`。表和 scratch 的地址在轨迹中使用可替换的标识符，池与参数使用实际地址，原始地址不写入结果文件。第 11 轮 3+1 走形状失配，第 12 轮 C 单行可命中。将 C 的表基址移动再请求同一计划，会改走地址失配路径。捕获仅作解释，不应据此宣称运行过 CUDA Graph。原 [单序列 Decode](qwen35-decode.md) 的真实七段捕获是历史证据。

## 5. 复现、负例与演进

```bash
build/native/rsi-opt examples/mlir/plan.mlir --rsi-verify-program -o /dev/null
uv run --no-project --python 3.12 examples/qwen35/test_plan.py
```

[四项测试](../examples/qwen35/test_plan.py) 检查真实站点绑定、守卫、同输入分支的 trace 命中与失配、48 槽相等、布局、容量和基址变化。删除完成依赖、缩短寿命、同空间活跃范围重叠、缺候选和站点错误会被拒绝。散写后注入失败时检查一次调用、零发布和释放预留。选择有限模板便于判定依赖完整性，代价是尚不支持任意并行重排。增加真实捕获、复用实例或更多特化时需要升级版本和验证实际地址、生命周期及每次分派的命中证据。
