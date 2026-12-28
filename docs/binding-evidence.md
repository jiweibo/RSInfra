# RFC 0014 · 从权威声明到真实调用和可重放的验证

**P1，修订已实现**　[Issue #11](https://github.com/jiweibo/RSInfra/issues/11) · [冻结评审与附录 C、D](ir-architecture-review.md) · [P0 发布判据](rule-publication.md) · [模型](model-ir.md) · [存储](storage.md) · [计划](execution-plan.md) · [Agent](qwen35-rsi.md)

## 1. 为什么要区分 Program、绑定与命中

在评审冻结的 `2e5634b` 上，给 `Plan` 一个 ID 相同且源为 `module {}` 的条目，运行仍会调用 24 次原 MLP。只改借入配置的 `rope_theta`，旧前缀仍命中，缩小模型的 logits 最大绝对差为 0.50390625，41 个状态槽不同。原验收只比较了一部分声明和事件。这些都是隔离副本复现的反例。它们不说明已经发生生产事故，也不能推出未测的并发场景安全。

这次保持相同的 `@extend`、一步调用和状态提交单位。需要变换的部分仍是 MLIR 函数、符号及 SSA 值，版本和资源实例由宿主持有。只允许两种经验证的原生 MLP 和已有的受限 GDN 候选，暂不支持任意外部源码、自动运行陌生二进制、多设备协同和在线发布。

```mermaid
flowchart TD
    H[固定 HF 配置与权重代际] --> M[不可变模型 Program]
    H --> S[有序状态槽 schema]
    S --> M
    S --> O[State ODS 投影与独立检查]
    S --> P[宿主物理布局]
    L[storage.layout 与行数域] --> P
    L --> Q[调度额度]
    R[Registry 的版本、来源和 ABI] --> B[特化调用点，生成绑定副本]
    M --> B
    P --> B
    Q --> G[发射前守卫]
    B --> G
    G -->|合法| E[一次 Engine 调用]
    G -->|拒绝| N[保留旧计划或显式重绑]
    E --> A[捕获真实函数返回与状态]
    A --> V[独立参考、提交判据与证据归档]
    V -->|重放| R
```

| 对象 | 定义方 | 消费方及校验责任 |
|---|---|---|
| 入口、权重键、数值常量和共享关系 | 导入器、[model_ir.program](../examples/qwen35/model_ir.py) | `verify_model` 用族约束重查站点、SSA 和类型；Plan 不重写原 Program |
| 层、角色、更新方式、形状尾部与 dtype | `model_ir.schema(c)` 的有序 `Slot` 元组 | 生成模型状态参数和返回属性、`stage_module`、运行时 shape、页池 bank 及发布方式。错误角色或类型在各边界单独拒绝 |
| 页宽与 K/V 物理顺序 | `storage.layout@1` | `PagedStore` 派生池、地址检查、预留与 COW。调度读同一页宽，独立复算额度 |
| 算子、版本、站点、目标和适用行数 | `Implementation` 与已批准原生目录 | 生成签名、域属性和目标。绑定验证声明、来源和唯一调用点，执行前及实际适配器再查真实 T |
| 快照、页、代际、在途授权 | Store、Session 和 [RFC 0013](rule-publication.md) | 动态对象在宿主管理，配置或版本失效时拒绝旧授权 |
| 真正执行的函数和返回值 | 运行时适配器、独立的调用观察器 | 记录只保存可审计字段。重放重新编译或绑定并调用，不能凭 `selected` 判成功 |

## 2. 实际派发与兼容迁移

[计划声明](../examples/mlir/plan.mlir) 的 `dispatch` 仍以 `rsi.bind` 选站点。默认实现 `torch.mlp` 是沿用的兼容 ID，算子契约为 `qwen35.packed.mlp@1`。新的 `torch.mlp.up_first@1` 先计算 up 投影，再算 gate 和 BF16 SiLU。两者均使用原 gate、up、down 权重及相同舍入边界，返回独立 BF16 张量，没有状态写权。转换前第 0 层和其他层共享 `@mlp`。

```mlir
%6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
```

只把 `dispatch` 的 `rsi.impl` 改为替代 ID 后，CPU 实际产物 `bound.mlir` 的对应摘录如下。函数体和声明之间的其他操作省略。设备绑定另生成 `torch-cuda` 声明。

```mlir
%6 = call @mlp_selected(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
func.func private @mlp_selected(tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16> attributes {rsi.artifact = "40ea2d8de7e66976261704c4849061b2409eaa85b585bbbb8576c28997942cdf", rsi.contract = "qwen35.packed.mlp@1", rsi.impl = "torch.mlp.up_first@1", rsi.native, rsi.rows = array<i64: 1, 2, 3, 4>, rsi.selected_site = "decoder.layers[0].mlp", rsi.target = "torch-cpu"}
```

1. [generate](../examples/qwen35/packed_binding.py) 从真实 `@mlp` 类型建立独立模块，固定目标、适用域、站点和原生函数源码摘要。`rows=None` 对应空的 `array<i64>`，表示本身不限制 T，仍须满足帧的全部约束。有限域以严格递增的正整数表示。`{2,4}` 只接受两行或四行，禁止用 Python bool 冒充行数。默认替代域 `{1,2,3,4}` 覆盖本次工作负载。
2. `Registry.matching` 检查实际 `(contract,site,symbol,T,target)`。[build](../examples/qwen35/packed_binding.py) 将候选与可信定义完整比较，调用现有 `materialize` 验证 MLIR，克隆并重定向唯一站点，保留其余 23 个调用。闭合的可信目录要求精确来源与 ABI，未审核的等价源码也会被拒绝。允许任意字符串调用 Python 或只检查一个同名 ID 都无法保证来源。
3. `executor.lower` 将特化符号连接到匹配 ID 的实际函数。`Plan.step → Engine.step → Batch.extend → PackedModel.extend` 显式传递这份计划私有的可调用对象。模型的默认 `_execute` 保持不变。适配器返回后，运行时核对 dtype、shape、device、输入无重叠以及实际返回对象是否正好是该 SSA 站点看到的对象。`Plan` 在每个决定回调返回后、发布开始前再次核对身份，防止已经完成私有写入的旧版结果越过换版。失败中止本次尝试。没有写后自动回退。
4. [C++ 验证器](../compiler/rsi-opt.cpp) 拒绝错误的特化站点、行数域和不完整声明；Python 另查设备、具体签名和真实实现。对旧的 `qwen35.linear_attention@1` 单行展开，`DECODE_ROWS` 是生成和宿主键的来源，`decode_key` 核对 `rsi.rows`。旧版 D 的 `1→2` 修改现在同时被绑定器与独立 pass 拒绝。未展开的普通入口继续支持多行。单请求历史候选和 packed 目录分别验证，不能交叉使用旧的目标标签作为硬件命中证明。

## 3. State 和存储的有效表示

逻辑状态由模型配置中的 `layer_types` 驱动。每个槽声明层、角色、`append` 或 `replace`、形状尾部和元素类型。K、V 以 `[L,heads,dim]` 读取、以 `[T,heads,dim]` 更新。卷积和递归以序列数 B 为首维整槽替换。角色名从声明派生，更新模式不再查字符串后缀。族验证仍独立检查 GQA 形状和 GDN 的 FP32 递归契约。固定 Qwen3.5 的 [ODS 检查](state-ir.md) 与独立参考继续使用受检模型的确切层序，不能反过来决定宿主怎么存储。

原来 `@reserve`、`@offset`、页池、复制守卫及调度各自假定页宽 4。现在 [storage.mlir](../examples/mlir/storage.mlir) 公开如下唯一的布局入口。

```mlir
func.func @page_rows() -> index attributes {rsi.contract = "storage.layout@1", rsi.bank_order = "kv"} {
  %n = arith.constant 4 : index
  return %n : index
}
```

`@reserve` 与 `@offset` 直接调用此符号。`schedule.grant@2` 新增一个 `index` 输入 `page_rows`，由已绑定的 Store 传入。`@read_count` 保持 `@1`。旧版 `schedule.grant@1` 应随存储模块一起迁移，禁止在缺少布局定义时猜测默认宽度。以 8 行、`rsi.bank_order="vk"` 为例，在 `mlir-opt --inline --canonicalize` 后，访存等价于以下核心计算。

```mlir
%c8 = arith.constant 8 : index
%0 = arith.divui %arg1, %c8 : index
%1 = arith.remui %arg1, %c8 : index
%2 = memref.load %arg0[%0] : memref<?xindex>
%3 = arith.muli %2, %c8 : index
%4 = arith.addi %3, %1 : index
%5 = arith.muli %4, %arg2 : index
```

相同页宽同时决定 `(c mod page_rows)`、预留开销、物理 shape、写时复制、回收和 `memref.copy` 目标复算。物理 V 可先于 K，逻辑返回顺序保持 K、V。9 行输入的 8 行页配置只预留 2 组页，位置 8 落在第二页第 0 行。逐 bank 拷贝和重组后，48 槽必须与相同切分的连续实现一致。运行时拒绝页宽、bank 顺序、容量和实际池 stride 冲突的绑定。

```mermaid
flowchart LR
  M[模型 48 个结果] --> A[Batch.stage 宿主检查]
  A --> P[私有物理页及固定替换区]
  P --> F[当前流完成]
  F --> D[按序列发布或丢弃]
  S[相同 schema] --> O[生成 @stage]
  O --> V[rsi-opt 验证权限和效果]
  S --> A
  L[地址 SSA 与 MemRef] --> P
```

State 的 ODS 投影仍由独立工具检查。标准 MemRef 的子集实际解释为 `narrow/copy_`，张量可以在 CPU 或 GPU。注意力读取 gather 后的连续历史。尚未通过通用 conversion pass 将 `rsi.stage_pair` 直接编译成设备写入，也未实现原生分页 attention。

## 4. 快照兼容性与 Graph 边界

`PackedModel` 构造时递归冻结配置，将字典变为只读映射，列表变为元组。MLIR 导出、RoPE 和归一化适配器捕获同一份冻结值。原加载器对象随后改变不会修改旧模型。等价配置再导入可获得相同 Program 摘要，另一份模型实例仍有独立的 Store 和授权。改变 theta 的新程序会获得不同摘要。旧前缀只在原来不变的模型代内有效。

| 变化 | 判定与处理 |
|---|---|
| 模型代次、权重对象或存储地址、已有版本计数变化 | `check_identity` 拒绝旧绑定。官方加载器在 `inference_mode(False)` 内构造权重以获得普通版本计数。对外部 inference tensor、裸指针或 `.data` 写入不提供篡改检测，受信任的加载者必须保持不可变并显式换代 |
| 模型、步骤、计划、布局摘要、具体绑定或 Registry 内容变化 | `Plan.validate` 在缓存查找和派发前拒绝。版本包含真实执行对象，保守限制在相同进程、相同计划生命周期 |
| 请求 token、位置、状态契约、切分或数值策略不同 | `Session.identity` 与精确前缀匹配共同决定是否复用，缺少末行预测不能试算。相同字符串或相同 ID 不能绕过完整检查 |
| 页表内容变化但捕获基址稳定 | 更新动态内容，单行轨迹还须满足容量、布局、ready 和代际条件 |
| 仅捕获条件失配 | 记录失配并执行兼容 eager。语义绑定失效时直接拒绝，不能借此跳过检查 |

`plan.mlir` 的 `@guard` 由 `Rules` 执行。`@event` 的 SSA 依赖及 `[begin,end)` 工作区间由绑定器验证，`graph_trace` 仅解释七段和六处动态 context。实际 CUDA 测试执行 PyTorch eager 和页拷贝，`backend="torch-eager"`。真实七段 Graph 仍是 [DecodeSession](../examples/qwen35/decode_graph.py) 的旧单请求路径。要把本计划接到设备捕获还需真实固定地址分配、流与事件管理、私有预热、动态岛桥接、捕获实例失效和设备节点验证。当前没有执行这项转换。

## 5. 验证协议与独立重放

### Packed 站点

`rsinfra.flow.v2` 归档 `model.mlir`、`binding.mlir`、`bound.mlir`、四份运行规则和 `flow.json`。生成声明和绑定副本从可信模块派生。每次执行另外以 Python 返回事件统计 `native.mlp` 与 `up_first` 的实际 Tensor 返回，独立于 `Plan.traces`。缩小模型还比对投影权重地址，确认第 0 层真正改变、其余层保持不变。真实权重逐次核对选中行、greedy ID、48 个槽与下一步，参考为同设备同切分的 HF 和独立单请求执行器。测试把剖析器限定到实际调用并恢复原来的 hook，它不能证明具体 CUDA kernel 或测量性能。

[离线检查](../examples/qwen35/check_flow.py) 固定 #6 的模型身份，从受信任的文件重算 native 源码摘要，独立重建本次固定形状的专用声明和唯一改写，逐项核对 101 个站点、形状、视图 epoch、版本、槽与真实返回。旧 `flow.json` 缺乏这些字段，只能用冻结版本作历史复查。新检查器拒绝将其视作已验证 v2 记录。`verify_flow.py --replay` 先审查旧记录，再以当前可信代码重建并执行，逐字段比较。记录不能用作任意代码加载器或取代重新运行。

### 单请求 Agent

[RSI Agent](../examples/qwen35/rsi_agent.py) 继续用已批准的提案和 Transform 生成 GDN 候选。`rsinfra.experiment.v2` 将生成源码、变换、构建产物、绑定模块和运行证据关联。验证时独立观察 IREE 包装函数的双输出返回，逐层记录真正经过的 18 个 GDN 调用，核对实际绑定计数、完整状态、输出和候选拒绝后的基线。计数只在函数成功返回后增加。计时与观察分开，只有通过结构与数值验证才可计时。旧的受控门槛测试仅验证切换逻辑，不能作为速度结论。

审计时使用固定相对目录，核对原提案、payload、VMFB 内容、dispatch 及绑定摘要，检查回退不能获得候选成绩。重放只从规则重新构建，绝不执行记录中的二进制。编译器会在构建中写入目录位置，跨目录 VMFB 的原始字节可能不同。每份归档各自要求 VMFB 与本次摘要一致，跨构建另比对变换、稳定的 dispatch MLIR、绑定、真实返回、状态与预测证据。摘要检验不能证明任意外来归档可信，仍需独立实跑。旧版成功测量不能作为新验证的晋升依据。

## 6. 逐反例验收矩阵

| 冻结版的反例或假设 | 本轮检查 | 预期 |
|---|---|---|
| 空 body 仍能命中默认实现 | 注入 `module {}`、错误 ABI、站点、目标、ID 或源码 | 发射前拒绝，重新绑定基线才发生 24 次默认返回 |
| 只修改注解无法切换 callable | 从同一模型绑定两种声明，独立观察实际返回、权重和下一步 | 默认每次 24 次，替代每次 1 次新实现及 23 次原实现 |
| 行数注解 1 改 2 仍单行派发 | 旧单行绑定与 `rsi-opt`，新 `{2,4}` 域的请求 | 旧注解冲突被拒绝。新域不接收一行，二行可执行 |
| 修改一处页宽或模式漂移 | 8 行页、VK 排列、内联前后、矛盾的运行时页宽和槽模式 | 逐槽与连续路径相同，冲突被拒绝 |
| 改借入 theta 后旧键仍命中且 41 槽变化 | 借入配置、冻结配置、等价与改变配置重建、权重写入和代次失效 | 旧执行保持一致，原模型仍可用自己的历史。改变语义须重建，旧授权不能越代 |
| 第 11 步换成层 24 或 B 的 epoch 变 123 | 篡改站点、代次、返回或绑定，重算错误绑定文件摘要 | v2 检查拒绝，独立重放必须能重建原始记录 |
| 发射后、发布前改变 Registry | 在决定回调中替换实际条目的来源 | 报 `stale plan`，调用一次，原快照和页数保持，再次使用必须恢复兼容绑定或重新绑定 |
| 同 ID 异产物、回退冒充实调 | 修改 VMFB，或篡改返回、站点、层、选择、槽数并重算记录摘要 | 拒绝归档；合法负例明确记录基线返回，不记为候选执行 |

## 7. 本次验收记录

实测固定 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`、Python 3.12、PyTorch 2.11.0、Transformers 5.14.1、IREE 3.15.0。H20 使用 CUDA 13.0。模型 SHA-256 `4280a2653039643747783ef617b8720b6cd9c5cf46789eeaee87767bdda6aae3`，Engine SHA-256 `413b5af74c49ccc9c87be8ef41be3b1ee58f66ce98523d14265aa695c59f4371`。两者与 #6 和 #8 相同。绑定副本还包含各自设备、候选 ID、行域和源码摘要，不能跨设备直接使用。

| 设备与实现 | `bound.mlir` 摘要前缀 | 每次 18 轮中真实 MLP 返回 | 同切分结果 |
|---|---|---|---|
| CPU，原生基线 | `e8db61b29259` | 原函数 384 次 | 所有已发布状态与预测一致 |
| CPU，up_first 及其重放 | `d6c7d802a33c` | 每次替代 16 次，原函数 368 次 | 同上，重放逐字段相同 |
| H20，原生基线 | `649cb18bdba0` | 原函数 384 次 | 同上 |
| H20，up_first 及其重放 | `81f3667fbdb5` | 每次替代 16 次，原函数 368 次 | 同上，重放逐字段相同 |

每次 18 轮包含 16 个调度步骤、15 次序列发布、两次延期和一次额外的 B 只读续跑。额外探针不计入上表站点统计。第 11 轮打包 3+1 行，取消 B 后只发布 A，C 后续试算 4 行接受 2 行，重放修正 ID 为 16，最后回收 13 页。与 #8 归档逐字段对照，原有计算、队列、页事件、状态验收和调用记录一致，`traces` 增加绑定和实际返回字段。另跑第二条 36 步连续存储路径，各设备与原参考核对，包含 45 次序列发布、6 次丢弃。独立负例在两台设备重现错误试算拒绝、无票据拒绝、写后失效与延期取消后 B 单次提交，再核对 A、B 的下一步和 48 槽。非默认页宽和非法方言变体在 CPU 上验证。

**切分差异单列。** 同样 11 个输入改成 8+3 的末行 logits 最大绝对差为 CPU 0.1484375、H20 0.125，固定下一输入后的差分别为 0.15625、0.1328125。两条切分各自比较相同切分的独立参考均逐元素相同，未调整容差。旧数据只用于版本对照。

**独立 CPU Agent 实验。** `counterexample` 因 FP32 舍入差异、`key32` 因生成两个 dispatch 定义被拒绝，各在独立验收步观察到 0 次候选返回和 18 次拆分调用。`head4` 的包装函数返回 18 次，三条 HF 提示和 96 步连续回归通过。两轮真实配对测量均未晋升，子图胜数为 0/32、0/32，单步胜数为 5/12、8/12。机器同时运行其他正确性工作，本次只用于复核准入行为，不作稳定性能排名。独立重放 `reproduced=true`。两次 VMFB 字节摘要不同，各自归档的摘要核验通过，稳定的 dispatch MLIR 和验证结果相同。另用 10 组 packed 记录变体、7 组 Agent 变体检查拒绝行为。没有用受控样本替代真实计时。

## 8. 复现

从仓库根目录按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)重新编译独立工具。按[模型说明](../examples/qwen35/README.md#复现)准备固定快照。输出目录每次使用新名称。CPU 入口无需 CUDA。GPU 命令仅在已有依赖和获分配单卡时执行。

```bash
cmake --build build/native
ctest --test-dir build/native --output-on-failure
MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt" bash examples/check.sh cpu
uv run --no-project --python 3.12 examples/qwen35/verify_revision.py "$MODEL" --device cpu --output build/revision-cpu
python3.12 examples/qwen35/check_flow.py build/revision-cpu/candidate --rsi-opt build/native/rsi-opt
python3.12 examples/qwen35/check_evidence.py --flow build/revision-cpu/candidate
python examples/qwen35/verify_revision.py "$MODEL" --device cuda --output build/revision-gpu
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" --output build/agent
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" --replay build/agent/experiment.json --output build/agent-replay
uv run --no-project --python 3.12 examples/qwen35/check_evidence.py --agent build/agent
```

`verify_revision.py` 依次运行真实负例、两种 18 轮记录、一次从头重放以及原 36 步路径。若只运行一项，可用 `verify_flow.py --implementation torch.mlp.up_first@1`，重放时追加 `--replay` 指向先前候选目录。`check_evidence.py --agent` 的控制实验需要有一项通过数值验证并进入计时的候选。硬件或编译器不支持时，拒绝原因必须单列。
