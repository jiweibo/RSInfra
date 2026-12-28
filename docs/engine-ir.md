# RFC 0008 · 用 Engine IR 驱动同一份模型的四种执行方式

**可执行原型**　[Issue #5](https://github.com/jiweibo/RSInfra/issues/5) · [模型契约](model-ir.md) · [状态契约](state-ir.md) · [早期协议](model-state-engine-ir.md) · [未来服务语义](model-engine-ir.md)

[RFC 0010](scheduling.md) 将一步执行接入连续调度。

## 1. 一步执行的边界

本次验证一个具体问题。把新请求的多行 prefill 和已有历史的单行 decode 放进一次 `@extend` 时，是否仍能逐序列得到独立执行的所有状态和预测？仅比较最后一个 token 容易漏掉状态错误，只检查 `@select` 则不能证明模型主体共用了一次计算。

`engine.step@1` 规范一轮有限执行。调度者提供有序的 `Work(view, tokens)`、打包后的读出索引和可选决策函数。每段必须非空，同一序列本轮只出现一次。引擎根据 MLIR 组装帧，取得状态，调用同一个已绑定的 `@extend`，等待、拆分和提交。`Engine.step` 按成功发布的序列返回张量字典，序列内按读出列表的原始相对顺序排列。未读出仍提交的序列得到 `[0,V]`。被取消或丢弃的序列没有条目。

范围为一个同步宿主所有者、一个模型、CPU 或一张 GPU、没有 padding 的纯文本。保留原有 eager 基线，未接入 Graph、分布式、分页、并发服务、草稿模型或自动选型。这里不进行性能评比。

## 2. 可执行的 MLIR 与宿主 ABI

[engine-step.mlir](../examples/mlir/engine-step.mlir) 是运行时实际加载的模块。下列片段来自该文件。`!rows`、`!frame` 和 `!scores` 是标准 MLIR 类型别名。

```mlir
func.func @step(%work: index, %rows: !rows) -> index attributes {rsi.contract = "engine.step@1"} {
  %frame = func.call @pack(%work, %rows) {rsi.site = "pack"} : (index, !rows) -> !frame
  %lease = func.call @acquire(%work, %frame) {rsi.site = "acquire"} : (index, !frame) -> index
  %scores, %writes = func.call @invoke(%frame, %lease) {rsi.site = "invoke"} : (!frame, index) -> (!scores, index)
  %ready = func.call @stage(%writes) {rsi.site = "stage"} : (index) -> index
  %result = func.call @finish(%work, %frame, %scores, %ready) {rsi.site = "finish"} : (index, !frame, !scores, index) -> index
  return %result : index
}
```

`!rows` 是 `tensor<?xi32>`。`!frame` 按 [RFC 0006](model-ir.md) 的顺序包含五个向量，宿主以不可变整数 tuple 传递，进入模型时才物化张量。`!scores` 为 `tensor<?x?xbf16>`，在模型 ABI 上检查实际 R 和 V。宿主 `index` 只能引用本次调用私有表中的对象。它不携带地址，用户不能提交一个数值获取写权。State IR 仍以 `!rsi.view`、`!rsi.lease`、`!rsi.delta` 区分资源。`index` 的类型本身无法证明权限，因此还要检查静态消费顺序与运行时对象身份。

| 调用 | 约束与实际处理 |
|---|---|
| `@pack` | 按 `Work` 顺序平铺 token，计算当前和历史两套前缀和，依据各序列长度构造 positions，校验 `readouts`。所有动态值先验证后访问 |
| `@acquire` | 用同一工作列表和帧取得 [Store](../examples/qwen35/state_ir.py) 的一批写权。初始长度、版本与身份必须匹配，重复序列或写者立即失败 |
| `@invoke` | `rsi.entry = "extend"`，`rsi.model = "qwen35.packed_extend@1"`。消费本步预约，调用 `Batch.extend` 一次，由其打包 48 个槽并调用模型。模型内部在最后一次归一化之后选行 |
| `@stage` | 只接受本次 `@invoke` 的写入记录。按段追加 KV、复制 GDN 终态，校验不存在写入别名和缺槽，CUDA 等待本流完成 |
| `@finish` | 根据读出索引还原每个请求的预测，先收集和检查所有决策，再按序列发布完整状态或丢弃。真实提交使用 `host.finish`，另一个已验证的绑定 `host.discard` 强制全丢弃 |

[verify_step](../examples/qwen35/engine_ir.py) 检查单块、符号、导入白名单、签名、站点、每条 use-def 关系和唯一返回。普通 verifier 无法察觉把一个 index 换成另一个 index。交换 `%lease` 与 `%writes`、提前返回 `%work`、修改模型版本，分别报 `invalid ticket flow`、`expected exactly one resolution`、`incompatible model entry`。未知 schema 不降级。`rsi-opt` 另查 MLIR 和站点合法性。

绑定时复用 [executor.lower](../examples/qwen35/executor.py)，从 `func.call` 生成按 SSA 槽取值的宿主计划。运行时 `Engine.step` 只设置本次作用域并调用这个计划。改变 `@finish` 的实现绑定即可让相同输入在执行完整模型后不发布任何状态，[回归测试](../examples/qwen35/test_engine_ir.py) 验证此行为。用固定直线模板的代价是新增控制流时需升级验证器。与每请求装配 Python 计算图相比，MLIR 保留了静态调用、检查和后续 lowering 的共同入口。

## 3. 一个模型，四种帧

`PackedModel` 在运行前构建、验证并 lower 一次。`Engine` 同样只解析和绑定一次。存储复用由 `view` 决定。导入的权重表、模型符号和执行器在所有步骤之间保持不变。每步记录两份程序的摘要、段表、读出、实际调用次数、101 个站点的输入输出形状、48 个更新形状及每条序列的处理结果。独立旧执行器和 HF 只用于差分，不计入被测模型入口。

| 场景 | 本轮输入 | `segments` | `readouts` | 发布结果 |
|---|---|---|---|---|
| Prefill | 新请求 11 行 | `[0,11]` | `[10]` | 长度 11，返回第 10 行的预测 |
| Decode | 上一轮 greedy token | `[0,1]` | `[0]` | 11→12，再输入一次到 13 |
| Chunked Prefill | 同一请求先 8 行再 3 行 | `[0,8]`，`[0,3]` | `[]`，`[2]` | 0→8→11，再输入与整段路径相同的下一行 |
| Mixed Batch | 新请求 5 行，旧请求从 32 追加 1 行 | `[0,5,6]` | `[4,5]` | 5 与 33，下一步两条各输入 1 行 |
| Mixed Batch | A 从 8 追加 3 行，B 从 32 追加 1 行 | `[0,3,4]` | `[2,3]` | 11 与 33，各自续跑 |
| 重排 | B 在前，A 在后 | `[0,1,4]` | `[3,0]` | `positions=[32,8,9,10]`，仍按 A、B 的顺序取行 |
| 乱序重复或空读出 | 同样的 A、B | `[0,3,4]` | `[3,2,2,0]` 或 `[]` | 各段更新一次，重复索引不多写状态 |

对 3+1 案例，`tokens=[13,357,3618,279]`，`positions=[8,9,10,32]`，`past_splits=[0,8,40]`。模型只做一次 `[4] → [4,1024]` embedding。每层两次 RMSNorm、一次 mixer 调用、一次 MLP 调用和两次残差加法，合计 96 个层内调用点与 48 个 `arith.addf`。6 个 GQA 和 18 个 GDN 调用在各自内部遍历两段后拼回 `[4,1024]`，其他层间计算共享全部四行。末端从 `[4,1024]` 取 `[2,1024]`，用共享权重投影到 `[2,248320]`。每个 KV 更新为 `[4,2,256]`，每个 GDN 更新为 `[2,6144,4]` 和 `[2,16,128,128]`。一次宿主模型调用可以发射多个设备 kernel。

[run_engine.py](../examples/qwen35/run_engine.py) 提供简单 greedy 调度。`--chunk` 限制每段每步输入行数，提示尚未处理完时只推进历史。第一条请求开始生成后可加入第二条请求。前一条若已终止则第二条独自继续。生成 token 在下轮才成为模型输入。达到 EOS 或 `--limit` 即停止，最后一个已返回 token 可能尚未计入缓存长度。

## 4. 失败与可见性

`decide(item, scores)` 可返回本段右端点或 `None`，默认接受全部输入。决策函数用于同步策略，不得重入 `step`，不能提前对外发送结果。若取消 B，显式使旧 epoch 失效并返回 `None`。A 提交到 11，B 的 48 个原槽保持不变。下一步位置 `[11,32]`，B 用新 epoch 从原历史继续。若取消后仍试图提交旧结果，版本校验报 `stale decision`。无法确认设备完成时不复用对应存储。

决策异常、过期决策和缺少精确中间态的部分接受在发布前失败。上下文释放预留和临时表。试算 `[8,12)` 只保留两行时先拒绝，再从原视图执行 `[8,10)` 并输入修正 token。模型不会私自截断 GDN，详见 [RFC 0007](state-ir.md)。此实现无静默回退或自动改变切分。允许的明确恢复仅为调用方从有效快照重放。独立序列分别发布，未实现多请求间的原子事务。

## 5. 真实权重差分

[verify_engine.py](../examples/qwen35/verify_engine.py) 固定 `Qwen/Qwen3.5-0.8B` 的 [revision](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 与[测试提示](../examples/qwen35/reference.py)，使用其中第二、三条的 token。Python 3.12、Transformers 5.14.1、PyTorch 2.11.0、IREE 3.15.0，显式 BF16 权重和 FP32 递归状态。每条序列以独立的旧 `Executor` 缓存和 Transformers `past_key_values` 运行同样的已提交输入切分。比较 dtype、形状、有限值、逐元素相等与选中行的 greedy ID。旧执行器只提供末行预测，任意读出对照 HF 全行预测。所有 48 个状态都与两种参考逐槽比较，取消和丢弃则与调用前的独立副本比较。每个混合案例都再执行下一步。

CPU 与 H20 的 `model.mlir` SHA-256 均为 `4280a2653039643747783ef617b8720b6cd9c5cf46789eeaee87767bdda6aae3`，`engine.mlir` 均为 `413b5af74c49ccc9c87be8ef41be3b1ee58f66ce98523d14265aa695c59f4371`。每台设备各执行 36 步，含 3 次故意拒绝的步骤。每次完整验收有 45 次序列发布、6 次丢弃、38 行可见预测。3+1 案例两行 greedy ID 为 `[314,5926]`，重排后相同。新旧请求 5+1 的结果为 `[220,5926]`。同设备、同切分的参考检查最大绝对差均为 0。H20 使用 PyTorch 2.11.0+cu130、CUDA 13.0 和 Transformers 的 PyTorch GDN 实现。所有策略均绑定同一组原生 eager 实现。形状、导入或数值不满足条件就失败。

### 改变切分时的数值边界

同一提示的前 11 行一次计算和 8+3 分块分别对照各自的 HF 参考，两条路径再相互比较。这里不允许用跨切分的差异给同路径放宽容差。

| 设备 | 一次与分块的末行 logits 最大绝对差 | 固定下一输入后最大绝对差 | 不同状态槽 | 两条路径首个 greedy ID |
|---|---:|---:|---:|---|
| CPU arm64 | 0.1484375 | 0.15625 | 46/48 | 314，314 |
| NVIDIA H20 | 0.125 | 0.1328125 | 47/48 | 314，314 |

[explain_cut.py](../examples/qwen35/explain_cut.py) 单独用旧执行器采集前两层 GDN。CPU 上两条路径的归一化输入、窗口和 Q、K、V、beta、log decay 逐元素相同。固定这些投影输入，只在 `native.chunked` 内将一次计算切为两次并传入第 8 行后的矩阵，可以逐元素复现两种终态。第 0 层矩阵最大绝对差 `4.76837158203125e-7`，177620 个元素不同。该层读出经 BF16 舍入后相同，第 1 层则有 1 个 BF16 读出元素不同，经门控和输出投影后影响 13 个 mixer 输出元素。一次计算在同一块内处理 11 行，分块将前 8 行的历史先归约到 FP32 矩阵，再用它处理后 3 行，改变了衰减累积、三角求解和规约的浮点运算顺序。此例证明切分属于数值执行条件，不能据此推定所有 token 都相同。

H20 上以同样的控制实验核对第 0 层。只改变切分就能复现完整模型该层的矩阵差异，最大绝对差 `4.76837158203125e-7`，182858 个元素不同。该层已经有 2 个 BF16 读出元素不同、1 个 mixer 输出元素不同，后者最大绝对差 `6.103515625e-5`。因此从第 0 层开始就需区分设备与切分。要固定逐元素结果，Plan 必须固定已经验证的切分和实现。

两次干净 CPU 导出复现了相同的模型、状态、步骤和逐步记录。完整回归还覆盖了 66 项 Python 测试、5 组 BF16 数值检查、CTest 1/1 与 23 个预期拒绝诊断。另在两端的记录副本中分别篡改程序摘要、入口次数、站点、槽形状、槽数、误差、取消后长度与读出列表，离线审计逐一拒绝。

## 6. 复现、证据和迁移

按[快照与环境说明](../examples/qwen35/README.md#复现)设置 `MODEL`。下面的验证使用新目录。前两条无需权重，`RSI_OPT` 指向按[独立工具说明](../examples/mlir/README.md#构建独立的-rsi-opt)构建的 MLIR 21.1.8 工具。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" bash examples/check.sh cpu
ctest --test-dir build/native --output-on-failure
uv run --no-project --python 3.12 examples/qwen35/run_engine.py "$MODEL" \
  --prompt '请只用一句话回答：中国的首都是哪里？' --prompt '1+1 等于几？' --chunk 16 --limit 3
uv run --no-project --python 3.12 examples/qwen35/verify_engine.py "$MODEL" --device cpu --output build/engine-cpu
uv run --no-project --python 3.12 examples/qwen35/explain_cut.py "$MODEL" --device cpu
python examples/qwen35/check_engine.py build/engine-cpu --rsi-opt build/native/rsi-opt
```

在已配置且仅暴露一张已分配 GPU 的环境中执行以下命令。生成的目录可以复制回具有 `rsi-opt` 的主机复核。

```bash
python examples/qwen35/verify_engine.py "$MODEL" --device cuda --output build/engine-gpu
python examples/qwen35/check_prefix.py "$MODEL" --device cuda
python examples/qwen35/explain_cut.py "$MODEL" --device cuda
python examples/qwen35/check_engine.py build/engine-gpu
```

`model.mlir` 是被执行的 packed 程序，`engine.mlir` 是已绑定的步骤来源，`state.mlir` 是可检查的存储边界，`results.json` 记录逐步证据。离线 [check_engine.py](../examples/qwen35/check_engine.py) 核对文件摘要、调用、形状、生命周期与数值记录，不能从摘要重新证明浮点计算。真实计算须重跑 `verify_engine.py`。[缩小模型测试](../examples/qwen35/test_engine_ir.py) 还覆盖了改变 B 的历史和输入后，A 的输出和全部状态仍相同。该扰动测试与真实模型逐序列参考分开。

当前只支持受信任的模块和适配器。兼容的实现可以在同一签名下替换调用目标，必须重新证明读写范围、完成规则和实际数值。若改为异步多步、分支接受或多设备协作，需要为依赖、完成、冲突检测和发布升级契约。不能把已有的单请求 Graph 计时或本实验的调用次数当成混合批性能收益。
