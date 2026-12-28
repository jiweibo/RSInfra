# RFC 0017 · 从 SSA 数据流到设备完成与回收

[RFC 0018](transfer.md) 在源端完成后导出逻辑状态，在目标端重新分配和确认设备写入。事件与流只在各自执行者内有效。

**第二组 P0，可选入口 `engine.streams@1`**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [核心契约](core-contracts.md) · [动态参数](multi-lora.md) · [Plan](execution-plan.md) · [状态](state-ir.md)

## 1. 何时才可以交付下一步

以长度 3 的请求追加一个 token 为例。读出前三行 K/V 后，调用者已经持有张量对象，可以立即把它传给下一条 `func.call`。若复制指令仍在 `s0` 排队，`s1` 上的注意力还不能安全地读这些字节。类似地，私有页表已经建好只说明有了存放更新的位置。宿主必须等复制完成并确认权限，才能交换当前视图、输出 logits 或复用旧页。

本版本保留一个宿主所有者，每个 Engine 同时至多一个步骤。内部可以异步提交到一个或两个设备流，`Plan.step` 仍等到决定完成才返回。设备 API 的成功返回、结果 tensor 的构造和实际完成是三个独立事实。

```mermaid
flowchart LR
  P[Plan 绑定目标和站点] --> E[Engine 解析并降低 step]
  E --> A[s0 读已提交页并保留写权]
  A -->|lease 和 read 事件| M[s1 执行一次 extend]
  M -->|writes 和 done 事件| W[s0 写私有页及固定槽]
  W -->|pending 和 stored 事件| J[host 等待并核对]
  M -->|scores| F[host 逐序列决定]
  J --> F
  F -->|允许| V[交换完整视图并返回分数]
  F -->|取消或错误| D[丢弃私有结果]
  D --> R[最后使用者完成后回收]
  V --> R
```

## 2. 谁定义，谁执行

| 对象 | 定义及作用域 | 执行和验证 |
|---|---|---|
| Stream | 步骤中的 `rsi.stream` 是局部逻辑队列名，允许 `s0` 和 `s1`。相同名字在一次绑定内共享 FIFO | `StreamStep` 在模型设备上为每个名字分配一个非默认流。在进入第一个流前接入调用流已有的权重、页和输入操作 |
| Event | 一次设备调用的末项结果，引用唯一的 `(步骤实例, 代次, 生产者, 流, 完成对象)`。发射者记录，后继借用，宿主只收一次 | `Flight` 检查对象身份和直接前驱。每轮递增代次并创建新事件，同名、同代次的另一对象也不能替代。事件不跨进程存储 |
| Wait | 消费某个确定的记录点。跨流时必须处于消费者第一次访问之前 | `wait_event` 只向目标流排入依赖，同流则利用 FIFO。`@await` 在宿主等末事件并查询三个记录点。调用方的独立读出和决定仍受原完成栅栏约束 |
| Effect | 顺序约束覆盖已提交读、临时写、私有写和有条件的发布 | [已有 ODS](../compiler/RSI.td) 仍定义 `Read(CommittedState,view)` 和 `Write(TentativeState,lease)`。这里的 `func.call` 保守保留副作用。`rsi.effect` 选择封闭协议，不能单独证明设备完成 |
| 完成与错误 | 静态依赖保证合法的提交顺序。运行时负责判断成功、失败和完成未知 | 只有 `@await` 成功才能令本轮 Batch 就绪。发射后异常先排空相关流，无法确认时停用整个 Store，保留引用和写权等待销毁 |

### 2.1 可检查的接口

下列片段出自 [streams.mlir](../examples/mlir/streams.mlir)。`index` 是本次宿主调用中的不透明票据。解释器把它关联到真实 Python 对象或对象表中的位置，不暴露 CUDA 指针。

```mlir
%lease, %read = func.call @acquire(%work, %frame)
    {rsi.site = "acquire", rsi.stream = "s0", rsi.effect = "read.view"} : (index, !frame) -> (index, index)
%scores, %writes, %done = func.call @invoke(%frame, %lease, %read)
    {rsi.site = "invoke", rsi.stream = "s1", rsi.effect = "produce.updates"} : (!frame, index, index) -> (!scores, index, index)
%pending, %stored = func.call @stage(%writes, %done)
    {rsi.site = "stage", rsi.stream = "s0", rsi.effect = "write.private"} : (index, index) -> (index, index)
%ready = func.call @await(%pending, %stored)
    {rsi.site = "await", rsi.effect = "wait.host"} : (index, index) -> index
```

将 `@stage(%writes, %done)` 改成 `@stage(%writes, %read)` 仍然类型正确。它只等待了读页，尚未覆盖模型写。把 `%pending` 直接交给 `@finish` 也能通过普通类型验证。独立 [rsi-opt](../compiler/rsi-opt.cpp) 的 `verifyStreams` 沿实际操作数核对这两条边和最终返回。[verify_step](../examples/qwen35/engine_ir.py) 再核对帧、模型契约、设备流、effect、宿主导入和整条 SSA 接线。将 `%read` 改为后面的 `%stored` 会产生环，标准 MLIR 支配关系检查在降低前拒绝。协议只接受单块直线步骤，没有可绕过支配检查的第二套字符串依赖图。

### 2.2 真实消费路径

1. `Plan(streamed(model, store))` 复用 [原 Plan](../examples/qwen35/plan.py) 的站点、布局、数值和 Registry 验证，`engine.digest` 和绑定后的 `_run` 都属于 Plan 版本。改变流分配要重新绑定。默认 `Engine(model, store=store)` 保持 `engine.step@1`。
2. [streams.py](../examples/qwen35/streams.py) 读取每个设备调用的流，交给 [lower](../examples/qwen35/executor.py) 按真实 SSA 操作数编排。`@acquire`、`@invoke`、`@stage` 的宿主导入升为 `@2`，多出的事件参数和结果有独立的生命周期。`@pack` 与 `@finish` 沿用 `@1`。把 `s1` 改成 `s0` 会使两个跨流等待都变成 FIFO，测试实际运行这个变体。
3. `@stage` 调用 [Batch._prepare](../examples/qwen35/state_ir.py) 及[分页实现](../examples/qwen35/paged.py)，生成私有槽和页，最后才记录事件。同步路径仍用 `Batch.stage`，在所有暂存工作完成后统一等待。重新核对视图、模型及适配器时不再重新 gather，避免在末事件之后发起对旧页的额外读取。
4. `@await` 核对完成后才交出可用于 `finish` 的句柄。`Engine._finish` 收齐决定，检查 epoch、当前 view 和合法端点，按序列一次交换 48 个槽。各条序列可独立取消。原 `plan.step@1` 的六个名字继续描述逻辑顺序，新增 `submission` 和 `dependencies` 来自本次真实降低执行。不能用这六个名字代替等待。

## 3. 生命周期与异常

| 阶段 | 保留并读取 | 写入及可见性 | 最早释放条件 |
|---|---|---|---|
| acquire | 当前 view、页代次、固定槽、frame | 分配独占私有页，读入连续历史 | 保留原 image 直到所有依赖它的设备工作结束，取消只改变 epoch |
| invoke | 历史、投影权重、适配器表、输入行 | logits、12 个 KV 增量和 36 个替换值只属于本轮 | 更新至少保留到最后一次私有复制，参数保留到使用者完成且无序列和缓存 pin |
| stage | 更新、部分尾页的已提交部分 | 独占私有页、卷积窗口、FP32 递归矩阵 | 未经确认不可调用 `finish`，失败后须证明相关流已排空 |
| await / finish | 事件链、决定、旧视图、分数 | 成功切换整组状态，丢弃不返回新分数 | 旧尾页需等引用计数为零。缓存 pin 独立存续。分配器再次分配时递增物理代次 |

```mermaid
stateDiagram-v2
  [*] --> Reserved
  Reserved --> Submitted
  Submitted --> Joined: 末事件成功且所有前驱完成
  Joined --> Published: 版本和授权仍有效
  Joined --> Discarded: 取消或拒绝
  Submitted --> Draining: 异常或完成失败
  Draining --> Discarded: 已确认排空
  Draining --> Quarantined: 无法确认
  Discarded --> Released: 无剩余读者
  Published --> Released: 仅回收无引用的旧资源
```

- **迟到和重复**　消费旧轮事件、其他 Engine 的同代次事件、伪造副本或重复完成均拒绝。`finish` 再检查 delta 尚未消费。拒绝后不得追加第二次发布。
- **取消**　在 `@await` 前取消不撤回已发射操作。保留旧前缀，epoch 加一，旧决定失效。关闭在途所有者、抢占私有页或提前卸载仍有引用的参数都会失败。单个取消可以配合 `decide` 返回 `None`，要求提交旧视图则整个决定检查失败。
- **写到一半出错**　即使尚未拿到本步末事件，运行时也要排空所有绑定流。排空成功后 `ExitStack` 回滚私有分配，已提交内容不变。无法排空时设置 `_poisoned` 并保存批次、事件和引用，阻止后续分配和读取。必须在设备上下文安全销毁后重建。已完成的发布不能由迟到错误自动撤销。
- **范围**　目前使用完整步骤的保守栅栏和单宿主串行决定。没有并发请求所有者、任意多读者事件 DAG、自动故障迁移或跨设备事件。PyTorch 内部的参数相等性检查、读出和宿主同步仍可能阻塞。这里不推断 GPU 并行度、重叠率或延迟收益。

## 4. 复现与证据

按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 MLIR 21.1.8，按[模型说明](../examples/qwen35/README.md#复现)设置 `MODEL`。输出使用新目录。CUDA 命令在只暴露一张已分配设备的 PyTorch 环境执行。

```bash
build/native/rsi-opt examples/mlir/streams.mlir --rsi-verify-program -o /dev/null
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_streams.py
uv run --no-project --python 3.12 examples/qwen35/verify_streams.py "$MODEL" --device cpu --output build/streams-cpu
python examples/qwen35/verify_streams.py "$MODEL" --device cuda --output build/streams-gpu
```

[无权重测试](../examples/qwen35/test_streams.py) 覆盖同类型错误接线、环、同流与跨流、未完成 delta、漏等、重复与过期通知、取消加旧读者、页复用、复制故障及排空未知。异常和提前取消由宿主注入，未破坏真实 CUDA 上下文。

[真实权重对照](../examples/qwen35/verify_streams.py) 使用固定 `Qwen3.5-0.8B`、第 0 层非训练测试适配器 red v1 和 `[248045,846,198]`。每个设备上运行两个独立 Store，分别通过原同步入口和新步骤执行 `3+1+1`。每步一次 `@extend`，覆盖 101 个站点。结果写入 `streams.json` 和实际 `streams.mlir`。

| 实测环境 | 观察方法 | 长度 3、4、5 的预测 | 同设备相同切分对照 |
|---|---|---|---|
| CPU | 宿主执行协议和同步张量运算，无 CUDA 等待 | 220、220、16 | 每步 logits 最大绝对差 0，48 槽逐元素一致 |
| 单张 H20 | 在真实页复制和模型调用处检查当前流，拦截并继续执行 `wait_event`，逐次匹配生产者事件 | 220、220、16 | 两个不同 CUDA 流，每步两次跨流等待。每步 logits 最大绝对差 0，48 槽逐元素一致 |

两端的同步参考和测试 Store 各回收 8 组页。相同预测 ID 不能推出不同设备的 logits 或状态逐位相同。换切分和不同后端的误差仍按[原口径](binding-evidence.md)单列。
