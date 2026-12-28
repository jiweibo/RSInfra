# RFC 0022 · 多特性组合的可重放验收

[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [组合判定 MLIR](../examples/mlir/composition.mlir) · [双进程验证](../examples/qwen35/verify_matrix.py) · [独立反例](../examples/qwen35/test_matrix.py) · [设备计划](../examples/qwen35/cuda_plan.py)

## 1. 验收问题

同一个请求能否在下列变化之后继续生成正确的 token，并保证每次只有一份可见状态？

- 它和另外两个请求的 token 完全一样，有效权重各不相同。
- 它从缓存得到一个不满页的前缀，试算两行，只接受一行。另一个共享同一页的请求在计算后取消。
- 它把已提交的逻辑状态和待领取的首个 token 传给另一个进程。源端与目标端的页宽、bank 顺序、地址和写者都不同。
- 目标端可能没有可用的设备图，或图关联的行号表地址、代次已经变化。

本轮对真实 `Qwen/Qwen3.5-0.8B` 在 CPU 上跑通这条路径。Prefill 和 Decode 是同机 `spawn` 创建的两个独立执行进程，只经双向管道传递字节。适配器选择、完整前缀复用、真实分页读写、贪心试算、部分接受后的重放、布局转换、授权与续跑处理的是同一份连续历史。CPU 上正式 Decode 走 eager，另在已恢复的页池执行一次静态张量对照。**本轮 CUDA Graph 的联合设备提交待验证。**

## 2. 决策边界

[可执行判定](../examples/mlir/composition.mlir) 由 `Rules` 解释标准 `arith` 和 `func`。输入按候选快照、调用方及设备绑定取值。它作为独立的验收条件使用，实际权限只由 Store、Engine 和传输协议授予。没有新增可由调用方填写的运行时许可位。

| 输入 | 谁提供证据 | 含义 |
|---|---|---|
| `semantic` | [Session](../examples/qwen35/prefix_spec.py)、[有效权重](multi-lora.md)、[传输清单](transfer.md) | 程序及权重代次、适配器内容与版本、位置、token 与切分、数值策略和状态语义相符 |
| `complete` | [Store](storage.md) 与 `Receiver.prepare` | 该位置所需的每个逻辑槽都存在、类型正确。对混合模型包含卷积窗和递归态 |
| `local` | 持有原分配的 Store | 能直接引用原快照，页号和代次属于同一个仍有效的页池。跨进程即使布局相同也必须重新建立本地所有权 |
| `installed` | 目标 Store | 已在本地备好并验证完整内容。READY 时仍属于私有候选，发布时需要再次回读 |
| `permit`、`live` | Sender、Receiver 和当前 View | 当前端获得本步写权，首项在需要时已领取，且 epoch、版本与租约仍有效 |
| `shape`、`captured` | [CudaPlan](cuda-plan.md) | 实际单请求单行单读出满足容量和布局，存在本地完成准备的捕获 |
| `address`、`version` | Image、Registry 和 Plan | 直接张量地址及元数据稳定，捕获代次、实现和参数绑定匹配。损坏的注册表或无效授权必须在考虑回退前拒绝 |
| `resolved` | Engine 的决定与完成检查 | 有一个已完成、可整份发布的候选。试算终态含错误后缀时为假，接受段重算完成后才为真 |

```text
valid   = semantic ∧ complete
direct  = valid ∧ local
copy    = valid ∧ ¬local
write   = valid ∧ installed ∧ permit ∧ live
graph   = write ∧ shape ∧ captured ∧ address ∧ version
publish = write ∧ resolved
```

`direct` 和 `copy` 描述原快照的使用方式。`copy` 表示需要转换或复制，不能保证转换器存在。`write` 表示具备提交计算的资格。调度器仍可因资源不足延期。`graph` 只判断发射前条件。`publish` 依赖实际完成和最终决议。已经发射后出错的步骤必须排空或隔离，不允许按图失配重跑。

Python 参考用布尔表达式对照 MLIR 的 2,048 个输入组合。去掉语义匹配、许可、完整终态或地址要求，或错误地对无效快照计算复制，均有可拒绝的变体。真值遍历只验证判定函数。下面的 19 项观测另有真实操作、错误原因、页表、发布历史和执行结果。每项只验一个 `effect`，不涉及的输入按假传入。例如取消行令 `resolved=true` 单独考察失效 epoch，部分接受行保持合法写权单独考察 `resolved=false`。CPU 地址和代次反例显式标记了宿主注入。

## 3. 固定输入与状态演进

### 3.1 同一提示，三个有效权重

模型版本为 `2fc06364715b967f1860aea9cf38778875588b17`，入口为 `qwen35.packed_extend@2`。提示 `P=[248045,846,198]`，打包输入为 `P + P + P`。位置为三份 `[0,1,2]`，段边界 `[0,3,6,9]`，历史边界 `[0,0,0,0]`，读出 `[2,5,8]`。每个进程独立加载相同基础权重。源端只执行一次打包调用，三段选择表为 `[1,2,0]`，24 层共 101 个调用站点。

| 逻辑名 | `layers.0.mlp.up_proj.weight` 的选择 | 末行 greedy | CPU 状态内容摘要前缀 |
|---|---|---:|---|
| red v1 | seed 17，rank 2，scale 1 | 220 | `d7a77111b5a7` |
| blue v1 | seed 29，rank 4，scale 0.5 | 1 | `1eef374d8764` |
| base | 无增量 | 3710 | `8e19eb1f31f3` |

A、B 因子由 [fixture](../examples/qwen35/lora.py) 以给定种子生成，每项为 `±1/8`。它们是测试权重，未经训练。实际路径计算 FP32 矩阵乘并合并后转 BF16。独立 HF 用逐项外积之和物化适配器。另安装同名 red v2，使用相同因子。先验证 v1 和 v2 的有效张量完全相同，再验证不同代次无法互用旧 pin。摘要只用来追踪同次观察，逐元素比较在生成摘要前完成。

### 3.2 同一 pin 的两个分支

只缓存 red v1 的 `P` 和切分 `[3]`。创建 C、A 两个读者，均引用源页 `(0,1)`，没有重新执行前三行。两个请求的给定草稿同为 `[220,221]`。目标有上一行预测 `220`，追加第一个 `220` 后真实下一项仍为 `220`，因此第二项错误。给定草稿来自固定测试输入。此次走 [Session.trial](prefix-spec.md) 和独立 [greedy 验收](../examples/qwen35/acceptance.py)，不在这条路径生成 Draft 或迁移随机数状态。

| 次序 | 输入与决定 | 可见状态 | 实际存储行为 |
|---|---|---|---|
| C 取消 | 长度 3 处试算两行，在决定时取消 | epoch 1→2，版本 0，仍为原 3 行，无输出 | 私有页 3、4 丢弃，空闲数回到 9 |
| A 部分接受 | 同样的两行，读出 `[0,1]`，最长正确前缀为 1 | 第一次 `tick` 返回 `replay`，版本仍为 0，未发出修正项 | 试算结果与按相同切分运行的 HF 比较。整段丢弃，状态和页表保持原样 |
| A 重放 | 只追加 `[220]`，读出 `[0]` | 版本 1，长度 4，切分 `[3,1]`，待领取 `220` | 源端 `4/kv`，复制不满页的前三行，再写第四行到 `(3,3)`，父页与全部父槽不变 |

试算末态还含有第五行的 GDN 更新。只裁 KV 会留下不对应当前位置的替换槽。重放后的 48 槽逐个与从根缓存独立追加一行的 HF 对照。分支 A 即下面传输的序列。

### 3.3 两个进程之间的许可和数据

```mermaid
sequenceDiagram
    participant P as Prefill 4/kv
    participant D as Decode 2/vk
    P->>D: freeze(A) 完整逻辑快照及 [3,1]
    D->>D: 少槽或错误适配器的独立副本被拒绝
    D->>D: prepare 原快照并回读两页，仍不可见
    D->>P: READY
    P->>P: grant 后试写失败，零模型调用
    P->>D: GRANT
    D->>D: 再核对分配与 48 槽，安装一次
    D->>D: 领取前拒绝准备图和首步计算
    D->>P: ACK
    P->>P: retire，释放 pin 和页，覆盖旧页池
    D->>D: claim 得到 220，第二次领取失败
    D->>D: 以目标页池重新绑定，续跑 220、16
```

[交接程序](../examples/mlir/transfer.mlir) 驱动 `freeze → prepare → grant → install → retire`。`Wire` 只负责在两端传送字节和注入一次旧写者尝试。协议的随机许可、进程实例标识和指针不进入可重放文件。测试另用反向字节通道将完整逻辑槽和输出带回源进程，与独立参考比较。接收者没有读取父进程的张量对象。

源端一页，目标端两页 `(0,1),(1,1)`。逻辑内容摘要在两端均以 `781b7e410d22` 开头，全部 48 个张量逐元素一致。目标版本仍为 1，epoch 增为 2。目标本地重新建立 red v1 的索引，blue 不命中。源端清空页池后，目标领取待消费输入并继续执行。

### 3.4 设备与提交条件

本次给 `CudaPlan` 增加一个受限的目标端入口。`PlacedStore` 只有在角色为 Decode、该序列存在已发布和已领取的到达记录、epoch 正确且当前持有相同适配器对象时，才允许准备本地图像。默认 `4/kv` 配方不能直接绑定目标池。验收程序用 MLIR 属性将本地准备步骤特化为 `2/vk`。没有传图句柄、物理页编号或源地址。`PlacedStore.acquire` 仍检查首个输入等于已领取的预测。未经授权的 eager 也无法越过租约检查。

先对同一份长度 4 的快照分别替换行号表地址和传入错误的图代次，输入固定为 `220`，读出 `[0]`。每次仅执行一次 eager，显式决定丢弃。两次都核对句柄、内容、页表、空闲计数和写者释放。CPU 用 `Image.allocate/warm/stage/forward` 计算实际静态张量，再只在反例区间临时设置候选的就绪标志。地址来自实际张量，捕获对象为空。调用前先断言准入失败，避免把宿主注入当作发射。真实设备模式要求本地完成捕获，负例直接使用实际图像。

| 正式续跑 | 输入 | 预测 | 目标版本与长度 | CPU 实测 |
|---|---:|---:|---|---|
| 1 | 220 | 16 | 2、5 | `not-captured`，eager 一次，提交 0。另与恢复后的静态计算对照 logits 和 48 槽 |
| 2 | 16 | 13 | 3、6 | `not-captured`，eager 一次，提交 0 |

两步的所有 logits 与独立同切分 HF 最大绝对差均为 0。恢复点、第一次和第二次发布分别检查 48 槽。源端四次模型调用为混合批、取消、试算与重放。目标端四次为两个丢弃探针和两个正式步骤。静态计算、预热和 HF 调用不计入 `PackedEntry.calls`。目标只安装一次，双方各自的 12 组页最终全部回收。

## 4. 组合矩阵与单独反例

矩阵按一次运行的证据取值。每一格保留输入事实、受检效果、预期值、真实值和依据。下表将相同类型合并展示，括号内为记录数。

| 条件 | 预期与 CPU 观察 | 被拒绝或回退后的行为 |
|---|---|---|
| 同前缀 red、blue、基础、red v2（4） | `direct` 为真、假、假、假 | 仅 red v1 可分支，强行将 pin 交给 blue 也被拒绝 |
| 取消、部分接受、接受段重放（3） | `publish` 为假、假、真 | 前两次不发布，第三次仅推进一行 |
| 已 GRANT 的源端（1） | `write=false`，拒绝重叠写者 | 模型调用增量 0，旧状态保留到 ACK |
| 同状态，`4/kv → 2/vk`（1） | `copy=true`，1 页变 2 页 | 目标按自己的布局重建并回读 |
| 只发送全部 12 个 KV 槽（1） | `write=false`，重算包校验后仍报 `incomplete snapshot` | 目标无预留、不可见，空闲 12 |
| 完整包交给 blue（1） | `write=false`，身份不兼容 | 目标同样无预留，原 red 交接可继续 |
| 用 READY 代替 GRANT（1） | `write=false`，`bad grant` | 私有两页保留，空闲 10，无可见历史 |
| 安装后尚未领取（1） | `write=false`，首步被拒绝 | 快照可见，不能提交模型，准备图也失败 |
| 正式两步（4） | 两次 `publish=true`，CPU 两次 `graph=false` | 同一目标端继续生成，不回源重新预填 |
| 图行号表移动、捕获代次不符（2） | `graph=false`，依次 `address-changed`、`not-captured` | 两个宿主守卫探针各一次 eager、零发射，按测试决定丢弃 |

独立小模型测试每例重建端点。另有只删除 `layer0.recurrent` 一个槽、READY 后撤销并释放两页、相同适配器内容不同版本、合法领取后给错首项、旧 epoch、错误本地配方、重放阶段再取消等反例。改变一个条件即可触发失败，无需先通过整条真实模型路径。模型权重和页表完整性、声明的身份以及写者授权各有检查点。

## 5. 复现与证据

按 [MLIR 环境](../examples/mlir/README.md) 和 [Qwen 权重准备](../examples/qwen35/README.md) 设置工具与 `MODEL`。使用新输出目录。CPU 环境为 Python 3.12、PyTorch 2.11.0、Transformers 5.14.1，每个进程 4 线程。

```bash
export MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt"
uv run --no-project --python 3.12 examples/qwen35/test_matrix.py
uv run --no-project --python 3.12 examples/qwen35/verify_matrix.py "$MODEL" \
  --device cpu --output build/matrix
uv run --no-project --python 3.12 examples/qwen35/verify_matrix.py "$MODEL" \
  --device cpu --output build/replay --replay build/matrix
for file in build/matrix/*.mlir; do
  "$RSI_OPT" "$file" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
```

`--replay` 创建新进程、重新加载权重并执行全部请求，再精确比较 `matrix.json` 和五份 MLIR。`bound.mlir` 是实际绑定的模型，`prefix.mlir` 是前缀与试算规则，`handoff.mlir` 是交接程序，`decode.mlir` 含目标布局与发射步骤，`composition.mlir` 用于独立验收。证据文件按以下顺序阅读。

1. `roots`、`parameters`、`versions`、`lookup` 给出同输入下的三种计算与代次反例。
2. `cancel`、`trial`、`source.rounds`、`source.execution`、`source.events` 可以核对已读行、实际调用、页和版本。
3. `target.initial`、`target.faults`、`target.events` 可区分已恢复、已安装与可写。`target.guards`、`target.steps`、`target.execution` 保留负例和正式提交的不同证据。
4. `hf` 保存跨进程对照结果。`matrix` 保存每格的 `facts`、`effect`、`expected`、`actual`、`evidence`。给定的输入可重算，文件不含完整 logits、KV、适配器权重或传输许可。逐元素检查发生在测试进程仍持有两组张量时。

已分配单卡和预置依赖时，设备验收入口如下。

```bash
python examples/qwen35/verify_matrix.py "$MODEL" --device cuda --output build/matrix-gpu
python examples/qwen35/verify_matrix.py "$MODEL" --device cuda --output build/replay-gpu \
  --replay build/matrix-gpu
```

设备模式要求两个进程使用同一张已分配设备，目标端重新捕获，正式每步 7 次分段发射、6 次上下文执行、完成栅栏和一次发布。设备回退探针仍须零发射。计数是待检条件，本轮没有得到 H20 结果。独立硬件时间线、节点数与性能还需特定采集，不能由提交计数推断。旧单请求实验、`trace-replay` 及前序独立设备验证均不计入本轮联合覆盖。

## 6. 保留与缺口

- 沿用 [动态参数](multi-lora.md)、[分配与传输](transfer.md)、[推测语义](speculation.md) 与 [Graph](cuda-plan.md)。没有改变线格式，也没有扩大源端写权。普通 `Plan` 可继续使用原来的 eager 行为。新增图入口只针对已领取的单条 Decode 序列。
- 组合中仅验证固定 red 版本的一条 greedy 延续，适配器混排在 Prefill。多适配器同图、生成式 Draft 与随机游标交接、树状候选、双流图组合、Pythia 分页和 MoE 分布式专家均未在该链路验证。
- 传输使用同一主机的可信管道。进程退出后的持久恢复、多节点授权、设备间通信和服务级并发尚未覆盖。下一阶段切分权重与状态时，仍需在每个 shard 上分别验证完整性、所有者和完成，再决定何时发布全局版本。
