# RFC 0031 · State Transfer 与可恢复边界

[RSInfra IR Specification 第三章](ir-specification.md) · [#35](https://github.com/jiweibo/RSInfra/issues/35) · [#28 的恢复讨论](https://github.com/jiweibo/RSInfra/issues/28) · [规则](../examples/mlir/state-recovery.mlir) · [宿主检查](../examples/qwen35/state_boundary.py) · [无权重示例](../examples/qwen35/state_demo.py)

## 1. 到了第 12 行，为什么要重新计算第 9、10 行

一条 Qwen3.5 序列已经处理了 8 个输入。Target 用一次调用试算 4 个草稿。独立验收器判定前 2 个正确。下一次应该从位置 10 继续。此时 KV 中可以找到前 10 行，但卷积窗口和递推矩阵已经吸收了第 11、12 行。第 10 行的读出也来自一次 4 行计算，尚未证明与单独计算 2 行相同。

**发布的最小单位是一条序列在同一输入边界上的全部状态。** 需要下一预测时，还必须有该边界对应的授权读出。这条规则同时约束 Prefix Cache、分支、检查点恢复和 Prefill 到 Decode 的交接。读取、创建子序列、恢复空目标和移交写权各有自己的生效条件。

下面是[真实 Qwen3.5-0.8B 程序](../examples/qwen35/verify_recovery.py)的一次运行。输入来自 [PROMPTS 的第二项](../examples/qwen35/reference.py)，按固定模板取前 8 个 ID。位置从 0 开始，输入跨度右开。`length` 表示已经处理的行数，预测在被下一步消费之前不占行。

```text
prompt = [248045, 846, 198, 15666, 303, 799, 2716, 11316]
draft  = [248046, 198, 248046, 42]
```

| 动作 | 可见长度与版本 | 私有结果及读出来源 |
|---|---|---|
| 处理 8 行，选中行 7 | A 为 8，v1 | 根预测 248046，供首个草稿比较 |
| 试算 `[8,12)`，只接受 2 项 | A 仍为 8，v1 | 48 槽同时可用的终点只有 12。整段丢弃，不交付试算内的修正输入 |
| 禁止重放的对照 | A 仍为 8，v1 | `rejected`。父快照的所有槽不变 |
| 允许重放，另取票据计算 `[248046,198]` | A 为 10，v2 | 切分为 `[8,2]`，只发布一次。重放段行 1 预测 248045 |
| 保存 A，安装到已打开的空目标 R | R 为 10，v1 | 重复同一安装只返回原回执。驱逐缓存后 R 仍能读完整历史 |
| R 在位置 10 消费 248045 | R 为 11，v2 | 预测 74455。检查 R 的 logits 和 48 槽，再确认 A 的 48 槽不变 |

程序先跑禁止重放的对照，再从同一基准运行允许重放的试算。验收过的 2 个输入由新票据固定。不能改变接受数去凑现有检查点。若某种算法的帧另含已知输入，要按实际消费跨度算终点。本例只处理纯草稿的 greedy 路径。

## 2. 权威定义与证据的归属

[第一章](model-input.md)定义输入、位置、媒体与按序排列的状态槽。[第二章](resource-effects.md)定义绑定代次、读写、别名和完成条件。本章规定**从哪一个位置可以安全继续、用哪一项预测，以及由谁发布**。与历史 RFC 重叠的恢复判据以本章为准。现有模型签名、ODS 类型和传输格式继续按原版本解析。

### 2.1 同一个切点要回答三个问题

| 问题 | 权威数据和检查点 | 不能据此推断的能力 |
|---|---|---|
| 算过的历史是否匹配 | [Boundary](../examples/qwen35/state_boundary.py) 保存 `identity, tokens, cuts, position, media, prediction`。生产者从已提交历史构造，使用者与请求、原记录或目标意图比较。独立记忆使用自己的 `Memory` 描述 | 同一长度、同一请求名或相同 greedy ID 不能证明历史相同 |
| 这些值能否一起恢复 | 模型的有序 schema、当前尝试的槽和读出、共同终点以及最终复制的完成证明。宿主组装事实，[resolve](../examples/qwen35/state_boundary.py) 调用 `state.recover@1` 并独立重算 | 仅有 KV、可访问的张量、已发射 kernel 或有效的包摘要都不足以发布 |
| 谁现在有权操作 | Store 的当前 `View`、`(seq, epoch, version, length)`、冻结请求、读者表、私有写许可、未消费的 delta 或跨端授权。签发者按真实对象和当前代次复核 | `Boundary`、序列化描述、MLIR 返回值、相同字段的副本都不能签发写权 |

`tokens` 是已处理的实际模型输入，包括注入路径中展开的占位行。每次成功提交向 `cuts` 追加实际处理的正行数。非空检查点满足 `length == len(tokens) == sum(cuts)`。读出行数、草稿总数、图片 patch 数都不能用作长度增量。空目标可以接收恢复，但不能充当可继续生成的已提交检查点。`position` 描述下次输入的模型位置，KV 写入位置由长度给出，二者允许不同。`prediction` 只保存本例需要的待消费 greedy ID。普通无读出 Prefill 可形成状态前缀。缺末行预测时禁止从这个前缀直接交付下一项。

`Boundary.check` 核对历史形状、可选的预期值、读出需求和终点。它不读取设备内存。模型与 Store 必须先验证实际张量、页和引用，接收者还要比对来源。`expected=None` 用在可信生产者已检查输入的场合。外来描述必须先通过目标协议的校验。只传入一个 `ready=True` 或自填终点不能取得任何能力。

### 2.2 身份随路径细化

| 路径 | 续跑所需的语义身份 | 由持有者另行验证 |
|---|---|---|
| 连续文本、纯 KV | 程序、代次、入口、精度策略、tokens、cuts、下次位置。完整槽名和类型来自本模型 | [连续 Store](../examples/qwen35/state_ir.py) 检查本代模型、当前视图及所有槽的形状、类型和设备。`checkpoint` 只描述状态，调用方提供下一输入 |
| 分页文本、Multi-LoRA | [Session](../examples/qwen35/prefix_spec.py) 的模型摘要、代次、位置策略、schema、状态 ABI、绑定程序与数值策略。适配器摘要包含名称、版本、目标、秩、缩放和参数内容 | 模型对象必须是本 Store 的签发者。Plan 仍有效，权重在本代内不可变。[AdapterStore](../examples/qwen35/lora.py) 还要求 pin 和目标持有同一有效适配器对象 |
| 图文注入 | 视觉和语言模型绑定、处理器、图片内容与顺序、网格、占位跨度、切分、下一组三轴、每段读出，以及未消费的投影范围 | [ChunkStore](../examples/qwen35/image_chunks.py) 核对未完成提示的原输入、特征生产者和存活的借用。完整提示按 [Intent](../examples/qwen35/media_transfer.py) 独立重建历史和位置 |
| 独立视觉记忆 | [Memory](../examples/qwen35/cross_transfer.py) 的生产者、媒体内容、可见窗口、已完成查询数、版本及代次 | 核对每块内容、格式、实际字节和预算。目标建立本地只读引用，保留到最后一次使用结束 |
| 跨进程 | [文本](../examples/qwen35/transfer.py)和[图文](../examples/qwen35/media_transfer.py)的 wire、模型版本、程序、实际基座及相关视觉或适配器参数摘要、位置、数值策略、后端和采样约定 | 先按两端约定核对完整绑定和目标意图。`route`、`layouts`、`executors` 用于限制这次交接，从共同前缀身份中剔除。目标按名字和 schema 重建逻辑值 |

本地隔离域为各自的 Store 和 Session。使用本地不可变模型代次可以免去每次命中时重读全部权重。对没有版本计数的 inference 张量，加载器负责整代只读。更换权重、适配器或数值策略要换代并重新绑定。跨进程还核对实际内容。文本交接在冻结、准备、授权、安装和领取时复用 `Session.identity()`，按会话创建时的矩阵乘精度核对当前设置。若在计算后更换全局精度，不能把旧历史标记成新策略发送。这里没有提供跨租户共享服务。

**可携带的是逻辑数据。** 页号、页地址、引用计数、张量指针、事件、工作区、许可对象和 CUDA Graph 句柄只在当前签发者有效。页宽和 bank 次序可以作为传输的布局约定，目标端仍需自行分配和填充。即使两个进程打印出相同页号，也不能据此判断它们共享了存储。

### 2.3 完整性由模型决定

[模型声明](../examples/qwen35/model_ir.py)给出有序的 `(layer, role, mode, tail, dtype)`。[组投影](../examples/qwen35/state_ir.py)沿用 `!rsi.view`、`!rsi.lease`、`!rsi.delta` 和 `rsi.stage_pair`。槽的检查比按组计数更细。每一对的两个值都要通过，所有组才能一起生效。打包时历史用 `past_splits` 切分，新增行用 `segments` 切分，固定槽按序列下标取一项。

| 模型 | 实际组成 | 缺失时的处理 |
|---|---|---|
| Qwen3.5-0.8B | 6 层分别追加 K、V，两者每行均为 `bf16[2,256]`。18 层分别替换 `bf16[6144,4]` 的 conv 和 `f32[16,128,128]` 的 recurrent。共 24 组 48 槽 | 任何一项缺失、错组或来自另一终点都不能发布。只保留递推末态时按精确切分重放 |
| Pythia-14m | 6 组 12 个 FP32 KV 槽，无 conv 和 recurrent | 同样需要完整 schema、位置和切分。首版只从已经提交的完整边界开分支 |
| 单头独立记忆算例 | 从模型入口取 `read_only_memory` 的角色。7 行是查询长度，64 行是独立记忆 | 只交付查询游标不足以继续。独立记忆缺块或可见区间不匹配时拒绝 |

线上的张量按名字集合核对，之后按本地 schema 排序。宿主提供给规则的槽证据必须已在规范顺序中，漏项、重复、交换顺序均为错误。可信发送端负责按角色装入正确值。无标签的同形数值无法仅从形状推断语义。

## 3. 怎样选择恢复方式

### 3.1 闭区间表示已经证明的终点

设基础长度为 `c`，目标为 `p`。每个槽提供一个闭区间 `[lo_i,hi_i]`，表示该次尝试中逐点有证据的完整终点。共同区间的两端分别为 `max(lo_i)` 和 `min(hi_i)`。前者大于后者表示没有交集。右开的 `[8,12)` 是处理过的输入位置，闭区间 `[12,12]` 表示只有长度 12 这个完整结果。两种区间不能互换。

当前执行器只从实际槽值或完整 pin 产生单点区间。不能从 `append` 推断 `0…length` 都可恢复，不能把不连续的两个检查点连成一个区间。需要稀疏检查点时单独检查每一个候选。未知 schema、缺项、乱序、单项倒置或越界在进入 MLIR 前拒绝。共同交集为空可以重放，缺少输入证据或授权则必须停下。

| `@recover` 参数 | 由谁提供，取值如何解释 |
|---|---|
| `base, target` | 已提交长度与已验收的目标长度。试算由可信验收器限制在本次跨度内。检查点安装以空目标为基准 |
| `first, last` | 宿主对同一来源和同一尝试的所有槽求交。单点和空交集都有效 |
| `same` | 当前对象、参数、请求及历史符合该路径的约束。完整检查分布在 Store、Session 和协议适配器中 |
| `ready` | 需要的写入和复制已结束，读者引用有效，Store 未隔离。失败或完成未知时不得借重放绕过 |
| `readout` | 本动作无需读出，或已有目标切分对应的合法读出。试算内部行未获直接恢复证明时为假 |
| `can_replay` | 允许从仍有效的根，另取写权重算确定的输入切片。现有缓存安装或跨端安装不给此权限 |

`index` 在[宿主解释器](../examples/qwen35/rules.py)中限制为整数 `0…2^63−1`，`i1` 必须是布尔值。模型上限、原始输入、段和实际授权由调用者检查。`state.recover@1` 使用 `func` 与 `arith` 的纯标量函数，返回 `(exact, replay, end)`。下面是宿主独立复算的等价定义。

```text
live    = same and ready and base <= target
covered = first <= target <= last and readout
exact   = live and covered
replay  = live and not covered and can_replay and base < target
end     = target if exact or replay else base
```

`exact` 说明本次证据足够，后面仍要验证操作权限。`replay` 只给出重放目标，不能用它更新可见长度。两者都为假时保持根状态。`resolve` 若发现 MLIR 与独立复算不一致会拒绝。故意删掉 `ready`、`same` 或读出依赖时，既有静态诊断，也有实际输入触发的动态拒绝。

### 3.2 跟跑一条真实的 MLIR 调用

[无外部权重程序](../examples/qwen35/state_demo.py)用缩小的 Qwen 配置通过 `Trial → Scheduler → Session.step → Plan → Engine` 执行真实模型调用和分页读写。输入为 `[0,1,2,3,4,5,6,7]`，草稿为 `[28,28,29,15]`。程序记录实际触发重放的 `@recover` 实参，把原函数设为 `private` 并加上无参调用者。以下为输出 `before.mlir` 中的调用者，完整定义见 [state-recovery.mlir](../examples/mlir/state-recovery.mlir)。

```mlir
  func.func @sample() -> (i1, i1, index) {
    %x0 = arith.constant 8 : index
    %x1 = arith.constant 10 : index
    %x2 = arith.constant 12 : index
    %x3 = arith.constant 12 : index
    %x4 = arith.constant true
    %x5 = arith.constant true
    %x6 = arith.constant false
    %x7 = arith.constant true
    %exact, %replay, %end = func.call @recover(%x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7)
        : (index, index, index, index, i1, i1, i1, i1) -> (i1, i1, index)
    return %exact, %replay, %end : i1, i1, index
  }
```

对该模块运行 `builtin.module(inline,canonicalize,cse)` 后，`after.mlir` 为

```mlir
module {
  func.func @sample() -> (i1, i1, index) {
    %c10 = arith.constant 10 : index
    %true = arith.constant true
    %false = arith.constant false
    return %false, %true, %c10 : i1, i1, index
  }
}
```

输出 `false, true, 10` 的含义是先放弃 12 的私有结果，再请求重放到 10。程序从返回指令读取常量，与原规则和本次执行记录三方比较。后续实际再执行 2 行，安装后消费 28 并预测 28。连续存储的独立对照检查两次输出和全部槽。最终 12 页均可用。缩小模型与第 1 节真实模型使用相同恢复判据，词表和权重不同。

[注册验证器](../compiler/rsi-opt.cpp)的 `verifyRecovery` 检查版本、签名、单块纯操作、比较方向、两个结果的 SSA 来源、重放所否定的条件和终点选择。允许逻辑合取重排与共享子表达式。`verifyResume` 检查 `media.resume@1` 的两次位置加法和记忆字节选择。`verifyTransfer` 核对 `@handoff` 的效果、布局和调用顺序。检查只接受已覆盖的结构，不能据此推断任意等价代数变换都能通过。常量折叠后的 `@sample` 已没有规则函数，因此另有对原函数变换前后 192 组输入的逐例回放。

这里真实使用了 MLIR 解析、验证、内联、规范化与公共子表达式消除。标量规则由 `Rules` 解释，页与许可信任边界由宿主实现。设备计算继续走已有实现。此处没有从 `stage_pair` 自动生成 GPU 写入代码。

### 3.3 试算和提交如何合流

```mermaid
flowchart TD
  A[冻结当前视图、输入和读出] --> B[取一次性写权并计算私有结果]
  B --> C{当前身份和完成有效}
  C -->|否| D[不发布，排空或隔离]
  C -->|是| E{独立验收的接受数}
  E -->|零| F[仍用根预测，版本不变]
  E -->|全部| G[核对完整末态和读出]
  E -->|部分| H{可精确重放}
  H -->|否| D
  H -->|是| I[丢弃原试算，另取票据重放接受切片]
  I --> G
  G -->|整批预检成功且当前视图仍有效| J[每条成功序列发布一次]
  G -->|失败| D
```

1. [Session.step 和 Trial](../examples/qwen35/prefix_spec.py) 固定外层工作项、内层 token、读出顺序和根预测。`spec.resolve@1` 提议接受后的动作。[独立验收器](../examples/qwen35/acceptance.py)按实际分数重算最长可接受前缀并校验票据。接受零项时仍用根预测。取消时连根预测也不交付。
2. [Engine._finish](../examples/qwen35/engine_ir.py) 要求原试算逐行读出，重放只选末行。正接受数还要让 `Batch.recovery` 的 `(exact, replay, end)` 与提议逐项一致。即使目标行存在于长试算中，当前策略也仅授权末态。部分接受时先丢弃，再用独立票据调度原切片。重放再次检查根视图、参数、读出和设备完成。
3. [Batch.validate 和 finish](../examples/qwen35/state_ir.py) 只接受整段终点或放弃。先校验整批决定和各自的 delta，再由同一宿主所有者按序列消费。每次成功将当前视图换成新视图并记录对应历史。失效票据、跨序列 delta 或第二项重复都会在整批发布之前被拒绝。合法地取消 B 仍允许 A 发布。
4. 设备故障发生在首段发射后时，先排空或隔离。只有确认未发布且仍持有原视图时才能显式重试。重放不等于自动重试已经发射的设备调用。

[#28](https://github.com/jiweibo/RSInfra/issues/28) 中间位置直接提交的优化仍关闭。`state.recover@1` 能在标量测试中判断一个给定共同区间，生产路径尚未为长试算内部生成等价的整套槽和读出证明。已提交的完整检查点可以安装。若要开放试算内部的直接提交，需要新的版本化入口、对应切分下的独立等价性检查和终点恰好为目标的完整私有结果。旧 `finish` 保持整段语义。

## 4. 同一份历史上的四种操作

| 操作 | 开始条件 | 成功后谁能写 | 重复或失效时 |
|---|---|---|---|
| 只读复用 | `remember` 固定一个已提交前缀。`lookup` 在本域按实际输入、整段切分、身份和完整 pin 选最长命中 | 保留父写者。查询只返回已有借用，不增加写者或修改页引用 | 不兼容按未命中处理。伪造 pin、过期页或内部证据矛盾时拒绝 |
| 独立分支 | `branch` 或 `open(..., branch=...)`、`open(..., checkpoint=...)` 创建新序列。可从已完成的状态前缀继续消费外部给定的输入 | 子序列从自己的 v0 起步，父子各自申请私有写区。共享历史只读 | 缓存未命中时文本分支从空状态开始并返回全部待处理 ID。显式失效检查点不能当命中使用 |
| 本地恢复 | `Session.restore(empty, pin, ids, cuts)` 要求本代空视图、无未决工作、原 pin 仍有效、完整切分和真实末行预测 | 将历史安装到指定空目标，版本从 0 到 1。原序列仍可独立推进 | 原空视图、pin、输入、切分和当前结果完全一致才返回同一 `History`。推进、取消、关闭后旧回执失效 |
| PD 移交 | 冻结源序列，在未用过的目标名称下恢复完整内容。许可绑定这一包和两个端点 | 授权后源端永久停止该序列的写入，目标安装时 epoch 加 1，保留长度和版本 | 重复安装重发 ACK，不能重复领取预测。ACK 丢失后源端不得靠超时重获写权 |

### 4.1 本地借用、分支与恢复

文本 `lookup` 继承 [prefix.compatible 和 prefix.longer](../examples/mlir/prefix-spec.mlir)。先按冷执行要求验证输入，再要求候选的 ID 和 `cuts` 都是完整前缀。相同的 5 个 ID 在 `[3,2]` 与 `[5]` 两种切分下不互认。只有状态、没有末行读出时可以给已知后缀提供历史。以后对同一键取得真实末行预测时可替换原缓存项，禁止凭空补预测。

[分页 Store](../examples/qwen35/paged.py) 对页表、固定槽、模型声明和完整长度逐项检查。整页共享，未满尾页在写入时复制有效部分。conv 与 recurrent 独立替换。驱逐只撤销缓存读者，子序列和已恢复目标继续持有各自的引用。连续 Store 的父子共享只读历史，追加与替换产生新的值。

本地恢复不一定触发 `gather`。若只在复制时检查地址，把页池换成同形状张量后，有可能在下一次读取报错之前已经发布 v1。`_complete_image` 与 `_transfer` 现在共用 `_check_pool`，在增加引用或交换视图前检查布局、签发对象、实际地址和隔离状态。[专项测试](../examples/qwen35/test_state_transfer.py)分别保留地址替换对象、保留对象替换地址。两次均拒绝命中和恢复，原视图、引用计数及回执表不变。恢复原分配后再安装，核对所有槽。

若调用方丢了本地安装结果，可在目标尚未推进时用原参数取回回执。此时即使缓存已经驱逐，目标自身的引用也足够。回执不会创建新的引用。取消使 epoch 更新，重开同名序列还会再次换代，原对象和复制出的同字段对象都不能再次安装。此回执只覆盖本地检查点安装。普通 `Session.step` 与客户端交付之间仍无通用持久事务。

### 4.2 两个进程怎样移交唯一写权

[文本 MLIR](../examples/mlir/transfer.mlir)和[图文 MLIR](../examples/mlir/media-transfer.mlir)共用 `state.transfer@1`，由[发送端与接收端](../examples/qwen35/transfer.py)执行。MLIR 里的 `index` 是每一步在本地解析的值。跨进程交换的是受协议约束的消息。

| 阶段 | 必须完成的检查和动作 | 此时的可见性 |
|---|---|---|
| `freeze` | 源端无排队或在途写，核对当前历史、读出和适配器。冻结后同步、校验槽并导出规范头与按名的 safetensors，记录许可摘要 | 源快照只读，目标没有状态 |
| `prepare` → READY | 检查包完整性、版本、两端绑定、目标意图、名称、所有槽名、形状、类型和有限值。目标按本地布局分配私有页，复制、同步并按逻辑顺序回读核对 | 只有预留和私有结果，不可 Decode |
| `grant` → GRANT | 源端核对 READY 的包键，复核冻结对象、绑定和原快照，交出对应许可 | 源端不能撤回。目标尚未安装时两端都不能写 |
| `install` → ACK | 本次许可、源视图、目标实例、适配器、预留、独占页和本地内容摘要全部复验。完成后安装完整历史，记录 `published` | 目标成为唯一写者。若同一许可再次到达，返回原 ACK，不能倒退已经推进的目标 |
| `retire` | 源端按 ACK 关闭旧视图并保留已退休的名称。独立读者仍按各自的生命周期释放 | 旧名称不能在该源上重开。相同 ACK 可以再次确认 |

`claim` 独立于 ACK。目标检查到达时的 epoch、版本、参数和待消费预测，只允许领取一次。第一次 Decode 必须消费该预测。事后取消不能重发它。授权前允许 `cancel` 与 `abort`，迟到的包由取消记录拒绝。授权后 ACK 丢失可用相同包、相同许可重发，源保持冻结，目标只安装一次。进程消失、记录丢失或端点无法确认时没有自动接管机制。

[真实文本组合](../examples/qwen35/verify_matrix.py)与[图文交接](../examples/qwen35/verify_media_transfer.py)均由 Prefill 所在进程和 `spawn` 创建的独立 Decode 进程运行，通过本机 Pipe 交换数据。目标自己加载模型、创建地址和执行计划。图文分支还检查目标 PID、清除源数据后的续跑和重复 ACK。测试假设端点可信、单宿主所有者串行执行。包摘要用于完整性校验，没有实现不可信网络的认证或分布式共识。

## 5. 三种不同的续跑位置

### 5.1 纯 KV 与文本多适配器

[Pythia-14m](../examples/models/verify_models.py) 的连续 Store 在 A 的 9 行历史上开独立分支。孩子继承 `[3,1,4,1]`，版本从 0 开始。消费 187 后长度为 10、版本为 1、预测为 42。形状和位置按 NeoX 的 schema 验证。父视图对象与父 KV 保持不变。该测试没有将 NeoX 放进 Qwen 的分页或跨端格式。

文本组合输入 `[248045,846,198]`，base、blue、red 的下一预测分别为 3710、1、220。只有原版 red 命中。换成 red 的下一版仍须重新验证身份。另有数值相同但版本不同的负例。组合程序的草稿 `[220,221]` 接受一项，目标从 `[3,1]` 的历史继续，消费 220、16 后分别预测 16、13。此处跨进程的布局为 `4/kv → 2/vk`。第 1 节的 4 项试算、这里的 2 项组合以及图文 71 行移交分别有自己的输入和参考。

[独立的文本交接](../examples/qwen35/verify_transfer.py)在 CPU 上使用另一条 5 行历史。源按 `[3,2]` 切分，占 2 个 `4/kv` 页组。目标恢复到 3 个 `2/vk` 页组。两次 `prepare` 和两次 `install` 中丢失第一次 ACK，实际发布一次。源释放后把页池和固定槽清零。目标恢复时的预测是 279，之后两步分别为 6463、1881。每一步都与同端、同切分的独立本地执行核对全部 48 槽，两个 Decode 步的 logits 最大绝对差均为 0。两端最后各归还 16 页。

### 5.2 图像内部只能本地分支

输入由图片 A 与 `The main color is` 等文本组成。256 个 patch 产生 64 行投影，在 7 行其余输入中展开后共 71 行。源进程先验证一次完整冷执行。对同组特征的命中从语言长度 0 开始。后续请求的累积终点为 `[1,10,34,58,67,71]`，对应 `cuts=[1,9,24,24,9,4]`。

| 已消费行数 | 下一步所需的输入与位置 | 允许的动作 |
|---:|---|---|
| 34 | KV 位置 34，下一组三轴 `(2,6,2)`。本段用过投影 `[8,32)`，还需 `[32,64)` 和剩下的提示映射 | 持有投影的本地检查点可以开分支。取消原请求不能释放分支所需的特征。发给另一进程的请求必须拒绝 |
| 71 | 完整提示，KV 位置 71，三轴 `(15,15,15)`，末行预测 2438 尚未写入历史 | 没有剩余投影读者后可驱逐。按完整提示交接，目标重新创建本地页和 Decode 计划 |
| 72 | 在位置 71 消费 2438 后，KV 位置 72，三轴 `(16,16,16)` | 预测 13。后续继续各自递增，不把 KV 长度填到三轴中 |

[源端](../examples/qwen35/verify_media_transfer.py)分别比较分段特征、注入行、融合 embedding、位置、选中 logits 和全部模型槽。A 和从 34 开始的 B 走到相同终点。两条路径分别有自己的发布次数。B 在第 34 行以 v0 开始，之后三次发布，交接时为 v3。目标得到 `(epoch=2, version=3, length=71)`。按两行一页、`vk` 次序构造 36 个本地页组。源端连续存储时只按页计容量，线上没有源页表。

`ImageSender` 要求完整且与 `Intent` 一致的提示，`checkpoint` 再拒绝 `pending`。目标端在去除源端分块元数据前，先把带有读出、位置、图片和切分的完整视图与自身根据意图生成的预期视图比较。之后只保留 Decode 持续需要的 `Cursor` 和预测。目标没有再次调用视觉编码器。若要迁移到图片内部，还需能传送和重新授权剩余特征、行映射、预算与后续处理进度，当前 wire 不支持。

### 5.3 独立记忆不会变成 64 行语言历史

[独立记忆算例](../examples/qwen35/cross_transfer.py) 有两块各 32 行的只读 K/V。每行合计 4 个 FP32 值，共 1024 字节。初始完成 7 个查询，窗口是 `[1,8)` 和 `[6,9)`。传送生产者、内容身份、窗口、代次、查询位置及实际记忆值。源释放本地引用后，目标重新校验每一块的内容和预算，签发本地引用。

恢复后先取消一次，查询位置仍为 7。位置 7、8、9 分别可见两块、仅第二块、零块。结束时查询长度为 10，记忆始终是 64 行。关闭后占用归零。`media.resume@1` 分开计算语言位置、旋转位置与保留字节。完整的注入提示返回 0 字节，独立记忆还需要 1024 字节。这里只复制不可变记忆并恢复查询游标，没有为独立记忆实现语言模型写权的 GRANT 协议。

## 6. 版本、实现边界与取舍

| 接口 | 本版行为 | 迁移要求 |
|---|---|---|
| `@extend`、`@encode`、`@cross`、`qwen35.stage@1` | 保持模型入口、组投影和整段提交 | 新模型沿用声明生成自己的槽，不向通用协议加入层数常量 |
| `prefix.compatible@1`、`prefix.longer@2`、`spec.resolve@1` | 保留签名。兼容性比较中的布局项对应逻辑 schema，本地页布局在 Store 和 Plan 验证 | 本地键和 pin 的实现已更新。切换实现时清空旧进程的缓存，不能反序列化旧对象取得新写权 |
| `state.recover@1` | 新增纯规则，扩充了注册验证器和宿主检查 | 旧工具不能提供本版的静态诊断，需重建 `rsi-opt`。缺少规则、版本不匹配或语义复算不符均拒绝 |
| `state.transfer@1`、`qwen35.logical@1`、`qwen35.image@1`、`media.resume@1` | 保留五个效果、消息和完整图文提示的格式。增加版本、坐标、记忆保留、安装和领取前的复验 | 两端必须同意协议版本、执行策略与参数。跨版本实验限于 #37 和本版的 CPU 图文交接。未获得通用前后兼容保证 |
| Plan、Registry 和设备执行 | 在目标选择本地实现，重新分配页、索引、工作区和捕获缓冲区 | 旧 Plan 绑定变化时拒绝。只有图捕获条件不满足且尚未发射时可选已验证的 eager 路径。发射后故障不做透明重试 |

**为什么保留精确重放。** 截短 KV 会丢掉与目标前缀匹配的卷积和递推状态。为每个候选位置保存完整副本也有成本。按本例形状，一份固定终态为 `18 × (6144 × 4 × 2 + 16 × 128 × 128 × 4) = 19,759,104` 字节。4 行试算额外保留 3 个中间位置约需 56.53 MiB，尚未计算 KV、临时区和对齐。这是形状估算。选择保存策略还需要工作负载与设备实测。

**为什么拆开恢复和写权。** 让一份通用序列化记录同时充当本地 pin、分支许可和跨端 GRANT，会把作用域与重试语义混在一起。四种动作共享完整性规则，保留各自的签发者和生效点。也可以在目标从头重新执行全部输入，代价是需要原始输入、同切分计划和编码资源。恢复证据不足时保留拒绝，调用者若拥有这些条件可另发完整请求。

**交给后续 Lowering 的最小边界。** 输入必须保留版本化入口、字段与 SSA 消费关系、角色和效果、顺序化 schema、冻结段、读出和数值策略。纯 `@recover` 可以内联或折叠。涉及设备完成、重新校验、私有写入、按序列发布和跨端授权的动作需维持顺序与可观察次数。候选要能交回实际执行路径、槽覆盖、读出来源、完成与失败状态。宿主保留接受、回退和发布权。此处仅定义边界，尚未实现统一转换流水线。

## 7. 从干净源码复验

### 7.1 无外部权重

从本版仓库根目录用 Bash 运行。第一组只需要 `uv`、Python 3.12 和脚本头声明的依赖，包含 Torch 2.11.0、IREE compiler/runtime 3.15.0、safetensors 和 NumPy。首次运行可能需要安装依赖，不读取模型仓库。程序要求输出子目录尚不存在。

```bash
set -euo pipefail
mkdir -p build
OUT=$(mktemp -d "$PWD/build/state-XXXXXXXX")
export OUT PYTHONDONTWRITEBYTECODE=1
for name in input resource state; do
  uv run --no-project --python 3.12 "examples/qwen35/${name}_demo.py" --output "$OUT/$name"
done
cat "$OUT/state/state.json" "$OUT/state/after.mlir"
uv run --no-project --python 3.12 examples/qwen35/state_demo.py --output "$OUT/replayed"
diff -qr "$OUT/state" "$OUT/replayed"
```

完整检查按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 LLVM/MLIR 21.1、CMake 和 Ninja。本次为 21.1.8。设置 `MLIR_DIR` 指向 MLIR 的 CMake 目录，`MLIR_OPT` 指向对应的 `mlir-opt`。只运行 Python 且缺少外部工具时，某些变换与注册验证会跳过。

```bash
export MLIR_OPT="${MLIR_OPT:?set MLIR_OPT}"
cmake -S compiler -B "$OUT/native" -G Ninja -DMLIR_DIR="${MLIR_DIR:?set MLIR_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/native" -j2
ctest --test-dir "$OUT/native" --output-on-failure
export RSI_OPT="$OUT/native/rsi-opt"
python3 compiler/test_dialect.py "$RSI_OPT" > "$OUT/diagnostics.txt"
grep -c '^REJECT ' "$OUT/diagnostics.txt"
for f in "$OUT"/{input,resource,state}/*.mlir; do
  "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
uv run --no-project --python 3.12 examples/qwen35/test_state_transfer.py
bash examples/check.sh cpu
```

[专项测试](../examples/qwen35/test_state_transfer.py)逐一移除每个槽在目标位置的覆盖，检查重放与拒绝。另测同名重开、过期视图、适配器换版、错行、旧计划、未完成图像与重复安装。相关取消和故障测试还在[前缀试算](../examples/qwen35/test_prefix_spec.py)、[文本协议](../examples/qwen35/test_transfer.py)、[图文协议](../examples/qwen35/test_media_transfer.py)和[资源用例](../examples/qwen35/test_resources.py)中。方言负例检查指定诊断，不能仅统计非零退码。

### 7.2 固定模型和设备

按[文本模型说明](../examples/qwen35/README.md#复现)、[处理器说明](image-language.md#6-可复制的命令)和[纯 KV 模型说明](model-families.md#6-复现与后续)准备三个绝对路径。`MODEL` 为 Qwen3.5-0.8B 的 `2fc06364715b967f1860aea9cf38778875588b17` 快照，`PROCESSOR` 为对应的 `preprocessor_config.json`，`PYTHIA` 为 EleutherAI/pythia-14m 的 `cf967c0a9a04383db6f7b1108d86b2962634b4ac` 快照。权重与原始日志保留在本地。CPU 由 `uv` 读取脚本依赖。单卡使用已经分配且对当前进程可见的 GPU 和匹配的 Python 环境，需提前安装同组依赖。

```bash
export MODEL PROCESSOR PYTHIA HF_HUB_OFFLINE=1
uv run --no-project --python 3.12 examples/models/verify_models.py "$PYTHIA" --device cpu --output "$OUT/models"
uv run --no-project --python 3.12 examples/models/verify_distributed.py "$PYTHIA" --mode both --output "$OUT/ranks"
verify_state_transfer() {
  local device=$1 dst="$OUT/$1"
  local -a py=(uv run --no-project --python 3.12)
  if [[ $device == cuda ]]; then py=(python); fi
  mkdir "$dst" || return 1
  for name in recovery matrix lora streams history revision; do
    "${py[@]}" "examples/qwen35/verify_${name}.py" "$MODEL" --device "$device" --output "$dst/$name" || return 1
  done
  "${py[@]}" examples/qwen35/verify_image.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/image" --media "$dst/media" || return 1
  "${py[@]}" examples/qwen35/verify_chunks.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/chunks" || return 1
  "${py[@]}" examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/bridge"
}
verify_state_transfer cpu
cat "$OUT/cpu/recovery/recovery.json"
uv run --no-project --python 3.12 examples/qwen35/verify_transfer.py "$MODEL" --device cpu --output "$OUT/text-pd"
# 仅在准备好单卡环境后另行运行 verify_state_transfer cuda
```

单独复验第 1 节只需 `verify_recovery.py`。`verify_transfer.py` 另开两个进程核对文本交接、源端覆盖和连续两步 Decode。多进程图文与独立记忆共用 `verify_media_transfer.py`。同端比较时把 `revision`、`streams`、`matrix`、`history`、`lora`、`image`、`media`、`chunks`、`bridge` 分别与上一版运行目录 `diff -qr`。`recovery` 为新增结果，检查 3 个边界与下一步。Pythia 的 `models.json` 追加 `dense.branch`，原步骤可以分开比较。CPU 和 GPU 之间不比较文件摘要。

### 7.3 让两端使用不同版本

本项按 #37 的评审提交和本版的 Git 快照各导出一份。需要本地已有两个对象，并保留上一节的输出。下方脚本用于 `spawn`，父进程和子进程显式选择各自的源码，防止子进程从父进程的模块搜索路径导入同一版本。将这个 Python 块保存到 `$OUT/pair.py`，也可用紧随其后的 `awk` 命令从本文提取。

```python
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "torchvision==0.26.0", "pillow==12.2.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
import os, sys
from pathlib import Path

source = Path(os.environ['PREFILL']).resolve()
target = Path(os.environ['DECODE']).resolve()
root = source if __name__ == '__main__' else target
# spawn inherits sys.path. Drop both candidate trees before importing the selected one.
sys.path[:] = [p for p in sys.path if not any(Path(p).resolve().is_relative_to(t) for t in (source, target))]
sys.path.insert(0, str(root / 'examples/qwen35'))
import verify_media_transfer, model_ir, image_model, packed_model, state_ir, transfer

for m in (verify_media_transfer, model_ir, image_model, packed_model, state_ir, transfer):
    assert Path(m.__file__).resolve().is_relative_to(root)
assert hasattr(state_ir.Store, 'checkpoint') == (root == Path(os.environ['NEW']).resolve())
print(__name__, root, 'state checkpoint', hasattr(state_ir.Store, 'checkpoint'), flush=True)
if __name__ == '__main__':
    verify_media_transfer.run(*(Path(os.environ[k]) for k in ('MODEL', 'PROCESSOR')), 'cpu',
                              Path(os.environ['PAIR_OUT']), replay=Path(os.environ['REFERENCE']))
```

```bash
export OLD="$OUT/old" NEW="$OUT/new" REFERENCE="$OUT/cpu/bridge"
mkdir "$OLD" "$NEW"
git archive beec568db6d5a707666c1c1c2652c28713b3b0cd | tar -xf - -C "$OLD"
git archive HEAD | tar -xf - -C "$NEW"
awk '/^```python$/{on=1; next} on && /^```$/{exit} on' docs/state-transfer.md > "$OUT/pair.py"
for direction in forward reverse; do
  if [[ $direction == forward ]]; then
    export PREFILL="$OLD" DECODE="$NEW"
  else
    export PREFILL="$NEW" DECODE="$OLD"
  fi
  export PAIR_OUT="$OUT/$direction"
  uv run --no-project --python 3.12 "$OUT/pair.py"
  diff -qr "$REFERENCE" "$PAIR_OUT"
done
```

验证器的 `replay` 参数指向同设备参考目录。两端仍各自运行模型，发送真实状态值和授权消息。本次验证使用的参考为 #37 的 CPU 交接目录，与本版同端目录字节相同。复验历史设备版本时可单独导出 `d9b5dd7cb1934b1311bd23fb12d191400a2e1963` 的执行源码。

## 8. 联合回归记录

本版以 [#37 的 beec568](https://github.com/jiweibo/RSInfra/commit/beec568db6d5a707666c1c1c2652c28713b3b0cd) 为基线，继承 [#36](https://github.com/jiweibo/RSInfra/pull/36) 的入口契约。表中的设备数据来自同一轮验证的三个独立任务。所有数值按同设备、同参数、同切分比较。CPU 与设备不互作精确参考。

### 8.1 哪个版本跑了什么

| 证据 | 运行范围和版本 | 能支持的结论 |
|---|---|---|
| 无外部权重 CPU | [794fff3](https://github.com/jiweibo/RSInfra/commit/794fff339353a25cbe5cb924b2284092a6aa699b) 干净导出，Python 3.12，LLVM 21.1.8 | 308 项 Python 测试，含 18 项状态专项。5 组 BF16，CTest 1/1，111 项预期拒绝。3 份状态示例产物两次生成一致 |
| 真实 CPU | `b413187` 运行 Qwen 文本、图文、恢复和 Pythia，双向跨版本交接。`794fff3` 复验真实文本组合、独立文本 PD、图文 PD 和 4 项试算 | Qwen 与 #37 的 61 份同端可比产物逐字节相同，`recovery.json` 单列。跨版本各方向 7 份均相同。另一次 Pythia 两进程流水测试在 [d9b5dd7](https://github.com/jiweibo/RSInfra/commit/d9b5dd7cb1934b1311bd23fb12d191400a2e1963) 运行 |
| 单张 H20 | `d9b5dd7` 的文本、视觉、交接。Torch 2.11.0+cu130、torchvision 0.26.0+cu130、Transformers 5.14.1、Pillow 12.3.0、IREE 3.15.0 | 3 次退出 0。44、11、7 份产物共 62 份，61 份与 #37 同端相同，新增 1 份恢复结果。三次正式图文 Decode 各提交 7 段图，计数来自程序记录 |
| 本地静态验证 | [e030ff8](https://github.com/jiweibo/RSInfra/commit/e030ff8626150a239b02f6ee222fc3d6482e7287) 构建的验证器与 `794fff3` 编译器源码相同 | 回读本次 H20、#37 H20、#37 CPU 和本版 CPU 的 48、48、51、51 份 MLIR，在 `canonicalize,cse` 前后执行注册验证。此项在本地运行 |

设备运行后有两项宿主修正。逐文件核对上传记录，视觉任务与最终对应源码相同，文本和交接任务各有两个执行文件不同。**两项修正都已在 CPU 复验，未在 H20 重跑。**

- [b413187](https://github.com/jiweibo/RSInfra/commit/b41318794721bf96fbc3eb44add8646e1038fc92) 在 `paged.py` 中把复制时的页池检查复用到命中、恢复与发布前。同形换址故障被拒绝，66 份 CPU 产物与修正前相同，含 Pythia 与新的 4 项试算。本文双向跨版本实验使用这版源码。
- [794fff3](https://github.com/jiweibo/RSInfra/commit/794fff339353a25cbe5cb924b2284092a6aa699b) 在 `transfer.py` 的文本身份检查中阻止精度换代。故障注入分别覆盖 5 个时点。图文使用单独的 `ImageSender`、`ImageReceiver` 身份检查。真实 CPU 的 `matrix`、`bridge`、`recovery` 共 14 份产物与 `b413187` 相同。

### 8.2 同端、同切分结果

| 场景 | 参考和检查 | 结果 |
|---|---|---|
| 首两章的输入和权限 | 文本与 LoRA `segments=[0,3,4]`，`readouts=[2,3]`，取消 B。图文在切点 34 取消父请求后检查剩余借用 | 两者提交行数均为 `[3,0]`。伪造写许可拒绝，8 页归还。分支使用完且最后读者退出后特征占用归零 |
| [真实 4 项接受 2 项](../examples/qwen35/verify_recovery.py) | CPU 与 H20 分别用独立单请求执行和 Transformers。另从原 HF 历史副本核对 4 个试算行 | 两端在长度 8、10、11 各核对选中 logits、末行及全部 48 槽，逐元素相等。禁重放不发布，重放后只升一次版本。安装版本 1，下一输入 248045，下一预测 74455，16 页归还 |
| [文本回归](../examples/qwen35/verify_revision.py)和[冷热历史](../examples/qwen35/verify_history.py) | 两端各有基准、候选、重放三组 18 轮，以及连续 36 步。混合历史 `[0,2,2,5]`，中间的是冷请求 | 每端 3 组各 24 个损坏记录被拒绝。冷热历史 10 步、12 次逐请求对照一致。7 次单行 H20 提交共 49 段图 |
| [Multi-LoRA](../examples/qwen35/verify_lora.py)和[双流](../examples/qwen35/verify_streams.py) | 同适配器、同切分独立 HF。故意换参数的比较另列 | 每端 5 次调用，12 个发布结果和 48 槽逐元素相等，1 次取消，32 页归还。H20 三步共 6 次跨流等待。CPU 仅验证事件次序 |
| [图文](../examples/qwen35/verify_image.py)和[分块](../examples/qwen35/verify_chunks.py) | 真实权重、程序构造图片、独立 HF 对照。CPU 使用 Torch 2.11.0、torchvision 0.26.0、Pillow 12.2.0 | 每端 17 项图文、22 项同切分分块和 12 步恢复。特征、融合 embedding、坐标、选中 logits 和 48 槽在对应检查处相等 |
| [图文交接](../examples/qwen35/verify_media_transfer.py) | 同机两进程，源端只编码一次。B 交接后清零源端已退休的独立槽。A 作连续对照，同时核对 HF | 两端分别从 71/15 续跑，目标编码 0 次。首次 ACK 丢失，重复许可只安装一次。`2438 → 13 → 561 → 1822`。CPU 私有暂存故障、H20 首段发射后故障均未发布，显式 eager 恢复得到 1829。64 页归还 |
| 计划守卫 | H20 捕获代次错误和地址变化各一次。另测首段提交后异常 | 两个守卫均在发射前转入 eager，探针丢弃，图提交 0 次。异常只有 1 次调用、1 段提交，未自动重试 |
| [独立记忆](../examples/qwen35/cross_transfer.py) | 合成 FP32 单头与独立标量参考。沿用图文验证的两个进程传送记忆，取消一次再继续 | 两端最大绝对差均为 `1.1920929e-7`。另一个本地媒体组合的最大差为 `3.5762787e-7`。未加载第二种真实 VLM |
| [Pythia](../examples/models/verify_models.py) | CPU 原 5 步 8 次逐请求 HF 对照，新增 1 次独立分支。脚本阈值 `rtol=1e-5, atol=1e-4` | 实测每次 logits 和 12 个槽最大绝对差为 0。另有[流水测试](../examples/models/verify_distributed.py)，两个 CPU 子进程按 `3+1+2+1` 提交，7 行 logits 和每步 12 槽与 HF 相同 |

### 8.3 不能合并的比较

跨切分的图文提示末行及后续两步，下面依次给出 logits 最大绝对差。所有对应 greedy ID 相同，仍有 46 或 47 个槽出现差异。不能用 greedy 相等替代完整状态相等，也不能据此去掉缓存键中的 `cuts`。

| 输入 | CPU | H20 |
|---|---|---|
| 单图 | 0.140625、0.171875、0.171875 | 0.15625、0.1875、0.21875 |
| 多图 | 0.234375、0.46875、0.4375 | 0.21875、0.3828125、0.40625 |

LoRA 结果文件中 `changes["red-v2-v1"]` 的最大绝对差是 CPU `9.875`、H20 `9.8828125`。这里主动换了参数。两个版本各自与相同参数的 HF 比较，发布结果的误差均为 0。

本次未验证跨版本 GPU 交接、跨卡、跨机、进程崩溃后的恢复或性能收益。没有新增 Nsight 采集。视频和音频仍只验证描述并拒绝执行，图文 LoRA 仍拒绝。没有提供随机采样会话、约束解码状态或客户端消息的持久去重。三项 P0 的稳定接口、待办和后续 Lowering 输入见[统一规范](ir-specification.md)。
