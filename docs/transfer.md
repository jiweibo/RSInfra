# RFC 0018 · Placement 与 Prefill / Decode 的状态交接

**第二组 P0，`state.transfer@1` 与 `qwen35.logical@1`**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [核心契约](core-contracts.md) · [参数版本](multi-lora.md) · [完成依赖](streams.md) · [分页](storage.md) · [前缀历史](prefix-spec.md)

## 1. 交接的单位

Prefill 已按 `3+2` 执行了五个 token，准备把请求 A 交给独立的 Decode。第五行 logits 选出的 token 尚未作为模型输入。正确的起点是 **长度 5 的完整已提交状态和一个待交付的预测**。如果 Decode 从位置 5 重算第五行，或者把预测计入已提交长度，旋转位置、K/V 长度和递归历史都会错位。即使首 token 碰巧相同，下一次注意力和递归更新也可能已偏离。

本版本让 Prefill 负责最后一个提示词位置的 greedy 选择，Decode 独占该预测的交付权，并在下一次 `@extend` 真正消耗它。源端不得把同一个预测再发给上层。一次交接对一个序列生效。每个端点都只有一个宿主所有者，允许不同进程，但要求使用同一类后端、同一模型、参数和数值策略。宿主不假设其他进程可以解析本地票据。

```mermaid
flowchart LR
  subgraph P[Prefill 进程]
    A[Session 已提交历史] --> B[冻结写权并核对参数]
    B --> C[按逻辑顺序 gather 和序列化]
    C --> K[保留原 image 与只读引用]
  end
  subgraph D[Decode 进程]
    F[独立加载权重和适配器] --> G[校验清单与槽]
    G --> H[按目标布局写私有页并回读]
    H --> I[授权后安装 History 和完整视图]
    I --> J[领取首 token 并续跑]
  end
  C -->|字节包| G
  H -->|READY| K
  K -->|GRANT| I
  I -->|ACK| L[源端回收所有者引用]
```

## 2. 放置与可执行接口

### 2.1 计划

[完整 MLIR](../examples/mlir/transfer.mlir) 用标准 `func.func`、`func.call`、`index` 和项目属性描述宿主编排。每个 `index` 是本地调用中的消息引用。一个进程的 SSA 值在另一个进程里没有直接意义。跨边界时由传输实现取出字节，建立新的本地对象。以下摘录给出实际接线。

```mlir
func.func @handoff(%sequence: index) -> index attributes {
    rsi.contract = "state.transfer@1", rsi.wire = "qwen35.logical@1",
    rsi.prefill_rows = 4 : i64, rsi.prefill_order = "kv",
    rsi.decode_rows = 2 : i64, rsi.decode_order = "vk"} {
  %image = func.call @freeze(%sequence)
      {rsi.site = "freeze", rsi.placement = "prefill", rsi.effect = "freeze.writer"} : (index) -> index
  %ready = func.call @prepare(%image)
      {rsi.site = "prepare", rsi.placement = "decode", rsi.effect = "write.private"} : (index) -> index
  %permit = func.call @grant(%ready)
      {rsi.site = "grant", rsi.placement = "prefill", rsi.effect = "cede.writer"} : (index) -> index
  %ack = func.call @install(%permit)
      {rsi.site = "install", rsi.placement = "decode", rsi.effect = "publish.snapshot"} : (index) -> index
  %receipt = func.call @retire(%ack)
      {rsi.site = "retire", rsi.placement = "prefill", rsi.effect = "release.source"} : (index) -> index
  return %receipt : index
}
```

- [verifyTransfer](../compiler/rsi-opt.cpp) 检查入口、传输版本、页宽、物理顺序、执行角色、效果、消息来源与唯一消费。把 `@install(%permit)` 换成 `@install(%ready)` 会在普通类型检查通过后被项目 pass 拒绝。`READY` 只说明私有写入成功。
- [Route](../examples/qwen35/transfer.py) 还核对每个外部声明的契约和 native 符号。`executor.lower` 按 SSA 解析实参，将 `rsi.placement` 分派到 `Sender` 和本地 `Receiver` 或进程管道代理。异常中断这次调用。运行时持有交接状态，调用方可以重发同一阶段消息。
- `PlacedStore` 把 `rsi.*_rows` 和 `rsi.*_order` 写入现有 [storage.mlir](../examples/mlir/storage.mlir) 的 `@page_rows` 及 bank 属性。源和目标各自绑定 `reserve`、`gather`、`scatter` 和地址检查。改变目标宽度为 3 会真实改变页布局。两端约定不一致时拒绝。
- 逻辑角色和执行者实例分别验证。两个进程在受信管道中先交换本次 Store 的随机实例标识。包绑定有序的源实例和目标实例。重试必须到达同一目标实例，即使另一执行者也叫 `decode`，模型和版本完全相同，也不能安装这份快照。

### 2.2 与已有 IR 的分工

[Model IR](model-ir.md) 仍只处理输入帧、权重和状态。`qwen35.packed_extend@2` 支持当前测试适配器和基础选择，`@1` 的原调用保持兼容。旧 Engine、Session 和 PagedStore 不会自动迁移。主动选择 `PlacedStore`、`Route` 和 [双流步骤](streams.md) 即可运行本例。`@extend` 的调用者看见的历史和一个普通本地请求相同。

[State IR](state-ir.md) 的 `view`、`lease`、`delta` 和 [stage_pair 的 ODS 效果](../compiler/RSI.td) 保持不变。本协议只读取已提交 image。它不会搬运一次未完成的 append、试算写权或私有 delta。目标分配自己的独占私有页并装入整份 image。如果把迁移伪装成一次追加，会错误地增加内容版本、重复执行 GDN 或多消耗一个 token。

## 3. 字节协议与资源身份

### 3.1 数据包

| 顺序 | 字段和表示 | 目的 |
|---|---|---|
| 0 | 32 字节 `K = SHA-256(payload)` | 同一内容和交接尝试的重发键。接收方先核对完整性，再做去重 |
| 1 | 4 字节大端无符号清单长度，最多 8 MiB | 此处开始计入 `payload`，长度必须在包内并留出张量区 |
| 2 | 规范 JSON，按键排序，紧凑编码，字段限于 `identity`、`history` 和 `grant` | 明确授权对象、语义条件和交接前沿。`grant` 是本次随机许可的摘要 |
| 3 | `safetensors`，名称为 `layer0.conv`、`layer0.recurrent`、`layer3.k`、`layer3.v` 等 | 仅保存逻辑有效范围的连续 CPU 张量。检查名称全集、形状、类型、有限值及独立回读 |

所有控制消息携带同一个二进制 `K`，例如 `READY || K`、`GRANT || K || permit`、`ACK || K` 和 `ABORT || K`。`permit` 是本轮独立的 32 字节随机值，第一次授权前只在源端持有。重试使用相同的许可和包。若内容改变并重新计算 `K`，原发送方不会为改变后的 `READY` 签发许可。完整性摘要用于发现损坏和关联消息。端点和通道本身须可信。本实现不提供外部网络鉴权。

### 3.2 实际传递什么

| 类别 | 传递与检查 | 不跨进程复用的内容 |
|---|---|---|
| 计算和基础权重 | 固定 checkpoint 修订、Program 摘要、模型代次、实际加载的有序 BF16 权重字节摘要、入口、特化后的绑定摘要 | Python 对象、权重指针、设备地址、Registry 对象 |
| 动态参数 | `None` 或适配器的名字、版本、目标、rank、scale 和内容摘要。后者包含因子、基础投影及合并后的实际权重。目的端按独立材料重建和核对 | A/B 因子、合并矩阵、批内 selector 编号和源端 handle |
| 位置、数值及采样 | 文本从零起算、因果可见性、`qwen35.stage@1`、分段 RMSNorm、FP32 合并与 BF16 线性层、FP32 递归、矩阵乘精度、后端类别与框架版本。`greedy.first-index.source@1` 在并列最大值时取最小 ID | RNG 状态不参与本协议。温度采样、惩罚、停止串或已部分发出的输出需要扩展并升版 |
| 前缀与责任 | `seq, epoch, version, length`、完整已提交 token 列表、`cuts` 及待交付 `prediction`。各切分长度正且和为 `length`，追加预测后仍须合法 | 源端前缀索引、调度队列、读者 pin、试算和增量 |
| 物理约定 | 双端的实例标识、页宽和 bank 顺序。接收者按本地布局重建 | 源页号、代次、空闲链、尾页填充、Stream、Event、Graph 句柄和工作区 |

本例用 [Session](../examples/qwen35/prefix_spec.py) 的 `History` 和 [AdapterStore](../examples/qwen35/lora.py) 维护的版本。不能直接序列化 `Session.identity()`，其中包含只在当前进程有效的对象和地址。导出核对当前 view 和实际有效参数，清单给出可移植身份。导入后 `remember` 在目的端按本地 Plan、布局、权重对象、token 和切分重新建键。原参数可以命中，red v2 或合并切分都不得借用 red v1 的历史。

### 3.3 完整状态与布局转换

| 逻辑槽 | 数量与类型 | 恢复规则 |
|---|---|---|
| 全注意力 `k,v` | 层 3、7、11、15、19、23 共 12 个 BF16，形状 `[c, kv_heads, head_dim]` | 保留从 0 到 `c-1` 的全部逻辑行，按目标页表重新 scatter |
| GDN `conv` | 18 个 BF16，形状 `[1, conv_width, kernel_dim]` | 搬运对应层整个因果窗口，不能从 KV 重推 |
| GDN `recurrent` | 18 个 FP32，形状 `[1, value_heads, key_dim, value_dim]` | 搬运同一步完整矩阵，禁止降精度或替换为零状态 |

例如 `c=5` 时源端为 `4+1` 两组页，物理 bank 顺序 K、V。目的端为 `2+2+1` 三组页，物理顺序 V、K。逻辑行 `p` 的页索引为 `p // page_rows`，页内位置为 `p % page_rows`，bank 由目标的逻辑槽映射选择。每侧都使用本地物理代次。复制后从新页按目标规则回读，与包内全部有效行逐元素核对。原请求的最后三行无效填充不会成为历史。

## 4. 写权、提交与回收

```mermaid
sequenceDiagram
  participant P as Prefill
  participant D as Decode
  P->>P: freeze 保留 c 和版本 v，封锁本地写者
  P->>D: 快照 K
  D->>D: prepare 校验，分配，复制，完成，回读
  D-->>P: READY K
  P->>P: 复核原历史并永久让渡本次写权
  P->>D: GRANT K 及许可
  D->>D: install 一次交换，epoch 加一
  D--xP: 首次 ACK 丢失
  P->>D: 重发同一 GRANT
  D-->>P: 返回已存 ACK，不重复安装
  P->>P: retire 撤销本地名字，释放所有者引用
  D->>D: claim 一次，输入预测并推进到 c 加一
```

| 源端状态 | 目的端状态 | 当前可见性和下一条合法操作 |
|---|---|---|
| `idle` | 无记录 | 只有源端能写。拒绝在途、排队、试算、缺最后一次读出及没有下一行容量的历史 |
| `frozen` | 无记录或已准备 | 源端保留已提交 image 和参数，但 `_busy` 排斥新写者。目的端保留私有页、参数引用和序列名，`view` 和 `ledger` 中仍不可见。可以重发或由源端取消 |
| `granted` | 已准备 | 源端不可单方面回滚。复核目标模型、参数版本、页代次及独占性后才能发布。此时可以出现暂时没有写者的间隙 |
| `granted` | 已发布 | 目标具有写权。`epoch` 加一，`version` 和 `length` 不变。源端收不到 ACK 时保持冻结并重发，绝不能按超时恢复写权 |
| `retired` | 已发布或已关闭 | 旧名字禁止在源 Store 重新打开。源端关闭时释放所有者引用，已有 pin 独立保留旧页。目标记住结果，重复授权仅返回同一 ACK |
| `cancelled` | 已撤销 | 授权前取消使旧 epoch 失效，源端可从原前缀继续。目标保存撤销记录，拒绝迟到的包，释放准备阶段的页和参数引用 |

`Receiver.install` 是接收端唯一的可见性切换点。所有可失败的模型、布局、授权与设备校验在它之前完成。单个宿主顺序更新 `_owners`、`_current`、`ledger` 和去重状态，不在中间调用外部回调。`claim` 单独控制输出交付，第二次领取失败。`PlacedStore.acquire` 要求首次 Decode 恰好输入该 token，拒绝提前、错位和漏领。正常续跑才增加内容版本。若交付前发生取消，旧输出失效，关闭该请求。已经交付给上层的 token 不能撤销。

### 4.1 为什么发布前必须复核分配

在缩小模型上，先让 `prepare` 完成并回读，再把目的端 `pool` 换成形状、类型完全相同的零张量。仅核对布局、页表和代次的初版会发布错误的 12 个 K/V 槽，索引为 `6、7、14、15、22、23、30、31、38、39、46、47`。这说明逻辑名称和物理页号不能证明刚才写入的存储仍在。

修订后的 `PlacedStore` 在本地保留绑定时的分配对象和地址。换址必须重新绑定。`prepare` 按逻辑槽顺序计算内容摘要，`install` 再从当前页和固定槽回读并核对。只在同一地址清零也会被拒绝。测试先验证两次失败都没有出现新的 `view` 或 `ledger`，再恢复原私有数据并用同一许可完成一次安装。本地地址和验证用的对象引用均不进入传输包。双重回读有额外成本，未来可以在有严格分配器隔离和写权限证明时替换。

### 4.2 出错时如何处理

| 情况 | 验证与处置 |
|---|---|
| 包截断、字段越界、额外指针或 Graph 字段、缺任一类槽、递归精度错误 | 在目标占用物理页前拒绝。源端仍持有完整状态，可重发原包或在尚未授权时撤销 |
| 基础权重字节变化、错误适配器或数值策略、目标实例变化 | 身份比较失败。不能静默退回基础参数，也不能向陌生实例重放许可 |
| 缺页、scatter 或回读失败 | 不安装。设备可排空时归还全部临时页。完成未知则保留对象和页、停用 Store，不返回 READY |
| `ABORT` 早于数据包、重复 `READY` 或 `ACK`、延迟 `GRANT` | 提前撤销也保留记录。相同尝试返回原答复。续跑或关闭后的旧授权不会重置历史和输出责任 |
| 已授权后客户端取消 | 源端不能重新获得写权。向目标确认发布状态，由目标取消并关闭。重复消息只用于核对曾经发生的安装 |
| 进程消失、丢失所有去重状态或永久断链 | 保持未确认状态，不自动转给新实例。生产环境需要持久化的授权与去重记录、外部仲裁及输出恢复策略。本例没有崩溃恢复能力 |

## 5. 验证方法

[缩小模型回归](../examples/qwen35/test_transfer.py) 在同一进程同时持有两个独立池，确认池地址不同、36 个固定槽的存储地址集合互不相交，逐 bank 检查目标真实行。还验证旧读者 pin、无适配器、缺读出、错误授权、错执行者、错误输入、取消时序、重发、故障隔离和容量不足。填写另一套地址或只给 KV 的实现无法通过这些检查。

[真实双进程路径](../examples/qwen35/verify_transfer.py) 使用 `multiprocessing` 的 `spawn`。父进程负责 Prefill 和独立的本地同步对照，子进程负责 Decode。两者分别加载固定 checkpoint 和 red v1 测试因子，独立创建设备上下文、Plan、参数和页池。实际通道用 `send_bytes` 和 `recv_bytes`，不共享 Python 张量或 CUDA IPC 句柄。故障注入会重复准备，第一次安装后抑制 ACK 并返回测试标记，源端尝试旧写失败后重发授权。每次 Decode 后再投递一次延迟授权，检查当前 view 未变。

不同进程的虚拟地址数字没有可比性。此处检查不同进程身份、发送的逻辑字节、独立分配和释放后的非别名行为。源端在 ACK 后、目标读取验证前，将本测试中已无其他读者的旧池和固定槽全部清零。目标另经**仅供测试的反向通道**送回按槽编号排列的完整状态和续跑 logits，由父进程和从未迁移的同步 Store 对照。该通道不参与建立 Decode 状态。只保存结果摘要，不将原始快照写入证据文件。

### 5.1 复现

按[工具说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 MLIR 21.1.8 和[固定的模型快照](../examples/qwen35/README.md#复现)。运行时需要两个模型副本及宿主传输缓冲区。输出目录须为新目录。CUDA 命令在已准备的环境内只暴露一张已获分配的设备。

```bash
build/native/rsi-opt examples/mlir/transfer.mlir --rsi-verify-program -o /dev/null
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_transfer.py
uv run --no-project --python 3.12 examples/qwen35/verify_transfer.py "$MODEL" --device cpu --output build/pd-cpu
python examples/qwen35/verify_transfer.py "$MODEL" --device cuda --output build/pd-gpu
```

`transfer.mlir` 保存实际调用计划，`transfer.json` 分别记录源、目标、Prefill、恢复和 Decode。对照组使用原同步 `Engine`、原 `4/kv` 布局并保留自己的历史。交接双方的模型计算使用 [RFC 0017](streams.md) 的入口。所有比较限定在同一设备、同一配置、同一 `3+2+1+1` 切分下。

### 5.2 固定快照实测

使用 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` 和第一组的 red v1 非训练因子，目标为第 0 层 `up_proj`，seed 17、rank 2、scale 1。输入分两段 `[248045,846,198]` 和 `[3710,369]`。最后两项对应 `What is`。表中预测属于该行完成后的下一位置。

| 已完成阶段 | 长度与内容版本 | CPU 预测 ID | 单张 H20 预测 ID | 同设备本地对照 |
|---|---|---:|---:|---|
| Prefill 第一段 | 3，v1 | 220 | 220 | logits 最大绝对差 0，48 槽相等。中间读出不交付 |
| Prefill 第二段 | 5，v2 | 279 | 279 | logits 最大绝对差 0，48 槽相等 |
| 目的端安装 | 5，v2，epoch 从 1 变为 2 | 279 | 279 | 直接领取同一个待交付 token，48 槽相等。此处无模型调用 |
| Decode 输入 279 | 6，v3 | 6463 | 6463 | logits 最大绝对差 0，48 槽相等 |
| Decode 输入 6463 | 7，v4 | 1881 | 1881 | logits 最大绝对差 0，48 槽相等 |

两个环境都观察到源端两组页转换为三组目标页。一次完整数据包在本次 CPU 环境为 19,825,863 字节，在 CUDA 环境为 19,825,870 字节，包含清单和张量编码头。框架版本字符串等字段会影响包长。管道两次发送数据包、两次请求安装、注入一次 ACK 丢失，目的端只安装一次。两次续跑后的额外本地重复授权均未回退状态。目标只执行两步模型调用。源、目标和本地同步对照各自回收 16 组页。

| 场景 | 已验证边界 |
|---|---|
| 协议模型 | 缩小的全深度模型和可控故障。可以检查私有可见性、过期写权、同进程分配地址与读者寿命 |
| CPU 两进程 | 实际创建独立进程，传输完整快照并继续推理。设备流由宿主协议模拟 |
| H20 两进程 | 两个独立 CUDA 上下文共用一张已分配 H20，真实模型和页复制，状态经主机内存传输。单独的双流观测见 [RFC 0017](streams.md) |
| 尚未验证 | 跨 GPU、跨节点、网络丢包、RDMA、独立故障域、持久化仲裁、异构数值策略或 CUDA Graph 的跨进程复用 |

## 6. 取舍和演进

本路径为正确性参考。它额外计算有序权重摘要，复制逻辑状态，经宿主编码和目标回读，还会保留去重记录。没有测量吞吐或延迟。当前路由一次迁移一个请求，目标要求新序列名，去重和退休记录在两个活跃 Store 的生命周期内有效。长期运行需要明确记录淘汰、确认窗口和新实例的恢复条件。服务侧的输出也需要持久化消费确认，才能把进程内一次领取扩展到跨故障的客户端语义。

协议版本独立于模型 ABI 和存储布局。新的编码或可见性规则需要升级 `rsi.wire` 或 `state.transfer`。改变物理页宽和 bank 顺序只需双方校验相同的迁移计划并各自降低。引入新的状态槽、位置策略、采样历史或数值语义时应先更新逻辑快照与兼容检查，再考虑直连传输。对分块变化和跨设备数值不作逐位承诺。
