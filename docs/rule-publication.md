# RFC 0013 · 规则位宽、试算验收与取消的发布边界

[RFC 0014](binding-evidence.md) 继续核对状态投影、模型配置、执行站点及重放证据。

**P0，修订已实现**　[Issue #11](https://github.com/jiweibo/RSInfra/issues/11) · [冻结评审附录 B](ir-architecture-review.md#b--等价改写错误规则和取消) · [连续调度](scheduling.md) · [前缀与推测](prefix-spec.md) · [一步执行](engine-ir.md)

## 1. 适用版本和问题

审查以 `2e5634b` 为实现、`68275e4` 为报告版本。两者保留原样。旧版在默认规则上完成了 18 轮差分，接入等价改写后仍可能误收草稿。另一个不依赖规则变化的问题是等待中的取消会留下过期待决项。本修订收紧宿主解释子集、调度准入和发布前验收。无需新增方言。前提是 Runtime 和固定适配器可信，候选只通过受限规则提出决定；不在进程内隔离恶意 Python、设备故障或并行调度线程。

## 2. 标量规则的确切含义

[规则执行器](../examples/qwen35/rules.py) 必须先执行 MLIR verifier，再把无递归、单块、直接调用的每个 SSA 结果按真实类型解释。以下是来自 `@compare` 的原始计算和等价变体，两段分别使用同一组输入。

```mlir
%take = arith.andi %open, %same : i1
```

```mlir
%real = arith.andi %open, %same : i1
%onebit = arith.constant true
%zero = arith.addi %onebit, %onebit : i1
%take = arith.ori %real, %zero : i1
```

第二段中的 `1+1 mod 2=0`。MLIR 21.1.8 规范化可消掉这组常量和 OR。原来 Python 得到整数 2 并按真值通过。新解释器在每条固定宽度算术指令之后截断，输入、返回、比较条件分别做类型检查。

| 类型或操作 | v1 支持的语义 | 必须拒绝 |
|---|---|---|
| `index` | 非负 64 位宿主索引，合法范围 `[0,2^63−1]`，数学运算后检查界限。约束覆盖输入、常量、加载和中间值 | 布尔冒充索引、负数或溢出，不能依赖索引回绕 |
| `i1` | 外部值严格为 bool，算术结果只保留最低位，比较结果为 bool | 整数 1、2 或任意非布尔真值作为谓词 |
| `i8/i16/i32/i64` | 外部值为非负位型，指令结果按 `2^w` 取模，负常量按补码读取 | 域外输入、其他位宽、有符号类型拼写和向量算术 |
| `addi/subi/muli`、位运算 | 按结果类型执行，`andi/ori/xori` 为按位逻辑 | 未支持的溢出标志、未建模的毒值 |
| `divui/remui/ceildivui/minui/maxui` | 无符号操作数 | 除零、精确除法标志和未实现的带符号除法 |
| `cmpi`、`select` | 全部十个整数谓词，带符号次序按最高位解释，选择严格使用 `i1` | 非法谓词或非标量选择。两个分支之前的 SSA 指令均须可计算 |

索引检查是一种受限 ABI。拒绝可能发生在规范化之前；本项目不承诺任意含未定义行为或超界中间值的程序可逆。标准 MemRef 仍只接受已验证的一维行复制。可运行的完整程序见 [prefix-spec.mlir](../examples/mlir/prefix-spec.mlir)，等价变体和工具调用见 [test_safety.py](../examples/qwen35/test_safety.py)。

## 3. 决定、权限和线性化点

| 值 | 权威来源 | 消费及寿命 |
|---|---|---|
| `View(seq,epoch,version,length)` | Store，比较当前对象身份 | 取消或成功发布使旧授权失效，不能由请求重建同字段对象来复用 |
| `History` | Session，随成功提交追加 token 和切分 | 取消保留前缀、切分和末行预测，刷新 view。关闭时移除 |
| `Ticket` | 已核验 History 加不可变草稿和恢复能力 | 只关联一个排队阶段和基础 view。重放重新发票，只覆盖已验证的 ID 切片 |
| `Proposal` | `Trial` 以规则和目标预测生成候选 | 只交给本次 `Engine._finish`。字段为票据、接受数、发布位、重放数、右端点、允许输出位和下一输入 |
| `delta` | `Batch.stage` 在各槽复制与完成后交回 | 只有全部决定检查通过才能交给 `finish`，退出时释放未决写入和页 |

```mermaid
flowchart TD
  W[提交已知输入或申请 Trial] --> Q[队列准入]
  Q -->|额度不足| Q
  Q -->|取消| X[刷新代际并终止待决项]
  Q -->|通过| S[一次模型调用与私有暂存]
  S --> G[Engine 独立验收]
  G -->|不一致或取消| F[等待完成并丢弃]
  G -->|部分接受| R[丢弃试算并重放已验证切片]
  R --> Q
  G -->|全部接受或准确重放| P[一次发布全部槽]
  G -->|零接受| Z[保留历史并使用原预测]
```

`Scheduler.submit` 继续允许普通 prefill 和单行 decode 默认接受全部输入。`kind=trial/replay` 由 `Session.trial` 管理，手写决定函数也不能代替授权。当前调度器可以保留同一 Session 中其他序列的工作。普通 tick 只选普通项，Trial 的 tick 只选自己的票据。真实模型打包仍使用 RFC 0006 的 ABI，票据只在宿主流转。

**独立判据**在 [acceptance.verify](../examples/qwen35/acceptance.py)。决策函数接收 logits 的副本，可信端使用未交给它的原输出。设 `k>0`，`d` 为票据内的输入，`g[0]` 为先前已验证末行的预测，`g[1:k+1]` 来自本次 k 行目标输出。独立寻找最小的 `i` 满足 `d[i] != g[i]`，不存在时取 k。其结果必须等于规则提出的 a。还必须逐项核对类型、票据、实际输入、输出行数和以下关系。验收器不调用可替换的 `@compare` 或 `@resolve`。

| 条件 | 当前写入 | 右端点与下一输入 |
|---|---|---|
| 取消或部分接受且不能重放 | 丢弃 | c，不输出 |
| `a=0` | 丢弃 | c，取原末行预测 |
| `0<a<k` 且允许重放 | 丢弃，排队 `d[:a]` | 暂时无可见输出。重放成功才一次提交至 `c+a`，取重放末行预测 |
| `a=k` | 发布全部槽 | `c+k`，取额外预测 |

当前没有精确 GDN 中间态，因此不会仅裁 KV。接受数由试算切分决定，重放修正值按重放切分独立核对。没有承诺跨切分等价、逐 token 草稿概率校正或随机采样。任何错误决定在调用 `Batch.finish` 前中止，旧状态和值域均保持。已发射的失败尝试消耗预算，不自动重试。每条序列是发布单位，不提供跨请求事务。

## 4. 取消和失败

分页 Store 唯一拥有 epoch 和槽引用。Session 通过失效通知移除对应 view 的排队工作、更新 History、撤销 `pending` 和票据。直接 `store.cancel` 与 `scheduler.cancel` 走相同通知。重复取消旧 view 显式拒绝，不增加当前 epoch。已发射的写者继续持有临时页直到完成，取消不能抢先释放。未发射的错误、失效决定、异常返回和重放失败都不能遗留可用旧票。关闭仅允许无在途写者，已有只读前缀的 pin 仍需由缓存退役释放。没有 Session 的独立调度器保留其旧版过期项拒绝检查。

## 5. 逐项验收与迁移

| #8 冻结副本的实测 | 修订后所要求的结果 |
|---|---|
| 错误草稿 17，原版/恒零 OR/规范化/`ne` 依次接受 0、1、0、1 | 前三者均为 `(0,false)`，原长度 3、版本 1 不变。`ne` 在发布前报 `greedy decision` |
| 直接入队 trial 导致 3→4 | 准入拒绝，无新写者。旧调度演示改用真实 Trial 和独立产生的候选，轮次与页预算不变 |
| 普通等待取消后 `stale history` | 保留 3 行，epoch 1→2，旧授权不能重用 |
| 延期后取消留下 pending，另一条 B 被移除且零次执行 | 等待、行预算或页数延期下均清理，B 只调用一次并提交一个版本，引用守恒 |
| 仅测试接受范围无法核对修正结果 | 注入错误长度、布尔冒充整数、修正输入、重放能力及旧回调均拒绝，原 48 槽相同 |

从根目录设置已构建的工具后运行。未设置 `MLIR_OPT` 时只运行原始和等价变体，不能据此认定已进行外部规范化验证。

```bash
MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt" \
  uv run --no-project --python 3.12 examples/qwen35/test_safety.py
uv run --no-project --python 3.12 examples/qwen35/test_prefix_spec.py
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace
```

选择显式票据和非候选判据，可以保留原模型输入与候选规则的合法改写。仅禁止改写无法防止默认取消路径失效，仅检查类型也无法发现 `eq→ne`。规则接口仍为 `@1`，调用方必须迁移直接提交的试算。过去的审查结论始终指向原版本。
