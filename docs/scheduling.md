# RFC 0010 · Engine Scheduling IR 与连续组批

当前 `schedule.grant@2` 另外读取 [RFC 0014](binding-evidence.md) 的 `page_rows` 输入。文中旧计算片段记录宽度 4 的 v1 形式。缩小模型回放使用经验证的 Trial，草稿由两次不发布的准备调用生成，这两次独立输入准备不计入调度预算。

当前规则与发布行为以 [RFC 0013](rule-publication.md) 为准。试算与重放必须经 Session 准入，取消会同步更新等待队列和历史。

**P0 规范与宿主执行**　[Issue #7](https://github.com/jiweibo/RSInfra/issues/7) · [共用接口图和术语](storage.md) · [一步执行](engine-ir.md) · [执行计划](execution-plan.md) · [模型](model-ir.md) · [缓存与推测验收](prefix-spec.md)

## 1. 从一次步骤到持续调度

[Engine.step](../examples/qwen35/engine_ir.py) 已经能执行合法的任意打包帧，但它不决定如何从等待队列选出工作。本层对一次到达流反复应用相同的额度规则。控制面只决定哪些输入可以在本轮执行，状态持有者保留拒绝权。目标是可解释地限制工作量、使不同序列有进展，并明确为什么没有发射。当前实现无后台网络服务、到达时间预测、并行调度线程或跨设备抢占。

| 字段 | 类型和单位 | 前置条件及所有者 |
|---|---|---|
| `Work(view,tokens)` | 旧快照引用、待输入 ID 的有序元组 | `submit` 校验身份、上下文、词表及重复请求。每个 seq 最多一个等待项，一个在途写者 |
| `kind` | `prefill / decode / trial / replay` | prefill 可切块，decode 恰好 1 行，后两者保持调用方指定的切分。无法放入最大预算的不可分工作拒绝准入 |
| `read, retire` | `i1` | 最后一块是否读出、成功完成后是否关闭序列。trial 必须读出全部试算行 |
| `budget, cap, limit` | 每轮最大目标行数、每项上限、本轮可用行数 | `0 ≤ limit ≤ budget < 2³¹`，默认均为 4。每轮重新计数，不能预支下一轮 |
| `left, remaining, free, tail` | 项剩余行、轮剩余行、可用页组、`c mod 4` | 按此次扫描已经选择的工作扣减。实际页数由 Store 再次检查 |
| `q, pages, row_limited, page_limited` | 两个非负 `index` 和两个 `i1` | 本项获准行数、私有页数及两类限制的证据。未获准时两项开销均为 0 |
| `frame, published, next` | 本轮实际帧、每序列可见版本或空、下轮队列 | 从真实执行记录和决策构造。`published[seq]=None` 表示丢弃，未派发的轮次没有帧 |

## 2. 可运行策略与独立守卫

[实际 MLIR](../examples/mlir/schedule.mlir) 包含纯函数 `@grant` 与 `@read_count`。二者只读标量输入，不持有页表或写权。以下为额度计算的连续摘录。

```mlir
%slots = arith.muli %free, %four : index
%reserved = arith.minui %slots, %tail : index
%room = arith.subi %slots, %reserved : index
%want = arith.minui %left, %cap : index
%budgeted = arith.minui %want, %remaining : index
%fit = arith.minui %room, %budgeted : index
%short = arith.cmpi ult, %fit, %left : index
%blocked = arith.andi %atomic, %short : i1
%skip = arith.ori %blocked, %busy : i1
%q = arith.select %skip, %zero, %fit : index
```

写时复制要求先给旧尾页的有效行留位置。故 `room=max(0,4×free−tail)`。只允许可切分的工作缩短。若 `q>0`，`pages=ceil((tail+q)/4)`。`read_count` 对 trial 返回 q，对完成且请求读出的普通工作返回 1，其余为 0。宿主按段将局部末 n 行转换为当前帧读出下标。

[Scheduler](../examples/qwen35/schedule.py) 在绑定时通过标准 MLIR verifier 和 `Rules` 检查签名、版本及支持的算术操作。运行时独立核对 `q≤min(left,remaining,cap)`、在途排除、不可拆分、读出个数及 `store.cost`。错误建议报 `illegal row grant`、`illegal page grant` 或 `invalid read count`，禁止直接触发写入。改变策略无需修改 Model IR。更换页宽必须同时更新存储和调度公式并重新绑定。

## 3. 事件、效果和进展

1. **到达与等待**。先用 Store 打开空状态或合法分支，`submit` 追加工作。按队列扫描，每项每轮最多选中一次。视图版本变更时报 `stale queued work`，调用方应丢弃过期输入、从最新请求历史重新提交。等待中的取消用 `cancel` 撤销并移除等待项。
2. **准入和退让**。`in-flight`、`pages`、`row-limit` 分别记录在途冲突、可用页不足和行额度不足。没有获批的工作保持原顺序。继续检查后续序列，使较小的合法工作能前进。零预算或空队列不调用模型。调度预测不锁页，Engine.acquire 一次预留整批，失败时回滚所有预留。
3. **发射**。交给既有 `@step` 的只有有序 `Work` 和 `readouts`。一轮最多一次 `@extend`。计费以真实提交计算的有效行 T 为准，试算、丢弃和从头重放都占本轮目标行额度，`R=0` 不免计。发射前预留失败为 0，发射后失败保守计整批。draft 模型的计算不在该预算内，本版不运行 draft 网络。
4. **验收与退出**。运行中的取消通过决定函数使 epoch 失效并明确丢弃，其他序列可独立发布。丢弃项不自动进入下一轮。成功但尚有输入的项带新 view 放到所有未获批项之后。完成项若设置 `retire` 则关闭并释放引用，否则保留给下一次 decode、显式恢复或共享。异常后保留未选项，已选项必须由调用方重新核实，避免隐式重复发射。

轮转优于每轮让最长 prefill 重新占据队首。对有限等待集合、持续补充的正额度和最终可满足的页需求，未获批项会先于刚执行过的长项得到机会。永久占用的 pin、不能释放的在途结果或不可满足的容量不保证进展，外部需回收、拒绝或恢复。v1 实现延期和从保留快照恢复，未实现把活跃状态迁出设备的抢占。只调度有效行，暂存的完整 GDN 副本由宿主分配，尚无设备显存字节配额，分配失败按步骤错误处理。

## 4. 可重放的公共例子

初始 `P=13` 组物理页，每页 4 行，每轮 4 行。下表来自[固定到达流](../examples/qwen35/test_schedule.py) 的实际回放。`c/v` 是长度和已发布版本。单段的 `segments=[0,q]`。A 与 B 的初始长度也由队列逐块计算。第 12 轮直接从 A 快照分支，第 15 轮注入只接受两行的结果，后续 RFC 将此决定接入实际前缀查找与校验。

| 轮 | 队列和剩余输入 | 可用页 前→后 | 获批与原因 | 位置、读出 | 发布与下一步 |
|---|---|---|---|---|---|
| 1 | A 7 | 13→12 | 4，行上限 | 0–3，`[]` | A 4/1，余 3 |
| 2 | A 3 | 12→11 | 3，完成本段 | 4–6，`[2]` | A 7/2，等待追加 |
| 3–10 | B 32，每轮少 4 | 11→3，每轮占 1 页 | 每轮 4 | 第 i 块为 `4i…4i+3`，i 从 0 到 7，最后一轮读 `[3]` | 每轮长度加 4、版本加 1，最终 B 32/8 |
| 11 | A 3，B 1 | 3→2 | 3+1，预留 2+1 页 | `[7,8,9,32]`，`[2,3]` | `segments=[0,3,4]`。A 10/3，取消 B，保留 32/8，epoch 变 2 |
| 12 | C 从 A 的 10 行分支 | 2→1 | 1，私有尾页 | `[10]`，`[0]` | C 11/1，A 10/3 |
| 13 | C 试算 4 | 1→1 | 需 2 页，延期 | 无帧 | 保留 C，显式关闭 B 后释放 8 页 |
| 14 | C 试算 4 | 9→9 | 本轮只给 3 行，延期 | 无帧 | 仍保留 C |
| 15 | C 试算 4 | 9→9 | 4，试算后丢弃 | 11–14，`[0,1,2,3]` | C 仍 11/1，另提交两行重放 |
| 16 | C 重放 2 | 9→8 | 2，使用 2 页，释放旧尾页 | `[11,12]`，`[1]` | C 13/2，等待修正输入 |

前 16 轮共 14 个模型步骤，目标行数 `7+32+4+1+4+2=50`，可见长度不能用累计工作量推算。另一测试在 a 到达 9 行、b 到达 1 行时依次产生 `[a]` 和 `[b,a]`，第二轮边界为 `[0,1,4]`，b 完成即释放。没有把每轮帧作为策略输入。

## 5. 验证与迁移

```bash
build/native/rsi-opt examples/mlir/schedule.mlir --rsi-verify-program -o /dev/null
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace
```

五项测试覆盖两次相同到达重放、轮转与退出、在途与过期、非法额度和失败无自动重试。测试采用缩小的 24 层模型，`--trace` 输出每轮队列、额度、帧、版本和回收记录。记录用于审计，不能取代调度计算。旧的手动 `Engine.step` 仍可独立使用。下一版若增加优先级、抢占或异步多步，应继续保留与候选无关的运行时合法性检查，并显式表达新的等待与恢复条件。
