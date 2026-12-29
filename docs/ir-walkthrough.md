# 跟跑混合批，再换掉一个算子

[返回 IR 导读](ir-guide.md) · [真实权重 CPU](#用真实权重对账) · [Multi-LoRA 到 PD](#跟踪一条-red-请求) · [可选 GPU](#辨认-graph-证据) · [源码导航](#源码导航) · [独立复审](ir-system-review.md)

前半程只需 CPU，目标是能自己回答「哪一步决定了四行、两行和三行」。后半程用真实权重核对同一批请求，再换到一条独立的组合用例。命令在 Bash 中从上到下执行，首次下载依赖和真实模型验收所需时间另计。

## 无权重跑到第 11 轮

准备 Git 2.23+ 和 [uv](https://docs.astral.sh/uv/)。以下命令把 [PR #19](https://github.com/jiweibo/RSInfra/pull/19) 的 `test/ir-graph-h20` 固定到完整提交。请从没有 `rsinfra-read` 子目录的地方开始。若已有该提交的干净副本，从它的根目录直接运行第二段。把本文留在手边，示例代码所在的旧提交尚未包含这份导读。

```bash
rev=0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83
git init -q rsinfra-read
cd rsinfra-read
git fetch --depth=1 https://github.com/jiweibo/RSInfra.git "$rev"
git switch --detach "$rev"
git rev-parse HEAD
```

最后一行应和 `rev` 完全相同。`uv` 按脚本头准备 Python 3.12、PyTorch 2.11.0、IREE compiler/runtime 3.15.0、NumPy 和 `ml-dtypes`，首次需要联网或已有缓存。这里无需单独安装 CUDA、LLVM 或 `rsi-opt`。后文一直使用同一个终端里的 `$OUT`，需要重跑时重新创建它。

```bash
mkdir -p build
OUT=$(mktemp -d build/guide.XXXXXXXX)
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace > "$OUT/rounds.json"
uv run --no-project --python 3.12 python - "$OUT/rounds.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    rounds = json.load(f)
r = rounds[10]
print(len(rounds), r["round"], r["charged"], r["free"], r["free_after"])
for key in ("tokens", "segments", "positions", "past_splits", "readouts"):
    print(key, r["frame"][key])
print(r["published"])
PY
```

```text
16 11 4 3 2
tokens [7, 8, 9, 5]
segments [0, 3, 4]
positions [7, 8, 9, 32]
past_splits [0, 7, 39]
readouts [2, 3]
{'A': {'seq': 'A', 'epoch': 1, 'version': 3, 'length': 10}, 'B': None}
```

首行依次是总轮数、当前轮、计费行数、执行前后空闲页组数。[`tiny()`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_packed_model.py#L18-L37) 用固定种子生成小张量，保留 24 层和 48 个槽。A 的输入 ID 恰好等于位置，B 的 ID 为 `5`，位置却是 `32`。先分清这两个坐标，再看下标 `3` 为什么能选中 B。

### 只改 B 的决定

`published.B` 没有告诉你 B 还剩多长。把下面这个小实验写到刚才的临时目录。它按[原测试](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_schedule.py#L24-L45)构造前 11 轮，从 Store 直接打印两份 `View` 和最后四个事件。`--keep-b` 只关闭取消分支。

```bash
cat > "$OUT/mixed.py" <<'PY'
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""在 RSInfra 仓库根目录运行。默认取消 B，加 --keep-b 提交 B。"""
import argparse
import sys
sys.path.insert(0, "examples/qwen35")
import torch
from engine_ir import Engine
from packed_model import PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from test_packed_model import tiny

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--keep-b", action="store_true")
args = parser.parse_args()
torch.set_num_threads(2)
model = PackedModel(*tiny())
db = PagedStore(model, 13)
session = Session(Plan(Engine(model, store=db)))
s = session.scheduler
for name, n in (("A", 7), ("B", 32)):
    s.submit(session.open(name), range(n))
    while s.waiting:
        if not s.tick():
            raise RuntimeError("准备历史时未获准执行")

s.submit(db.view("A"), (7, 8, 9))
s.submit(db.view("B"), (5,), kind="decode")

def decide(item, scores):
    if item.view.seq == "B" and not args.keep_b:
        db.cancel(item.view)
        return None
    return item.view.length + len(item.tokens)

out = s.tick(decide=decide)
r = s.rounds[-1]
print(r["charged"], r["frame"]["readouts"], list(out), db.free)
print(db.view("A"), db.view("B"))
print(db.events[-4:])
PY
uv run --no-project --python 3.12 "$OUT/mixed.py"
uv run --no-project --python 3.12 "$OUT/mixed.py" --keep-b
```

| 模式 | 首行输出（计费、读出、返回的请求、空闲页组） | B 的 `View` | 最后一个事件 |
|---|---|---|---|
| 默认 | `4 (2, 3) ['A'] 2` | `epoch=2, version=8, length=32` | `('discard', 'B', None)` |
| `--keep-b` | `4 (2, 3) ['A', 'B'] 1` | `epoch=1, version=9, length=33` | `('commit', 'B', 33)` |

两次都有 `stage B 32→33`，且 A 都是 `length=10`。**暂存过不等于已发布**。去掉 `--keep-b` 再运行第一条 `uv` 命令即可复原。每次都创建新 Store，无需改仓库文件。

再试着只改读出。给临时脚本中 B 的 `s.submit` 加上 `read=False`，保持默认取消，首行变为 `4 (2,) ['A'] 2`。计算量仍按 4 行计费，B 的更新仍然先暂存再丢弃。删去 `read=False` 就能恢复两行读出。

## 跟着四行进入模型

下面两段 MLIR 都是原文件的连续节选，需要所在模块的声明和宿主绑定，不能单跑。

先看 [schedule.mlir 的 `@read_count`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/schedule.mlir#L26-L35)。前一个函数 [`@grant`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/schedule.mlir#L3-L24) 已依据剩余行数、页数和写者冲突给出 `q`。第 11 轮 A 获准 3 行，B 获准 1 行。

```mlir
%last = arith.cmpi eq, %q, %left : index
%emit = arith.andi %last, %requested : i1
%ordinary = arith.select %emit, %one, %zero : index
%count = arith.select %trial, %q, %ordinary : index
```

1. `%last` 检查这次是否吃完该项剩余输入。A 的 `3==3` 和 B 的 `1==1` 都成立。
2. `%emit` 再看请求是否需要预测，两个请求都需要。`i1` 是一位布尔值。
3. `%ordinary` 让普通工作取 1 行或 0 行。
4. `%count` 让试算读出全部 `q` 行，普通工作沿用上一步。宿主用累计右端点 `3`、`4` 各减一，得到 `[2,3]`。可以回看第 1 轮，A 只处理了 7 行中的 4 行，`readouts=[]` 仍能推进状态。

再看 [engine-step.mlir 的 `@step`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/engine-step.mlir#L19-L26)。`func.call` 表示调用，箭头左右是输入和输出类型。这里的 `index` 票据指向这一次调用的宿主对象表，不能拿它当页地址。

```mlir
%frame = func.call @pack(%work, %rows) {rsi.site = "pack"} : (index, !rows) -> !frame
%lease = func.call @acquire(%work, %frame) {rsi.site = "acquire"} : (index, !frame) -> index
%scores, %writes = func.call @invoke(%frame, %lease) {rsi.site = "invoke"} : (!frame, index) -> (!scores, index)
%ready = func.call @stage(%writes) {rsi.site = "stage"} : (index) -> index
%result = func.call @finish(%work, %frame, %scores, %ready) {rsi.site = "finish"} : (index, !frame, !scores, index) -> index
```

| 行 | 本轮实际动作 | 可以观察什么 |
|---|---|---|
| `pack` | 将两个 `Work` 变成一帧，校验分段与逻辑位置 | `rounds[10].frame` 的五个数组 |
| `acquire` | 读取旧快照，检查单写者，预留私有页。Batch 的票据留在宿主 | A 要 2 页，B 要 1 页。拿不到全部预留时回收，模型还没运行 |
| `invoke` | 组装连续历史，调用一次已绑定的 `@extend` | 两行 logits 和一份待暂存的 48 槽更新 |
| `stage` | 按段拆分、私有写入、等待完成，交回每条序列自己的 delta | `db.events` 的两条 `stage`，可见历史仍未增长 |
| `finish` | 按读出所属段分发分数，回调决定绝对右端点或丢弃，复核后逐条消费 delta | 默认只有 `commit A 10` 和 `discard B`，返回字典只含 A |

放大 `invoke`。真实模型的基础入口 `qwen35.packed_extend@1` 有 5 个帧参数、320 个权重参数和 48 个状态参数。嵌入和位置计算后，每层做输入归一化、注意力或 GDN、残差相加、第二次归一化、MLP、再加残差。带状态的 [`mix`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L216-L232) 逐段切开 A、B，分别取旧 KV 或各自的 GDN 状态。第 0 层的 GDN 对 A 三行走分块计算，对 B 单行走[递归计算](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/native.py#L137-L141)。第 3 层完整注意力各自只看自己的历史。最后才[选行并算词表分数](ir-guide.md#看懂第一段-mlir)。

`2 + 24×4 + 3 = 101` 数的是有名字的调用站点。残差的 `arith.addf`、站点内部的逐段循环、设备发射次数各有自己的计数方式。一次模型调用可以包含许多次实际计算。

### 从位置算到物理页

本例 13 组页，每页 4 行。一个页号同时索引 12 个 K/V bank。A 旧页表 `[0,1]`，B 用页 `2…9`。先把 A 旧尾页位置 4、5、6 复制到私有页 10，再写位置 7。即使旧页只有一个读者，这里也做写时复制，便于失败时保留旧值。

在[地址计算](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/storage.mlir#L15-L30)中，位置 `p=7` 的逻辑页为 `7//4=1`，页内行为 `7%4=3`。查**待写**页表 `[0,10,11]` 得物理页 10。真实模型每个 bank 每行 `2×256=512` 个 BF16 元素，所以该 bank 内起点为 `(10×4+3)×512=22016` 个元素。A 的位置 8 跨到页 11，B 的位置 32 暂写页 12。

默认决定让 A 释放旧尾页 1，B 归还私有页 12。空闲页组因此从 3 变 2。保留 B 时只有页 1 空闲。这条 eager 路径实际执行页池的 gather 和 scatter，再把连续张量交给 attention。[跨页测试](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_storage.py#L34-L77)还逐个 bank 核对写入值。

这里使用仓库默认的 `storage.mlir`。在[复审反例 C](ir-system-review.md#反例与修订条件)中，先人为改写存储规则，让 `@gather` 额外调用 `@scatter`，才观察到已提交页被改写。默认规则和它的合法内联版本均保持旧页不变。

## 替换第零层的 MLP

先用同一套小模型跑两项测试。第一项验证哪个函数真的返回了张量，第二项在只允许 2、4 行时尝试派发 1 行。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_binding.py \
  BindingTests.test_actual_callable_and_site BindingTests.test_registration_and_domain
```

**怎么确认真的命中？** [第一项测试](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_binding.py#L78-L105)先用 3 行、再用 1 行对照两个 Plan。它们只在 `decoder.layers[0].mlp` 处绑定不同实现。基线先算 gate，候选 `torch.mlp.up_first@1` 先算 up，保留 SiLU 的 BF16 舍入点。测试通过会看到两个 `ok` 和最后的 `OK`。对照下面三项证据读断言。

1. **程序**里只有一个 `call @mlp_selected`，其余 23 处仍是 `call @mlp`。基线也有这个特化符号，只搜名字无法证明选了候选。
2. **运行**时[观察 Python 返回](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_binding.py#L40-L63)，基线 24 次 `mlp`，候选 1 次 `up_first` 和 23 次 `mlp`。额外核对返回顺序、首层权重地址和真实行数。
3. **结果**逐元素比较 logits 和所有状态槽。[缩窄行域的负例](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_binding.py#L147-L158)要求单行请求在模型调用前失败，换到 2 行才能执行。这里验证替换和正确性，未比较快慢。

想单独看 **Transform 与编译**，可以运行另一份 Qwen2 风格的封闭算子示例。它在 IREE CPU 上编译原始和分块后的 SiLU 乘法，两者在 `1、7、8、16、17` 行各打印一条 `PASS`。这条实验和上面的 packed MLP 分开运行。

```bash
uv run --no-project --python 3.12 examples/mlir/check.py
```

## 用真实权重对账

这一节可选，需要能容纳执行器和独立 Transformers 副本的 CPU 内存。设置 `MODEL` 为本地 `Qwen/Qwen3.5-0.8B` 快照目录的绝对路径，revision 为 `2fc06364715b967f1860aea9cf38778875588b17`。缺文件时按[模型获取说明](../examples/qwen35/README.md#复现)取 `hf download` 列出的六份文件。CPU 命令由 `uv` 处理依赖，可跳过该页用于单卡的 CUDA 环境步骤。以下复验使用已有快照并设置了 `HF_HUB_OFFLINE=1`，未重新下载。

```bash
: "${MODEL:?请先设置 MODEL 为快照目录}"
uv run --no-project --python 3.12 examples/qwen35/verify_revision.py "$MODEL" --device cpu --output "$OUT/revision"
uv run --no-project --python 3.12 examples/qwen35/check_flow.py "$OUT/revision/candidate"
```

[`verify_revision.py`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_revision.py#L125-L139) 包含拒绝测试、基线、候选、重新绑定后重放和旧的连续存储对照。`check_flow.py` 单独检查已有记录。下面直接读 `flow.json`，每列都能和导读的表对应。

```bash
uv run --no-project --python 3.12 python - "$OUT/revision" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for run in ("baseline", "candidate", "replay"):
    d = json.loads((root / run / "flow.json").read_text())
    print(run, d["rounds"], d["steps"], d["committed"], d["observed_returns"][10])
    if run == "candidate":
        print(d["timeline"][10]["frame"])
        print(d["execution"][10]["sites"][-2:])
        print(d["events"][20:24])
        print(d["traces"][10]["returns"][0])
        print(d["checks"][10])
PY
```

- `baseline`、`candidate`、`replay` 均为 **18 轮、16 个调度执行步骤、15 次发布**。第 13、14 轮分别因页数和行额度不足延期，此后 `timeline` 的下标与 `execution` 的下标不再一一对应。额外的 [B 只读恢复探针](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L130-L144)不占调度步骤，也不发布。`continuous` 的 36 步另计。
- 第 11 轮输入 `[11316,13,357,279]`。末两站 `[4,1024] → [2,1024] → [2,248320]`，`events` 依次是暂存 A、暂存 B、提交 A、丢弃 B。`checks[10]` 的 `rows=[2]` 是 A 的读出，`tokens=[248046]` 是该行预测的下一项，不在刚提交的 10 行里。
- 基线返回 `torch.mlp` 24 次。候选与重放各返回 `torch.mlp.up_first@1` 一次、`torch.mlp` 23 次。`returns[0]` 还能核对 `site`、`rows=4`、`returned=True` 和实现摘要。`model.mlir` 描述共同模型，`binding.mlir` 描述选中实现，`bound.mlir` 才含特化后的调用。[独立对照](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L88-L111)按相同切分核对选中行和 48 槽。这里的逐元素相等只针对这组输入和环境。
- `negative.json` 的 `stale_after_scatter` 是 `stale plan, rebind before dispatch`。[这个反例](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_revision.py#L72-L82)在回调里改坏注册项，模型已经运行一次。旧计划没能发布，也没有自动重试。

小模型 `--trace` 在第 16 轮停止。真实版继续到第 18 轮。两者都让 C 从 A 的 10 行历史分支，再加一行。真实版第 15 轮试算 `[314,220,17,42]`，只接受前两项。第 16 轮从长度 11 重放两项到 13，第 17 轮才输入修正项 `16`，第 18 轮让 A 继续。下面换一条从头开始的请求。

## 跟踪一条 red 请求

这是 [RFC 0022 的独立用例](feature-matrix.md)。打开 `matrix.json` 时，从 **red 的三行前缀** 开始读 A 的历史。这里的 A 和上面 7+3 的 A 没有共享状态。

```bash
uv run --no-project --python 3.12 examples/qwen35/verify_matrix.py "$MODEL" --device cpu --output "$OUT/matrix"
uv run --no-project --python 3.12 examples/qwen35/verify_matrix.py "$MODEL" --device cpu --output "$OUT/matrix-again" --replay "$OUT/matrix"
```

同机的两个 CPU 进程分别执行 Prefill 和 Decode。第二次重建进程，重算并逐字节比较 JSON 和五份 MLIR。预期看到下面两行摘要。

```text
cpu cases 19 tokens [220, 16, 13] submissions [0, 0] replay False
cpu cases 19 tokens [220, 16, 13] submissions [0, 0] replay True
```

| 去 `$OUT/matrix/matrix.json` 找 | 当时发生了什么 | 决定下一步的条件 |
|---|---|---|
| `roots`、`lookup` | 同一个 `[248045,846,198]` 在一次 `@extend` 中出现三次。red、blue、基础权重分别预测 `220、1、3710` | [第零层 up 投影](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/lora.py#L55-L67) 按段取有效权重。只缓存 red v1。相同 token 和切分下，blue、基础权重、甚至矩阵相同的 red v2 都不能复用该前缀 |
| `cancel`、`trial.parent` | C 和 A 从 red v1 的同一份只读前缀分支。C 试算时取消，A 的历史仍有 3 行 | 共享的是有效前缀和未满的尾页。新写入必须用私有页 |
| `trial.accepted`、`source.events` | A 试算给定的 `[220,221]`。前缀预测 `220`，吃进首项后又预测 `220`，第二项 `221` 错了 | 接受数是 1。先丢弃两行的终态，再从 3 行处仅重放 `[220]`。这条路径没有生成式 Draft |
| `trial.frontier`、`target.initial` | A 变为长度 4、版本 1，切分 `[3,1]`。另有一个待消费的预测 `220`。交接把源端 `4/kv` 的一页转换成目标 `2/vk` 的两页 | 传输完整 48 槽、历史和待领取项。接收端重建本地页表，安装时 epoch 从 1 增到 2，版本不变 |
| `target.steps`、`hf` | 领取的 `220` 做输入，得到 `16`。再输入 `16` 得到 `13`。两步后长度 6、版本 3 | `13` 尚未输入。恢复点和两步的槽都与独立 HF 对照，正式两步还核对 logits |

red、blue 是固定种子的测试 LoRA，未经训练。此时入口为 `qwen35.packed_extend@2`，比基础模型多接收一组选择下标和一张有效权重表。`parameters[0].ids=[1,2,0]` 分别让三段使用 red、blue 和基础权重。按[源进程的实际代码](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L430-L503)追踪两次 `220` 时，区分**已经重放的输入**和**新预测、尚待领取的输入**。同一个 ID 在这两个位置承担不同职责。

### 为什么要重放，为什么要传整份状态

- **只裁 KV 会留下错误终态。** 试算两行时卷积窗和递归矩阵已经吸收了第二行。删掉它的 K/V 不能逆转这些更新。另一个[独立单序列反例](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/check_prefix.py#L32-L75)从长度 8 试算到 12，保留到 10。真实 CPU 上只裁 KV 时 18 个卷积槽和 18 个递归槽不同，下一步 logits 最大绝对差 `11.375`。从旧快照重放两行后与 HF 的差为 0。
- **只传 KV 会缺少终态。** 本条 red 用例向接收端试送完整的 12 个 KV 槽，仍缺其余 36 个。[接收端](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L185-L205)在分配前报 `incomplete snapshot`。即使只少一个 `layer0.recurrent` 也无法继续。

```bash
uv run --no-project --python 3.12 examples/qwen35/check_prefix.py "$MODEL" --device cpu
```

### 什么时候可以在另一端写

[交接计划](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/transfer.mlir#L14-L28)的顺序是 `freeze → prepare → grant → install → retire`。Prefill 先冻结旧写者。Decode 验证完整包、私有复制并发回 `READY`。此时没有可见历史。源端让出写权后返回 `GRANT`，目标才复核并安装，回传 `ACK`。源端随后释放旧资源。这个用例还会把源页池清零，才让目标[领取待交付项](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L209-L240)。目标端安装后、领取前可以看到快照，却不能启动首步。首个输入还要通过 [`PlacedStore.acquire`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/transfer.py#L153-L164) 的核对。

[composition.mlir](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/composition.mlir#L5-L20) 单独预测能否直接复用、复制、写入、发射图、发布。程序用 2,048 组布尔输入检查这个函数，再用 19 项实际观察逐项对照。写权来自交接和 Store，不能靠修改分类结果取得。

## 辨认 Graph 证据

| 入口 | 读哪个字段或调用 | 证据范围 |
|---|---|---|
| 早期 [DecodeSession](qwen35-decode.md) | 单请求专用桶和捕获 | 独立的旧设备实验，入口与上面的 packed 执行器不同 |
| `Plan.capture_trace` | `flow.json` 的 `traces[10].guard` 是 `shape-or-capacity`，下一步为 `trace-replay`。两次 `backend` 都是 `torch-eager` | 宿主生成轨迹。命中只说明计划条件满足 |
| `CudaPlan` | `matrix.json` 的 `target.steps`，以及 [`Launch.segment` 到 `wait`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L291-L326) | CPU 两次 `not-captured`，图提交 `[0,0]`。另跑过静态张量对照，未在 CPU 捕获 CUDA 图 |

**可选单卡验证。** 已按[单卡环境说明](../examples/qwen35/README.md#复现)准备 Linux、CUDA、PyTorch 和固定权重，且只暴露一张已分配的兼容 GPU 时，可在新输出目录执行下列命令。这里引用 [#19 记录的单张 H20 结果](feature-matrix.md#51-在两个进程上独立检查设备提交)，本次导读只复跑 CPU。

```bash
python examples/qwen35/verify_matrix.py "$MODEL" --device cuda --output "$OUT/matrix-gpu"
```

历史运行的 Decode 进程在领取首项后本地捕获，两步均为 `guard=graph`、`backend=cuda-graph`、`submitted=7`。每步七段图之间穿插六次按有效长度算出的注意力上下文，最后记录事件并等待。独立 Nsight Systems 采集观察到 Decode 端 14 次图发射，Prefill 端 0 次。这里的 `--replay` 复跑整个实验，`graph.replay()` 则提交一段图。设备完成后还要经过私有写入和发布检查。上述数据不能说明交接延迟或服务吞吐。

### 先预测再验证

不用模型权重也能跑这些反例。第一条在小模型上做六项边界测试，第二条用宿主替身注入提交后的异常。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_matrix.py BoundaryTests
uv run --no-project --python 3.12 examples/qwen35/test_cuda_plan.py StaticTests.test_injected_failure_after_first_submit
```

| 先猜结果 | 再对照断言 |
|---|---|
| B 回调只返回 `None`，省掉 `cancel`，epoch 会变吗？ | 不会。`None` 使 [finish 丢弃](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L218-L231)，增加 epoch 的是 [cancel](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L181-L188) |
| A 准备提交到 10，回调直接返回 9 呢？ | [验收](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L190-L201)拒绝 `missing exact prefix`。没有长度为 9 的完整检查点，要丢弃再从旧状态重算。可看 [test_no_retry_after_failure](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_schedule.py#L136-L144) |
| 目标有 `READY` 就能续跑吗？ | [用 READY 代替 GRANT](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_matrix.py#L84-L94) 得到 `bad grant`。安装后未领取或首项错误也会被拒绝，不能靠 eager 绕过 |
| 只变更本地图的行号表地址，已经有合法写权呢？ | [发射前检查](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L438-L484) 得到 `address-changed`，兼容时走一次 eager。`target.guards` 还记录了代次不符的 `not-captured`。这两个探针主动丢弃，CPU 标注 `host_injection=true` |
| 已提交第一段后报错，还能自动改走 eager 吗？ | [异常注入](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_cuda_plan.py#L146-L173)只允许一次尝试，快照保持不变。实际路径[作废捕获并处理未完成工作](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L517-L532)，完成情况不明时保留引用并隔离 |

## 换模型或切到两个 rank

上面的 PD 把一条历史交给另一个进程。这里问的是两个 rank 怎样共同算出一步。按 [RFC 0023 的快照说明](distributed-execution.md#62-固定快照独立参考与重放)设置 `PYTHIA`，指向本地 `EleutherAI/pythia-14m` 的 `cf967c0` 快照。在仓库根目录运行[分布式验证程序](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/verify_distributed.py#L123-L175)。

```bash
uv run --no-project --python 3.12 examples/models/verify_distributed.py "$PYTHIA" --mode both --output "$OUT/ranks"
```

看 `$OUT/ranks/distributed.json` 中的 `cpu.simulate` 和 `cpu.spawn`。前者在同一进程模拟，后者由控制进程协调两个计算子进程。四种策略分别跑，日志分别显示 `children 0` 和 `children 2`，每种策略的执行历史和结果在两种模式下一致。

| 策略 | 输入与切分 | 在 `cpu.spawn` 中核对 |
|---|---|---|
| TP | 真实 Pythia 第零层 MLP，按中间维切分 | `tp.cases[0].replicas` 为 2，与完整 MLP 对照 |
| PP | 真实六层模型拆成两段，`3+1+2+1` 行分四步输入 | `pp.cases` 每步等两段完成才发布。此次 CPU 对照的七行 logits 和每步 12 个 KV 槽与 HF 逐元素相等 |
| EP | 合成 top-2 专家路由 | `ep.cases[1].counts` 为 `[2,0]`，一个参与者没有收到行 |
| CP | 合成单头因果注意力，六个位置切成 `2+4` | `cp.cases[0].positions` 为 6，与完整因果注意力对照 |

这些 CPU 结果未覆盖多 GPU、原生集合通信、四种策略叠加或与上面的 PD 链路联跑。

## 源码导航

下面按第 11 轮的调用关系读 11 个核心文件。短路径相对 [`examples/qwen35/`](https://github.com/jiweibo/RSInfra/tree/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35)，行号链接固定到 `0d348c7`。第 1–4 步只在构建时发生，想看请求现场就从第 5 步开始。

| 顺序 | 下断点的位置 | 关系和要看的值 |
|---:|---|---|
| 1 | [`verify_flow.py:53-73::run`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L53-L73) | 构造 `Audit` 取得模型，再组装 `PagedStore → Engine → Plan → Session`。下文只跟这一个分页 Engine |
| 2 | [`verify_engine.py:74-86::Audit.__init__`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L74-L86) → [`hf_import.py:150-169::load`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/hf_import.py#L150-L169) | 核对配置、权重索引和六份文件的摘要，返回配置和文本权重。`Audit` 另建单请求及 HF 参考 |
| 3 | [`packed_model.py:326-369::PackedModel.__init__`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L326-L369) → [`model_ir.py:104-125::program`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L104-L125) | 构造 `@extend` 参数和 [24 层调用体](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L170-L217)，注册适配器，验证并绑定模型 |
| 4 | [`engine_ir.py:110-138::Engine.__init__`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L110-L138) → [`plan.py:156-167::Plan.__init__`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L156-L167) | `run` 先让 Engine 绑定 `@step` 和五个宿主操作，再把它交给 Plan 绑定具体实现 |
| 5 | [`verify_flow.py:105-124::run`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L105-L124) → [`schedule.py:125-150::Scheduler.tick`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/schedule.py#L125-L150) | `submit` 排入 A、B。`tick` 调用 [`_select`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/schedule.py#L73-L123) 取得两个 Work 和 `[2,3]`。此时还没执行模型 |
| 6 | [`prefix_spec.py:29-40::Session.__init__`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L29-L40) 与 [`prefix_spec.py:73-109::Session.step`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L73-L109) | 这里构造的是 `Scheduler(self)`，所以 `tick` 里的 `self.engine.step` 先进入 Session。它查历史、调 Plan，返回后只给成功项追加历史。真实权重验收还在 `plan.step` 外包了一层 [`verify_flow.py:76-86::run.measured`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L76-L86) 数返回次数 |
| 7 | [`plan.py:243-283::Plan.step`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L243-L283) → [`engine_ir.py:211-242::Engine.step`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L211-L242) | `choose` 检查当前绑定和行数。Plan 把绑定函数和验收回调交给 Engine，后者调用已生成的 `_run` |
| 8 | [`engine_ir.py:145-165::Engine._pack/_acquire/_invoke`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L145-L165) → [`paged.py:214-230::PagedStore.acquire`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L214-L230) | `_pack` 先调用 [`Frame.pack`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L65-L74)。`_acquire` 进入 `PagedBatch`，先[检查并读旧状态](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L137-L152)，再预留私有页 |
| 9 | [`state_ir.py:169-183::Batch.extend`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L169-L183) → [`packed_model.py:289-320::PackedEntry.extend`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L289-L320) | `_invoke` 经 Batch 拼接历史，调用模型的继承方法。`execute` 收到本次绑定和实际参数，返回 `scores, pending` |
| 10 | [`engine_ir.py:167-170::Engine._stage`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L167-L170) → [`state_ir.py:185-216::Batch.stage`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L185-L216) → [`paged.py:232-246::PagedBatch._prepare`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L232-L246) | 子类先调父类拆分 48 槽，再通过 [`_transfer`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L190-L204) 散写私有页。`stage` 等待完成 |
| 11 | [`engine_ir.py:175-208::Engine._finish`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L175-L208) → [`paged.py:248-266::PagedBatch.finish`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L248-L266) → [`state_ir.py:218-231::Batch.finish`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L218-L231) | 回调令 B 失效。父类为 A 交换快照，B 返回空。子类记录事件、管理页引用，退出作用域时释放未提交页 |

### 可选分支，追到实际函数

1. **注册**　[`plan.py:89-117::bind_plan`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L89-L117) 核对模型站点，调用 [`packed_binding.py:40-68::generate/catalog`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L40-L68)。后者按目标设备和行域构造候选，交给 [`examples/mlir/framework.py:92-115::Registry`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/framework.py#L92-L115) 注册。
2. **匹配与改写**　[`plan.py:169-178::Plan._match`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L169-L178) 调 `Registry.matching`，按计划指定的实现筛选。[`packed_binding.py:80-121::build`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L80-L121) 复核来源，把唯一目标调用改到 `@mlp_selected`。实际行数由 [`choose`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L220-L224) 再检查。
3. **派发与取证**　[`executor.py:25-87::lower`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/executor.py#L25-L87) 解析 `overrides`、固定 SSA 操作数，返回执行闭包。第 9 步进入 [`packed_binding.py:124-142::build.invoke`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L124-L142)，经 `observed` 调 [`native.py:154-156::mlp`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/native.py#L154-L156) 或 [`packed_binding.py:22-29::up_first`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L22-L29)。站点回调核对返回对象，[`verify_flow.py:34-49::observe_returns`](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L34-L49) 再从 Python 侧独立计数。

沿这条链路看完正常返回后，可以接着读[复审中的五个反例](ir-system-review.md#反例与修订条件)，用[复现附录](ir-system-review.md#复现附录)对照哪一步的检查还不够。
