# RSInfra 的算子 IR 怎样设计

**要把第 0 层的 MLP 换掉，先固定它对调用者的承诺，再只改那个调用点。** RSInfra 用同一份 MLIR 表达模型和算子。看整份模型，关注张量从哪层流向哪层。放大一次调用，关注输入输出的角色、形状、精度、别名和副作用。这就是这里的 Operator IR。[模型编译器设计](mlir-model-compiler.md)和[核心契约](core-contracts.md)给出了这两种视角。

```mermaid
flowchart TD
    M["模型调用点 site 与算子契约"] --> B["按契约、站点、设备和行数匹配"]
    R["Registry 中的实现与适用范围"] --> B
    B -->|纯张量样例| T["展开函数，可选 Transform，再链接到副本"]
    T --> I["IREE 编译并在 CPU 执行"]
    B -->|Qwen3.5 的 MLP| N["特化第 0 层，绑定 PyTorch 函数"]
    N --> E["执行器按本步实参调用"]
```

绑定（Binding）把某个站点、设备和输入范围对应到一份具体实现。图中的两条路径分别运行。可以先看 SiLU 的三种实现，也可直接跳到[只换第 0 层](#qwen35-怎样只换第-0-层)。涉及状态时，还要单独回答[谁有权发布结果](#带状态的算子谁能发布)。本文固定在 [PR #21 的 `5ef61bb`](https://github.com/jiweibo/RSInfra/tree/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff)。

## 从一行 SiLU × up 开始

这是 Qwen2.5 风格的单层结构样例，实际运行其中可独立编译的算子。上游已经把两个投影拼到一行里，前半是 gate，后半是 up。对每列分别计算 `silu(g) × u = g / (1 + exp(-g)) × u`。

| | 手算一行 | [仓库的真实签名](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/decoder-layer.mlir#L17-L22) |
|---|---|---|
| 输入 | `[0, 0.5, 2, 3]` | BF16 `[P,37888]`，`P` 为实参行数 |
| 沿列拆开 | gate 为 `[0,0.5]`，up 为 `[2,3]` | 各 `[P,18944]`，两段连续，顺序固定 |
| 输出 | `[0,0.93359375]` | BF16 `[P,18944]`，新张量，无状态写入 |

第二列的 `silu(0.5) ≈ 0.31122968`。在 FP32 中乘 3 约得 `0.933689`，最后转 BF16 得 `0.93359375`。如果在 SiLU 后先舍入为 `0.310546875`，再乘 3 得 `0.931640625`，恰好在两个 BF16 值中间，向偶数舍入后得到 **`0.9296875`**。以上是对舍入规则的手算，实测 PyTorch CPU 的两种精度路径也得到这两个数。替换前还得检查舍入位置。

### 读懂调用点

每段 MLIR 都摘自标明的源码或导出，`//` 中文注释由本文添加。节选依赖上下文。可直接运行的是[后面的 Bash 命令](#无权重-cpu-实验)。先看[模型片段](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/decoder-layer.mlir#L47-L52)中调用 `@silu_mul` 的两行。

```mlir
// %gu 由上游 gate_up 产生，作为本次调用的操作数。
%activated = func.call @silu_mul(%gu) {rsi.site = "mlp.gate_mul"}
    : (tensor<?x37888xbf16>) -> tensor<?x18944xbf16>
```

- 第一行的 `func.call` 是 MLIR 的 `func` 方言中表示调用的操作（operation）。`@silu_mul` 是被调函数的符号（symbol），`%gu` 是操作数（operand），`%activated` 是结果（result）。`%activated` 只定义一次，下一条 `@down_proj` 直接使用它。这条从定义指向使用的边就是 SSA（静态单赋值）的 use-def 关系。
- 第二行读作「输入一张宽 37888 的 BF16 矩阵，返回一张宽 18944 的矩阵」。`?` 只表示动态维。两者行数相等、输入连续且按 `[gate | up]` 排列、输出不与输入共享存储，都属于额外约定。连续性检查能看 stride，无法从值里识别上游是否把两半填反。
- 花括号中的 `rsi.site` 是调用位置属性。框架加上层模板前缀，得到 `decoder.layers[*].mlp.gate_mul`。对应的 `func.func private @silu_mul` **声明**用 `rsi.contract = "nn.silu_mul@1"` 标出算子语义版本。同一个 `func.func` 操作也能带函数体，定义具体计算。

逻辑算子是这一次门控计算。一个实现可以包含许多 MLIR 操作。输入张量通过 SSA 传递，具体内存和地址由运行时持有。[候选清单](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/gate-candidate.json#L4-L30)记录布局、数值、目标和源码引用。[框架里的 `GATE_ABI`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L13-L31)独立定义要求，阻止候选通过修改清单降低标准。

### 同一个承诺，三种实现

[直接实现](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/silu-mul.mlir#L6-L31)用 `tensor.dim` 取行数，两次 `tensor.extract_slice` 从列 0 和 18944 开始切片。`linalg.generic` 用三个相同的索引映射，让同一行列的 gate、up 和输出对应。两个输入经 `arith.extf` 转到 FP32，标量计算的末尾如下。

```mlir
%silu = arith.divf %gf, %den : f32
%mul = arith.mulf %silu, %uf : f32
%result = arith.truncf %mul : f32 to bf16
linalg.yield %result : bf16
```

四行依次求 SiLU、乘 up、按契约舍入、交回当前输出元素。这里的函数体（Implementation Body）确定了数据依赖和舍入点。再看另外两个候选。

| 实现 | 改变了什么 | 在导出中找什么 |
|---|---|---|
| 直接 `base/original_silu_mul@1` | 在一段逐元素计算中完成 | 一个 `linalg.generic`，没有显式 `scf.for` |
| [分解 `split@1`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/split-silu.mlir#L4-L20) | 新增 `silu` 和 `mul` 两个子站点。递归绑定[两个函数体](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/gate-parts.mlir#L3-L37) | `@silu_f32` 返回 FP32，`@mul_up` 接着乘并舍入，共两个 `generic` |
| [分块 `candidate/silu_mul_small_rows@1`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/tile-silu.mlir#L4-L13) | 使用直接实现的函数体，额外重放 Transform Schedule | 一个 `scf.for` 包住一个宽 128 的 `generic`，用 `tensor.insert_slice` 写回对应列 |

Transform 是另一份 MLIR 程序，它匹配目标函数中的 `linalg.generic`。下面是配方和本次运行生成的循环头，分别来自两个模块。

```mlir
// tile-silu.mlir 第 11–12 行。0 保留行维，128 指定列块宽度。
%tiled, %loop = transform.structured.tile_using_for %op tile_sizes [0, 128]
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
```

```mlir
// P8/2-export.mlir 第 15–17 行。每次迭代把更新过的输出带到下一轮。
%c18944 = arith.constant 18944 : index
%c128 = arith.constant 128 : index
%1 = scf.for %arg1 = %c0_5 to %c18944 step %c128 iter_args(%arg2 = %0) -> (tensor<?x18944xbf16>) {
```

配方中的 `%op` 指向要改写的操作，循环中的 `%arg1` 才是列偏移。`18944 / 128 = 148` 次迭代描述这份 IR 的遍历方式。变换可以改变分块，必须保留外部契约。

## 无权重 CPU 实验

需要 Bash、`curl`、`tar` 和 [uv](https://docs.astral.sh/uv/)。从新目录开始，按下面命令下载固定提交。也可执行 `git clone --no-checkout https://github.com/jiweibo/RSInfra.git rsinfra-operator`，进入 `rsinfra-operator` 后执行 `git switch --detach 5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff`，从第二段开始。首次运行需要联网或已有依赖缓存。

```bash
rev=5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff
curl -fsSL "https://codeload.github.com/jiweibo/RSInfra/tar.gz/$rev" -o "RSInfra-$rev.tar.gz"
tar -xzf "RSInfra-$rev.tar.gz"
cd "RSInfra-$rev"
```

`uv` 按脚本头准备 Python 3.12、IREE compiler/runtime 3.15.0、NumPy 和 `ml-dtypes`。以下命令均在仓库根目录的同一终端运行。

```bash
mkdir -p build
OUT=$(mktemp -d build/operator.XXXXXXXX)
uv run --no-project --python 3.12 examples/mlir/check.py
uv run --no-project --python 3.12 examples/mlir/demo.py --rows 8 7 --dump-dir "$OUT"
```

**为什么 7 行先通过又被跳过？** `check.py` 直接编译原始和分块后的函数体，在 `1、7、8、16、17` 行都打印 `PASS`。`demo.py` 则按 Registry 的适用域构建计划。`P=8` 三者都有资格，`P=7` 时分解和分块均报告 `P=7 outside [1, 2, 4, 8, 16]`，只选基线。8 行的赢家取决于本机计时。

1. `build_plans` 从模型调用提取请求，`Registry.matching` 比较契约、站点、符号、目标 `llvm-cpu` 和实际行数。`resolve` 递归查找子实现。`materialize` 核对函数签名，只对批准的配方重放变换。`link` 先复制模块再替换声明。此样例要求每个被绑定符号只有一处调用，多处共享时需要先做特化。
2. 打开 `$OUT/P8/result.json` 的 `plans`，按下标查看 `0/1/2` 三组文件。`*-model.mlir` 仍有未实现的注意力等声明。`*-export.mlir` 只保留 `@run` 和它依赖的完整定义。检查允许的操作、去掉站点和绑定属性后，`*-executable.mlir` 才交给 IREE 编译到 `llvm-cpu`，用 `local-sync` 执行。
3. `demo.tune` 先查类型、形状、主机侧与输入是否共享内存、有限值和 NumPy FP32 参考（`rtol=0.008, atol=1e-5`），候选的 BF16 结果还要在这批输入上逐元素等于已验证的基线。通过后按轮换顺序测到 `to_host()` 完成的耗时，取中位数，同分保留基线。实际派发再检查行数、类型和连续性。这里测的是独立算子。

### 改一个值，看哪条路径留下来

```bash
sed 's/contiguous_gate_then_up/interleaved/' examples/gate-candidate.json > "$OUT/bad.json"
uv run --no-project --python 3.12 examples/mlir/demo.py --rows 8 --manifest "$OUT/bad.json"
```

输出包含 `SKIP manifest rejected: requires mismatch`。即使 shape 没变，交错布局也改变了每一列的含义。被拒的是清单里的分块实现，独立注册的分解和基线仍可用。去掉 `--manifest` 就恢复原配置。换成错误签名会被 [`materialize`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L217-L230) 拒绝。[数值反例](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/test_framework.py#L218-L234)把乘法换成同类型的加法，能进入编译，但未通过 NumPy 对照，不会进入计时。

### 看分块之后的实际编译结果

下面可选的片段把手算值填入真实宽度的第一行，其他元素补零。它重新编译三个导出，统计编译器生成的 dispatch **定义**。临时目录退出时自动清理。

```bash
uv run --no-project --python 3.12 --with iree-base-compiler==3.15.0 \
  --with iree-base-runtime==3.15.0 --with ml-dtypes --with numpy python - "$OUT/P8" <<'PY'
import sys, tempfile
from pathlib import Path
import ml_dtypes, numpy as np
from iree import runtime
from iree.compiler import tools
x = np.zeros((8, 37888), dtype=ml_dtypes.bfloat16)
x[0, :2], x[0, 18944:18946] = [0, 0.5], [2, 3]
for i in range(3):
    text = (Path(sys.argv[1]) / f"{i}-executable.mlir").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        flags = ["--iree-llvmcpu-target-cpu=host", f"--iree-hal-dump-executable-files-to={tmp}"]
        binary = tools.compile_str(text, target_backends=["llvm-cpu"], extra_args=flags)
        module = runtime.load_vm_flatbuffer(binary, driver="local-sync")
        y = module.run(x).to_host()
        count = len(list(Path(tmp).glob("configured_*_dispatch_*.mlir")))
        print(i, text.count("linalg.generic"), text.count("scf.for"), count, y[0, :2].astype(float).tolist())
PY
```

本次 arm64 CPU 的各列依次是候选下标、`generic` 数、`for` 数、dispatch 定义数和输出前两列。

```text
0 1 0 1 [0.0, 0.93359375]
1 2 0 1 [0.0, 0.93359375]
2 1 1 2 [0.0, 0.93359375]
```

dispatch 定义描述后端可调用的入口，运行时一次发射才是一次实际执行请求。分解版两个 `generic` 对应一个 dispatch 定义。分块版额外出现一个名含 `slow_memcpy` 的定义。定义数可能随目标和编译器变化，无法据此推断运行次数或加速比。

## Qwen3.5 怎样只换第 0 层

现在看真实 `Qwen/Qwen3.5-0.8B` 的 `qwen35.packed_extend@1`。[模型入口](model-ir.md)把 24 层展开在一个函数里。每层有自己的权重和 `site`，24 处 MLP 共享一个 `@mlp` 声明。这里替换的是整段 MLP。它的 gate、up、down 权重分别传入，**SiLU 结果先舍入到 BF16 再乘 up**，不能直接套用上节的函数体。

看 [plan.mlir 第 14–16 行](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/plan.mlir#L14-L16)。`rsi.site="dispatch"` 标记计划事件，`rsi.bind="decoder.layers[0].mlp"` 才指向模型调用点。`rsi.symbol="mlp"` 定位声明，`rsi.operator="qwen35.packed.mlp@1"` 指定契约。[验证程序](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/verify_flow.py#L62-L72)把默认 `rsi.impl="torch.mlp"` 改为 `torch.mlp.up_first@1`。下列两行分别取自本次 CPU 导出的 `model.mlir` 和 `bound.mlir` 第 9 行，按上下对照读。

```mlir
// 原模型。%5 是归一化后的激活，后三个参数依次为 gate、up、down 权重。
%6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
// 计划副本。只重定向这一处 callee，下一行残差仍然使用 %6。
%6 = call @mlp_selected(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
```

- **保持不变。** 输入和输出都是 `[T,1024]` 的 BF16 张量，`T` 为本步新行数。MLIR 声明权重角色，`PackedModel` 持有实际权重。三个权重只读，输出独立，MLP 没有状态写权。gate、up 形状相同，调换实参会通过普通类型检查，[模型验证器](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_packed_model.py#L57-L75)按角色检查 SSA 接线才会拒绝。
- **允许改变。** [基线](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/native.py#L154-L156)先算 gate，[候选](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_binding.py#L22-L29)先算独立的 up 投影。绑定器克隆声明、核对源码摘要和目标，把特化符号映射到指定函数。原模型和其余 23 处调用保持不变。[Plan](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/plan.py#L89-L118) 按指定 ID 匹配 `torch-cpu` 或 `torch-cuda`，不会自动跑上一节的 CPU 选型。
- **实际命中。** 基线 Plan 也会生成 `@mlp_selected`。要看 `observed` 调用后是否返回正确类型、设备和独立存储，站点拿到的是否正是该对象，再[观察独立的 Python 返回事件](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_binding.py#L40-L63)核对函数名和权重地址。

用[固定种子的缩小模型](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_packed_model.py#L18-L37)复验，无需权重。`uv` 会额外准备 PyTorch 2.11.0。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_binding.py \
  BindingTests.test_actual_callable_and_site BindingTests.test_registration_and_domain
```

两项应为 `ok`。[第一项](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_binding.py#L78-L105)先输入 3 行，再续 1 行，每步都核对首层 `up_first`、其余层的 23 次原函数返回、logits 和全部 48 槽。[第二项](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_binding.py#L133-L158)把默认候选行域 `{1,2,3,4}` 缩成 `{2,4}`，单行请求报 `unavailable implementation`，模型调用为 0。这里的行域失配会拒绝发射。需要基线时应显式绑定可用的基线 Plan。若已执行，发布前发现绑定失效则[丢弃并中止](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_binding.py#L160-L175)，禁止自动重跑。

<details>
<summary>用真实权重检查 16 次候选与 368 次原函数返回</summary>

按[快照说明](../examples/qwen35/README.md#复现)准备 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` 六份文件，设置 `MODEL` 为本地快照目录。沿用上面的 `$OUT`，每次指定新的输出目录。CPU 要同时容纳执行器和 Transformers 参考副本。

```bash
uv run --no-project --python 3.12 examples/qwen35/verify_flow.py "$MODEL" \
  --device cpu --implementation torch.mlp.up_first@1 --output "$OUT/flow"
uv run --no-project --python 3.12 python - "$OUT/flow/flow.json" <<'PY'
import json, sys
from collections import Counter
with open(sys.argv[1]) as f:
    d = json.load(f)
print(d["rounds"], d["steps"], d["committed"])
print(sum(map(Counter, d["observed_returns"]), Counter()))
print(d["traces"][10]["returns"][0])
PY
```

本次 CPU 复跑得到 `18 16 15`。18 轮有两次延期，16 个实际调度步中每步 1 次候选、23 次原实现，合计 `16 + 368`。第 11 轮 [3+1 混合批](ir-guide.md)的 `rows=4`、`returned=True`。额外的只读恢复探针不在计数内。每次发布都与[同切分独立参考](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/verify_engine.py#L88-L105)核对读出、状态和预测，续跑也通过。与 [#12 的验收记录](binding-evidence.md#7-本次验收记录)口径一致。这些是 eager 函数返回次数，无法据此计算 GPU kernel 数。

</details>

### 追到设备时还差什么

一次 MLP 包含三次线性投影、激活和乘法，可以触发多次设备执行。反过来，旧的单请求 GDN 路径把外积、状态加法和读出乘法合成[一次 CUDA kernel](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/update_readout.cu#L1-L16)。[适配器](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/fusion.py#L108-L132)要检查形状、类型、布局和对齐，再按四个只读输入、两个独立输出和当前流的 [ABI 发射](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/decay_kernels.py#L98-L111)。[RFC 0004 的历史单卡实验](qwen35-implementations.md#41-正确性和执行证据)用 Nsight Systems 在三步、每步 18 层中观察到 54 次融合 kernel。这是另一条执行路径。本文只复跑了 CPU。

## 带状态的算子，谁能发布

当编译器要判断一次调用能否移动或删除时，只看张量签名就不够了。看[第 3 层 KV 暂存样例](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/stage-pair.mlir#L3-L11)。

```mlir
%d = rsi.stage_pair(%segments, %k, %v, %view, %lease) #rsi.update<"append">
    as (tensor<?xi32>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>,
       !rsi.view<"layer3">, !rsi.lease<"layer3">) -> !rsi.delta<"layer3">
```

1. 第一行的 `rsi.stage_pair` 是项目用 ODS（操作定义规范）声明、由 [`rsi-opt` 注册](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/compiler/rsi-opt.cpp#L45-L50)的操作。`#rsi.update<"append">` 是有校验的属性，指定成对追加 K、V。普通 `rsi.site` 则是字符串元数据。
2. 第二行列出分段向量和两个同型张量。对调 `%k` 和 `%v` 仍然同型，但[程序验证器](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/compiler/rsi-opt.cpp#L169-L186)检查参数次序，报 `wrong state argument order`。
3. 第三行的类型把只读视图、私有写权和暂存结果都限定到 `layer3`。[ODS 定义](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/compiler/RSI.td#L12-L49)通过 `MemoryEffectOpInterface` 暴露对 `CommittedState` 的读和对 `TentativeState` 的写。[独立检查](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/compiler/rsi-opt.cpp#L115-L133)核对效果与操作数，程序另查 lease 单次使用、delta 原样返回。`%d` 没有提交权。

**静态检查和实际执行各管一段。** 已[构建 `rsi-opt`](../examples/mlir/README.md#构建独立的-rsi-opt) 时，可执行下面的对照。第一条应成功，第二条故意交换 K/V，预期失败。

```bash
build/native/rsi-opt examples/mlir/stage-pair.mlir --rsi-verify-program -o /dev/null
sed 's/%segments, %k, %v/%segments, %v, %k/' examples/mlir/stage-pair.mlir |
  build/native/rsi-opt --rsi-verify-program -o /dev/null
```

packed 路径单独生成[类型化投影](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/state_ir.py#L17-L54)供验证。实际 `@extend` 返回张量，宿主 [Batch](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/state_ir.py#L185-L231)核对来源和底层存储别名，按段追加 12 个 KV 槽、整份替换 36 个 GDN 槽。分页路径[写入私有页](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/paged.py#L232-L266)，等待完成后由 [Engine 汇总决定](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/engine_ir.py#L175-L208)。当前 view、写权和完整终态必须仍然有效，Store 才能按序列发布新快照。这里尚无从 `rsi.stage_pair` 自动生成设备写入的通用 lowering。

[复审反例 C](ir-system-review.md#反例与修订条件)还说明了检查的边界。在 #21 上，**要先改写存储 MLIR，让 `@gather` 额外调用 `@scatter`**，才复现了间接写入已提交页。默认规则和合法内联版都保持旧页不变。根调用的只读约束需要沿调用链检查，修复由 [#22](https://github.com/jiweibo/RSInfra/issues/22) 跟进。

## 增加一种实现时怎么做

1. **先定边界。** 需要独立选型或验证时保留有契约的具名函数。纯张量计算优先组合 `tensor`、`linalg`、`arith` 等标准操作。需要跨 pass 识别的特殊类型、效果或验证规则时，再引入自定义 op、Type、Attr 和 Interface。改变舍入、参数角色或可见副作用时要另立契约版本。
2. **保留基线，另加候选。** 以 SiLU 为例，在独立的 `registry = default_registry()` 中，令 `body` 为包含同签名 `@silu_mul` 定义的 MLIR 文本。调用 `registry.register(Implementation("local/reverse_mul@1", GATE, SITE, "silu_mul", body, rows=frozenset({8})))`，目标默认是 `llvm-cpu`。本次仅对调 `arith.mulf` 两个 FP32 操作数，`build_plans(registry, 8)` 得到四种实现，7 行仍只有基线。分解实现要注册子站点。新 Transform 需先扩充受信配方检查。对 packed 原生函数则需同步更新 `CATALOG`、注册项、实现摘要和独立观察器，单改 `rsi.impl` 无法接入任意函数。
3. **先排除错误，再验证命中。** 测错误签名、错布局、域外行数、数值误差和别名。保留可用基线，缺合法基线就拒绝。检查绑定副本只改变预定位置，用 [`test_framework.py`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/test_framework.py#L34-L78) 验证适用域，再看实际返回。模型级替换还要比较下一步和全部状态。需要性能结论时另测目标设备。

## 源码导航

路径相对 `examples/`，链接固定到本文快照。先顺着感兴趣的分支读，不必从整个引擎开始。

| 分支 | 调用顺序与观察点 |
|---|---|
| 张量样例 | [`mlir/framework.py:168-185::default_registry`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L168-L185) 注册 → [`build_plans:358-378`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L358-L378) 找站点 → [`resolve:277-300`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L277-L300) 调 [`materialize/replay:203-254`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L203-L254) → [`export_plan:316-355`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/framework.py#L316-L355) 导出 |
| 编译与选型 | [`mlir/demo.py:75-128::tune`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/demo.py#L75-L128) 调 [`mlir/check.py:82-86::compile_cpu`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/check.py#L82-L86) → 验证、计时 → [`Selection.run:65-72`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/mlir/demo.py#L65-L72) 检查实际输入 |
| packed 绑定 | [`qwen35/plan.py:156-178::Plan.__init__/_match`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/plan.py#L156-L178) 查 Registry → [`packed_binding.py:80-144::build`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_binding.py#L80-L144) 特化副本 → [`executor.py:25-53::lower`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/executor.py#L25-L53) 解析符号和 SSA 操作数 |
| 实际执行 | [`qwen35/plan.py:268-283::Plan.step`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/plan.py#L268-L283) 传绑定函数 → [`Engine._invoke:156-165`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/engine_ir.py#L156-L165) → [`Batch.extend:169-183`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/state_ir.py#L169-L183) → [`PackedEntry.extend:289-320`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_model.py#L289-L320) 调用。[`observe_returns:34-49`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/verify_flow.py#L34-L49) 从外部计数 |
