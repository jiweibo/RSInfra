# MLIR 绑定、候选选型与状态验证

[设计契约](../../docs/mlir-model-compiler.md) · [候选清单](../gate-candidate.json)

[RFC 0034](../../docs/blip-memory.md) 的[双图示例](../blip/README.md)使用 `python3 -I -S examples/blip/replay.py --output build/blip.html --ir-dir build/blip-ir` 导出四份完整 MLIR。从仓库根目录运行，查看 `@encode` 的 24 块只读投影如何进入 `@extend`，以及哪些结果在 `@stage` 追加到语言状态。

[RFC 0033](../../docs/ir-debugging.md) 的[离线示例](../ir-debug/README.md)可导出 34 份真实阶段 MLIR，用于核对 `@extend`、`@stage_private`、`@plan` 与 `@submit`。从仓库根目录运行 `python3 -I -S examples/qwen35/ir_debug.py --output build/ir-debug.html --ir-dir build/debug-ir`，在新建的 `build/debug-ir/0` 至 `3` 中分别查看。

验证一件事：**同一模型调用点能否在不修改调用者的情况下接入另一个 MLIR 实现，并独立改变它的分块方式？**

| 文件 | 角色 |
|---|---|
| [private-stage.mlir](private-stage.mlir) | [RFC 0032](../../docs/lowering-pipeline.md) 的两组私有写入示例。用[双计划例程](../qwen35/lowering_demo.py)从实际模型返回值生成完整程序，核对 VK 顺序和逻辑结果来源。 |
| [state-recovery.mlir](state-recovery.mlir) | [RFC 0031](../../docs/state-transfer.md) 的共同终点、读出与重放判定。[示例](../qwen35/state_demo.py)捕获真实调用，内联后复核返回值。 |
| [resources.mlir](resources.mlir) | [RFC 0030](../../docs/resource-effects.md) 的代次、范围和权限判定，以及经由函数调用和子视图读取特征的程序。可用 `mlir-opt --inline --canonicalize --cse` 变换后重新验证。 |
| [model-input.mlir](model-input.mlir) | [RFC 0029](../../docs/model-input.md) 的语言与查询段位置规则。用 [input_demo.py](../qwen35/input_demo.py) 导出五个入口、绑定副本和实际消费者。 |
| [decoder-layer.mlir](decoder-layer.mlir) | 一个 Qwen2 风格单层的结构样例。`mlp.gate_mul` 调用 `@silu_mul`；其他私有声明未实现。 |
| [silu-mul.mlir](silu-mul.mlir) | 独立的实现，处理 `bf16[P,37888] → bf16[P,18944]`，输入按 `[gate \| up]` 排列。 |
| [tile-silu.mlir](tile-silu.mlir) | 独立的 Transform dialect 模块。在 `@silu_mul` 内匹配 `linalg.generic`，沿列切成 128 宽，保留动态行数。 |
| [check.py](check.py) | 原有结构和数值检查，独立比较基线与 Transform 版本。 |
| [framework.py](framework.py) | 注册候选、匹配、递归展开、Transform 重放、克隆绑定和导出。 |
| [split-silu.mlir](split-silu.mlir) 和 [gate-parts.mlir](gate-parts.mlir) | 将同一契约分解为 `silu_f32` 与 `mul_up` 两个可继续选择的子调用，最后才舍入 BF16。 |
| [demo.py](demo.py) 和 [test_framework.py](test_framework.py) | IREE CPU 正确性与计时实验、确定性选型单测、反例和动态行数回归。 |
| [attend-append.mlir](attend-append.mlir) | 带状态的正式方言样例，由 `rsi-opt` 验证，不参与算子计时。 |
| [packed-extend.mlir](packed-extend.mlir) 和 [test_packed_extend.py](test_packed_extend.py) | [RFC 0005](../../docs/model-state-engine-ir.md) 的打包接口样例。检查状态与权重接线，在 IREE CPU 运行 `@select`，另用单线程模型检查提交和丢弃。`@layers` 与 `@head` 只有声明。 |

## 先跑原有检查

在仓库根目录执行（需要 `uv`，首次运行会拉取脚本声明的依赖，无需 GPU 或 HF 权重）：

```bash
uv run --no-project --python 3.12 examples/mlir/check.py
```

脚本从候选清单读取 body 和变换入口。它先验证三个模块、检查变换确实产生包围 `linalg.generic` 的 `scf.for`，再核对站点、契约 ID 和函数签名，将变换后的函数定义接入层模块并重新验证。它不会调用尚未绑定的其他算子。

数值检查使用 IREE `llvm-cpu`，对 `P = 1, 7, 8, 16, 17` 分别执行变换前后的算子。输入先量化到 BF16，NumPy 以 FP32 计算参考；检查原实现与参考的误差（`rtol=0.008, atol=1e-5`），再检查两个 BF16 结果逐元素相等。测试特意包含清单分派桶以外的行数，**直接测试 body 不等于允许线上分派**。

若环境中已有同版本的 `iree-opt`，可单独查看变换后的 IR：

```bash
iree-opt examples/mlir/silu-mul.mlir \
  --transform-preload-library='transform-library-paths=examples/mlir/tile-silu.mlir' \
  --transform-interpreter
```

## 运行 Implementation Framework

Python 脚本通过 `uv` 固定 IREE compiler/runtime 3.15.0，在仓库根目录执行。

```bash
uv run --no-project --python 3.12 examples/mlir/test_framework.py
uv run --no-project --python 3.12 examples/mlir/test_packed_extend.py
uv run --no-project --python 3.12 examples/mlir/demo.py --dump-dir build/evidence
```

1. 从 `@decoder_layer` 的 `rsi.site` 和私有声明读出 `nn.silu_mul@1`。本轮 `decoder.layers[*]` 指单个复用层模板，同一被调符号有多个调用点时拒绝替换。清单只描述候选及 guard，实际计算和分解关系来自 MLIR。
2. `default_registry()` 注册常驻基线、拆分规则、两个子实现和 JSON 指向的分块方案。`--manifest` 可替换该 JSON，路径引用相对 `examples/`。检查基线 ID、契约、签名、站点、目标、布局、数值规则、effect、TP 和物理行数 `P`。拆分与分块在默认的 `1/2/4/8/16` 行上竞争。`7/17` 行只留基线。
3. 递归解析带契约的子 `func.call`。遇到重复契约、深度超过 8、一个分解步骤超过 16 种子组合或子项缺失时丢弃该分支。Transform 只允许样例配方和入口，验证 `scf.for` 确实包围目标。每个候选单独克隆模型，在 `@run` 闭合区域内编译完整组合，其他 decoder 声明不进入 IREE。
4. 对同一份已量化的 BF16 输入检查输出 dtype、shape、主机别名、有限值、NumPy FP32 误差和与已验基线的 BF16 一致性。`llvm-cpu` 使用 `host` 和 `local-sync`，默认预热 3 次、每个候选各测 15 次，逐轮轮换次序。`perf_counter_ns` 覆盖 Python 调用到 `to_host()` 完成，编译、独立参考与预热不计时。取中位数最小者，同分保留基线。最后换一个随机种子实际执行选中入口。
5. `SKIP` 给出过滤或失败原因，`SELECT` 给出选择依据。候选失败不会获得部分计时成绩。没有可验证的兼容基线时终止该桶。实际调用仍查 shape、dtype 与连续布局。计时会随机器负载波动，确定性单测使用固定样本和可控时钟。

`build/evidence/P8/result.json` 记录绑定、原始纳秒样本、最大绝对误差和结论。按 `plans` 数组下标查看 `N-model.mlir`（带绑定的结构样例）、`N-export.mlir`（带元数据的独立张量闭包）与 `N-executable.mlir`（IREE 编译输入）。这些是本地实验记录，不会发布。当前输入限定为可信样例，脚本不隔离任意外部代码。

## 构建独立的 rsi-opt

需要 C++17 编译器、CMake、Ninja 和带开发头文件的 MLIR 21.1.8。如已有同版本工具链，直接指定其 `MLIR_DIR`。以下给出 conda-forge 环境的复现方式。

```bash
micromamba create -y -p "$PWD/build/llvm" -c conda-forge mlir=21.1.8 cmake ninja
export PATH="$PWD/build/llvm/bin:$PATH"
cmake -S compiler -B build/native -G Ninja \
  -DMLIR_DIR="$PWD/build/llvm/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
ctest --test-dir build/native --output-on-failure
build/native/rsi-opt examples/mlir/attend-append.mlir \
  '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)'
uv run --no-project --python 3.12 examples/mlir/demo.py \
  --rsi-opt build/native/rsi-opt --rows 1 7 8 16 17 --warmup 3 --repeat 15 --dump-dir build/evidence
```

[ODS](../../compiler/RSI.td) 和 [C++](../../compiler/rsi-opt.cpp) 注册真实的 op、type、attribute 与 `MemoryEffectOpInterface`。[CTest](../../compiler/test_dialect.py) 检查正例往返和反例诊断，包括原 decoder 的 `i64` 占位符。`--rsi-opt` 额外验证每个张量闭包的契约和站点。未指定时 Python 只进行标准 MLIR 和样例规则校验。完整 decoder、KV 实际读写与 GPU 性能未验证。[集成取舍与状态边界](../../docs/mlir-model-compiler.md) 说明了这两条路径。
