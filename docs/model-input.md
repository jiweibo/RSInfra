# RFC 0029 · Model IR 与多模态输入

[RSInfra IR Specification 第一章](ir-specification.md) · [#35](https://github.com/jiweibo/RSInfra/issues/35) · [入口声明](../examples/qwen35/model_input.py) · [可执行段规则](../examples/mlir/model-input.mlir)

## 1. 同样 64 行特征，下一次写在哪一行

一条 Qwen3.5 输入有 7 行文本和控制标记、64 行图片占位。64 行投影替换占位，语言模型处理 **71** 行，下一次追加 KV 的行号为 **71**。16×16 个 patch 按 2×2 合并，旋转游标增加 8，下一组三轴为 **(15,15,15)**。独立视觉记忆示例有 7 行查询和 64 行 K/V。它只推进 **7** 行查询，下一步仍需那 64 行记忆。两者都能选最后一行，分别用 `readouts=[70]` 和 `[6]`。

本章约束未融合的 packed 模型、视觉编码器和独立记忆块，以及由它们绑定的入口。单请求旧 ABI 继续独立工作。`必须` 表示当前版本可检查的义务。行号从零开始，区间左闭右开。主机 `index` 在 `[0,2^63−1]` 内，计数与积需检查溢出，布尔值不能冒充整数。

### 1.1 从旧实现收拢什么

| 来源 | 原来分散或易混淆的地方 | 本章权威定义和保留的限制 |
|---|---|---|
| [0006](model-ir.md)、[0015](core-contracts.md) | 五个输入在构图、验证、Engine tuple、实际张量转换各有顺序与 dtype | 同一份有序字段构造 `func.func` 并组装实参，`Frame` 保留原接口。绑定另查真实 SSA 用户 |
| [0016](multi-lora.md) | 每段一个选择项与每行一个 token 可能同型 | `@2` 仅在末尾增加段选择和有效参数表，适配器 Store 验证每段授权 |
| [0021](model-families.md) | NeoX 重复五个输入，输出头、dtype 和选行次序有差异 | 使用共同段和声明，NeoX 仍按族配置生成层、参数和状态 |
| [0025](image-language.md)、[0026](media-fusion.md) | 复制轴、特征和张量顺序，查询位置与图文位置意义不同 | 按入口选择注入或独立记忆。保留 `Media → Source → Feature` 和族内处理器 |
| [0027](media-chunks.md)、[0028](media-transfer.md) | 整图和局部投影共用入口，缓存持有者与请求名可能不同 | 先验证完整输入，再绑定本段有效区间。分支的已消费行、三轴和未消费投影各自保留 |

## 2. 静态入口

`Entry` 描述一个版本的 `func.func`，包括符号、有序字段、结果和能力。字段含角色、稳定名称、元素类型和维。静态维使用正整数，符号维降为 `?`，同名维在一次调用内取同一个值。`rsi.input`、`rsi.weight`、`rsi.state`、`rsi.parameter` 每个参数只选其一。权重名为完整 checkpoint 键。状态结果沿用槽名并显式带 `rsi.update`。有效参数指回现有权重。入口按契约精确选择，禁止按张量数猜版本。

| 契约与符号 | 输入顺序 | 位置和读出 | 结果 |
|---|---|---|---|
| `qwen35.packed_extend@1` / `@extend` | 基础帧、权重、状态 | `positions` 到 `text_positions`，先选行再共享头 | BF16 logits 与更新 |
| `qwen35.packed_extend@2` / `@extend` | 上述全部、`adapter_ids:i32[B]`、有效表 `bf16[A,I,H]` | 同上。首层 up 投影按段选择，基础权重保留 | 与 `@1` 相同 |
| `neox.packed_extend@1` / `@extend` | 基础帧、本族权重和状态 | 部分旋转，投影后选行。头按配置共享或独立 | FP32 logits 与更新 |
| `qwen35.image_encode@1` / `@encode` | `patches:f32[N,P]`、`grid_thw:i64[J,3]`、视觉权重 | 请求内逐图注意力，有序组联合投影 | `bf16[F,H]` |
| `qwen35.image_extend@1` / `@extend` | 基础帧、`axes:i64[3,T]`、`image_rows:i64[F]`、`features:bf16[F,H]`、权重、状态 | `positions` 留给宿主核对逻辑行，`image_positions` 只读 `axes`。先选行再共享头 | BF16 logits 与更新 |
| `media.cross@1` / `@cross` | `queries:f32[T,2]`、`read_only_memory:f32[M,4]`、`visible:i1[T,M]`、`readouts:i64[R]` | 绝对查询位置参与可见性，残差之后选行 | `f32[R,2]` 与 `f32[T,M]` 概率，无语言状态槽 |

`B,T,L,R` 分别是本批请求数、本步语言或查询行数、各段历史行数之和、有序读出数。`F,M` 分别是本步注入特征行数、独立记忆行数。`V,H,I` 分别是词表、隐藏和中间宽度。`A` 是有效矩阵数，`P` 是每个 patch 的标量数，`J` 是组内图数。族配置和权重清单决定具体值。`Slot(layer,role,mode,tail,dtype)` 定义状态。`append` 输入 `[L,*tail]`，结果 `[T,*tail]`。`replace` 两侧均为 `[B,*tail]`。相同 MLIR 类型不能证明首维相等。真实 Qwen 文本有 320 个权重、48 槽，K/V 追加，卷积窗口与 FP32 递归态替换。真实 Pythia-14m 有 12 个 FP32 追加槽。不能用其中一个数量检查另一族。

### 2.1 谁实际消费这些行

| 基础帧，按 ABI 顺序 | 定义与检查 | 实际消费点 |
|---|---|---|
| `tokens:i64[T]` | `0 < T < 2^31`，合法词表范围，族规则排除伪造控制符 | `embedding` 的第 0 个操作数 |
| `positions:i64[T]` | 段内第 j 行为 `past+j` | 文本 `text_positions`，图文由帧和目标计划检查，张量图中没有直接用户 |
| `segments:i32[B+1]` | 从 0 严增至 T | 每个 mixer 的第 1 个操作数，分段归一化、MLP 等按族规则加读 |
| `readouts:i32[R]` | 每项在 `[0,T)`，允许空、重复、重排 | `readout` 的第 1 个操作数，不减少状态计算量 |
| `past_splits:i64[B+1]` | 从 0 非递减至 L，相邻差等于该段当前已提交长度 | 每个 mixer 的第 2 个操作数 |

每段对应恰好一个有效请求视图，同一步不得重复请求。`@segment` 从当前切片和该段历史得出下一语言位置并检查上下文。宿主独立核对区间和位置，Store 复查当前视图与历史差分。GDN 只在本段单行且本段历史非空时递推。第一行的历史不能取全批 KV 总数。冷单行仍走分块。

例 `segments=[0,3,4]`、`past_splits=[0,0,0]`、`readouts=[2,3]`。A 输入三行，B 输入一行。模型返回两行 logits，取消 B 后只发布 A 的三行。下一步把 B 排在前面，若两段各一行，`past_splits=[0,0,3]`，位置是 `[0,3]`。同型的 `segments` 与 `readouts` 互换必须在绑定时失败。

## 3. 媒体和分段

1. `Media(owner,ordinal,processor,content,layout)` 由请求和处理器建立。`owner` 是序列名，`ordinal` 从零连续编号，`content` 是规范字节的 SHA-256。每步按当前顺序求段号。缓存共享时，缓存条目的持有者只授予读取权，消费段仍由当前工作项决定。
2. `Source` 绑定编码器身份、投影契约、代次、数值策略、模型绑定与有序媒体。真实视觉程序中的 `vision.patch` 读取像素与网格，逐图注意力使用同一网格，`vision.merger` 生成联合投影。交换同形图片会改变组身份。单图分别投影再拼接不能保证相同舍入。
3. `Feature` 携带来源、行数、宽度、dtype、布局与内容摘要。签发者检查真实存储、版本、连续性、有限值与读取权。预计算输入保留完整描述，移除 patch 并带当前视图的有效引用。原始字节与引用同时出现、过期、跨请求、仅自报摘要、错序、错宽或错类型均拒绝。已有语言历史按完整游标续接时无需重送原图。
4. [媒体规则](../examples/mlir/media.mlir)按入口的融合方式、宽度与元素字节计算 `@extent`。注入用 `@route` 生成本段目标，`@inject` 只替换已验证的占位。独立记忆用 `@visible` 按同一请求且 `open ≤ past+j < close` 生成掩码。不能直接使用另一段的列。全隐藏时上下文为零，保留查询残差。

| 类型 | 可机检的数据来源与形状 | 当前执行范围 |
|---|---|---|
| 图片 | 固定处理器对 RGB 产生 `grid=(1,h,w)` 和连续 FP32 patch，P=1536。`h,w` 正且可被 2 整除。核对实际字节与摘要。`N=h×w`，`F=N/4` | 真实 Qwen 编码及注入，`[start,end)` 恰好 F 个占位，起止标记在区间外 |
| 视频 | 带处理器与内容摘要的 `Video(Grid(4,6,2),(0,40000,90000),2)`，微秒时间严格递增，2 个时间组、48 个 patch、12 行结构特征 | 只检查描述。没有解码、补帧、时间位置和权重后端，执行拒绝 |
| 音频 | 带来源的 `Audio(16000,15680,16000,400,160)`，容器与有效数、Hz、窗、步长。完整窗为 `1+floor((15680−400)/160)=96` | 只检查描述。没有音频编码和投影后端，执行拒绝 |
| 预计算 | Qwen 用原有序组的 BF16 投影。独立记忆示例的可信 fixture 对实际 FP32 `[M,4]` K/V 取摘要，附网格和绝对窗口 | 两条路径均实际读张量。后者是合成单头，不代表第二个真实 VLM |

### 3.1 在图片中间停下

[分块器](../examples/qwen35/image_chunks.py)先核对整条输入，再用 `@window` 求本步的有序组子区间。一次调用的 `F` 是实际借出的行数。图片占位为 `[2,66)` 时，已提交 `[0,34)` 对应消费 `[0,32)`，下一轴 `(2,6,2)`。本地分支要保留 `[32,64)` 的读取权、完整切点和未来读出。下一块 `[34,58)` 只读 `[32,56)`。不得把 34 当完整提示移交。

处理到 71 行，后续文本输入 `2438` 的 `positions=[71]`、`axes=[[15],[15],[15]]`、`image_rows=[]`、`features:bf16[0,H]`。目标进程重建本地计划，继续消费原来的版本和语言历史。独立记忆则仍须恢复 64 行、1024 字节可读数据与窗口。可见性与读取许可分别检查。

## 4. 兼容性和职责

入口的角色、顺序、类型、读出含义、状态更新或融合语义变化需新契约版本与显式适配。现有主版本、打印的程序、槽名、输入帧、游标和快照格式保持不变。模型摘要只覆盖对应程序，不能代替权重、处理器、代次、切分及数值环境核对。程序导入阶段拒绝异族签名、未知版本和错误连线。运行阶段在发布前拒绝越界输入、伪造来源和过期授权。已经提交的设备操作仍按现有完成和回收规则处理。

保留小入口避免给纯文本添加空视觉参数，保留实际 `func.call` 和 SSA 作为计算图，声明只描述边界。引入巨型可选参数表会让每个调用者重新推断合法组合。另存一份 Python 层图会造成连线和变换结果漂移。独立 C++ 检查和同切分数值对照分别检验静态来源与真实语义。

后续 Resource 与 Effect 可按角色、权重键、参数目标、槽模式、媒体生产者及实际使用点核对访问权限。State Transfer 可消费当前视图、位置、切点、顺序、未消费区间、读出与完整槽声明。入口检查本身不签发写权，不更改恢复策略，不证明异步完成。

## 5. 从实际 MLIR 到一次调用

### 5.1 声明与绑定

[Qwen](../examples/qwen35/model_ir.py) 和 [NeoX](../examples/models/import_model.py) 从各自的配置生成 `Entry`。`decoder` 只展开入口字段和已给定的槽，不展开模型层。`Entry.declare()` 生成函数类型及属性。`@encode` 用相同方法定义，手写的 [@cross](../examples/mlir/cross-attention.mlir) 在导入时与同一套 `Field` 描述逐项核对。`Engine` 用基础字段生成帧类型，图文 `@pack` 携带的最后一个 `index` 指向调用内来源。宿主完成借用检查后才会产生 `features` 张量。

`Entry.verify()` 在 MLIR 上遍历真实 `arg.uses`，得到 `(角色,名字) → [(站点,从零开始的操作数号)]`。同名共享参数保留全部使用点。它逐项检查类型、角色、更新和关键消费者，再从 `readouts` 唯一使用点向上找实际生产者。Qwen 应到 `final_norm`，NeoX 应到 `head` 或 `tied_head`，独立记忆应到 `arith.addf`。族验证器还检查完整层序、权重顺序、状态生产者与原生导入。`uses` 是从程序读出的检查结果，没有独立的执行顺序。原生 `rsi-opt` 是另一份独立检查，覆盖公共向量、读出、编码器、注入和记忆等边界，不能替代 Python 族导入器。

以下两段摘自第 6 节生成的 `image.mlir` 与 `bound.mlir`。只展示相关行，SSA 编号取自本次打印。示例的 H=32，真实模型为 1024。

```mlir
%1 = call @inject(%0, %arg6, %arg7) {rsi.site = "image_injection"} : (tensor<?x32xbf16>, tensor<?xi64>, tensor<?x32xbf16>) -> tensor<?x32xbf16>
%2:2 = call @mrope(%arg5) {rsi.site = "image_positions"} : (tensor<3x?xi64>) -> (tensor<?x64xbf16>, tensor<?x64xbf16>)
%7 = call @segment_mlp(%6, %arg12, %arg13, %arg14, %arg2) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x32xbf16>, tensor<64x32xbf16>, tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<?xi32>) -> tensor<?x32xbf16>
```

[绑定器](../examples/qwen35/packed_binding.py)在目标端的计划副本上特化第一层 MLP，再检查所有参数的直接消费者与导入时完全相同。

```mlir
%7 = call @mlp_selected(%6, %arg12, %arg13, %arg14, %arg2) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x32xbf16>, tensor<64x32xbf16>, tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<?xi32>) -> tensor<?x32xbf16>
%148 = call @select(%147, %arg3) {rsi.site = "readout"} : (tensor<?x32xbf16>, tensor<?xi32>) -> tensor<?x32xbf16>
%149 = call @head(%148, %arg8) {rsi.site = "tied_head"} : (tensor<?x32xbf16>, tensor<248320x32xbf16>) -> tensor<?x248320xbf16>
```

这里唯一改变的调用符号是 `@mlp_selected`。`%arg2` 仍是该站点的第 4 个操作数，不能改接同为 `tensor<?xi32>` 的 `%arg3`。`%arg6` 与 `%arg0` 同为 `tensor<?xi64>`，一个用于注入，一个用于 embedding。把 `%arg0` 接到 `@inject` 的行表位置，普通 MLIR 可以通过，项目验证会拒绝。单个字段的消费者可从 `inputs.json` 的 `consumers` 读取。图文 `positions` 的直接使用点列表为空是预期行为，实参仍有 T 行。

### 5.2 动态值与失败条件

对批内切片 `[l,r)`，令 `past = past_splits[i+1] − past_splits[i]`。共用的 [@segment](../examples/mlir/model-input.mlir) 返回 `(past + r − l, 是否在上限内)`。`Frame.validate_layout` 将返回值作为应有位置区间的右端点，独立记忆按这个区间给可见性计算提供位置。宿主还独立检查求和和上限。`@segment(3,4,0,4)` 得 `(1,true)`，同一段带 3 行历史得 `(4,true)`，带 4 行历史必须拒绝。这里只执行标准 MLIR 的整数规则，由已有 [Rules](../examples/qwen35/rules.py) 在宿主解释，张量计算仍由实际导入的算子执行。

| 时机 | 依据与错误示例 | 失败后的可见性 |
|---|---|---|
| 构图或导入 | 未知 `@8`、错 `grid_thw` 宽度、重复角色、错误读出生产者、旁路可见掩码 | 无可调用绑定 |
| 入队与借用 | 重复视图、伪造历史、切点落在网格行内、过期投影、图片号或内容不符 | 不授予错误读取或发布权。先前已签发的独立缓存仍依其生命周期管理 |
| 参数组装 | `Entry.tensors` 核对字段集合及实际维度、类型和设备。`segments`、`past_splits`、`grid_thw` 留在 CPU。`[T,M]` 转置为 `[M,T]` 即使两维都打印为 `?` 仍须拒绝 | 对应模型调用尚未发射，已完成的编码与语言状态发布分开处理 |
| 续跑 | 缺失 `[32,64)` 的引用、拿 34 当完整提示、把 71 用作旋转位置、将别的请求的投影交给同形段 | 保留上一版可见状态。若已经发射部分图，按 RFC 0028 隔离并显式恢复 |

## 6. 可复现的检查

### 6.1 无外部权重

从仓库根目录在 Bash 执行。`uv` 读取各脚本的依赖声明，使用 Python 3.12、Torch 2.11.0 和 IREE 3.15.0。第一条示例命令只需 CPU。完整检查另需按 [MLIR 构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 LLVM/MLIR 21.1、CMake 和 Ninja，设置 `MLIR_DIR` 与 `MLIR_OPT`。`OUT` 使用新目录。

```bash
mkdir -p build
OUT=$(mktemp -d "$PWD/build/inputs-XXXXXXXX")
uv run --no-project --python 3.12 examples/qwen35/input_demo.py --output "$OUT/demo"
cmake -S compiler -B "$OUT/native" -G Ninja -DMLIR_DIR="$MLIR_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT/native" -j2
ctest --test-dir "$OUT/native" --output-on-failure
export RSI_OPT="$OUT/native/rsi-opt"
export MLIR_OPT="${MLIR_OPT:?set MLIR_OPT to mlir-opt}"
for f in "$OUT"/demo/*.mlir; do
  "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
uv run --no-project --python 3.12 examples/qwen35/test_model_input.py
bash examples/check.sh cpu
```

[示例](../examples/qwen35/input_demo.py)用固定种子生成缩小的参数。两个本地对象执行已有交接协议。预期 `committed=[3,0]`、换序位置 `[0,3]`，图文 `branch=[34,[32,64],[2,6,2]]`、`resume=[71,15]`、`after=[72,16]`、编码次数 `[1,0]`，独立记忆两步查询累计 7、8 行。视频与音频均应记录 `no executable media backend`。输出 7 份 MLIR 和 1 份 JSON。独立运行两次可用 `diff -qr` 比较目录。

[专项测试](../examples/qwen35/test_model_input.py)还覆盖两张图片组成的预计算组与单图混排、不同内容的同形段在分块后换序、未完成提示的拒绝、实际 MLIR 规则变换、错误来源与消费点。`MLIR_OPT` 指向标准 `mlir-opt`，`RSI_OPT` 指向注册过 RSI 的程序。未设置时相应工具检查会跳过。

### 6.2 固定权重 CPU 与单卡

按 [Qwen 快照](../examples/qwen35/README.md#复现)、[处理器](image-language.md#6-可复制的命令)和 [Pythia 快照](model-families.md#6-复现与后续)准备 `MODEL`、`PROCESSOR`、`PYTHIA`。固定 revision 分别是 `2fc06364715b967f1860aea9cf38778875588b17` 和 `cf967c0a9a04383db6f7b1108d86b2962634b4ac`。本次只在 CPU 对照 Pythia。单卡复现要使用与设备匹配的 Torch 和 torchvision，先在有权限且已分配的设备上准备环境，避免多个进程组并发占用同一设备。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
uv run --no-project --python 3.12 examples/models/verify_models.py "$PYTHIA" --device cpu --output "$OUT/models"
run_inputs() {
  local device=$1 dst="$OUT/$1"
  local -a py=(uv run --no-project --python 3.12)
  if [[ $device == cuda ]]; then py=(python); fi
  mkdir "$dst"
  for name in revision streams matrix history; do
    "${py[@]}" "examples/qwen35/verify_$name.py" "$MODEL" --device "$device" --output "$dst/$name" || return 1
  done
  "${py[@]}" examples/qwen35/verify_image.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/image" --media "$dst/media" || return 1
  "${py[@]}" examples/qwen35/verify_chunks.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/chunks" || return 1
  "${py[@]}" examples/qwen35/verify_media_transfer.py "$MODEL" --processor "$PROCESSOR" \
    --device "$device" --output "$dst/bridge"
}
run_inputs cpu
# 在已准备的单卡环境另跑 run_inputs cuda
```

文本覆盖 [三组调度](../examples/qwen35/verify_revision.py)、双流、[适配器组合](../examples/qwen35/verify_matrix.py)与[冷热历史](../examples/qwen35/verify_history.py)。图文对照见 [原图与预计算](../examples/qwen35/verify_image.py)、[分块](../examples/qwen35/verify_chunks.py)、[两进程](../examples/qwen35/verify_media_transfer.py)。按相同命令和同一环境对基线 `9a09ac7` 和本版各建一个输出根，分别对各端子目录做 `diff -qr`。产物包含实际配置，保存在本地。跨设备或跨切分不要使用字节相等作为验收条件。

### 6.3 让旧进程和新进程直接交接

只对比文件无法说明不同版本进程能否互通。以下在可信的本版 checkout 执行，使用上一节 CPU 的 `bridge` 结果作回放参考。需要本地 Git 对象库中有 #34 的提交。`spawn` 子进程在反序列化前选自己的模块。原版和本版各管一端，传输还是 `ImageRoute` 原有的 `freeze → prepare → grant → install → retire`，没有转换包或补建状态。

```bash
OLD="$OUT/previous"
mkdir "$OLD"
git archive 9a09ac788174ce05a9a5768d434580cd52791fc3 | tar -xf - -C "$OLD"
head -n 4 examples/qwen35/verify_media_transfer.py > "$OUT/mixed.py"
cat >> "$OUT/mixed.py" <<'PY'
import os, sys
from pathlib import Path

source = Path(os.environ['PREFILL']).resolve()
target = Path(os.environ['DECODE']).resolve()
root = source if __name__ == '__main__' else target
# spawn inherits sys.path. Drop both candidate trees before importing the selected one.
sys.path[:] = [p for p in sys.path if not any(Path(p).resolve().is_relative_to(t) for t in (source, target))]
sys.path.insert(0, str(root / 'examples/qwen35'))
import verify_media_transfer, model_ir, image_model, packed_model

for m in (verify_media_transfer, model_ir, image_model, packed_model):
    assert Path(m.__file__).resolve().is_relative_to(root)
print(__name__, 'unified', hasattr(model_ir, 'entry'), flush=True)
if __name__ == '__main__':
    verify_media_transfer.run(*(Path(os.environ[k]) for k in ('MODEL', 'PROCESSOR')), 'cpu',
                              Path(os.environ['OUT']), replay=Path(os.environ['REFERENCE']))
PY
export MODEL PROCESSOR REFERENCE="$OUT/cpu/bridge"
PREFILL="$OLD" DECODE="$PWD" OUT="$OUT/forward" uv run --no-project --python 3.12 "$OUT/mixed.py"
PREFILL="$PWD" DECODE="$OLD" OUT="$OUT/reverse" uv run --no-project --python 3.12 "$OUT/mixed.py"
diff -qr "$REFERENCE" "$OUT/forward"
diff -qr "$REFERENCE" "$OUT/reverse"
```

## 7. 本轮结果和证据范围

基线为 [#34](https://github.com/jiweibo/RSInfra/pull/34) 的 `9a09ac7`。本轮导入与实际执行代码为 [`e5b2e36`](https://github.com/jiweibo/RSInfra/commit/e5b2e369c0c5fa2857b62b14436a4cae45bfc131)，[`95b0dc7`](https://github.com/jiweibo/RSInfra/commit/95b0dc779378f7ca237450255002cfb5067aaacd) 增加独立注册检查，[`0996a11`](https://github.com/jiweibo/RSInfra/commit/0996a116a87347e2b0db9fcf7353be7d9ec1da7d) 加入样例和回归。以下为本轮重跑，独立的历史时间线只见 [RFC 0028](media-transfer.md)。

| 证据 | 实际通过条件 |
|---|---|
| 无外部权重 CPU | 274 项 Python 测试、5 组 BF16 算例、CTest 1/1，独立方言测试 77 个预期拒绝。示例两次 8 个文件逐字节一致。专项 12 个错误程序可通过普通 MLIR 类型检查，绑定和注册验证都拒绝 |
| 真实 Pythia-14m CPU | 5 步、8 次逐序列对照，FP32 logits 和每步 12 个槽与独立 HF 逐元素相等。无设备结果 |
| 真实 Qwen3.5-0.8B 文本，每端 | 原版、候选、重放各 18 轮，连续执行 36 次调用。组合矩阵 19 项含基础参数及适配器。冷热历史 10 步共 12 次同端 HF 对照，logits 和全部 48 槽相等。H20 静态桶 7 步合计 49 段提交，CPU 没有设备提交 |
| 真实图文和缓存，每端 | 按 `B,T,M,A,R` 等不同顺序执行 4 步共 17 次检查。单图 71/15，双图 144/25。特征、注入、坐标、logits 和全部槽与同端同切分参考相等。预计算单图和双图合成 215 行，重用时编码 0 次，释放投影后继续预测 13 |
| 真实图文分块，每端 | 22 次同切分检查、12 个恢复点后续步骤。第 34 行保留 `[32,64)` 与 `(2,6,2)`。第 71 行后下一组三轴为 `(15,15,15)` |
| 真实图文双进程，每端 | 源端编码 1 次、目标端 0 次。分支完成后交接，目标端恢复 36 页及全部槽，`2438 → 13 → 561 → 1822`。故障后未发布，显式恢复得到 1829。H20 目标正式三步各提交 7 段，CPU 走 eager 并核对静态计算 |
| 跨版本 CPU | #34 Prefill 到本版 Decode 以及反方向各一次。双方实际使用各自的 MLIR、模型和接收逻辑。两次各 7 份产物都与同端 #34 对照逐字节相同 |
| 独立视觉记忆 | 合成 FP32 单头，7 行查询读取 64 行、1024 字节。两端逐步与标量实现对照，混排最大绝对差 `3.58e-7` 以内，交接对照 `1.20e-7` 以内，隐藏列概率为零 |

每端与各自 #34 归档比较，`revision + streams + matrix` 37 份、`history` 1 份、`image + media + chunks` 11 份、`bridge` 7 份，共 **56 份** JSON 与 MLIR 逐字节一致。重新读取静态程序并运行 `rsi-verify-program,canonicalize,cse,rsi-verify-program`。`check_flow.py` 与 `check_evidence.py` 对三组调度记录逐组检查，每端额外拒绝 72 个证据篡改样例。两端 Transformers 均为 5.14.1。CPU Torch 2.11.0、torchvision 0.26.0、Pillow 12.2.0，H20 Torch 2.11.0+cu130、torchvision 0.26.0+cu130、Pillow 12.3.0。

### 7.1 哪些差异可以观察到

整段与分块采用不同的数值切分。对同设备的提示末行和后两步记录 logits 最大绝对差，括号内是不同的状态槽数。后两步使用相同 Decode 输入。下面各格对应的 greedy 预测相同，不能据此推断全部状态相等。

| 平台与输入 | 提示末行 | 下一步 | 再下一步 |
|---|---:|---:|---:|
| CPU 单图 | 0.140625 (46) | 0.171875 (46) | 0.171875 (46) |
| CPU 双图 | 0.234375 (46) | 0.46875 (46) | 0.4375 (46) |
| H20 单图 | 0.15625 (47) | 0.1875 (46) | 0.21875 (46) |
| H20 双图 | 0.21875 (46) | 0.3828125 (46) | 0.40625 (46) |

跨设备也可能出现不同预测。例如冷热历史测试第二条输入 `(17,19,22)` 在 CPU 得到 20，在 H20 得到 18，各自与同端 HF 相同。校验分支必须保留设备数值条件和历史切分。

本次设备验证限单机单卡，包括两个宿主进程使用同一张卡。图提交数来自本轮执行记录，没有另外采集本轮 Nsight 时间线，不作延迟与吞吐结论。未验证跨版本 GPU 交接、跨机、多卡、图像内部切点跨端迁移、图文 LoRA 或另一个真实视觉语言模型。视频、音频只有描述层验证。统一资源效果、状态迁移及 P1 不属于本章实现。
