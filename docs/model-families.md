# RFC 0021 · 跨模型导入与动态专家路由

[导入边界](hf-import.md) · [打包模型](model-ir.md) · [状态](state-ir.md) · [核心契约](core-contracts.md) · [统一入口](../examples/models/import_model.py) · [验收程序](../examples/models/verify_models.py)

## 1. 结论与范围

同一个 `Engine.step` 能执行两种结构明显不同的因果模型。输入是由调用者分段、指定读出行的 token ID。导入器决定权重身份、每层计算、状态角色、精度和位置规则。执行器只根据绑定后的 MLIR 调用算子。Store 负责从一个版本出发，在完成后按序列发布或丢弃。增加模型族无需给调度器增加一个模型名称分支。

| 证据 | 权重与配置 | 实际执行 | 结论范围 |
|---|---|---|---|
| [Pythia-14m](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) | 已训练的固定公开 checkpoint，76 个 F16 张量，显式升到 FP32 | 六层并行残差、全部注意力、所有词表列、12 个 KV 槽 | 本轮 CPU 多步重排，独立 HF 同设备同切分对照 |
| [Qwen3.5-0.8B](../examples/qwen35/README.md) | 原固定 checkpoint，320 个文本参数，输出头共享 | 24 层混合注意力、48 个状态槽，原 `packed_extend@1` 和动态参数 `@2` | 原测试、连续存储和分页轨迹继续保留 |
| [缩小模型](../examples/models/test_models.py) | 确定性随机权重，NeoX 1、2、3 层与混合模型 3 层 | 同一模型入口与状态验证，三层混合模型另走前缀和传输 | 用来证伪固定层数、固定层序和共享假设，不衡量模型质量 |
| [MoE](../examples/mlir/moe.mlir) | 独立三专家块，给定输入与合成权重 | MLIR 下沉到真实张量路由、分组、选中专家、逆排列和加权归并 | 数值、调用与路由验证。没有加载完整 MoE checkpoint，没有跨卡通信 |

### 新增模型的边界

`import_model(root, device, lora=False)` 只接受明确声明且受支持的 `model_type`。`qwen3_5` 进入原快照校验器，`gpt_neox` 进入受限平行残差导入器。未知模型拒绝，程序不执行仓库代码。新入口沿用原有 Qwen 的模型与执行器，原调用方也可以继续直接使用 `PackedModel`。测试用 `NeoX(raw, tensors)` 能构造缩小配置，真实入口还核对下面两个文件的 SHA-256。相同仓库名下的历史模型可能多出旧因果掩码、旋转频率等持久化缓冲，不能只对名字做匹配。

| 文件 | SHA-256 |
|---|---|
| `config.json` | `f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17` |
| `model.safetensors` | `116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1` |

## 2. 模型族负责哪些语义

| 契约 | Qwen3.5 文本 | GPT-NeoX 平行残差 |
|---|---|---|
| 输入 | 零起点因果文本，拒绝保留的多模态 ID | 零起点因果 ID，`0 ≤ id < 50304`，最长 2048 |
| 注意力 | 按 `layer_types` 选择 GDN 或有门 GQA | 所有层 4 头、每头 32 维，QKV 带偏置，每头的 Q、K、V 相邻 |
| 位置 | 文本部分 MRoPE | 旋转 Q/K 各头的前 8 维，前后半旋转，底数 10000，V 原样 |
| 残差 | 注意力后的残差送到第二个 RMSNorm | 两个有偏置 LayerNorm 都读原始 `x`，`(MLP + Attention) + x` |
| MLP 与输出 | SiLU 门控、共享 embedding、先选行 | GELU 精确模式、两次带偏置线性层、独立输出头、先投影再选行 |
| 资源 | BF16 KV 追加，卷积和 FP32 递归态替换 | 每层只追加一对 FP32 KV，输出 FP32 |

NeoX 的配置必须显式给出 `GPTNeoXForCausalLM`、`use_parallel_residual=true`、`use_cache=true`、`attention_bias=true`、`hidden_act=gelu`、两个 dropout 为零、`rope_scaling=null` 及存储 dtype。头数必须整除隐层宽度，旋转宽度为正偶数且不超过头宽。拒绝缺字段、代替整数的布尔值、非有限 epsilon、未知算子、量化配置、滑窗与未识别的键。BOS、EOS、训练初始化等元数据只经过白名单和快照校验，本程序不负责生成停止策略。缩小配置也使用同一字段检查。

### 从 checkpoint 到参数 SSA

令 `H=128, M=512, V=50304`。权重按下表生成声明，词典的迭代顺序不会决定加载位置。`i` 取自配置的层号。所有参数源都带 `rsi.weight`，偏置也有独立的资源名。

| 路径 | 源形状 | 使用者 |
|---|---|---|
| `gpt_neox.embed_in.weight` | `[V,H]` | `embedding` |
| `embed_out.weight` | `[V,H]` | `head`，无输出偏置 |
| `gpt_neox.layers.i.{input_layernorm,post_attention_layernorm}` | 每个 weight 和 bias 为 `[H]` | 两个并行分支的归一化 |
| `…attention.query_key_value` | `[3H,H]` 与 `[3H]` | 先变为 `[T,4,96]`，再沿末维切为三份 |
| `…attention.dense` | `[H,H]` 与 `[H]` | 注意力输出 |
| `…mlp.dense_h_to_4h`、`…mlp.dense_4h_to_h` | `[M,H]` 与 `[M]`、`[H,M]` 与 `[H]` | GELU 两侧投影 |
| `gpt_neox.final_layer_norm` | `[H]` 与 `[H]` | 末层归一化 |

真实模型的 `tie_word_embeddings=false` 要求两个独立参数和两个独立使用位置。没有从矩阵形状推断共享。缩小模型的 `true` 要求省略 `embed_out.weight`，`tied_head` 必须复用同一个 SSA 参数。测试另复制一份相同数值作为独立头，检查输出一致而程序摘要、参数个数和资源身份不同。键集、形状、类型、连续性、非有限值和起始地址别名在绑定前核对。真实入口拒绝任何字节变化。加载后张量代次与地址进入已有 `check_identity`，普通原地修改导致过期。

## 3. 数据、状态和验证边界

[PackedEntry](../examples/qwen35/packed_model.py) 复用五个帧输入。`T` 是本次所有有效行，`P` 是所有请求历史长度之和，`R` 是读出数。`segments` 与 `past_splits` 长度同为 `B+1`。行区间 `[l,h)` 与历史区间 `[a,b)` 一一对应，位置必须是 `b-a … b-a+h-l-1`。每个请求至少一行。读出允许为空、重复或重排。输入和输出的 `?` 不暗示 `T=P=R`。

```text
@extend(tokens[T], positions[T], segments[B+1], readouts[R], past_splits[B+1],
        weights..., (K_i[P,4,32], V_i[P,4,32])...)
    -> (logits[R,V], (dK_i[T,4,32], dV_i[T,4,32])...)
```

`attention` 只读这一段的历史和本段新行。因果上界是历史长度加段内行号。返回已旋转的新 K 和新 V。新行在 Store 内与各自的旧段拼接。`@step` 的 `scores` 必须与模型的结果元素类型相同。无读出的段仍然更新状态。未授权、超上下文、段边界错误、状态形状错误、试图部分发布及过期版本都在相应边界拒绝。完整状态仍以同一个版本原子发布。

1. [导入器](../examples/models/import_model.py) 用标准 `func.call`、`arith.addf` 生成完整 `neox.packed_extend@1`。非形状常量由 `rsi.config`、`rsi.tied` 及算子版本确定。Python 绑定只接收与配置重新生成的规范展开相等的程序，尚不接受等价的任意优化结果。`executor.lower` 解析 SSA 边和实际导入，逐次记录执行的站点。运行路径没有调用 HF forward。
2. [独立验证器](../compiler/rsi-opt.cpp) 检查每个入参的唯一角色、状态的输入位置、同一生产者及返回顺序、追加模式、层号和共享关系。FP32 `state.kv@1` 暂存投影显式声明层数、头数和宽度，检查每组唯一租约与 delta。原 `qwen35.stage@1` 的 24 组约束仍限于该版本。CPU 执行由 Store 完成，带 `!rsi` 类型的投影只交给注册过该方言的工具。
3. [分页](../examples/qwen35/paged.py) 当前物理池只接受 BF16 KV。FP32 NeoX 使用连续 Store，申请该页池直接失败。`prefix.longer@2` 的第四个参数变为 `i1 complete`，由 Store 检查实际页代次、数量、唯一性和替换槽。旧的 `@1` 调用者需同时更新签名与调用点。传输用 `slot.name` 和模型实际集合核对。图捕获核对绑定程序里的调用顺序、桥接数和返回数。具体图配方、Qwen 传输格式及固定回归检查器仍有各自的适用范围。
4. 缩小的三层 GDN、注意力、GDN 顺序只产生 6 个状态槽和 1 个桥接点。`Plan` 从声明生成默认桥接表，外部指定的错误表拒绝。验证同一 pin 分支和跨布局的完整 6 槽恢复。这里检验的是可变数量的运行时资源，旧的固定 checkpoint 投影不能用来给该缩小模型背书。

## 4. 独立 MoE 结构样例

[moe.mlir](../examples/mlir/moe.mlir) 的四次调用由 [moe.py](../examples/models/moe.py) 验证、绑定、执行。专家 ID 是动态值。专家矩阵是三个静态参数槽中的两组堆叠权重。路由没有产生持久 KV 或发布权限。

| 调用 | 参数和结果 | 必须成立 |
|---|---|---|
| `route` | `x[T,4]` 和 `router[3,4]` → `id[T,2]`、`mass[T,2]` | 按分数降序稳定排序，同分选小 ID，仅对选中的两项做 softmax |
| `partition` | `x`、`id` → `batch[2T,4]`、`splits[4]`、`order[2T]` | 每行两个不同的合法 ID。按专家稳定分组，`order[j]//2` 给出源行 |
| `experts` | `batch`、`splits`、`up[3,6,4]`、`down[3,4,6]` → `active[2T,4]` | 每个非空区间调用一次 `down(GELU(up(x)))`，空区间零调用 |
| `combine` | `active`、`order`、`mass` → `result[T,4]` | 恢复到原行与选择次序。排列必须完整，权重逐行非负且和为 1 |

路由矩阵为前三个坐标的单位投影。两个专家权重栈分别按零起点展平下标 `i` 填入 `((5i mod 23)−11)/16`。标量参考用 Python 排序、内积、`exp` 和 `erf` 独立计算每行，不使用分组或逆排列代码。三组输入、期望与实际如下。

| 行输入 | 实际 top-2，与参考相同 | 实际调用的专家及行数 |
|---|---|---|
| `[[0,0,0,2]]` | `[[0,1]]`，各半 | `0→1, 1→1` |
| `[[1,0,3,2],[1,4,0,-1],[-2,2,3,1],[4,4,4,0]]` | `[[2,0],[1,0],[2,1],[0,1]]` | `0→3, 1→3, 2→2` |
| `[[1,2,0,0],[3,1,-1,2]]` | `[[1,0],[0,1]]` | `0→2, 1→2` |

CPU 的输出最大绝对差 `1.1920929e-7`，要求 `atol=2e-6, rtol=1e-6`。另核对每行概率、排列、专家区间与调用次数。拒绝缺栈、错误维度、非有限值、越界或重复 ID、非法质量、重复排列、换掉路由契约、把原始分组结果直接接给归并等反例。目前没有容量截断、丢 token、共享专家、量化、负载均衡损失或专家并行。

## 5. 真实 Pythia 多步结果

固定 PyTorch 2.11.0、Transformers 5.14.1，FP32 最高矩阵精度，CPU 4 线程。独立 `GPTNeoXForCausalLM` 用 eager，为 A 和 B 分别持有一份缓存。每次读出全部行，下一步的单行续写取前一步末行 greedy。每一行比较 50304 列，逐槽比较整个可见历史。每次 HF 执行用 hooks 观察真实的 0 到 5 层调用。每次 packed 调用观察 29 个唯一站点和 12 个更新。

| 步 | 输入顺序 | 逐行 greedy，与 HF 相同 | 发布后长度 A、B |
|---|---|---|---|
| 1 | A `[0,3,7]`，B `[17]` | `[50,346,6732]`，`[15]` | 3、1 |
| 2 | B `[4,9]`，A `[6732]` | `[17,17]`，`[28]` | 4、3 |
| 3 | B `[17]` | `[89]` | 4、4 |
| 4 | A `[11,15,2,6]`，B `[89]` | `[187,187,2,187]`，`[17]` | 8、5 |
| 5 | A `[187]` | `[187]` | 9、5 |

首次直接把各段拼成一个矩阵做投影，第二步 B 的 logits 最大绝对差 `0.0008657575`，超过 `atol=1e-4, rtol=1e-5`。固定 B 的 `[17] → [4,9]`，单独执行两步差均为零。混排后第 0 层两个归一化输入分支一致，注意力和 MLP 的结果已出现约 `1e-7` 差异。因此保留一次 packed 入口和每层一组调用，在投影和归一化实现内部按段执行，保持独立参考的计算形状。复测 5 次入口、8 次逐序列发布，CPU logits 与全部 KV 的最大绝对差均为 0。没有据此推导混排 GEMM、不同切分或异设备的数值与性能。

## 6. 复现与后续

按 [MLIR 构建说明](../examples/mlir/README.md) 准备注册工具。以下命令在仓库根目录执行。`hf` 只下载指定两个公开文件，后续验证只读本地文件。输出目录须为新目录。

```bash
export MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt"
ctest --test-dir build/native --output-on-failure
bash examples/check.sh cpu
export PYTHIA="$PWD/build/pythia-14m"
hf download EleutherAI/pythia-14m config.json model.safetensors \
  --revision cf967c0a9a04383db6f7b1108d86b2962634b4ac --local-dir "$PYTHIA"
uv run --no-project --python 3.12 examples/models/verify_models.py "$PYTHIA" \
  --device cpu --output build/models-cpu
for file in build/models-cpu/*.mlir examples/mlir/moe.mlir; do
  "$RSI_OPT" "$file" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
```

`models.json` 记录模型和程序摘要、帧、站点、真实 HF 层序、逐行 ID、每个状态槽误差、路由概率、顺序和调用。`neox.mlir`、`step.mlir`、`stage.mlir` 分别用于检查计算、控制和暂存。权重无关的负例由 `examples/models/test_models.py` 运行。Qwen 的原回归入口见[说明](../examples/qwen35/README.md)。已分配设备且预置同一公开快照时可将模型验证命令改为 `--device cuda --output build/models-gpu`。本轮新增模型只报告 CPU 结果。

扩展到下一族时首先提供源字段、权重与状态的封闭映射，再提供同形错接反例与独立多步参考。当前加载器只承诺两份固定快照，不做通用模型代码追踪。NeoX 的 FP32 分页、策略绑定、动态适配器和图捕获尚未实现。MoE 的后续切分需另外定义专家所有权、分发与归并通信的完成条件。
