# 用离线页面调试一次请求

在仓库根目录运行下面的命令。需要 Python 3.9 或更新版本，标准库足够。无需安装 `uv`、PyTorch 或 MLIR，无需模型、网络和 GPU。

```bash
set -eu
mkdir -p build
out=$(mktemp -d "$PWD/build/ir-debug-XXXXXXXX")
python3 -I -S examples/qwen35/ir_debug.py --output "$out/index.html" --ir-dir "$out/ir"
printf '%s\n' "$out/index.html"
```

在支持原生 `dialog` 的现代浏览器中直接打开打印的 `index.html`。单独复制这个文件也能用。生成器只新建文件，重新生成时请换一个输出路径。`--ir-dir` 可省略。仓库内的 `page.html` 是模板。

## 先看哪一步

| 想回答的问题 | 在页面上的操作 | 应看到的证据 |
|---|---|---|
| K 写到哪里了 | 选「文本 · 候选」，点「追踪 layer3.k」，依次点结果、返回、状态、物理区 | `full_attention` 的结果 1，`@extend` 返回 7，逻辑下标 6，`2/vk` 物理区 1。点下方 `packed_model.mix` 打开本地源码 |
| 改了哪一次 MLP | 点「比较 MLP」及「IR 对比 → 跨计划 · 绑定」 | 两份计划的 `@mlp_selected` 声明不同。正常步骤的独立 Python 观测分别为 24 次默认、23 次默认加 1 次候选 |
| 计算过的 B 为何没有提交 | 选「混合批 · 取消 B」的 `#00`，将请求筛为 `B · epoch 1`，点「执行与发布」 | 整批计算 4 行，读出 2 行。B 的 24 个私有组均返回，历史为 `0 → 0`。A 发布到 3 |
| 71 和 15 各指什么 | 选「图文 · H20」的 `#02` | 已有 71 行历史，本次 KV 位置 71，三轴旋转坐标为 `(15,15,15)`。本步提交 7 段，独立采集未知 |
| 中止后会不会自动重发 | 在图文计划逐步看 `#03` 至 `#06` | `#03`、`#04` 各有 7 次独立发射。`#05` 仅返回到 `segment.0`，无正常等待、无发布。`#06` 单独调用 eager，历史从 74 到 75 |

在选择框之外用 `←`、`→` 逐步查看，用 `Tab` 移动焦点，`Enter` 打开节点，`Esc` 关闭详情。窄屏可以横向滚动步骤。清空搜索并选择「全部层」恢复所有调用点。切换请求后步骤编号仍为原数组下标。两份计划的请求名和版本不共用。

## 带入自己的归档

以下命令需要 `uv`、Python 3.12、脚本头声明的 PyTorch 2.11.0、IREE 3.15.0、NumPy 和 ml-dtypes。首次使用需准备依赖，已有缓存可设置 `UV_OFFLINE=1`。示例使用固定随机参数在 CPU 运行模型。重复传入 `--archive` 可并排比较。直接打开新生成的 `local.html`。

```bash
set -eu
mkdir -p build
out=$(mktemp -d "$PWD/build/ir-local-XXXXXXXX")
uv run --no-project --python 3.12 examples/qwen35/lowering_demo.py --output "$out/first"
uv run --no-project --python 3.12 examples/qwen35/lowering_demo.py --output "$out/replay" --replay "$out/first"
diff -qr "$out/first" "$out/replay"
uv run --no-project --python 3.12 examples/qwen35/ir_debug.py \
  --archive "$out/first/candidate" --archive "$out/first/baseline" --output "$out/local.html"
uv run --no-project --python 3.12 examples/qwen35/test_ir_debug.py
```

导入使用 `lowering@1`。`origins.json` 和对应 MLIR 都必需，缺少 `execution.json` 时只能看计划。若有 [trace_media.sh](../qwen35/trace_media.sh) 的完整旧采集，改用 `--media-trace "$TRACE"` 指向同时包含 `lowering/`、`probe/`、`observed.json` 和统计 CSV 的目录。只传 `--archive "$TRACE/lowering"` 时独立设备活动保持未知。

导入后请求名映射为 `Q1`、`Q2` 等。自有 MLIR 的注释、字符串和元数据仍可包含敏感信息，分享 HTML 和导出文件前需要自行审阅。不要把外来的 HTML 当成归档输入打开。受信任的生成器只读取数据，页面不加载归档中的脚本。

[中文 RFC 0033](../../docs/ir-debugging.md) 列出支持范围、证据来源、失配诊断、验证方法和限制。[页面交互测试](test-viewer.js) 供开发时的浏览器测试工具使用，生成器不会将它嵌入页面。
