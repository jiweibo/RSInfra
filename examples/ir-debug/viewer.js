"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const {runs, source, example} = JSON.parse($("data").textContent);
  const label = ["文本 · 候选", "文本 · 默认", "混合批 · 取消 B", "图文 · H20"];
  const guards = {
    "not-captured": "捕获不可用或代次不匹配", "address-changed": "捕获时的地址已变化",
    "shape-or-capacity": "行数、读出或容量不满足单行回放条件", "placement": "放置不兼容",
    "graph-layout": "布局不符", "implementation": "实现已变更", "adapter-version": "适配器已换代",
    "foreign-capture": "捕获不属于当前计划", "plan-guard": "计划守卫拒绝"
  };
  const origins = {
    "torch.full_attention": "packed_model.mix", "torch.linear_attention": "packed_model.mix",
    "torch.mlp": "native.mlp", "torch.mlp.up_first@1": "packed_binding.up_first",
    "torch.segment_mlp": "packed_model.segment_mlp", "torch.rms": "native.rms",
    "torch.segment_rms": "packed_model.segment_rms", "torch.rope": "native.positions",
    "torch.inject": "image_model.inject", "torch.mrope": "image_model.mrope"
  };
  const locations = {
    "00-model": "model_ir.program", "00-state": "state_ir.stage_module", "00-engine": "engine_ir.Engine._finish",
    "01-layout": "paged.lower_storage", "02-storage": "paged.lower_storage", "03-private": "lowering.lower_stage",
    "04-plan": "lowering.specialize_plan", "05-bound": "packed_binding.build", "06-graph": "cuda_plan.CudaPlan.step"
  };
  const key = v => `${v.seq} · epoch ${v.epoch}`;
  const title = (r, i) => example ? label[i] : `计划 ${i + 1} · ${r.abi.includes("image") ? "图文" : "文本"}`;
  const layout = r => `${r.layout[0]}/${r.layout[1]}`;
  const graph = row => row?.backend === "cuda-graph";
  const layer = site => /layers\[(\d+)\]/.exec(site)?.[1] ?? "入口与读出";
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const stepID = i => `#${String(i).padStart(2, "0")}`;
  let run, ordinal, steps, current, row, view, request, site, peer, tab = "trace", slots;

  function el(tag, cls, ...parts) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    n.append(...parts);
    return n;
  }
  const div = (cls, ...parts) => el("div", cls, ...parts);
  const text = s => el("p", "", s);
  const hint = s => el("p", "muted", s);
  const code = s => el("code", "", s);
  const pill = (s, cls = "") => el("span", `pill ${cls}`, s);
  const head = s => el("h3", "", s);
  function button(caption, fn, pressed) {
    const b = el("button", "", caption);
    b.onclick = fn;
    if (pressed !== undefined) b.setAttribute("aria-pressed", String(pressed));
    return b;
  }
  function options(select, pairs, value) {
    select.replaceChildren(...pairs.map(([k, s]) => new Option(s, k)));
    select.value = value;
  }
  function modal(caption, ...parts) {
    $("heading").textContent = caption;
    $("detail").replaceChildren(...parts);
    $("dialog").showModal();
    $("dialog").scrollTop = 0;
  }
  function symbol(name) {
    const src = source[name];
    const b = button(name, () => modal(name, code(src.location),
      hint("当前查看器源码 · 用于定位职责，不能证明该函数在某次设备回放中逐项执行。"), el("pre", "", src.text)));
    b.className = "link";
    return b;
  }
  $("close").onclick = () => $("dialog").close();
  $("help").onclick = () => modal("按步骤调试",
    text("选择计划和请求，按 ← → 切换步骤。编号沿用 execution.json 的数组下标，从 0 开始。Tab 移动焦点，Enter 打开，Esc 关闭详情。"),
    text("输入层号或搜索状态名、算子、权重。点击路径中的节点查看原始 MLIR，点源码符号查看本地定义。IR 对比可选任意两个阶段，也可跨同一语义的计划查看。"),
    text("蓝色表示计划或来源。返回和发布来自运行记录。只有逐窗匹配的 Nsight 汇总能提供独立采集次数。未知表示没有相应证据。图提交数、节点数和 kernel 活动数分别统计。"),
    text("请求只在单份归档内有意义。混排的模型调用属于整批，私有更新和发布按请求计算。这个只读页面不会驱动模型、重放设备或联网。"));

  function chooseRun(i) {
    ordinal = i;
    run = runs[i];
    peer = runs.find(r => r !== run && ["00-model", "00-state", "00-engine"].every(k => r.stages[k] === run.stages[k]));
    [...$("runs").children].forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
    slots = new Map();
    for (const [name, group] of Object.entries(run.writes)) {
      group.from.forEach((value, j) => {
        if (!slots.has(value.site)) slots.set(value.site, []);
        slots.get(value.site).push({...value, name, index: group.results[j], bank: group.banks[j], mode: group.impl});
      });
    }
    const ids = [...new Set(run.rows.flatMap(r => r.views.map(key)))];
    options($("request"), [["", "全部请求"], ...ids.map(k => [k, k])], "");
    $("request").disabled = !ids.length;
    const layers = [...new Set(Object.keys(run.sites).map(layer))];
    options($("layer"), [["", "全部层"], ...layers.map(k => [k, isNaN(k) ? k : `第 ${k} 层`])], "");
    $("query").value = "";
    site = [...slots].find(([, values]) => values.some(v => v.slot === "layer3.k"))?.[0] || run.selected;
    tab = "trace";
    $("foot").textContent = `${run.abi} · ${run.precision} · 模型代次 ${run.generation} · ${Object.keys(run.ir).length} 份 MLIR · ${run.registered ? "导入时通过注册验证" : "未运行注册验证"} · ${example ? (i === 3 ? "历史设备记录 6b3b258" : "#39 的 CPU 归档") : "导入的本地记录，未认证来源"}`;
    filterSteps();
  }

  function filterSteps() {
    request = $("request").value;
    steps = run.rows.map((_, i) => i).filter(i => !request || run.rows[i].views.some(v => key(v) === request));
    const profile = run.profile;
    const completed = sum(run.rows.filter(r => !r.abort).map(r => r.replays));
    const aborted = sum(run.rows.filter(r => r.abort).map(r => r.replays));
    $("totals").replaceChildren(el("strong", "", `整份计划 · ${run.rows.length || "无"} 条记录`),
      run.rows.length ? text(`Graph 提交 · 完成步 ${completed} / 中止步 ${aborted}`) : text("执行与发布未知"),
      profile ? text(`独立采集 · ${profile.windows.length} 窗口 / ${profile.kernels.flat().length} 次发射 / ${sum(profile.kernels.flat())} 次 kernel 活动 / ${profile.nodes} 个不同节点`) : text("独立设备采集 · 未知"));
    $("steps").replaceChildren(...steps.map(i => {
      const r = run.rows[i], selected = r.views.filter(v => !request || key(v) === request);
      const status = r.abort ? "中止" : selected.every(v => v.seq in r.published) ? "发布" : selected.some(v => v.seq in r.published) ? "部分发布" : "丢弃";
      const b = button(code(stepID(i)), () => pick(i));
      b.dataset.step = i;
      b.append(el("strong", "", `${graph(r) ? "Graph" : "Eager"} · ${status}`),
        el("small", "", selected.map(v => `${v.seq} ${v.length} → ${r.published[v.seq] ?? v.length}`).join(" / ")));
      return b;
    }));
    pick(steps[0]);
  }

  function pick(i) {
    current = i;
    row = run.rows[i];
    view = row?.views.find(v => key(v) === request) || row?.views[0];
    $("prev").disabled = !row || i === steps[0];
    $("next").disabled = !row || i === steps.at(-1);
    [...$("steps").children].forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.step) === i)));
    revealStep();
    summary();
    filterSites();
  }
  function revealStep() {
    const scroller = $("steps"), b = scroller.querySelector('[aria-pressed="true"]');
    if (!b) return;
    const rect = b.getBoundingClientRect(), box = scroller.getBoundingClientRect();
    if (rect.left < box.left || rect.right > box.right) scroller.scrollLeft += rect.left - box.left - 4;
    if (rect.top < box.top || rect.bottom > box.bottom) scroller.scrollTop += rect.top - box.top - 4;
  }
  window.addEventListener("resize", revealStep);
  function move(by) {
    const n = steps[steps.indexOf(current) + by];
    if (n !== undefined) pick(n);
  }
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  $("request").onchange = filterSteps;
  document.addEventListener("keydown", e => {
    if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey || $("dialog").open || e.target.matches("input, select, pre")) return;
    if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
      e.preventDefault();
      move(e.key === "ArrowRight" ? 1 : -1);
    }
  });

  function windowKernels() {
    return run.profile?.kernels[run.profile.windows.indexOf(current)];
  }
  function summary() {
    const box = $("summary");
    if (!row) {
      box.replaceChildren(el("h2", "", "仅有计划"), hint("缺少 execution.json，调用、请求、发布和完成事件未知。"));
      return;
    }
    const end = row.published[view.seq];
    const batch = row.views.length > 1;
    const outcome = row.abort ? "中止 · 未发布" : end === undefined ? "丢弃 · 未发布" : "已发布";
    const badges = div("line", el("h2", "", `${stepID(current)}　请求 ${view.seq} · v${view.version}`),
      pill(row.backend, "info"), pill(outcome, row.abort ? "bad" : end === undefined ? "warn" : "good"));
    if (batch && !request) row.views.forEach(v => badges.append(button(v.seq, () => {
      view = v;
      summary();
      paint();
      $("summary").querySelector('[aria-pressed="true"]').focus();
    }, v === view)));
    const i = row.views.indexOf(view), f = row.frame, start = f.segments[i], stop = f.segments[i + 1];
    const kv = f.positions.slice(start, stop);
    const range = kv.length === 1 ? String(kv[0]) : `${kv[0]}…${kv.at(-1)}`;
    const metric = (k, v) => div("", el("dt", "", k), el("dd", "", v));
    box.replaceChildren(badges, el("dl", "metrics",
      metric("已提交历史", `${view.length} → ${end ?? view.length}`), metric("本次 KV 位置", range),
      metric(f.axes ? "旋转坐标 · T / H / W" : "文本旋转位置", f.axes ? f.axes[start].join(" / ") : range),
      metric("整批计算 / 读出", `${f.positions.length} / ${f.readouts.length}`),
      metric("Graph 提交 / 独立采集", `${row.replays} / ${windowKernels()?.length ?? "未知"}`)));
    let note = `模型调用 ${row.calls} 次，读出行 [${f.readouts.join(", ")}]。`;
    if (row.guard && !graph(row)) note += `守卫 ${row.guard} · ${guards[row.guard]}，发射前选择 eager。`;
    if (graph(row)) note += row.waited ? `捕获代次 ${row.generation}，record 和 wait 已返回。` : "没有正常 wait 返回。";
    if (row.abort) note += `最后返回 ${row.submit_returns.at(-1) ?? row.host_returns.at(-1)}，本步未自动重发。`;
    if (row.quarantined) note += "资源已隔离，禁止复用。";
    if (run.profile && current === 6) note += "故障后单独调用，显式恢复。";
    if (example && ordinal === 0 && current === 4) note += "私有暂存后注错，调用方在本步显式恢复。";
    if (example && ordinal === 2 && current === 0) note += "B 在决策时取消，只有 A 发布了 3 行。";
    if (example && ordinal === 2 && current === 1) note += "C 从 A 的 3 行前缀分支。";
    box.append(div(`notice ${row.abort ? "bad" : end === undefined ? "warn" : "info"}`, note));
  }

  function filterSites() {
    const q = $("query").value.toLowerCase().trim(), wanted = $("layer").value;
    const found = Object.entries(run.sites).filter(([s, meta]) => {
      if (wanted && layer(s) !== wanted) return false;
      const words = [s, meta.callee, meta.contract, meta.impl, ...meta.reads.map(r => r[2]),
        ...(slots.get(s) || []).map(v => v.slot), s === run.selected ? run.binding.impl : ""];
      return words.some(w => w.toLowerCase().includes(q));
    }).map(([s]) => s);
    if (!found.includes(site)) site = found[0];
    options($("site"), found.map(s => [s, s]), site);
    $("site").disabled = !site;
    $("matches").textContent = `${found.length} / ${Object.keys(run.sites).length} 个调用点`;
    paint();
  }
  function jump(name, query) {
    $("layer").value = "";
    $("query").value = query;
    site = name;
    tab = "trace";
    filterSites();
  }
  $("jumpK").onclick = () => jump(null, "layer3.k");
  $("jumpM").onclick = () => jump(run.selected, "mlp");
  $("layer").onchange = filterSites;
  $("query").oninput = filterSites;
  $("site").onchange = () => {site = $("site").value; paint();};
  for (const b of $("tabs").children) b.onclick = () => {tab = b.id; paint();};

  function paint() {
    for (const b of $("tabs").children) b.setAttribute("aria-pressed", String(b.id === tab));
    $("filters").hidden = $("shortcuts").hidden = tab === "events";
    const main = $("content");
    main.replaceChildren();
    if (tab === "events") return events(main);
    if (!site) {
      main.append(hint("没有匹配的调用点。"), button("清除筛选", () => jump(run.selected, "")));
    } else if (tab === "compare") compare(main);
    else trace(main);
  }

  // Origins and the ordered receipts determine identity. Printed MLIR is only a reading aid.
  function relevant(stage, line) {
    const group = slots.get(site)?.[0]?.name;
    if (["00-model", "05-bound"].includes(stage)) {
      const callee = stage === "05-bound" && site === run.selected ? run.binding.callee : run.sites[site].callee;
      return line.includes(`rsi.site = "${site}"`) || line.includes(`private @${callee}(`);
    }
    if (stage === "03-private" && group) return line.includes(`rsi.site = "${group}"`) || line.includes(`private @write_${group}(`);
    if (stage === "00-state" && group) return line.includes(`"${group}"`) || line.includes(`"${group}.`);
    return true;
  }
  function openIR(stage, returning = false) {
    if (stage === "receipt") {
      if (!row) return modal("缺少 execution.json", hint("没有本次调用的运行证据。"));
      const i = row.model_returns.indexOf(site);
      return modal(`execution.json[${current}] · ${site}`, symbol("lowering_evidence.observation"),
        text(i < 0 ? "没有 Python 站点返回记录。" : `model_returns[${i}] = ${row.model_returns[i]}`),
        el("pre", "", JSON.stringify({backend: row.backend, calls: row.calls,
          selected_returns: row.selected_returns.filter(x => x.site === site), submit_returns: row.submit_returns}, null, 2)));
    }
    const lines = run.ir[stage].split("\n");
    const excerpt = lines.map((s, i) => ({s, i})).filter(({s}) => returning ? s.trim().startsWith("return ") : relevant(stage, s));
    const parts = [hint(`SHA-256 ${run.stages[stage]}`), symbol(locations[stage])];
    if (returning) {
      const values = excerpt[0].s.trim().slice(7).split(" : ")[0].split(", ");
      parts.push(text(slots.get(site).map(v => `返回 #${v.index} · ${values[v.index]} → ${v.slot}`).join("　")));
    }
    parts.push(el("pre", "", excerpt.map(({s, i}) => `${i + 1}  ${s}`).join("\n")));
    modal(`${stage}.mlir · ${site}`, ...parts);
  }
  function node(k, value, note, stage, returning) {
    const b = button(el("small", "", k), () => openIR(stage, returning));
    b.append(code(value), el("small", "", note));
    return b;
  }
  function privateReceipt(name) {
    if (!row) return "返回未知";
    const n = row.views.indexOf(view) * Object.keys(run.writes).length + Object.keys(run.writes).indexOf(name);
    return row.private_returns[n] === name ? "私有写入已返回" : "无私有写入返回";
  }
  function trace(main) {
    const meta = run.sites[site], selected = site === run.selected, bound = selected ? run.binding : meta;
    const returned = row?.model_returns.includes(site);
    const evidence = !row ? "执行未知" : graph(row) ? "Graph 内单算子未知" : returned ? "Eager 已返回" : "无返回记录";
    main.append(div("line title spread", code(`@extend · ${site}`), pill(evidence, returned ? "good" : "")));
    const outputs = slots.get(site);
    const refs = div("line", symbol(origins[bound.impl] || "packed_model.PackedModel.__init__"));
    if (outputs) {
      for (const v of outputs) {
        const where = v.bank < 0 ? "固定状态" : `物理区 ${v.bank}`;
        main.append(div("chain",
          node("模型调用", `结果 #${v.result}`, `@${meta.callee}`, "00-model"),
          node("@extend 返回", `#${v.index} · ${v.slot}`, `逻辑下标 ${v.index - 1}`, "05-bound", true),
          node("状态更新", v.mode, `@stage · ${v.name}`, "00-state"),
          node(`@stage_private · ${layout(run)}`, where, privateReceipt(v.name), "03-private")));
      }
      if (peer) {
        const changes = outputs.map(v => {
          const w = peer.writes[v.name];
          const other = w.banks[w.from.findIndex(x => x.slot === v.slot)];
          return v.bank < 0 ? `${v.slot} 均为替换` : `${v.slot} 物理区 ${other} → ${v.bank}`;
        });
        main.append(div("notice info", `同一语义 · ${layout(peer)} → ${layout(run)}　${changes.join("，")}。`));
      }
      refs.append(symbol(meta.impl === "torch.full_attention" ? "native.attention" : "native.delta"),
        symbol("state_ir.Batch._private_values"), symbol("paged.PagedStore._transfer"));
    } else {
      main.append(div("chain",
        node("语义声明", `@${meta.callee}`, meta.impl, "00-model"),
        node("绑定后", `@${bound.callee}`, selected ? "显式选择" : "沿用原声明", "05-bound"),
        node("实现", bound.impl, run.target, selected ? "04-plan" : "05-bound"),
        node("调用证据", returned ? "已返回" : "未知", selected && row?.selected_returns.length ? `${row.selected_returns[0].rows} 行` : evidence, "receipt")));
      if (selected) {
        const cards = div("grid");
        for (const r of [run, peer].filter(Boolean)) {
          const observed = r.rows.filter(x => x.independent_returns && !graph(x));
          const patterns = new Set(observed.map(x => Object.entries(x.independent_returns).sort().map(([k, n]) => `${k} × ${n}`).join("  +  ")));
          const card = div("list", el("strong", "", `${layout(r)} · ${r.binding.impl}`),
            hint(`独立 Python 返回观测 · 覆盖 ${observed.length} / ${r.rows.length || "未知"} 步`));
          for (const p of patterns) card.append(code(`${patterns.size === 1 ? "每个已观测步骤" : "观测组合"} ${p}`));
          if (!patterns.size) card.append(hint("未知"));
          card.append(symbol(origins[r.binding.impl]));
          cards.append(card);
        }
        main.append(cards, hint(`本步独立观测 · ${row?.independent_returns ? JSON.stringify(row.independent_returns) : "未知"}`));
        refs.append(symbol("packed_binding.build"));
      }
    }
    const reads = div("list");
    for (const [number, role, name] of [...meta.reads].sort((a, b) => a[0] - b[0])) {
      reads.append(div("read", `#${number}`, el("span", "", role), el("span", "", name)));
    }
    if (!meta.reads.length) reads.append(hint("无直接函数入参"));
    const details = div("", head("绑定与源码"), code(meta.contract), code(`@${bound.callee} · ${bound.impl}`), refs,
      head("该请求的写入结果"), text(!row ? "未知" : view.seq in row.published ? `发布到长度 ${row.published[view.seq]}` : `未发布，保留长度 ${view.length}`),
      hint("物理区是布局映射。私有组返回不保证发布，归档没有逐地址写入回执。"),
      div("actions", button("查看执行与发布", () => $("events").click()), button("对比 IR", () => $("compare").click())));
    main.append(div("grid", div("", head(`直接读取的字段 · ${meta.reads.length} 个操作数`), reads,
      hint("依据函数参数的 SSA 使用点。字段声明不提供逐次内存访问计数。")), details));
  }

  function events(main) {
    const stack = (list, cls) => div("stack", ...list.map(s => el("code", cls, s)));
    main.append(head("计划声明 · 资源与效果"), stack(Object.entries(run.effects).map(([s, e]) => `${s} · ${e}`), "info"),
      hint(`计划声明 ${run.submit.filter(s => s.startsWith("segment.")).length} 个 Graph 分段。${run.passes}`),
      div("line", symbol("plan.Plan._dispatch"), symbol("lowering_evidence.observation")));
    if (!row) return main.append(hint("执行、提交和独立观测均未知。"));
    const f = row.frame;
    main.append(head(`运行记录 · ${row.host_returns.length} 个宿主返回`), stack(row.host_returns, "good"),
      text(`模型调用 ${row.calls} 次 · Python 站点返回 ${row.model_returns.length} 次 · 私有组返回 ${row.private_returns.length} 次`),
      hint(graph(row) ? "Graph 路径没有重新运行 Python 模型表，逐站点设备调用未知。" : `选择站点 · ${row.selected_returns[0].impl} · ${row.selected_returns[0].rows} 行已返回`));
    const batch = div("grid");
    row.views.forEach((v, i) => {
      const [a, b] = f.segments.slice(i, i + 2), n = Object.keys(run.writes).length;
      const groups = row.private_returns.slice(i * n, i * n + n);
      const published = v.seq in row.published;
      const card = div("list", div("line spread", el("strong", "", `${key(v)} · v${v.version}`),
        pill(published ? "已发布" : "未发布", published ? "good" : "warn")),
        text(`批内区间 [${a}, ${b}) · 读出 [${f.readouts.filter(j => a <= j && j < b).join(", ")}]`),
        text(`私有组返回 ${groups.length} / ${n} · 历史 ${v.length} → ${row.published[v.seq] ?? v.length}`));
      if (groups.length) card.append(el("details", "", el("summary", "", "按顺序查看私有返回"), stack(groups, "good")));
      batch.append(card);
    });
    main.append(batch, div("line", symbol("engine_ir.Engine._finish"), symbol("paged.PagedBatch.finish")));
    if (example && ordinal === 2) main.append(symbol("lowering_demo.exercise"));
    main.append(head(`Graph 运行记录 · 实际提交 ${row.replays} 段`));
    if (run.submit.length) main.append(stack(row.submit_returns, "good"),
      el("details", "", el("summary", "", "查看计划的完整 @submit"), stack(run.submit, "info")));
    main.append(text(graph(row) ? `record ${row.submit_returns.includes("record") ? "已返回" : "未返回"} · wait ${row.waited ? "已返回" : "未返回"} · ${row.quarantined ? "已隔离" : "未标记隔离"}` : "本次使用 eager，Graph 完成事件不适用。"),
      hint("finish 是宿主步骤的返回点。归档没有各次流同步的独立时间戳。"),
      div("line", symbol("cuda_plan.CudaPlan.admit"), symbol("cuda_plan.Launch.segment"), symbol("cuda_plan.Launch.wait")));
    if (row.abort) main.append(div("notice bad", "中止后没有发布。未到正常 wait 时，不能用空发布集合推断设备已经排空。"));
    if (run.profile) main.append(text(`图文交接 · 目标端重新编码 ${run.profile.encodes} 次。首段故障与显式恢复分属两次调用。`), symbol("verify_media_transfer.fail_and_recover"));
    main.append(head("独立采集 · Nsight Systems"));
    const ks = windowKernels();
    if (ks) main.append(div("notice good", `本窗口 ${ks.length} 次 cudaGraphLaunch · ${sum(ks)} 次图内 kernel 活动`),
      stack(ks.map((n, i) => `发射 ${i} · ${n}`), "good"));
    else main.append(hint("本步未知，缺少对应的独立窗口。"));
    if (run.profile) main.append(text(`按采集顺序覆盖 ${run.profile.windows.map(stepID).join("、")}。不同节点数跨窗口去重，不归因到单个模型算子。`), symbol("verify_media_transfer.decode"));
    if (row.model_returns.length) main.append(el("details", "", el("summary", "", "查看全部 Python 返回站点"),
      div("actions", ...row.model_returns.map(s => button(s, () => jump(s, ""))))));
  }

  function compare(main) {
    const before = el("select"), after = el("select"), mode = el("select");
    const choices = [];
    for (const r of [run, ...runs.filter(r => r !== run && ["00-model", "00-state", "00-engine"].every(k => r.stages[k] === run.stages[k]))]) {
      for (const k of Object.keys(r.ir)) choices.push([`${runs.indexOf(r)}/${k}`, `${title(r, runs.indexOf(r))} · ${k}`]);
    }
    const id = (r, k) => `${runs.indexOf(r)}/${k}`;
    options(before, choices, id(run, "00-model"));
    options(after, choices, id(run, "05-bound"));
    options(mode, [["focus", "关联行"], ["changes", "变化行"], ["all", "全文"]], "focus");
    const panes = div("panes");
    function draw() {
      const pair = [before, after].map(s => {
        const [n, k] = s.value.split("/");
        return {r: runs[n], k, lines: runs[n].ir[k].split("\n")};
      });
      panes.replaceChildren(...pair.map(({r, k, lines}, i) => {
        const other = new Map();
        for (const line of pair[1 - i].lines) other.set(line, (other.get(line) || 0) + 1);
        const body = el("pre");
        body.tabIndex = 0;
        body.setAttribute("aria-label", `${i ? "右" : "左"}侧 ${k}`);
        lines.forEach((s, j) => {
          const count = other.get(s) || 0;
          if (count) other.set(s, count - 1);
          if ((mode.value === "changes" && count) || (mode.value === "focus" && !relevant(k, s))) return;
          body.append(el("span", count ? "" : i ? "plus" : "minus", `${count ? " " : i ? "+" : "−"}${j + 1}  ${s}`));
        });
        if (!body.childNodes.length) body.textContent = "无符合条件的行";
        return div("", el("small", "", `${k}.mlir · SHA-256 ${r.stages[k]}`), symbol(locations[k]), body);
      }));
    }
    function preset(name, a, b, left = run, focus = "focus") {
      return button(name, () => {
        before.value = id(left, a);
        after.value = id(run, b);
        mode.value = focus;
        draw();
      });
    }
    const presets = div("actions", preset("模型 → 绑定", "00-model", "05-bound"),
      preset("布局 → Storage", "01-layout", "02-storage", run, "changes"),
      preset("状态 → 私有写入", "00-state", "03-private"),
      preset("Engine → Plan", "00-engine", "04-plan"));
    if (peer) presets.append(preset("跨计划 · 绑定", "05-bound", "05-bound", peer, "changes"),
      preset("跨计划 · 物理区", "03-private", "03-private", peer));
    if (run.submit.length) presets.append(preset("Plan → Graph", "04-plan", "06-graph"));
    main.append(presets, div("grid", el("label", "", "左侧 IR", before), el("label", "", "右侧 IR", after)),
      div("actions", el("label", "", "显示范围", mode)),
      hint("按原文整行及重复次数标记左右独有内容，移动的行不着色。关联行用于定位，非语义等价判定。"), panes);
    before.onchange = after.onchange = mode.onchange = draw;
    draw();
  }

  $("edition").textContent = example ? "离线示例 · RFC 0033" : "离线归档 · lowering@1";
  runs.forEach((r, i) => {
    const b = button(el("strong", "", title(r, i)), () => chooseRun(i));
    b.append(el("small", "", `${r.shape} · ${r.target.slice(6).toUpperCase()} · ${layout(r)} · ${r.rows.length ? r.rows.length + " 步" : "仅计划"}`));
    $("runs").append(b);
  });
  chooseRun(0);
})();
