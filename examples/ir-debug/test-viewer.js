// Browser test for the generated example. Never embedded by the generator.
(() => {
  const one = css => document.querySelector(css);
  const all = css => [...document.querySelectorAll(css)];
  const click = css => one(css).click();
  const select = (css, value) => {
    const e = one(css);
    e.value = value;
    e.dispatchEvent(new Event(e.type === "search" ? "input" : "change"));
  };
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  const visible = (css, s) => check(one(css).innerText.includes(s), `missing ${s} in ${css}`);
  const fits = () => check(document.documentElement.scrollWidth <= innerWidth, `overflow at ${innerWidth}`);
  const {runs, example} = JSON.parse(one("#data").textContent);
  check(example && runs.length === 4, "open the bundled example");
  const receipts = [];
  let sites = 0, requests = 0;
  for (const [i, run] of runs.entries()) {
    click(`#runs button:nth-child(${i+1})`);
    check(all("#steps button").length === run.rows.length, "step count");
    check(all("#site option").length === Object.keys(run.sites).length, "site count");
    for (const s of Object.keys(run.sites)) {
      select("#site", s);
      visible(".title", s);
      check(all(".read").length === run.sites[s].reads.length, "read count");
      sites++;
    }
    click("#jumpK");
    visible(".chain", `物理区 ${run.writes.layer3.banks[0]}`);
    click(".chain button:nth-child(2)");
    visible("#detail", "返回 #7");
    visible("#detail", "layer3.k");
    click("#close");
    click(".chain button:nth-child(4)");
    visible("#detail", "rsi.results = array<i64: 7, 8>");
    click("#close");
    click("#content .link");
    visible("#detail", "def mix(");
    click("#close");
    click("#jumpM");
    if (i < 2) {
      visible("#content", "torch.mlp × 24");
      visible("#content", "torch.mlp × 23");
      visible("#content", "torch.mlp.up_first@1 × 1");
      click("#compare");
      click("#content button:nth-child(5)");
      visible(".panes", "torch.mlp.up_first@1");
      check(all(".panes .minus").length && all(".panes .plus").length, "missing changes");
      fits();
    }
    click("#compare");
    click("#content .actions button:nth-child(2)");
    visible(".panes", "@offset");
    visible(".panes", "arith.divui");
    select("#content .actions select", "all");
    fits();
    click("#events");
    for (const [j, r] of run.rows.entries()) {
      click(`[data-step="${j}"]`);
      const window = run.profile?.kernels[run.profile.windows.indexOf(j)];
      const values = all(".metrics dd").map(e => e.innerText);
      check(values[3] === `${r.frame.positions.length} / ${r.frame.readouts.length}`, "frame counts");
      check(values[4] === `${r.replays} / ${window?.length ?? "未知"}`, "launch coverage");
      visible("#content", `Python 站点返回 ${r.model_returns.length} 次`);
      visible("#content", `私有组返回 ${r.private_returns.length} 次`);
      visible("#content", window ? `本窗口 ${window.length} 次 cudaGraphLaunch` : "本步未知");
      if (r.abort) visible("#summary", "中止 · 未发布");
      if (r.guard && r.guard !== "graph") visible("#summary", r.guard);
      for (const [k, v] of r.views.entries()) {
        if (r.views.length > 1) all("#summary button")[k].click();
        visible("#summary", `${v.length} → ${r.published[v.seq] ?? v.length}`);
        if (r.frame.axes) visible("#summary", r.frame.axes[0].join(" / "));
        requests++;
      }
      fits();
      receipts.push([i, j, ...values.slice(3)]);
    }
  }
  click("#runs button:nth-child(3)");
  select("#request", "B · epoch 1");
  check(all("#steps button").length === 1, "request filter");
  visible("#summary", "0 → 0");
  visible("#summary", "丢弃");
  select("#layer", "3");
  check(all("#site option").length === 4, "layer filter");
  select("#query", "bad</script>");
  visible("#content", "没有匹配");
  select("#query", "layer3.k");
  check(all("#site option").length === 1, "slot filter");
  click("#runs button:first-child");
  return {sites, requests, receipts, width: innerWidth};
})();
