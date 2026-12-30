"use strict";
const el = id => document.getElementById(id);
const {run, bundled} = JSON.parse(el("data").textContent);
const {images, steps, ir} = run;
const node = (tag, text, cls) => {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (text !== undefined) item.textContent = text;
  return item;
};
const button = (title, click, selected) => {
  const b = node("button", title);
  b.setAttribute("aria-pressed", String(selected));
  b.onclick = click;
  return b;
};
const source = seq => seq === "R" ? "A" : seq;
const title = ["提示", "丢弃 B", "重试 B", "结束 A", "结束 R/B"];
const notes = [
  "A 和 B 各输入 4 个词元。两组独立的视觉记忆各有 577 行，语言历史只增长到 4。R 从 A 的这个提交点分支。",
  "批次换成 B、A。两者都输入 a。B 算出 blue，丢弃后仍停在 4。A 提交到 5，R 保留原来的 4 行。",
  "A、R、B 的语言位置分别为 5、4、4。R 共享 A 的视觉投影，独立写入自己的 KV。B 重新输入 a，提交到 5。",
  "B 和 R 分别选出 square 和 circle。A 选出结束标记，关闭 A 后仍有 R 需要读同一张图。",
  "R 与 B 都提交到 7，下一词为 [SEP]。关闭最后的读者后，旧特征票据失效。"
];
const reasons = {
  swap:"调换 A、B 的图像票据", copy:"按字段复制票据", pixels:"用蓝图续跑 A", cache:"将 B 的检查点交给 A",
  position:"把检查点位置写成 577", past:"把语言历史长度写成 577", stale:"复制已签发的视图", duplicate:"同一批次两次写 B",
  readout:"漏掉一个请求的末行读出", corrupt:"改动一个缓存值", released:"最后一个读者退出后再读"
};
el("origin").textContent = `${bundled ? "随附实测" : "本地记录"}　·　CPU / FP32`;
el("prompt").textContent = run.prompt;
el("delta").textContent = run.last_logit_delta.toFixed(6);
for (const seq of ["A","B"]) {
  el(seq).textContent = steps.filter(s => s.published[seq] && s.checked[seq].computed !== 102)
    .map(s => s.checked[seq].piece).join(" ");
}
for (let n=0; n<12; n++) el("layer").add(new Option(String(n), String(n)));
el("negativeTitle").textContent = `${run.rejections.length} 项真实拒绝对照`;
for (const [key, message] of run.rejections) {
  const row = node("div");
  row.append(node("span",reasons[key]),node("code",message));
  el("negative").append(row);
}
el("versions").textContent = `${run.model} @ ${run.revision.slice(0,12)} · PyTorch ${run.versions.torch} · Transformers ${run.versions.transformers}`;
el("split").textContent = "单列 Transformers 一次输入 7 行与分成 4+1+1+1 的差异。" +
  Object.values(images).map(im => `${im.seq} 末行 logits 最大绝对差 ${im.split.last_logits.toExponential(6)}，语言 KV 有 ${im.split.changed_self_slots} 个槽变化。`).join("");
el("files").textContent = JSON.stringify({revision:run.revision,sha256:run.files,versions:run.versions}, null, 2);
const line = (stage, fragment) => ir[stage].split("\n").find(x => x.includes(fragment)).trim();
const siteLine = name => line("bound", `rsi.site = "${name}"`);
const route = (label, main, sub) => {
  const row = node("div",undefined,"route");
  const info = node("div");
  info.append(node("strong",main),node("small",sub));
  row.append(node("b",label),info);
  el("paths").append(row);
};
let active = 1, request = 0;
function selectRequest(i) {
  request = i;
  Array.from(el("requests").children).forEach((b,j) => b.setAttribute("aria-pressed", String(i===j)));
  const s=steps[active], v=s.views[i], seq=v.seq, c=s.checked[seq], f=s.frame;
  const im=images[source(seq)], n=Number(el("layer").value), k=2*n, start=f.segments[i], end=f.segments[i+1];
  const discard=!s.published[seq];
  el("selection").textContent = `请求 ${seq} · ${seq === "R" ? "来自 A 的分支" : "原请求"}`;
  el("paths").replaceChildren();
  route("语言输入",`位置 ${f.positions.slice(start,end).join(" · ")}`,`Token ID　${f.tokens.slice(start,end).join(" · ")}　/　组内行 [${start}, ${end})`);
  route("视觉记忆",`图片 ${im.seq}　·　577 行只读`, `CLS + 24 × 24　/　批内记忆行 [${577*i}, ${577*(i+1)})`);
  route("跨注意力",`${end-start} 行查询 × 577 行记忆`, `第 ${n} 层　·　12 个头　·　每头 64 维　/　输出 ${c.cross[n].slice(0,12)}`);
  route("语言 KV",`${v.length} → ${c.length} 行`, `24 个槽　·　版本 ${v.version} → ${(s.published[seq]||v).version}　/　切分 ${c.cuts.join(" + ")}`);
  el("verdict").className = discard ? "discard" : "";
  el("verdict").textContent = `本步选出 ${c.piece}（${c.computed}），logit ${c.score.toFixed(4)}。` +
    (discard ? `结果丢弃，原先预测的 a（${c.next}）仍待输入。` : c.next===102 ? "已提交输入，预测结束。" : `已提交输入，下一词为 ${c.piece}。`);
  const hashes = el("hashes");
  hashes.replaceChildren(node("p","SHA-256 · 跨注意力取本步输出，语言 KV 取决定后的可见状态。"));
  for (const [name,value] of [["编码输出",im.encoded],["整组视觉记忆",im.memory],["视觉 K",im.projections[k]],
    ["视觉 V",im.projections[k+1]],["跨注意力输出",c.cross[n]],["语言 K",c.self[k]],["语言 V",c.self[k+1]],["本步 logits",c.logits]]) {
    hashes.append(node("small",name),node("div",value,"mono"));
  }
  el("program").textContent = ["@encode · 仅编码时投影",siteLine(`memory.layers[${n}].project`),
    "@extend · 解包、追加与读取",siteLine("memory.unpack"),siteLine(`decoder.layers[${n}].self_attention`),
    siteLine(`decoder.layers[${n}].cross_attention`),"@stage · 私有暂存",line("state",`%d${n} = `)].join("\n\n");
}
function selectStep(index) {
  active=index;
  Array.from(el("steps").children).forEach((b,j) => b.setAttribute("aria-pressed",String(j===index)));
  const s=steps[index];
  el("explain").textContent = notes[index];
  el("count").textContent = `${s.frame.tokens.length} 行计算 · ${s.frame.readouts.length} 行读出`;
  el("requests").replaceChildren();
  s.views.forEach((view,i) => {
    const seq=view.seq, checked=s.checked[seq], ok=!!s.published[seq];
    const b=button(undefined,()=>selectRequest(i),false);
    const middle=node("span");
    middle.append(node("span",`${checked.piece}　${checked.computed}`,"token"),node("span",`历史 ${view.length} → ${checked.length} 行`,"sub"));
    b.append(node("span",seq,seq==="B"?"request blue":"request"),middle,node("span",ok?"已提交":"已丢弃",ok?"ok":"warn"));
    el("requests").append(b);
  });
  const cross=s.sites.filter(x => x[0].endsWith(".cross_attention")).length;
  el("frame").textContent = `调用 @extend ${s.calls} 次，跨注意力返回 ${cross} 次。各请求暂存 ${s.private[0].length} 组语言 KV。`;
  el("sites").textContent = [s.ops.join(" → "),"",`segments　${s.frame.segments.join(" / ")}`,`past_splits　${s.frame.past_splits.join(" / ")}`,
    "","模型站点 · 首个输入和首个结果",...s.sites.map(([name,a,b])=>`${name}　${a.join("×")} → ${b.join("×")}`),
    "","每张图在请求开始时执行一次 @encode", ...images.A.sites].join("\n");
  selectRequest(index===2 ? 1 : 0);
}
steps.forEach((s,i)=>{
  const b=button(undefined,()=>selectStep(i),false);
  b.append(node("small",`#0${i}`),node("span",title[i]));
  el("steps").append(b);
});
el("layer").onchange=()=>selectRequest(request);
function stage() {
  const key=el("stage").value;
  el("digest").textContent=`${key}.mlir · SHA-256 ${run.digests[key]}`;
  el("source").textContent=ir[key];
  el("source").scrollTo(0,0);
}
el("stage").onchange=stage;
el("open").onclick=()=>{stage();el("full").showModal();};
el("close").onclick=()=>el("full").close();
document.addEventListener("keydown",event=>{
  if (el("full").open || event.target.closest("select,pre,summary") || event.altKey || event.ctrlKey || event.metaKey) return;
  if (!["ArrowRight","ArrowLeft"].includes(event.key)) return;
  event.preventDefault();
  selectStep(Math.max(0,Math.min(steps.length-1,active+(event.key==="ArrowRight"?1:-1))));
  el("steps").children[active].focus();
});
selectStep(active);
