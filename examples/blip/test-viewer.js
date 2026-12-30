// Evaluate on the generated page. No dependencies or remote requests.
(() => {
  const get = id => document.getElementById(id);
  const report = JSON.parse(get("data").textContent).run;
  const check = (value, why) => {if (!value) throw Error(why);};
  const visible = (id, text) => check(get(id).textContent.includes(text),`${id} missing ${text}`);
  let views=0, layers=0;
  document.querySelectorAll("details").forEach(d=>{d.open=true;});
  report.steps.forEach((row,index)=>{
    get("steps").children[index].click();
    check(get("requests").children.length===row.views.length,"request count");
    row.views.forEach((v,i)=>{
      get("requests").children[i].click();
      const c=row.checked[v.seq], image=report.images[v.seq==="R"?"A":v.seq];
      visible("selection",`请求 ${v.seq}`);
      visible("paths",`${v.length} → ${c.length} 行`);
      visible("paths",`[${577*i}, ${577*(i+1)})`);
      visible("verdict",`${c.piece}（${c.computed}）`);
      check(get("verdict").classList.contains("discard")===(row.published[v.seq]===null),"commit");
      visible("hashes",c.logits);
      visible("hashes",image.memory);
      for (let n=0;n<12;n++) {
        get("layer").value=n;
        get("layer").dispatchEvent(new Event("change"));
        visible("program",`memory.layers[${n}].project`);
        visible("program",`decoder.layers[${n}].cross_attention`);
        visible("program",`%d${n} = `);
        visible("hashes",c.cross[n]);
        for (let j=2*n;j<=2*n+1;j++) {
          visible("hashes",image.projections[j]);
          visible("hashes",c.self[j]);
        }
        layers++;
      }
      check(document.documentElement.scrollWidth<=innerWidth,"horizontal overflow");
      views++;
    });
  });
  document.querySelectorAll("details").forEach(d=>{d.open=false;});
  get("open").click();
  for (const [name,program] of Object.entries(report.ir)) {
    get("stage").value=name;
    get("stage").dispatchEvent(new Event("change"));
    check(get("source").textContent===program,"changed IR");
    visible("digest",report.digests[name]);
  }
  get("close").click();
  get("steps").children[1].click();
  get("layer").value=0;
  get("layer").dispatchEvent(new Event("change"));
  scrollTo(0,0);
  return {width:innerWidth,views,layers,rejections:get("negative").children.length};
})()
