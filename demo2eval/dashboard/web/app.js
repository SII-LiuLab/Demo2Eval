"use strict";

const el = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const url = new URL(location.href), snapshot = window.snapshot;
let zh = url.searchParams.get("lang") === "zh-CN";
let runs = [], active = Number(url.searchParams.get("run") || 0), run, revision, tag;
let tab = 0;
const t = (en, cn) => zh ? cn : en;
const label = key => String(key || "").replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const fmt = (n, unit="", k=3, scale=1) => Number.isFinite(n) ? (n*scale).toFixed(k)+unit : "—";
const outcome = row => ({
  success:t("Passed","成功"), failure:t("Failed","失败"), unverified:t("Unverified","未验证")
})[row.task?.status] || t("Unavailable","无结果");
const role = r => r.seed_evidence ? t("Seed","历史记录") :
  r.number === run.best_round ? t("Adopted","已采用") :
  r.number === run.best_diagnostic_round ? t("Diagnostic","诊断版") :
  r.number === run.score_best_round ? t("Best SSIM","最佳 SSIM") : "";
const link = (n, file) => "/media/"+active+"/"+n+"/"+file.split("/").map(encodeURIComponent).join("/");
function options(id, items, selected=el(id).value) {
  const node = el(id);
  node.replaceChildren(...items.map(([key,text]) => new Option(text,key)));
  node.value = items.some(([key]) => String(key)===String(selected)) ? selected : items[0]?.[0];
  node.hidden = !items.length;
}
function status() {
  const s = runs[active], p = s?.progress;
  el("progress").textContent = !s ? t("Add a run with demo2eval dashboard RUN","用 demo2eval dashboard RUN 添加实验") :
    [run?.episode, label(s.status), label(s.stage || run?.stop), s.tool,
     p?.phase && label(p.phase)+" "+p.step+" · "+p.idle_s+"s "+t("ago","前"),
     run?.plan.engineering && t("Engineering","工程验证"), run?.plan.diagnostic && t("Diagnostic","诊断"),
     Number.isInteger(run?.recording_starts) && t("Recording starts ","录制启动次数 ")+run.recording_starts
    ].filter(Boolean).join("   /   ");
}
function runOptions() {
  const names = new Map();
  for (const r of runs) if (r) names.set(r.task, (names.get(r.task) || 0)+1);
  options("run", runs.flatMap((s,i)=>{
    if (!s) return [];
    const repeated = names.get(s.task)>1;
    return [[i,label(s.task)+(repeated ? " · "+(s.run_label || i+1) : "")]];
  }),active);
}
function render() {
  runOptions();
  status();
  const rows = run?.rounds || [], last = rows.at(-1);
  el("workspace").hidden = el("round").hidden = !last;
  if (!last) {
    for (const v of document.querySelectorAll("video")) v.pause();
    for (const id of ["media","history","outcome","decision"]) el(id).replaceChildren();
    return;
  }
  options("round", [["",t("Latest","最新")+" · #"+last.number],
    ...rows.slice().reverse().map(r=>[r.number,t("Round ","轮次 ")+r.number])]);
  const row = rows.find(r=>String(r.number)===el("round").value) || last;
  el("outcome").textContent = outcome(row);
  el("outcome").className = row.task?.status === "success" ? "pass" : "warn";
  el("decision").textContent = [role(row),row.new_binding && t("Changed predicate binding","判据绑定已变化")].filter(Boolean).join(" · ");
  const cameras = Object.keys(run.cameras);
  options("camera",cameras.map(k=>[k,t("Camera ","相机 ")+label(k)]));
  viewer(row,el("camera").value);
  evidence(row,el("camera").value);
  historyTable(rows,row);
}
function localize() {
  document.documentElement.lang = t("en","zh-CN");
  document.querySelector("[data-zh]").textContent = t("Replay","重放");
  el("language").textContent = t("中文","English");
  el("connection").textContent = snapshot ? t("Snapshot","离线快照")+" · "+snapshot.at : t("Local","本地");
  render();
}
async function load() {
  if (!runs[active]) {
    active = runs.findIndex(Boolean);
    revision = run = undefined;
  }
  const i = active, s = runs[i];
  if (snapshot) run = s;
  else if (!s?.version) run = revision = undefined;
  else if (revision === s.version) {runOptions(); return status();}
  else {
    const response = await fetch("/api/run/"+i);
    if (!response.ok) {
      if (i===active) {
        run = revision = undefined;
        render();
        el("progress").textContent = t("Run record unavailable","记录读取失败");
      }
      return;
    }
    const data = await response.json();
    if (i!==active || runs[i]?.version!==s.version) return;
    run = data;
    revision = s.version;
  }
  render();
}
async function poll() {
  try {
    const res = await fetch("/api/watch",{headers:tag ? {"If-None-Match":tag} : {}});
    if (res.status!==304) {
      if (!res.ok) throw Error(res.status);
      runs = await res.json();
      await load();
      tag = res.headers.get("etag");
    }
    el("connection").textContent = t("Local","本地");
  } catch {
    tag = "";
    el("connection").textContent = t("Disconnected · retrying","连接中断，正在重试");
  }
  setTimeout(poll,document.hidden ? 5000 : 1500);
}
el("language").onclick = () => {
  zh = !zh;
  url.searchParams.set("lang", t("en","zh-CN"));
  if (!snapshot) history.replaceState(null,"",url);
  localize();
};
el("run").onchange = () => {
  active = Number(el("run").value);
  url.searchParams.set("run",active);
  if (!snapshot) history.replaceState(null,"",url);
  run = revision = tag = undefined;
  for (const id of ["round","camera","source"]) el(id).replaceChildren();
  render();
  load().catch(()=>{tag="";});
};
for (const id of ["round","camera","source"]) el(id).onchange = render;
el("tabs").onclick = e => {
  if (e.target.matches("button")) {tab = Number(e.target.value); render(); el("tabs").children[tab].focus();}
};
el("history").onclick = e => {
  if (e.target.matches("button")) {el("round").value = e.target.value; render();}
};
localize();
if (snapshot) {runs = snapshot.runs; load();} else poll();
