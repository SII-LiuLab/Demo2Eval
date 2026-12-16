"use strict";

const el = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const url = new URL(location.href);
const offline = window.snapshot;
const languages = ["zh-CN", "en"];
let lang = url.searchParams.get("lang") || localStorage.getItem("language") || navigator.language;
let en = !lang.startsWith("zh");
let runs = [], active = Number(url.searchParams.get("run") || 0);
let detail, revision, camera, playing = false, tag = "", videoKey = "";
const t = (zh, english) => en ? english : zh;
const words = {
  running:["运行中","Running"], finished:["运行结束","Run finished"], paused:["已暂停","Paused"],
  record_error:["记录读取失败","Record unavailable"], waiting:["等待启动","Waiting"],
  blocked:["等待处理","Blocked"], success:["任务成功","Task passed"], failure:["任务失败","Task failed"],
  unverified:["未通过验证","Unverified"], unavailable:["未测量","Unavailable"], unknown:["未知","Unknown"],
  seed:["准备场景","Preparing scene"], scene_architect:["场景架构师","Scene Architect"], replay:["物理重放","Replay"],
  tools:["执行工具","Tool preparation"], review:["评审","Review"], scoring:["评分","Scoring"],
  checkpoint:["检查点","Checkpoint"], awaiting_proposal:["等待修改","Awaiting proposal"],
  needs_evidence:["需要补充证据","More evidence needed"], first_success_limit:["首五资格已用完","First-five window closed"],
  rate_limit:["服务限速","Provider rate limit"], quota:["额度耗尽","Provider quota exhausted"],
  penetration_within_limit:["穿透深度检查未通过","Penetration check failed"],
  replay_budget:["已用完轮次","Round limit"], diminishing_returns:["收益递减","Diminishing returns"],
  recording_budget:["录制启动预算用完","Recording start limit"], native_success:["原生验收通过","Native acceptance passed"],
  physics_step:["物理步进","Physics"], closing_video:["封装视频","Closing video"],
  writing_evidence:["写入证据","Saving evidence"], replay_saved:["已保存重放","Replay saved"],
  scene_reset:["已复位","Reset"], environment_created:["环境已加载","Environment ready"],
  runtime_configured:["资产已写入","Assets ready"], simulator_started:["仿真器已启动","Simulator started"],
  hang_mugs:["挂杯","Hang mugs"], classify_objects:["物品分类","Sort objects"],
  sweep_blocks:["扫方块","Sweep blocks"], cap_pen:["盖笔帽","Cap pen"],
  stack_bowls:["套碗","Stack bowls"], insert_tubes:["插管","Insert tubes"],
  stand_up_bottles:["立瓶","Stand up bottles"], droid_move_donut:["甜甜圈搬运","Move donut"],
  put_bottles_into_the_bin:["瓶子入桶","Bottles into bin"], put_the_coin_into_the_bin2:["硬币入盒","Coin insertion"],
  press_rotating_clock:["按旋转闹钟","Press clock"], stack_blocks_medium:["积木堆叠","Stack blocks"],
  pick_the_moving_cube:["传送带拾取","Conveyor pickup"], cam_head:["头部","Head"],
  cam_left_wrist:["左腕","Left wrist"], cam_right_wrist:["右腕","Right wrist"],
  top:["俯视","Top"], left:["左腕","Left wrist"], right:["右腕","Right wrist"],
  local_review:["本地评审","Local review"], operator:["本地修改","Local edit"],
  first_native_success:["首次通过","First native pass"], reviewer_preferred_candidate:["采用本轮","Candidate chosen"],
  reviewer_preferred_incumbent:["保留原版","Previous scene retained"], native_checks:["未满足采用条件","Not eligible"],
  insufficient_evidence:["证据不足","Insufficient evidence"], first_measured_visual:["首次测得视觉指标","First measured visual"],
  recording_end:["录制结束，任务未完成","Recording ended before task completion"],
  model_admission_only:["仅物理诊断","Diagnostic only"], completed:["完成","Completed"],
  failed:["失败","Failed"], queued:["排队中","Queued"], rejected_preflight:["预检拒绝","Preflight rejected"]
};
const recoveryZh = {
  native_success:"将已验证的方法迁移到另一条录制。",
  checkpoint:"从已保存的证据和候选继续。",
  recording_budget:"继续处理仍有启动预算的录制。",
  first_success_limit:"单独记录工程验证结果和首五资格。",
  replay_budget:"补充证据，或继续处理另一条录制。",
  needs_evidence:"比较新的观测或继续处理另一项任务。",
  rate_limit:"恢复中断的模型环节，沿用已完成的重放。",
  quota:"保存候选与模型回执。",
  replay:"恢复已保存的原生候选和账本任务。"
};
const ownerZh = {"method engineer":"方法工程师", "replay controller":"重放控制器",
  "scene architect":"场景架构师", "model provider":"模型服务", "refinement controller":"重建控制器"};
const label = k => words[k]?.[Number(en)] || String(k || "").replaceAll("_"," ");
const fmt = (x,d=3,m=1) => Number.isFinite(x) ? (x*m).toFixed(d) : "—";
const current = () => detail?.rounds.find(r=>r.number===+el("round").value) || detail?.rounds.at(-1);
const pick = (k,v) => k===v ? "selected" : "";
const link = (round, file) => "/media/"+active+"/"+round+"/"+file.split("/").map(encodeURIComponent).join("/");
const replace = (id, html) => {
  if (el(id).innerHTML !== html) el(id).innerHTML = html;
};
const buttons = (items, value, key) => items.map(([id,name]) =>
  `<button data-${key}="${esc(id)}" aria-pressed="${id===value}">${esc(name)}</button>`).join("");
function heading() {
  const run = runs[active];
  el("active").hidden = !detail;
  el("empty").hidden = !!detail;
  el("empty").textContent = run ? label(run.status) : t("用 demo2eval dashboard RUN 添加实验","Add a run with demo2eval dashboard RUN");
  const seen = new Set(), repeats = new Set();
  for (const r of runs) if (r) {
    if (seen.has(r.task)) repeats.add(r.task);
    seen.add(r.task);
  }
  replace("tasks", buttons(runs.flatMap((r,i)=>r?[[i,label(r.task)+(repeats.has(r.task)?" · "+(r.run_label||i+1):"")]]:[]),active,"task"));
  if (!run || !detail) return;
  el("task").textContent = label(run.task);
  el("status").textContent = [run.status,run.stage,run.tool,run.job?.state].filter(Boolean).map(label).join(" / ");
  const p = run.progress;
  el("overview").textContent = [detail.episode,
    Number.isInteger(detail.recording_starts) ? t("录制累计启动 ","Recording starts ")+detail.recording_starts+
      (detail.plan?.recording_max_starts ? "/"+detail.plan.recording_max_starts : "") : "",
    t("本次启动 ","Run starts ")+detail.rounds.filter(r=>!r.seed_evidence).length+
      (Number.isInteger(detail.plan?.budget)?"/"+detail.plan.budget:""),
    detail.plan?.engineering ? t("工程验证","Engineering run") : "",
    detail.plan?.agent_model, run.stage ? run.job?.reason : label(detail.stop),
    p && run.stage==="replay" ? label(p.phase)+" "+p.step+" · "+t("上次更新 ","Updated ")+p.idle_s+"s" : ""
  ].filter(Boolean).join("    /    ");
}
function viewer(row) {
  const rows = detail.rounds;
  const cameras = Object.keys(detail.cameras);
  if (!cameras.includes(camera)) camera = cameras[0];
  replace("cameras", buttons(cameras.map(k=>[k,label(k)]),camera,"camera"));
  const byRound = n=>rows.find(x=>x.number===n);
  const sources = [
    ["source",t("真实演示","Recording"),null],
    ["baseline",t("首轮","Seed"),rows[0]],
    ["previous",t("上一轮","Previous"),byRound(row?.number-1)],
    ["best",t("已采用","Adopted"),byRound(detail.best_round)],
    ["score",t("最佳 SSIM","Best SSIM"),byRound(detail.score_best_round)],
    ["diagnostic",t("诊断版","Diagnostic"),byRound(detail.best_diagnostic_round)]
  ].filter(([key,,r])=>key==="source" || (r && r!==row));
  const ref = sources.find(v=>v[0]===el("reference").value) || sources[0];
  replace("reference",sources.map(([key,name])=>`<option value="${key}" ${pick(key,ref[0])}>${name}</option>`).join(""));
  const video = r => r?.artifacts.includes(camera+".mp4") ? link(r.number,camera+".mp4") : "";
  const left = ref[2]?video(ref[2]):detail.cameras[camera]?link("source",camera):"";
  const right = video(row);
  const pair = !offline && left && right;
  const key = JSON.stringify([active,left,right,camera]);
  if (key!==videoKey) {
    videoKey=key;
    el("videos").innerHTML=offline || !right ? "" : [left,right].filter(Boolean).map(src=>
      `<figure><figcaption></figcaption><video controls muted playsinline preload="metadata" src="${esc(src)}"></video></figure>`).join("");
    playing=false;
  }
  const captions = pair?[ref[1],t("当前重放","Current replay")]:[t("当前重放","Current replay")];
  el("videos").querySelectorAll("figcaption").forEach((c,i)=>c.textContent=captions[i]);
  el("play").hidden=!pair;
  el("play").textContent=playing?t("暂停对照","Pause both"):t("同步播放","Play both");
  const pictures = (row?.comparisons||[]).filter(v=>v.camera===camera && (!offline || v.image));
  const image = v => `<img loading="lazy" alt="${t("同帧实仿对照","Matched recording and simulation")}" src="${esc(offline?v.image:link(row.number,v.file))}">`;
  const lead = pictures.find(v=>v.scope==="closeup") || pictures[0];
  const rest = pictures.filter(v=>pair || v!==lead);
  replace("frames",(!pair && lead ? image(lead) : "") + (rest.length ?
    `<details><summary>${t("对齐帧","Matched frames")} (${rest.length})</summary>${rest.map(image).join("")}</details>` : ""));
  const files = ["scene.yaml", "replay.yaml", "replay.npz", "visual.yaml","interaction-colliders.json"];
  if (row?.job) files.push("job-log");
  if (row?.operator_proposal) files.push("operator-proposal.json");
  if (row?.review?.provider==="local") files.push("operator-review.json");
  replace("artifacts",!row || offline ? "" : files.filter(f=>row.artifacts.includes(f)||!["replay.yaml","replay.npz","visual.yaml","interaction-colliders.json"].includes(f))
    .map(f=>`<a target="_blank" rel="noopener" href="${link(row.number,f)}">${f}</a>`).join(""));
}
function cacheUsage(usage) {
  const total = usage.input_tokens;
  const details = usage.input_tokens_details;
  const read = details?.cached_tokens ?? usage.cached_tokens ?? usage.cache_read_tokens ?? usage.cache_read_input_tokens;
  const write = details?.cache_write_tokens ?? usage.cache_write_tokens ?? usage.cache_creation_tokens ?? usage.cache_creation_input_tokens;
  const rate = total > 0 && Number.isFinite(read) && read <= total ? " ("+fmt(read/total,1,100)+"%)" : "";
  return t("读 ","Read ")+fmt(read,0)+" / "+fmt(total,0)+rate+t(" · 写 "," · Write ")+fmt(write,0);
}
function review(row) {
  if (!row) return replace("review", t("等待首轮结果","Waiting for the first replay"));
  const lines = [];
  const add = (key,value)=>{ if (value) lines.push(`<p class="review-line"><small>${key}</small>${esc(value)}</p>`); };
  const verdict = row.task?.status;
  const reason = row.task?.reason;
  const audit = Object.entries(row.physics?.checks||{}).filter(([,ok])=>ok!==true).map(([k])=>label(k));
  add(t("物理审计","Physics audit"),audit.join(", ") || (Object.keys(row.physics?.checks||{}).length?t("通过","Passed"):t("未测量","Unavailable")));
  const {focus:event,hanging,settling,precontact_motion}=row.physics || {};
  const checks = row.physics?.item_checks || row.physics?.seated || row.physics?.placement?.contained;
  if (checks) add(t("物体判据","Object predicates"), Object.entries(checks).map(([name,ok])=>
    name+" · "+(ok?t("通过","Passed"):t("未通过","Failed"))).join(" / "));
  for (const [name, m] of Object.entries(precontact_motion || {})) {
    add(m.first_robot_s == null ? t("未记录到机械臂接触","No recorded robot contact") : t("机械臂接触前","Before robot contact"),
        [name,fmt(m.max_mm,2)+" mm",fmt(m.peak_s,3)+" s"].join(" · "));
    if (m.load_path?.length) add(t("此前的接触顺序","Earlier contacts"),
        m.load_path.map(([source,time,target])=>source+" → "+target+" ("+fmt(time,3)+" s)").join(" · "));
  }
  if (hanging) add(t("挂架承重","Rack support"), (hanging.supported || []).join(", ") || "—");
  if (settling) {
    const gaps = [[settling.home,t("待归位","Away from home")],[settling.released,t("待松爪","Gripper closed")],[settling.still,t("仍在运动","Still moving")]];
    add(t("连续稳定时间","Stable interval"), [fmt(settling.dwell_s,3)+" / "+fmt(settling.required_s,3)+" s",...gaps.filter(([ok])=>!ok).map(([,name])=>name)].join(" · "));
  }
  if (event) add(event.settling?t("末段检查","Final interval"):t("接触疑点","Contact check"),[event.arm,event.subject||t("空抓","Empty grasp"),
      fmt(event.start_s,2)+"–"+fmt(event.end_s,2)+" s"].join(" · "));
  add(t("判定依据","Outcome"),label(reason));
  add(t("场景变化","Scene change"),row.change);
  if (row.new_task_binding) add(t("评分几何","Scoring geometry"),
    t("独立版本 ","Separate version ") + (row.task_binding || "").slice(0,8));
  for (const tool of row.tools) {
    const text=esc(tool.id)+" · "+esc(label(tool.status));
    lines.push(offline?text:`<a href="${link(row.number,"tool/"+tool.id)}">${text}</a>`);
  }
  for (const m of row.measurements || []) add(t("评审测量","Review measurement"),
    [m.tool,label(m.status),m.reason].filter(Boolean).join(" · "));
  const r = row.review || {};
  const forward = row.next_review?.status==="completed" ? row.next_review : r;
  add(t("主要问题","Finding"),r.assessment || (r.status!=="local_review" && r.reason));
  add(t("证据","Evidence"),r.evidence);
  add(t("下一步","Next experiment"),forward.experiment?.change || forward.priority || forward.plan?.goal);
  add(t("假设","Hypothesis"),forward.plan?.hypothesis);
  add(t("备选解释","Alternative"),forward.plan?.alternative);
  add(t("验证","Check"),forward.experiment?.prediction || forward.plan?.check);
  add(t("回退","Fallback"),forward.experiment?.veto || forward.plan?.if_rejected);
  add(t("最近阻塞","Latest blocker"),row===detail.rounds.at(-1) ? detail.stop_detail : "");
  if (row===detail.rounds.at(-1) && detail.recovery) {
    const {owner,next_action,remaining_replays,gpu_remaining_s} = detail.recovery;
    if (owner) add(t("接手角色","Next owner"),en ? owner : (ownerZh[owner] || owner));
    add(t("后续动作","Next action"),en ? next_action : (recoveryZh[detail.stop] || "从回执恢复未完成的环节。"));
    const replays=remaining_replays===null?t("无固定上限","Uncapped"):fmt(remaining_replays,0);
    add(t("本次剩余重放和 GPU 时间","Remaining replays and GPU time"),replays+" · "+fmt(gpu_remaining_s/3600,2)+" h");
  }
  const timings = r.calls?.map(c=>[c.provider?.model, c.provider?.effort, c.provider?.failure,
    t("首个输出 ","First output ")+fmt(c.provider?.first_output_s,1)+" s",
    t("总计 ","Total ")+fmt(c.elapsed_s,1)+" s"].filter(Boolean).join(" · "));
  add(t("模型用时","Model time"),timings?.join(" / "));
  const reviews = [...(r.calls || []), ...(row.next_review?.calls || [])].filter(c=>!c.role || c.role==="reviewer").map(c=>c.provider?.usage).filter(Boolean);
  for (const [title,usage] of [[t("评审缓存 · token","Reviewer cache · tokens"),reviews],
                               [t("场景架构师缓存 · token","Scene Architect cache · tokens"),row.architect_usage || []]]) {
    if (usage.length) add(title,usage.map(cacheUsage).join(" | "));
  }
  add(t("采用决定","Decision"),label(row.selection));
  replace("review",`<b class="${verdict==="success"?"pass":"fail"}">${esc(label(verdict))}</b>`+lines.join(""));
}
function historyTable(row) {
  const cols=[t("轮次","Round"),t("任务","Task"),"SSIM","PSNR (dB)","LPIPS", t("时序残差","Temporal"),
    t("关节误差 (rad)","Joint error (rad)"),t("穿透 (mm)","Penetration (mm)"),t("回放 (s)","Replay (s)")];
  const rows=[...detail.rounds].reverse().map(r=>{
    const v=r.visual.metrics||{}, p=r.physics.metrics||{};
    const cells=[label(r.task?.status),fmt(v.ssim_mean,4),fmt(v.psnr_db_mean,2),fmt(v.lpips_mean),
      fmt(v.temporal_error_mean,4),fmt(p.joint_rmse_max_rad,5),fmt(p.penetration_max_m,3,1000),
      fmt(r.native_elapsed_s,1)];
    const chosen=r.seed_evidence?t("历史证据","Recorded evidence"):r.number===detail.best_round?t("已采用","Adopted"):r.number===detail.best_diagnostic_round?t("诊断版","Diagnostic"):"";
    const start=Number.isInteger(r.recording_start)?t(" · 累计 "," · Start ")+r.recording_start:"";
    return `<tr class="${row===r?"chosen":""}"><td><button data-round="${r.number}">#${r.number} ${chosen}${start}</button></td>`+
      cells.map(c=>`<td>${esc(c)}</td>`).join("")+"</tr>";
  });
  replace("history",rows.length ? "<table><thead><tr>"+cols.map(c=>"<th>"+c+"</th>").join("")+
    "</tr></thead><tbody>"+rows.join("")+"</tbody></table>" : "—");
  el("metrics").textContent=Object.entries(row?.visual?.views||{}).map(([k,v])=>
    label(k)+" SSIM "+fmt(v.ssim_mean,4)).join("   /   ");
}
function render() {
  heading();
  if (!detail) return;
  const selected = +el("round").value;
  const options = [`<option value="0">${t("最新一轮","Latest round")}</option>`,
    ...[...detail.rounds].reverse().map(r=>`<option value="${r.number}">#${r.number}</option>`)];
  replace("round",options.join(""));
  el("round").value=String(detail.rounds.some(r=>r.number===selected)?selected:0);
  const row=current();
  viewer(row);
  review(row);
  historyTable(row);
}
function localize() {
  document.documentElement.lang=languages[Number(en)];
  document.querySelectorAll("[data-zh]").forEach(e=>e.textContent=t(e.dataset.zh,e.dataset.en));
  el("language").textContent=t("English","中文");
  for(const [id,zh,english] of [["tasks","实验","Runs"],["cameras","相机","Cameras"],
    ["round","轮次","Round"],["reference","对照","Reference"]])
    el(id).setAttribute("aria-label",t(zh,english));
  el("connection").textContent=offline?t("离线快照 ","Snapshot ")+offline.at:t("本机连接","Local");
  render();
}
el("language").onclick=()=>{
  en=!en;
  localStorage.setItem("language",languages[Number(en)]);
  url.searchParams.set("lang",languages[Number(en)]);
  if (!offline) history.replaceState(null,"",url);
  localize();
};
el("round").onchange=el("reference").onchange=render;
el("play").onclick=async()=>{
  const videos=Array.from(el("videos").querySelectorAll("video"));
  playing=!playing;
  if (!playing) videos.forEach(v=>v.pause());
  else {
    const start=videos.some(v=>v.ended)?0:Math.max(...videos.map(v=>v.currentTime));
    try {await Promise.all(videos.map(v=>{v.currentTime=start;return v.play();}));}
    catch {playing=false;videos.forEach(v=>v.pause());}
  }
  viewer(current());
};
document.addEventListener("click",event=>{
  const data=event.target.dataset;
  if (data.task!==undefined) {
    active=Number(data.task);
    detail=revision=camera=undefined;
    el("round").value="0";
    el("reference").value="source";
    url.searchParams.set("run",active);
    if(!offline) history.replaceState(null,"",url);
    openRun().catch(()=>{revision=undefined;});
  } else if (data.camera) {camera=data.camera;render();}
  else if (data.round) {el("round").value=data.round;render();}
});
async function openRun() {
  if (!runs[active]) active=runs.findIndex(Boolean);
  const index=active, summary=runs[index];
  if (offline) detail=summary;
  else if (!summary?.version) detail=revision=undefined;
  else if (revision!==summary.version) {
    const result=await fetch("/api/run/"+index,{cache:"no-store"});
    if (!result.ok) throw Error(result.status);
    const doc=await result.json();
    if(index!==active || summary.version!==runs[index]?.version) return;
    detail=doc;
    revision=summary.version;
  }
  render();
}
let delay=1000;
async function poll() {
  try {
    const response=await fetch("/api/watch",{cache:"no-store",headers:tag?{"If-None-Match":tag}:{}});
    if(response.status!==304) {
      if(!response.ok) throw Error(response.status);
      runs=await response.json();
      await openRun();
      tag=response.headers.get("etag");
    } else if (!detail && runs[active]?.version) await openRun();
    delay=document.hidden?5000:1000;
    el("connection").textContent=t("本机连接","Local");
  } catch {
    tag="";
    el("connection").textContent=t("连接中断，正在重试","Disconnected, retrying");
    delay=Math.min(10000,delay*2);
  }
  setTimeout(poll,delay);
}
localize();
if (offline) {runs=offline.runs;openRun();} else poll();
