"use strict";

const mm = x => fmt(x," mm",3,1000);
const seconds = x => fmt(x," s");
const line = (key,value) => `<div class="metric"><span>${esc(key)}</span><b>${esc(value)}</b></div>`;
const note = (key,value) => value ? `<h3>${esc(key)}</h3><p>${esc(value)}</p>` : "";
const heading = text => `<h3>${text}</h3>`;
function table(columns, rows) {
  return `<table><thead><tr>${columns.map(c=>"<th>"+esc(c)+"</th>").join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}
const cells = values => values.map(x=>"<td>"+esc(x)+"</td>").join("");

function physics(p) {
  const m = p.metrics || {}, checks = Object.entries(p.checks || {});
  const flags = checks.filter(([,v])=>v!==true).map(([k,v])=>label(k)+(v==null?" ?":" ×"));
  const objects = Object.entries(p.objects);
  const items = Object.entries(p.item_checks || p.placement_checks || p.seated || {});
  return line(t("Checks passed","物理检查通过"), checks.length ? (checks.length-flags.length)+" / "+checks.length : "—")
    + (flags.length ? `<p class="warn">${esc(flags.join(" · "))}</p>` : "")
    + line(t("Peak penetration","最大穿透"),mm(m.penetration_max_m))
    + line(t("Max joint RMSE","关节最大 RMSE"),fmt(m.joint_rmse_max_rad," rad",5))
    + line(t("Gripper RMSE · normalized","夹爪 RMSE · 归一化"),fmt(m.gripper_rmse_max_normalized,"",5))
    + line(t("Simulated time","仿真时长"),seconds(p.duration_s))
    + (p.settling ? line(t("Stable / required","稳定 / 要求"),seconds(p.settling.dwell_s)+" / "+seconds(p.settling.required_s)) : "")
    + (objects.length ? heading(t("Object motion · mm","物体运动 · mm")) +
        table([t("Object","物体"),t("Peak lift","最大抬升"),t("Net shift","净位移")],
          objects.map(([name,o])=>"<tr>"+cells([name,fmt(o.lift_mm,"",2),fmt(o.displacement_mm,"",2)])+"</tr>")) : "")
    + items.map(([name,ok])=>line(label(name),ok==null?"—":ok?"✓":"×")).join("");
}

function contacts(p) {
  let text = "";
  for (const [name,m] of Object.entries(p.precontact)) {
    text += line(name+" · "+(m.first_robot_s==null ? t("No robot contact","无机械臂接触") : t("Before contact","接触前")),fmt(m.max_mm," mm",2));
  }
  for (const c of p.contacts) {
    text += heading(esc([c.arm,c.subject].filter(Boolean).join(" / ")))
      + line(t("Interval","交互区间"),seconds(c.start_s)+" – "+seconds(c.end_s))
      + line(t("Both fingers loaded","双指受力"),seconds(c.all_fingers_s));
    if (c.drift_mm!=null || c.drift_deg!=null)
      text += line(t("In-hand drift","夹持漂移"),fmt(c.drift_mm," mm",2)+" · "+fmt(c.drift_deg,"°",2));
  }
  if (p.peaks.length) text += heading(t("Contact peaks","接触峰值")) + p.peaks.map(c=>
    line(c.subject+" / "+c.other,fmt(c.normal_force_max_N," N",2)+" · "+mm(c.penetration_max_m))).join("");
  return text || t("No contact measurements","无接触测量");
}
function cameraMetrics(row,camera) {
  const m = row.visual.views[camera];
  if (!m) return t("No measured frames","无测量帧");
  return line(t("Scored / source frames","评分帧 / 原片帧"),(m.frames ?? "—")+" / "+(m.source_frames ?? "—"))
    + line(t("Max clock offset","最大时钟偏差"),fmt(m.clock_error_max_s," ms",2,1000))
    + line("SSIM ↑",fmt(m.ssim_mean)) + line("PSNR ↑",fmt(m.psnr_db_mean," dB",2))
    + line("LPIPS ↓",fmt(m.lpips_mean)) + line(t("Temporal residual ↓","时序残差 ↓"),fmt(m.temporal_error_mean,"",4))
    + Object.entries(m.regions || {}).map(([name,r])=>line(name+" · IoU / "+t("edge","边界"),
      fmt(r.iou?.mean)+" / "+fmt(r.boundary_mean_px?.mean," px",2))).join("")
    + `<p>${t("— Unmeasured","— 未测量")}</p>`;
}
function cache(name, usage) {
  let total = 0, hits = 0;
  for (const u of usage) {
    const n = u.input_tokens;
    const read = u.input_tokens_details?.cached_tokens ?? u.cached_tokens ?? u.cache_read_tokens ?? u.cache_read_input_tokens;
    if (n>0 && read>=0 && read<=n && Number.isFinite(read)) {total+=n; hits+=read;}
  }
  return total ? line(name,hits+" / "+total+" · "+fmt(hits/total,"%",1,100)) : "";
}
function review(row) {
  const r = row.review, last = row===run.rounds.at(-1);
  const tokens = cache(t("Reviewer","评审"),row.reviewer_usage) + cache(t("Scene Architect","场景架构师"),row.architect_usage);
  let text = line(t("Decision","采用决定"),label(row.selection) || "—")
    + note(t("Outcome","任务判据"),label(row.task?.reason))
    + note(t("Change","场景变化"),row.change)
    + note(t("Finding","评审意见"),r.assessment || r.evidence || r.reason)
    + note(t("Next","下一步"),row.next || (last && run.next_action))
    + note(t("Stop detail","停止原因"),last && run.stop_detail)
    + (tokens ? heading(t("Cached / input tokens","缓存命中 / 输入 token"))+tokens : "");
  if (snapshot) return text;
  const files = row.artifacts.filter(f=>!f.endsWith(".mp4")).concat(row.tools.map(id=>"tool/"+id));
  return text + `<details><summary>${t("Artifacts","运行产物")}</summary>`+files.map(f=>
    `<a target="_blank" rel="noopener" href="${esc(link(row.number,f))}">${esc(f)}</a>`).join("")+"</details>";
}
function evidence(row,camera) {
  const tabs = [t("Physics","物理"),t("Contacts","接触"),t("Camera","相机"),t("Review","评审")];
  el("tabs").innerHTML = tabs.map((text,i)=>`<button value="${i}" aria-pressed="${i===tab}">${text}</button>`).join("");
  el("evidence").innerHTML = [()=>physics(row.physics),()=>contacts(row.physics),()=>cameraMetrics(row,camera),()=>review(row)][tab]();
}
function historyTable(rows,current) {
  const columns = [t("Round","轮次"),t("Start","启动序号"),t("Task","任务"),t("Penetration","穿透"),
    t("Joint RMSE","关节 RMSE"),"SSIM",t("Replay","重放耗时"),t("Scoring","评分耗时")];
  el("history").innerHTML = table(columns,rows.slice().reverse().map(r=>{
    const p = r.physics.metrics || {};
    return `<tr aria-current="${r===current}"><td><button value="${r.number}">#${r.number} ${role(r)}</button></td>`+
      cells([r.recording_start ?? "—",outcome(r),mm(p.penetration_max_m),fmt(p.joint_rmse_max_rad," rad",5),
        fmt(r.visual.metrics.ssim_mean),fmt(r.native_elapsed_s," s",1),fmt(r.scoring_elapsed_s," s",1)])+"</tr>";
  }));
}
