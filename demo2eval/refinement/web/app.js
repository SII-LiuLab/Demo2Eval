"use strict";

const byId = id => document.getElementById(id);
const labels = {
  running: "运行中", finished: "已结束", blocked: "等待修复", waiting: "等待启动", paused: "已到检查点",
  record_error: "记录读取失败",
  success: "任务成功", failure: "任务失败", unverified: "待验证", unavailable: "未知",
  owner: "准备候选", seed: "准备初始场景", replay: "原生重放", scoring: "计算指标", review: "专家评审",
  tools: "运行本地场景工具",
  replay_budget: "已用完重放预算", diminishing_returns: "近期提升已到边际", checkpoint: "等待续跑",
  awaiting_proposal: "等待本地修改或工具", local_review: "等待本地复核",
  meaningful: "仍有可验证的改进", marginal: "预期收益有限", unknown: "提升空间未知",
  first_native_success: "采用首次原生成功版本", first_measured_visual: "采用首个完成视觉测量的成功版本",
  reviewer_preferred_candidate: "评审采用本轮", reviewer_preferred_incumbent: "评审保留上一采用版",
  insufficient_evidence: "配对证据不足", native_checks: "原生任务或物理审计未通过",
  matched: "达到参考完成度", below_reference: "仍有差距",
};
const taskNames = {
  press_rotating_clock: "旋转时钟按压", stack_blocks_medium: "积木堆叠",
  pick_the_moving_cube: "抓取传送带方块", put_bottles_into_the_bin: "瓶子入桶",
  put_the_coin_into_the_bin: "硬币入箱", droid_move_donut: "DROID 甜甜圈放置",
};
const cameraNames = {left: "左腕", right: "右腕", top: "顶部"};
const phases = {
  simulator_started: "已启动 Isaac",
  runtime_configured: "场景资产已写入",
  environment_created: "环境已加载",
  scene_reset: "初始状态已就绪",
  physics_step: "推进物理与录制",
  closing_video: "封装视频",
  writing_evidence: "写入轨迹和审计",
  replay_saved: "原生结果已保存",
};
const metrics = [
  ["visual", "ssim_mean", "SSIM 均值", 1, 4, 1],
  ["visual", "psnr_db_mean", "PSNR (dB)", 1, 2, 1],
  ["visual", "lpips_mean", "LPIPS 距离", 1, 4, -1],
  ["visual", "temporal_error_mean", "时间变化残差", 1, 5, -1],
  ["physics", "joint_rmse_max_rad", "最大关节 RMSE (rad)", 1, 5, -1],
  ["physics", "gripper_rmse_max_normalized", "夹爪开合 RMSE", 1, 5, -1],
  ["physics", "penetration_max_m", "最大观测接触穿透 (mm)", 1000, 3, -1],
];
let runs = [];
const linkedRun = new URLSearchParams(window.location.search).get("run");
let selectedTask = linkedRun === null ? null : Number(linkedRun);
let selectedRound = 0;
let camera;
let reference = "source";
let videoKey = "";
let lastPayload = "";

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}
function known(value) { return typeof value === "number" && Number.isFinite(value); }
function number(value, digits = 4, multiplier = 1) {
  return known(value) ? (value * multiplier).toFixed(digits) : "未知";
}
function roundName(row) { return row ? `第 ${row.number} 轮` : "—"; }
function name(run) { return taskNames[run.task] || run.task.replaceAll("_", " "); }
function pill(value) {
  const tone = {success: "ok", failure: "failed", unverified: "unknown", unavailable: "unknown"}[value] || "";
  return `<span class="pill ${tone}">${esc(labels[value] || value)}</span>`;
}
function media(round, filename) {
  return `/media/${selectedTask}/${round}/${filename.split("/").map(encodeURIComponent).join("/")}`;
}
function toggleButtons(element, entries, selected, action) {
  element.innerHTML = entries.map(([key, label, hint]) =>
    `<button type="button" data-${action}="${esc(key)}" aria-pressed="${key === selected}">${esc(label)}`
      + (hint ? `<span class="task-detail">${esc(hint)}</span>` : "") + "</button>"
  ).join("");
}
function overview(run, rows, best) {
  if (!run.plan) {
    byId("overview").innerHTML = `<h2>${esc(name(run))}</h2>
      <p>${esc(labels[run.status] || run.status)}</p>
      ${run.error ? `<p class="overview-note">${esc(run.error)}</p>` : ""}`;
    return;
  }
  const first = rows.find(r => r.task?.status === "success");
  const pending = run.pending;
  const threshold = run.plan.early_stop;
  const detailsOpen = byId("overview").querySelector("details")?.open;
  const stop = run.stop;
  let note = stop
    ? [labels[stop.reason] || "等待修复", stop.detail].filter(Boolean).join(" · ")
    : pending ? `第 ${pending.number} 轮 · ${labels[pending.stage]}` : "准备下一轮";
  if (!stop && pending?.stage === "replay") {
    if (pending.job_status?.state === "queued") {
      note += pending.job_status.reason ? ` · ${pending.job_status.reason}` : " · 等待 GPU";
    } else if (pending.progress) {
      const {phase, step, idle_s} = pending.progress;
      note += ` · ${phases[phase] || phase} · 步号 ${step}`;
      if (idle_s >= 8) note += ` · ${idle_s} 秒未推进`;
    } else if (pending.progress_error) {
      note += ` · 进度读取失败 · ${pending.progress_error}`;
    } else {
      note += " · 准备资产或启动 Isaac";
    }
  }
  if (pending?.tool_active) note += ` · ${pending.tool_active}`;
  byId("overview").innerHTML = `
    <div class="overview-grid">
      <div><h2>${esc(name(run))}</h2><p class="episode">${esc(run.episode)}</p>
        ${run.plan.source_start ? `<a class="episode" href="${media("source", "start-proof")}" target="_blank" rel="noopener">原始演示建场凭证</a>` : ""}</div>
      <div><small>已评估 / 预算</small><strong>${rows.length} / ${esc(run.plan.budget)}</strong>
        <progress aria-label="已评估轮次" max="${esc(run.plan.budget)}" value="${rows.length}"></progress></div>
      <div><small>首次成功</small><strong>${roundName(first)}</strong></div>
      <div><small>${run.plan.selection ? "采用版本" : "历史最佳"}</small>
        <button class="text-button" type="button" data-round="${best?.number || 0}" ${best ? "" : "disabled"}>
          <strong>${roundName(best)}</strong>
        </button></div>
    </div>
    <p class="overview-note">${esc(note)} · 臂 ${esc(run.plan.replay_source)} · 夹爪 ${esc(run.plan.gripper_source)}</p>
    ${pending?.change ? `<p class="overview-note">${esc(pending.change)}</p>` : ""}
    ${pending?.tool_attempts?.length ? `<div class="artifacts">${toolLinks(pending)}</div>` : ""}
    <details ${detailsOpen ? "open" : ""}><summary>停止标准</summary>
      <p>最多 ${esc(run.plan.budget)} 次完整重放。${threshold
        ? `连续 ${esc(threshold.patience)} 轮成功且未提升历史最佳，最终评审判断收益有限时提前结束。
           最小显著变化为 SSIM ${esc(threshold.min_ssim)}、关节 RMSE ${esc(threshold.min_joint_rmse_rad)} rad、
           穿透 ${number(threshold.min_penetration_m, 2, 1000)} mm。`
        : "本次关闭早停。"}</p>
    </details>`;
}

function video(label, url) {
  return `<figure class="reel"><figcaption>${esc(label)}</figcaption>`
    + (url ? `<video aria-label="${esc(label)}" src="${esc(url)}" controls muted playsinline preload="metadata"></video>`
      : '<div class="video-empty">视频尚不可用</div>') + "</figure>";
}
function viewer(run, rows, row, baseline, previous, best, scoreBest) {
  const cameras = Object.keys(run.cameras || {});
  if (!cameras.includes(camera)) camera = cameras.includes("top") ? "top" : cameras[0];
  toggleButtons(byId("cameras"), cameras.map(id => [id, cameraNames[id] || id]), camera, "camera");

  byId("round").innerHTML = '<option value="0">最新一轮</option>'
    + rows.slice().reverse().map(r => `<option value="${r.number}">${roundName(r)}${r === best ? " · 采用" : ""}</option>`).join("");
  byId("round").value = String(selectedRound);
  const refs = {
    source: ["源演示", null],
    baseline: ["初始版本", baseline],
    previous: ["上一轮", previous],
    best: [run.plan?.selection ? "采用版本" : "历史最佳", best],
    score: ["SSIM 最高", scoreBest === best ? null : scoreBest],
  };
  if (reference !== "source" && (!refs[reference][1] || refs[reference][1] === row)) reference = "source";
  byId("reference").innerHTML = Object.entries(refs).filter(([key, [, r]]) => key === "source" || r && r !== row)
    .map(([key, [label]]) => `<option value="${key}">${label}</option>`).join("");
  byId("reference").value = reference;
  const footage = r => r?.artifacts?.[`${camera}.mp4`] ? media(r.number, `${camera}.mp4`) : null;
  const [leftLabel, leftRow] = refs[reference];
  const left = leftRow ? footage(leftRow)
    : run.cameras?.[camera]?.video ? media("source", camera) : null;
  const right = footage(row);
  const key = JSON.stringify([selectedTask, left, right, camera, row?.number]);
  if (key !== videoKey) {
    byId("videos").innerHTML = video(leftRow ? `${leftLabel} · ${roundName(leftRow)}` : leftLabel, left)
      + video(row ? `本轮 · ${roundName(row)}` : "本轮重放", right);
    byId("play").hidden = !left || !right;
    byId("play").textContent = "同步播放";
    videoKey = key;
  }
  const sheets = Array.isArray(row?.comparisons)
    ? row.comparisons.filter(v => v?.camera === camera && typeof v?.file === "string") : [];
  const frameKey = JSON.stringify([selectedTask, row?.number, camera, sheets.map(v => v.file)]);
  if (byId("frames").dataset.key !== frameKey) {
    byId("frames").dataset.key = frameKey;
    byId("frames").innerHTML = sheets.length ? `<details><summary>查看对齐帧</summary>${sheets.map(v =>
      `<img alt="同一视角与源帧编号的源演示和重放对照" loading="lazy" src="${media(row.number, v.file)}">`
    ).join("")}</details>` : "";
  }
  const artifacts = [["scene.yaml", "场景"], ["job-log", "作业日志"], ["replay.yaml", "原生报告"],
    ["operator-proposal.json", "本地修改"], ["operator-review.json", "本地复核"],
    ["replay.npz", "轨迹"], ["visual.yaml", "视觉评分"], ["interaction-colliders.json", "碰撞记录"]];
  const available = {"scene.yaml": true, "job-log": row?.job,
    "operator-proposal.json": row?.operator_proposal,
    "operator-review.json": row?.review?.provider === "local", ...row?.artifacts};
  byId("artifacts").innerHTML = row ? artifacts.filter(([file]) => available[file])
    .map(([file, label]) => `<a href="${media(row.number, file)}" target="_blank" rel="noopener">${label}</a>`).join("")
    + toolLinks(row) : "";
}

function toolLinks(row) {
  return (Array.isArray(row.tool_attempts) ? row.tool_attempts : []).filter(a => a?.id).map(attempt => {
    const label = {
      completed: "已执行", failed: "失败", rejected: "未匹配",
      rejected_preflight: "重放前检查未通过",
    }[attempt.status] || attempt.status;
    const tool = `tool/${attempt.id}`;
    const evidence = attempt.evidence || {};
    return `<a title="${esc(attempt.reason || "")}" href="${media(row.number, tool)}"
      target="_blank" rel="noopener">${esc(attempt.id)} · ${esc(label)}</a>`
      + (evidence.metric_audit ? `<a href="${media(row.number, tool + "/audit")}"
        target="_blank" rel="noopener">相机诊断</a>` : "")
      + (evidence.surface_preview?.image ? `<a href="${media(row.number, tool + "/preview")}"
        target="_blank" rel="noopener">表面预览</a>` : "");
  }).join("");
}

function review(row) {
  const finding = row?.review;
  if (finding?.status !== "completed") {
    byId("review").innerHTML = `<p class="empty">${esc(finding?.reason || "重放与评分完成后显示评审。")}</p>`;
    return;
  }
  const plan = finding.plan;
  byId("review").innerHTML = `<dl>
    <dt>${roundName(row)} · 主要问题</dt><dd>${esc(finding.assessment)}</dd>
    <dt>判断依据</dt><dd>${esc(finding.evidence)}</dd>
    <dt>下一轮优先项</dt><dd class="priority">${esc(finding.priority)}</dd>
    ${plan ? `<dt>重建目标</dt><dd>${esc(plan.goal)}</dd>
    <dt>主要假设</dt><dd>${esc(plan.hypothesis)}</dd>
    <dt>备选解释</dt><dd>${esc(plan.alternative)}</dd>
    <dt>准备与改动</dt><dd><ol>${(Array.isArray(plan.steps) ? plan.steps : []).filter(Boolean).map(step => `<li>${esc(step.change)}${step.tool_id ? ` · ${esc(step.tool_id)}` : ""}</li>`).join("")}</ol></dd>
    <dt>如何检验</dt><dd>${esc(plan.check)}</dd>
    <dt>未达到预期</dt><dd>${esc(plan.if_rejected)}</dd>` : ""}
    <dt>提升判断</dt><dd>${esc(labels[finding.remaining_gain])}</dd>
    ${finding.reference_finish ? `<dt>参考图完成度</dt><dd>${esc(labels[finding.reference_finish])}
      ${finding.reference_gap ? ` · ${esc(finding.reference_gap)}` : ""}</dd>` : ""}
    ${row.selection ? `<dt>采用决定</dt><dd>${esc(labels[row.selection])}${row.paired_round ? ` · 对照第 ${esc(row.paired_round)} 轮` : ""}</dd>` : ""}
  </dl>`;
}

function scoresTable(row, baseline, previous, best) {
  if (!row) {
    byId("metrics").innerHTML = '<p class="empty">首轮重放完成后显示评分。</p>';
    return;
  }
  const refs = [baseline, previous, best];
  function cell(value, current, digits, scale, direction, ref) {
    if (!ref) return "<td>—</td>";
    let delta = "";
    if (ref !== row && known(value) && known(current)) {
      const change = current - value;
      if (Math.abs(change * scale) >= 0.5 * 10 ** -digits) {
        const tone = change * direction > 0 ? "better" : "worse";
        delta = `<small class="delta-${tone}">本轮 ${change > 0 ? "+" : "−"}${number(Math.abs(change), digits, scale)}</small>`;
      }
    }
    return `<td class="metric">${number(value, digits, scale)}${delta}</td>`;
  }
  const data = metrics.filter(([group, field]) => field !== "lpips_mean" ||
    [row, ...refs].some(r => known(r?.[group]?.metrics?.[field]))).map(([group, field, label, scale, digits, direction]) => {
    const current = row[group]?.metrics?.[field];
    return `<tr><td>${label}</td>${cell(current, current, digits, scale, direction, row)}
      ${refs.map(ref => cell(ref?.[group]?.metrics?.[field], current, digits, scale, direction, ref)).join("")}</tr>`;
  }).join("");
  const view = Object.entries(row.visual?.views || {}).map(([id, values]) =>
    `${esc(cameraNames[id] || id)} ${number(values?.ssim_mean)} (${esc(values?.frames)} 帧)`).join("　");
  const edgeNames = {
    top_table_back: "顶部桌后沿", top_table_left: "顶部桌左沿",
    top_table_right: "顶部桌右沿", top_plate_back: "顶部安装板后沿",
    left_table_back: "左腕桌沿", right_table_back: "右腕桌沿",
  };
  const outlines = Object.entries(row.fixture_boundary_evidence?.observations || {})
    .filter(([, e]) => e)
    .map(([id, e]) => `<tr><td>${esc(edgeNames[id] || id)}（帧 ${esc(e.frame)}）</td>
      ${[row, ...refs].map(ref => cell(ref?.fixture_boundary_evidence?.observations?.[id]?.median_px,
        e.median_px, 1, 1, -1, ref)).join("")}</tr>`).join("");
  const placed = row.physics?.predicate?.placement;
  const settling = placed
    ? `严格静止诊断 ${placed.strict_settling ? "通过" : "未达阈值"}` : "";
  byId("metrics").innerHTML = `<table>
    <thead><tr><th scope="col">指标</th><th scope="col">本轮 · ${roundName(row)}</th>
      <th scope="col">初始 · ${roundName(baseline)}</th><th scope="col">上轮 · ${roundName(previous)}</th>
      <th scope="col">最佳 · ${roundName(best)}</th></tr></thead>
    <tbody><tr><td>任务结果</td>${[row, ...refs].map(ref => `<td>${ref ? pill(ref.task?.status || "unavailable") : "—"}</td>`).join("")}</tr>
    ${data}
    ${outlines ? `<tr><th colspan="5" scope="rowgroup">可见边界误差中位数（px）</th></tr>${outlines}` : ""}
    </tbody></table>
    ${[row.visual?.reason, row.physics?.reason, settling, view,
       row.fixture_boundary_evidence?.reason].filter(Boolean)
      .map(detail => `<p class="metric-note">${esc(detail)}</p>`).join("")}`;
}

function history(rows, row, best, scoreBest) {
  byId("history").innerHTML = rows.length ? `<table>
    <thead><tr><th scope="col">轮次</th><th scope="col">本轮改动</th>
      <th scope="col">任务结果</th><th scope="col">SSIM</th><th scope="col">关节 RMSE (rad)</th>
      <th scope="col">穿透 (mm)</th></tr></thead>
    <tbody>${rows.slice().reverse().map(run => `<tr class="${run === row ? "selected" : ""}">
      <td class="roundno"><button data-round="${run.number}" type="button">${run.number}</button>
        ${run === best ? '<span class="pill ok">采用</span>' : ""}
        ${run === scoreBest ? '<span class="pill">SSIM 最高</span>' : ""}</td>
      <td>${esc(run.change)}${run.parent ? `<small>基于第 ${esc(run.parent)} 轮</small>` : ""}</td>
      <td>${pill(run.task?.status || "unavailable")} ${run.task?.status === "success" ? "" : `<small>${esc(run.task?.reason)}</small>`}</td>
      <td>${number(run.visual?.metrics?.ssim_mean)}</td>
      <td>${number(run.physics?.metrics?.joint_rmse_max_rad, 5)}</td>
      <td>${number(run.physics?.metrics?.penetration_max_m, 3, 1000)}</td></tr>`).join("")}</tbody></table>`
    : '<p class="empty">等待第 1 轮重放。</p>';
}

function render() {
  const tabs = runs.flatMap((r, i) =>
    r ? [[i, name(r), [r.run_label, labels[r.status]].filter(Boolean).join(" · ")]] : []);
  byId("empty-runs").hidden = tabs.length > 0;
  byId("run-content").hidden = tabs.length === 0;
  if (!tabs.length) {
    byId("tasks").replaceChildren();
    delete byId("tasks").dataset.key;
    return;
  }
  if (!runs[selectedTask]) {
    selectedTask = tabs.at(-1)[0];
    selectedRound = 0;
    camera = undefined;
    reference = "source";
  }
  const run = runs[selectedTask];
  const rows = [...(run.rounds || []), ...(run.pending?.task ? [run.pending] : [])];
  const best = rows.find(r => r.number === run.best_round);
  const scoreBest = rows.find(r => r.number === run.score_best_round);
  const baseline = rows.find(r => r.visual?.status === "measured" || r.physics?.status === "measured")
    || rows[0];
  const row = rows.find(r => r.number === selectedRound) || rows.at(-1);
  const previous = rows.find(r => r.number === row?.number - 1);
  const tabKey = JSON.stringify([tabs, selectedTask]);
  if (byId("tasks").dataset.key !== tabKey) {
    toggleButtons(byId("tasks"), tabs, selectedTask, "task");
    byId("tasks").dataset.key = tabKey;
  }
  overview(run, rows, best);
  viewer(run, rows, row, baseline, previous, best, scoreBest);
  review(row);
  scoresTable(row, baseline, previous, best);
  history(rows, row, best, scoreBest);
}
document.addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  const {task, round, camera: nextCamera} = button.dataset;
  if (task !== undefined) {
    selectedTask = Number(task);
    const url = new URL(window.location.href);
    url.searchParams.set("run", task);
    window.history.replaceState(null, "", url);
    selectedRound = 0;
    camera = undefined;
    reference = "source";
  } else if (round !== undefined) selectedRound = Number(round);
  else if (nextCamera !== undefined) camera = nextCamera;
  else return;
  render();
});
byId("round").addEventListener("change", event => { selectedRound = Number(event.target.value); render(); });
byId("reference").addEventListener("change", event => { reference = event.target.value; render(); });
byId("play").addEventListener("click", async event => {
  const videos = Array.from(byId("videos").querySelectorAll("video"));
  const button = event.currentTarget;
  if (videos.some(video => !video.paused)) {
    videos.forEach(video => video.pause());
    button.textContent = "同步播放";
    return;
  }
  const start = Math.max(...videos.map(video => video.currentTime));
  try {
    await Promise.all(videos.map(video => {
      video.currentTime = video.ended || start >= video.duration ? 0 : start;
      return video.play();
    }));
    button.textContent = "暂停对照";
  } catch {
    videos.forEach(video => video.pause());
    button.textContent = "同步播放";
  }
});
async function poll() {
  try {
    const response = await fetch("/api/runs", {cache: "no-store"});
    if (!response.ok) throw new Error(response.status);
    const payload = await response.text();
    if (payload !== lastPayload) {
      runs = JSON.parse(payload);
      render();
      lastPayload = payload;
    }
    const live = runs.some(run => run?.status === "running");
    byId("connection").dataset.state = live ? "live" : "ready";
    byId("connection").textContent = live ? "重放进行中" : "本地工作台";
  } catch {
    byId("connection").dataset.state = "offline";
    byId("connection").textContent = "读取中断，正在重试";
  }
  setTimeout(poll, 3000);
}
poll();
