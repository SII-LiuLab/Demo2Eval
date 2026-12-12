import { conditions, taskRates } from "./data/benchmarks.js";
import { clamp, renderFigure, watchProgress, watchWidth } from "./shared.js?v=7";

const style = new URL("./benchmarks.css?v=7", import.meta.url);
const policies = Object.keys(taskRates);
const results = Object.fromEntries(policies.map(policy => [policy,
  taskRates[policy].map(([task, sync, async]) => ({
    task, sync, async, delta: Number((async - sync).toFixed(2)),
  })),
]));
const models = [["pi", "π0.5"], ["wam", "OpenWAM"], ["mean", "Policy average"]];
const ordinary = conditions[0];

function signed(value, decimals) {
  const number = decimals === undefined ? String(Math.abs(value)) : Math.abs(value).toFixed(decimals);
  return `${value > 0 ? "+" : value < 0 ? "−" : ""}${number}`;
}

function radios(name, legend, choices) {
  const buttons = choices.map(([value, label], i) => `<label>
    <input type="radio" name="${name}" value="${value}" ${i === 0 ? "checked" : ""}><span>${label}</span></label>`).join("");
  return `<fieldset class="mode-picker ${name}-picker"><legend class="sr-only">${legend}</legend>${buttons}</fieldset>`;
}

function taskTables() {
  return `<details><summary>All 30 task-level comparisons</summary><div class="task-tables">${policies.map(policy => {
    const rows = results[policy].map(row => `<tr><th scope="row">${row.task}</th><td>${row.sync.toFixed(2)}</td>
      <td>${row.async.toFixed(2)}</td><td>${signed(row.delta, 2)}</td></tr>`).join("");
    return `<table><caption>${policy}</caption><thead><tr><th scope="col">Task</th><th scope="col">Sync (%)</th>
      <th scope="col">Async (%)</th><th scope="col">Δ (pp)</th></tr></thead><tbody>${rows}</tbody></table>`;
  }).join("")}</div></details>`;
}

function conditionTable() {
  return `<details><summary>All four experimental conditions</summary>
    <table class="condition-table"><caption>Mean absolute deviation from synchronous success rate (pp)</caption>
      <thead><tr><th scope="col">Condition</th>${models.map(([, label]) => `<th scope="col">${label}</th>`).join("")}</tr></thead>
      <tbody>${conditions.map(condition => `<tr><th scope="row">${condition.name}</th>
        ${models.map(([key]) => `<td>${condition[key].toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></details>`;
}

function drawTaskPlot(svg, width, ordered) {
  const left = 33;
  const right = width - 11;
  const height = width < 430 ? 223 : 260;
  const top = 18;
  const bottom = height - 30;
  const stride = (right - left) / ordered.length;
  const x = index => left + (index + 0.5) * stride;
  const y = delta => top + (35 - delta) * (bottom - top) / 70;
  const radius = width < 370 ? 3.3 : 4.3;
  svg.setAttribute("height", height);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = `<title>Change in task success under asynchronous evaluation</title>
    <desc>Each stem is a measured task. Positive values indicate higher asynchronous success. Use the arrow keys on a task or the task menu to inspect its rates.</desc>
    ${[-30, 0, 30].map(tick => `<path class="${tick === 0 ? "zero-line" : "grid"}" d="M${left},${y(tick)}H${right}"/>
      <text class="axis-tick" x="${left - 7}" y="${y(tick) + 4}" text-anchor="end">${signed(tick)}</text>`).join("")}
    ${ordered.map((row, i) => `<g class="task-point ${row.delta < 0 ? "negative" : "positive"}" data-task="${i}" role="button"
        aria-label="${row.task}. Synchronous ${row.sync}%, asynchronous ${row.async}%, change ${signed(row.delta)} percentage points.">
        <title>${row.task} · ${signed(row.delta)} pp</title>
        <rect class="hit-area" x="${x(i) - stride / 2}" y="${top}" width="${stride}" height="${bottom - top}"/>
        <path class="stem-background" d="M${x(i)},${y(0)}V${y(row.delta)}"/>
        <path class="delta-stem" pathLength="1" stroke-dasharray="1" d="M${x(i)},${y(0)}V${y(row.delta)}"/>
        <circle class="task-cap" cx="${x(i)}" cy="${y(row.delta)}" r="${radius}"/>
        <circle class="task-ring" cx="${x(i)}" cy="${y(row.delta)}" r="${radius + 3.5}"/>
      </g>`).join("")}
    <text class="task-annotation" aria-hidden="true"></text>
    <text class="axis-tick" x="${(left + right) / 2}" y="${height - 4}" text-anchor="middle">Tasks ordered by change in success rate</text>`;
  return { left, right, top, bottom, x, y };
}

function interventionControl(key, label, description) {
  return `<label class="intervention"><input id="${key}" type="checkbox" role="switch" checked>
    <span class="switch-track" aria-hidden="true"></span><span><strong>${label}</strong><small>${description}</small></span></label>`;
}

export class TimingBench extends HTMLElement {
  connectedCallback() {
    const root = renderFigure(this, `<link rel="stylesheet" href="${style}"><figure class="benchmark">
      <figcaption class="figure-head"><h3>Timing sensitivity on RoboDojo</h3>
        ${radios("view", "Timing experiment", [["tasks", "Task shifts"], ["ablation", "Ablations"]])}
      </figcaption>
      <div data-panel="tasks">
        <div class="bench-spread">
          <div class="bench-reading task-reading">
            ${radios("policy", "Policy", policies.map(policy => [policy, policy]))}
            <label for="task">Inspect a task</label><select id="task"></select>
            <p class="reading-name">Change in success rate</p>
            <p class="hero-value"><strong data-delta></strong><span>pp</span></p>
            <dl class="rate-pair"><div><dt>Sync</dt><dd data-sync></dd></div><div><dt>Async</dt><dd data-async></dd></div></dl>
          </div>
          <div class="delta-column"><p class="scale-title">Asynchronous minus synchronous success rate (pp)</p>
            <div class="task-drawing"><svg role="group" aria-label="Task-wise success-rate changes"></svg></div>
          </div>
        </div>
        ${taskTables()}
      </div>
      <div data-panel="ablation" hidden>
        <div class="bench-spread">
          <fieldset class="interventions"><legend>Change how the simulation runs</legend>
            ${interventionControl("align", "Align observations", "Read the camera and the robot position at the same time.")}
            ${interventionControl("pause", "Pause on wait", "Pause the scene and scoring when the arm runs out of moves.")}
          </fieldset>
          <div class="ablation-column"><p class="scale-title">Mean absolute gap from synchronous evaluation (pp)</p>
            <div class="ablation-rows">${models.map(([key, label]) => `
              <div class="ablation-row" data-model="${key}"><span>${key === "mean" ? '<span class="long-model">Policy average</span><span class="short-model" aria-label="Policy average">Mean</span>' : label}</span><span class="ablation-rail" aria-hidden="true">
                <i class="gap-link"></i><i class="base-mark"></i><i class="active-mark"></i></span><strong></strong></div>`).join("")}
              <div class="ablation-row" aria-hidden="true"><span></span><div class="ruler"><span>0</span><span>4</span><span>8</span></div><span></span></div>
            </div>
            <div class="packet-key"><span><i class="open-dot"></i>Ordinary async</span><span><i class="closed-dot"></i>Selected condition</span></div>
            <p class="ablation-reading" aria-live="polite"></p>
          </div>
        </div>
        ${conditionTable()}
      </div>
    </figure>`);
    const drawing = root.querySelector(".task-drawing");
    const svg = drawing.querySelector("svg");
    const chooseTask = root.querySelector("#task");
    let policy = policies[0];
    let ordered = [];
    let task = "Build tower";
    let width = 0;
    let axes;
    let progress = 1;
    let manual = false;

    function reveal(amount) {
      progress = amount;
      const points = svg.querySelectorAll(".task-point");
      points.forEach((point, i) => {
        const portion = clamp((amount - (i / points.length) * 0.36) / 0.64);
        point.querySelector(".delta-stem").style.strokeDashoffset = 1 - portion;
        point.querySelector(".task-cap").style.opacity = 0.32 + 0.68 * portion;
      });
    }
    function selectTask(name) {
      task = name;
      chooseTask.value = name;
      const index = ordered.findIndex(row => row.task === name);
      const row = ordered[index];
      root.querySelector("[data-delta]").textContent = signed(row.delta);
      root.querySelector("[data-sync]").textContent = `${row.sync}%`;
      root.querySelector("[data-async]").textContent = `${row.async}%`;
      if (!axes) return;
      svg.querySelectorAll(".task-point").forEach((point, i) => {
        const active = i === index;
        point.classList.toggle("selected", active);
        point.setAttribute("tabindex", active ? "0" : "-1");
        point.setAttribute("aria-pressed", String(active));
      });
      const label = svg.querySelector(".task-annotation");
      label.textContent = name;
      const labelWidth = label.getComputedTextLength();
      label.setAttribute("x", clamp(axes.x(index) - labelWidth / 2, axes.left, axes.right - labelWidth));
      label.setAttribute("y", clamp(axes.y(row.delta) + (row.delta < 0 ? 20 : -13), 12, axes.bottom + 12));
    }
    function draw() {
      if (!width) return;
      axes = drawTaskPlot(svg, width, ordered);
      selectTask(task);
      reveal(progress);
    }
    function selectPolicy(value) {
      policy = value;
      const rows = results[policy];
      ordered = [...rows].sort((a, b) => a.delta - b.delta || a.task.localeCompare(b.task));
      const options = [...rows].sort((a, b) => a.task.localeCompare(b.task)).map(row => new Option(row.task, row.task));
      chooseTask.replaceChildren(...options);
      if (!rows.some(row => row.task === task)) task = rows[0].task;
      draw();
    }
    function settle() {
      manual = true;
      if (progress !== 1) reveal(1);
    }
    function pick(event) {
      const point = event.target.closest("[data-task]");
      if (!point) return;
      settle();
      selectTask(ordered[Number(point.dataset.task)].task);
    }
    function updateCondition() {
      const align = root.querySelector("#align").checked;
      const pause = root.querySelector("#pause").checked;
      const condition = conditions.find(item => item.align === align && item.pause === pause);
      for (const [key] of models) {
        const row = root.querySelector(`[data-model="${key}"]`);
        row.style.setProperty("--base", `${ordinary[key] / 8 * 100}%`);
        row.style.setProperty("--active", `${condition[key] / 8 * 100}%`);
        row.querySelector("strong").textContent = condition[key].toFixed(2);
      }
      const note = root.querySelector(".ablation-reading");
      if (align && pause) {
        const reduction = ((ordinary.mean - condition.mean) / ordinary.mean * 100).toFixed(1);
        note.innerHTML = `<strong>${reduction}%</strong><span>smaller average gap across both policies, from ${ordinary.mean.toFixed(2)} to ${condition.mean.toFixed(2)} pp.</span>`;
      } else {
        const phrase = align || pause ? `compared with ${ordinary.mean.toFixed(2)} pp with the original timing.` : "with the original timing.";
        note.innerHTML = `<strong>${condition.mean.toFixed(2)} pp</strong><span>average gap across both policies ${phrase}</span>`;
      }
    }
    root.querySelector(".view-picker").addEventListener("change", event => {
      for (const panel of root.querySelectorAll("[data-panel]")) panel.hidden = panel.dataset.panel !== event.target.value;
      if (event.target.value === "tasks") draw();
    });
    root.querySelector(".policy-picker").addEventListener("change", event => {
      settle();
      selectPolicy(event.target.value);
    });
    chooseTask.addEventListener("change", () => { settle(); selectTask(chooseTask.value); });
    svg.addEventListener("click", pick);
    svg.addEventListener("keydown", event => {
      const current = event.target.closest("[data-task]");
      if (!current) return;
      const offsets = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
      if (event.key in offsets) {
        event.preventDefault();
        settle();
        const next = (Number(current.dataset.task) + offsets[event.key] + ordered.length) % ordered.length;
        selectTask(ordered[next].task);
        svg.querySelector(`[data-task="${next}"]`).focus();
      } else if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        pick(event);
      }
    });
    root.querySelector(".interventions").addEventListener("change", updateCondition);
    selectPolicy(policy);
    updateCondition();
    this.stopResize = watchWidth(drawing, value => { width = value; draw(); });
    this.stopScroll = watchProgress(drawing, amount => { if (!manual) reveal(amount); });
  }

  disconnectedCallback() {
    this.stopResize?.();
    this.stopScroll?.();
  }
}
