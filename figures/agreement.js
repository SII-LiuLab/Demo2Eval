import { modePicker, renderFigure } from "./shared.js?v=7";

const css = new URL("./agreement.css?v=7", import.meta.url);
const ticks = [0, 25, 50, 75, 100];
const rate = count => (100 * count / 30).toFixed(1) + "%";

// Use the integer trial counts, not the rounded labels in the fallback table.
function summarize(samples, mode) {
  const mean = key => samples.reduce((sum, row) => sum + row[key], 0) / samples.length;
  const x = mean("real"), y = mean(mode);
  let xx = 0, yy = 0, xy = 0, gap = 0;
  for (const row of samples) {
    const a = row.real - x, b = row[mode] - y;
    xx += a * a;
    yy += b * b;
    xy += a * b;
    gap += Math.abs(row.real - row[mode]);
  }
  return {
    correlation: (xy / Math.sqrt(xx * yy)).toFixed(3),
    gap: (gap * 100 / (30 * samples.length)).toFixed(1),
  };
}

export class AgreementFigure extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) {
      this.observer?.observe(this.shadowRoot.querySelector(".plot"));
      return;
    }
    const rows = Array.from(this.querySelectorAll("tbody tr"), tr => {
      const [task, policy] = Array.from(tr.cells, cell => cell.textContent);
      const [real, sync, async] = Array.from(tr.querySelectorAll("[data-count]"), cell => Number(cell.dataset.count));
      return { task, policy, real, sync, async };
    }).sort((a, b) => a.real - b.real || a.async - b.async);
    const stats = { sync: summarize(rows, "sync"), async: summarize(rows, "async") };
    const root = renderFigure(this, `<link rel="stylesheet" href="${css}">
      <figure class="correlation" aria-label="Simulation compared with real trials">
        <header>
          <div class="scope"><span class="ticks" aria-hidden="true"></span>5 tasks</div>
          ${modePicker("Simulation mode for the agreement plot")}
        </header>
        <div class="layout">
          <div class="chart">
            <div class="plot" role="group" aria-label="Success rates by task and policy">
              <span class="axis y">Simulated success (%)</span>
              <span class="axis x">Real-robot success (%)</span>
              ${ticks.map(n => `<i class="gridline h" style="bottom:${n}%"><span>${n}</span></i>
                <i class="gridline v" style="left:${n}%"><span>${n}</span></i>`).join("")}
              <svg class="diagonal" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                <path d="M0 100L100 0" fill="none" stroke="currentColor" stroke-dasharray="4 6" vector-effect="non-scaling-stroke"/>
              </svg>
              <div class="trace" aria-hidden="true"></div>
              ${rows.map((row, i) => `<button type="button" style="--delay:${125+i*103}ms;left:${row.real / .3}%;bottom:${row.async / .3}%"
                class="datum ${row.policy === "XR1" ? "xr" : "pi"}"><span><b></b></span></button>`).join("")}
            </div>
            <div class="key" aria-hidden="true"><span class="pi"><b></b>π0.5</span><span class="xr"><b></b>XR1</span><span><i></i>Equal success</span></div>
          </div>
          <figcaption>
            <div class="metric" aria-live="polite">
              <p>Correlation with real trials</p>
              <div class="value"><strong></strong><span class="other"></span></div>
              <div class="gap">Mean gap <b></b></div>
            </div>
            <div class="reading">
              <h3><b></b><span></span><small></small></h3>
              <div class="pair actual"><span>Real</span><i></i><output></output></div>
              <div class="pair prediction"><span></span><i></i><output></output></div>
            </div>
          </figcaption>
        </div>
      </figure>`);
    const find = selector => root.querySelector(selector);
    const figure = find("figure");
    const buttons = [...root.querySelectorAll(".datum")];
    let mode = "async", current = rows.findIndex(row => row.task === "Conveyor pickup" && row.policy !== "XR1");

    function select(index) {
      current = index;
      const row = rows[current];
      buttons.forEach((button, i) => {
        button.setAttribute("aria-pressed", String(i === index));
        button.tabIndex = i === index ? 0 : -1;
      });
      const reading = find(".reading");
      reading.className = "reading " + (row.policy === "XR1" ? "xr" : "pi");
      find("h3 span").textContent = row.task;
      find("h3 small").textContent = row.policy;
      find(".prediction span").textContent = mode === "async" ? "Async" : "Sync";
      for (const [selector, value] of [[".actual", row.real], [".prediction", row[mode]]]) {
        find(selector).style.setProperty("--amount", value / 30);
        find(selector + " output").textContent = rate(value);
      }
      const trace = find(".trace");
      trace.style.width = row.real / .3 + "%";
      trace.style.height = row[mode] / .3 + "%";
    }
    function refresh() {
      mode = find("input:checked").value;
      const other = mode === "async" ? "sync" : "async";
      find("strong").textContent = stats[mode].correlation;
      find(".other").textContent = "vs. " + stats[other].correlation + " " + other;
      find(".gap b").textContent = stats[mode].gap + " pts";
      buttons.forEach((button, i) => {
        const row = rows[i];
        button.style.bottom = row[mode] / .3 + "%";
        button.setAttribute("aria-label", `${row.task}, ${row.policy}, real ${rate(row.real)}, ${mode} ${rate(row[mode])}`);
      });
      select(current);
    }
    // Neighbouring targets overlap on phones. Choose the closest visible
    // centre, including when the selected mode is still transitioning.
    function nearest(event) {
      let min = Infinity, index = current;
      buttons.forEach((button, i) => {
        const rect = button.getBoundingClientRect();
        const distance = Math.hypot(rect.left + rect.width / 2 - event.clientX, rect.top + rect.height / 2 - event.clientY);
        if (distance < min) { min = distance; index = i; }
      });
      if (current !== index) select(index);
    }
    buttons.forEach((button, i) => {
      button.addEventListener("pointermove", event => { if (event.pointerType === "mouse") nearest(event); });
      button.addEventListener("focus", () => select(i));
      button.addEventListener("click", event => event.detail ? nearest(event) : select(i));
      button.addEventListener("keydown", event => {
        const direction = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
        if (!direction) return;
        event.preventDefault();
        buttons[(i + direction + rows.length) % rows.length].focus({ preventScroll: true });
      });
    });
    root.addEventListener("change", refresh);
    const showBottles = () => select(rows.findIndex(row => row.task === "Bottle placement" && row.policy !== "XR1"));
    if (this.dataset.task === "bottles") showBottles();
    this.addEventListener("inspect-bottles", showBottles);
    refresh();

    if (!window.IntersectionObserver) return figure.classList.add("visible");
    this.observer = new IntersectionObserver(([entry]) => {
      if (entry.intersectionRatio >= .21) figure.classList.add("visible");
      else if (!entry.isIntersecting) figure.classList.remove("visible");
    }, {threshold: [0, .21]});
    this.observer.observe(find(".plot"));
  }
  disconnectedCallback() { this.observer?.disconnect(); }
}
