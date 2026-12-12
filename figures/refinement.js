import { clamp, watchWidth } from "./shared.js?v=7";

const csv = new URL("./data/refinement.csv", import.meta.url);
const cohorts = [["YAM", "yam"], ["DROID-10", "droid"]];

// The CSV preserves the mapping between native attempts and displayed rounds.
// DROID-10's first displayed point is native attempt 5, with a nonzero gain.
async function readSeries() {
  const response = await fetch(csv);
  if (!response.ok) throw new Error("The figure data could not be loaded.");
  const [header, ...rows] = (await response.text()).trim().split(/\r?\n/);
  const columns = header.split(",");
  const records = rows.map((row) => {
    const values = row.split(",");
    return {
      cohort: values[columns.indexOf("cohort")],
      native: Number(values[columns.indexOf("native_replay_attempt")]),
      round: Number(values[columns.indexOf("displayed_replay_round")]),
      gain: Number(values[columns.indexOf("mean_delta_psnr_db")]),
    };
  });
  return cohorts.map(([name, key]) => ({
    key,
    points: records.filter((row) => row.cohort === name).sort((a, b) => a.round - b.round),
  }));
}

// Shares one cursor between both cohorts. The unselected portion of each
// line stays visible, so an earlier round can be compared with the final one.
export async function installHistory(host) {
  const series = await readSeries();
  host.innerHTML = `<div class="feature">
      <p class="measure">Image fidelity gain</p>
      <p class="number">Round <strong>30</strong></p>
      <div class="gains">${cohorts.map(([name, key]) =>
        `<div class="${key}"><i></i>${name}<b></b></div>`).reverse().join("")}</div>
    </div>
    <div class="curve">
      <div class="chart-top"><span>PSNR gain (dB)</span><span>Drag to compare</span></div>
      <div class="sweep">
        <svg aria-hidden="true"></svg>
        <input aria-label="Replay round" type="range" min="1" max="30" value="30">
      </div>
    </div>`;
  const svg = host.querySelector("svg"), input = host.querySelector("input");
  let select;
  const stop = watchWidth(host.querySelector(".sweep"), width => {
    const end = width - 12, start = 26, bottom = width < 450 ? 178 : 221;
    const x = n => start + (end - start) * ((n - 1) / 29);
    const y = gain => bottom - (bottom - 12) * gain / 9;
    const path = ({points}) => points.map((p, i) => (i ? "L" : "M") + x(p.round) + " " + y(p.gain)).join(" ");
    svg.setAttribute("viewBox", `0 0 ${width} ${bottom + 31}`);
    svg.innerHTML = `<defs>
      <clipPath id="past"><rect width="${end}" height="${bottom + 6}"/></clipPath>
      ${series.map(s => `<linearGradient id="${s.key}-fill" class="${s.key}" x2="0" y2="1">
        <stop stop-color="currentColor" stop-opacity=".13"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/>
        </linearGradient><path id="${s.key}-path" d="${path(s)}"/>`).join("")}
      </defs>
      ${[0,3,6,9].map(n => `<path class="grid" d="M${start} ${y(n)}H${end}"/><text y="${y(n)+4}" x="0">${n}</text>`).join("")}
      ${[1,5,10,15,20,25,30].map(n => `<text text-anchor="middle" y="${bottom + 24}" x="${x(n)}">${n}</text>`).join("")}
      ${series.map(s => `<g class="${s.key}">
        <use class="line" href="#${s.key}-path" opacity=".24"/>
        <g clip-path="url(#past)">
          <path d="${path(s)}L${end} ${bottom}H${start}Z" fill="url(#${s.key}-fill)"/>
          <use class="line" href="#${s.key}-path"/>
        </g>
      </g>`).join("")}
      <path class="pointer" d="M0 4V${bottom}"/>
      ${series.map(s => `<g class="cursor ${s.key}"><circle r="10" opacity=".16"/><circle r="5" stroke="white" stroke-width="1.7"/></g>`).join("")}`;
    select = () => {
      const n = Number(input.value);
      host.querySelector(".number strong").textContent = String(n).padStart(2, "0");
      svg.querySelector("#past rect").setAttribute("width", x(n)+1);
      svg.querySelector(".pointer").setAttribute("transform", `translate(${x(n)},0)`);
      const spoken = ["Round " + n];
      series.forEach(({ key, points }, i) => {
        const { gain } = points[n - 1];
        const label = (gain > 0 ? "+" : "") + gain.toFixed(2) + " dB";
        spoken.push(cohorts[i][0] + " " + label);
        svg.querySelector(".cursor." + key).setAttribute("transform", `translate(${x(n)},${y(gain)})`);
        host.querySelector(".gains ." + key + " b").textContent = label;
      });
      input.setAttribute("aria-valuetext", spoken.join(", "));
    };
    select();
  });
  input.addEventListener("input", () => select?.());
  input.addEventListener("pointermove", event => {
    if (event.pointerType !== "mouse" || event.buttons) return;
    const box = svg.getBoundingClientRect();
    input.value = 1 + Math.round(29 * clamp((event.clientX - box.left - 26) / (box.width - 38)));
    select?.();
  });
  return stop;
}
