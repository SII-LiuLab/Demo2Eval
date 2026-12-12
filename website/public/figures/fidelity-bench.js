import { reconstructions } from "./data/benchmarks.js";
import { installHistory } from "./refinement.js?v=7";
import { renderFigure } from "./shared.js?v=7";

const skin = new URL("./fidelity.css?v=7", import.meta.url);
const style = new URL("./benchmarks.css?v=7", import.meta.url);
const metrics = [
  { key: "psnr", name: "PSNR", unit: "dB", digits: 2, high: true, ticks: [10, 12, 14] },
  { key: "ssim", name: "SSIM", unit: "", digits: 3, high: true, ticks: [0.45, 0.55, 0.65] },
  { key: "lpips", name: "LPIPS", unit: "", digits: 3, high: false, ticks: [0.35, 0.50, 0.65] },
  { key: "dists", name: "DISTS", unit: "", digits: 3, high: false, ticks: [0.15, 0.225, 0.30] },
  { key: "iou", name: "Mask IoU", unit: "", digits: 3, high: true, ticks: [0, 0.5, 1] },
  { key: "displacement", name: "Distance error", unit: "cm", digits: 2, high: false, ticks: [0, 12.5, 25] },
  { key: "direction", name: "Direction error", unit: "°", digits: 2, high: false, ticks: [0, 45, 90] },
  { key: "success", name: "Replay success", unit: "%", digits: 0, high: true, ticks: [0, 50, 100] },
];
const ours = reconstructions.find(row => row.method === "Demo2Eval");
const mirror = reconstructions.find(row => row.method === "WorldMirror");
const explanations = {
  psnr: "The rendered view comes closest to the recorded pixels on average.",
  ssim: "The layout of edges, shadows and textures most closely matches the recording.",
  lpips: "The smallest distance between image features means the two views look most alike.",
  dists: `WorldMirror scores ${mirror.dists.toFixed(3)} on structure and texture, just ahead of Demo2Eval.`,
  iou: "The simulated objects overlap more of their recorded silhouettes than in the other reconstructions.",
  displacement: `WorldMirror has the smallest average error at ${mirror.displacement.toFixed(2)} cm, just ${((ours.displacement - mirror.displacement)*10).toFixed(0)} mm below Demo2Eval.`,
  direction: `Objects move within ${ours.direction.toFixed(2)}° of the recorded direction on average. The next closest method is WorldMirror at ${mirror.direction.toFixed(2)}°.`,
  success: "Both Demo2Eval and WorldMirror complete all ten recorded tasks in simulation.",
};
const groups = {
  motion: [["displacement", "Distance"], ["direction", "Direction"], ["iou", "Overlap"], ["success", "Success"]],
  image: [["psnr", "PSNR"], ["ssim", "SSIM"], ["lpips", "LPIPS"], ["dists", "DISTS"]],
};

function scoreTable() {
  const heads = metrics.map(metric => `<th scope="col">${metric.name} ${metric.high ? "↑" : "↓"}
      ${metric.unit ? `<span class="unit">(${metric.unit})</span>` : ""}</th>`).join("");
  const rows = reconstructions.map(row => `<tr><th scope="row">${row.method}</th>${metrics.map(metric => {
    const value = row[metric.key];
    return `<td>${value === null ? '<span aria-label="Unreported">—</span>' : value.toFixed(metric.digits)}</td>`;
  }).join("")}</tr>`).join("");
  return `<details><summary>Full comparison</summary>
    <div class="wide-table" tabindex="0" role="region" aria-label="DROID-10 benchmark table, scroll horizontally to see all metrics">
      <table class="fidelity-table"><caption>DROID-10 visual and physical fidelity. Arrows indicate the preferred direction. A dash means unreported.</caption>
        <thead><tr><th rowspan="2" scope="col">Method</th><th colspan="4" scope="colgroup">Visual fidelity</th><th colspan="4" scope="colgroup">Physical fidelity</th></tr>
          <tr>${heads}</tr></thead><tbody>${rows}</tbody>
      </table>
    </div></details>`;
}

function switches(items, key, legend) {
  return `<fieldset class="${key}"><legend class="sr-only">${legend}</legend>${items.map(([name, label], i) =>
    `<label><input class="sr-only" type="radio" name="${key}" value="${name}" ${i ? "" : "checked"}><span>${label}</span></label>`
  ).join("")}</fieldset>`;
}

export class FidelityBench extends HTMLElement {
  connectedCallback() {
    const root = renderFigure(this, `<link rel="stylesheet" href="${style}"><link rel="stylesheet" href="${skin}">
      <figure class="benchmark">
        <header>
          <h3>Scene fidelity <small>DROID-10</small></h3>
          ${switches([["motion", "Motion"], ["image", "Appearance"], ["replay", "30 rounds"]], "group", "What to compare")}
        </header>
        <div class="comparison">
          <div class="feature" aria-live="polite" aria-atomic="true">
            <p class="measure"></p>
            <p class="number"><strong></strong><span></span></p>
            <p class="text"></p>
          </div>
          <div class="scores">
            ${switches(groups.motion, "motion", "Motion metric")}
            ${switches(groups.image, "image", "Appearance metric")}
            <div class="rankings">
              ${reconstructions.map(row => `<div class="ranking ${row === ours ? "highlight" : ""}">
                  <span>${row.method}</span><i class="track"><i></i></i><b></b>
                </div>`).join("")}
            </div>
            <div class="scale"><span></span><span></span></div>
          </div>
        </div>
        <div class="history" hidden></div>
        ${scoreTable()}
      </figure>`);
    const find = s => root.querySelector(s);
    const rows = [...root.querySelectorAll(".ranking")];
    const comparison = find(".comparison"), history = find(".history");
    const checked = group => find("." + group + " input:checked").value;
    let loaded = false;
    const update = () => {
      const group = checked("group");
      history.hidden = group !== "replay";
      comparison.hidden = !history.hidden;
      find("h3 small").textContent = history.hidden ? "DROID-10" : "YAM & DROID-10";
      if (!history.hidden) {
        if (!loaded) {
          loaded = true;
          installHistory(history).then(cleanup => {
            if (history.isConnected) this.disconnectHistory = cleanup;
            else cleanup();
          }).catch(() => {
            loaded = false;
            history.textContent = "The round data couldn’t load. Choose another view and try again.";
          });
        }
        return;
      }
      find(".motion").hidden = group !== "motion";
      find(".image").hidden = group !== "image";
      const metric = metrics.find(m => m.key === checked(group));
      const { key, name, unit, high, digits, ticks } = metric;
      find(".measure").textContent = "Demo2Eval · " + name;
      find(".number strong").textContent = ours[key].toFixed(digits);
      find(".number span").textContent = unit;
      find(".text").textContent = explanations[key];
      const sorted = reconstructions.filter(row => row[key] !== null)
        .sort((a, b) => (high ? -1 : 1) * (a[key] - b[key]) || Number(b === ours) - Number(a === ours));
      sorted.push(...reconstructions.filter(row => row[key] === null));
      const max = ticks.at(-1);
      rows.forEach((row, i) => {
        const item = reconstructions[i], value = item[key];
        const missing = value === null;
        row.style.setProperty("--rank", sorted.indexOf(item));
        row.style.setProperty("--amount", missing ? 0 : value / max);
        row.classList.toggle("missing", missing);
        row.querySelector("b").textContent = missing ? "—" : value.toFixed(digits);
        row.setAttribute("aria-label", item.method + ", " + (missing ? "unreported" : value.toFixed(digits) + " " + unit));
      });
      find(".scale span").textContent = (high ? "Higher" : "Lower") + " is better";
      find(".scale span:last-child").textContent = "0 – " + max + (unit === "dB" || unit === "cm" ? " " : "") + unit;
    };
    root.addEventListener("change", event => {
      if (event.target.type !== "radio") return;
      find(".rankings").classList.add("reorder");
      update();
    });
    update();
  }
  disconnectedCallback() { this.disconnectHistory?.(); }
}
