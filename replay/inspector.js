const sheet = new URL("./inspector.css?v=7", import.meta.url);
const archive = new URL("./frames/study.json?v=7", import.meta.url);
const cameras = { top: "Overhead", left: "Left wrist", right: "Right wrist" };
const details = {
  coin: ["Coin", "right", "The gripper holds the coin edge-on above the slot."],
  clock: ["Clock", "right", "The gripper follows the outer button as the clock turns."],
  bottles: ["Bottles", "top", "The first bottle is almost over the rim."],
  stack: ["Blocks", "right", "The gripper lines up the edges of the two blocks."],
  conveyor: ["Belt", "left", "The right gripper meets the block on the moving belt."],
};
const frameUrl = (task, name) => new URL(`./frames/${task}/${name}.webp?v=7`, import.meta.url).href;

function choice(key, value, label) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset[key] = value;
  button.textContent = label;
  button.setAttribute("aria-pressed", "false");
  return button;
}

async function loadImage(url) {
  const image = new Image();
  image.decoding = "async";
  image.src = url;
  await image.decode();
  return image;
}

class ReplayInspector extends HTMLElement {
  connectedCallback() {
    if (this.initializing) return;
    this.initializing = true;
    this.initialize().catch(() => {
      this.classList.add("unavailable");
    });
  }

  async initialize() {
    const response = await fetch(archive);
    if (!response.ok) throw new Error("Replays unavailable");
    const { tasks, presentation_stop: stop } = await response.json();
    const root = this.attachShadow({ mode: "open" });
    root.innerHTML = `
      <link rel="stylesheet" href="${sheet}">
      <slot></slot>
      <div class="lab" hidden>
        <div class="task-list" role="group" aria-label="YAM task"></div>
        <div class="toolbar">
          <fieldset><legend>Camera</legend><div class="choices cameras"></div></fieldset>
          <fieldset><legend>Round</legend><div class="choices rounds"></div></fieldset>
        </div>
        <figure>
          <div class="stage" aria-busy="true">
            <div class="pane recorded"><img width="640" height="480" alt=""><b>Real</b></div>
            <div class="pane simulated"><img width="1600" height="1200" alt=""><b>Simulation</b></div>
          </div>
          <div class="problem" role="status" hidden>These frames could not load. <button type="button" class="retry">Retry</button></div>
          <figcaption>
            <span class="identity" aria-live="polite"></span>
            <div class="options">
              <a class="original" target="_blank" rel="noopener">Full size</a>
            </div>
          </figcaption>
        </figure>
      </div>`;
    const get = selector => root.querySelector(selector);
    // Keep the original pair on screen until both the controls and the
    // images are ready. Shadow stylesheets do not block the first paint.
    const skin = get("link");
    const styled = skin.sheet ? Promise.resolve(true) : new Promise(resolve => {
      skin.addEventListener("load", () => resolve(true), {once: true});
      skin.addEventListener("error", () => resolve(false), {once: true});
    });
    const list = get(".task-list");
    const cameraList = get(".cameras");
    const roundList = get(".rounds");
    const stage = get(".stage");
    const recorded = get(".recorded img");
    const simulated = get(".simulated img");
    const message = get(".problem");
    const original = get(".original");
    let task = tasks[0], pinnedCamera = null, version = 3, request = 0;

    for (const item of tasks) {
      const button = choice("task", item.id, "");
      button.setAttribute("aria-label", item.name);
      const full = document.createElement("span");
      full.textContent = item.name;
      const short = document.createElement("span");
      short.className = "compact";
      short.textContent = details[item.id][0];
      const photo = document.createElement("img");
      photo.src = frameUrl(item.id, "tile");
      photo.width = 480;
      photo.height = 254;
      photo.alt = "";
      button.append(photo, full, short);
      list.append(button);
    }
    for (const [id, label] of Object.entries(cameras)) cameraList.append(choice("camera", id, label));
    for (let i = 0; i < 4; i++) roundList.append(choice("version", i, ""));
    function mark(container, key, value) {
      for (const button of container.querySelectorAll("button")) {
        button.setAttribute("aria-pressed", String(button.dataset[key] === String(value)));
      }
    }
    async function show() {
      const token = ++request;
      const [, bestView, caption] = details[task.id];
      const camera = pinnedCamera || bestView;
      const final = version === 3;
      const round = final ? stop : task.rounds[version].number;
      const revision = final ? "Simulation" : "Round " + round;
      mark(list, "task", task.id);
      mark(cameraList, "camera", camera);
      mark(roundList, "version", version);
      for (const [i, button] of [...roundList.children].entries()) {
        const number = i === 3 ? stop : task.rounds[i].number;
        button.textContent = String(number).padStart(2, "0");
        button.setAttribute("aria-label", "Round " + number);
      }
      stage.setAttribute("aria-busy", "true");
      original.removeAttribute("href");
      message.hidden = true;
      try {
        const [real, replay] = await Promise.all([
          loadImage(frameUrl(task.id, camera + "-real")),
          loadImage(frameUrl(task.id, camera + "-" + (final ? "hd" : round))),
        ]);
        if (request !== token) return;
        recorded.src = real.src;
        simulated.src = replay.src;
        const subject = task.name + ", " + cameras[camera].toLowerCase();
        recorded.alt = subject + ", real demonstration.";
        simulated.alt = subject + ", " + revision.toLowerCase() + ".";
        get(".simulated b").textContent = revision;
        get(".identity").textContent = !final && task.id === "coin" && round === 2
          ? "The insertion fails in this replay." : caption;
        original.href = replay.src;
        original.setAttribute("aria-label", "Full size · " + subject + ", " + revision);
      } catch {
        if (request === token) message.hidden = false;
      } finally {
        if (request === token) stage.setAttribute("aria-busy", "false");
      }
    }
    root.addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.task) {
        task = tasks.find(item => item.id === button.dataset.task);
        version = 3;
      } else if (button.dataset.camera) {
        pinnedCamera = button.dataset.camera;
      } else if (button.dataset.version !== undefined) {
        version = Number(button.dataset.version);
      } else if (!button.classList.contains("retry")) return;
      show();
    });
    const selectReplay = () => {
      const requested = tasks.find(item => item.id === this.dataset.case);
      if (requested) {
        task = requested;
        pinnedCamera = null;
        version = 3;
      }
      return show();
    };
    this.addEventListener("select-replay", selectReplay);
    const [available] = await Promise.all([styled, selectReplay()]);
    if (available) {
      get("slot").remove();
      get(".lab").hidden = false;
    }
  }
}
customElements.define("replay-inspector", ReplayInspector);
