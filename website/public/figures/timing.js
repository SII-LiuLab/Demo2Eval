import { clamp, renderFigure } from "./shared.js?v=7";

const css = new URL("./timing.css?v=7", import.meta.url);
// Source frame numbers relative to the start of this 30 fps comparison.
// The first wait is stretched to make it easy to inspect by scrolling.
// Subsequent waits and both outcomes remain on the same reversible timeline.
const frames = [0, 28, 36, 44, 79, 164, 205, 254, 288, 292, 324, 328, 354, 390];
const beats =  [0, .12, .20, .28, .37, .55, .64, .75, .81, .824, .88, .894, .94, 1];
const waits = [[1, 3], [4, 5], [6, 7], [8, 9], [10, 11]];
const duration = 17800;
const first = frames[0], last = frames.at(-1);
function phase(value, stops = beats) {
  let i = 0;
  while (i < stops.length - 2 && value >= stops[i + 1]) i++;
  return i;
}
function map(value, from, to) {
  const i = phase(value, from);
  const fraction = clamp((value - from[i]) / (from[i + 1] - from[i]));
  return to[i] + fraction * (to[i + 1] - to[i]);
}
const moment = frame => map(frame, frames, beats);
const waitingAt = x => waits.some(([a, b]) => x >= beats[a] && x < beats[b]);
const copies = {
  async: [
    ["Read the scene.", "The camera catches the block as the gripper approaches."],
    ["Keep moving.", "The arm finishes its previous moves while the policy plans."],
    ["Hold position.", "The gripper waits. The belt carries the block farther along."],
    ["Act on the plan.", "The block has moved since the last image. The gripper has to catch up."],
    ["The gap grows.", "As the next plan takes shape, the block travels across the belt."],
    ["Reach for the block.", "The right gripper moves to intercept the block near the edge."],
    ["Just out of reach.", "The block slips past the closing fingers."],
    ["The grasp misses.", "The block comes off the belt. The right gripper lifts without it."],
    ["Missed.", "The block stays on the table. With the belt paused during planning, the same policy succeeds."],
  ],
  sync: [
    ["Read the scene.", "The robot takes in the position of the block and the gripper."],
    ["Pause the scene.", "The belt and arm stop while the policy plans the next move."],
    ["Keep waiting.", "The block stays exactly where the camera saw it."],
    ["Resume the scene.", "The gripper starts moving again with the block still in reach."],
    ["Time stands still.", "The belt pauses again while the policy chooses the next move."],
    ["Reach for the block.", "The right gripper descends toward the block."],
    ["Still in reach.", "The block waits beneath the gripper while the policy plans."],
    ["Close and lift.", "The fingers close around the block and lift it off the belt."],
    ["Grasped.", "The robot carries the block past the end of the belt. The moving belt led to a miss."],
  ],
};

function span(a, b) {
  return `left:${a * 100}%;width:${(b - a) * 100}%`;
}
function windows() {
  return waits.map(([a, b], i) => `<div class="window" style="${span(beats[a], beats[b])}">${
    i === 0 ? "<span>Read</span><span>Ready</span>" : ""
  }</div>`).join("");
}
function intervals(arm) {
  let start = 0;
  const elements = [];
  const bar = (a, b, kind) => `<b class="${kind}" style="${span(a, b)}"></b>`;
  for (const [i, [a, b]] of waits.entries()) {
    if (arm) {
      elements.push(bar(start, beats[a], "motion"));
      // Only the first decision is expanded to show the previous action finishing.
      if (!i) {
        elements.push(bar(beats[a], beats[2], "prior"));
        elements.push(bar(beats[2], beats[b], "hold"));
      } else {
        elements.push(bar(beats[a], beats[b], "decision"));
      }
    } else {
      elements.push(bar(beats[a], beats[b], "planning"));
    }
    start = beats[b];
  }
  if (arm) elements.push(bar(start, 1, "motion"));
  return elements.join("");
}

function samples(count) {
  return Array.from({ length: count }, (_, i) => {
    const x = .018 + i * .963 / count;
    return `<i style="left:${100*x}%" class="${waitingAt(x) ? "during" : ""}"></i>`;
  }).join("");
}
function track(name, title, marks) {
  return `<div class="lane ${name}"><label>${title}</label><div>${marks}</div></div>`;
}
function controls() {
  return `<div class="transport">
    <button type="button" data-step="-1" aria-label="Previous conveyor frame"><svg viewBox="0 0 24 24"><path d="M5 5h2v14H5zm14 0L8 12l11 7Z"/></svg></button>
    <button class="play" type="button" aria-label="Play the conveyor comparison"><svg viewBox="0 0 24 24"><path class="start" d="M6 4.5v15l13-7.5Z"/><path class="stop" d="M6 5h4v14H6zm8 0h4v14h-4Z"/></svg></button>
    <button type="button" data-step="1" aria-label="Next conveyor frame"><svg viewBox="0 0 24 24"><path d="M17 5h2v14h-2zM5 5l11 7-11 7Z"/></svg></button>
  </div>`;
}

export class TimingFigure extends HTMLElement {
  connectedCallback() {
    const root = renderFigure(this, `<link rel="stylesheet" href="${css}">
      <figure class="call" data-mode="async" aria-labelledby="call-title">
        <header><h3 id="call-title">One policy call</h3>
          <div class="actions"><span class="hint">Drag the timeline</span>${controls()}</div>
        </header>
        <div class="screen">
          <div class="lens">
            <video src="media/editorial/conveyor-outcome.mp4" poster="media/editorial/conveyor-outcome.webp" width="1600" height="500"
              playsinline muted preload="auto" disablepictureinpicture
              aria-label="Conveyor pickup. During planning the left belt pauses and the right belt continues."></video>
            <div class="focus"></div>
          </div>
          <div class="panes" role="group" aria-label="Execution mode for the timeline">
            <button type="button" data-side="sync" aria-pressed="false"><i></i>Sync <span>Belt moving</span></button>
            <button type="button" data-side="async" aria-pressed="true"><i></i>Async <span>Belt moving</span></button>
          </div>
        </div>
        <div class="panel">
          <div class="timeline">
            <div class="lanes" aria-hidden="true">
              ${windows()}
              <span class="outcome-mark">Result</span>
              ${track("belt", "Belt", samples(63))}
              ${track("camera", "Camera", samples(11))}
              ${track("state", "State", samples(18))}
              ${track("policy", "Policy", intervals(false))}
              ${track("arm", "Arm", intervals(true))}
              <div class="needle"></div>
            </div>
            <input type="range" min="0" max="1000" value="0" step="1" aria-label="Move through the conveyor trial">
          </div>
          <figcaption><p class="kicker"><span></span> <a href="#ablation">Task results ↓</a></p><h4></h4><p class="note"></p></figcaption>
        </div>
        <p class="problem" hidden>Video unavailable. <a href="media/editorial/conveyor-outcome.mp4">Open the comparison</a></p>
      </figure>`);
    const find = s => root.querySelector(s);
    const figure = find(".call"), video = find("video"), slider = find("input");
    const play = find(".play"), steps = root.querySelectorAll("[data-step]");
    const modes = root.querySelectorAll("[data-side]");
    let mode = "async", index = -1, position = 0, requested = -1, currentFrame = -1;
    let playing = false, animation = 0, start = 0;
    video.muted = true;

    // Coalesce seeks while the browser is decoding. The final pending frame
    // is always flushed, including when the user scrubs rapidly backwards.
    function seek() {
      if (video.readyState < 1 || video.seeking || requested === currentFrame || requested < first) return;
      currentFrame = requested;
      video.currentTime = (requested + .12) / 30;
    }
    video.addEventListener("loadedmetadata", seek);
    video.addEventListener("seeked", seek);
    video.addEventListener("error", () => { find(".problem").hidden = false; });
    function draw(value) {
      position = clamp(value);
      const frame = Math.round(map(position, beats, frames));
      const stage = frame >= frames[12] ? 8 : Math.min(phase(frame, frames), 7);
      const waiting = waitingAt(moment(frame));
      if (index !== stage || figure.classList.contains("waiting") !== waiting) {
        figure.classList.toggle("waiting", waiting);
        find("[data-side=sync] span").textContent = stage === 8 ? "Grasped" : waiting ? "Belt paused" : "Belt moving";
        find("[data-side=async] span").textContent = stage === 8 ? "Missed" : "Belt moving";
      }
      if (index !== stage) {
        index = stage;
        const [title, description] = copies[mode][stage];
        find(".kicker span").textContent = (mode === "async" ? "Async" : "Sync") + "  /  0" + (stage + 1);
        find("h4").textContent = title;
        find(".note").textContent = description;
        find("h3").textContent = stage < 4 ? "One policy call" : stage < 6 ? "The next move" : stage < 8 ? "The grasp" : "The outcome";
        figure.classList.toggle("complete", stage === 8);
      }
      figure.style.setProperty("--position", 100 * position + "%");
      slider.value = Math.round(position * 1000);
      slider.setAttribute("aria-valuetext", copies[mode][index][0] + " " + Math.round(position * 100) + "%");
      steps[0].disabled = frame === first;
      steps[1].disabled = frame === last;
      requested = frame;
      seek();
    }
    function togglePlay(on) {
      playing = on;
      cancelAnimationFrame(animation);
      play.classList.toggle("playing", on);
      play.setAttribute("aria-label", on ? "Pause the conveyor comparison" : "Play the conveyor comparison");
      if (!on) return;
      start = performance.now() - (requested === last ? 0 : position * duration);
      function tick(now) {
        follow.manual(clamp((now - start) / duration));
        if (position >= 1) togglePlay(false);
        else animation = requestAnimationFrame(tick);
      }
      animation = requestAnimationFrame(tick);
    }
    this.pause = () => { if (playing) togglePlay(false); };
    const follow = followCall(this, draw, this.pause);
    play.addEventListener("click", () => togglePlay(!playing));
    const scrub = value => {
      this.pause();
      follow.manual(clamp(value));
    };
    steps.forEach(button => button.addEventListener("click", () => scrub(moment(requested + Number(button.dataset.step)))));
    slider.addEventListener("input", () => scrub(Number(slider.value) / 1000));
    slider.addEventListener("keydown", event => {
      const delta = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
      if (!delta) return;
      event.preventDefault();
      scrub(moment(requested + delta));
    });
    for (const button of modes) button.addEventListener("click", () => {
      mode = button.dataset.side;
      figure.dataset.mode = mode;
      modes.forEach(el => el.setAttribute("aria-pressed", String(el === button)));
      index = -1;
      draw(position);
    });
    document.addEventListener("visibilitychange", this.pause);
    this.dispose = () => {
      this.pause();
      document.removeEventListener("visibilitychange", this.pause);
      follow.dispose();
    };
  }
  disconnectedCallback() { this.dispose?.(); }
}

function followCall(host, draw, pause) {
  const rail = host.parentElement;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const nav = document.querySelector(".site-nav");
  const hint = host.shadowRoot.querySelector(".hint");
  let distance = 0, inset = 0, progress = 0, target = 0, frame = 0, lastTime = 0;
  let visible = true, manualAt = null, resume = null;
  const offset = () => inset - rail.getBoundingClientRect().top;
  function cancel() {
    cancelAnimationFrame(frame);
    frame = lastTime = 0;
  }
  function advance(now) {
    const dt = lastTime ? Math.min(80, now - lastTime) : 16;
    lastTime = now;
    progress += (target - progress) * (1 - Math.exp(-dt / 224));
    if (Math.abs(target - progress) < .0008) { progress = target; cancel(); }
    else frame = requestAnimationFrame(advance);
    draw(progress);
  }
  function ease(ratio) {
    const i = phase(ratio), span = beats[i + 1] - beats[i];
    const t = (ratio - beats[i]) / span;
    return beats[i] + span * (.42 * t + .58 * t * t * (3 - 2 * t));
  }
  // Leave a little room at the end for the two outcomes to settle.
  const scrollPosition = y => ease(clamp(y / (distance * .95)));
  function read() {
    if (!visible || !distance) return;
    const y = offset();
    if (manualAt !== null) {
      if (Math.abs(y - manualAt) < 16) return;
      // Resume from the hand-picked frame. Both ends of the rail still
      // reach the beginning and end without moving the document for the user.
      resume = { at: scrollPosition(manualAt), value: progress };
      manualAt = null;
      pause();
    }
    const elapsed = scrollPosition(y);
    target = elapsed;
    if (resume) {
      const { at, value } = resume;
      if (elapsed < at) target = value * elapsed / at;
      else if (elapsed > at) target = value + (1 - value) * (elapsed - at) / (1 - at);
      else target = value;
      if (y < -inset || y > distance + inset) {
        resume = null;
        target = elapsed;
      }
    }
    if (y < -inset || y > distance + inset) {
      cancel();
      if (progress !== target) draw(progress = target);
    } else if (!frame && progress !== target) frame = requestAnimationFrame(advance);
  }
  function size() {
    const h = window.innerHeight;
    const head = nav?.offsetHeight || 0, room = h - head - host.offsetHeight;
    inset = head + Math.max(7, Math.round(room * .44));
    distance = motion.matches || room < 15 ? 0 : Math.round(clamp(h * 3.85, 1960, 4280));
    rail.style.setProperty("--call-distance", distance + "px");
    rail.style.setProperty("--call-inset", inset + "px");
    rail.classList.toggle("holds", !!distance);
    hint.textContent = distance ? "Scroll or drag the timeline" : "Drag the timeline";
    cancel();
    if (manualAt === null && !resume) draw(progress = distance ? scrollPosition(offset()) : 0);
    else if (manualAt !== null) manualAt = offset();
    else read();
  }
  function manual(value) {
    cancel();
    resume = null;
    manualAt = offset();
    draw(progress = value);
  }
  const observer = window.IntersectionObserver && new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) read();
    else { cancel(); pause(); manualAt = resume = null; }
  });
  observer?.observe(host);
  const resize = window.ResizeObserver && new ResizeObserver(size);
  resize?.observe(host);
  window.addEventListener("scroll", read, { passive: true });
  window.addEventListener("resize", size);
  motion.addEventListener("change", size);
  size();
  return { manual, dispose() {
    cancel();
    observer?.disconnect();
    resize?.disconnect();
    window.removeEventListener("scroll", read);
    window.removeEventListener("resize", size);
    motion.removeEventListener("change", size);
    rail.classList.remove("holds");
  }};
}
