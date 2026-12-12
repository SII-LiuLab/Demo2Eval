const scenes = {
  yam: { platform: "YAM", task: "Block stacking", alt: "Two YAM arms and three wooden blocks on a worktable." },
  droid: { platform: "DROID", task: "Donut transfer", alt: "A robot arm beside a donut and an orange plate." },
};

// Each sheet contains six adjacent, separately rendered perspectives.
const columns = 3, cells = 6;
const count = 180, center = count / 2, tiltLimit = 5;
const wrap = n => ((n % count) + count) % count;
const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
const asset = file => new URL(file + (file.endsWith("/poster.webp") ? "" : file.endsWith(".bin") ? "?v=9" : "?v=7"), import.meta.url).href;
const motion = matchMedia("(prefers-reduced-motion: reduce)");

const start = "orbit/start.bin";
const level = tilt => "orbit/level-" + (tilt + tiltLimit) + ".bin";
const pose = (frame, tilt) => (tiltLimit + tilt) * count + wrap(frame);
function detail(frame, tilt) {
  const folder = tilt ? "tilt-" + (tilt * 3) + "/" : "";
  return folder + "views-" + Math.floor(wrap(frame) / cells) + ".webp";
}
const compact = (navigator.deviceMemory || 8) <= 4 || matchMedia("(pointer: coarse)").matches;
const metered = () => navigator.connection?.saveData || /^(slow-2g|2g|3g)$/.test(navigator.connection?.effectiveType);
const viewCost = key => typeof key === "number" ? 1 : cells;
let activeViewer;

function distance(id, frame, tilt) {
  const yaw = Math.abs(id % count - frame);
  return (2 * Math.min(yaw, count - yaw)) ** 2 +
    (3 * (Math.floor(id / count) - tiltLimit - tilt)) ** 2;
}

// Use the closest full-size pose while an exact view is in flight. Account for
// wraparound, including the seam between the last and the first perspective.
function closest(views, frame, tilt) {
  const target = pose(frame, tilt);
  if (views.has(target)) return target;
  let best, score = Infinity;
  for (const id of views.keys()) {
    if (typeof id !== "number") continue;
    const d = distance(id, frame, tilt);
    if (d < score) { best = id; score = d; }
  }
  return best;
}

// Each record contains one yaw byte followed by an independent 896 × 504
// WebP. Its RIFF length lets us use the first frames before a ring finishes.
async function readRing(response, band, receive) {
  let tail = new Uint8Array(), total = 0;
  const consume = chunk => {
    if (tail.length) {
      const joined = new Uint8Array(tail.length + chunk.length);
      joined.set(tail);
      joined.set(chunk, tail.length);
      chunk = joined;
    }
    const data = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    let pos = 0;
    while (pos + 13 <= chunk.length) {
      const end = pos + 9 + data.getUint32(pos + 5, true);
      if (chunk[pos] >= count || data.getUint32(pos + 1) !== 0x52494646 ||
          data.getUint32(pos + 9) !== 0x57454250 || end > pos + 1024 * 1024) {
        throw new Error("Invalid orbit frame");
      }
      if (end > chunk.length) break;
      // Keep only the image bytes, not every partially consumed network buffer.
      receive(pose(chunk[pos], band), chunk.slice(pos + 1, end));
      total++;
      pos = end;
    }
    tail = chunk.subarray(pos);
  };
  if (response.body?.getReader) {
    const reader = response.body.getReader();
    try {
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        consume(value);
      }
    } finally { reader.releaseLock(); }
  } else consume(new Uint8Array(await response.arrayBuffer()));
  if (tail.length || !total) throw new Error("Incomplete orbit");
}

// Numeric keys are individual camera poses. String keys are original six-view
// sheets, requested independently so background transfer cannot delay a stop.
class FrameCache {
  constructor(scene, invalidate) {
    this.scene = scene;
    this.invalidate = invalidate;
    this.files = new Map();
    this.images = new Map();
    this.fetching = new Map();
    this.decoding = new Set();
    this.complete = new Set();
    this.failed = new Set();
    this.wanted = [];
    this.rings = [];
    this.sheets = [];
  }

  plan({wanted = [], sheets = [], rings = [], active = false, urgent = false} = {}) {
    this.active = active;
    this.urgent = urgent;
    this.sheets = [...new Set(sheets)];
    this.rings = rings;
    this.limit = active ? (compact ? 20 : 36) : 12;
    let budget = this.limit;
    this.wanted = [...new Set(wanted)].filter(key => {
      if (key === undefined) return false;
      const cost = viewCost(key);
      if (cost > budget) return false;
      budget -= cost;
      return true;
    });
    // Move the most useful entries to the end of the eviction queue.
    for (const key of this.wanted.slice().reverse()) {
      const image = this.images.get(key);
      if (image) { this.images.delete(key); this.images.set(key, image); }
    }
    this.trim();
    this.pump();
  }

  trim() {
    // Budget in full-resolution views, including the six packed in each sheet.
    const limit = this.wanted.length ? this.limit : 0;
    let size = 0;
    for (const key of this.images.keys()) size += viewCost(key);
    for (const [key, image] of this.images) {
      if (size <= limit) break;
      if (this.wanted.includes(key)) continue;
      this.images.delete(key);
      size -= viewCost(key);
      image.close?.();
    }
  }

  pump() {
    if (document.hidden) return;
    let direct = 0;
    for (const key of this.fetching.keys()) if (key.endsWith(".webp")) direct++;
    // Reserve one foreground request for the release position. Cancel only a
    // superseded sheet, never the coverage stream or a useful nearby sheet.
    for (const key of this.sheets) {
      if (this.files.has(key) || this.images.has(key) || this.failed.has(key) || this.fetching.has(key)) continue;
      const first = key === this.sheets[0];
      const limit = metered() ? 1 : 2;
      if (direct >= limit) {
        if (!first || !this.urgent) break;
        const stale = [...this.fetching.keys()].find(k => k.endsWith(".webp") && !this.sheets.includes(k));
        if (!stale) break;
        this.fetching.get(stale).abort();
        this.fetching.delete(stale);
        direct--;
      }
      this.download(key, first ? "high" : "auto");
      direct++;
    }
    for (const key of this.rings) {
      if (this.complete.has(key) || this.failed.has(key) || this.fetching.has(key)) continue;
      const first = key === this.rings[0] || key === this.rings[1];
      if (this.fetching.size - direct >= (first && this.active ? 2 : 1)) break;
      this.download(key, first ? "auto" : "low");
    }
    for (const key of this.wanted) {
      if (this.decoding.size >= 2) break;
      if (!this.files.has(key) || this.failed.has(key) || this.images.has(key) || this.decoding.has(key)) continue;
      this.decode(key, this.files.get(key));
    }
  }

  async download(key, priority) {
    const controller = new AbortController();
    this.fetching.set(key, controller);
    const {signal} = controller;
    try {
      const response = await fetch(asset(this.scene + "/" + key), {signal, priority, cache: "force-cache"});
      if (!response.ok) throw new Error("View unavailable");
      if (key.endsWith(".webp")) {
        const blob = await response.blob();
        if (signal.aborted) return;
        this.files.set(key, blob);
        if (this.files.size > 30) {
          const sheets = [...this.files.keys()].filter(k => typeof k === "string");
          if (sheets.length > 30) this.files.delete(sheets.find(k => !this.wanted.includes(k)));
        }
      } else {
        const band = key === start ? 0 : Number(key.match(/level-(\d+)/)[1]) - tiltLimit;
        await readRing(response, band, (id, bytes) => {
          if (signal.aborted) return;
          this.files.set(id, bytes);
          if (this.wanted.length) this.invalidate(true);
        });
        if (!signal.aborted) this.complete.add(key);
      }
    } catch {
      if (!signal.aborted) this.failed.add(key);
    } finally {
      if (this.fetching.get(key) === controller) this.fetching.delete(key);
      if (!signal.aborted) { this.invalidate(true); this.pump(); }
    }
  }

  async decode(key, file) {
    this.decoding.add(key);
    let url;
    try {
      const blob = typeof key === "number" ? new Blob([file], {type:"image/webp"}) : file;
      let image;
      if (typeof createImageBitmap === "function") {
        try { image = await createImageBitmap(blob); } catch { /* Fall through to the image decoder. */ }
      }
      if (!image) {
        image = new Image();
        image.src = url = URL.createObjectURL(blob);
        await image.decode();
      }
      if (this.wanted.length) {
        this.images.set(key, image);
        this.trim();
        this.invalidate();
      } else image.close?.();
    } catch {
      this.files.delete(key);
      this.failed.add(key);
      if (this.wanted.includes(key)) this.invalidate(true);
    } finally {
      if (url) URL.revokeObjectURL(url);
      this.decoding.delete(key);
      this.pump();
    }
  }

  dispose() {
    this.plan();
    for (const request of this.fetching.values()) request.abort();
    this.fetching.clear();
    this.files.clear();
    this.complete.clear();
    this.failed.clear();
  }
}

class SceneViewer extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) { this.observe(); return; }
    const root = this.attachShadow({mode: "open"});
    this.idKey = this.getAttribute("scene");
    const {platform, task, alt} = scenes[this.idKey];
    this.cache = new FrameCache(this.idKey, replan => this.queuePaint(replan));
    this.direction = 1;
    this.settled = true;
    this.pointers = new Map();
    this.zoom = 1;
    this.yaw = center;
    this.pitch = 0;
    root.innerHTML = `
      <link rel="stylesheet" href="${asset("viewer.css")}">
      <slot></slot>
      <figure hidden>
        <figcaption>
          <h3>${task} <span>${platform}</span></h3>
          <button class="expand" aria-label="Expand ${platform} scene" type="button">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/></svg>
          </button>
        </figcaption>
        <div class="view" role="group" tabindex="0" aria-label="${platform} viewpoint. Drag or use the arrow keys to turn and tilt. Plus and minus zoom. Home resets the view.">
          <div class="lens">
            <img class="poster" src="${asset(this.idKey + "/poster.webp")}" width="896" height="504" draggable="false" alt="${alt}">
            <canvas class="sheet" width="896" height="504" aria-hidden="true" hidden></canvas>
          </div>
          <span class="hint" aria-hidden="true">Drag to explore</span>
          <span class="loading" hidden>Loading…</span>
        </div>
        <div class="controls">
          <button class="spin" type="button">Rotate</button>
          <input aria-label="${platform} camera angle" type="range" min="0" max="${count}" step="1" value="${center}">
          <button class="out" type="button" aria-label="Zoom out on ${platform}">−</button>
          <button class="in" type="button" aria-label="Zoom in on ${platform}">+</button>
          <button class="reset" type="button" aria-label="Reset ${platform} view">Reset</button>
        </div>
        <div class="error" role="status" hidden>This view could not load. <button class="retry" type="button">Try again</button></div>
      </figure>
      <dialog aria-label="${platform} · ${task}"></dialog>`;
    const el = s => root.querySelector(s);
    this.platform = platform;
    this.view = el(".view");
    this.lens = el(".lens");
    this.sheet = el(".sheet");
    this.context = this.sheet.getContext("2d", {alpha: false});
    this.slider = el("input");
    this.reset = el(".reset");
    this.spin = el(".spin");
    this.loading = el(".loading");
    this.error = el(".error");
    this.inc = el(".in");
    this.dec = el(".out");
    const dialog = el("dialog"), figure = el("figure"), expand = el(".expand");
    this.dialog = dialog;
    // The shadow stylesheet does not block paint. Keep the poster in place
    // until the controls and the canvas can be shown at their final size.
    const skin = el("link");
    const reveal = () => {
      el("slot")?.remove();
      figure.hidden = false;
    };
    if (skin.sheet) reveal();
    else skin.addEventListener("load", reveal, {once: true});
    figure.addEventListener("click", () => this.activate());
    figure.addEventListener("focusin", () => this.warm());
    figure.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") this.warm();
    });
    const dismiss = () => {
      this.stop();
      this.releaseAll();
      root.insertBefore(figure, dialog);
      this.removeAttribute("expanded");
      this.style.removeProperty("min-height");
      expand.setAttribute("aria-label", "Expand " + platform + " scene");
      expand.querySelector("path").setAttribute("d", "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5");
      expand.focus({preventScroll:true});
    };
    dialog.addEventListener("close", dismiss);
    dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
    expand.onclick = () => {
      if (dialog.open) { dialog.close(); return; }
      this.activate();
      this.stop();
      // Keep the inline card's footprint while the dialog owns its viewer.
      this.style.minHeight = this.getBoundingClientRect().height + "px";
      this.setAttribute("expanded", "");
      dialog.append(figure);
      expand.setAttribute("aria-label", "Close " + platform + " scene");
      expand.querySelector("path").setAttribute("d", "M5 5l14 14M19 5 5 19");
      dialog.showModal();
      this.view.focus({preventScroll:true});
    };
    this.slider.oninput = () => { this.activate(); this.stop(); this.turn(Number(this.slider.value), this.pitch); };
    this.slider.onchange = () => this.finishTurn();
    this.reset.onclick = () => { this.stop(); this.magnify(1); this.turn(center, 0); };
    this.spin.onclick = () => this.spinning ? this.stop() : this.rotate();
    this.inc.onclick = () => this.magnify(this.zoom + .25);
    this.dec.onclick = () => this.magnify(this.zoom - .25);
    el(".retry").onclick = () => { this.cache.failed.clear(); this.plan(); this.queuePaint(); };
    this.view.ondblclick = () => this.magnify(this.zoom === 1 ? 1.75 : 1);
    this.view.addEventListener("wheel", e => {
      if (!dialog.open || e.ctrlKey || e.metaKey) return;
      e.preventDefault();
      const pixels = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? this.view.clientHeight : 1);
      this.magnify(this.zoom * Math.exp(-pixels / 540));
    }, { passive: false });
    this.view.onkeydown = e => {
      const jump = e.shiftKey ? 6 : 1;
      const move = {
        ArrowLeft: () => this.turn(this.yaw - jump, this.pitch),
        ArrowRight: () => this.turn(this.yaw + jump, this.pitch),
        ArrowUp: () => this.turn(this.yaw, this.pitch + 1),
        ArrowDown: () => this.turn(this.yaw, this.pitch - 1),
        "+": () => this.inc.click(), "=": () => this.inc.click(), "-": () => this.dec.click(),
        Home: () => this.reset.click()
      }[e.key];
      if (!move) return;
      e.preventDefault();
      this.activate();
      this.stop();
      move();
    };
    this.view.onpointerdown = e => {
      if (e.button || this.pointers.size >= 2) return;
      this.stop();
      this.view.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, e);
      this.startDrag();
    };
    this.view.onpointermove = e => {
      if (!this.pointers.has(e.pointerId)) return;
      this.pointers.set(e.pointerId, e);
      if (this.pointers.size === 2) {
        this.activate();
        this.magnify(this.pinch.zoom * this.span() / this.pinch.span);
        return;
      }
      const d = this.drag;
      const dx = e.clientX - d.x, dy = e.clientY - d.y;
      if (!d.moved && Math.hypot(dx,dy) < 4) return;
      if (!d.moved) {
        // An ordinary vertical page scroll through a scene isn't a request to preload it.
        if (!dialog.open && e.pointerType === "touch" && Math.abs(dy) > Math.abs(dx)) return;
        this.activate();
      }
      d.moved = true;
      this.view.classList.add("dragging");
      const speed = 90 / Math.max(245, this.view.clientWidth * .83) / this.zoom;
      const delta = dx * speed;
      const dt = Math.max(8, e.timeStamp - d.t);
      d.v = .36 * d.v + .64 * delta / dt;
      d.t = e.timeStamp;
      d.x = e.clientX;
      d.y = e.clientY;
      this.turn(this.yaw + delta, this.pitch - dy * 12 / Math.max(115, this.view.clientHeight * .75));
    };
    this.view.onlostpointercapture = e => {
      if (!this.pointers.delete(e.pointerId)) return;
      if (this.pointers.size) return this.startDrag();
      const d = this.drag;
      this.releaseAll();
      if (d?.moved && !motion.matches && e.timeStamp - d.t < 85 && Math.abs(d.v) > .012) this.glide(d.v);
      else this.finishTurn();
    };
    this.view.onpointercancel = () => this.releaseAll();
    this.onVisibility = () => {
      if (document.hidden) this.stop();
      this.plan();
    };
    this.onOnline = () => {
      this.cache.failed.clear();
      this.plan();
    };
    this.stop();
    this.magnify(1);
    this.turn(center, 0);
    this.observe();
  }

  observe() {
    document.addEventListener("visibilitychange", this.onVisibility);
    window.addEventListener("online", this.onOnline);
    if (!window.IntersectionObserver) {
      this.visible = this.near = true;
      this.plan();
      return;
    }
    this.approach = new IntersectionObserver(([entry]) => {
      this.near = entry.isIntersecting;
      this.plan();
    }, {rootMargin: "2000px 0px"});
    this.exposure = new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (!this.visible && !this.dialog.open) this.stop();
      this.plan();
    });
    this.approach.observe(this);
    this.exposure.observe(this);
  }

  disconnectedCallback() {
    if (activeViewer === this) activeViewer = null;
    this.stop();
    this.releaseAll();
    this.approach?.disconnect();
    this.exposure?.disconnect();
    document.removeEventListener("visibilitychange", this.onVisibility);
    window.removeEventListener("online", this.onOnline);
    cancelAnimationFrame(this.paintFrame);
    this.paintFrame = null;
    clearTimeout(this.refineTimer);
    clearTimeout(this.loadingTimer);
    this.loadingTimer = null;
    this.settled = true;
    this.cache.dispose();
  }

  warm() {
    if (this.warmed || metered()) return;
    this.warmed = true;
    this.plan();
  }

  activate() {
    if (activeViewer === this) return;
    const previous = activeViewer;
    activeViewer = this;
    previous?.plan();
    this.warmed = this.near = true;
    this.cache.failed.clear();
    this.plan();
  }

  // Fill the horizontal orbit first, then favor the chosen elevation.
  // Only an intentional interaction starts the remaining rings.
  coverage(active) {
    if (navigator.connection?.saveData) return [];
    if (metered()) return active ? [start] : [];
    if (!active || (!this.visible && !this.dialog.open)) {
      return this.visible || this.warmed ? [start, level(0)] : [start];
    }
    const rings = [start, level(this.tilt)];
    if (this.tilt) rings.push(level(0));
    const sign = this.vertical || 1;
    for (let d = 1; d <= 2 * tiltLimit; d++) {
      for (const t of [this.tilt + d * sign, this.tilt - d * sign]) {
        if (t && Math.abs(t) <= tiltLimit) rings.push(level(t));
      }
    }
    return rings;
  }

  plan() {
    const cache = this.cache;
    if (!this.isConnected || document.hidden || (!this.near && !this.dialog.open)) {
      cache.plan();
      return;
    }
    const active = activeViewer === this || this.spinning;
    const {frame, tilt, direction} = this;
    const hd = detail(frame, tilt);
    const ahead = detail(frame + direction * cells, tilt);
    const nearest = closest(cache.files, frame, tilt);
    const covered = nearest !== undefined && distance(nearest, frame, tilt) <= 4;
    const rings = this.coverage(active);
    const sheets = [];
    const wanted = [];
    const canPrefetch = !metered() && (this.visible || this.dialog.open);
    const urgent = this.settled || this.landing != null;
    if (this.landing != null) {
      const end = detail(this.landing, tilt);
      sheets.push(end);
      wanted.push(pose(this.landing, tilt), end);
    }

    if (!this.centered) {
      // A fast pass through a covered row needs no extra requests. On release,
      // go straight to the original view even if other rings are loading.
      if (this.settled || (!covered && this.landing == null)) sheets.push(hd);
      wanted.unshift(nearest, hd);
    }
    if (canPrefetch) {
      if (this.centered && !cache.complete.has(level(0))) {
        // Small first requests cover the first few degrees in both directions.
        sheets.push(hd, detail(frame - 1, tilt));
        wanted.push(...sheets);
      } else if (this.spinning && (tilt || !cache.complete.has(level(0)))) {
        sheets.push(hd, ahead);
        wanted.push(hd, ahead);
      }
      if (active || this.centered) {
        const band = nearest === undefined ? tilt : Math.floor(nearest / count) - tiltLimit;
        const offsets = active ? [1, -1, 2, -2, 3, -3, 4, 6, -6] : [1, -1, 3, -3];
        for (const step of offsets) {
          const id = pose(frame + direction * step, band);
          if (cache.files.has(id)) wanted.push(id);
        }
        if (active) {
          for (const t of [tilt - 1, tilt + 1]) {
            const id = pose(frame - frame % 2, t);
            if (cache.files.has(id)) wanted.push(id);
          }
        }
      }
    }
    cache.plan({wanted, sheets, rings, active, urgent});
  }

  span() {
    const [a,b] = this.pointers.values();
    return Math.max(1, Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY));
  }

  startDrag() {
    if (this.pointers.size === 2) {
      this.pinch = {zoom:this.zoom, span:this.span()};
      return;
    }
    const [e] = this.pointers.values();
    this.drag = {x:e.clientX, y:e.clientY, v:0, t:e.timeStamp, moved:false};
  }

  releaseAll() {
    this.pointers.clear();
    this.drag = null;
    this.view.classList.remove("dragging");
  }

  finishTurn() {
    this.landing = null;
    clearTimeout(this.refineTimer);
    this.settled = true;
    this.queuePaint(true);
  }

  stop() {
    if (this.spinning || this.landing != null) this.finishTurn();
    clearTimeout(this.timer);
    cancelAnimationFrame(this.raf);
    this.spinning = false;
    this.spin.textContent = "Rotate";
    this.spin.setAttribute("aria-label", "Rotate " + this.platform + " scene");
  }

  rotate() {
    this.stop();
    this.activate();
    this.spinning = true;
    this.spin.textContent = "Pause";
    this.spin.setAttribute("aria-label", "Pause " + this.platform + " rotation");
    const step = () => {
      if (!this.error.hidden) return this.stop();
      this.turn(this.yaw + 1, this.pitch);
      this.timer = setTimeout(step, 62);
    };
    step();
  }

  glide(velocity) {
    let v = clamp(velocity, -.17, .17), last = performance.now();
    // The integral of this exponential decay predicts the final camera angle.
    // Request it at pointer-up, while the animation is still in progress.
    this.landing = wrap(Math.round(this.yaw + 135 * (v - Math.sign(v) * .003)));
    this.plan();
    const advance = now => {
      const dt = clamp(now-last, 0, 40);
      last = now;
      const decay = Math.exp(-dt / 135);
      this.turn(this.yaw + v * 135 * (1-decay), this.pitch);
      v *= decay;
      if (Math.abs(v) > .003) this.raf = requestAnimationFrame(advance);
      else this.finishTurn();
    };
    this.raf = requestAnimationFrame(advance);
  }

  magnify(value) {
    this.zoom = clamp(value, 1, 2.5);
    this.lens.style.transform = "scale(" + this.zoom + ")";
    this.inc.disabled = this.zoom >= 2.5;
    this.dec.disabled = this.zoom === 1;
    this.reset.disabled = this.centered && this.zoom === 1;
    this.view.classList.toggle("used", !this.reset.disabled);
  }

  turn(yaw, pitch) {
    const delta = yaw - this.yaw;
    this.yaw = yaw === count ? count : wrap(yaw);
    this.pitch = clamp(pitch, -tiltLimit, tiltLimit);
    const frame = wrap(Math.round(this.yaw)), tilt = Math.round(this.pitch);
    if (this.frame === frame && this.tilt === tilt && Number(this.slider.value) === Math.round(this.yaw)) return;
    if (delta) this.direction = Math.sign(delta);
    if (this.tilt !== undefined && this.tilt !== tilt) this.vertical = Math.sign(tilt - this.tilt);
    this.frame = frame;
    this.tilt = tilt;
    this.centered = frame === center && !tilt;
    this.slider.value = Math.round(this.yaw);
    this.slider.setAttribute("aria-valuetext", (frame-center) * 2 + "° horizontal, " + tilt * 3 + "° tilt");
    this.reset.disabled = this.centered && this.zoom === 1;
    this.view.classList.toggle("used", !this.reset.disabled || this.spinning);
    clearTimeout(this.refineTimer);
    this.settled = this.centered && this.landing == null;
    if (!this.settled && !this.spinning && this.landing == null) {
      this.refineTimer = setTimeout(() => this.finishTurn(), 36);
    }
    this.queuePaint(true);
  }

  queuePaint(replan = false) {
    this.replan ||= replan;
    if (this.paintFrame != null || !this.isConnected) return;
    this.paintFrame = requestAnimationFrame(() => {
      this.paintFrame = null;
      if (this.replan) this.plan();
      this.replan = false;
      this.paint();
    });
  }

  // Network and decode completions only schedule a repaint. Always sample the
  // latest pose, and never replace a displayed pose with a more distant one.
  paint() {
    const {frame, tilt} = this;
    const hd = detail(frame, tilt);
    const target = pose(frame, tilt);
    const {images, failed} = this.cache;
    this.error.hidden = true;
    let key, id;
    if (this.centered) {
      this.sheet.hidden = true;
      this.drawn = null;
    } else if (images.has(hd) || (this.drawn?.key === hd && this.drawn.id === target)) {
      key = hd;
      id = target;
    } else {
      key = id = closest(images, frame, tilt);
      if (id === undefined && this.drawn?.id !== target) {
        if (failed.has(hd)) {
          this.error.hidden = false;
          this.loading.hidden = true;
          clearTimeout(this.loadingTimer);
          this.loadingTimer = null;
        } else if (!this.loadingTimer) {
          this.loadingTimer = setTimeout(() => { this.loading.hidden = false; }, 230);
        }
        return;
      }
    }
    clearTimeout(this.loadingTimer);
    this.loadingTimer = null;
    this.loading.hidden = true;
    if (id === undefined || (this.drawn?.key === key && this.drawn.id === id)) return;
    if (key !== hd && this.drawn && distance(this.drawn.id, frame, tilt) <= distance(id, frame, tilt)) return;
    const cell = key === hd ? frame % cells : 0;
    const {width, height} = this.sheet;
    this.context.drawImage(images.get(key), cell % columns * width, Math.floor(cell / columns) * height,
      width, height, 0, 0, width, height);
    this.drawn = {id, key};
    this.sheet.hidden = false;
  }
}

if (!customElements.get("demo-scenes")) customElements.define("demo-scenes", SceneViewer);
