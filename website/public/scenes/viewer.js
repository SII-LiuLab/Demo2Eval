const scenes = {
  yam: { platform: "YAM", task: "Block stacking", alt: "Two YAM arms and three wooden blocks on a worktable." },
  droid: { platform: "DROID", task: "Donut transfer", alt: "A robot arm beside a donut and an orange plate." },
};

const count = 180, center = count / 2, tiltLimit = 5;
const wrap = n => ((n % count) + count) % count;
const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
const asset = file => new URL(file + (file.endsWith("/poster.webp") ? "" : file.endsWith(".bin") ? "?v=14" : "?v=11"), import.meta.url).href;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const compact = (navigator.deviceMemory || 8) <= 4 || matchMedia("(pointer: coarse)").matches;
const pose = (frame, tilt) => (tilt + tiltLimit) * count + wrap(frame);
const totalFrames = count * (2 * tiltLimit + 1);
// One complete 2° orbit at eye level. The other six elevations use 4°
// headings. Keep the exact front view at every height in the first pack.
const tilts = [-5, -3, -1, 0, 1, 3, 5];
const snapTilt = pitch => {
  const t = Math.abs(pitch);
  return t < .5 ? 0 : Math.sign(pitch) * (t < 2 ? 1 : t < 4 ? 3 : 5);
};
const start = {name: "open", size: 40};
const sweep = {name: "sweep", size: 58};
const levels = new Map(tilts.map(tilt => [tilt, tilt
  ? {name: "tilt-" + (tiltLimit + tilt), size: 89}
  : {name: "fine", size: 88}]));
let activeViewer;

function packFor(id) {
  const frame = id % count, tilt = Math.floor(id / count) - tiltLimit;
  if (!levels.has(tilt)) return null;
  if (tilt) return frame === center ? start : frame % 2 ? null : levels.get(tilt);
  if (frame % 6 === 0 || Math.abs(frame - center) <= 2) return start;
  return frame % 2 ? levels.get(0) : sweep;
}

// Each record contains a little-endian 16-bit pose index and a native WebP.
// Validate the entire pack before publishing it so retries stay atomic.
function unpack(bytes, pack, frames) {
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const batch = new Map();
  let pos = 0;
  while (pos < bytes.length) {
    const id = data.getUint16(pos, true);
    const end = pos + 10 + data.getUint32(pos + 6, true);
    if (packFor(id) !== pack || frames[id] || batch.has(id) || end > bytes.length ||
        data.getUint32(pos + 2) !== 0x52494646 || data.getUint32(pos + 10) !== 0x57454250 ||
        data.getUint16(pos + 28, true) !== 896 || data.getUint16(pos + 30, true) !== 504) {
      throw new Error("Invalid camera pack");
    }
    batch.set(id, bytes.subarray(pos + 2, end));
    pos = end;
  }
  if (batch.size !== pack.size) throw new Error("Incomplete camera pack");
  for (const [id, frame] of batch) frames[id] = frame;
  return batch.keys();
}

async function decodeWebP(bytes) {
  const blob = new Blob([bytes], {type: "image/webp"});
  if (typeof createImageBitmap === "function") {
    try { return await createImageBitmap(blob); } catch { /* Use the image element decoder. */ }
  }
  const image = new Image();
  image.src = URL.createObjectURL(blob);
  try {
    await image.decode();
    return image;
  } finally { URL.revokeObjectURL(image.src); }
}

// Keep downloaded views compressed. Only the small neighborhood
// under the pointer is decoded, avoiding several GiB of raw pixel storage.
class FrameCache {
  constructor(scene, invalidate, onPack) {
    this.scene = scene;
    this.invalidate = invalidate;
    this.onPack = onPack;
    this.frames = new Array(totalFrames);
    this.available = [];
    this.substitutes = new Map();
    this.complete = new Set();
    this.failed = new Set();
    this.requests = new Map();
    this.images = new Map();
    this.decoding = new Set();
    this.wanted = [];
    this.limit = 8;
  }

  pause() {
    for (const controller of this.requests.values()) controller.abort();
    this.requests.clear();
  }

  async download(pack, progress) {
    if (this.disposed || this.complete.has(pack) || this.failed.has(pack) || this.requests.has(pack)) return;
    const controller = new AbortController();
    this.requests.set(pack, controller);
    const { signal } = controller;
    for (let attempt = 0; attempt < 2; attempt++) {
      const timer = setTimeout(() => controller.abort(), 30000);
      try {
        const response = await fetch(asset(this.scene + "/angles/" + pack.name + ".bin"), {
          signal, cache: attempt ? "reload" : "force-cache", priority: "low"
        });
        if (!response.ok) throw new Error("Camera pack unavailable");
        const length = Number(response.headers.get("content-length"));
        let bytes;
        if (progress && length > 0 && length < 5000000 && !response.headers.get("content-encoding") && response.body?.getReader) {
          bytes = new Uint8Array(length);
          const reader = response.body.getReader();
          let offset = 0;
          for (;;) {
            const {done, value} = await reader.read();
            if (done) break;
            if (signal.aborted) break;
            bytes.set(value, offset);
            offset += value.length;
            progress(Math.min(99, Math.floor(100 * offset / length)));
          }
          if (offset !== length) throw new Error("Incomplete response");
        } else bytes = new Uint8Array(await response.arrayBuffer());
        if (signal.aborted) break;
        this.available.push(...unpack(bytes, pack, this.frames));
        this.substitutes.clear();
        this.complete.add(pack);
        break;
      } catch {
        if (signal.aborted || navigator.onLine === false) break;
      } finally {
        clearTimeout(timer);
      }
    }
    // A pause drops ownership immediately, including on a quick return.
    if (this.requests.get(pack) !== controller) return;
    this.requests.delete(pack);
    if (!this.complete.has(pack)) this.failed.add(pack);
    this.onPack();
  }

  fill(tilt) {
    // A horizontal spin never starts a tilt download. While the pointer
    // crosses elevations, use the sweep and wait for a stable destination.
    const limit = navigator.connection?.saveData ? 1 : 2;
    const level = levels.get(tilt);
    const wanted = tilt ? [level, sweep] : [sweep, level];
    for (const pack of wanted) {
      if (!pack || this.requests.size >= limit) break;
      if (!this.complete.has(pack) && !this.requests.has(pack) && !this.failed.has(pack)) this.download(pack);
    }
  }

  // Cache the nearest native view until the requested elevation arrives.
  // The index is invalidated as a unit whenever new camera poses arrive.
  nearest(id) {
    if (this.frames[id]) return id;
    if (this.substitutes.has(id)) return this.substitutes.get(id);
    const frame = id % count, tilt = Math.floor(id / count) - tiltLimit;
    let best = Infinity, closest;
    for (const key of this.available) {
      const d = distance(key, frame, tilt);
      if (d < best) { best = d; closest = key; }
    }
    this.substitutes.set(id, closest);
    return closest;
  }

  focus(frame, tilt, stride, vertical, active) {
    const target = pose(frame, tilt);
    const next = [target];
    const sign = Math.sign(stride) * (tilt ? 2 : 1);
    if (active) {
      for (const offset of [stride, stride * 2, sign, -sign, 2 * sign, 3 * sign, -2 * sign, 4 * sign]) {
        next.push(pose(frame + offset, tilt));
      }
      const i = tilts.indexOf(tilt);
      for (const t of [tilts[i + vertical], tilts[i - vertical]]) {
        if (t !== undefined) next.push(pose(frame, t), pose(frame + stride, t));
      }
    } else {
      next.push(pose(frame - 1, tilt), pose(frame + 1, tilt), pose(frame - 3, tilt), pose(frame + 3, tilt));
    }
    this.limit = active ? (compact ? 18 : 40) : 8;
    this.wanted = [...new Set(next.map(id => this.nearest(id)))];
    for (let i = this.wanted.length - 1; i >= 0; i--) {
      const id = this.wanted[i], image = this.images.get(id);
      if (image) { this.images.delete(id); this.images.set(id, image); }
    }
    this.trim();
    this.pump();
  }

  trim() {
    for (const [id, image] of this.images) {
      if (this.images.size <= this.limit) break;
      if (this.wanted.includes(id)) continue;
      image.close?.();
      this.images.delete(id);
    }
  }

  pump() {
    // Leave one decode slot for a sudden pointer reversal. Never queue a
    // sequence of obsolete poses behind the current one.
    for (const id of this.wanted) {
      if (this.decoding.size >= (id === this.wanted[0] ? 3 : 2)) break;
      if (!this.images.has(id) && !this.decoding.has(id)) this.decode(id);
    }
  }

  async decode(id) {
    this.decoding.add(id);
    try {
      const image = await decodeWebP(this.frames[id]);
      if (!this.wanted.length || this.disposed) image.close?.();
      else {
        this.images.set(id, image);
        this.trim();
        if (!this.images.has(this.wanted[0]) || id === this.wanted[0]) this.invalidate();
      }
    } catch {
      const current = this.wanted[0] === id;
      this.wanted = this.wanted.filter(key => key !== id);
      if (current) this.invalidate(true);
    } finally {
      this.decoding.delete(id);
      this.pump();
    }
  }

  rest() {
    this.wanted = [];
    this.limit = 4;
    this.trim();
  }

  dispose() {
    this.disposed = true;
    this.pause();
    this.frames = [];
    this.available = [];
    this.substitutes.clear();
    this.wanted = [];
    this.limit = 0;
    this.trim();
  }
}

function distance(id, frame, tilt) {
  const yaw = Math.abs(id % count - frame);
  return (2 * Math.min(yaw, count - yaw)) ** 2 +
    (3 * (Math.floor(id / count) - tiltLimit - tilt)) ** 2;
}

class SceneViewer extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) { this.observe(); return; }
    const root = this.attachShadow({mode: "open"});
    this.idKey = this.getAttribute("scene");
    const {platform, task, alt} = scenes[this.idKey];
    this.stride = this.vertical = 1;
    this.ready = false;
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
          <span class="loading" role="progressbar" aria-label="Loading ${platform} scene" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">Loading 0%</span>
        </div>
        <div class="controls">
          <button class="spin" type="button">Rotate</button>
          <input aria-label="${platform} camera angle" type="range" min="0" max="${count}" step="1" value="${center}">
          <button class="out" type="button" aria-label="Zoom out on ${platform}">−</button>
          <button class="in" type="button" aria-label="Zoom in on ${platform}">+</button>
          <button class="reset" type="button" aria-label="Reset ${platform} view">Reset</button>
        </div>
        <div class="error" role="status" hidden>The scene could not load. <button class="retry" type="button">Try again</button></div>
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
    this.view.addEventListener("click", () => this.activate());
    const dismiss = () => {
      this.stop();
      this.releaseAll();
      root.insertBefore(figure, dialog);
      this.removeAttribute("expanded");
      this.style.removeProperty("min-height");
      expand.setAttribute("aria-label", "Expand " + platform + " scene");
      expand.querySelector("path").setAttribute("d", "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5");
      expand.focus({preventScroll:true});
      this.updateLoading();
    };
    dialog.addEventListener("close", dismiss);
    dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
    expand.onclick = () => {
      if (dialog.open) { dialog.close(); return; }
      this.stop();
      // Keep the inline card's footprint while the dialog owns its viewer.
      this.style.minHeight = this.getBoundingClientRect().height + "px";
      this.setAttribute("expanded", "");
      dialog.append(figure);
      expand.setAttribute("aria-label", "Close " + platform + " scene");
      expand.querySelector("path").setAttribute("d", "M5 5l14 14M19 5 5 19");
      dialog.showModal();
      this.activate();
      this.updateLoading();
      this.view.focus({preventScroll:true});
    };
    this.slider.oninput = () => { this.activate(); this.stop(); this.turn(Number(this.slider.value), this.pitch); };
    this.reset.onclick = () => { this.stop(); this.magnify(1); this.turn(center, 0); };
    this.spin.onclick = () => this.spinning ? this.stop() : this.rotate();
    this.inc.onclick = () => this.magnify(this.zoom + .25);
    this.dec.onclick = () => this.magnify(this.zoom - .25);
    el(".retry").onclick = () => { this.activate(); this.retry(); };
    this.view.ondblclick = () => this.magnify(this.zoom === 1 ? 1.75 : 1);
    this.view.addEventListener("wheel", e => {
      if (!dialog.open || e.ctrlKey || e.metaKey) return;
      e.preventDefault();
      const pixels = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? this.view.clientHeight : 1);
      this.magnify(this.zoom * Math.exp(-pixels / 540));
    }, { passive: false });
    this.view.onkeydown = e => {
      const jump = e.shiftKey ? 6 : this.tilt ? 2 : 1;
      const level = tilts.indexOf(this.tilt);
      const move = {
        ArrowLeft: () => this.turn(this.yaw - jump, this.pitch),
        ArrowRight: () => this.turn(this.yaw + jump, this.pitch),
        ArrowUp: () => this.turn(this.yaw, tilts[level + 1] ?? this.tilt),
        ArrowDown: () => this.turn(this.yaw, tilts[level - 1] ?? this.tilt),
        "+": () => this.inc.click(), "=": () => this.inc.click(), "-": () => this.dec.click(),
        Home: () => this.reset.click()
      }[e.key];
      if (!move || (!this.ready && e.key.startsWith("Arrow"))) return;
      e.preventDefault();
      this.stop();
      move();
      this.activate();
    };
    this.view.onpointerdown = e => {
      if (!this.ready || e.button || this.pointers.size >= 2) return;
      this.stop();
      if (e.pointerType === "mouse") this.activate();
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
      // Leave ordinary vertical page scrolling to the browser.
      if (!d.moved && !dialog.open && e.pointerType === "touch" && Math.abs(dy) > Math.abs(dx)) return;
      d.moved = true;
      this.view.classList.add("dragging");
      const delta = dx * d.speed;
      const dt = Math.max(8, e.timeStamp - d.t);
      d.v = .36 * d.v + .64 * delta / dt;
      d.t = e.timeStamp;
      d.x = e.clientX;
      d.y = e.clientY;
      this.turn(this.yaw + delta, this.pitch - dy * d.tiltSpeed);
      this.activate();
    };
    this.view.onlostpointercapture = e => {
      if (!this.pointers.delete(e.pointerId)) return;
      if (this.pointers.size) return this.startDrag();
      const d = this.drag;
      this.releaseAll();
      if (d?.moved && !motion.matches && e.timeStamp - d.t < 85 && Math.abs(d.v) > .012) this.glide(d.v);
    };
    this.view.onpointercancel = () => this.releaseAll();
    this.onVisibility = () => {
      if (document.hidden || this.film?.open) this.stop();
      this.updateLoading();
    };
    this.onOnline = () => this.retry();
    this.stop();
    this.magnify(1);
    this.turn(center, 0);
    this.observe();
  }

  observe() {
    this.cache = new FrameCache(this.idKey, failed => {
      if (failed) this.error.hidden = false;
      else this.queuePaint();
    }, () => this.updateLoading());
    this.loading.hidden = false;
    this.slider.disabled = this.spin.disabled = true;
    this.view.setAttribute("aria-busy", "true");
    this.progress(0);
    this.film = document.querySelector("#film-dialog");
    if (this.film) {
      this.overlay = new MutationObserver(this.onVisibility);
      this.overlay.observe(this.film, {attributes: true, attributeFilter: ["open"]});
    }
    document.addEventListener("visibilitychange", this.onVisibility);
    window.addEventListener("online", this.onOnline);
    this.visible = false;
    if (window.IntersectionObserver) {
      this.exposure = new IntersectionObserver(([entry]) => {
        clearTimeout(this.approach);
        if (!entry.isIntersecting) {
          this.visible = false;
          if (!this.dialog.open) this.stop();
          this.updateLoading();
          return;
        }
        // Skip a fly-by when following a chapter link or scrolling quickly.
        this.approach = setTimeout(() => {
          this.visible = true;
          this.updateLoading();
        }, this.ready ? 0 : 120);
      }, {rootMargin: "-54px 0px 0px 0px"});
      this.exposure.observe(this);
    } else {
      // Older engines still need to yield the network when leaving a card.
      this.checkView = () => {
        const box = this.getBoundingClientRect();
        this.visible = box.bottom > 54 && box.top < innerHeight;
        if (!this.visible && !this.dialog.open) this.stop();
        this.updateLoading();
      };
      window.addEventListener("scroll", this.checkView, {passive: true});
      window.addEventListener("resize", this.checkView);
      this.checkView();
    }
  }

  disconnectedCallback() {
    if (activeViewer === this) activeViewer = null;
    this.stop();
    this.releaseAll();
    clearTimeout(this.approach);
    clearTimeout(this.settle);
    this.exposure?.disconnect();
    this.overlay?.disconnect();
    if (this.checkView) {
      window.removeEventListener("scroll", this.checkView);
      window.removeEventListener("resize", this.checkView);
    }
    document.removeEventListener("visibilitychange", this.onVisibility);
    window.removeEventListener("online", this.onOnline);
    cancelAnimationFrame(this.paintFrame);
    this.paintFrame = null;
    this.ready = false;
    this.cache.dispose();
    this.cache = null;
  }

  progress(percent) {
    if (this.percent === percent) return;
    this.percent = percent;
    this.loading.textContent = "Loading " + percent + "%";
    this.loading.setAttribute("aria-valuenow", percent);
    this.loading.style.setProperty("--progress", percent + "%");
  }

  retry() {
    this.cache.failed.clear();
    this.error.hidden = true;
    this.updateLoading();
  }

  updateLoading() {
    const cache = this.cache;
    if (!cache) return;
    if (document.hidden || this.film?.open || (!this.visible && !this.dialog.open)) {
      clearTimeout(this.settle);
      this.pendingTilt = false;
      cache.pause();
      cache.rest();
      return;
    }
    if (!cache.complete.has(start)) {
      const failed = cache.failed.has(start);
      this.loading.hidden = failed;
      this.error.hidden = !failed;
      this.view.setAttribute("aria-busy", String(!failed));
      if (!failed && !cache.requests.size) {
        this.progress(0);
        cache.download(start, value => this.progress(value));
      }
      return;
    }
    if (!this.ready) {
      this.ready = true;
      this.loading.hidden = true;
      this.view.setAttribute("aria-busy", "false");
      this.spin.disabled = this.slider.disabled = false;
    }
    // Only deliberate interaction can start the larger downloads. They
    // belong to one viewer at a time, even when both cards are on screen.
    if (activeViewer === this) cache.fill(this.pendingTilt ? undefined : this.tilt);
    else {
      clearTimeout(this.settle);
      this.pendingTilt = false;
      cache.pause();
    }
    this.error.hidden = !cache.failed.has(sweep) && !cache.failed.has(levels.get(this.tilt));
    this.plan();
    this.queuePaint();
  }

  activate() {
    if (activeViewer === this) return;
    const previous = activeViewer;
    activeViewer = this;
    previous?.stop();
    previous?.updateLoading();
    this.waitForTilt();
    this.updateLoading();
  }

  waitForTilt() {
    clearTimeout(this.settle);
    this.pendingTilt = true;
    this.settle = setTimeout(() => {
      this.pendingTilt = false;
      this.updateLoading();
    }, 120);
  }

  plan() {
    if (!this.ready) return;
    if (document.hidden || this.film?.open || (!this.visible && !this.dialog.open)) {
      this.cache.rest();
      return;
    }
    this.cache.focus(this.frame, this.tilt, this.stride, this.vertical, activeViewer === this || this.spinning);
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
    this.drag = {
      x:e.clientX, y:e.clientY, v:0, t:e.timeStamp, moved:false,
      speed:90 / Math.max(245, this.view.clientWidth * .83) / this.zoom,
      tiltSpeed:12 / Math.max(115, this.view.clientHeight * .75)
    };
  }

  releaseAll() {
    this.pointers.clear();
    this.drag = null;
    this.view.classList.remove("dragging");
  }

  stop() {
    if (this.spinning === false && !this.velocity) return;
    this.spinning = false;
    this.velocity = 0;
    this.spin.textContent = "Rotate";
    this.spin.setAttribute("aria-label", "Rotate " + this.platform + " scene");
  }

  rotate() {
    if (!this.ready) return;
    this.stop();
    this.activate();
    this.spinning = true;
    this.spin.textContent = "Pause";
    this.spin.setAttribute("aria-label", "Pause " + this.platform + " rotation");
    this.lastTime = performance.now();
    this.queuePaint();
  }

  glide(velocity) {
    this.velocity = clamp(velocity, -.17, .17);
    this.lastTime = performance.now();
    this.queuePaint();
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
    const tilt = snapTilt(this.pitch);
    const step = tilt ? 2 : 1;
    const frame = wrap(Math.round(this.yaw / step) * step);
    if (this.frame === frame && this.tilt === tilt && this.sliderStep === Math.round(this.yaw)) return;
    if (delta) this.stride = Math.sign(delta) * clamp(Math.round(Math.abs(delta)), 1, 8);
    if (this.tilt !== undefined && this.tilt !== tilt) {
      this.vertical = Math.sign(tilt - this.tilt);
      if (activeViewer === this) this.waitForTilt();
    }
    this.frame = frame;
    this.tilt = tilt;
    this.centered = frame === center && !tilt;
    this.sliderStep = Math.round(this.yaw);
    this.controlsDirty = true;
    this.plan();
    this.queuePaint();
  }

  queuePaint() {
    if (this.paintFrame != null || !this.isConnected) return;
    this.paintFrame = requestAnimationFrame(now => {
      this.paintFrame = null;
      if (this.spinning || this.velocity) {
        const dt = clamp(now - this.lastTime, 0, 45);
        this.lastTime = now;
        if (this.spinning) {
          // Maintain the same angular speed at every elevation.
          this.turn(this.yaw + dt * .03, this.pitch);
        } else {
          const decay = Math.exp(-dt / 135);
          this.turn(this.yaw + this.velocity * 135 * (1 - decay), this.pitch);
          this.velocity *= decay;
          if (Math.abs(this.velocity) <= .003) this.velocity = 0;
        }
        if (this.spinning || this.velocity) this.queuePaint();
      }
      this.paint();
    });
  }

  paint() {
    const {frame, tilt} = this;
    if (this.controlsDirty) {
      this.controlsDirty = false;
      this.slider.value = this.sliderStep;
      this.slider.setAttribute("aria-valuetext", (frame - center) * 2 + "° horizontal, " + tilt * 3 + "° tilt");
      this.reset.disabled = this.centered && this.zoom === 1;
      this.view.classList.toggle("used", !this.reset.disabled || this.spinning);
    }
    if (this.centered) {
      this.sheet.hidden = true;
      this.drawn = null;
      return;
    }
    if (!this.ready) return;
    const images = this.cache.images;
    const target = this.cache.nearest(pose(frame, tilt));
    if (this.drawn === target) return;
    let id = target;
    if (!images.has(id)) {
      // On a large jump draw the closest decoded view, only if it advances
      // toward the pointer. A late decode must never rewind the camera.
      let best = this.drawn == null ? Infinity : distance(this.drawn, frame, tilt);
      for (const key of images.keys()) {
        const d = distance(key, frame, tilt);
        if (d < best) { id = key; best = d; }
      }
      if (id === target) return;
    }
    this.context.drawImage(images.get(id), 0, 0);
    this.drawn = id;
    this.sheet.hidden = false;
  }
}

if (!customElements.get("demo-scenes")) customElements.define("demo-scenes", SceneViewer);
