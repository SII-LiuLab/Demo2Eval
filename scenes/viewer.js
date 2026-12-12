const scenes = {
  yam: { platform: "YAM", task: "Block stacking", alt: "Two YAM arms and three wooden blocks on a worktable." },
  droid: { platform: "DROID", task: "Donut transfer", alt: "A robot arm beside a donut and an orange plate." },
};

// Each sheet contains six adjacent, separately rendered perspectives.
const columns = 3, rows = 2, cells = columns * rows;
const count = 180, center = count / 2, tiltLimit = 5;
const wrap = n => ((n % count) + count) % count;
const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
const asset = file => new URL(file + (file.endsWith("/poster.webp") ? "" : "?v=7"), import.meta.url).href;
const motion = matchMedia("(prefers-reduced-motion: reduce)");

const overview = "motion/overview.webp";
const strip = (tilt, sector) => "motion/row-" + (tilt + tiltLimit) + "-" + sector + ".webp";
function detail(frame, tilt) {
  const folder = tilt ? "tilt-" + (tilt * 3) + "/" : "";
  return folder + "views-" + Math.floor(wrap(frame) / cells) + ".webp";
}
const compact = (navigator.deviceMemory || 8) <= 4 || matchMedia("(pointer: coarse)").matches;
const metered = () => navigator.connection?.saveData || /^(slow-2g|2g|3g)$/.test(navigator.connection?.effectiveType);
let activeViewer;

// Store the whole orbit compressed. Only decode sheets close to the current
// angle: decoding all 330 original sheets would cost over 3 GiB per scene.
class FrameCache {
  constructor(scene, invalidate) {
    this.scene = scene;
    this.invalidate = invalidate;
    this.files = new Map();
    this.images = new Map();
    this.fetching = new Map();
    this.failed = new Set();
    this.wanted = [];
    this.backfill = [];
  }

  plan(wanted, backfill = []) {
    this.wanted = [...new Set(wanted)].slice(0, compact ? 4 : 6);
    this.backfill = backfill;
    this.trim();
    this.pump();
  }

  trim() {
    // Keep one recently used sheet for a reversal, without evicting a
    // visible sheet to make space for a speculative request.
    const limit = this.wanted.length ? Math.min(compact ? 4 : 6, this.wanted.length + 1) : 0;
    for (const [key, image] of this.images) {
      if (this.images.size <= limit) break;
      if (this.wanted.includes(key)) continue;
      this.images.delete(key);
      image.close?.();
    }
    // Retain all 33 small strips, but bound the original-size compressed files.
    if (this.files.size > 16) {
      let detailCount = 0;
      for (const key of [...this.files.keys()].reverse()) {
        if (!key.startsWith("motion/") && ++detailCount > 16 && !this.wanted.includes(key)) {
          this.files.delete(key);
        }
      }
    }
  }

  pump() {
    if (document.hidden || !this.wanted.length) return;
    const parallel = metered() ? 2 : 4;
    for (const key of this.wanted) {
      if (this.failed.has(key) || this.images.has(key)) continue;
      if (this.files.has(key)) {
        if (!this.decoding) this.decode(key, this.files.get(key));
      } else if (!this.fetching.has(key) && this.fetching.size < parallel) {
        this.download(key, "high");
      }
    }
    // Leave two connections free for direct input, even during the full preload.
    if (metered()) return;
    for (const key of this.backfill) {
      if (this.fetching.size >= 2) break;
      if (!this.files.has(key) && !this.fetching.has(key) && !this.failed.has(key)) {
        this.download(key, "low");
      }
    }
  }

  async download(key, priority) {
    const controller = new AbortController();
    this.fetching.set(key, controller);
    try {
      const response = await fetch(asset(this.scene + "/" + key), {
        signal: controller.signal, priority, cache: "force-cache"
      });
      if (!response.ok) throw new Error("View unavailable");
      const blob = await response.blob();
      if (!controller.signal.aborted) this.files.set(key, blob);
    } catch {
      if (!controller.signal.aborted) {
        this.failed.add(key);
        if (this.wanted.includes(key)) this.invalidate();
      }
    } finally {
      if (this.fetching.get(key) === controller) this.fetching.delete(key);
      this.trim();
      this.pump();
    }
  }

  async decode(key, blob) {
    this.decoding = key;
    let url;
    try {
      let image;
      if (typeof createImageBitmap === "function") {
        try { image = await createImageBitmap(blob); } catch { /* Try the native image decoder below. */ }
      }
      if (!image) {
        image = new Image();
        image.src = url = URL.createObjectURL(blob);
        await image.decode();
      }
      if (this.wanted.includes(key)) {
        this.images.set(key, image);
        this.trim();
        this.invalidate();
      } else image.close?.();
    } catch {
      this.files.delete(key);
      this.failed.add(key);
      if (this.wanted.includes(key)) this.invalidate();
    } finally {
      if (url) URL.revokeObjectURL(url);
      this.decoding = null;
      this.pump();
    }
  }

  dispose() {
    this.plan([]);
    for (const request of this.fetching.values()) request.abort();
    this.files.clear();
    this.failed.clear();
  }
}

class SceneViewer extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) { this.observe(); return; }
    const root = this.attachShadow({mode: "open"});
    this.idKey = this.getAttribute("scene");
    const {platform, task, alt} = scenes[this.idKey];
    this.cache = new FrameCache(this.idKey, () => this.queuePaint());
    this.direction = 1;
    this.settled = true;
    this.pointers = new Map();
    this.zoom = 1;
    this.yaw = center;
    this.pitch = 0;
    root.innerHTML = `
      <link rel="stylesheet" href="${asset("viewer.css")}">
      <figure>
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
      if (d?.moved && !motion.matches && e.timeStamp - d.t < 85) this.glide(d.v);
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
    }, {rootMargin: "1000px 0px"});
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

  // A single overview covers the whole sphere on approach. After a gesture,
  // fill the 33 compressed motion strips for this scene, nearest tilt first.
  preloadOrder(sector) {
    const id = this.tilt * 3 + sector;
    if (id !== this.preloadId) {
      this.preloadId = id;
      const order = [];
      for (let d = 0; d <= tiltLimit * 2; d++) {
        for (const tilt of d ? [this.tilt + d, this.tilt - d] : [this.tilt]) {
          if (Math.abs(tilt) > tiltLimit) continue;
          for (const offset of [0, this.direction, -this.direction]) {
            order.push(strip(tilt, (sector + offset + 3) % 3));
          }
        }
      }
      this.order = order;
    }
    return this.order;
  }

  plan() {
    const active = activeViewer === this || this.spinning;
    if (!this.isConnected || document.hidden || (!this.near && !this.dialog.open)) {
      this.cache.plan([]);
      return;
    }
    const sector = Math.floor(this.frame / 60);
    const hd = detail(this.frame, this.tilt);
    if (!active) {
      const wanted = metered() ? [] : [overview];
      if (this.visible && this.warmed && !metered()) wanted.push(strip(this.tilt, sector));
      if (!this.centered && this.settled && this.drawn !== hd + ":" + this.frame % cells) wanted.unshift(hd);
      this.cache.plan(wanted);
      return;
    }
    const wanted = [overview, strip(this.tilt, sector)];
    const still = this.settled || this.spinning;
    if (still || this.cache.files.has(hd)) wanted.unshift(hd);
    const fill = (this.visible || this.dialog.open) && !metered();
    if (fill) {
      const local = this.frame % 60;
      if (local < 16 || local > 43) wanted.push(strip(this.tilt, (sector + (local < 16 ? 2 : 1)) % 3));
      if (still) {
        wanted.push(detail(this.frame + this.direction * cells, this.tilt));
        wanted.push(detail(this.frame - this.direction * cells, this.tilt));
      }
      if (this.vertical) {
        const next = this.tilt + this.vertical;
        if (Math.abs(next) <= tiltLimit) wanted.push(strip(next, sector));
      }
    }
    this.cache.plan(wanted, fill && activeViewer === this ? this.preloadOrder(sector) : []);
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

  stop() {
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
    const advance = now => {
      const dt = clamp(now-last, 0, 40);
      last = now;
      const decay = Math.exp(-dt / 135);
      this.turn(this.yaw + v * 135 * (1-decay), this.pitch);
      v *= decay;
      if (Math.abs(v) > .003) this.raf = requestAnimationFrame(advance);
    };
    if (Math.abs(v) > .012) this.raf = requestAnimationFrame(advance);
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
    this.settled = this.centered || this.spinning;
    if (!this.settled) {
      this.refineTimer = setTimeout(() => {
        this.settled = true;
        this.plan();
        this.queuePaint();
      }, 90);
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

  // Only the latest pose is sampled. Fetch/decode completions never write
  // directly to the canvas, even if the pointer has since changed direction.
  paint() {
    const {frame, tilt} = this;
    const hd = detail(frame, tilt);
    const row = strip(tilt, Math.floor(frame / 60));
    const images = this.cache.images;
    this.error.hidden = true;
    let key, cell, cols, lines;
    if (this.centered) {
      this.sheet.hidden = true;
      this.drawn = null;
    } else if (images.has(hd) || this.drawn === hd + ":" + frame % cells) {
      // A released sheet can still be on the canvas. Don't downgrade that frame.
      key = hd; cell = frame % cells; cols = columns; lines = rows;
    } else if (images.has(row)) {
      key = row; cell = frame % 60; cols = 10; lines = 6;
    } else if (images.has(overview)) {
      // The overview samples every third yaw at tilts -5, -2, 0, 2, 5.
      const band = tilt < -3 ? 0 : tilt < -1 ? 1 : tilt < 2 ? 2 : tilt < 4 ? 3 : 4;
      key = overview; cell = 60 * band + Math.round(frame / 3) % 60; cols = 15; lines = 20;
    } else {
      if (this.cache.failed.has(hd) && this.cache.failed.has(row)) {
        this.error.hidden = false;
        this.loading.hidden = true;
        clearTimeout(this.loadingTimer);
        this.loadingTimer = null;
      } else if (!this.loadingTimer) {
        this.loadingTimer = setTimeout(() => { this.loading.hidden = false; }, 230);
      }
      return;
    }
    clearTimeout(this.loadingTimer);
    this.loadingTimer = null;
    this.loading.hidden = true;
    if (!key || this.drawn === key + ":" + cell) return;
    const image = images.get(key);
    const w = image.width / cols, h = image.height / lines;
    this.context.drawImage(image, (cell % cols) * w, Math.floor(cell / cols) * h, w, h,
      0, 0, this.sheet.width, this.sheet.height);
    this.drawn = key + ":" + cell;
    this.sheet.hidden = false;
  }
}

if (!customElements.get("demo-scenes")) customElements.define("demo-scenes", SceneViewer);
