const scenes = {
  yam: { platform: "YAM", task: "Block stacking", alt: "Two YAM arms and three wooden blocks on a worktable." },
  droid: { platform: "DROID", task: "Donut transfer", alt: "A robot arm beside a donut and an orange plate." },
};

// Each sheet contains six adjacent, separately rendered perspectives.
const columns = 3, rows = 2, cells = columns * rows;
const count = 180, center = count / 2, tiltLimit = 5;
const wrap = n => ((n % count) + count) % count;
const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
const asset = file => new URL(file + "?v=7", import.meta.url).href;
const motion = matchMedia("(prefers-reduced-motion: reduce)");

class SceneViewer extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) return;
    const root = this.attachShadow({mode: "open"});
    this.idKey = this.getAttribute("scene");
    const {platform, task, alt} = scenes[this.idKey];
    this.cache = new Map();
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
            <div class="sheet" aria-hidden="true" hidden></div>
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
    this.slider = el("input");
    this.reset = el(".reset");
    this.spin = el(".spin");
    this.loading = el(".loading");
    this.error = el(".error");
    this.inc = el(".in");
    this.dec = el(".out");
    const dialog = el("dialog"), figure = el("figure"), expand = el(".expand");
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
    this.slider.oninput = () => { this.stop(); this.turn(Number(this.slider.value), this.pitch); };
    this.reset.onclick = () => { this.stop(); this.magnify(1); this.turn(center, 0); };
    this.spin.onclick = () => this.spinning ? this.stop() : this.rotate();
    this.inc.onclick = () => this.magnify(this.zoom + .25);
    this.dec.onclick = () => this.magnify(this.zoom - .25);
    el(".retry").onclick = () => this.paint();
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
        this.magnify(this.pinch.zoom * this.span() / this.pinch.span);
        return;
      }
      const d = this.drag;
      const dx = e.clientX - d.x, dy = e.clientY - d.y;
      if (!d.moved && Math.hypot(dx,dy) < 4) return;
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
    this.exposure = window.IntersectionObserver && new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && !dialog.open) this.stop();
    });
    this.exposure?.observe(this);
    this.onVisibility = () => { if (document.hidden) this.stop(); };
    document.addEventListener("visibilitychange", this.onVisibility);
    this.stop();
    this.magnify(1);
    this.turn(center, 0);
  }

  disconnectedCallback() {
    this.stop();
    this.exposure?.disconnect();
    document.removeEventListener("visibilitychange", this.onVisibility);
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
    this.spinning = true;
    this.spin.textContent = "Pause";
    this.spin.setAttribute("aria-label", "Pause " + this.platform + " rotation");
    const step = () => {
      if (!this.error.hidden) return this.stop();
      if (!this.request) this.turn(this.yaw + 1, this.pitch);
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
    this.yaw = yaw === count ? count : wrap(yaw);
    this.pitch = clamp(pitch, -tiltLimit, tiltLimit);
    const frame = wrap(Math.round(this.yaw)), tilt = Math.round(this.pitch);
    if (this.frame === frame && this.tilt === tilt && Number(this.slider.value) === Math.round(this.yaw)) return;
    this.frame = frame;
    this.tilt = tilt;
    this.centered = frame === center && !tilt;
    this.slider.value = Math.round(this.yaw);
    this.slider.setAttribute("aria-valuetext", (frame-center) * 2 + "° horizontal, " + tilt * 3 + "° tilt");
    this.reset.disabled = this.centered && this.zoom === 1;
    this.view.classList.toggle("used", !this.reset.disabled || this.spinning);
    this.paint();
  }

  sheetPath() {
    const folder = this.tilt ? "tilt-" + (this.tilt * 3) + "/" : "";
    return folder + "views-" + Math.floor(this.frame / cells) + ".webp";
  }

  paint() {
    this.error.hidden = true;
    if (this.centered) {
      this.sheet.hidden = true;
      this.loading.hidden = true;
      return;
    }
    const chunk = this.sheetPath();
    const cached = this.cache.get(chunk);
    if (cached) {
      const cell = this.frame % cells;
      this.sheet.style.backgroundImage = 'url("' + cached.src + '")';
      this.sheet.style.backgroundPosition = (cell % columns) * 50 + "% " + Math.floor(cell / columns) * 100 + "%";
      this.sheet.hidden = false;
      this.loading.hidden = true;
    } else if (!this.request) this.load(chunk);
  }

  async load(chunk) {
    // Only the newest requested pose can be painted, even after a long flick.
    this.request = chunk;
    const timer = setTimeout(() => {
      if (!this.centered && !this.cache.has(this.sheetPath())) this.loading.hidden = false;
    }, 230);
    const image = new Image();
    try {
      image.src = asset(this.idKey + "/" + chunk);
      await image.decode();
      if (this.cache.size >= 4) this.cache.delete(this.cache.keys().next().value);
      this.cache.set(chunk, image);
    } catch {
      if (!this.centered && this.sheetPath() === chunk) this.error.hidden = false;
    } finally {
      clearTimeout(timer);
      this.request = null;
      this.loading.hidden = true;
      if (this.error.hidden) this.paint();
    }
  }
}

if (!customElements.get("demo-scenes")) customElements.define("demo-scenes", SceneViewer);
