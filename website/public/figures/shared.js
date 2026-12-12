const stylesheet = new URL("./research.css?v=7", import.meta.url);

export function renderFigure(host, contents) {
  const root = host.shadowRoot || host.attachShadow({ mode: "open" });
  root.innerHTML = `<link rel="stylesheet" href="${stylesheet}">${contents}`;
  return root;
}

export function modePicker(legend) {
  return `<fieldset class="mode-picker">
    <legend class="sr-only">${legend}</legend>
    <label><input type="radio" name="mode" value="sync"><span>Sync</span></label>
    <label><input type="radio" name="mode" value="async" checked><span>Async</span></label>
  </fieldset>`;
}

export function clamp(value, low = 0, high = 1) {
  return Math.min(high, Math.max(low, value));
}

// Draw in CSS pixels so labels and hit targets keep their size on narrow screens.
export function watchWidth(element, draw) {
  let previousWidth = 0;
  function resize() {
    const width = Math.round(element.getBoundingClientRect().width);
    if (width > 0 && width !== previousWidth) {
      previousWidth = width;
      draw(width);
    }
  }
  resize();
  if (!("ResizeObserver" in window)) {
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }
  const observer = new ResizeObserver(resize);
  observer.observe(element);
  return () => observer.disconnect();
}

// Native page scrolling drives only the plot currently crossing the viewport.
export function watchProgress(element, update) {
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  if (!("IntersectionObserver" in window)) {
    update(1);
    return () => {};
  }
  let frame = 0;
  let visible = false;
  function read() {
    frame = 0;
    const height = window.innerHeight;
    const top = element.getBoundingClientRect().top;
    const progress = clamp((height * 0.90 - top) / (height * 0.62));
    update(progress * progress * (3 - 2 * progress));
  }
  function queue() {
    if (!frame) frame = requestAnimationFrame(read);
  }
  function detach() {
    window.removeEventListener("scroll", queue);
    window.removeEventListener("resize", queue);
    cancelAnimationFrame(frame);
    frame = 0;
  }
  function sync() {
    detach();
    if (motion.matches) {
      update(1);
    } else if (visible) {
      window.addEventListener("scroll", queue, { passive: true });
      window.addEventListener("resize", queue);
      queue();
    } else if (element.getBoundingClientRect().bottom < 0) {
      update(1);
    }
  }
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  });
  observer.observe(element);
  motion.addEventListener("change", sync);
  return () => {
    detach();
    observer.disconnect();
    motion.removeEventListener("change", sync);
  };
}
