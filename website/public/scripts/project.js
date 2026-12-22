const motion = matchMedia("(prefers-reduced-motion: reduce)");
const cap = (n, min = 0, max = 1) => Math.min(max, Math.max(min, n));
const ease = value => { const u = cap(value); return u * u * (3 - 2 * u); };

function onApproach(element, load, margin = "180px") {
  if (!("IntersectionObserver" in window)) { load(element); return; }
  const observer = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    observer.disconnect();
    load(element);
  }, { rootMargin: margin });
  observer.observe(element);
}

function bottleRollout(opening, mobile) {
  const movie = opening.querySelector("#rollout");
  const panel = opening.querySelector(".rollout-controls");
  const toggle = panel.querySelector(".rollout-toggle");
  const rate = panel.querySelector(".rollout-rate");
  const slider = panel.querySelector("input");
  const clock = panel.querySelector("output");
  const title = opening.querySelector(".stage-note strong");
  const label = opening.querySelector("#stage-label");
  // The first output frame after each bottle center passes below the bucket rim.
  const entries = [76, 157, 232, 304];
  let placed = -1;
  let suspended = false;
  let active = false;
  let speed = 3;
  let portrait;
  let tick;
  function time() {
    const value = Math.min(Number(slider.max), movie.currentTime || 0);
    slider.value = value;
    slider.setAttribute("aria-valuetext", value.toFixed(2) + " seconds");
    if (!active) return;
    const n = entries.filter(frame => value * 12 >= frame).length;
    if (n !== placed) {
      placed = n;
      title.textContent = n === 4 ? "All four bottles placed." : "Place all four bottles.";
      clock.value = n + " / 4";
      clock.setAttribute("aria-label", n + " of 4 bottles placed");
      opening.classList.toggle("trial-complete", n === 4);
      label.textContent = n === 4 ? "Trial complete" : "One simulated trial";
    }
  }
  function update() {
    time();
    if (!movie.paused && !movie.ended) tick = requestAnimationFrame(update);
  }
  function playback() {
    const stopped = movie.paused || movie.ended;
    toggle.setAttribute("aria-label", movie.ended ? "Replay bottle rollout" : stopped ? "Play bottle rollout" : "Pause bottle rollout");
    toggle.querySelector("use").setAttribute("href", stopped ? "#play" : "#pause");
    cancelAnimationFrame(tick);
    update();
  }
  function play() {
    if (movie.error) { placed = -1; movie.load(); }
    if (movie.ended) movie.currentTime = 0;
    movie.muted = true;
    movie.playbackRate = speed;
    movie.play().catch(playback);
  }
  function togglePlay() {
    if (movie.paused) play();
    else movie.pause();
  }
  toggle.addEventListener("click", togglePlay);
  movie.addEventListener("click", togglePlay);
  for (const name of ["play", "pause", "ended"]) movie.addEventListener(name, playback);
  movie.addEventListener("seeked", time);
  movie.addEventListener("error", () => {
    opening.querySelector("#stage-label").textContent = "Video unavailable · Retry";
    movie.classList.remove("ready");
    cancelAnimationFrame(tick);
  });
  movie.addEventListener("loadeddata", () => movie.classList.add("ready"));
  rate.addEventListener("click", () => {
    speed = speed === 3 ? 1 : 3;
    movie.defaultPlaybackRate = movie.playbackRate = speed;
    rate.textContent = speed + "×";
    rate.title = speed === 3 ? "Play at original speed" : "Play at 3× speed";
    rate.setAttribute("aria-label", rate.title);
  });
  slider.addEventListener("input", () => {
    movie.pause();
    movie.currentTime = Number(slider.value);
    time();
  });
  function prepare() {
    if (portrait === mobile.matches) return;
    movie.classList.remove("ready");
    portrait = mobile.matches;
    movie.defaultPlaybackRate = speed;
    movie.preload = "auto";
    movie.src = "media/build/rollout" + (portrait ? "-mobile" : "") + ".mp4";
  }
  function present(show, restart = false, leaving = false) {
    // Stop the transport while the last half of the workcell leaves the page.
    // Keep the frame in place until the section is fully out of view.
    if (show && leaving) {
      if (active && !movie.paused) { suspended = true; movie.pause(); }
      return;
    }
    if (suspended && show && active) { suspended = false; play(); }
    if (active === show && (!show || (portrait === mobile.matches && !restart))) return;
    const switching = active && show && portrait !== mobile.matches;
    active = show;
    panel.hidden = !show;
    opening.classList.toggle("playing-rollout", show);
    placed = -1;
    suspended = false;
    if (!show) {
      opening.classList.remove("trial-complete");
      movie.pause();
      return;
    }
    if (portrait !== mobile.matches) {
      const saved = movie.currentTime;
      const resume = !movie.paused;
      prepare();
      if (switching) {
        movie.currentTime = saved;
        if (!resume) { movie.load(); movie.currentTime = saved; return; }
      }
    }
    // Scrolling enters at the approach to the first grasp. The Eval button
    // always replays from the start, including the initial reach.
    if (!switching) movie.currentTime = restart || motion.matches ? 0 : 3.1;
    time();
    if (!motion.matches || restart || switching) play();
  }
  return { present, prepare };
}

function setupWorkcell() {
  const opening = document.querySelector(".opening");
  const mast = opening.querySelector(".masthead");
  const nav = document.querySelector(".site-nav");
  const rail = opening.querySelector(".stage-rail");
  const layers = opening.querySelector(".build-layers");
  const group = opening.querySelector(".layer-picker");
  const buttons = [...group.querySelectorAll("button")];
  const label = opening.querySelector("#stage-label");
  const note = opening.querySelector(".stage-note");
  const svg = layers.querySelector(".traces");
  const mobile = matchMedia(layers.querySelector("source").media);
  const { present: rollout, prepare } = bottleRollout(opening, mobile);
  const cover = layers.querySelector(".cover-layer img");
  cover.addEventListener("load", schedule);
  cover.addEventListener("error", schedule);
  const names = ["samples", "geometry", "materials", "replay"];
  const captions = [
    ["From one demonstration.", "The first points trace the workcell."],
    ["The scene takes shape.", "Surfaces connect the points."],
    ["The workcell comes into focus.", "Wood, plastic and clear bottles."],
    ["Follow the demonstration.", "Two grippers trace their paths."],
    ["Place all four bottles.", "One simulated trial"],
  ];
  // Leave a short resting interval between sweeps, including at the last pose.
  const stops = [.105, .24, .375, .535, .65];
  const states = new Map();
  let pinned, navHeight, mastHeight, travel, lift;
  let manual = location.hash === "#eval" ? stops[4] : 0;
  window.addEventListener("hashchange", () => {
    if (location.hash === "#eval" || location.hash === "#top") {
      manual = location.hash === "#eval" ? stops[4] : 0;
      schedule();
    }
  });
  let queued = false;
  let inView = true;
  let selected = -2;
  let trace = null;

  function fetchLayer(index) {
    if (states.has(index)) return states.get(index);
    const picture = document.createElement("picture");
    picture.className = "build-layer blend-layer";
    picture.dataset.representation = names[index];
    picture.setAttribute("aria-hidden", "true");
    const source = document.createElement("source");
    source.media = mobile.media;
    source.srcset = "media/build/" + names[index] + "-mobile.webp?v=7";
    const img = new Image();
    img.alt = "";
    img.fetchPriority = "high";
    img.decoding = "async";
    const state = { picture, ready: false };
    states.set(index, state);
    picture.append(source, img);
    layers.append(picture);
    img.onload = () => { state.ready = true; schedule(); };
    img.onerror = () => { state.failed = true; schedule(); };
    img.src = "media/build/" + names[index] + ".webp?v=7";
    return state;
  }

  function loadTrace() {
    const small = mobile.matches;
    if (trace?.small === small) return;
    const state = trace = { small };
    fetch("media/build/trace" + (small ? "-mobile" : "") + ".json?v=7")
      .then(response => response.json()).then(({ size, samples }) => {
        if (trace !== state) return;
        svg.setAttribute("viewBox", "0 0 " + size.join(" "));
        svg.innerHTML = ["right", "left"].map(side =>
          '<g class="' + side + '"><path/><path/><circle r="7"/></g>').join("");
        state.arms = [...svg.children].map(arm => {
          const points = samples[arm.getAttribute("class")];
          const ticks = [];
          for (let at = Math.ceil(points[0][0] * 2) / 2; at < points.at(-1)[0]; at += .5) {
            const [t, x, y] = points.reduce((a,b) => Math.abs(a[0]-at) < Math.abs(b[0]-at) ? a : b);
            const dot = document.createElementNS(svg.namespaceURI, "circle");
            dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", 5.5);
            arm.append(dot);
            ticks.push({ dot, t });
          }
          return { arm, points, ticks };
        });
        schedule();
      }).catch(() => { state.failed = true; schedule(); });
  }

  function tracePaths(progress) {
    const hidden = !progress || !trace?.arms;
    svg.toggleAttribute("hidden", hidden);
    if (hidden) return;
    trace.arms.forEach(({ arm, points, ticks }, i) => {
      // The two disjoint reaches are shown in recording order. Interpolate
      // between neighbouring feedback samples, independent of frame rate.
      const u = cap(2 * progress - i);
      arm.style.display = u === 0 ? "none" : "";
      if (!u) return;
      const t = (1-u) * points[0][0] + u * points.at(-1)[0];
      let j = 1;
      while (j < points.length - 1 && points[j][0] < t) j++;
      const [ta, ax, ay] = points[j-1], [tb, bx, by] = points[j];
      const f = (t - ta) / (tb - ta);
      const x = ax + (bx-ax)*f, y = ay + (by-ay)*f;
      const d = "M" + points.slice(0, j).map(p => p[1] + "," + p[2]).join("L") + "L" + x + "," + y;
      arm.children[0].setAttribute("d", d);
      arm.children[1].setAttribute("d", d);
      arm.children[2].setAttribute("cx", x);
      arm.children[2].setAttribute("cy", y);
      for (const { dot, t: tick } of ticks) dot.style.display = tick <= t ? "" : "none";
    });
  }

  function status(index) {
    if (selected === index) return;
    selected = index;
    label.textContent = index < 0 ? (pinned ? "Scroll to reconstruct" : "Choose a layer") : captions[index][0];
    if (index === 4) label.textContent = captions[4][1];
    if (index >= 0) {
      note.firstElementChild.textContent = captions[index][0];
      note.lastElementChild.textContent = captions[index][1];
      if (index === 3) note.lastElementChild.innerHTML =
        '<b>Right gripper</b> <b>Left gripper</b>';
    }
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
  }

  function reveal(p) {
    if (p === 0) {
      for (const state of states.values()) state.picture.style.opacity = "0";
      tracePaths(0);
      status(-1);
      return;
    }
    let index = stops.findIndex(stop => p <= stop);
    if (index < 0) index = 3;
    const from = index ? stops[index-1] + .033 : 0;
    const blend = ease((p - from) / (stops[index] - from));
    if (index >= 2) loadTrace();
    if (pinned && blend > .35 && index < 2) fetchLayer(index + 1);
    const paths = index === 3 && !trace?.failed;
    const top = paths ? 2 : index;
    const current = fetchLayer(top);
    const previous = top && !paths && blend < 1 ? fetchLayer(top - 1) : null;
    if (current.failed) {
      label.textContent = "Select again to retry";
      selected = -2;
      return;
    }
    if (!current.ready || (previous && !previous.ready && !previous.failed)) return;
    for (const [i, state] of states) {
      const active = i === top;
      const visible = active || state === previous;
      state.picture.style.opacity = visible ? "1" : "0";
      if (!visible) continue;
      const front = -10 + 120 * blend;
      const mask = active && !paths && blend < 1
        ? "linear-gradient(106deg, #000 " + (front-10) + "%, transparent " + (front+10) + "%)" : "none";
      state.picture.style.maskImage = mask;
      state.picture.style.webkitMaskImage = mask;
      state.picture.style.zIndex = active ? "2" : "1";
    }
    tracePaths(paths ? blend : 0);
    status(blend >= (paths ? .025 : .46) ? index : index-1);
  }

  function draw() {
    queued = false;
    if (!inView) return;
    const rect = opening.getBoundingClientRect();
    // A chapter deep link should never start a film on the way past the hero.
    if (rect.bottom <= navHeight + 1 || rect.top >= innerHeight) {
      rollout(false);
      return;
    }
    let p = pinned ? cap((navHeight - rect.top) / travel) : manual;
    // Fractional header heights can differ from offsetHeight by a subpixel.
    if (pinned) p = p * travel <= 1 ? 0 : stops.find(stop => Math.abs(stop-p) <= 1/travel) ?? p;
    const depart = pinned ? ease(p / stops[0]) : 0;
    opening.style.setProperty("--stage-lift", (-lift * depart) + "px");
    opening.style.setProperty("--title-y", (-mastHeight * depart * .66) + "px");
    opening.style.setProperty("--title-opacity", 1 - ease(depart * 1.42));
    opening.style.setProperty("--progress", p);
    note.hidden = !pinned || depart < .77;
    note.style.opacity = ease((depart - .77) / .23);
    const last = p > .605;
    // Warm only the opening that's actually on screen. Give the cover and
    // its three transitions a head start before buffering the same video
    // element Eval will play, including on a first visit without scrolling.
    if (!last && cover.complete && !document.hidden && !navigator.connection?.saveData) {
      const stills = [0, 1, 2].map(fetchLayer);
      loadTrace();
      if (p >= .18 || stills.every(s => s.ready || s.failed)) prepare();
    }
    if (last) {
      if (selected !== 4) tracePaths(0);
      status(4);
    }
    rollout(last, false, rect.bottom < navHeight + .42 * (innerHeight - navHeight));
    if (!last) reveal(Math.min(p, stops[3]));
  }

  function schedule() {
    if (queued || !inView) return;
    queued = true;
    requestAnimationFrame(draw);
  }

  function measure() {
    navHeight = nav.offsetHeight;
    mastHeight = mast.offsetHeight;
    const height = window.innerHeight - navHeight;
    const space = height - mastHeight - rail.offsetHeight;
    pinned = !motion.matches && height >= 490 && space >= 158;
    // One page brings the reaches into view. The final interval runs on the policy clock.
    travel = Math.round(Math.min(2140, height * 2.04));
    const headroom = mobile.matches ? 96 : cap(32 + innerWidth * .038, 80, 102);
    lift = Math.max(0, mastHeight - headroom);
    opening.style.setProperty("--stage-headroom", (mastHeight - lift) + "px");
    const spaceBelow = (space + lift - innerWidth * .976) / 2;
    opening.classList.toggle("transport-below", mobile.matches && spaceBelow >= 48);
    opening.style.setProperty("--transport-gap", Math.max(0, spaceBelow - 67) + "px");
    opening.style.setProperty("--pin-height", height + "px");
    opening.style.setProperty("--travel", travel + "px");
    opening.style.setProperty("--eval-stop", Math.round(travel * stops[4]) + "px");
    opening.classList.toggle("pinned", pinned);
    if (trace && trace.small !== mobile.matches) { trace = null; tracePaths(0); }
    if (selected !== 4) selected = -2;
    schedule();
  }

  function choose(index) {
    for (const [i,state] of states) {
      if (state.failed) { state.picture.remove(); states.delete(i); }
    }
    manual = stops[index];
    if (index === 4) { tracePaths(0); status(4); rollout(true, true); }
    if (pinned) {
      const top = window.scrollY + opening.getBoundingClientRect().top - navHeight + travel * manual;
      window.scrollTo({ top, behavior: "instant" });
    }
    schedule();
  }
  opening.querySelector(".opening-exit").addEventListener("click", () => {
    if (selected !== 4) return;
    const results = document.querySelector("agreement-figure");
    results.dataset.task = "bottles";
    results.dispatchEvent(new Event("inspect-bottles"));
  });
  group.hidden = false;
  buttons.forEach((button, i) => button.addEventListener("click", () => choose(i)));
  group.addEventListener("keydown", event => {
    const active = buttons.indexOf(event.target);
    const last = buttons.length - 1;
    const index = { ArrowRight: cap(active + 1, 0, last), ArrowLeft: cap(active - 1, 0, last), Home: 0, End: last }[event.key];
    if (active < 0 || index === undefined) return;
    event.preventDefault();
    buttons[index].focus({ preventScroll: true });
    choose(index);
  });
  if ("IntersectionObserver" in window) {
    const exposure = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      if (inView) schedule();
      else rollout(false);
    });
    exposure.observe(opening);
  }
  window.addEventListener("scroll", schedule, { passive: true });
  window.addEventListener("resize", measure);
  document.addEventListener("visibilitychange", schedule);
  motion.addEventListener("change", measure);
  document.fonts?.ready.then(measure);
  measure();
}

function setupGallery() {
  const strip = document.querySelector("#film-strip");
  const slides = [...strip.querySelectorAll(".film-slide")];
  const indexNav = document.querySelector(".highlight-index");
  const indexLinks = [...indexNav.querySelectorAll("a")];
  indexLinks.forEach(link => {
    const text = link.textContent;
    link.title = text;
    link.setAttribute("aria-label", text);
  });
  const previous = document.querySelector("#previous-slide");
  const next = document.querySelector("#next-slide");
  const readout = document.querySelector("#slide-readout");
  let selected = -1;
  let positions = [];
  let frame = 0;

  function update() {
    frame = 0;
    const left = strip.scrollLeft;
    let index = 0;
    for (let i = 1; i < positions.length; i++) {
      if (Math.abs(positions[i] - left) < Math.abs(positions[index] - left)) index = i;
    }
    if (index === selected) return;
    selected = index;
    previous.disabled = selected === 0;
    next.disabled = selected === slides.length - 1;
    slides.forEach((slide, i) => {
      for (const item of [slide, indexLinks[i]]) {
        if (i === index) item.setAttribute("aria-current", "true");
        else item.removeAttribute("aria-current");
      }
    });
    const count = document.createElement("span");
    count.textContent = String(index + 1).padStart(2, "0") + " / " + String(slides.length).padStart(2, "0");
    readout.replaceChildren(count, document.createTextNode(" " + slides[index].dataset.slideTitle));
  }

  function measure() {
    const first = slides[0].getBoundingClientRect().left;
    positions = slides.map(slide => slide.getBoundingClientRect().left - first);
    update();
  }

  function go(index) {
    strip.scrollTo({ left: positions[cap(index, 0, slides.length - 1)], behavior: motion.matches ? "instant" : "smooth" });
  }

  strip.addEventListener("click", event => {
    const slide = event.target.closest(".film-slide");
    if (!slide || event.target.closest("a")) return;
    if (slides.indexOf(slide) !== selected) go(slides.indexOf(slide));
    else if (event.target.closest(".slide-media")) slide.querySelector(".slide-play").click();
  });
  previous.addEventListener("click", () => go(selected - 1));
  next.addEventListener("click", () => go(selected + 1));
  indexLinks.forEach((link, i) => link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(i);
  }));
  strip.addEventListener("keydown", event => {
    const index = { ArrowRight: selected + 1, ArrowLeft: selected - 1, Home: 0, End: slides.length - 1 }[event.key];
    if (index === undefined) return;
    event.preventDefault();
    go(index);
    if (event.target.closest("a")) slides[cap(index, 0, slides.length - 1)].querySelector(".slide-play").focus({ preventScroll: true });
  });
  strip.addEventListener("scroll", () => { if (!frame) frame = requestAnimationFrame(update); }, { passive: true });
  window.addEventListener("resize", measure);
  document.querySelector(".gallery-arrows").hidden = false;
  measure();
}

function setupFilm() {
  const dialog = document.querySelector("#film-dialog");
  if (typeof dialog.showModal !== "function") return;
  const player = dialog.querySelector("video");
  const title = dialog.querySelector("#film-name");
  const caption = dialog.querySelector("#film-description");
  const clips = {
    feature: ["Demo2Eval project film", "Five tasks, from passing a coin between grippers to catching a moving block. Watch how the predictions compare with real trials."],
    coin: ["Coin insertion", "Real recording above, simulation below. Watch the right wrist as the coin reaches the slot."],
    clock: ["Rotating alarm clock", "Real recording above, simulation below. The right wrist follows the press on the outer button."],
    scale: ["Manual resets", "The film illustrates how resetting a physical workbench differs from running many simulated rollouts in parallel."],
    reconstruction: ["Scene reconstruction", "Three camera views and a recorded trajectory guide the scene build and its replay."],
    timing: ["Conveyor execution timing", "The same policy runs with synchronous and asynchronous execution while a conveyor moves."],
    "coin-study": ["Two hands. One coin.", "A single simulated π0.5 trial, slowed at the handoff and release."],
  };
  const controls = dialog.querySelector(".clip-tools");
  const inspect = dialog.querySelector("#film-inspect");
  const slow = controls.querySelector("[data-slow]");
  const pick = controls.querySelector("[data-clip-pick]");
  const contact = controls.querySelector("[data-clip-contact]");
  const clipsAt = {
    coin: { lead: 315, early: 193, action: "Handoff", close: 390, detail: "At the slot" },
    clock: { lead: 149, early: 140, action: "Approach", close: 228, detail: "At the button" },
  };
  let active;
  let captionsOn = false;
  const resume = controls.querySelector("[data-resume]");
  function cleanFrame(still) {
    player.controls = !still;
    resume.hidden = !still;
    slow.hidden = still;
  }
  resume.onclick = () => { cleanFrame(false); player.play().catch(() => {}); };
  player.addEventListener("click", () => { if (!player.controls) resume.click(); });
  player.addEventListener("play", () => cleanFrame(false));
  function cue(frame, play) {
    cleanFrame(!play);
    if (!play) player.pause();
    player.currentTime = frame / 30 + .001;
    if (play) player.play().catch(() => {});
  }
  controls.querySelector("[data-clip-start]").onclick = () => cue(0, true);
  pick.onclick = () => cue(clipsAt[active].early, true);
  contact.onclick = () => cue(clipsAt[active].close, false);
  slow.onclick = () => {
    player.playbackRate = player.playbackRate === .5 ? 1 : .5;
    slow.setAttribute("aria-pressed", String(player.playbackRate === .5));
  };
  inspect.addEventListener("click", () => {
    const lab = document.querySelector("replay-inspector");
    lab.dataset.case = active;
    lab.dispatchEvent(new Event("select-replay"));
    dialog.close();
  });
  let opener;

  document.addEventListener("click", event => {
    const link = event.target.closest("a[data-film]");
    if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const id = link.dataset.film;
    if (!clips[id]) return;
    event.preventDefault();
    opener = link;
    [title.textContent, caption.textContent] = clips[id];
    const filename = id === "feature" ? "feature-film" : id;
    const taskClip = id === "coin" || id === "clock";
    const track = document.createElement("track");
    track.kind = "captions";
    track.srclang = "en";
    track.label = "English visual guide";
    track.src = new URL((taskClip ? "" : "../captions/") + filename + (id === "feature" ? ".vtt?v=2" : ".vtt"), link.href).href;
    track.default = captionsOn;
    player.replaceChildren(track);
    player.poster = new URL(taskClip ? id + "-poster.webp?v=7" : "../posters/" + filename + ".webp", link.href).href;
    active = id;
    controls.hidden = inspect.hidden = !taskClip;
    cleanFrame(false);
    player.playbackRate = 1;
    if (taskClip) {
      const mark = clipsAt[id];
      pick.textContent = mark.action;
      contact.textContent = mark.detail;
      slow.setAttribute("aria-pressed", "false");
      player.src = link.href + "#t=" + (mark.lead / 30).toFixed(4);
    } else player.src = link.href;
    document.querySelector("timing-figure")?.pause?.();
    dialog.showModal();
    if (captionsOn) track.track.mode = "showing";
    player.play().catch(() => {});
  });
  dialog.addEventListener("close", () => {
    captionsOn = player.textTracks[0]?.mode === "showing";
    player.pause();
    player.removeAttribute("src");
    player.replaceChildren();
    player.load();
    player.removeAttribute("poster");
    if (opener && !opener.getClientRects().length) opener.closest("details")?.querySelector("summary")?.focus({ preventScroll: true });
  });
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });
  document.addEventListener("play", event => {
    if (!(event.target instanceof HTMLVideoElement)) return;
    for (const video of document.querySelectorAll("video")) {
      if (video !== event.target && !video.paused) video.pause();
    }
  }, true);
}

function setupContent() {
  function showPhoto(image) {
    for (const source of image.parentElement.querySelectorAll("source[data-photo-set]")) source.srcset = source.dataset.photoSet;
    image.src = image.dataset.photo;
    image.hidden = false;
  }
  // The horizontal strip clips its offscreen slides. Warm its small covers
  // as a group before a swipe, without downloading the films themselves.
  onApproach(document.querySelector("#film-strip"), strip => {
    for (const image of strip.querySelectorAll("img[data-photo]")) showPhoto(image);
  }, "800px 0px");
  onApproach(document.querySelector(".policy-photo"), box => showPhoto(box.querySelector("img")), "480px");

  const modules = new Map();
  function loadFor(selector, path, component) {
    for (const host of document.querySelectorAll(selector)) {
      const upgrade = () => {
        if (!modules.has(path)) {
          const version = selector === "demo-scenes" ? 14 : selector === "replay-inspector" ? 12 : selector === "agreement-figure" ? 8 : 7;
          modules.set(path, import(path + "?v=" + version).then(module => {
            if (component && !customElements.get(selector)) customElements.define(selector, module[component]);
          }));
        }
        modules.get(path).catch(() => {
          host.classList.add("unavailable");
          const note = document.createElement("p");
          note.className = "component-note";
          note.textContent = "The interactive view could not load. Refresh to try again.";
          host.append(note);
        });
      };
      if (selector === "agreement-figure") upgrade();
      else if (selector === "replay-inspector") onApproach(host, upgrade, "-58px 0px 1300px 0px");
      else onApproach(host, upgrade, "-58px 0px 460px 0px");
    }
  }
  loadFor("replay-inspector", "../replay/inspector.js");
  loadFor("demo-scenes", "../scenes/viewer.js");
  // Upgrading an offscreen chart above a deep link can move the destination on WebKit.
  loadFor("timing-figure", "../figures/timing.js", "TimingFigure");
  loadFor("agreement-figure", "../figures/agreement.js", "AgreementFigure");
  loadFor("fidelity-bench", "../figures/fidelity-bench.js", "FidelityBench");
  loadFor("timing-bench", "../figures/timing-bench.js", "TimingBench");
}

function setupNavigation() {
  const small = document.querySelector(".small-nav");
  small.addEventListener("click", event => { if (event.target.closest("a")) small.open = false; });
  document.addEventListener("pointerdown", event => { if (small.open && !small.contains(event.target)) small.open = false; });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && small.open) { small.open = false; small.querySelector("summary").focus(); }
  });
  const links = [...document.querySelectorAll(".wide-nav a")];
  const sections = links.map(link => document.querySelector(link.hash));
  let selected = -1;
  let frame = 0;
  function read() {
    frame = 0;
    let next = -1;
    for (const [index, section] of sections.entries()) {
      if (section.getBoundingClientRect().top > Math.min(innerHeight * .35, 240)) break;
      next = index;
    }
    if (selected === next) return;
    if (selected >= 0) links[selected].removeAttribute("aria-current");
    if (next >= 0) links[next].setAttribute("aria-current", "location");
    selected = next;
  }
  function queue() { if (!frame) frame = requestAnimationFrame(read); }
  window.addEventListener("scroll", queue, { passive: true });
  window.addEventListener("resize", queue);
  read();

  // A browser can restore the old scroll position before the opening and the
  // sticky comparison have their measured heights. Keep the initial deep link
  // aligned only during that layout pass. Leave back/forward restoration alone.
  const target = document.getElementById(location.hash.slice(1));
  if (!target || !target.matches("main > section, main > footer, #replays, #policy-call, #conveyor, #coin-film, #ablation, #eval")) return;
  if (performance.getEntriesByType?.("navigation")[0]?.type === "back_forward") return;
  const controller = new AbortController();
  const { signal } = controller;
  let resize;
  const release = () => {
    controller.abort();
    resize?.disconnect();
  };
  for (const type of ["wheel", "touchstart", "pointerdown", "keydown", "hashchange", "pagehide"]) {
    window.addEventListener(type, release, { passive: true, signal });
  }
  window.addEventListener("pageshow", () => {
    const align = () => {
      if (!signal.aborted) target.scrollIntoView({ block: "start", behavior: "instant" });
    };
    requestAnimationFrame(align);
    if (window.ResizeObserver) {
      resize = new ResizeObserver(align);
      resize.observe(document.querySelector("main"));
    }
    setTimeout(release, 1600);
  }, { once: true, signal });
}

function setupCitation() {
  const button = document.querySelector("#copy-citation");
  const citation = document.querySelector("#bibtex");
  const label = button.querySelector("span");
  const status = document.querySelector("#copy-status");
  let restore = 0;
  button.hidden = false;
  button.addEventListener("click", async () => {
    const text = citation.textContent;
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      const temporary = document.createElement("textarea");
      temporary.value = text;
      temporary.className = "sr-only";
      document.body.append(temporary);
      temporary.select();
      try { copied = document.execCommand("copy"); } catch {}
      temporary.remove();
      if (!copied) {
        const range = document.createRange();
        range.selectNodeContents(citation);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
      }
      button.focus({ preventScroll: true });
    }
    button.classList.toggle("copied", copied);
    label.textContent = copied ? "Copied" : "Selected";
    status.textContent = copied ? "BibTeX copied." : "BibTeX selected. Use your device’s copy command.";
    clearTimeout(restore);
    restore = setTimeout(() => {
      label.textContent = "Copy";
      button.classList.remove("copied");
      status.textContent = "";
    }, 1900);
  });
}

setupWorkcell();
setupGallery();
setupFilm();
setupContent();
setupNavigation();
setupCitation();
