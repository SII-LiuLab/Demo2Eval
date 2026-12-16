"use strict";

function viewer(row, camera) {
  const shots = row.comparisons.filter(v=>v.camera===camera && (!snapshot || v.image));
  const video = r => r?.artifacts?.includes(camera+".mp4") && link(r.number,camera+".mp4");
  const right = video(row), choices = [];
  if (!snapshot && right) {
    const complete = r => r.visual.views[camera]?.frames > 0 &&
      r.visual.views[camera].frames === r.visual.views[camera].source_frames;
    if (complete(row) && run.cameras[camera]) choices.push(["real",t("Recording","原片"),link("source",camera)]);
    for (const r of run.rounds) {
      if (r!==row && complete(row) && complete(r) && video(r)) choices.push(["r"+r.number,"#"+r.number+" "+role(r),video(r)]);
    }
    choices.push(["solo",t("Replay only","仅重放")]);
  }
  shots.forEach((v,i) => {
    const title = v.scope==="events" ? t("Events","事件") : label(v.phase) || t("Frame pairs","对齐帧");
    choices.push(["s"+i,title+" · "+(i+1)+"/"+shots.length,null,v]);
  });
  options("source",choices.map(([key,title])=>[key,title]));
  const [key,title,left,sheet] = choices.find(c=>c[0]===el("source").value) || [];
  const media = el("media"), caption = el("caption");
  const stamp = JSON.stringify([active,row.number,camera,key,sheet?.file]);
  if (media.dataset.stamp!==stamp || !media.children.length) {
    media.dataset.stamp = stamp;
    for (const v of media.querySelectorAll("video")) v.pause();
    media.replaceChildren();
    if (sheet) {
      const image = new Image();
      image.src = snapshot ? sheet.image : link(row.number,sheet.file);
      image.alt = title;
      const zoom = el("zoom");
      const enlarge = document.createElement("button");
      enlarge.append(image);
      enlarge.onclick = () => {zoom.replaceChildren(image.cloneNode()); zoom.showModal();};
      zoom.onclick = () => zoom.close();
      media.append(enlarge);
    } else if (key) {
      for (const src of [left,right].filter(Boolean)) {
        const v = document.createElement("video");
        v.muted = v.playsInline = true;
        v.preload = "metadata";
        v.src = src;
        media.append(v);
      }
      transport([...media.children].reverse());
    }
  }
  el("playback").hidden = !key || !!sheet;
  if (!key) media.textContent = t("No comparison captured","无对照画面");
  if (sheet) {
    const range = sheet.times.map(x=>fmt(x," s")).join(" – ");
    const sides = sheet.scope==="closeup" ? t("Close-up","局部") :
      sheet.scope==="triple" ? t("Source / Adopted / Replay","原片 / 采用版 / 重放") : t("Source / Replay","原片 / 重放");
    caption.innerHTML = `<button id="prev" aria-label="Previous" ${sheet===shots[0]?"disabled":""}>←</button>
      <span>${[sides,range].filter(Boolean).join(" · ")}</span><button id="next" aria-label="Next" ${sheet===shots.at(-1)?"disabled":""}>→</button>`;
    el("prev").onclick = () => {el("source").selectedIndex--; render();};
    el("next").onclick = () => {el("source").selectedIndex++; render();};
  } else {
    caption.textContent = key ? (left ? title+"  /  " : "")+t("Replay #","重放 #")+row.number : "";
    el("play").textContent = media.lastElementChild?.paused ? t("Play","播放") : t("Pause","暂停");
  }
}

function transport(videos) {
  const [master,other] = videos, play = el("play"), seek = el("seek");
  const stop = () => {videos.forEach(v=>v.pause()); play.textContent=t("Play","播放");};
  // The MP4s share frame indices, but the recording can have a nominal export FPS.
  const ratio = v => v.duration / master.duration;
  const jump = x => videos.forEach(v=>v.currentTime=x*ratio(v));
  const speed = () => videos.forEach(v=>{
    v.playbackRate = Math.max(1/16, Math.min(16, Number(el("rate").value)*ratio(v)));
  });
  seek.value = 0;
  el("time").textContent = "0.00 s";
  play.disabled = seek.disabled = true;
  for (const v of videos) {
    v.onloadedmetadata = () => {
      if (!v.isConnected || !videos.every(x=>Number.isFinite(x.duration))) return;
      seek.max = master.duration;
      speed();
      play.disabled = seek.disabled = el("rate").disabled = false;
    };
    v.onerror = () => {
      if (!v.isConnected) return;
      stop();
      el("caption").textContent = t("Video unavailable. Select a frame pair.","视频不可用，请选择对齐帧。");
    };
  }
  master.onended = () => {if (master.isConnected) stop();};
  master.ontimeupdate = () => {
    if (!master.isConnected) return;
    seek.value = master.currentTime;
    el("time").textContent = fmt(master.currentTime," s",2);
    if (other && !play.disabled && Math.abs(other.currentTime/ratio(other)-master.currentTime)>.04)
      other.currentTime = master.currentTime*ratio(other);
  };
  seek.oninput = () => jump(Number(seek.value));
  el("rate").onchange = speed;
  el("rate").disabled = true;
  play.onclick = async () => {
    if (!master.paused) {stop(); jump(master.currentTime); return;}
    if (videos.some(v=>v.ended)) jump(0);
    play.textContent = t("Pause","暂停");
    try {await Promise.all(videos.map(v=>v.play()));} catch {stop();}
  };
}
