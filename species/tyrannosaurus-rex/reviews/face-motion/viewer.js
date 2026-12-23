// A single decoded image keeps every version on the same frame during a scrub.
const get = (selector) => document.querySelector(selector);
const stage = get("#stage"),
  play = get("#play"),
  rate = get("#rate");
const time = get("#frame"),
  video = get("video"),
  zoom = get("#zoom");
const wipe = get("#wipe"),
  mode = get("#mode"),
  divider = get("#divider");
const choices = document.querySelectorAll("nav button[value]");
const poses = document.querySelectorAll("[data-frame]");
const views = [...stage.querySelectorAll("canvas")].map((c) =>
  c.getContext("2d", { alpha: false }),
);
const notes = {
  0: "Watch how the teeth disappear as the jaws close. The rear corner still leaves a small gap.",
  2: "Look at the band below the snout in V4. In V6, the original scales extend closer to the edge.",
  3: "Follow the chin back to the cheek. V6 shows more gum at a wide gape. The rear tip still looks pointed.",
};
const query = new URLSearchParams(location.search);
const start = query.get("frame");
let current = 0,
  detail = false,
  reference = 0,
  speed = 1;
let pausedAt =
  start !== null || matchMedia("(prefers-reduced-motion: reduce)").matches
    ? /^\d+$/.test(start)
      ? Math.min(191, Number(start))
      : 92
    : null;
let hasFrame = false,
  drag = false,
  resume = false,
  animation = 0;
const still = new Image();
still.onload = () => {
  if (!hasFrame) draw(still);
};
still.src = "cover.webp";
function draw(source) {
  const [x, y, w, h] = detail ? [142, 152, 462, 308] : [0, 0, 720, 480];
  views.forEach((ctx, i) => {
    const tile = i === 0 ? reference : 1;
    ctx.drawImage(
      source,
      (tile % 2) * 720 + x,
      Math.floor(tile / 2) * 480 + y,
      w,
      h,
      0,
      0,
      720,
      480,
    );
  });
}
function refresh() {
  if (video.readyState >= 2 && !video.seeking) {
    draw(video);
    hasFrame = true;
  } else if (!hasFrame && still.naturalWidth) draw(still);
}
function showFrame(f) {
  current = f;
  time.value = f;
  get("output").textContent = f + " / 191";
  time.setAttribute("aria-valuetext", "Frame " + f + " of 191");
  for (const b of poses)
    b.setAttribute("aria-pressed", Number(b.dataset.frame) === f);
}
function update(seconds) {
  if (drag || video.seeking || video.readyState < 2) return;
  const f = Math.min(191, Math.floor(seconds * 24 + 0.0001));
  if (!hasFrame || f !== current) {
    showFrame(f);
    refresh();
  }
}
function tick() {
  if (video.paused) return;
  if (video.requestVideoFrameCallback) {
    animation = video.requestVideoFrameCallback((_, info) => {
      update(info.mediaTime);
      tick();
    });
  } else
    animation = requestAnimationFrame(() => {
      update(video.currentTime);
      tick();
    });
}
function button(playing) {
  play.setAttribute("aria-label", playing ? "Pause" : "Play");
  play
    .querySelector("path")
    .setAttribute(
      "d",
      playing ? "M6 5h3v14H6zM15 5h3v14h-3z" : "M7 4l12 8-12 8z",
    );
}
function run() {
  pausedAt = null;
  video.playbackRate = speed;
  video.play().catch(() => {
    if (video.paused) button(false);
  });
}
function pauseAt(frame) {
  video.pause();
  pausedAt = frame;
  showFrame(frame);
  if (video.readyState >= 1) video.currentTime = (frame + 0.1) / 24;
}
function toggle() {
  video.paused ? run() : video.pause();
}
play.onclick = toggle;
stage.onclick = () => {
  if (wipe.hidden) toggle();
};
video.onplay = () => {
  button(true);
  tick();
};
video.onpause = () => {
  if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(animation);
  else cancelAnimationFrame(animation);
  button(false);
  if (pausedAt === null) update(video.currentTime);
};
video.onloadedmetadata = () => {
  if (pausedAt !== null) pauseAt(pausedAt);
};
video.onloadeddata = video.onseeked = () => {
  if (!video.seeking) refresh();
};
video.onerror = () => {
  get("#caption").textContent =
    "This browser could not play the four views. Open the Original and V6 MP4 below.";
};
time.onpointerdown = () => {
  drag = true;
  resume = !video.paused;
  video.pause();
};
time.oninput = () => pauseAt(Number(time.value));
function endDrag() {
  if (!drag) return;
  drag = false;
  if (resume) run();
}
time.onpointerup =
  time.onpointercancel =
  time.onchange =
  time.onlostpointercapture =
    endDrag;
rate.onclick = () => {
  speed = speed === 1 ? 0.5 : 1;
  rate.setAttribute("aria-pressed", speed === 0.5);
  video.playbackRate = speed;
};
for (const p of poses) p.onclick = () => pauseAt(Number(p.dataset.frame));
function select(b) {
  reference = Number(b.value);
  for (const choice of choices)
    choice.setAttribute("aria-pressed", choice === b);
  get("figcaption").textContent = b.textContent;
  get("canvas").setAttribute("aria-label", b.textContent + " head");
  get("#caption").textContent = notes[reference];
  refresh();
}
for (const b of choices) {
  b.onclick = () => select(b);
  if (query.get("compare") === b.textContent.toLowerCase()) select(b);
}
mode.onclick = () => {
  wipe.hidden = !wipe.hidden;
  stage.classList.toggle("wipe", !wipe.hidden);
  mode.setAttribute("aria-pressed", !wipe.hidden);
};
divider.oninput = () => {
  stage.style.setProperty("--split", divider.value + "%");
  divider.setAttribute(
    "aria-valuetext",
    divider.value + " percent earlier version",
  );
};
zoom.onclick = () => {
  detail = !detail;
  zoom.setAttribute("aria-pressed", detail);
  refresh();
};
if (query.get("wipe") === "1") mode.click();
video.muted = true;
video.src = "studies.mp4";
if (pausedAt === null) run();
else showFrame(pausedAt);
