const get = (s) => document.querySelector(s);
const video = get("video"),
  play = get("#play"),
  speed = get("#speed"),
  time = get("#time"),
  layout = get("#layout");
const contexts = [...document.querySelectorAll("canvas")].map((c) =>
  c.getContext("2d", { alpha: false }),
);
const names = ["Original", "v1", "v2", "v3"];
let reference = 2,
  zoom = false;
const poses = document.querySelectorAll("[data-frame]");
const narrow = matchMedia("(max-width: 650px) and (orientation: portrait)");
function stack(yes) {
  get(".pair").classList.toggle("stack", yes);
  layout.textContent = yes ? "Side by side" : "Stack views";
}
stack(narrow.matches);
narrow.addEventListener("change", () => stack(narrow.matches));
layout.onclick = () => stack(!get(".pair").classList.contains("stack"));
let seeking = false,
  resume = false,
  rate = 1,
  last = -1;
function paint() {
  if (video.readyState < 2) return;
  const frame = Math.min(+time.max, Math.floor(video.currentTime * 24));
  if (!seeking) time.value = frame;
  get("output").textContent = (time.value / 24).toFixed(1) + " s";
  if (video.seeking || frame === last) return;
  last = frame;
  for (const b of poses)
    b.setAttribute("aria-pressed", String(frame === Number(b.dataset.frame)));
  // Both canvases read a single decoded frame. Switching the reference
  // never reloads a clip or changes the current playback position.
  contexts.forEach((ctx, i) => {
    const slot = i === 0 ? reference : 3;
    const x = (slot % 2) * 800,
      y = Math.floor(slot / 2) * 544;
    const [left, top, w, h] = zoom ? [100, 146, 525, 357] : [0, 0, 800, 544];
    ctx.drawImage(video, x + left, y + top, w, h, 0, 0, 800, 544);
  });
}
function refresh() {
  last = -1;
  paint();
}
function tick() {
  paint();
  if (!video.paused) requestAnimationFrame(tick);
}
function run() {
  video.playbackRate = rate;
  video.play().catch(() => {
    if (video.paused) play.textContent = "Play";
  });
}
video.onplay = () => {
  play.textContent = "Pause";
  tick();
};
video.onpause = () => {
  play.textContent = "Play";
  paint();
};
video.onloadeddata = video.onseeked = () => {
  last = -1;
  paint();
};
video.onerror = () => {
  get("#note").textContent =
    "Playback unavailable. Try opening the four-view video below.";
};
get(".pair").onclick = play.onclick = () =>
  video.paused ? run() : video.pause();
speed.onclick = () => {
  rate = rate === 1 ? 0.5 : 1;
  video.playbackRate = rate;
  speed.setAttribute("aria-pressed", String(rate === 0.5));
};
time.onpointerdown = () => {
  resume = !video.paused;
  seeking = true;
  video.pause();
};
time.oninput = () => {
  if (!seeking) video.pause();
  video.currentTime = (Number(time.value) + 0.1) / 24;
  get("output").textContent = (time.value / 24).toFixed(1) + " s";
};
time.onpointerup =
  time.onpointercancel =
  time.onchange =
    () => {
      if (!seeking) return;
      seeking = false;
      if (resume) run();
    };
const choices = document.querySelectorAll("nav button[value]");
for (const b of choices)
  b.onclick = () => {
    reference = Number(b.value);
    for (const choice of choices)
      choice.setAttribute("aria-pressed", String(choice === b));
    get("figcaption").textContent = names[reference];
    get("canvas").setAttribute("aria-label", names[reference] + " head");
    refresh();
  };
get("#detail").onclick = () => {
  zoom = !zoom;
  get("#detail").setAttribute("aria-pressed", String(zoom));
  refresh();
};
function seek(frame) {
  video.pause();
  video.currentTime = (frame + 0.1) / 24;
  time.value = frame;
}
for (const b of poses) b.onclick = () => seek(Number(b.dataset.frame));
const start = new URLSearchParams(location.search).get("frame");
if (start !== null || matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const target =
    start && /^\d+$/.test(start) ? Math.min(191, Number(start)) : 92;
  if (video.readyState >= 1) seek(target);
  else
    video.addEventListener("loadedmetadata", () => seek(target), {
      once: true,
    });
} else run();
