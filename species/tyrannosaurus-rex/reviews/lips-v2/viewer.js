const get = (s) => document.querySelector(s);
const video = get("video"),
  play = get("#play"),
  speed = get("#speed"),
  time = get("#time"),
  layout = get("#layout");
const contexts = [...document.querySelectorAll("canvas")].map((c) =>
  c.getContext("2d", { alpha: false }),
);
const clips = {
  open: [
    192,
    "An eight-second study with a wider jaw opening and a return to rest. Both animals follow the same timing.",
  ],
  idle: [
    192,
    "Original idle loop. Watch the front teeth as the jaws move slightly apart.",
  ],
  walk: [
    72,
    "Original walking loop. Watch where the lower lip meets the cheek as the head turns.",
  ],
};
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
  contexts.forEach((ctx, i) =>
    ctx.drawImage(video, i * 896, 0, 896, 608, 0, 0, 896, 608),
  );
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
    "Playback unavailable. Try opening the paired video below.";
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
function load(name, autoplay) {
  video.pause();
  last = -1;
  time.max = clips[name][0] - 1;
  time.value = 0;
  get("#note").textContent = clips[name][1];
  for (const b of document.querySelectorAll("nav button"))
    b.setAttribute("aria-pressed", String(b.value === name));
  video.src = get("#original").href = name + ".mp4";
  video.muted = true;
  if (autoplay) run();
}
for (const b of document.querySelectorAll("nav button"))
  b.onclick = () => load(b.value, !video.paused);
load("open", !matchMedia("(prefers-reduced-motion: reduce)").matches);
