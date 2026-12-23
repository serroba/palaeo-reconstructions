import * as T from "three";
const $ = (id) => document.getElementById(id),
  stage = $("stage"),
  canvas = document.querySelector("canvas"),
  data = JSON.parse($("data").textContent),
  scene = new T.Scene(),
  camera = new T.OrthographicCamera(-1, 1, 1, -1, 1, 5000);
const groups = { v3: new T.Group(), v4: new T.Group(), bone: new T.Group() };
scene.add(...Object.values(groups));
const animated = [],
  highlights = [],
  parts = [];
const views = {
  pair: [86, 0, -4, 358, 75],
  hip: [-22, 0, -6, 161, 73],
  tail: [145, -5, -5, 224, 55],
  whole: [220, -17, 6, 675, 122],
};
let renderer,
  yaw = 0,
  pitch = Math.PI,
  angle = "belly",
  zoom = 1,
  contact = false,
  frame = 40,
  playing = false,
  raf,
  start;
const matches = (n) =>
  $("part").value === "both" || n.endsWith($("part").value);
function draw() {
  if (!renderer) return;
  const rect = stage.getBoundingClientRect(),
    w = stage.clientWidth,
    h = stage.clientHeight,
    dpr = renderer.getPixelRatio();
  if (
    canvas.width !== Math.floor(w * dpr) ||
    canvas.height !== Math.floor(h * dpr)
  )
    renderer.setSize(w, h, false);
  const [x, y, z, width, height] = views[$("focus").value];
  camera.quaternion.setFromEuler(new T.Euler(pitch, 0, yaw, "ZXY"));
  camera.position
    .set(0, 0, 1400)
    .applyQuaternion(camera.quaternion)
    .add(new T.Vector3(x, y, z));
  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);
  for (const [version, panel] of [
    ["v3", "a"],
    ["v4", "b"],
  ]) {
    const r = $(panel).getBoundingClientRect(),
      args = [r.left - rect.left, rect.bottom - r.bottom, r.width, r.height];
    renderer.setViewport(...args);
    renderer.setScissor(...args);
    const k = Math.max(width / 2, (height * r.width) / r.height) / zoom;
    camera.left = -k;
    camera.right = k;
    camera.top = (k * r.height) / r.width;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    groups.v3.visible = version === "v3";
    groups.v4.visible = version === "v4";
    renderer.render(scene, camera);
  }
}
function sample(n) {
  frame = n;
  $("pose").value = n;
  $("frame").textContent = n + 1 + " / 81";
  const h = Math.min(n, 80 - n),
    u = h / 40,
    t = 20 * u * u * (3 - 2 * u),
    a = Math.floor(t),
    b = Math.ceil(t),
    q = t - a;
  for (const { arr, geo } of animated) {
    const att = geo.attributes.position,
      v = att.array,
      N = v.length;
    for (let i = 0; i < N; i++)
      v[i] = (arr[a * N + i] * (1 - q) + arr[b * N + i] * q) / 60;
    att.needsUpdate = true;
    geo.computeVertexNormals();
  }
  for (const [m, name] of parts) m.visible = matches(name);
  for (const [m, name, idx] of highlights) {
    m.visible = contact && matches(name);
    if (!m.visible) continue;
    const indices = data.contact[h][name],
      buf = m.geometry.index;
    let p = 0;
    for (const i of indices)
      for (let j = 0; j < 3; j++) buf.array[p++] = idx[i * 3 + j];
    buf.needsUpdate = true;
    m.geometry.setDrawRange(0, p);
  }
  for (const v of ["v3", "v4"]) {
    const count = Object.entries(data[v][n])
      .filter(([name]) => matches(name))
      .reduce((a, [, b]) => a + b, 0);
    $("count" + v[1]).textContent =
      v.toUpperCase() + "  " + count.toLocaleString("en");
  }
  draw();
}
function pause() {
  playing = false;
  cancelAnimationFrame(raf);
  $("play").textContent = "Play";
}
function play() {
  if (playing) {
    pause();
    return;
  }
  playing = true;
  start = performance.now() - frame * 60;
  $("play").textContent = "Pause";
  function tick(now) {
    const n = Math.floor((now - start) / 60) % 81;
    if (n !== frame) sample(n);
    raf = requestAnimationFrame(tick);
  }
  raf = requestAnimationFrame(tick);
}
$("pose").oninput = (e) => {
  pause();
  sample(+e.target.value);
};
$("play").onclick = play;
$("focus").onchange = () => {
  zoom = 1;
  draw();
};
$("part").onchange = () => {
  if ($("part").value === "brevis") {
    $("focus").value = "hip";
    orient("angle");
    zoom = 1;
  }
  sample(frame);
  hints();
};
function hints() {
  $("show").setAttribute("aria-pressed", contact);
  $("hint").textContent = contact
    ? "Yellow marks muscle triangles crossing bone, including those hidden behind the surface. Counts exclude attachment links."
    : $("part").value === "brevis"
      ? "The short muscle wraps around the hip. Both its attachment regions stay fixed in this bend."
      : "Drag either view to rotate both. Turn on Crossings to see where the muscle surface passes through bone.";
}
$("show").onclick = () => {
  contact = !contact;
  hints();
  sample(frame);
};
function orient(v) {
  angle = v;
  yaw = 0;
  pitch = { belly: Math.PI, angle: 2.36, side: Math.PI / 2 }[v];
  for (const el of $("angles").children)
    el.setAttribute("aria-pressed", v === el.dataset.angle);
  draw();
}
$("angles").onclick = (e) => {
  if (e.target.dataset.angle) orient(e.target.dataset.angle);
};
$("reset").onclick = () => {
  pause();
  zoom = 1;
  contact = false;
  $("focus").value = "pair";
  $("part").value = "both";
  orient("belly");
  hints();
  sample(40);
};
const magnify = (v) => {
  zoom = T.MathUtils.clamp(v, 0.75, 4);
  draw();
};
$("plus").onclick = () => magnify(zoom * 1.28);
$("minus").onclick = () => magnify(zoom / 1.28);
stage.onwheel = (e) => {
  e.preventDefault();
  magnify(zoom * Math.exp(-e.deltaY * 0.002));
};
const pointers = new Map();
function distance() {
  const [a, b] = pointers.values();
  return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
}
stage.onpointerdown = (e) => {
  stage.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, e);
};
stage.onpointermove = (e) => {
  const old = pointers.get(e.pointerId);
  if (!old) return;
  const d = pointers.size === 2 ? distance() : 0;
  pointers.set(e.pointerId, e);
  if (d) {
    magnify((zoom * distance()) / d);
    return;
  }
  pitch -= (e.clientY - old.clientY) * 0.012;
  yaw += (e.clientX - old.clientX) * 0.008;
  if (angle) {
    angle = "";
    for (const el of $("angles").children)
      el.setAttribute("aria-pressed", "false");
  }
  draw();
};
stage.onpointerup =
  stage.onpointercancel =
  stage.onlostpointercapture =
    (e) => pointers.delete(e.pointerId);
const video = document.querySelector("video");
$("movie").onclick = () => {
  pause();
  $("clip").showModal();
  video.src =
    data.movies[innerWidth > innerHeight ? "side-by-side.mp4" : "wrap.mp4"];
  video.play().catch(() => {});
};
$("close").onclick = () => $("clip").close();
$("clip").onclose = () => video.pause();
new ResizeObserver(draw).observe(stage);
async function init() {
  renderer = new T.WebGLRenderer({ antialias: true, alpha: true, canvas });
  renderer.autoClear = false;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  scene.add(camera, new T.HemisphereLight(0xffffff, 0xe9e7ef, 0.86));
  for (const [x, y, z, power] of [
    [-4, 4, 6, 2.4],
    [2, -3, 1, 0.83],
    [1, 2, -5, 1.32],
  ]) {
    const l = new T.DirectionalLight(0xfffaf4, power);
    l.position.set(x, y, z);
    camera.add(l);
  }
  const res = await fetch(window.embeddedShapes || "shapes.bin");
  if (!res.ok) throw Error("Motion data unavailable");
  const bytes = await res.arrayBuffer();
  let p = 0;
  for (const [k, n, count, nv, nf] of data.items) {
    const geo = new T.BufferGeometry(),
      arr = new Int16Array(bytes, p, count * nv * 3);
    p += arr.byteLength;
    p = (p + 3) & ~3;
    const f = new Uint32Array(bytes, p, nf * 3);
    p += f.byteLength;
    geo.setIndex(new T.BufferAttribute(f, 1));
    geo.setAttribute(
      "position",
      new T.BufferAttribute(
        Float32Array.from(arr.subarray(0, nv * 3), (v) => v / 60),
        3,
      ),
    );
    geo.computeVertexNormals();
    if (count > 1) animated.push({ geo, arr });
    const bone = k === "bone",
      span = /^\d/.test(n);
    const mat = new T.MeshStandardMaterial({
      color: bone
        ? 0xe4d6b8
        : span
          ? 0xffedbb
          : n.endsWith("longus")
            ? 0xd96652
            : 0xffaa79,
      roughness: 0.74,
      side: T.DoubleSide,
    });
    const m = new T.Mesh(geo, mat);
    m.frustumCulled = false;
    groups[k].add(m);
    if (!bone) parts.push([m, n]);
    if (k === "v3" && !span) {
      const q = new T.BufferGeometry();
      q.setAttribute("position", geo.attributes.position);
      q.setIndex(new T.BufferAttribute(new Uint32Array(f.length), 1));
      const hi = new T.Mesh(
        q,
        new T.MeshBasicMaterial({
          color: 0xffdb45,
          side: T.DoubleSide,
          depthTest: false,
          depthWrite: false,
          transparent: true,
          opacity: 0.86,
        }),
      );
      hi.frustumCulled = false;
      hi.renderOrder = 5;
      groups.v3.add(hi);
      highlights.push([hi, n, f]);
    }
  }
  if (p !== bytes.byteLength) throw Error("Motion length mismatch");
  orient("belly");
  sample(40);
  $("loading").hidden = true;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
}
init().catch((err) => {
  console.error(err);
  $("loading").innerHTML =
    'Try Video or <a href="comparison.png">open the still</a>';
});
