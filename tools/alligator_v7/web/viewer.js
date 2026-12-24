import * as T from "three";
const $ = (id) => document.getElementById(id),
  stage = $("stage"),
  canvas = document.querySelector("canvas"),
  data = JSON.parse($("data").textContent),
  scene = new T.Scene(),
  camera = new T.OrthographicCamera(-1, 1, 1, -1, 1, 5000);
// The two versions shown, control first. The page's element ids use the same
// names, so one script serves any pair.
const [A, B] = data.versions || ["v5", "v6"];
const groups = { [A]: new T.Group(), [B]: new T.Group(), bone: new T.Group() };
// Geometry stays in the study's millimetres. This one matrix stands the pelvis
// upright and undoes the mirror that every study since V1 carried.
const world = new T.Group();
world.matrixAutoUpdate = false;
world.matrix.fromArray(data.display.flat()).transpose();
world.matrixWorldNeedsUpdate = true;
world.add(...Object.values(groups));
scene.add(world);
// Hide the trunk in front of the hips so the sockets can be seen head-on.
const cut = [new T.Plane(new T.Vector3(1, 0, 0), data.cut ?? 27)];
const animated = [],
  tracked = [],
  parts = [];
// Centres in upright millimetres from the midpoint between the hips: toward
// the tail, toward the animal's right, up. Then the width and height shown.
const views = {
  pair: [98, 0, -6, 305, 100],
  front: [0, 0, -4, 214, 80],
  hip: [24, -41, -4, 144, 62],
  tail: [190, 5, -7, 224, 55],
  whole: [265, 17, 4, 675, 122],
};
let renderer,
  yaw = 0,
  pitch = Math.PI,
  angle = "front",
  zoom = 1,
  sectionVisible = true,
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
  const [x, y, z, width, height] =
    views[
      $("focus").value === "pair" && renderer.clippingPlanes.length
        ? "front"
        : $("focus").value
    ];
  camera.quaternion.setFromEuler(new T.Euler(pitch, 0, yaw, "ZXY"));
  camera.position
    .set(0, 0, 1400)
    .applyQuaternion(camera.quaternion)
    .add(new T.Vector3(x, y, z));
  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);
  for (const [version, panel] of [
    [A, "a"],
    [B, "b"],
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
    groups[A].visible = version === A;
    groups[B].visible = version === B;
    renderer.render(scene, camera);
  }
}
const gauges = {};
function measure(frameIndex) {
  const name = $("part").value === "brevis" ? "brevis" : "longus",
    n = "L Caudofemoralis " + name;
  let base;
  for (const k of [A, B]) {
    const current = tracked.find((m) => m.k === k && m.n === n);
    for (const m of tracked)
      if (m.k === k)
        m.line.visible =
          sectionVisible && m === current && $("focus").value !== "tail";
    const read = data.measures[n][k][frameIndex];
    const panel = $(k + "read");
    panel.hidden = !sectionVisible || $("focus").value === "tail";
    if (k === A) base = read.area_mm2;
    const delta = 100 * (read.area_mm2 / base - 1);
    const coords = current.geo.attributes.position.array;
    const offset = (name === "brevis" ? 12 : 11) * 96;
    const arr = current.line.geometry.attributes.position;
    const ring = coords.subarray(offset, offset + 96);
    arr.array.set(ring);
    arr.needsUpdate = true;
    let y = 0,
      z = 0;
    for (let i = 0; i < ring.length; i += 3) {
      y += ring[i + 1] / 32;
      z += ring[i + 2] / 32;
    }
    const pts = [];
    for (let i = 0; i < ring.length; i += 3)
      pts.push(
        // Study Y points to the animal's left. Flip it for the upright view.
        (y - ring[i + 1]).toFixed(2) + "," + (z - ring[i + 2]).toFixed(2),
      );
    gauges[k] = pts.join(" ");
    $(k + "shape").setAttribute("points", gauges[k]);
    if (k === B) $("outline").setAttribute("points", gauges[A]);
    $(k + "area").textContent = Math.round(read.area_mm2) + " mm²";
    $(k + "length").textContent = read.length_mm.toFixed(1) + " mm";
    $(k + "gap").textContent = data.gaps[k].L[frameIndex].toFixed(1) + " mm";
    if (data.below)
      $(k + "below").textContent = data.below[k][frameIndex].toFixed(0) + "°";
    $(k + "name").textContent = "Left " + name;
    $(k + "detail").textContent =
      k === A
        ? "Reference"
        : (delta > 0 ? "+" : "") + delta.toFixed(1) + "% vs " + A.toUpperCase();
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
  for (const { arr, geo, count } of animated) {
    const lo = count === 41 ? h : a,
      hi = count === 41 ? h : b;
    const att = geo.attributes.position,
      v = att.array,
      N = v.length;
    for (let i = 0; i < N; i++)
      v[i] = (arr[lo * N + i] * (1 - q) + arr[hi * N + i] * q) / 60;
    att.needsUpdate = true;
    geo.computeVertexNormals();
  }
  for (const [m, name] of parts) m.visible = matches(name);
  if (tracked.length) measure(h);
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
  sample(frame);
  hints();
};
$("part").onchange = () => {
  if ($("part").value === "brevis") {
    $("focus").value = "hip";
    orient("angle");
  } else if ($("focus").value === "hip") {
    $("focus").value = "pair";
    orient("front");
  }
  zoom = 1;
  sample(frame);
  hints();
};
function hints() {
  $("show").setAttribute("aria-pressed", sectionVisible);
  $("hint").textContent =
    $("focus").value === "tail"
      ? "The same tail bend drives both versions. Choose Both hips to see the femurs move."
      : sectionVisible
        ? data.hint ||
          "The animal's left is on your right when seen head-on. The coloured line marks the measured section of the left muscle. The dashed outline in V6 shows V5 at the same scale."
        : "Drag either view to rotate both. Turn on Section to compare the area of a slice through the left muscle.";
}
$("show").onclick = () => {
  sectionVisible = !sectionVisible;
  hints();
  sample(frame);
};
function orient(v) {
  angle = v;
  // Head-on looks from the head toward the tail with the back up. Side and
  // Angle stand on the animal's left, the side that changed.
  yaw = v === "front" ? -Math.PI / 2 : v === "side" ? data.sideYaw || 0 : 0;
  pitch = { front: 1.5708, belly: Math.PI, angle: 2.36, side: 1.5708 }[v];
  renderer.clippingPlanes = v === "front" ? cut : [];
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
  sectionVisible = true;
  $("focus").value = "pair";
  $("part").value = "both";
  orient(data.start || "front");
  hints();
  sample(data.still ?? 40);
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
    data.movies[innerWidth > innerHeight ? "side-by-side.mp4" : "front.mp4"];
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
  const shared = [];
  for (const [k, n, count, nv, nf, same] of data.items) {
    // A surface identical to an earlier one is stored once and drawn twice.
    let geo = shared[same];
    if (!geo) {
      geo = new T.BufferGeometry();
      const arr = new Int16Array(bytes, p, count * nv * 3);
      p += arr.byteLength;
      for (let i = nv * 3; i < arr.length; ++i) arr[i] += arr[i - nv * 3];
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
      if (count > 1) animated.push({ geo, arr, count });
    }
    shared.push(geo);
    const bone = k === "bone" || n === "RFemur",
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
    if (!span && !bone && n.startsWith("L ")) {
      const g = new T.BufferGeometry();
      g.setAttribute(
        "position",
        new T.BufferAttribute(new Float32Array(96), 3),
      );
      const line = new T.LineLoop(
        g,
        new T.LineBasicMaterial({
          color: k === A ? 0xa2d8fa : 0x70e3c3,
          transparent: true,
          depthTest: false,
          depthWrite: false,
        }),
      );
      line.frustumCulled = false;
      line.renderOrder = 10;
      groups[k].add(line);
      tracked.push({ k, n, geo, line });
    }
  }
  if (p !== bytes.byteLength) throw Error("Motion length mismatch");
  orient(data.start || "front");
  sample(data.still ?? 40);
  hints();
  $("loading").hidden = true;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
}
init().catch((err) => {
  console.error(err);
  $("loading").innerHTML =
    'Try Video or <a href="comparison.png">open the still</a>';
});
