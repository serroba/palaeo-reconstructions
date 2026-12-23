import * as T from "three";
const $ = (id) => document.getElementById(id),
  stage = $("stage"),
  canvas = document.querySelector("canvas");
const stats = JSON.parse($("stats").textContent);
const targets = {
  Sum: [
    0,
    0,
    0,
    1110,
    "The torso comes close. The tail accounts for over half the missing volume. Switch to Angle or use Wipe to compare the outlines.",
  ],
  Head: [
    -446,
    -18,
    5,
    250,
    "The bony envelope captures the snout length. It misses the eye contours and the depth below the jaw.",
  ],
  Neck: [
    -355,
    -7,
    6,
    218,
    "The narrow connection between the skull and trunk leaves too little room for the neck tissues.",
  ],
  Torso: [
    -172,
    0,
    0,
    445,
    "The torso volumes nearly agree. The CT surface shows armour and a less angular outline.",
  ],
  Thigh: [
    -38,
    -68,
    4,
    230,
    "The right thigh is too slender, especially near the hip. Switch to Bones to see how little of the thigh is occupied by the femur.",
  ],
  Tail: [
    249,
    0,
    0,
    623,
    "The two skeletal sections leave a visible waist. The actual tail is fuller and curves toward its tip.",
  ],
};
const names = {
  shell: "Reconstruction",
  raw: "MuSkeMo segments",
  bones: "Source bones",
};
let layer = "shell",
  angle = "top",
  focus = "Sum",
  pitch = 0,
  yaw = 0,
  zoom = 1,
  wipe = false,
  split = 0.5;
const groups = {},
  world = new T.Scene(),
  cam = new T.OrthographicCamera(-1, 1, 1, -1, 1, 6000);
let renderer;
const draw = () => {
  if (!renderer || !groups.ct) return;
  const w = stage.clientWidth,
    h = stage.clientHeight;
  if (
    canvas.clientWidth &&
    (canvas.width !== Math.floor(w * renderer.getPixelRatio()) ||
      canvas.height !== Math.floor(h * renderer.getPixelRatio()))
  )
    renderer.setSize(w, h, false);
  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);
  const [x, y, z, width] = targets[focus];
  const centre = new T.Vector3(x, y, z);

  // Rotate about the animal's long axis first, then yaw in the scan plane.
  cam.quaternion.setFromEuler(new T.Euler(pitch, 0, yaw, "ZXY"));
  cam.position
    .copy(new T.Vector3(0, 0, 2000).applyQuaternion(cam.quaternion))
    .add(centre);
  const root = stage.getBoundingClientRect();
  for (const key of [layer, "ct"]) {
    const r = $(key == "ct" ? "b" : "a").getBoundingClientRect();
    const l = r.left - root.left,
      b = root.bottom - r.bottom;
    renderer.setViewport(l, b, r.width, r.height);
    if (wipe) {
      const v = Math.round(w * split);
      renderer.setScissor(key == "ct" ? v : 0, 0, key == "ct" ? w - v : v, h);
    } else renderer.setScissor(l, b, r.width, r.height);
    const k = Math.max(width / 2, (width * 0.177 * r.width) / r.height) / zoom;
    cam.right = k;
    cam.left = -k;
    cam.top = (k * r.height) / r.width;
    cam.bottom = -cam.top;
    cam.updateProjectionMatrix();
    groups[key].visible = true;
    renderer.render(world, cam);
    groups[key].visible = false;
  }
};
function update() {
  for (const [id, value] of [
    ["layer", layer],
    ["angle", angle],
    ["region", focus],
  ]) {
    for (const el of $(id).children)
      el.setAttribute("aria-pressed", el.dataset.v === value);
  }
  $("name").textContent = names[layer];
  $("wipe").setAttribute("aria-pressed", wipe);
  stage.classList.toggle("wipe", wipe);
  $("split").style.left = split * 100 + "%";
  $("split").setAttribute("aria-valuenow", Math.round(split * 100));
  $("zoom").value = zoom;
  const v = stats[focus],
    fmt = (m) =>
      focus == "Sum" || focus == "Torso"
        ? (m / 1e6).toFixed(2) + " L"
        : (m / 1e3).toFixed(1) + " mL";
  $("left").textContent = fmt(v.estimate);
  $("right").textContent = fmt(v.ct);
  $("delta").textContent = v.error_pct.toFixed(1).replace("-", "−") + "%";
  $("notes").textContent = targets[focus][4];
  draw();
}
function orient(v) {
  angle = v;
  pitch = { top: 0, oblique: 0.84, side: Math.PI / 2 }[v];
  yaw = 0;
}
for (const id of ["layer", "angle", "region"])
  $(id).onclick = (e) => {
    const v = e.target.dataset.v;
    if (!v) return;
    if (id == "layer") layer = v;
    if (id == "angle") orient(v);
    if (id == "region") {
      focus = v;
      zoom = 1;
    }
    update();
  };
$("wipe").onclick = () => {
  wipe = !wipe;
  split = 0.5;
  update();
};
$("reset").onclick = () => {
  focus = "Sum";
  layer = "shell";
  orient("top");
  zoom = 1;
  split = 0.5;
  wipe = false;
  update();
};
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));
function magnify(v) {
  zoom = clamp(v, 1, 5);
  $("zoom").value = zoom;
  draw();
}
$("plus").onclick = () => magnify(zoom * 1.3);
$("minus").onclick = () => magnify(zoom / 1.3);
$("zoom").oninput = (e) => magnify(+e.target.value);
stage.onwheel = (e) => {
  e.preventDefault();
  magnify(zoom * Math.exp(-e.deltaY * 0.002));
};
$("split").onkeydown = (e) => {
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    split = clamp(split + (e.key == "ArrowLeft" ? -0.04 : 0.04), 0.02, 0.98);
    update();
  }
};
let points = new Map(),
  sliding = false;
stage.onpointerdown = (e) => {
  stage.setPointerCapture(e.pointerId);
  points.set(e.pointerId, e);
  sliding = e.target.id == "split";
};
const distance = () => {
  const [a, b] = points.values();
  return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
};
stage.onpointermove = (e) => {
  const p = points.get(e.pointerId);
  if (!p) return;
  const d = points.size == 2 ? distance() : 0;
  points.set(e.pointerId, e);
  if (d) {
    magnify((zoom * distance()) / d);
    return;
  }
  if (sliding)
    split = clamp(
      (e.clientX - stage.getBoundingClientRect().left) / stage.clientWidth,
      0.01,
      0.99,
    );
  else {
    pitch -= (e.clientY - p.clientY) * 0.011;
    yaw += (e.clientX - p.clientX) * 0.006;
    angle = "";
  }
  update();
};
stage.onpointerup =
  stage.onpointercancel =
  stage.onlostpointercapture =
    (e) => points.delete(e.pointerId);
new ResizeObserver(draw).observe(stage);
update();
async function start() {
  renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.autoClear = false;
  renderer.setClearColor(0x172b32, 0);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  world.add(new T.HemisphereLight(0xf8ffff, 0x788b9c, 1.2));
  cam.add(
    new T.DirectionalLight(0xfff4e4, 2.15),
    new T.DirectionalLight(0xdcf8ff, 1.5),
  );
  cam.children[0].position.set(-4, 6, 4);
  cam.children[1].position.set(2, 1, -3);
  for (const light of cam.children) {
    light.target.position.set(0, 0, 0);
  }
  world.add(cam);
  const response = await fetch(window.embeddedShapes || "shapes.bin");
  if (!response.ok) throw Error("Mesh request failed");
  const data = await response.arrayBuffer(),
    dv = new DataView(data);
  let ptr = 0;
  for (const [kind, color] of [
    ["shell", 0x59c6b1],
    ["ct", 0xeeb96f],
    ["raw", 0x59c6b1],
    ["bones", 0xe6ddc7],
  ]) {
    const nv = dv.getUint32(ptr, true),
      nf = dv.getUint32(ptr + 4, true);
    ptr += 8;
    const g = new T.BufferGeometry(),
      arr = Float32Array.from(new Int16Array(data, ptr, 3 * nv), (v) => v / 60);
    ptr = 4 * Math.ceil((ptr + nv * 6) / 4);
    g.setAttribute("position", new T.BufferAttribute(arr, 3));
    g.setIndex(new T.BufferAttribute(new Uint32Array(data, ptr, nf * 3), 1));
    ptr += nf * 12;
    g.computeVertexNormals();
    const mesh = new T.Mesh(
      g,
      new T.MeshStandardMaterial({
        color,
        roughness: 0.84,
        side: T.DoubleSide,
        flatShading: kind == "raw",
      }),
    );
    groups[kind] = mesh;
    mesh.visible = false;
    world.add(mesh);
  }
  $("problem").hidden = true;
  draw();
}
start().catch((err) => {
  console.error(err);
  $("problem").hidden = false;
  $("problem").innerHTML =
    '3D unavailable. <a href="comparison.png">Open the matched views</a>';
});
