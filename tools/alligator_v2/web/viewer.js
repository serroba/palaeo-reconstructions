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
    "The changes concentrate behind the ribs. Compare the two silhouettes, then switch to V2 / CT.",
  ],
  Pelvis: [
    18,
    0,
    0,
    380,
    "Look at the join between the hips and tail. The score samples the central pelvic band only.",
  ],
  Thigh: [
    -29,
    -61,
    6,
    195,
    "Look at the width of the upper leg between the hip and knee. Both mirrored sides contribute to this score.",
  ],
  Root: [
    77,
    0,
    0,
    270,
    "The revised tail is broader and less angular. The CT surface also includes the animal’s armour.",
  ],
  Tail: [
    341,
    -18,
    10,
    409,
    `The CT tail curves away from the straight skeleton. After centering each cross-section, overlap is ${stats.Tail.v1.centered_dice_pct.toFixed(0)}% for V1 and ${stats.Tail.v2.centered_dice_pct.toFixed(0)}% for V2.`,
  ],
};
const names = {
  shell: "V1 · Envelopes",
  new: "V2 · Muscles added",
  anatomy: "Muscle estimates",
  ct: "CT body",
};
const pairs = {
  both: ["shell", "new"],
  first: ["shell", "ct"],
  second: ["new", "ct"],
  inside: ["anatomy", "ct"],
};
let layer = "both",
  angle = "top",
  focus = "Pelvis",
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
  for (const [i, key] of pairs[layer].entries()) {
    const r = $(i === 1 ? "b" : "a").getBoundingClientRect();
    const l = r.left - root.left,
      b = root.bottom - r.bottom;
    renderer.setViewport(l, b, r.width, r.height);
    if (wipe) {
      const v = Math.round(w * split);
      renderer.setScissor(i === 1 ? v : 0, 0, i === 1 ? w - v : v, h);
    } else renderer.setScissor(l, b, r.width, r.height);
    const k =
      Math.max(
        width / 2,
        ({ Sum: 150, Pelvis: 139, Thigh: 72, Root: 84, Tail: 64 }[focus] *
          r.width) /
          r.height,
      ) / zoom;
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
  pairs[layer].forEach((key, i) => {
    const label = $(i ? "reference" : "name");
    label.textContent = names[key];
    label.style.color = {
      shell: "#a8d9ff",
      new: "#72e2c5",
      ct: "#ffcd83",
      anatomy: "#ffab91",
    }[key];
  });
  $("wipe").setAttribute("aria-pressed", wipe);
  stage.classList.toggle("wipe", wipe);
  $("split").style.left = split * 100 + "%";
  $("split").setAttribute("aria-valuenow", Math.round(split * 100));
  $("zoom").value = zoom;
  const v = stats[focus];
  $("left").textContent = v.v1.mean_mm.toFixed(1) + " mm";
  $("right").textContent = v.v2.mean_mm.toFixed(1) + " mm";
  $("delta").textContent =
    (100 * (1 - v.v2.mean_mm / v.v1.mean_mm)).toFixed(0) + "%";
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
  focus = "Pelvis";
  layer = "both";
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
    ["shell", 0x7cb9da],
    ["ct", 0xeeb96f],
    ["new", 0x59c6b1],
    ["wine", 0xa33b38],
    ["red", 0xd75845],
    ["rose", 0xf67b67],
    ["peach", 0xffac88],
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
      }),
    );
    groups[kind] = mesh;
    mesh.visible = false;
    world.add(mesh);
  }
  groups.anatomy = new T.Group();
  for (const k of ["wine", "red", "rose", "peach", "bones"]) {
    groups[k].visible = true;
    groups.anatomy.add(groups[k]);
  }
  groups.anatomy.visible = false;
  world.add(groups.anatomy);
  $("problem").hidden = true;
  draw();
}
start().catch((err) => {
  console.error(err);
  $("problem").hidden = false;
  $("problem").innerHTML =
    '3D unavailable. <a href="comparison.png">Open the matched views</a>';
});
