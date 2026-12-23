import * as T from "three";
const $ = (id) => document.getElementById(id),
  stage = $("stage"),
  canvas = document.querySelector("canvas");
const study = JSON.parse($("stats").textContent),
  stats = study.regions;
const targets = {
  Sum: [
    0,
    0,
    0,
    1110,
    "V3 retains V2’s body dimensions. Only the tail changes pose.",
  ],
  Pelvis: [
    -30,
    0,
    0,
    236,
    "The pelvis stays fixed as the tail bends. The CT body cannot confirm the attachment sites.",
  ],
  Thigh: [
    -29,
    -61,
    6,
    195,
    "The thighs have the same outer shape in both versions.",
  ],
  Root: [
    95,
    0,
    0,
    304,
    "The first mobile joint is 61 mm behind the model origin. The folded ankles stay fixed.",
  ],
  Tail: [
    320,
    -20,
    10,
    444,
    "Three CT guides set the bend. The outer tail fits much closer, although the tip still falls a little short.",
  ],
  Origin: [
    82,
    0,
    0,
    340,
    "Caudofemoralis longus connects the tail to the upper femur. The landmark dots show three possible origins on each side.",
  ],
  Hip: [
    -13,
    0,
    0,
    174,
    "Caudofemoralis brevis links the pelvis and proximal tail to the femur.",
  ],
};
const names = {
  shell: "V2 · Straight",
  new: "V3 · Articulated",
  ct: "CT body",
  anatomy: "V3 · Attachments",
};
const pairs = {
  both: ["shell", "new"],
  first: ["shell", "ct"],
  second: ["new", "ct"],
  inside: ["anatomy", "ct"],
};
let layer = "both",
  angle = "top",
  focus = "Tail",
  pitch = 0,
  yaw = 0,
  zoom = 1,
  wipe = false,
  split = 0.5;
let animationFrame;
let playing = false,
  startTime,
  amount = 1;
const links = [],
  controls = [],
  markers = [],
  meshes = [];
function pose(t) {
  amount = t;
  $("pose").value = Math.round(100 * t);
  $("percent").textContent = Math.round(100 * t) + "%";
  if (controls.length) {
    controls.slice(1).forEach((b, i) => {
      const axis = new T.Vector3(...study.angles[i]);
      const angle = axis.length() * t;
      b.quaternion.setFromAxisAngle(axis.normalize(), angle);
    });
    controls[0].updateMatrixWorld(true);
    if (meshes.length && t === 1) {
      for (const [obj, vertex, goal] of meshes) {
        const pos = obj.applyBoneTransform(
          vertex,
          new T.Vector3().fromBufferAttribute(
            obj.geometry.attributes.position,
            vertex,
          ),
        );
        if (pos.distanceTo(goal) > 0.08)
          throw Error("Incorrect posed landmark");
      }
    }
  }
  draw();
}
function stop() {
  cancelAnimationFrame(animationFrame);
  playing = false;
  $("play").textContent = "Play";
}
function tick(now) {
  if (!playing) return;
  const f = (now - startTime) / 5000;
  pose(0.5 + 0.5 * Math.cos(f * 2 * Math.PI));
  animationFrame = requestAnimationFrame(tick);
}
$("play").onclick = () => {
  if (playing) {
    stop();
    return;
  }
  playing = true;
  $("play").textContent = "Pause";
  startTime =
    performance.now() - (Math.acos(2 * amount - 1) / (2 * Math.PI)) * 5000;
  animationFrame = requestAnimationFrame(tick);
};
$("pose").oninput = () => {
  stop();
  pose(Number($("pose").value) / 100);
};
function showMuscle() {
  const part = $("muscle").value;
  const mid = part.startsWith("Caudofemoralis");
  for (const [m, n] of links) m.visible = part === "All" || n.endsWith(part);
  for (const [m, n] of markers) m.visible = part === "All" || n.endsWith(part);
  if (layer === "inside") {
    focus = mid ? "Root" : "Pelvis";
    zoom = 1;
    orient("bottom");
    if (part === "Caudofemoralis longus") focus = "Origin";
    if (part === "Caudofemoralis brevis") focus = "Hip";
  }
  update();
}
$("muscle").onchange = showMuscle;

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
        ({
          Sum: 150,
          Pelvis: 139,
          Thigh: 72,
          Root: 84,
          Tail: 92,
          Origin: 86,
          Hip: 76,
        }[focus] *
          r.width) /
          r.height,
      ) / zoom;
    cam.right = k;
    cam.left = -k;
    cam.top = (k * r.height) / r.width;
    cam.bottom = -cam.top;
    cam.updateProjectionMatrix();
    for (const [m, n] of markers)
      m.visible =
        key === "anatomy" &&
        ($("muscle").value === "All" || n.endsWith($("muscle").value));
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
  $("motion").hidden = layer === "first";
  $("pick").hidden = layer !== "inside";
  const v = stats[focus] || stats[focus === "Origin" ? "Root" : "Pelvis"];
  $("numbers").hidden = layer === "inside";
  $("numbers").style.display = layer === "inside" ? "none" : "flex";
  $("left").textContent = v.v2.mean_mm.toFixed(1) + " mm";
  $("right").textContent = v.v3.mean_mm.toFixed(1) + " mm";
  $("delta").textContent =
    (100 * (1 - v.v3.mean_mm / v.v2.mean_mm)).toFixed(0) + "%";
  $("notes").textContent =
    layer === "inside"
      ? {
          Iliotibialis:
            "Estimated path from the lateral ilium to the upper tibia.",
          Femorotibialis:
            "The estimated path runs from the femur to the upper tibia.",
          Adductores:
            "The grouped adductors link the ischium and the underside of the femur.",
          All: "Ten paired muscle groups. Dots mark selected attachments on five of them.",
          "Caudofemoralis longus": targets.Origin[4],
          "Caudofemoralis brevis": targets.Hip[4],
        }[$("muscle").value]
      : targets[focus][4];
  draw();
}
function orient(v) {
  angle = v;
  pitch = { top: 0, oblique: 0.84, side: Math.PI / 2, bottom: Math.PI }[v];
  yaw = 0;
}
for (const id of ["layer", "angle", "region"])
  $(id).onclick = (e) => {
    const v = e.target.dataset.v;
    if (!v) return;
    if (id === "layer") {
      if (v === "first") stop();
      if (v === "inside") {
        layer = v;
        showMuscle();
        return;
      }
      if (layer === "inside" && ["Origin", "Hip"].includes(focus)) {
        focus = "Root";
        orient("top");
        zoom = 1;
      }
      layer = v;
    }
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
  stop();
  pose(1);
  focus = "Tail";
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
  const palette = {
    v3: 0x59c6b1,
    ct: 0xeeb96f,
    bones: 0xe6ddc7,
    wine: 0xcc4634,
    red: 0xd75845,
    rose: 0xf67b67,
    peach: 0xffac88,
    link: 0xffffcf,
  };
  groups.shell = new T.Group();
  groups.new = new T.Group();
  groups.ct = new T.Group();
  groups.anatomy = new T.Group();
  for (const g of Object.values(groups)) {
    g.visible = false;
    world.add(g);
  }
  const points = [-21, ...study.joints];
  points.forEach((x, i) => {
    const b = new T.Bone();
    controls.push(b);
    b.position.x = x - (i ? points[i - 1] : 0);
    (i ? controls[i - 1] : world).add(b);
  });
  controls[0].updateMatrixWorld(true);
  const rig = new T.Skeleton(controls);
  for (const [kind, name, skin] of study.items) {
    const nv = dv.getUint32(ptr, true),
      nf = dv.getUint32(ptr + 4, true);
    ptr += 8;
    const g = new T.BufferGeometry(),
      arr = Float32Array.from(new Int16Array(data, ptr, 3 * nv), (v) => v / 60);
    ptr += 6 * nv;
    if (skin) {
      const ix = new Uint8Array(nv * 4),
        wt = new Float32Array(nv * 4);
      for (let i = 0; i < nv; i++) {
        ix[4 * i] = dv.getUint8(ptr + i);
        ix[4 * i + 1] = Math.min(controls.length - 1, ix[4 * i] + 1);
        wt[4 * i + 1] = dv.getUint8(ptr + nv + i) / 255;
        wt[4 * i] = 1 - wt[4 * i + 1];
      }
      g.setAttribute("skinIndex", new T.Uint8BufferAttribute(ix, 4));
      g.setAttribute("skinWeight", new T.Float32BufferAttribute(wt, 4));
      ptr += 2 * nv;
    }
    ptr = 4 * Math.ceil(ptr / 4);
    g.setAttribute("position", new T.BufferAttribute(arr, 3));
    g.setIndex(new T.BufferAttribute(new Uint32Array(data, ptr, nf * 3), 1));
    ptr += nf * 12;
    g.computeVertexNormals();
    const mat = new T.MeshStandardMaterial({
      color: palette[kind],
      roughness: 0.82,
      side: T.DoubleSide,
    });
    const mesh = skin ? new T.SkinnedMesh(g, mat) : new T.Mesh(g, mat);
    if (skin) {
      mesh.bind(rig, new T.Matrix4());
      mesh.frustumCulled = false;
    }
    if (kind === "v3") {
      groups.new.add(mesh);
      const blue = mat.clone();
      blue.color.setHex(0x7cb9da);
      groups.shell.add(new T.Mesh(g, blue));
    } else if (kind === "ct") groups.ct.add(mesh);
    else {
      groups.anatomy.add(mesh);
      if (kind !== "bones") links.push([mesh, name]);
      if (name === "WholeTail") {
        for (const a of study.anchors.filter((a) => a.bone === "WholeTail"))
          meshes.unshift([mesh, a.bone_vertex, new T.Vector3(...a.posed_mm)]);
      }
    }
  }
  if (ptr !== data.byteLength) throw Error("Mesh length mismatch");
  for (const a of study.anchors) {
    const marker = new T.Mesh(
      new T.SphereGeometry(2.05, 12, 8),
      new T.MeshBasicMaterial({
        color: a.role === "Origin" ? 0x42ecff : 0xffca42,
        depthTest: false,
        depthWrite: false,
        transparent: true,
      }),
    );
    marker.renderOrder = 10;
    marker.position.fromArray(a.anchor_mm);
    marker.position.x -= points[a.bone_group];
    controls[a.bone_group].add(marker);
    markers.push([marker, a.muscle]);
  }
  showMuscle();
  pose(amount);
  $("problem").hidden = true;
  draw();
}
start().catch((err) => {
  console.error(err);
  $("problem").hidden = false;
  $("problem").innerHTML =
    '3D unavailable. <a href="comparison.png">Open the matched views</a>';
});
