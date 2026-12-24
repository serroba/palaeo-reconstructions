// Optional and offline. Loads the reference and the candidate in headless Chromium with the
// loader, lights and two cameras HistEclipse uses, and writes matched stills and what three.js
// reports about each file. It is a test page, not the site: no site code runs here.
//
//   NODE_PATH=build/env/node_modules node tools/review/candidate_view.mjs
//
// Needs Three.js, @playwright/test with its Chromium, and cwebp on PATH. Run
// `just candidate` and `just candidate-check` first. Nothing is fetched from the network.
import { createRequire } from "node:module";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const need = createRequire(import.meta.url);
const { chromium } = need("@playwright/test");
const three = resolve(dirname(need.resolve("three")), "..");
const root = fileURLToPath(new URL("../../", import.meta.url));
const species = join(root, "species/tyrannosaurus-rex");
const version = process.argv[2] || "0.2.0";
const folder = join(root, "build/tyrannosaurus-rex", `candidate-${version}`);
const output = join(folder, "browser");
const models = {
  reference: join(species, "reference/tyrannosaurus.glb"),
  candidate: join(folder, "tyrannosaurus.glb"),
};
// The moments the Blender check chose: the start, most closed and widest jaw of each clip.
const moments = JSON.parse(await readFile(join(folder, "check.json"))).stills.moments;
const SIZE = [720, 480];
// Halfway through the 0.35 s blend, from the widest jaw of each clip into the start of the other.
const widest = Object.fromEntries(moments.filter((m) => m[2] === "widest").map((m) => [m[0], m[1] / 30]));
const fades = [["01_Idle", "02_Walk"], ["02_Walk", "01_Idle"]].map(([from, to]) => [from, widest[from], to, 0.175]);

// The page. Lights, shadows, camera, turn and scale are copied from HistEclipse's
// src/features/dinosaurs/livingAnimal.ts at 6cc57d8e plus its uncommitted viewer.
const page = `
import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const renderer = new T.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
const scene = new T.Scene();
// The site draws on its own page colour. A plain grey stands in for it here.
scene.background = new T.Color(0x8a9298);
const room = new RoomEnvironment();
const generator = new T.PMREMGenerator(renderer);
scene.environment = generator.fromScene(room, 0.06).texture;
scene.environmentIntensity = 0.3;
generator.dispose();
room.dispose();
const sun = new T.DirectionalLight(0xffedd3, 2.9);
sun.position.set(-3.7, 6, 2.6);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.1, far: 20 });
sun.shadow.camera.updateProjectionMatrix();
sun.shadow.normalBias = 0.012;
sun.shadow.bias = -0.00018;
sun.shadow.radius = 7;
const rim = new T.DirectionalLight(0xffe5bf, 4.5);
rim.position.set(2, 2, -4);
const ground = new T.Mesh(new T.PlaneGeometry(65, 65), new T.ShadowMaterial({ opacity: 0.43 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.008;
ground.receiveShadow = true;
scene.add(sun, rim, ground, new T.HemisphereLight(0xd6edff, 0xe4c39e, 0.78));
const camera = new T.PerspectiveCamera(28, 1, 0.02, 150);
renderer.domElement.addEventListener("webglcontextlost", () => console.error("WebGL context lost"));
let animal, mixer, clips, parts;

function frame(view) {
  const head = view !== "site-whole";
  const target = head ? new T.Vector3(-2.32, 1.93, 0) : new T.Vector3(-0.3, 1.21, 0);
  let distance = head ? Math.max(3.2 / camera.aspect, 3.25) : Math.max(13.7 / camera.aspect, 7.9);
  // A reader can zoom the head view in to a distance of 1. This stops at 1.7.
  if (view === "site-head-near") distance = 1.7;
  camera.position.set(head ? -0.45 : -0.62, head ? 0.07 : 0.14, 1).normalize().multiplyScalar(distance).add(target);
  camera.lookAt(target);
}

function pose(clip, seconds) {
  mixer.stopAllAction();
  mixer.clipAction(clips[clip]).reset().play();
  mixer.setTime(seconds);
}

window.load = async (url) => {
  if (animal) scene.remove(animal);
  const bytes = await (await fetch(url)).arrayBuffer();
  // The site swaps in a TextureLoader so embedded images load under its content policy.
  const loader = new GLTFLoader().register((parser) => {
    parser.textureLoader = new T.TextureLoader(parser.options.manager);
    return { name: "HistEclipseEmbeddedImages" };
  });
  const model = await loader.parseAsync(bytes, "");
  animal = new T.Group();
  animal.rotation.y = -Math.PI / 2;
  animal.scale.setScalar(6);
  animal.add(model.scene);
  parts = [];
  model.scene.traverse((part) => {
    if (!part.isMesh) return;
    part.castShadow = part.receiveShadow = true;
    part.frustumCulled = false;
    parts.push(part);
  });
  scene.add(animal);
  mixer = new T.AnimationMixer(model.scene);
  clips = Object.fromEntries(model.animations.map((clip) => [clip.name, clip]));
  for (const name of ["01_Idle", "02_Walk"]) if (!clips[name]) throw new Error("Missing movement");
  pose("01_Idle", 0);
  scene.updateMatrixWorld(true);
  const box = new T.Box3().setFromObject(animal);
  return {
    bytes: bytes.byteLength,
    extensions: model.parser.json.extensionsUsed || [],
    clips: Object.fromEntries(model.animations.map((clip) => [clip.name, {
      seconds: clip.duration,
      tracks: clip.tracks.length,
      lipTracks: clip.tracks.filter((track) => track.name.endsWith(".morphTargetInfluences")).length,
    }])),
    meshes: parts.map((part) => ({
      name: part.name, material: part.material.name, skinned: !!part.isSkinnedMesh,
      vertices: part.geometry.attributes.position.count,
      lipShapes: part.morphTargetDictionary ? Object.keys(part.morphTargetDictionary) : [],
      vertexColours: part.material.vertexColors,
    })),
    boxInSiteUnits: { min: box.min.toArray(), max: box.max.toArray() },
  };
};

// Play a clip through and compare the weights three.js holds with the keys in the file.
window.sweep = (clip) => {
  const track = clips[clip].tracks.find((item) => item.name.endsWith(".morphTargetInfluences"));
  if (!track) return null;
  const width = track.getValueSize();
  const morphed = parts.filter((part) => part.morphTargetInfluences);
  let worst = 0;
  const low = Array(width).fill(Infinity), high = Array(width).fill(-Infinity);
  for (let key = 0; key < track.times.length; key++) {
    pose(clip, track.times[key]);
    for (const part of morphed) for (let i = 0; i < width; i++) {
      const held = part.morphTargetInfluences[i];
      worst = Math.max(worst, Math.abs(held - track.values[key * width + i]));
      low[i] = Math.min(low[i], held);
      high[i] = Math.max(high[i], held);
    }
  }
  return { keys: track.times.length, parts: morphed.length, largestDifference: worst, low, high };
};

function draw(view, width, height) {
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  frame(view);
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL("image/png");
}

window.shot = (clip, seconds, view, width, height) => {
  pose(clip, seconds);
  return draw(view, width, height);
};

// What the site does when Walk or Stand is pressed, stopped part of the way through its blend.
window.fade = (from, seconds, to, into, view, width, height) => {
  pose(from, seconds);
  mixer.clipAction(clips[to]).reset().play().crossFadeFrom(mixer.clipAction(clips[from]), 0.35, false);
  mixer.update(into);
  const lips = parts.find((part) => part.morphTargetInfluences);
  return { picture: draw(view, width, height), lipWeights: lips ? [...lips.morphTargetInfluences] : null };
};
window.ready = true;
`;

const origin = "http://candidate.test";
const html = `<!doctype html><script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><script type="module" src="/view.js"></script>`;
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: ["--enable-unsafe-swiftshader"],
});
const report = { three: need(join(three, "package.json")).version, said: [], models: {} };
// A drawing that never returns is a result to report, not a reason to wait for ever.
const within = (seconds, what, work) =>
  Promise.race([
    work,
    new Promise((_, refuse) => setTimeout(() => refuse(new Error(`No answer in ${seconds} s: ${what}`)), seconds * 1000)),
  ]);
const save = (file, picture) =>
  execFileSync("cwebp", ["-quiet", "-q", "85", "-o", file, "--", "-"], {
    input: Buffer.from(picture.split(",")[1], "base64"),
  });
let failed = null;
try {
  const tab = await browser.newPage();
  tab.on("pageerror", (error) => report.said.push(String(error)));
  tab.on("console", (message) => {
    if (["warning", "error"].includes(message.type())) report.said.push(message.text());
  });
  await tab.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (url.origin !== origin) return route.abort();
    if (path === "/") return route.fulfill({ contentType: "text/html", body: html });
    if (path === "/view.js") return route.fulfill({ contentType: "text/javascript", body: page });
    if (path.endsWith(".glb") && models[path.slice(1, -4)])
      return route.fulfill({ contentType: "model/gltf-binary", path: models[path.slice(1, -4)] });
    if (path.startsWith("/three/") && path.endsWith(".js"))
      return route.fulfill({ contentType: "text/javascript", path: join(three, path.slice("/three/".length)) });
    return route.abort();
  });
  await tab.goto(origin + "/");
  await tab.waitForFunction(() => window.ready);
  for (const who of Object.keys(models)) {
    const facts = await within(120, `loading ${who}`, tab.evaluate((url) => window.load(url), `/${who}.glb`));
    facts.lipWeights = {};
    for (const clip of ["01_Idle", "02_Walk"])
      facts.lipWeights[clip] = await tab.evaluate((name) => window.sweep(name), clip);
    report.models[who] = facts;
    for (const [clip, moment, label] of moments) {
      if (!facts.clips[clip]) continue;
      for (const view of ["site-whole", "site-head", "site-head-near"]) {
        const file = join(output, `${clip}-${label}-${view}-${who}.webp`);
        const drawing = tab.evaluate((args) => window.shot(...args), [clip, moment / 30, view, ...SIZE]);
        save(file, await within(120, file, drawing));
      }
    }
    facts.fades = {};
    for (const [from, seconds, to, into] of fades) {
      const file = join(output, `fade-${from}-to-${to}-site-head-near-${who}.webp`);
      const blend = tab.evaluate((args) => window.fade(...args), [from, seconds, to, into, "site-head-near", ...SIZE]);
      const { picture, lipWeights } = await within(120, file, blend);
      save(file, picture);
      facts.fades[`${from} at ${seconds.toFixed(2)} s to ${to}, ${into} s in`] = { lipWeights };
    }
    console.log(who, "loaded and drawn");
  }
} catch (error) {
  failed = report.failed = String(error);
}
await writeFile(join(output, "browser.json"), JSON.stringify(report, null, 2) + "\n");
console.log(failed ? "Stopped early." : "Browser stills written.", "See", join(output, "browser.json"));
if (report.said.length) console.log("The page said:", report.said);
if (failed) console.error(failed);
// A stalled page can also stall an orderly close.
await Promise.race([browser.close(), new Promise((done) => setTimeout(done, 5000))]);
process.exit(failed ? 1 : 0);
