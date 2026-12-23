import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
const renderer = new T.WebGLRenderer({
  antialias: true,
  preserveDrawingBuffer: true,
});
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.84;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
const scene = new T.Scene(),
  camera = new T.OrthographicCamera(-100, 100, 75, -75, 0.1, 2000);
const room = new RoomEnvironment(),
  pm = new T.PMREMGenerator(renderer);
scene.environment = pm.fromScene(room, 0.04).texture;
scene.environmentIntensity = 0.4;
pm.dispose();
room.dispose();
scene.background = new T.Color(0x1c3137);
const main = new T.DirectionalLight(0xffeed6, 2.35);
main.position.set(-220, 160, 310);
main.castShadow = true;
main.shadow.mapSize.set(2048, 2048);
main.target.position.set(0, 90, 32);
Object.assign(main.shadow.camera, {
  left: -180,
  right: 180,
  top: 180,
  bottom: -180,
  near: 0.1,
  far: 900,
});
main.shadow.camera.updateProjectionMatrix();
main.shadow.normalBias = 0.13;
main.shadow.bias = -0.00006;
main.shadow.radius = 4;
const rim = new T.DirectionalLight(0xffeac8, 4);
rim.position.set(180, -120, 190);
scene.add(
  main,
  main.target,
  rim,
  new T.HemisphereLight(0xcce2ff, 0xd6b596, 0.75),
);
const group = new T.Group();
scene.add(group);
async function init() {
  const g = await new GLTFLoader().loadAsync("original.glb");
  const animal = g.scene;
  group.add(animal);
  animal.updateMatrixWorld(true);
  const head = animal.getObjectByName("DEF-head"),
    jaw = animal.getObjectByName("DEF-jaw");
  const mixer = new T.AnimationMixer(animal);
  mixer.clipAction(g.animations[0]).play();
  mixer.setTime(0);
  animal.updateMatrixWorld(true);
  const q = head.getWorldQuaternion(new T.Quaternion()).invert();
  group.position
    .copy(jaw.getWorldPosition(new T.Vector3()))
    .applyQuaternion(q)
    .multiplyScalar(-1000);
  group.quaternion.copy(q);
  group.scale.setScalar(1000);
  animal.traverse((p) => {
    if (p.isMesh) {
      p.frustumCulled = false;
      p.receiveShadow = p.castShadow = true;
    }
  });
  const idle = jaw.quaternion.clone();
  const att = g.animations[3].tracks.find(
    (t) => t.name === "DEF-jaw.quaternion",
  );

  let mat;
  animal.traverse((o) => {
    if (o.material?.name === "TRex_Head_v3") mat = o.material;
  });
  const build = (patches) =>
    patches.map((p) => {
      const geo = new T.BufferGeometry();
      geo.setAttribute(
        "position",
        new T.Float32BufferAttribute(p.points.flat(), 3),
      );
      geo.setAttribute(
        "uv",
        new T.Float32BufferAttribute(
          p.uv.flatMap(([u, v]) => [u, 1 - v]),
          2,
        ),
      );
      geo.setAttribute("color", new T.Float32BufferAttribute(p.tint.flat(), 4));
      geo.setIndex(p.triangles.flat());
      geo.computeVertexNormals();
      const wide = geo.clone();
      wide.setAttribute(
        "position",
        new T.Float32BufferAttribute(p.wide.flat(), 3),
      );
      wide.computeVertexNormals();
      geo.morphAttributes.position = [wide.attributes.position];
      geo.morphAttributes.normal = [wide.attributes.normal];
      if (p.flex) {
        const flex = geo.clone();
        flex.setAttribute(
          "position",
          new T.Float32BufferAttribute(p.flex.flat(), 3),
        );
        flex.computeVertexNormals();
        geo.morphAttributes.position.push(flex.attributes.position);
        geo.morphAttributes.normal.push(flex.attributes.normal);
      }
      const material = mat.clone();
      material.vertexColors = true;
      material.transparent = p.tint.some((t) => t[3] < 1);
      const o = new T.Mesh(geo, material);
      o.castShadow = true;
      o.receiveShadow = true;
      scene.add(o);
      return o;
    });

  const shells = build(await (await fetch("patch.json")).json());
  if (location.search === "?motion" || location.search === "?history") {
    const v2 = build(await (await fetch("next.json")).json());
    const { setupMotion } = await import("./motion.js");
    const versions = [shells, v2];
    if (location.search === "?history") {
      // No lip geometry for the unmodified reference in the first quadrant.
      versions.unshift([]);
      versions.push(build(await (await fetch("v3.json")).json()));
    }
    setupMotion({
      versions,
      g,
      scene,
      camera,
      renderer,
      head,
      jaw,
      mixer,
      group,
    });
    window.ready = true;
    return;
  }
  window.draw = (angle, pose, mode, width, height) => {
    if (pose === "idle") jaw.quaternion.copy(idle);
    else if (pose === "bite" || pose === "gape")
      jaw.quaternion.fromArray(att.values, (pose === "bite" ? 60 : 42) * 4);
    else
      jaw.quaternion.setFromAxisAngle(
        new T.Vector3(1, 0, 0),
        (+pose * Math.PI) / 180,
      );
    shells.forEach((o) => (o.visible = mode !== "base"));
    shells[1].rotation.x =
      2 * Math.atan2(jaw.quaternion.x, jaw.quaternion.w) -
      (11.2 * Math.PI) / 180;
    shells.forEach(
      (o) =>
        (o.morphTargetInfluences[0] = Math.min(
          1,
          Math.max(0, ((-shells[1].rotation.x * 180) / Math.PI - 5) / 24),
        )),
    );
    const a = (angle * Math.PI) / 180;
    const center = new T.Vector3(0, 72, pose === "gape" ? -2 : 51);
    camera.up.set(0, 0, 1);
    camera.position.set(460 * Math.cos(a), 460 * Math.sin(a), 23).add(center);
    camera.lookAt(center);
    const span = pose === "gape" ? 380 : 285;
    Object.assign(camera, {
      left: -span / 2,
      right: span / 2,
      top: (span * height) / width / 2,
      bottom: (-span * height) / width / 2,
    });
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL();
  };
  window.ready = true;
}
init();
