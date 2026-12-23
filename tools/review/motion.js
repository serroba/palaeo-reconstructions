import * as T from "three";

// Update the rig once per frame, then change only the margin meshes for the second render.
export function setupMotion({
  versions,
  g,
  scene,
  camera,
  renderer,
  head,
  jaw,
  mixer,
  group,
}) {
  const attachment = new T.Group();
  scene.add(attachment);
  versions.flat().forEach((o) => attachment.add(o));
  let active;
  const rad = Math.PI / 180;
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const ease = (x) => (1 - Math.cos(Math.PI * clamp(x))) / 2;
  const pair = document.createElement("canvas");
  const rows = Math.ceil(versions.length / 2);
  const ctx = pair.getContext("2d");
  window.motion = (name, time, width, height) => {
    const clip = g.animations[name === "walk" ? 1 : 0];
    if (clip !== active) {
      mixer.stopAllAction();
      mixer.clipAction(clip).reset().play();
      active = clip;
    }
    mixer.setTime(time);
    const phase = time / clip.duration;
    let angle = name === "walk" ? 156 : 178;
    let gape = 0;
    if (name === "open") {
      angle = 178 - 33 * (1 - Math.cos(phase * Math.PI * 2)) * 0.5;
      gape = ease((time - 2.1) / 1.52) * (1 - ease((time - 4.0) / 1.24));
      const rest = ease((time - 5.1) / 1.0) * (1 - ease((time - 6.7) / 1.3));
      const pose =
        T.MathUtils.lerp(
          (2 * Math.atan2(jaw.quaternion.x, jaw.quaternion.w)) / rad,
          11.2,
          rest,
        ) -
        19 * gape;
      jaw.quaternion.setFromAxisAngle(new T.Vector3(1, 0, 0), pose * rad);
    }
    group.updateMatrixWorld(true);
    const gap =
      11.2 - (2 * Math.atan2(jaw.quaternion.x, jaw.quaternion.w)) / rad;
    jaw.getWorldPosition(attachment.position);
    head.getWorldQuaternion(attachment.quaternion);
    const center = new T.Vector3(0, 75, 50 - 23 * gape)
      .applyQuaternion(attachment.quaternion)
      .add(attachment.position);
    camera.up.set(0, 0, 1);
    camera.position
      .set(460 * Math.cos(angle * rad), 460 * Math.sin(angle * rad), 22)
      .add(center);
    camera.lookAt(center);
    const span = 281 + 53 * gape;
    Object.assign(camera, {
      left: -span / 2,
      right: span / 2,
      top: (span * height) / width / 2,
      bottom: (-span * height) / width / 2,
    });
    camera.updateProjectionMatrix();
    if (pair.width !== width * 2 || pair.height !== height * rows) {
      renderer.setSize(width, height);
      pair.width = width * 2;
      pair.height = height * rows;
    }
    const large = clamp((gap - 5) / 24);
    const small = clamp(gap / 3.36) * clamp((10 - gap) / 6.64);
    versions.forEach((shells) => {
      if (!shells.length) return;
      shells[1].rotation.x = -gap * rad;
      for (const o of shells) {
        o.morphTargetInfluences[0] = large;
        if (o.morphTargetInfluences.length > 1)
          o.morphTargetInfluences[1] = small;
      }
    });
    for (let index = 0; index < versions.length; index++) {
      versions.forEach((shells, id) =>
        shells.forEach((o) => (o.visible = id === index)),
      );
      renderer.render(scene, camera);
      ctx.drawImage(
        renderer.domElement,
        (index % 2) * width,
        Math.floor(index / 2) * height,
      );
    }
    return pair.toDataURL("image/jpeg", 0.965);
  };
}
