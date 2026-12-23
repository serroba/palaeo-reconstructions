"""Run in Blender with -- seed, -- check or -- study. Never write to the master."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ROOT / "species" / "tyrannosaurus-rex"
META = json.loads((SPECIES / "manifest.json").read_text())
REFERENCE = META["reference"]
OUT = ROOT / "build" / META["id"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(seed):
    if seed:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        original = SPECIES / META["provenance"]["file"]
        bpy.ops.import_scene.gltf(filepath=str(original))
    else:
        bpy.ops.wm.open_mainfile(filepath=str(SPECIES / META["source"]), use_scripts=False)
    rig = bpy.data.objects["TRex_Rig"]
    require(len(rig.data.bones) == REFERENCE["joints"], "Unexpected rig")
    for role in REFERENCE["roles"].values():
        require(role in rig.pose.bones, f"Missing bone {role}")
    for name, seconds in REFERENCE["clips_seconds"].items():
        action = bpy.data.actions[name]
        start, end = action.frame_range
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        require(abs((end - start) / fps - seconds) < 0.001, f"Duration changed for {name}")
    images = [i for i in bpy.data.images if i.type == 'IMAGE']
    require(len(images) >= REFERENCE["images"], "Missing images")
    require(all(i.packed_file for i in images), "Unpacked textures")
    require(max(i.size[0] for i in images) >= 4096, "Expected full resolution textures")
    print(f"Checked {len(rig.data.bones)} bones, {len(images)} packed images and four actions")
    return rig


def frame_view(centre, distance):
    for area in bpy.context.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        view = area.spaces.active
        view.overlay.show_overlays = False
        view.shading.type = 'MATERIAL'
        view.shading.studio_light = 'forest.exr'
        view.region_3d.view_distance = distance
        view.region_3d.view_location = centre
        view.region_3d.view_rotation = Vector((1, 0.34, -0.09)).to_track_quat('-Z', 'Y')


def seed(rig):
    for action in bpy.data.actions:
        action.use_fake_user = True
    for obj in bpy.context.scene.objects:
        obj.select_set(False)
    helper = bpy.data.objects.get("Icosphere")
    if helper:
        helper.hide_render = True
        helper.hide_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 0, 191
    scene.frame_set(0)
    frame_view(Vector((0, -0.04, 0.2)), 1.35)
    info = bpy.data.texts.new("Read me — Tyrannosaurus")
    origin = META["provenance"]
    info.write("\n".join([
        origin["credit"], origin["page"], origin["licence"],
        "Imported from the original GLB with packed textures and a framed viewport.",
        "Space plays idle. Enable overlays for the rig. See the Action Editor for all clips.",
        "Baked deformation rig. Anatomical skeleton and muscles remain to be built.",
        "Source scale preserved. All movement, tooth exposure and colours are interpretations."
    ]))


def study(rig):
    # Hold the rest of the animal at idle. Sample only the local rotation of the jaw.
    scene = bpy.context.scene
    jaw = rig.pose.bones[REFERENCE["roles"]["jaw"]]
    require(jaw.rotation_mode == 'QUATERNION', "Expected quaternion rotations")
    idle = bpy.data.actions["01_Idle"]
    poses = []
    for name, clip, frame in [
        ("Rest reference", idle, 0),
        ("Bite sample", bpy.data.actions["04_Attack"], 48),
        ("Wide gape", bpy.data.actions["04_Attack"], 34),
    ]:
        rig.animation_data.action = clip
        scene.frame_set(frame)
        poses.append((name, jaw.rotation_quaternion.copy()))
    rig.animation_data.action = idle
    scene.frame_set(0)
    require(abs(poses[0][1].dot(poses[1][1])) < 0.9999, "Bite pose did not change")
    require(abs(poses[0][1].dot(poses[2][1])) < 0.98, "Wide gape did not change")
    # Freeze all pose bones at their evaluated values before keying the comparison.
    matrices = {bone.name: bone.matrix_basis.copy() for bone in rig.pose.bones}
    rig.animation_data_clear()
    for bone in rig.pose.bones:
        bone.matrix_basis = matrices[bone.name]
    scene.timeline_markers.clear()
    scene.frame_start, scene.frame_end = 1, 3
    for index, (label, rotation) in enumerate(poses, 1):
        jaw.rotation_quaternion = rotation
        jaw.keyframe_insert(data_path="rotation_quaternion", frame=index)
        scene.timeline_markers.new(label, frame=index)
    rig.animation_data.action.name = "Jaw comparison only"
    for index, (label, rotation) in enumerate(poses, 1):
        scene.frame_set(index)
        require(abs(jaw.rotation_quaternion.dot(rotation)) > 0.99999, f"Bad key at {label}")
        print(index, label, list(jaw.rotation_quaternion))
    scene.frame_set(1)
    frame_view(rig.matrix_world @ ((jaw.head + jaw.tail) / 2), 0.36)


if __name__ == "__main__":
    mode = sys.argv[sys.argv.index("--") + 1]
    require(mode in ("check", "seed", "study"), "Expected check, seed or study")
    rig = load(mode == "seed")
    if mode != "check":
        (seed if mode == "seed" else study)(rig)
        OUT.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / (mode + ".blend")), compress=True)
