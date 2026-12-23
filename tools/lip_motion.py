"""Generate the editable v2 mouth study on the existing idle rig at 24 fps."""

import sys
from pathlib import Path
from math import radians, degrees, cos, pi
import bpy
from mathutils import Quaternion, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_rex import load, require, frame_view, OUT
from lip_study import add_margin, skin_material, contact_report
from rex_v2 import margin
from rex_lips import CLOSURE

TARGET = OUT / "lips-v2.blend"


def ease(value):
    return (1 - cos(pi * max(0, min(1, value)))) / 2


def opening(rig):
    scene = bpy.context.scene
    require(scene.render.fps / scene.render.fps_base == 24, "Expected 24 fps source")
    jaw = rig.pose.bones["DEF-jaw"]
    bone = jaw.bone
    basis = (bone.parent.matrix_local.inverted() @ bone.matrix_local).to_euler("XYZ").x
    rig.animation_data.action = bpy.data.actions["01_Idle"]
    samples = []
    for frame in range(193):
        scene.frame_set(frame)
        t = frame / 24
        gape = ease((t - 2.1) / 1.52) * (1 - ease((t - 4) / 1.24))
        rest = ease((t - 5.1) / 1.0) * (1 - ease((t - 6.7) / 1.3))
        idle = basis + jaw.rotation_quaternion.to_euler("XYZ").x
        samples.append(idle * (1 - rest) + radians(CLOSURE) * rest - radians(19) * gape)
    # Replace only the jaw rotation on a copy. Retain the source clips for comparison.
    action = rig.animation_data.action.copy()
    action.name = "REX-03 | v2 jaw opening"
    rig.animation_data.action = action
    bag = action.layers[0].strips[0].channelbag(rig.animation_data.action_slot)
    path = jaw.path_from_id("rotation_quaternion")
    for fc in list(bag.fcurves):
        if fc.data_path == path:
            bag.fcurves.remove(fc)
    for frame, angle in enumerate(samples):
        jaw.rotation_quaternion = Quaternion((1, 0, 0), angle - basis)
        jaw.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    scene.timeline_markers.clear()
    for frame, label in [
        (0, "Idle"),
        (51, "Open"),
        (90, "Hold"),
        (96, "Close"),
        (149, "Rest"),
    ]:
        scene.timeline_markers.new(label, frame=frame)
    scene.frame_start, scene.frame_end = 0, 191
    scene.frame_set(0)
    head = rig.pose.bones["DEF-head"]
    frame_view(jaw.head + head.matrix.to_quaternion() @ Vector((0, 0.072, 0.051)), 0.42)
    return samples


def validate(samples, surfaces):
    bpy.ops.wm.open_mainfile(filepath=str(TARGET), use_scripts=False)
    deps = bpy.context.evaluated_depsgraph_get()
    rig = bpy.data.objects["TRex_Rig"]
    jaw, head = (rig.pose.bones[n] for n in ("DEF-jaw", "DEF-head"))
    for index, angle in enumerate(samples):
        bpy.context.scene.frame_set(index)
        actual = (head.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x
        require(abs(angle - actual) < 0.00002, f"Incorrect jaw angle at {index}")
        gap = CLOSURE - degrees(actual)
        wide = min(1, max(0, (gap - 5) / 24))
        flex = min(1, max(0, gap / 3.36)) * min(1, max(0, (10 - gap) / 6.64))
        if index == 149:
            require(contact_report(rig, "v2 rest") == 0, "Rest interference")
        for upper in (True, False):
            obj = bpy.data.objects["Upper margin" if upper else "Lower margin"]
            keys = obj.data.shape_keys.key_blocks
            for key, value in [("Flex at idle", flex), ("Retract at gape", wide)]:
                require(
                    abs(keys[key].value - value) < 0.001, f"{key} mismatch at {index}"
                )
            if index % 12 == 0 or index == 149:
                matrix = (
                    Matrix.Translation(jaw.head)
                    @ head.matrix.to_quaternion().to_matrix().to_4x4()
                )
                if not upper:
                    matrix = matrix @ Matrix.Rotation(-radians(gap), 4, "X")
                rest, small, large = surfaces[upper]
                verts = obj.evaluated_get(deps).data.vertices
                for k in range(0, len(verts), 101):
                    xyz = (
                        Vector(rest["points"][k]) * (1 - flex - wide)
                        + Vector(small[k]) * flex
                        + Vector(large[k]) * wide
                    )
                    require(
                        (verts[k].co - matrix @ (xyz * 0.001)).length < 0.00002,
                        f"Vertex mismatch on {index}",
                    )
    print(
        "Checked v2 animation, both correctives and sampled coordinates after reopening."
    )


def build():
    rig = load(False)
    collection = bpy.data.collections.new("REX-03 | Scaly margins v2")
    bpy.context.scene.collection.children.link(collection)
    material = skin_material()
    surfaces = {}
    for upper in (True, False):
        data = margin(upper)
        flex = margin(upper, "flex")["points"]
        wide = margin(upper, "wide")["points"]
        surfaces[upper] = (data, flex, wide)
        add_margin(upper, rig, collection, material, data=data, wide=wide, flex=flex)
    samples = opening(rig)
    bpy.data.texts.new("Read me — Lips v2").write(
        "Press Space to play the 8 second opening study. Original clips remain in the Action Editor.\n"
        "Toggle REX-03 to inspect the source teeth. Both margins use jaw-driven shape keys.\n"
        "Hypothetical tissue and motion. See species/tyrannosaurus-rex/reviews/lips-v2 and CREDITS.md.\n"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(TARGET), compress=True)
    validate(samples, surfaces)


if __name__ == "__main__":
    build()
