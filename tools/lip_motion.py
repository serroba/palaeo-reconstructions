"""Generate the editable mouth study on the existing idle rig at 24 fps."""

import sys
from math import cos, degrees, pi, radians
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_rex import OUT, frame_view, load, require
from lip_study import add_margin, contact_report, skin_material
from rex_lips import CLOSURE

VERSION = "v3" if "--v3" in sys.argv else "v2"
if VERSION == "v3":
    from rex_v3 import margin
else:
    from rex_v2 import margin

TARGET = OUT / f"lips-{VERSION}.blend"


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
    action.name = f"REX-03 | {VERSION} jaw opening"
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


def check_chin(rig):
    """Re-sample the v3 jaw sections after reopening, at the reference rest frame."""
    from math import sin

    from mathutils.bvhtree import BVHTree
    from rex_v3 import CHIN

    obj = bpy.data.objects["Tirannosaurus_Rex_v3"].evaluated_get(
        bpy.context.evaluated_depsgraph_get()
    )
    jaw, head = (rig.pose.bones[n] for n in ("DEF-jaw", "DEF-head"))
    axes = (
        Matrix.Translation(jaw.head) @ head.matrix.to_quaternion().to_matrix().to_4x4()
    ).inverted()
    verts = [(axes @ v.co) * 1000 for v in obj.data.vertices]
    j = obj.vertex_groups["DEF-jaw"].index
    weights = [
        sum(g.weight for g in v.groups if g.group == j) for v in obj.data.vertices
    ]
    faces = [
        p.vertices[:]
        for p in obj.data.polygons
        if p.material_index == 1
        and sum(weights[v] for v in p.vertices) / len(p.vertices) >= 0.5
    ]
    tree = BVHTree.FromPolygons(verts, faces, all_triangles=True)
    for station, *expected in CHIN:
        u = 210 - 220 * round((210 - station) * 184 / 220) / 184
        t = radians(max(u - 120, 0))
        result = []
        for z in (-4, 5):
            origin = Vector((max(0, min(4, (u - 60) / 15)), min(u, 120), z))
            for side in (-1, 1):
                ray = Vector((side * cos(t), sin(t), 0))
                hit = tree.ray_cast(origin + ray * 85, -ray)[0]
                require(hit is not None, f"No jaw hit at station {station}")
                result.append(round((hit - origin).dot(ray), 1))
        require(
            result == expected,
            f"Recheck station {station}. Measured {result}, stored {expected}",
        )
    print(f"Checked {len(CHIN) * 4} source jaw radii.")


def validate(samples, surfaces):
    bpy.ops.wm.open_mainfile(filepath=str(TARGET), use_scripts=False)
    deps = bpy.context.evaluated_depsgraph_get()
    rig = bpy.data.objects["TRex_Rig"]
    if VERSION == "v3":
        for name in ("Upper margin", "Lower margin"):
            mesh = bpy.data.objects[name].data
            mask = mesh.color_attributes["Margin tint"]
            alphas = [c.color[3] for c in mask.data]
            require(
                abs(min(alphas) - 0.25) < 1e-6 and max(alphas) == 1, "Missing root mask"
            )
            mat = mesh.materials[0]
            shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            require(shader.inputs["Alpha"].is_linked, "Disconnected root mask")
    jaw, head = (rig.pose.bones[n] for n in ("DEF-jaw", "DEF-head"))
    for index, angle in enumerate(samples):
        bpy.context.scene.frame_set(index)
        actual = (head.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x
        require(abs(angle - actual) < 0.00002, f"Incorrect jaw angle at {index}")
        gap = CLOSURE - degrees(actual)
        wide = min(1, max(0, (gap - 5) / 24))
        flex = min(1, max(0, gap / 3.36)) * min(1, max(0, (10 - gap) / 6.64))
        if index == 149:
            if VERSION == "v3":
                check_chin(rig)
            require(contact_report(rig, f"{VERSION} rest") == 0, "Rest interference")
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
        f"Checked {VERSION} animation, both correctives and sampled coordinates after reopening."
    )


def build():
    rig = load(False)
    collection = bpy.data.collections.new(f"REX-03 | Scaly margins {VERSION}")
    bpy.context.scene.collection.children.link(collection)
    material = skin_material(feather=VERSION == "v3")
    surfaces = {}
    for upper in (True, False):
        data = margin(upper)
        flex = margin(upper, "flex")["points"]
        wide = margin(upper, "wide")["points"]
        surfaces[upper] = (data, flex, wide)
        add_margin(upper, rig, collection, material, data=data, wide=wide, flex=flex)
    samples = opening(rig)
    bpy.data.texts.new(f"Read me — Lips {VERSION}").write(
        "Press Space to play the 8 second opening study. Original clips remain in the Action Editor.\n"
        "Toggle REX-03 to inspect the source teeth. Both margins use jaw-driven shape keys.\n"
        f"Hypothetical tissue and motion. See species/tyrannosaurus-rex/reviews/lips-{VERSION} and CREDITS.md.\n"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(TARGET), compress=True)
    validate(samples, surfaces)


if __name__ == "__main__":
    build()
