"""Generate REX-03 on a copy of the master and check the poses."""

import sys
from math import radians
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_rex import OUT, frame_view, load, require
from rex_lips import CLOSURE, margin

STUDY = OUT / "lips-v1.blend"
LABEL = "REX-03 | Scaly margins"


def skin_material(feather=False):
    mat = bpy.data.materials["TRex_Head_v3"].copy()
    mat.name = "REX-03 | Reused head scales"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"]
    mix = nodes.new("ShaderNodeMixRGB")
    mix.location = (bsdf.location.x - 250, bsdf.location.y + 90)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    colors = nodes.new("ShaderNodeVertexColor")
    colors.layer_name = "Margin tint"
    colors.location = (mix.location.x - 240, mix.location.y + 200)
    links.new(base.links[0].from_socket, mix.inputs[1])
    links.new(colors.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], base)
    if feather:
        links.new(colors.outputs["Alpha"], bsdf.inputs["Alpha"])
        mat.surface_render_method = "BLENDED"
        mat.use_backface_culling = True
    return mat


def add_margin(upper, rig, collection, material, *, data=None, wide=None, flex=None):
    head, jaw = (rig.data.bones[n] for n in ("DEF-head", "DEF-jaw"))
    frame = (
        Matrix.Translation(jaw.head_local)
        @ head.matrix_local.to_quaternion().to_matrix().to_4x4()
    )
    if not upper:
        frame = jaw.matrix_local @ Matrix.Rotation(-radians(CLOSURE), 4, "X")

    def local(points):
        return [frame @ (Vector(v) * 0.001) for v in points]

    if data is None:
        data = margin(upper)
        wide = margin(upper, 1)["points"]
    name = "Upper margin" if upper else "Lower margin"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(local(data["points"]), [], data["triangles"])
    mesh.update()
    require(not mesh.validate(), "Invalid strip geometry")
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.materials.append(material)
    coords = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        coords.data[loop.index].uv = data["uv"][loop.vertex_index]
    colors = mesh.color_attributes.new(
        name="Margin tint", type="FLOAT_COLOR", domain="POINT"
    )
    for i, tint in enumerate(data["tint"]):
        colors.data[i].color = tint
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bone = head if upper else jaw
    obj.vertex_groups.new(name=bone.name).add(
        list(range(len(mesh.vertices))), 1, "REPLACE"
    )
    obj.modifiers.new("Follow jaw rig", "ARMATURE").object = rig
    obj.shape_key_add(name="Rest")
    # The original jaw rotation is relative to the resting bone orientation.
    basis = (head.matrix_local.inverted() @ jaw.matrix_local).to_euler("XYZ").x
    gap = f"(({radians(CLOSURE) - basis:.9f}-opening)/{radians(1):.12f})"

    def corrective(label, points, expression):
        key = obj.shape_key_add(name=label)
        for v, point in zip(key.data, local(points)):
            v.co = point
        driver = key.driver_add("value").driver
        var = driver.variables.new()
        var.name = "opening"
        var.type = "TRANSFORMS"
        target = var.targets[0]
        target.id = rig
        target.bone_target = jaw.name
        target.transform_type = "ROT_X"
        target.transform_space = "LOCAL_SPACE"
        target.rotation_mode = "XYZ"
        driver.expression = expression

    corrective("Retract at gape", wide, f"max(0,min(1,({gap}-5)/24))")
    if flex is not None:
        corrective(
            "Flex at idle",
            flex,
            f"max(0,min(1,{gap}/3.36))*max(0,min(1,(10-{gap})/6.64))",
        )
    return obj


def contact_report(rig, label):
    """Count intersections on highly weighted portions of the original head only."""
    from collections import Counter

    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    obj = bpy.data.objects["Tirannosaurus_Rex_v3"].evaluated_get(deps)
    jaw = rig.pose.bones["DEF-jaw"]
    head = rig.pose.bones["DEF-head"]
    local = (
        Matrix.Translation(jaw.head) @ head.matrix.to_quaternion().to_matrix().to_4x4()
    ).inverted()
    verts = [(local @ v.co) * 1000 for v in obj.data.vertices]
    group = obj.vertex_groups["DEF-jaw"].index
    weights = [
        sum(g.weight for g in v.groups if g.group == group) for v in obj.data.vertices
    ]
    top, bottom = [], []
    for p in obj.data.polygons:
        if p.material_index != 1 or min(verts[i].y for i in p.vertices) <= 55:
            continue
        if max(weights[i] for i in p.vertices) < 0.1:
            top.append(p.vertices[:])
        elif min(weights[i] for i in p.vertices) > 0.9:
            bottom.append(p.vertices[:])
    top_bvh, bottom_bvh = (
        BVHTree.FromPolygons(verts, faces, all_triangles=True)
        for faces in (top, bottom)
    )
    hits = top_bvh.overlap(bottom_bvh)
    zones = Counter()
    for i, _ in hits:
        station = sum(verts[v].y for v in top[i]) / 3
        zones["front" if station >= 130 else "middle" if station >= 80 else "rear"] += 1
    print(label, "original surface intersections", len(hits), dict(zones))
    return len(hits)


def comparison(rig):
    """Freeze the head in the original idle pose, then vary the jaw only."""
    scene = bpy.context.scene
    jaw = rig.pose.bones["DEF-jaw"]
    rig.animation_data.action = bpy.data.actions["01_Idle"]
    scene.frame_set(0)
    idle = jaw.rotation_quaternion.copy()
    original = {b.name: b.matrix_basis.copy() for b in rig.pose.bones}
    rig.animation_data.action = bpy.data.actions["04_Attack"]
    scene.frame_set(48)
    bite = jaw.rotation_quaternion.copy()
    scene.frame_set(34)
    wide = jaw.rotation_quaternion.copy()
    rig.animation_data_clear()
    for b in rig.pose.bones:
        b.matrix_basis = original[b.name]
    jaw.rotation_quaternion = bite
    bpy.context.view_layer.update()
    contact_report(rig, "Bite")
    scene.timeline_markers.clear()
    scene.frame_start, scene.frame_end = 1, 4
    bone = jaw.bone
    basis = (bone.parent.matrix_local.inverted() @ bone.matrix_local).to_euler("XYZ").x
    samples = [
        ("Proposed rest", Quaternion((1, 0, 0), radians(CLOSURE) - basis)),
        ("Original idle", idle),
        ("Parted", Quaternion((1, 0, 0), -basis)),
        ("Gape", wide),
    ]
    for i, (label, q) in enumerate(samples, 1):
        jaw.rotation_quaternion = q
        jaw.keyframe_insert(data_path="rotation_quaternion", frame=i)
        scene.timeline_markers.new(label, frame=i)
    rig.animation_data.action.name = "REX-03 | Mouth study"
    scene.frame_set(1)
    head_axes = rig.pose.bones["DEF-head"].matrix.to_quaternion()
    frame_view(jaw.head + head_axes @ Vector((0, 0.072, 0.051)), 0.32)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_rotation = head_axes @ Vector((1, 0, -0.05)).to_track_quat(
                "-Z", "Y"
            )
            view.view_perspective = "ORTHO"


def check():
    bpy.ops.wm.open_mainfile(filepath=str(STUDY), use_scripts=False)
    deps = bpy.context.evaluated_depsgraph_get()
    rig = bpy.data.objects["TRex_Rig"]
    jaw = rig.pose.bones["DEF-jaw"]
    head = rig.pose.bones["DEF-head"]
    for i, expected in enumerate([0, 0, 6.2 / 24, 1], 1):
        bpy.context.scene.frame_set(i)
        if i == 1:
            require(
                contact_report(rig, "Proposed rest") == 0,
                "Rest pose crosses the sampled jaw surfaces",
            )
        frame = (
            Matrix.Translation(jaw.head)
            @ head.matrix.to_quaternion().to_matrix().to_4x4()
        )
        offset = (head.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x - radians(
            CLOSURE
        )
        for upper in (True, False):
            obj = bpy.data.objects["Upper margin" if upper else "Lower margin"]
            key = obj.data.shape_keys.key_blocks["Retract at gape"]
            require(
                abs(key.value - expected) < 0.003,
                f"Corrective mismatch {key.value} on {i}",
            )
            transform = frame if upper else frame @ Matrix.Rotation(offset, 4, "X")
            start = margin(upper)["points"]
            end = margin(upper, 1)["points"]
            points = [Vector(a).lerp(Vector(b), expected) for a, b in zip(start, end)]
            vertices = obj.evaluated_get(deps).data.vertices
            error = max(
                (vertices[k].co - transform @ (Vector(points[k]) * 0.001)).length
                for k in range(0, len(points), 37)
            )
            print(
                i,
                obj.name,
                "max sampled error",
                round(error, 7),
                "weight",
                round(key.value, 4),
            )
            require(error < 0.00002, "Posed margin differs from preview coordinates")


if __name__ == "__main__":
    armature = load(False)
    collection = bpy.data.collections.new(LABEL)
    bpy.context.scene.collection.children.link(collection)
    material = skin_material()
    for upper in (True, False):
        add_margin(upper, armature, collection, material)
    comparison(armature)
    bpy.data.texts.new("Read me — Lips v1").write(
        "Toggle the REX-03 collection for a matched comparison. Step frames 1–4.\n"
        "Scaly upper and lower margins are hypothetical and reuse the artist’s textures.\n"
        "See the original credit and the review in the repository. No teeth were removed.\n"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(STUDY), compress=True)
    check()
