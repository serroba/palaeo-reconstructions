"""Reopen a control and a new version in Blender and test every displayed frame.

Run it from the new version's build folder, with that version's scene.json:

    cd build/alligator-v7
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        -P ../../tools/gator/scene.py -- ../../tools/alligator_v7/scene.json

It reads the folder's assets, manifest.json, anchors.json, hip.json and
frames.json, the control's hip.json and motion.json from the control's build
folder, and V4's resting muscles from ../alligator-v4/assets. It writes the
.blend, motion.json and ventral.png.

The control is the previous version. It is rebuilt from its own files in the
upper row and must audit exactly as it did in its own review. The new version
is the lower row. Everything that differs between versions is in scene.json.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

plan = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
# The control is the upper row and the new version the lower one.
CONTROL = plan["control"]["key"]
STUDY = plan["study"]["key"]
sides = {CONTROL: plan["control"], STUDY: plan["study"]}
assert plan["anchors"] in ("shared", "per row")

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.name = plan["name"]
s.unit_settings.system = "METRIC"
s.unit_settings.length_unit = "MILLIMETERS"
s.frame_start = 1
s.frame_end = 81
s.render.fps = 20
s.render.engine = "CYCLES"
s.cycles.samples = 20
s.cycles.use_denoising = True
s.render.resolution_x = 1400
s.render.resolution_y = 1430
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.view_settings.view_transform = "Standard"
s.world = bpy.data.worlds.new("World")
s.world.use_nodes = True
s.world.node_tree.nodes.get("Background").inputs[0].default_value = (
    0.105,
    0.158,
    0.20,
    1,
)


def material(name, rgb, solid=False):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    nt = m.node_tree
    shader = nt.nodes.get("Principled BSDF")
    shader.inputs[0].default_value = (*rgb, 1)
    shader.inputs["Roughness"].default_value = 0.72
    if solid:
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs[0].default_value = (*rgb, 1)
        nt.links.new(e.outputs[0], nt.nodes.get("Material Output").inputs[0])
    return m


mats = {
    k: material(k, c)
    for k, c in [
        ("bone", (0.84, 0.755, 0.58)),
        ("longus", (0.66, 0.105, 0.065)),
        ("brevis", (0.98, 0.35, 0.16)),
        ("span", (1, 0.82, 0.5)),
    ]
}


def group(n):
    c = bpy.data.collections.new(n)
    s.collection.children.link(c)
    return c


def animate(v, f, name, collection, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((v[0] / 1000).tolist(), [], f.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = bpy.data.objects.new(name, mesh)
    collection.objects.link(ob)
    mesh.materials.append(mats[mat])
    if len(v) > 1:
        ob.shape_key_add(name="Rest")
        keys = mesh.shape_keys
        keys.use_relative = False
        for i, a in enumerate(v[1:], 1):
            key = ob.shape_key_add(name=f"Sample {i:02d}", from_mix=False)
            key.data.foreach_set("co", (a / 1000).astype("f").ravel())
        for key in keys.key_blocks:
            key.interpolation = "KEY_LINEAR"
        for frame, j in (
            [(i + 1, min(i, 80 - i)) for i in range(81)]
            if len(v) == 41
            else [(1, 0), (41, 20), (81, 0)]
        ):
            keys.eval_time = keys.key_blocks[j].frame
            keys.keyframe_insert("eval_time", frame=frame)
    return ob


def articulate(ob, collection, motion, parent):
    # Rest femurs. Each side is a rigid group, sharing no vertices.
    label = "Hip controls " + collection.name[:2]
    rig = bpy.data.objects.new(label, bpy.data.armatures.new(label))
    collection.objects.link(rig)
    rig.parent = parent
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    rig.show_in_front = True
    bpy.ops.object.mode_set(mode="EDIT")
    for name, sign in [("Femur.R", -1), ("Femur.L", 1)]:
        b = rig.data.edit_bones.new(name)
        b.head = (-0.044, 0.029 * sign, -0.002)
        b.tail = (-0.031, 0.09 * sign, 0.008)
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    for name, sign in [("Femur.R", -1), ("Femur.L", 1)]:
        grp = ob.vertex_groups.new(name=name)
        grp.add(
            [v.index for v in ob.data.vertices if v.co.y * sign > 0], 1.0, "REPLACE"
        )
        pb = rig.pose.bones[name]
        basis = pb.bone.matrix_local
        for i in range(81):
            tr = motion[str(sign)][min(i, 80 - i)]
            m = Matrix(tr["rotation"]).to_4x4()
            m.translation = Vector(tr["translation"]) / 1000
            pb.matrix_basis = basis.inverted() @ m @ basis
            pb.keyframe_insert("rotation_quaternion", frame=i + 1)
            pb.keyframe_insert("location", frame=i + 1)
    ob.modifiers.new("Hip transforms", "ARMATURE").object = rig


motions = {
    CONTROL: json.loads((Path(plan["control"]["build"]) / "hip.json").read_text()),
    STUDY: json.loads(Path("hip.json").read_text()),
}
# Mesh data stays in the study's millimetre frame. Each version hangs from
# one empty. After the audit that empty stands the pelvis upright and undoes
# V1's mirror, so the animal's left is on its left, then turns belly up.
upright = Matrix(json.loads(Path("frames.json").read_text())["display"])
upright.translation /= 1000

manifest = json.loads(Path("manifest.json").read_text())
objects = {}
for k, y in [(CONTROL, 0.105), (STUDY, -0.105)]:
    cl = group(k.upper() + " • " + sides[k]["group"])
    row = bpy.data.objects.new(k.upper() + " • anatomical frame", None)
    cl.objects.link(row)
    row.empty_display_size = 0.02
    row["row_y"] = y
    for kind, n in manifest:
        if kind not in (k, "bone"):
            continue
        a = np.load("assets/" + kind + "-" + n + ".npz")
        name = k + " | " + n
        if kind == "bone" and k == STUDY:
            ob = objects[CONTROL + " | " + n].copy()
            cl.objects.link(ob)
            ob.name = name
        else:
            mat = (
                "bone"
                if kind == "bone" or n == "RFemur"
                else ("span" if n[0].isdigit() else n.split()[-1])
            )
            v = a["frames"]
            if n == "RFemur":
                v = np.load("assets/rest-RFemur.npz")["frames"]
            ob = animate(v, a["f"], name, cl, mat)
        ob.parent = row
        if n == "RFemur":
            articulate(ob, cl, motions[k], row)
        objects[name] = ob
studio = group("Studio")


def sun(name, loc, power):
    light = bpy.data.lights.new(name, "SUN")
    light.energy = power
    light.angle = 0.25
    ob = bpy.data.objects.new(name, light)
    studio.objects.link(ob)
    ob.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()


sun("Key", (-0.4, -1, 1), 2.3)
sun("Fill", (0.1, 1, 0.5), 1.25)
sun("Rim", (1, 0.1, -0.3), 0.48)
cam = bpy.data.objects.new("Comparison", bpy.data.cameras.new("Ventral"))
studio.objects.link(cam)
s.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.447
cam.location = (0.073, 0, 1)
cam.data.clip_start = 0.001
bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -0.5))
bpy.context.object.data.materials.append(
    material("Ground", (0.005, 0.014, 0.022), True)
)


def label(txt, x, y, size, col, align="LEFT"):
    f = bpy.data.curves.new("Label", "FONT")
    f.body = txt
    f.font = bpy.data.fonts.load(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", check_existing=True
    )
    f.align_y = "CENTER"
    f.align_x = align
    f.size = size
    o = bpy.data.objects.new(txt, f)
    studio.objects.link(o)
    o.location = (x, y, 0.15)
    o.visible_shadow = False
    o.data.materials.append(material("Caption", col, True))


for y, title, c in [
    (0.105, plan["control"]["title"], (0.44, 0.76, 0.99)),
    (-0.105, plan["study"]["title"], (0.26, 0.91, 0.73)),
]:
    label(title, 0.03, y + 0.075, 0.012, c)
    label("Caudofemoralis", 0.268, y + 0.072, 0.008, (0.68, 0.79, 0.81), "RIGHT")
label("American alligator   /   Ventral view", 0.025, -0.203, 0.006, (0.57, 0.7, 0.74))
label(
    plan["credit"],
    0.268,
    -0.203,
    0.0058,
    (0.57, 0.7, 0.74),
    "RIGHT",
)
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        view = area.spaces.active
        view.overlay.show_overlays = False
        view.shading.color_type = "MATERIAL"
        view.region_3d.view_perspective = "CAMERA"
        view.region_3d.view_camera_zoom = 8
        view.clip_start = 0.0001
for i, n in plan["markers"]:
    s.timeline_markers.new(n, frame=i)
s.frame_set(41)
bpy.data.texts.new("Study notes").write("\n".join(plan["notes"]) + "\n")
p = str(Path(plan["blend"]).resolve())
bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
bpy.ops.wm.open_mainfile(filepath=p, use_scripts=False)
s = bpy.context.scene


def verts(k, n, dg):
    ob = bpy.data.objects[k + " | " + n].evaluated_get(dg)
    p = np.empty(len(ob.data.vertices) * 3, "f")
    ob.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3) * 1000


def bvh(v, f):
    return BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)


def vol(v, f):
    a, b, c = v.astype(float)[f].transpose(1, 0, 2)
    return np.sum(a * np.cross(b, c)) / 6


cache = {(k, n): dict(np.load("assets/" + k + "-" + n + ".npz")) for k, n in manifest}
# V6 wrote one list of anchors that both rows share. From V7 each row has its
# own list under its key.
anchors = json.loads(Path("anchors.json").read_text())
rest = Path("../alligator-v4/assets")
base = {
    n: vol(np.load(rest / ("v4-" + n + ".npz"))["frames"][0], x["f"])
    for (k, n), x in cache.items()
    if k == CONTROL and n[0] in "LR" and n != "RFemur"
}
result = {CONTROL: [], STUDY: []}
maxgap = 0
maxdiff = 0

for frame in range(1, 82):
    s.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    u = (40 - abs(frame - 41)) / 40
    t = 20 * u * u * (3 - 2 * u)
    for k, results in result.items():
        bodies = {}
        trees = {}
        bone_trees = {}
        spans = {}
        err = {}
        for (kind, n), data in cache.items():
            if kind not in ("bone", k):
                continue
            v = verts(k, n, dg)
            f = data["f"]
            rows = data["frames"]
            t = (
                min(frame - 1, 81 - frame)
                if len(rows) == 41
                else 20 * u * u * (3 - 2 * u)
            )
            goal = (
                rows[0]
                if len(rows) == 1
                else rows[int(t)] * (1 - t % 1) + rows[int(np.ceil(t))] * (t % 1)
            )
            maxdiff = max(maxdiff, float(np.max(abs(goal - v))))
            bodies[n] = v
            if kind == "bone" or n == "RFemur":
                bone_trees[n] = bvh(v, f)
            elif n[0].isdigit():
                spans[n] = bvh(v, f)
            else:
                trees[n] = bvh(v, f)
                err[n] = 100 * (vol(v, f) / base[n] - 1)
        pairs = {
            n: sum(len(obj.overlap(b)) for b in bone_trees.values())
            for n, obj in trees.items()
        }
        cross = sum(
            len(a.overlap(b))
            for n, a in trees.items()
            for m, b in trees.items()
            if n < m
        )
        links = {
            n[:2]: sum(len(obj.overlap(b)) for b in bone_trees.values())
            for n, obj in spans.items()
        }
        beyond = {}
        for n, obj in spans.items():
            f = cache[k, n]["f"]
            # Omit only faces that actually share the bone endpoint.
            beyond[n[:2]] = sum(
                1
                for b in bone_trees.values()
                for face, _ in obj.overlap(b)
                if (len(bodies[n]) - 1) not in f[face]
            )
        for a in anchors[k] if plan["anchors"] == "per row" else anchors:
            bone = {"WholeTail": "Caudal"}.get(a["bone"], a["bone"])
            link = bodies[a["id"]]
            mi = a["v4_vertex"]
            maxgap = max(
                maxgap,
                float(np.linalg.norm(link[0] - bodies[a["muscle"]][mi])),
                float(np.linalg.norm(link[-1] - bodies[bone][a["bone_vertex"]])),
            )
        results.append(
            {
                "hip_pairs": len(bone_trees["RFemur"].overlap(bone_trees["Torso"])),
                "bone_pairs": pairs,
                "belly_pairs": cross,
                "span_pairs": links,
                "non_tip_pairs": beyond,
                "drift_pct": err,
            }
        )
for k, rows in result.items():
    print(
        k,
        "max bone pairs",
        max(sum(r["bone_pairs"].values()) for r in rows),
        "max belly pairs",
        max(r["belly_pairs"] for r in rows),
        "span ids",
        sorted({n for r in rows for n, v in r["span_pairs"].items() if v}),
        "peak volume error",
        max(abs(x) for r in rows for x in r["drift_pct"].values()),
    )
print("max gap", maxgap, "sample error", maxdiff)

print(
    "hip, muscle and link intersections",
    [
        (
            k,
            max(r["hip_pairs"] for r in rows),
            max(sum(r["non_tip_pairs"].values()) for r in rows),
        )
        for k, rows in result.items()
    ],
)
assert all(
    r["hip_pairs"] == 0 and not any(r["non_tip_pairs"].values())
    for rows in result.values()
    for r in rows
)
assert maxgap < 0.002 and maxdiff < 0.002
assert all(
    sum(r["bone_pairs"].values()) == 0 and r["belly_pairs"] == 0
    for rows in result.values()
    for r in rows
)
assert (
    max(
        abs(x)
        for rows in result.values()
        for r in rows
        for x in r["drift_pct"].values()
    )
    < 0.01
)
Path("motion.json").write_text(
    json.dumps(
        {**result, "max_gap_mm": maxgap, "max_sample_error_mm": maxdiff}, indent=1
    )
    + "\n"
)
# The control must audit exactly as it did in its own review.
control = json.loads((Path(plan["control"]["build"]) / "motion.json").read_text())[
    CONTROL
]
assert result[CONTROL] == control
# Only now move the rows into the upright display, so the audit above ran on
# the same numbers as the control's. Save, reopen and confirm that nothing
# deformed.
for row in [o for o in bpy.data.objects if "row_y" in o]:
    row.matrix_world = (
        Matrix.Translation((-0.045, row["row_y"], 0))
        @ Matrix.Rotation(np.pi, 4, "X")
        @ upright
    )
bpy.ops.wm.save_mainfile(compress=True)
bpy.ops.wm.open_mainfile(filepath=p, use_scripts=False)
s = bpy.context.scene
moved = 0
for frame in (1, 21, 41, 61, 81):
    s.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    for (kind, n), data in cache.items():
        rows = data["frames"]
        for k in (CONTROL, STUDY) if kind == "bone" else (kind,):
            t = (
                min(frame - 1, 81 - frame)
                if len(rows) == 41
                else 20 * (u := (40 - abs(frame - 41)) / 40) * u * (3 - 2 * u)
            )
            goal = (
                rows[0]
                if len(rows) == 1
                else rows[int(t)] * (1 - t % 1) + rows[int(np.ceil(t))] * (t % 1)
            )
            moved = max(moved, float(np.max(abs(goal - verts(k, n, dg)))))
print("sample error after the upright display", moved)
assert moved < 0.002
s.frame_set(41)
s.render.filepath = str(Path("ventral.png").resolve())
bpy.ops.render.render(write_still=True)
