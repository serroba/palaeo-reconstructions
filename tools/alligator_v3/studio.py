"""Editable side-by-side study and a fixed-scale orthographic comparison plate."""

import itertools
import json
import os
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.name = "American alligator | Caudal articulation"
s.unit_settings.system = "METRIC"
s.unit_settings.length_unit = "MILLIMETERS"
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = True
s.render.resolution_x = 1920
s.render.resolution_y = 1010
s.render.resolution_percentage = 100
s.view_settings.view_transform = "Standard"
s.render.image_settings.file_format = "PNG"


def collection(name):
    c = bpy.data.collections.new(name)
    s.collection.children.link(c)
    return c


def material(name, rgb, solid=False):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    nt = m.node_tree
    principled = nt.nodes.get("Principled BSDF")
    principled.inputs[0].default_value = (*rgb, 1)
    principled.inputs["Roughness"].default_value = 0.78
    if solid:
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs[0].default_value = (*rgb, 1)
        nt.links.new(e.outputs[0], nt.nodes.get("Material Output").inputs[0])
    return m


base = Path(os.getenv("BASELINE", "../alligator"))
previous = Path("../alligator-v2")
metrics = json.loads(Path("metrics.json").read_text())
anchors = json.loads(Path("attachments.json").read_text())
cl = {
    k: collection(label)
    for k, label in [
        ("v2", "01  V2 • fixed"),
        ("v3", "02  V3 • skin"),
        ("ct", "03  CT • fixed"),
        ("bones", "04  Skeleton"),
        ("muscles", "05  Muscle envelopes"),
        ("link", "06  Attachment spans"),
        ("pins", "07  Surface landmarks"),
        ("rig", "08  Pose controls"),
    ]
}
studio = collection("09  Studio")
colours = {
    "v2": (0.2, 0.46, 0.68),
    "v3": (0.09, 0.57, 0.45),
    "ct": (0.89, 0.56, 0.22),
    "bones": (0.89, 0.8, 0.63),
    "red": (0.64, 0.129, 0.078),
    "wine": (0.62, 0.055, 0.03),
    "rose": (0.8, 0.219, 0.15),
    "peach": (0.98, 0.41, 0.252),
    "link": (0.95, 0.83, 0.5),
    "Origin": (0.16, 0.88, 1.0),
    "Insertion": (1.0, 0.66, 0.1),
}
materials = {
    k: material(k, v, k in ("Origin", "Insertion")) for k, v in colours.items()
}
s.frame_start = 1
s.frame_end = 81
s.render.fps = 24
for name, frame in [("V2 rest", 1), ("CT guided", 41), ("Return", 81)]:
    s.timeline_markers.new(name, frame=frame)


def rig():
    arm = bpy.data.armatures.new("Tail • FK")
    ob = bpy.data.objects.new("Tail • FK", arm)
    cl["rig"].objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    ob.show_in_front = True
    arm.display_type = "STICK"
    bpy.ops.object.mode_set(mode="EDIT")
    edges = [-21, *metrics["joints"], 525]
    parent = None
    for i, (lo, hi) in enumerate(itertools.pairwise(edges)):
        bone = arm.edit_bones.new(f"Caudal.{i:02d}" if i else "Sacral base")
        bone.head = (lo / 1000, 0, 0)
        bone.tail = (hi / 1000, 0, 0)
        if parent:
            bone.parent = parent
            bone.use_connect = True
        parent = bone
    bpy.ops.object.mode_set(mode="POSE")
    for bone, ang in zip(list(ob.pose.bones)[1:], metrics["angles"]):
        a = Vector(ang)
        rest = bone.bone.matrix_local.to_quaternion()
        for frame, scale in ((1, 0), (41, 1), (81, 0)):
            bone.rotation_quaternion = (
                rest.inverted() @ Quaternion(a.normalized(), a.length * scale) @ rest
            )
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.select_set(False)
    return ob


arm = rig()


def bind(ob, idx, weight):
    mod = ob.modifiers.new("Tail • linear weights", "ARMATURE")
    mod.object = arm
    for i, bone in enumerate(arm.data.bones):
        values = np.where(idx == i, 1 - weight, np.where(idx + 1 == i, weight, 0))
        valid = np.flatnonzero(values > 0)
        if not len(valid):
            continue
        vg = ob.vertex_groups.new(name=bone.name)
        one = valid[values[valid] == 1]
        if len(one):
            vg.add(one.tolist(), 1.0, "REPLACE")
        for j in valid[values[valid] != 1]:
            vg.add([int(j)], float(values[j]), "REPLACE")


def create(k, n, v, f):
    mesh = bpy.data.meshes.new(n)
    mesh.from_pydata((v / 1000).tolist(), [], f.tolist())
    mesh.materials.append(materials[k])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    ob = bpy.data.objects.new(n if k not in cl else k + " | " + n, mesh)
    cl[k if k in cl else "muscles"].objects.link(ob)
    ob.location.y = {"v2": 0.31, "ct": -0.31}.get(k, 0)
    return ob


for k, n in json.loads(Path("objects.json").read_text()):
    fixed = k in ("ct", "v2") or (k == "bones" and n != "WholeTail")
    path = (
        previous / "assets/new-Envelope.npz"
        if k == "v2"
        else (base if fixed else Path()) / "assets" / f"{k}-{n}.npz"
    )
    d = np.load(path)
    ob = create(k, n, d["v"], d["f"])
    if not fixed:
        bind(ob, d["index"], d["weight"])
for a in anchors:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.0018)
    pin = bpy.context.object
    for c in list(pin.users_collection):
        c.objects.unlink(pin)
    cl["pins"].objects.link(pin)
    pin.name = a["id"] + " • " + a["landmark"]
    pin["Landmark"] = a["landmark"]
    pin["Bone"] = a["bone"]
    pin["Surface vertex"] = a["bone_vertex"]
    pin.data.materials.append(materials[a["role"]])
    pin.data.transform(Matrix.Translation(Vector(a["anchor_mm"]) / 1000))
    bind(
        pin,
        np.full(len(pin.data.vertices), a["bone_group"]),
        np.zeros(len(pin.data.vertices)),
    )
# Exclude layers independently. One live armature drives both.
body = s.view_layers[0]
body.name = "Bodies"
inside = s.view_layers.new("Attachments")
for k in ["bones", "muscles", "link", "pins"]:
    body.layer_collection.children[cl[k].name].exclude = True
inside.layer_collection.children[cl["v3"].name].exclude = True
s.frame_set(41)
s.world = bpy.data.worlds.new("Night")
s.world.use_nodes = True
s.world.node_tree.nodes.get("Background").inputs[0].default_value = (
    0.12,
    0.17,
    0.21,
    1,
)


def light(name, xyz, energy, color):
    data = bpy.data.lights.new(name, "SUN")
    data.energy = energy
    data.angle = 0.24
    data.color = color
    o = bpy.data.objects.new(name, data)
    studio.objects.link(o)
    o.rotation_euler = (-Vector(xyz)).to_track_quat("-Z", "Y").to_euler()


light("Key", (-0.55, -1, 1), 2.25, (1, 0.98, 0.93))
light("Rim", (0.2, 1, 0.55), 1.62, (0.8, 0.93, 1))
light("Fill", (0.8, -1, -0.6), 0.58, (0.8, 0.88, 1))
cam = bpy.data.objects.new("Compare • same scale", bpy.data.cameras.new("Pair"))
studio.objects.link(cam)
s.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 1.17
cam.location = (0, 0, 4)
cam.rotation_euler = (0, 0, 0)
s.render.resolution_y = 1512
s.world.node_tree.nodes.get("Background").inputs[1].default_value = 0.68
note = bpy.data.texts.new("READ ME | Alligator")
note.write("""Top V2, middle V3, bottom CT. Scrub frames 1 to 41 to 81 to see
the fit and return. Use the Attachments view layer for the internal anatomy.
Cyan origins and gold insertions are landmark hypotheses for five bilateral
muscle groups. Enable overlays and select Tail • FK to adjust the pose.
The 31 controls are approximations. CT guides set the pose, not the girth.
The skin has no active muscle simulation. Right limbs mirrored. Millimetres.
See docs/alligator-v3 for the fitting method, validation and limitations.
Macaulay et al. 2023 CC BY 4.0 https://datacat.liverpool.ac.uk/2164/
""")
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        space = area.spaces.active
        space.overlay.show_overlays = False
        space.shading.type = "SOLID"
        space.shading.color_type = "MATERIAL"
        space.shading.show_cavity = True
        space.region_3d.view_perspective = "CAMERA"
        space.region_3d.view_camera_zoom = 10
        space.region_3d.view_distance = 1.8
        space.clip_start = 0.0001
    if area.type == "OUTLINER":
        area.spaces.active.show_restrict_column_viewport = True
bpy.ops.wm.save_as_mainfile(
    filepath=str(Path("alligator-v3.blend").resolve()), compress=True
)
bpy.ops.wm.open_mainfile(
    filepath=str(Path("alligator-v3.blend").resolve()), use_scripts=False
)
s = bpy.context.scene


def vertices(ob, dg):
    obj = ob.evaluated_get(dg)
    v = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", v)
    return v.reshape(-1, 3) * 1000


assert len(bpy.data.objects["Tail • FK"].pose.bones) == 32
bpy.context.window.view_layer = s.view_layers["Attachments"]
max_gap = 0
for frame in range(1, 82):
    s.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    cache = {}

    def sample(name, cache=cache, dg=dg):
        if name not in cache:
            cache[name] = vertices(bpy.data.objects[name], dg)
        return cache[name]

    for a in anchors:
        v = sample("link | " + a["id"])
        p = sample(a["muscle"])[a["muscle_vertex"]]
        q = sample("bones | " + a["bone"])[a["bone_vertex"]]
        max_gap = max(max_gap, np.linalg.norm(v[0] - p), np.linalg.norm(v[-1] - q))
assert max_gap < 0.01, max_gap
bpy.context.window.view_layer = s.view_layers["Bodies"]
s.view_layers["Attachments"].use = False
for frame, key in [(1, "v"), (81, "v"), (41, "posed")]:
    s.frame_set(frame)
    verts = vertices(
        bpy.data.objects["v3 | Envelope"], bpy.context.evaluated_depsgraph_get()
    )
    err = np.linalg.norm(verts - np.load("assets/v3-Envelope.npz")[key], axis=1)
    print("Geometry error, mm", frame, err.max())
    assert err.max() < 0.01
print("Study reopened. Max endpoint error, mm", max_gap)
bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -1))
bpy.context.object.data.materials.append(
    material("Background", (0.006, 0.016, 0.022), True)
)


def text(txt, x, y, size, rgb=(0.84, 0.9, 0.92), font="Arial", align="LEFT"):
    f = bpy.data.curves.new("Label", "FONT")
    f.body = txt
    f.align_x = align
    f.align_y = "CENTER"
    f.size = size
    f.font = bpy.data.fonts.load(
        "/System/Library/Fonts/Supplemental/" + font + ".ttf", check_existing=True
    )
    o = bpy.data.objects.new("Label", f)
    s.collection.objects.link(o)
    o.location = (x, y, 0.55)
    o.visible_shadow = False
    o.data.materials.append(material("Label", rgb, True))


mint = (0.22, 0.88, 0.72)
blue = (0.42, 0.74, 0.99)
gold = (1, 0.68, 0.3)
rose = (1, 0.48, 0.32)
muted = (0.53, 0.65, 0.68)


# Freeze the evaluated surfaces only in the unsaved render copy.
def snapshot(ob, layer):
    mesh = bpy.data.meshes.new_from_object(
        ob.evaluated_get(layer.depsgraph), depsgraph=layer.depsgraph
    )
    dup = bpy.data.objects.new("Plate", mesh)
    s.collection.objects.link(dup)
    return dup


def crop(ob, a, b):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for x, normal in [(a, -1), (b, 1)]:
        if bm.verts:
            bmesh.ops.bisect_plane(
                bm,
                geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                plane_co=(x, 0, 0),
                plane_no=(normal, 0, 0),
                clear_outer=True,
            )
    bm.to_mesh(ob.data)
    bm.free()


groups = list(s.collection.children)
s.camera.data.ortho_scale = 1.42
s.render.resolution_x = 1846
s.render.resolution_y = 1365
layer = s.view_layers["Bodies"]


def fixed(c):
    return [snapshot(o, layer) for o in c.objects]


plates = [fixed(groups[i]) for i in range(3)]
for c in groups[:8]:
    c.hide_render = True
for row, y in zip(plates, (0.246, -0.035, -0.316)):
    for ob in row:
        crop(ob, -0.098, 0.541)
        ob.location = (-0.57, y, 0)
        other = ob.copy()
        s.collection.objects.link(other)
        other.rotation_euler.x = -np.pi / 2
        other.location = (0.126, y, 0)
text("American alligator", -0.668, 0.473, 0.048, font="Georgia")
text("Tail articulation", 0.665, 0.47, 0.031, muted, "Georgia Italic", "RIGHT")
text("FROM ABOVE", -0.668, 0.407, 0.019, muted, "Arial Bold")
text("FROM THE SIDE", 0.028, 0.407, 0.019, muted, "Arial Bold")
tail_stats = json.loads(Path("metrics.json").read_text())["regions"]["Tail"]
for y, title, col, detail in [
    (0.246, "V2    /    Straight", blue, f"{tail_stats['v2']['mean_mm']:.1f} mm"),
    (
        -0.035,
        "V3    /    CT-guided pose",
        mint,
        f"{tail_stats['v3']['mean_mm']:.1f} mm",
    ),
    (-0.316, "CT    /    Segmented body", gold, "Reference"),
]:
    text(title, -0.423, y + 0.091, 0.025, col, "Arial Bold")
    text(detail, 0.665, y + 0.091, 0.023, col, "Arial", "RIGHT")
text(
    "Outer tail   /   Mean distance to CT   /   Same scale and skin dimensions",
    -0.668,
    -0.48,
    0.018,
    muted,
)
text(
    "Macaulay et al. 2023   ·   CC BY 4.0", 0.666, -0.48, 0.017, muted, "Arial", "RIGHT"
)
s.render.filepath = str(Path("comparison.png").resolve())
bpy.ops.render.render(write_still=True)
# Ventral view isolates the estimated paths against the underlying bones.
for ob in list(s.collection.objects):
    if ob.type == "FONT" or ob.name.startswith("Plate"):
        bpy.data.objects.remove(ob, do_unlink=True)
layer = s.view_layers["Attachments"]
bpy.context.window.view_layer = layer
layer.use = True
s.view_layers["Bodies"].use = False
for c in groups[:8]:
    c.hide_render = False
s.frame_set(41)


def anatomy():
    return [
        (o.name, snapshot(o, layer)) for i in (3, 4, 5, 6) for o in groups[i].objects
    ]


specimens = anatomy()
for c in groups[:8]:
    c.hide_render = True
for name, o in specimens:
    bone = name in ("bones | WholeTail", "bones | Torso", "bones | RFemur")
    selected = "Caudofemoralis" in name
    if not selected and not bone:
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    crop(o, -0.086, 0.252)
    if bone:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        for sign in [-1, 1]:
            if bm.verts:
                bmesh.ops.bisect_plane(
                    bm,
                    geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                    plane_co=(0, sign * 0.066, 0),
                    plane_no=(0, sign, 0),
                    clear_outer=True,
                )
        bm.to_mesh(o.data)
        bm.free()
    o.rotation_euler.x = np.pi
    o.location = (-0.083, 0.073, 0)
    if selected and not name.startswith(("link", "L ", "R ")):
        o.location.z = 0.055
    if name.startswith("bones |") or not name.startswith(("link", "L ", "R ")):
        other = o.copy()
        s.collection.objects.link(other)
        other.location.y = -0.077
s.camera.data.ortho_scale = 0.408
s.render.resolution_x = 1470
s.render.resolution_y = 1420
text("Caudofemoralis", -0.17, 0.174, 0.016, font="Georgia")
text("Ventral view", 0.17, 0.174, 0.009, muted, "Georgia Italic", "RIGHT")
text(
    "Estimated long and short bellies", 0.17, 0.133, 0.009, rose, "Arial Bold", "RIGHT"
)
text("Attachment landmarks", 0.17, -0.014, 0.009, muted, "Arial Bold", "RIGHT")
text("Origins", 0.17, -0.121, 0.009, (0.16, 0.88, 1.0), "Arial Bold", "RIGHT")
text("Femoral insertions", 0.17, -0.137, 0.009, (1, 0.66, 0.1), "Arial Bold", "RIGHT")
text("Projected landmarks   /   Hypotheses only", -0.17, -0.182, 0.0059, muted)
text(
    "Macaulay et al. 2023   ·   CC BY 4.0",
    0.17,
    -0.182,
    0.0059,
    muted,
    "Arial",
    "RIGHT",
)
s.render.filepath = str(Path("attachments.png").resolve())
bpy.ops.render.render(write_still=True)
