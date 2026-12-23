"""Editable side-by-side study and a fixed-scale orthographic comparison plate."""

import json
import os
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.name = "American alligator | Hindquarters"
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
cl = {
    k: collection(t)
    for k, t in [
        ("shell", "01   V1 | skeletal envelopes"),
        ("new", "02   V2 | muscle envelopes"),
        ("muscles", "03   Muscle hypotheses | 10 bilateral pairs"),
        ("bones", "04   Skeleton"),
        ("ct", "05   CT | reference"),
    ]
}
studio = collection("06   Camera and lighting")
colours = {
    "shell": (0.20, 0.455, 0.64),
    "new": (0.10, 0.58, 0.46),
    "ct": (0.87, 0.57, 0.22),
    "bones": (0.92, 0.83, 0.67),
    "red": (0.64, 0.129, 0.078),
    "wine": (0.36, 0.044, 0.045),
    "rose": (0.8, 0.219, 0.15),
    "peach": (0.98, 0.41, 0.252),
}
offsets = {
    "shell": (-0.56, 0.2, 0),
    "new": (0.56, 0.2, 0),
    "muscles": (-0.56, -0.2, 0),
    "bones": (-0.56, -0.2, 0),
    "ct": (0.56, -0.2, 0),
}
materials = {k: material(k, v) for k, v in colours.items()}
for kind, part in json.loads(Path("objects.json").read_text()):
    where = base if kind in ("ct", "bones", "shell") else Path()
    d = np.load(where / f"assets/{kind}-{part}.npz")
    mesh = bpy.data.meshes.new(part)
    mesh.from_pydata((d["v"] / 1000).tolist(), [], d["f"].tolist())
    mesh.materials.append(materials[kind])
    mesh.polygons.foreach_set(
        "use_smooth", np.full(len(mesh.polygons), True, dtype=bool)
    )
    mesh.update()
    ob = bpy.data.objects.new(kind + " | " + part, mesh)
    group = kind if kind in cl else "muscles"
    cl[group].objects.link(ob)
    ob.location = offsets[group]
    ob["Source"] = (
        "Illustrative proxy, see model.py"
        if group == "muscles"
        else "See alligator-v2 study notes"
    )
    if group == "muscles":
        ob.name = part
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
cam.data.ortho_scale = 2.34
cam.location = (0, 0, 4)
cam.rotation_euler = (0, 0, 0)
s.render.resolution_y = 830
s.world.node_tree.nodes.get("Background").inputs[1].default_value = 0.68
note = bpy.data.texts.new("READ ME | Alligator")
note.write("""Top left V1, top right V2. Lower left anatomical proxies, lower right CT.
All meshes share local coordinates in metres. Align collections by setting
object locations to the same XYZ. Right limbs mirrored, tail skeleton straight.
Muscles are editable static estimates and may overlap. No force simulation.
Regenerate the skin from control paths in model.py. Save hand edits separately.
Source Macaulay et al. (2023) CC BY 4.0 https://datacat.liverpool.ac.uk/2164/
See docs/alligator-v2 for measurements, assumptions and dissection sources.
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
    filepath=str(Path("alligator-v2.blend").resolve()), compress=True
)
bpy.ops.wm.open_mainfile(
    filepath=str(Path("alligator-v2.blend").resolve()), use_scripts=False
)
s = bpy.context.scene
assert [len(c.objects) for c in list(s.collection.children)[:5]] == [1, 1, 20, 43, 13]
print("Study reopened")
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
# The whole-animal plate includes the tail curvature beyond the crop.
s.camera.data.ortho_scale = 1.16
s.render.resolution_x = 1392
s.render.resolution_y = 1256
groups = list(s.collection.children)[:5]
groups[2].hide_render = groups[3].hide_render = True
text("American alligator", -0.53, 0.459, 0.042, font="Georgia")
text(
    "Whole body    /    Dorsal view",
    0.53,
    0.454,
    0.023,
    muted,
    "Georgia Italic",
    "RIGHT",
)
stats = json.loads(Path("metrics.json").read_text())["regions"]["Sum"]
for c, y, label, color, key in [
    (groups[0], 0.259, "V1   /   Skeletal envelopes", blue, "v1"),
    (groups[1], -0.048, "V2   /   With muscle estimates", mint, "v2"),
    (groups[4], -0.355, "CT   /   Segmented body", gold, "ct"),
]:
    for ob in c.objects:
        ob.location = (0, y, 0)
    text(label, -0.53, y + 0.135, 0.023, color, "Arial Bold")
    vol = stats["ct"] if key == "ct" else stats[key]["mm3"]
    text(f"{vol / 1e6:.2f} L", 0.53, y + 0.135, 0.025, color, "Arial Bold", "RIGHT")
text(
    "1 mm grid    /    Overlaps counted once    /    Opposite limbs mirrored",
    -0.53,
    -0.501,
    0.015,
    muted,
)
text(
    "Macaulay et al. 2023   ·   CC BY 4.0", 0.53, -0.501, 0.015, muted, "Arial", "RIGHT"
)
s.render.filepath = str(Path("whole.png").resolve())
bpy.ops.render.render(write_still=True)
for label in list(s.objects):
    if label.type == "FONT":
        bpy.data.objects.remove(label, do_unlink=True)
groups[2].hide_render = groups[3].hide_render = False
# Temporary render-only crops of the four original groups.
cam = s.camera
s.render.resolution_x = 1584
s.render.resolution_y = 1296
cam.data.ortho_scale = 0.88
groups = list(s.collection.children)[:5]
for c, (x, y) in zip(
    groups,
    [(-0.27, 0.144), (0.17, 0.144), (-0.27, -0.184), (-0.27, -0.184), (0.17, -0.184)],
):
    for ob in c.objects:
        ob.location = (x, y, 0)
# Crop intersecting columns at identical local X planes.

for c in groups:
    for ob in list(c.objects):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        for x, normal in [(-0.146, -1), (0.246, 1)]:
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
text("American alligator", -0.416, 0.33, 0.034, font="Georgia")
text(
    "Pelvis, thighs and tail base",
    0.416,
    0.327,
    0.019,
    muted,
    "Georgia Italic",
    "RIGHT",
)
for label, x, y, col in [
    ("V1   /   Skeletal envelopes", -0.416, 0.289, blue),
    ("V2   /   With muscle estimates", 0.024, 0.289, mint),
    ("V2   /   Muscle groups", -0.416, -0.038, rose),
    ("CT   /   Segmented body", 0.024, -0.038, gold),
]:
    text(label, x, y, 0.019, col, "Arial Bold")
text(
    "Dorsal view    /    Same scale    /    Opposite limbs mirrored",
    -0.416,
    -0.337,
    0.013,
    muted,
)
text(
    "Macaulay et al. 2023   ·   CC BY 4.0",
    0.416,
    -0.337,
    0.013,
    muted,
    "Arial",
    "RIGHT",
)
s.render.filepath = str(Path("comparison.png").resolve())
bpy.ops.render.render(write_still=True)
