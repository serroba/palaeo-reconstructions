"""Editable side-by-side study and a fixed-scale orthographic comparison plate."""

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.name = "American alligator | Volumes"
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


cl = {
    k: collection(t)
    for k, t in zip(
        ["shell", "ct", "bones", "raw"],
        [
            "01   Estimate | smooth display",
            "02   CT | segmented body",
            "03   Bones | left view",
            "04   MuSkeMo | 44 raw segments",
        ],
    )
}
studio = collection("05   Camera and lighting")
colours = {
    "shell": (0.115, 0.55, 0.485),
    "bones": (0.92, 0.83, 0.67),
    "ct": (0.87, 0.634, 0.32),
    "raw": (0.25, 0.70, 0.64),
}
materials = {k: material(k, v) for k, v in colours.items()}
for kind, part in json.loads(Path("objects.json").read_text()):
    d = np.load(f"assets/{kind}-{part}.npz")
    mesh = bpy.data.meshes.new(part)
    mesh.from_pydata((d["v"] / 1000).tolist(), [], d["f"].tolist())
    mesh.materials.append(materials[kind])
    mesh.polygons.foreach_set(
        "use_smooth", np.full(len(mesh.polygons), kind != "raw", dtype=bool)
    )
    mesh.update()
    ob = bpy.data.objects.new(kind + " | " + part, mesh)
    cl[kind].objects.link(ob)
    ob.location.x = 0.56 if kind == "ct" else -0.56
    ob["Mirror note"] = (
        "Both limbs use the published right side."
        if part.startswith("R")
        else "See study notes"
    )
for name in ["bones", "raw"]:
    cl[name].hide_viewport = True
    cl[name].hide_render = True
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
s.render.resolution_y = 408
s.world.node_tree.nodes.get("Background").inputs[1].default_value = 0.68
note = bpy.data.texts.new("READ ME | Alligator")
note.write("""Left = estimate. Right = reduced CT mesh. Top view, snout left, units in mm.
Switch the left side using Outliner collection monitors 01, 03, 04 (one at a time).
The second limb in each pair is mirrored in both views. Tail bones were realigned.
To overlay: move all the CT objects -1.12 m in X and use X-ray.
The estimate is a smooth display of 44 hull expansions, not a tissue simulation.
Volumes come from the raw segments, before blending or preview mesh simplification.
Source: Macaulay et al. 2023, https://doi.org/10.17638/datacat.liverpool.ac.uk/2164
CC BY 4.0. See the accompanying report for procedure and limits.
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
    filepath=str(Path("alligator.blend").resolve()), compress=True
)
bpy.ops.wm.open_mainfile(
    filepath=str(Path("alligator.blend").resolve()), use_scripts=False
)
s = bpy.context.scene
assert [
    len(bpy.data.collections[x].objects)
    for x in sorted(bpy.data.collections.keys())[:4]
] == [1, 13, 43, 44]
print("Study reopened")
# Temporary linked duplicates let both rows use the same projection and light rig.
s.render.resolution_y = 1010
for c in list(s.collection.children)[:2]:
    for ob in list(c.objects):
        other = ob.copy()
        c.objects.link(other)
        ob.location.y = 0.119
        other.rotation_euler.x = math.radians(-66)
        other.location.y = -0.261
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


mint = (0.18, 0.82, 0.68)
gold = (1, 0.67, 0.26)
muted = (0.42, 0.56, 0.60)
text("American alligator", -1.08, 0.506, 0.081, font="Georgia")
text("Alligator mississippiensis", 1.08, 0.50, 0.042, muted, "Georgia Italic", "RIGHT")
for x, title, vol, color in [
    (-1.085, "Reconstruction", "3.77 L", mint),
    (0.035, "CT reference", "4.34 L", gold),
]:
    text(title, x, 0.361, 0.052, color, "Arial Bold")
    text(vol, x + 1.04, 0.361, 0.048, color, "Arial", "RIGHT")
text(
    "Matched views   /   Volumes summed before smoothing   /   Opposite limbs mirrored",
    -1.08,
    -0.508,
    0.032,
    muted,
)
text(
    "Macaulay et al. 2023   ·   CC BY 4.0", 1.08, -0.508, 0.031, muted, "Arial", "RIGHT"
)
s.render.filepath = str(Path("comparison.png").resolve())
bpy.ops.render.render(write_still=True)
