"""Render both versions head-on with the trunk cut away, then loop the swing."""

import json
import subprocess
from pathlib import Path

import bpy
from mathutils import Matrix

s = bpy.context.scene
s.render.resolution_x = 960
s.render.resolution_y = 512
s.render.resolution_percentage = 100
s.cycles.samples = 12
s.render.use_persistent_data = True
folder = Path("frames")
folder.mkdir(exist_ok=True)
gaps = json.loads(Path("frames.json").read_text())["femur_to_torso_clearance_mm"]
rows = {o.name[:2].lower(): o for o in bpy.data.objects if "row_y" in o}
DEPTH = 1.0
# Everything further forward than this is clipped, in metres ahead of the hips.
CUT = 0.027


def ink(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    node = nt.nodes.new("ShaderNodeEmission")
    node.inputs[0].default_value = (*rgb, 1)
    nt.links.new(node.outputs[0], nt.nodes.get("Material Output").inputs[0])
    return mat


def caption(cam, x, y, col, size, align="LEFT"):
    f = bpy.data.curves.new("Caption", "FONT")
    f.font = bpy.data.fonts.load(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", check_existing=True
    )
    f.size = size
    f.align_x = align
    f.align_y = "CENTER"
    ob = bpy.data.objects.new("Caption", f)
    s.collection.objects.link(ob)
    ob.parent = cam
    ob.location = (x, y, -(DEPTH - CUT + 0.0006))
    ob.visible_shadow = False
    ob.data.materials.append(col)
    return f


# The camera stands at the head and looks toward the tail with the back up.
# The rows are belly up in the saved scene, so its own up is the world's down.
view = Matrix(((0, 0, -1, 0), (1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
light = bpy.data.lights.new("Head-on", "SUN")
light.energy = 2.6
light.angle = 0.4
lamp = bpy.data.objects.new("Head-on", light)
s.collection.objects.link(lamp)
lamp.matrix_world = view @ Matrix.Rotation(-0.5, 4, "X") @ Matrix.Rotation(0.35, 4, "Y")
bpy.ops.mesh.primitive_plane_add(size=4, location=(1.2, 0, 0), rotation=(0, 1.5708, 0))
bpy.context.object.data.materials.append(bpy.data.materials["Ground"])
shots = {}
for k, title, rgb in [
    ("v5", "V5    /    Left femur mirrored in the file", (0.40, 0.76, 0.99)),
    ("v6", "V6    /    Left femur mirrored in the pelvis", (0.23, 0.92, 0.70)),
]:
    cam = bpy.data.objects.new("Head-on " + k.upper(), bpy.data.cameras.new(k))
    s.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.232
    cam.data.clip_start = DEPTH - CUT
    cam.data.clip_end = 4
    # The hips sit at the row's display origin, not at the empty's own origin.
    cam.matrix_world = (
        Matrix.Translation((-0.045 - DEPTH, rows[k]["row_y"], 0.004)) @ view
    )
    col = ink(k + " caption", rgb)
    grey = ink(k + " note", (0.57, 0.7, 0.74))
    caption(cam, -0.109, 0.052, col, 0.0074).body = title
    caption(cam, -0.109, -0.042, grey, 0.0052).body = "Left femur to pelvis, nearest"
    value = caption(cam, -0.109, -0.052, col, 0.0088)
    caption(cam, 0.109, -0.052, grey, 0.0052, "RIGHT").body = "Animal's left"
    caption(
        cam, 0.109, 0.052, grey, 0.0052, "RIGHT"
    ).body = "From the head   /   Trunk cut away"
    # A hairline on the pelvis's own midline, to judge the two sides against.
    bpy.ops.mesh.primitive_plane_add(size=1)
    line = bpy.context.object
    line.parent = cam
    line.location = (0, 0, -(DEPTH - CUT + 0.0004))
    line.scale = (0.00022, 0.094, 1)
    line.visible_shadow = False
    line.data.materials.append(ink(k + " midline", (0.2, 0.3, 0.34)))
    shots[k] = (cam, value, [o for o in bpy.data.objects if o.parent == cam])

collections = {
    k: next(c for c in s.collection.children if c.name.lower().startswith(k))
    for k in shots
}
for i in range(1, 42):
    s.frame_set(i)
    for k, (cam, value, _extras) in shots.items():
        for other, c in collections.items():
            c.hide_render = other != k
        for other, (_, _, hud) in shots.items():
            for o in hud:
                o.hide_render = other != k
        value.body = f"{gaps[k]['L'][i - 1]:.1f} mm"
        s.camera = cam
        s.render.filepath = str((folder / f"{k}-{i:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


# A one-second hold at the far pose, then the same frames in reverse.
loop = "split[f][r];[f]tpad=stop_mode=clone:stop_duration=1[hold];[r]reverse[back];[hold][back]concat=n=2:v=1:a=0"
sources = []
for k in shots:
    sources += ["-framerate", "20", "-start_number", "1", "-i", f"frames/{k}-%04d.png"]
encode = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
for stack, name in [("vstack", "front.mp4"), ("hstack", "side-by-side.mp4")]:
    ffmpeg(
        *sources,
        "-filter_complex",
        f"[0:v][1:v]{stack}," + loop + "[out]",
        "-map",
        "[out]",
        *encode,
        "-crf",
        "17",
        name,
    )
for stack, name in [("vstack", "comparison.png"), ("hstack", "wide.png")]:
    ffmpeg(
        "-i",
        "frames/v5-0041.png",
        "-i",
        "frames/v6-0041.png",
        "-filter_complex",
        stack,
        name,
    )
