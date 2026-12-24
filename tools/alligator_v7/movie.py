"""Render both versions from the animal's right side, then loop the stroke."""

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
below = json.loads(Path("frames.json").read_text())["right_femur_below_horizontal_deg"]
rows = {o.name[:2].lower(): o for o in bpy.data.objects if "row_y" in o}
DEPTH = 1.0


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
    # In front of the nearer limb. The camera has no perspective.
    ob.location = (x, y, -0.5)
    ob.visible_shadow = False
    ob.data.materials.append(col)
    return f


# The camera stands on the animal's right and looks across it with the back
# up and the head to the right. The rows are belly up in the saved scene, so
# its own up is the world's down.
view = Matrix(((-1, 0, 0, 0), (0, 0, -1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
light = bpy.data.lights.new("Side", "SUN")
light.energy = 2.6
light.angle = 0.4
lamp = bpy.data.objects.new("Side", light)
s.collection.objects.link(lamp)
lamp.matrix_world = view @ Matrix.Rotation(-0.5, 4, "X") @ Matrix.Rotation(0.35, 4, "Y")
bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 1.2, 0), rotation=(1.5708, 0, 0))
bpy.context.object.data.materials.append(bpy.data.materials["Ground"])
shots = {}
for k, title, rgb in [
    ("v6", "V6    /    Invented swing", (0.40, 0.76, 0.99)),
    ("v7", "V7    /    Measured stance angles", (0.23, 0.92, 0.70)),
]:
    cam = bpy.data.objects.new("Right side " + k.upper(), bpy.data.cameras.new(k))
    s.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.232
    cam.data.clip_start = 0.01
    cam.data.clip_end = 4
    # The hips sit at the row's display origin, not at the empty's own origin.
    cam.matrix_world = (
        Matrix.Translation((-0.012, rows[k]["row_y"] - DEPTH, 0.018)) @ view
    )
    col = ink(k + " caption", rgb)
    grey = ink(k + " note", (0.57, 0.7, 0.74))
    caption(cam, -0.109, 0.052, col, 0.0074).body = title
    caption(cam, -0.109, -0.042, grey, 0.0052).body = "Right femur below horizontal"
    value = caption(cam, -0.109, -0.052, col, 0.0088)
    caption(cam, 0.109, -0.052, grey, 0.0052, "RIGHT").body = "Head"
    caption(
        cam, 0.109, 0.052, grey, 0.0052, "RIGHT"
    ).body = "From the animal's right side"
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
        value.body = f"{below[k][i - 1]:.0f}°"
        s.camera = cam
        s.render.filepath = str((folder / f"{k}-{i:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


# A one-second hold at the far pose, then the same frames in reverse. The
# stills are the middle of the stroke, where the femur is lowest.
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
        "frames/v6-0021.png",
        "-i",
        "frames/v7-0021.png",
        "-filter_complex",
        stack,
        name,
    )
