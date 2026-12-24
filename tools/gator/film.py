"""Render both rows of a saved comparison scene, then loop the motion.

Run it from the version's build folder, on the scene that scene.py saved there
and with the same scene.json:

    cd build/alligator-v7
    blender -b --factory-startup --disable-autoexec alligator-v7.blend \
        --python-exit-code 1 \
        -P ../../tools/gator/film.py -- ../../tools/alligator_v7/scene.json

The "film" part of scene.json names the camera, the cut through the trunk, the
captions, the number printed on every frame and the frame used for the stills.
It needs ffmpeg. It writes frames/, front.mp4, side-by-side.mp4, comparison.png
and wide.png.

Each frame is checked as it is written. The script stops if the bones came out
black, which Cycles has done without reporting an error.
"""

import json
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

plan = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
film = plan["film"]
CONTROL = plan["control"]["key"]
STUDY = plan["study"]["key"]

s = bpy.context.scene
s.render.resolution_x = 960
s.render.resolution_y = 512
s.render.resolution_percentage = 100
s.cycles.samples = 12
s.render.use_persistent_data = True
folder = Path("frames")
folder.mkdir(exist_ok=True)
# One number per version and frame, printed under each row. A series may hold
# one list per version or one per side of each version.
readout = film["readout"]
series = json.loads(Path("frames.json").read_text())[readout["series"]]
rows = {o.name[:2].lower(): o for o in bpy.data.objects if "row_y" in o}
DEPTH = 1.0
# Everything further forward than this is clipped, in metres ahead of the hips.
# None leaves the animal whole.
CUT = film["cut"]
assert CUT is not None or not film["midline"]
# The rows are belly up in the saved scene, so the camera's own up is the
# world's down. Each camera stands DEPTH from the point it frames.
CAMERAS = {
    # At the head, looking toward the tail with the back up.
    "head-on": {
        "light": "Head-on",
        "name": "Head-on ",
        "view": ((0, 0, -1, 0), (1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 0, 1)),
        "backdrop": {"location": (1.2, 0, 0), "rotation": (0, 1.5708, 0)},
        "stand": lambda row_y: (-0.045 - DEPTH, row_y, 0.004),
    },
    # On the animal's right, looking across it with the back up and the head
    # to the right.
    "right side": {
        "light": "Side",
        "name": "Right side ",
        "view": ((-1, 0, 0, 0), (0, 0, -1, 0), (0, -1, 0, 0), (0, 0, 0, 1)),
        "backdrop": {"location": (0, 1.2, 0), "rotation": (1.5708, 0, 0)},
        "stand": lambda row_y: (-0.012, row_y - DEPTH, 0.018),
    },
}
shot = CAMERAS[film["camera"]]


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
    # Just in front of the cut. With no cut, in front of the nearer limb. The
    # camera has no perspective.
    ob.location = (x, y, -0.5 if CUT is None else -(DEPTH - CUT + 0.0006))
    ob.visible_shadow = False
    ob.data.materials.append(col)
    return f


view = Matrix(shot["view"])
light = bpy.data.lights.new(shot["light"], "SUN")
light.energy = 2.6
light.angle = 0.4
lamp = bpy.data.objects.new(shot["light"], light)
s.collection.objects.link(lamp)
lamp.matrix_world = view @ Matrix.Rotation(-0.5, 4, "X") @ Matrix.Rotation(0.35, 4, "Y")
bpy.ops.mesh.primitive_plane_add(size=4, **shot["backdrop"])
bpy.context.object.data.materials.append(bpy.data.materials["Ground"])
shots = {}
for k, title, rgb in [
    (CONTROL, plan["control"]["film_title"], (0.40, 0.76, 0.99)),
    (STUDY, plan["study"]["film_title"], (0.23, 0.92, 0.70)),
]:
    cam = bpy.data.objects.new(shot["name"] + k.upper(), bpy.data.cameras.new(k))
    s.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.232
    cam.data.clip_start = 0.01 if CUT is None else DEPTH - CUT
    cam.data.clip_end = 4
    # The hips sit at the row's display origin, not at the empty's own origin.
    cam.matrix_world = Matrix.Translation(shot["stand"](rows[k]["row_y"])) @ view
    col = ink(k + " caption", rgb)
    grey = ink(k + " note", (0.57, 0.7, 0.74))
    caption(cam, -0.109, 0.052, col, 0.0074).body = title
    caption(cam, -0.109, -0.042, grey, 0.0052).body = readout["label"]
    value = caption(cam, -0.109, -0.052, col, 0.0088)
    caption(cam, 0.109, -0.052, grey, 0.0052, "RIGHT").body = film["right_edge"]
    caption(cam, 0.109, 0.052, grey, 0.0052, "RIGHT").body = film["view"]
    if film["midline"]:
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


def bone_in_view(cam, hidden, step=16):
    """Pixels, one every `step`, whose nearest drawn surface is the outside of a bone."""
    graph = bpy.context.evaluated_depsgraph_get()
    wide, high = s.render.resolution_x, s.render.resolution_y
    aim = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
    reach = cam.data.clip_end - cam.data.clip_start
    found = []
    for py in range(step // 2, high, step):
        for px in range(step // 2, wide, step):
            x = ((px + 0.5) / wide - 0.5) * cam.data.ortho_scale
            y = ((py + 0.5) / high - 0.5) * cam.data.ortho_scale * high / wide
            start = cam.matrix_world @ Vector((x, y, -cam.data.clip_start))
            # The other row is hidden from the render but not from the ray.
            for _ in range(16):
                hit, spot, normal, _, ob, _ = s.ray_cast(graph, start, aim, distance=reach)
                if not hit or ob.name not in hidden:
                    break
                start = spot + aim * 1e-5
            if hit and ob.name not in hidden and normal.dot(aim) < 0:
                slots = ob.material_slots
                if slots and slots[0].material == BONE:
                    found.append((px, py))
    return found


def check_bones(path, cam, hidden, label):
    """Stop if the bones came out black in the frame just written.

    Cycles has drawn every bone black for a run of frames, with no error and
    with the muscles correct (issue 22). A lit bone is never black here: the
    darkest bone pixel of a good frame is brighter than DARK.
    """
    where = bone_in_view(cam, hidden)
    assert len(where) >= 20, f"{label}: too little bone in view to check the render"
    image = bpy.data.images.load(str(path))
    wide, high = image.size
    pixels = np.empty(wide * high * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    pixels = pixels.reshape(high, wide, 4)
    dark = sum(pixels[py, px, :3].max() < DARK for px, py in where)
    assert 2 * dark < len(where), (
        f"{label}: {dark} of {len(where)} points on bone are black. "
        "Blender does this now and then. Render again."
    )


BONE = bpy.data.materials["bone"]
DARK = 0.03
hidden = {
    k: {o.name for other, c in collections.items() if other != k for o in c.all_objects}
    | {o.name for other, (_, _, hud) in shots.items() if other != k for o in hud}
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
        values = series[k] if readout["side"] is None else series[k][readout["side"]]
        value.body = readout["format"].format(values[i - 1])
        s.camera = cam
        s.render.filepath = str((folder / f"{k}-{i:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)
        check_bones(s.render.filepath, cam, hidden[k], f"{k} frame {i}")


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
        f"frames/{CONTROL}-{film['still']:04d}.png",
        "-i",
        f"frames/{STUDY}-{film['still']:04d}.png",
        "-filter_complex",
        stack,
        name,
    )
