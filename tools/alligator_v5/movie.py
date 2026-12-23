"""Render one matched bend, then hold and reverse it for playback."""

import subprocess
from pathlib import Path

import bpy

s = bpy.context.scene
s.render.resolution_x = 960
s.render.resolution_y = 1024
s.render.resolution_percentage = 100
s.cycles.samples = 5
s.render.use_persistent_data = True
folder = Path("frames")
folder.mkdir(exist_ok=True)
# Show a magnified transverse section of the right longus next to each
# view. Both indicators have the same scale and track the same topology.
import numpy as np


def ink(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    node = nt.nodes.new("ShaderNodeEmission")
    node.inputs[0].default_value = (*rgb, 1)
    nt.links.new(node.outputs[0], nt.nodes.get("Material Output").inputs[0])
    return mat


def caption(x, y, col, size=0.009):
    f = bpy.data.curves.new("Measurement", "FONT")
    f.font = bpy.data.fonts.load(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", check_existing=True
    )
    f.size = size
    f.align_y = "CENTER"
    ob = bpy.data.objects.new("Measurement", f)
    s.collection.objects.link(ob)
    ob.location = (x, y, 0.13)
    ob.visible_shadow = False
    ob.data.materials.append(col)
    return f


def outline(col):
    f = bpy.data.curves.new("Section", "CURVE")
    f.dimensions = "3D"
    f.bevel_depth = 0.00064
    f.bevel_resolution = 2
    line = f.splines.new("POLY")
    line.points.add(31)
    line.use_cyclic_u = True
    ob = bpy.data.objects.new("Section", f)
    s.collection.objects.link(ob)
    ob.visible_shadow = False
    ob.data.materials.append(col)
    return line.points


def update(line, xyz):
    line.foreach_set("co", np.c_[xyz, np.ones(len(xyz))].astype("f").ravel())


cols = [ink("V4 section", (0.40, 0.76, 0.99)), ink("V5 section", (0.23, 0.92, 0.70))]
elements = []
for row, k in enumerate(["v4", "v5"]):
    y = [0.105, -0.105][row]
    col = cols[row]
    title = caption(0.091, y - 0.052, col, 0.007)
    title.body = "Right longus    /    section area"
    value = caption(0.091, y - 0.069, col, 0.011)
    elements.append(
        (
            bpy.data.objects[k + " | R Caudofemoralis longus"],
            outline(col),
            outline(col),
            value,
            y,
        )
    )
s.render.filepath = str(folder.resolve()) + "/"
for i in range(1, 42):
    s.frame_set(i)
    dg = bpy.context.evaluated_depsgraph_get()
    for obj, mark, section, value, y in elements:
        mesh = obj.evaluated_get(dg).data
        ring = np.array([v.co[:] for v in mesh.vertices[352:384]])
        offset = ring - ring.mean(0)
        area = (
            np.linalg.norm(np.cross(offset, np.roll(offset, -1, axis=0)).sum(0)) * 0.5e6
        )
        if obj == elements[0][0]:
            ref = area
        value.body = f"{round(area)} mm²" + (
            f"   ({(area / ref - 1) * 100:+.1f}%)" if obj != elements[0][0] else ""
        )
        screen = ring * [1, -1, 0] + [0, y, 0.12]
        update(mark, screen)
        update(
            section,
            np.c_[offset[:, 1], offset[:, 2], np.zeros(32)] * 1.65
            + [0.059, y - 0.061, 0.12],
        )
    s.render.filepath = str((folder / f"{i:04d}.png").resolve())
    bpy.ops.render.render(write_still=True)
# A one-second hold at the fitted pose, then reverse the evaluated frames.
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        "20",
        "-start_number",
        "1",
        "-i",
        "frames/%04d.png",
        "-filter_complex",
        "[0:v]split[f][r];[f]tpad=stop_mode=clone:stop_duration=1[hold];[r]reverse[back];[hold][back]concat=n=2:v=1:a=0[out]",
        "-map",
        "[out]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "17",
        "hip.mp4",
    ],
    check=True,
)
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        "hip.mp4",
        "-filter_complex",
        "[0:v]split[a][b];[a]crop=iw:ih/2:0:0[l];[b]crop=iw:ih/2:0:ih/2[r];[l][r]hstack[out]",
        "-map",
        "[out]",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "side-by-side.mp4",
    ],
    check=True,
)
