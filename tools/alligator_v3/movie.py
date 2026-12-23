"""Optional Blender movie. Run against the reopened V3 file."""

import subprocess
from pathlib import Path

import bpy

s = bpy.context.scene
s.view_layers["Attachments"].use = False
s.render.resolution_x = 840
s.render.resolution_y = 1136
s.camera.location.x = 0.258
s.camera.data.ortho_scale = 0.974
s.render.resolution_percentage = 100
s.cycles.samples = 5
s.cycles.use_denoising = True
s.render.use_persistent_data = True
s.render.image_settings.file_format = "PNG"


def ink(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    e = m.node_tree.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (*color, 1)
    m.node_tree.links.new(
        e.outputs[0], m.node_tree.nodes.get("Material Output").inputs[0]
    )
    return m


bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -1))
bpy.context.object.data.materials.append(ink("Backdrop", (0.006, 0.016, 0.022)))


def label(txt, x, y, size, col, font="Arial Bold"):
    f = bpy.data.curves.new("Label", "FONT")
    f.font = bpy.data.fonts.load(
        "/System/Library/Fonts/Supplemental/" + font + ".ttf", check_existing=True
    )
    f.body = txt
    f.align_y = "CENTER"
    f.size = size
    o = bpy.data.objects.new("Label", f)
    s.collection.objects.link(o)
    o.location = (x, y, 0.5)
    o.visible_shadow = False
    o.data.materials.append(ink(txt, col))


label("American alligator", -0.08, 0.448, 0.043, (0.83, 0.9, 0.95), "Georgia")
label("V2    /    Straight tail", 0.12, 0.405, 0.027, (0.42, 0.74, 0.99))
label("V3    /    Articulated tail", 0.12, 0.101, 0.027, (0.22, 0.88, 0.72))
label("CT    /    Reference", 0.12, -0.213, 0.027, (1, 0.68, 0.3))
label(
    "Three CT guides   /   Same skin dimensions   /   Macaulay et al. 2023   ·   CC BY 4.0",
    -0.08,
    -0.456,
    0.016,
    (0.56, 0.68, 0.7),
    "Arial",
)
folder = Path("frames")
folder.mkdir(exist_ok=True)
s.render.filepath = str(folder.resolve()) + "/"
s.frame_start = 1
s.frame_end = 41
bpy.ops.render.render(animation=True)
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
        "tail.mp4",
    ],
    check=True,
)
