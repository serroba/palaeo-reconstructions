"""Render a saved face study and pack it with three matched views for phone review."""

import sys
from math import cos, pi
from pathlib import Path
from subprocess import run

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blender_rex import SPECIES
from face_studio import CONTROL, OUT, update_control

directory = OUT / "face-motion"


def render_previous(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    scene = bpy.context.scene
    ctrl = bpy.data.objects[CONTROL]
    if scene.render.fps != 24 or scene.frame_end != 191 or ctrl["Manual jaw"]:
        raise ValueError("Expected the saved 24 fps opening study")
    update_control(ctrl, "Original", False)
    scene.cycles.samples = 4
    scene.cycles.max_bounces = 3
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 50
    directory.mkdir(exist_ok=True, parents=True)
    for frame in range(192):
        scene.frame_set(frame)
        update_control(ctrl, "View angle", 160 + 15 * cos(2 * pi * frame / 192))
        scene.render.filepath = str(directory / f"previous-{frame:03d}.png")
        bpy.ops.render.render(write_still=True)


def pack():
    # The top row is original / v6. The bottom row is v4 / v5.
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    for name in ["original", "integrated", "previous"]:
        cmd += ["-framerate", "24", "-i", str(directory / f"{name}-%03d.png")]
    cmd += [
        "-i",
        str(SPECIES / "reviews/face-v4/comparison.mp4"),
        "-filter_complex",
        "[3:v]crop=720:480:720:0[old];[0:v][1:v]hstack[top];[old][2:v]hstack[bottom];[top][bottom]vstack",
        "-frames:v",
        "192",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-g",
        "12",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Adapted from AnimalAnimator.com https://animalanimator.com/free-3d-animated-t-rex-reference/ under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ | Original geometry and v6 above, v4 and v5 below. Modified skin, motion, lighting, materials and framing.",
        str(directory / "studies.mp4"),
    ]
    run(cmd, check=True)
    poster = str(directory / "cover.png")
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(directory / "studies.mp4"),
            "-vf",
            "select=eq(n\\,92)",
            "-frames:v",
            "1",
            poster,
        ],
        check=True,
    )
    run(
        ["cwebp", "-quiet", "-q", "86", poster, "-o", str(directory / "cover.webp")],
        check=True,
    )


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    if args[0] != "--pack-only":
        render_previous(Path(args[0]).resolve())
    if "--render-only" not in args:
        pack()
