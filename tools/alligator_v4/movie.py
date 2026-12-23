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
        "wrap.mp4",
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
        "wrap.mp4",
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
