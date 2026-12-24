"""Film a body study that `tools/body_study.py` built.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/body_film.py -- --animal Tyrannosaurus

The film holds each shape of the study in turn and blends from one to the
next. It widens one solid as a hand would with S, puts it back, and then
turns the camera once round the animal. Two numbers stay on screen: the
volume of that solid and of the whole body. They are the study's own
readout, the geometry nodes that draw the row 'Now' on its board, so
Blender works them out again on every frame.

A blend between two shapes is an illustration. Only the shapes at its two
ends come from the plan, and the caption says so while a blend runs. Nothing
here is an animal moving.

The study file is opened and never saved. Before a held shape or the widened
solid is drawn, the numbers on screen are compared with the plan, and the
run fails if they differ. It needs ffmpeg, and writes frames/ and an MP4 a
phone can play into film/ beside the study.
`--sample` films the small made-up study instead, and `--every 6` draws one
frame in six for a quick look. `--no-frames` checks the numbers and sets up
every frame without drawing any, which needs neither a screen nor ffmpeg.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# NumPy alone. Blender's Python has no SciPy, which the planning modules need.
from bodyvolume import sample

VERSION = "envelope-v1"
WIDTH, HEIGHT = 1280, 800
FPS = 24
# How far the camera looks down on the animal while it turns round it.
TILT = math.radians(12)
# How much wider the solid is made by hand, across its long axis.
WIDER = 1.2
INK = (0.04, 0.05, 0.06, 1.0)
FAINT = (0.36, 0.38, 0.40, 1.0)
# How closely a number on screen must agree with the plan. Blender keeps node
# values in single precision.
CLOSE = 1e-4
# The picture is laid out in fractions of its own width.
MARGIN = 0.025
WORDS = 0.13
LETTERS = 0.03
SMALL = 0.0125
WHOLE = "Whole body"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--animal", default="Tyrannosaurus")
    parser.add_argument("--build", type=Path, help="folder with the plan and study")
    parser.add_argument("--out", type=Path, help="folder for the frames and the film")
    parser.add_argument(
        "--sample", action="store_true", help="film the made-up study instead"
    )
    parser.add_argument(
        "--every", type=int, default=1, help="draw one frame in this many"
    )
    parser.add_argument(
        "--no-frames", action="store_true", help="check and set up, but draw nothing"
    )
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


args = arguments()
if args.sample:
    plan = sample.plan()[0]
    made = args.build or ROOT / "build" / "body-volume" / "sample"
    credit = "A made-up sample · nothing here is an animal or comes from a dataset"
else:
    made = args.build or ROOT / "build" / "body-volume" / args.animal.lower() / VERSION
    plan = json.loads((made / "plan.json").read_text(encoding="utf-8"))
    credit = (
        f"{plan['animal']} · volume in cubic metres · bone hulls adapted from"
        " Dempsey (2025), CC BY 4.0 · factors from Macaulay et al. (2023), CC BY 4.0"
    )
out = args.out or made / "film"
animal, shapes, titles = plan["animal"], plan["shapes"], plan["titles"]
stem = f"{animal.lower().replace(' ', '-')}-body-study"
bpy.ops.wm.open_mainfile(filepath=str((made / f"{stem}.blend").resolve()), use_scripts=False)
scene = bpy.context.scene


def collection(start):
    """The study's collection whose name starts so."""
    return next(c for c in bpy.data.collections if c.name.startswith(start))


solids = list(collection("Solids").objects)
# The board is too small to read in a film. Its live numbers are drawn larger.
collection("Readout").hide_render = True

# Each frame of the study is one shape. Keep each shape's colour, then take
# the study's own animation off so that the film can set every value itself.
colours = []
for frame in range(1, len(shapes) + 1):
    scene.frame_set(frame)
    colours.append(np.array(solids[0].color))
key_sets = {thing.data.shape_keys.name: thing.data.shape_keys for thing in solids}
for thing in solids:
    thing.animation_data_clear()
for keys in key_sets.values():
    keys.animation_data_clear()

# Where the animal lies in every shape, both sides.
corners = []
for thing in solids:
    turn = np.array(thing.matrix_world)
    for block in thing.data.shape_keys.key_blocks:
        points = np.empty(len(block.data) * 3, "f")
        block.data.foreach_get("co", points)
        points = points.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        corners += [points.min(axis=0), points.max(axis=0)]
low, high = np.min(corners, axis=0), np.max(corners, axis=0)
long, across, tall = (float(side) for side in high - low)
centre = Vector(((low + high) / 2).tolist())

# The widest picture holds the animal seen from the front and above, with
# room for the words below. Seen from the side it needs less, so the camera
# stands that much nearer until the turn begins.
flat = math.hypot(long, across)
upright = tall * math.cos(TILT) + flat * math.sin(TILT)
ratio = HEIGHT / WIDTH
room_up = ratio - 2 * MARGIN - WORDS
wide = max(flat / (1 - 2 * MARGIN), upright / room_up)
near = max(flat / (1 - 2 * MARGIN), tall / room_up) / wide
margin, bottom, left = MARGIN * wide, -ratio * wide / 2, -wide / 2 + MARGIN * wide

film = bpy.data.collections.new("Film")
scene.collection.children.link(film)
eye = bpy.data.objects.new("Film", bpy.data.cameras.new("Film"))
film.objects.link(eye)
eye.data.type, eye.data.ortho_scale = "ORTHO", wide
eye.data.clip_start, eye.data.clip_end = 0.01 * wide, 10 * wide
scene.camera = eye
# Everything written on the picture hangs from this, so that it keeps its
# place and size in the picture however near the camera stands.
overlay = bpy.data.objects.new("Film · words", None)
film.objects.link(overlay)
overlay.parent = eye
scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
scene.render.resolution_percentage = 100


def look(turned, tilt, nearer=1.0):
    """Stand the camera `turned` round the animal from its side, looking down by `tilt`.

    `nearer` is the share of the widest picture that this one takes in.
    """
    towards = Vector(
        (
            -math.sin(turned) * math.cos(tilt),
            math.cos(turned) * math.cos(tilt),
            -math.sin(tilt),
        )
    )
    eye.rotation_euler = (-towards).to_track_quat("Z", "Y").to_euler()
    up = eye.rotation_euler.to_matrix() @ Vector((0, 1, 0))
    eye.data.ortho_scale = wide * nearer
    overlay.scale = (nearer, nearer, nearer)
    # The animal sits in the part of the picture above the words.
    eye.location = centre - up * (WORDS * wide * nearer / 2) - towards * 3 * wide


def words(text, x, y, size, colour=INK):
    """Words that stay where they are in the picture, in front of everything."""
    curve = bpy.data.curves.new(text[:40], "FONT")
    curve.body, curve.size = text, size
    made_here = bpy.data.objects.new(text[:40], curve)
    film.objects.link(made_here)
    made_here.parent = overlay
    made_here.location, made_here.color = (x, y, -0.5 * wide), colour
    return made_here


def width(thing):
    bpy.context.view_layer.update()
    return float(thing.dimensions[0])


def showing(thing):
    """The number a readout is showing now, and how tall its figures are drawn."""
    data = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    values = np.empty(len(data.vertices), "f")
    data.attributes["volume"].data.foreach_get("value", values)
    if len(values) == 0 or float(np.ptp(values)) != 0.0:
        raise SystemExit(f"{thing.name} shows no single number")
    points = np.empty(len(data.vertices) * 3, "f")
    data.vertices.foreach_get("co", points)
    return float(values[0]), float(np.ptp(points.reshape(-1, 3)[:, 1]))


def live(of, right, y):
    """The study's own live number for a solid or the whole body, drawn larger."""
    tree = bpy.data.node_groups[f"Now · {of}"]
    made_here = bpy.data.objects.new(f"Film · {of}", bpy.data.meshes.new(f"Film · {of}"))
    film.objects.link(made_here)
    made_here.modifiers.new("Volume now", "NODES").node_group = tree
    made_here.parent = overlay
    made_here.location, made_here.color = (right, y, -0.5 * wide), INK
    larger = figure / showing(made_here)[1]
    made_here.scale = (larger, larger, larger)
    return made_here


look(0.0, 0.0)
letters = LETTERS * wide
ruler = words("0", 0.0, 0.0, letters)
bpy.context.view_layer.update()
figure, digit = float(ruler.dimensions[1]), float(ruler.dimensions[0])
bpy.data.objects.remove(ruler)

# The solid that is widened by hand: the largest one that is not a copy.
readable = [t for t in solids if f"Now · {t.name}" in bpy.data.node_groups]
line = bottom + margin + 0.035 * wide
tried = max(
    readable, key=lambda thing: showing(bpy.data.objects[f"Now · {thing.name}"])[0]
)
readouts = {}
room = 9 * digit
at = left
for of in (WHOLE, tried.name):
    label = words(of, at, line, letters, FAINT)
    at += width(label) + 0.6 * digit + room
    readouts[of] = live(of, at, line)
    at += 3 * digit
words(credit, left, bottom + margin, SMALL * wide, FAINT)


def numbered(at):
    return f"{at + 1} of {len(shapes)} · {titles[shapes[at]]}"


def eased(part):
    return part * part * (3 - 2 * part)


# What the film shows, a step at a time: seconds, caption, where along the
# list of shapes, how wide the tried solid is, how far round the camera is.
steps = []


def step(seconds, caption, along, wider=1.0, turned=0.0):
    steps.append((seconds, caption, along, wider, turned))


last = len(shapes) - 1
by_hand = f"{tried.name} widened by hand · its volume follows"
step(1.25, numbered(0), 0)
for now in range(max(1, len(shapes))):
    if now:
        step(
            1.5,
            f"Blending to {titles[shapes[now]].lower()} · an illustration, not an estimate",
            lambda part, now=now: now - 1 + eased(part),
        )
        step(1.25, numbered(now), now)
    if now == min(1, last):
        step(1.25, by_hand, now, lambda part: 1 + (WIDER - 1) * eased(part))
        step(0.75, by_hand, now, WIDER)
        step(1.0, "and put back", now, lambda part: WIDER - (WIDER - 1) * eased(part))
        step(0.5, numbered(now), now)
step(8.0, f"{numbered(last)} · seen from all round", last, turned=eased)
step(0.75, numbered(last), last)

# One caption, sized so that the longest of them fits the picture.
caption = words("", left, bottom + margin + 0.085 * wide, letters)
longest = 0.0
for _, text, *_ in steps:
    caption.data.body = text
    longest = max(longest, width(caption))
caption.data.size = letters * min(1.0, (wide - 2 * margin) / longest)

long_axis = int(np.argmax(np.array(tried.dimensions)))


def value(of, part):
    return of(part) if callable(of) else float(of)


def show(along, wider):
    """Every solid at a place along the list of shapes: 1.5 is half way from the second to the third."""
    lower = max(0, min(int(along), last - 1))
    part = along - lower
    for keys in key_sets.values():
        for own, shape in enumerate(shapes[1:], start=1):
            keys.key_blocks[titles[shape]].value = (
                1 - part if own == lower else part if own == lower + 1 else 0.0
            )
    upper = min(lower + 1, last)
    colour = colours[lower] * (1 - part) + colours[upper] * part
    for thing in solids:
        thing.color = colour.tolist()
    tried.scale = [1.0 if axis == long_axis else wider for axis in range(3)]
    bpy.context.view_layer.update()


def agree(what, shown, expected):
    if abs(shown / expected - 1) > CLOSE:
        raise SystemExit(f"{what}: the film shows {shown:.6g}, the plan gives {expected:.6g}")
    return abs(shown / expected - 1)


# Check every number the film holds on screen before any frame is drawn.
off, held = 0.0, {}
for at, shape in enumerate(shapes):
    show(at, 1.0)
    whole = showing(readouts[WHOLE])[0]
    held[at] = (whole, showing(readouts[tried.name])[0])
    off = max(off, agree(f"{titles[shape]}, whole body", whole, plan["whole_body"][shape]))
whole, one = held[min(1, last)]
show(min(1, last), WIDER)
grown = one * WIDER**2
off = max(
    off,
    agree(f"{tried.name} widened", showing(readouts[tried.name])[0], grown),
    agree("whole body with it widened", showing(readouts[WHOLE])[0], whole + grown - one),
)
print(f"numbers on screen against the plan: {off:.2e}")

frames = out / "frames"
if not args.no_frames:
    frames.mkdir(parents=True, exist_ok=True)
count = drawn = 0
for seconds, text, along, wider, turned in steps:
    caption.data.body = text
    length = round(seconds * FPS)
    for own in range(length):
        part = own / (length - 1) if length > 1 else 1.0
        count += 1
        if (count - 1) % args.every:
            continue
        show(value(along, part), value(wider, part))
        round_ = value(turned, part)
        # The camera rises and draws back as the turn begins, and comes
        # down and near again as it ends.
        rise = eased(min(1.0, 4 * part, 4 * (1 - part))) if round_ else 0.0
        look(2 * math.pi * round_, TILT * rise, near + (1 - near) * rise)
        drawn += 1
        if not args.no_frames:
            scene.render.filepath = str((frames / f"{drawn:04d}.png").resolve())
            bpy.ops.render.render(write_still=True)

if args.no_frames:
    print(f"film set up and not drawn: {drawn} frames, {count / FPS:.1f} seconds")
    sys.exit(0)
movie = out / f"{stem}.mp4"
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        f"{FPS}/{args.every}",
        "-i",
        str(frames / "%04d.png"),
        # Frames left by a longer run are not part of this film.
        "-frames:v",
        str(drawn),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "20",
        str(movie),
    ],
    check=True,
)
print(f"film: {movie} · {drawn} frames, {count / FPS:.1f} seconds")
