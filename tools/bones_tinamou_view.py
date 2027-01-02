"""Draw the chicken, its skin on a tinamou's bones, and the tinamou in its own.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_tinamou_view.py -- --publish docs/bones/v49 --film

It needs what `tools/bones_tinamou.py` wrote. The first picture shows the three
birds. The film shows them swaying together while the chicken's skin leaves the
chicken and is laid on the tinamou's bones, bone by bone. The second picture
paints the tinamou by how far its own skin is from the one carried to it. The
third cuts both skins through the trunk and shows how far apart they are in each
part of the body. The scene is saved as a `.blend`, opened again and held against
the arrays before anything is drawn from it. `--self-test` does the same to
made-up boxes, and then spoils the scene and the chart to see that it is noticed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_tailor_view import drawn, told
from bones_view import INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v49" / "tinamou.json"
OUT = ROOT / "build" / "bones" / "v49"
BIRDS = OUT / "tinamou.npz"
SKIN, CARRIED, LEAN, OTHER, PLAIN, INSIDE = paint("#c9a58a"), paint("#257de0"), paint("#8fbdf0"), paint("#e8662a"), paint("#8a8578"), paint("#b9ad97")
# From each scan's axes to Blender's, seen from the bird's right: ahead, away and up. The chicken's head is at the least of the third axis and its back at the most of the second. The tinamou lay the other way round in both.
UPRIGHT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
OVER = UPRIGHT @ np.diag([1.0, -1.0, -1.0])
# Each bird on the page: where its hip is, and its colour.
ROWS = {"chicken": ((-0.55, 9.3), SKIN), "carried": ((-0.55, 4.3), CARRIED), "tinamou": ((-0.55, 1.95), OTHER)}
SIZE = 0.024
# The one on its way is drawn in front of the others.
FRONT = -8.0
# How many degrees round the birds are drawn, and in the film as many to each side, and how many from above.
ROUND, ABOVE = 24.0, 6.0
BOX = (-6.0, 5.2, -0.6, 12.35)
LEFT = -5.75
FILM, SHEETS = (1080, 1248), (1440, 1664)
# The film: how many moments it has, the ones between which the skin goes over to the tinamou and the ones between which it goes back, how many are shown a second, and how often it is played.
TURN, SHAPED, BACK, RATE, TIMES = 192, (12, 78), (150, 186), 24, 2
EXACT = 4e-4
# The moments the saved scene is held against the arrays at: the still picture's, the first, two on the way, one at the far side, and the last.
MOMENTS = (0, 1, 33, 58, 110, TURN)
CREDIT = "Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · changed: joined, mirrored and carried from one bird to the other"
OWN = "The tinamou's other leg and wing mirror those scanned · in the film the poses on the way are made up · neither bird has its feathers · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--birds", type=Path, default=BIRDS, help="both birds, as tools/bones_tinamou.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.


def worn(held: Mapping[str, Any], maps: Any, full: float) -> Any:
    """The chicken's skin where its bones are taken, with its breast so much of the way filled."""
    points = np.c_[held["points"] + full * held["fill"], np.ones(len(held["points"]))]
    return np.einsum("nk,kij,nj->ni", held["shares"], maps[:, :3], points, optimize=True)


def stood(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Every surface in Blender's axes with its hip at nought: the shapes it takes one after another, and its faces.

    On its way the skin is turned over with the trunk it is on, so the hip and the turn between the two are taken out of it. Its breast is filled as it goes.
    """
    steps, trunk = held["steps"], [str(name) for name in held["names"]].index("trunk")
    hips = np.array([by[trunk][:3, :3] @ held["hip"] + by[trunk][:3, 3] for by in steps])
    last = len(steps) - 1
    shapes = []
    for n, by in enumerate(steps):
        over = UPRIGHT if n == 0 else OVER if n == last else tipped(steps[:, trunk], n)
        shapes.append((worn(held, by, n / last) - hips[n]) @ over.T)
    return {
        "chicken": (np.array([(held["points"] - held["hip"]) @ UPRIGHT.T]), held["faces"]),
        "carried": (np.array(shapes), held["faces"]),
        "tinamou": (np.array([(held["other.points"] - held["other.hip"]) @ OVER.T]), held["other.faces"]),
    }


def turned(by: Any) -> Any:
    """How a map turns what it stretches."""
    left, _, right = np.linalg.svd(by[:3, :3])
    return left @ right


def tipped(trunks: Any, n: int) -> Any:
    """The turn that stands the trunk up at one step: that of the first and the last, and between them one that leaves the trunk tipping evenly from how it stands in the one to how it stands in the other."""
    first, last = UPRIGHT @ turned(trunks[0]), OVER @ turned(trunks[-1])
    between = Matrix((last @ first.T).tolist()).to_quaternion()
    now = Matrix(np.eye(3).tolist()).to_quaternion().slerp(between, n / (len(trunks) - 1))
    return np.array(now.to_matrix()) @ first @ turned(trunks[n]).T


def smaller(held: Mapping[str, Any], share: float) -> float:
    """How much the chicken is drawn smaller, so that its trunk is as long as the tinamou's, and its skin on the way ever less."""
    return float(held["size.one"]) ** (1.0 - share)


def holder(held: Mapping[str, Any], name: str, moment: int) -> Any:
    """Where a bird is held on the page, and how it is turned."""
    share = {"chicken": 0.0, "tinamou": 1.0}.get(name, share_at(moment))
    first, last = (np.array(ROWS[one][0]) for one in (("chicken", "carried") if name == "carried" else (name, name)))
    x, z = (1.0 - share) * first + share * last
    out = np.eye(4)
    out[:3, :3] = SIZE * smaller(held, share) * coat.seen_from(round_at(moment), ABOVE)
    out[:3, 3] = [x, FRONT if name == "carried" else 0.0, z]
    return out


def share_at(moment: int) -> float:
    """How far the skin has gone from the chicken to the tinamou, easing in and out, there and back. Before the film, in the still picture, it is there."""
    if moment < 0:
        return 1.0

    def eased(first: int, last: int) -> float:
        over = min(1.0, max(0.0, (moment - first) / (last - first)))
        return over * over * (3.0 - 2.0 * over)

    return eased(*SHAPED) - eased(*BACK)


def round_at(moment: int) -> float:
    return ROUND * math.cos(math.tau * max(0, moment) / TURN)


def stage(held: Mapping[str, Any]) -> None:
    """The three birds, swaying together. The first frame is one before the film's, and is the still picture's."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Birds")
    for name, (shapes, faces) in stood(held).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(shapes[0].tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = ROWS[name][1]
        into.objects.link(thing)
        if len(shapes) > 1:
            for n, shape in enumerate(shapes):
                key = thing.shape_key_add(name=f"{n:02d}")
                key.data.foreach_set("co", shape.astype(np.float32).ravel())
                key.interpolation = "KEY_LINEAR"
            # One shape after another, and not each added to the first.
            mesh.shape_keys.use_relative = False
        thing.rotation_mode = "QUATERNION"
        for frame in range(TURN + 1):
            thing.location, thing.rotation_quaternion, thing.scale = Matrix(holder(held, name, frame - 1).tolist()).decompose()
            for path in ("location", "rotation_quaternion", "scale") if name == "carried" else ("location", "rotation_quaternion", "scale")[: 3 if frame == 0 else 2]:
                thing.keyframe_insert(path, frame=frame)
            if len(shapes) > 1:
                blocks = mesh.shape_keys.key_blocks
                mesh.shape_keys.eval_time = blocks[0].frame + share_at(frame - 1) * (blocks[-1].frame - blocks[0].frame)
                mesh.shape_keys.keyframe_insert("eval_time", frame=frame)
    scene.frame_start, scene.frame_end = 0, TURN
    bpy.context.view_layer.update()


def held_up(held: Mapping[str, Any], frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count = [], 0
    birds = stood(held)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, (shapes, faces) in birds.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            at = share_at(frame - 1) * (len(shapes) - 1)
            low = min(int(at), max(0, len(shapes) - 2))
            points = shapes[0] if len(shapes) == 1 else (1.0 - at + low) * shapes[low] + (at - low) * shapes[low + 1]
            page = holder(held, name, frame - 1)
            here = told(name)
            if here.shape != points.shape or len(bpy.data.objects[name].data.polygons) != len(faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            count += len(here)
            if np.abs(here - (points @ page[:3, :3].T + page[:3, 3])).max() > EXACT:
                faults.append(f"{name}: not in its place at {frame}")
    return faults, count


def saved(held: Mapping[str, Any], path: Path) -> int:
    """Stage it, save it, open it again and hold it against the arrays."""
    stage(held)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    faults, count = held_up(held, MOMENTS)
    if faults:
        raise SystemExit(f"bones tinamou view: {faults[0]}")
    return count


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse birds that are not the ones the table drawn beside them was written with."""
    if [len(held["points"]), len(held["other.points"])] != table["drawn"]["corners"]:
        raise SystemExit("bones tinamou view: the skins are not the ones the table was written with")


# The first page.


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words, which stay through the film."""
    lean, full = (table["ways"][way] for way in ("own", "full"))
    view.words("A chicken's skin, cut to a tinamou's bones", LEFT, 11.75, 0.47, into)
    view.words("Each of its bones was laid on the tinamou's same bone, and its breast filled as far as is usual in other birds.", LEFT, 11.4, 0.205, into, SOFT)
    for name, said, more in (
        ("chicken", "The chicken, as scanned", ("Drawn smaller, so that its trunk", "is as long as the tinamou's.")),
        ("carried", "On the tinamou's bones", (f"Half of the tinamou's skin is within {full['all']['off'][0]:.1f} mm", f"of it, and nine tenths within {full['all']['off'][1]:.1f} mm.")),
        ("tinamou", "The tinamou's own skin", (f"Its breast and belly are {full['underside']['off'][0]:.1f} mm off, not", f"{lean['underside']['off'][0]:.1f} as before. The front is still {full['front']['off'][0]:.1f}.")),
    ):
        z = ROWS[name][0][1] + (0.9 if name == "chicken" else 0.25)
        view.words(said, LEFT, z, 0.26, into)
        view.bar(f"key.{name}", LEFT, LEFT + 0.7, z - 0.13, z - 0.09, 2.0, ROWS[name][1], into)
        for n, line in enumerate(more):
            view.words(line, LEFT, z - 0.42 - 0.28 * n, 0.195, into)
    view.words(CREDIT, LEFT, 0.05, 0.135, into, SOFT)
    view.words(OWN, LEFT, -0.2, 0.135, into, SOFT)


def filmed(path: Path, shown: tuple[Any, ...]) -> Path:
    """One sway drawn once and played over and over."""
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    width, high = FILM
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *BOX, width, high)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = width, high
    view.only(*shown)
    for frame in range(1, TURN + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(TIMES - 1), "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The second page: the tinamou painted by how far its skin is from the one carried to it.

# The bands, each by the most it holds, in millimetres, more than nothing where the tinamou is the fuller, and its colour.
BANDS = ((-3.0, "#257de0"), (-1.0, "#9cc4f0"), (1.0, "#dcd8cd"), (3.0, "#f2b693"), (6.0, "#e8662a"), (math.inf, "#9c3a0e"))
SAID = ("more than 3 mm inside", "1 to 3 inside", "within 1 mm", "1 to 3 outside", "3 to 6 outside", "more than 6 mm outside")
# Each time the painted bird is on the page: how it is turned, where its hip is, and what is said of it.
SEEN = {"side": (coat.seen_from(0.0, 0.0), (-3.1, 6.75), "From its right side"), "below": (coat.seen_from(0.0, -90.0), (-3.1, 1.75), "From below")}
PAINTED, PAINT_BOX, PAINT_SHEET = 0.045, (-6.9, 4.9, -2.4, 8.9), (1440, 1380)


def banded(off: Any) -> Any:
    """Which band each face is in, by how far its corners are, by their mean."""
    return np.searchsorted([most for most, _ in BANDS[:-1]], off, side="right")


def painted(held: Mapping[str, Any], into: Any) -> None:
    """The tinamou twice over, each band of it a thing of its own."""
    points, faces = (held["other.points"] - held["other.hip"]) @ OVER.T, held["other.faces"]
    which = banded(held["other.off"][faces].mean(axis=1))
    for seen, (turn, (x, z), _) in SEEN.items():
        place = PAINTED * points @ turn.T + [x, 0.0, z]
        for band, (_, colour) in enumerate(BANDS):
            some = faces[which == band]
            if not len(some):
                continue
            used, own = np.unique(some, return_inverse=True)
            mesh = bpy.data.meshes.new(f"{seen}.{band}")
            mesh.from_pydata(place[used].tolist(), [], own.reshape(some.shape).tolist())
            thing = bpy.data.objects.new(f"{seen}.{band}", mesh)
            thing.color = paint(colour)
            into.objects.link(thing)


def explained(into: Any) -> None:
    left = PAINT_BOX[0] + 0.25
    view.words("Where the tinamou is not a chicken", left, 8.3, 0.42, into)
    view.words("The tinamou's own skin, painted by how far it is from the chicken's skin laid on its bones, breast filled", left, 7.95, 0.2, into, SOFT)
    for turn, (_, z), said in SEEN.values():
        del turn
        view.words(said, left, z + (0.45 if said.startswith("From its") else 1.35), 0.2, into)
    for n, ((_, colour), said) in enumerate(zip(BANDS, SAID, strict=True)):
        x = left + 1.92 * n
        view.bar("Key", x, x + 1.8, -1.42, -1.27, 2.0, paint(colour), into)
        view.words(said, x, -1.65, 0.145, into, QUIET)
    view.words(f"{CREDIT} · not reviewed by a specialist", left, -2.1, 0.118, into, QUIET)


# The third page: slices, and a row for each part of the body with a bar for each way.
PARTS = ("head", "neck", "back", "sides", "underside", "tail", "upper arm", "forearm", "hand", "thigh", "shank", "foot")
WAYS = {"size": (PLAIN, "One size"), "own": (LEAN, "Each bone's own size"), "full": (CARRIED, "That, breast filled")}
CUTS = {"hips": "through the hips", "ribs": "through the ribs", "shoulders": "through the shoulders"}
WIDE, MOST = 8.6, 6.0
ROW, THICK, SLICE = 0.62, 0.14, 0.0285


def across(value: float) -> float:
    return WIDE * value / MOST


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    return {
        f"bar.{way}.{part}": (0.0, across(table["ways"][way][part]["off"][0]), ROW * (len(PARTS) - n - 0.5) + 0.17 * (1 - m), colour)
        for n, part in enumerate(PARTS)
        for m, (way, (colour, _)) in enumerate(WAYS.items())
    }


def sliced(held: Mapping[str, Any], cut: str, name: str, at: tuple[float, float]) -> Any:
    """A slice through the tinamou the right way up, seen from behind, about the middle of its own skin there."""
    own = held[f"slice.{cut}.other"].reshape(-1, 2)
    hub = 0.5 * (own.min(axis=0) + own.max(axis=0))
    # Seen from behind, the scan's first axis runs to the bird's right, and its second is down.
    return (held[f"slice.{cut}.{name}"] - hub) * [1.0, -1.0] * SLICE + np.array(at)


# What is drawn of a slice, the last in front: its colour, how thick its line is, and how near it is.
LINES = {"bones": (INSIDE, 0.016, 5.0), "own": (LEAN, 0.025, 4.0), "full": (CARRIED, 0.03, 3.0), "other": (OTHER, 0.03, 2.0)}


def middle(n: int) -> tuple[float, float]:
    """Where a slice is on the page."""
    return -1.5 + 1.75 + 3.6 * n, ROW * len(PARTS) + 2.75


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, top = -1.5, ROW * len(PARTS)
    view.words("Filled, the breast comes nearer, and the back stays right", left, top + 4.85, 0.36, into)
    view.words("Slices through the tinamou's trunk, seen from behind: its own skin, and the chicken's skin carried to its bones, before and after its breast is filled", left, top + 4.52, 0.172, into, QUIET)
    for n, (cut, said) in enumerate(CUTS.items()):
        for name, (colour, thick, y) in LINES.items():
            drawn(f"slice.{cut}.{name}", sliced(held, cut, name, middle(n)), thick, y, colour, into)
        view.words(said, middle(n)[0], top + 1.22, 0.165, into, INK, "CENTER")
    for n, (colour, said) in enumerate([*WAYS.values(), (OTHER, "The tinamou's own skin"), (INSIDE, "Its bones")]):
        x = left + [0.0, 1.75, 4.45, 6.85, 9.4][n]
        view.bar("Key", x, x + 0.35, top + 0.83, top + 0.89, 2.0, colour, into)
        view.words(said, x + 0.45, top + 0.8, 0.165, into)
    view.words("How far the tinamou's skin is from the carried one, by the middle place, in millimetres", left, top + 0.32, 0.22, into)
    for value in range(7):
        view.bar("Rule", across(value) - 0.008, across(value) + 0.008, 0.0, top + 0.1, 6.0, coat.GRID, into)
        view.words(f"{value}", across(value), -0.27, 0.17, into, QUIET, "CENTER")
    for n, part in enumerate(PARTS):
        view.words(part, -0.15, ROW * (len(PARTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
        _, way, part = name.split(".")
        view.words(f"{table['ways'][way][part]['off'][0]:.1f}", x1 + 0.06, z - 0.055, 0.15, into, QUIET)
    view.words(f"The front third of the underside is still {table['ways']['full']['front']['off'][0]:.1f} mm too thin, from {table['ways']['own']['front']['off'][0]:.1f}. The foot of the neck beside it is too thin as well. The toes are left out.", left, -0.65, 0.16, into, QUIET)
    view.words("Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · one chicken and one tinamou · not reviewed by a specialist", left, -0.95, 0.115, into, QUIET)
    return (left - 0.2, 9.4, -1.15, top + 5.35)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its slices."""
    faults = []

    def coloured(thing: Any, colour: Any) -> bool:
        return max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) < 1e-4

    def corners(thing: Any) -> Any:
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    written = [(thing.location.x, thing.location.z, thing.data.body) for thing in bpy.data.objects if thing.type == "FONT"]
    for name, (x0, x1, z, colour) in bars(table).items():
        thing = bpy.data.objects.get(name)
        _, way, part = name.split(".")
        if not any(abs(x - x1 - 0.06) + abs(at - z + 0.055) < 1e-3 and said == f"{table['ways'][way][part]['off'][0]:.1f}" for x, at, said in written):
            faults.append(f"{name}: its number is not beside it")
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = corners(thing)
        if np.abs(at.min(axis=0) - [x0, z - 0.5 * THICK]).max() > 1e-3 or np.abs(at.max(axis=0) - [x1, z + 0.5 * THICK]).max() > 1e-3:
            faults.append(f"{name}: not at its place")
        if not coloured(thing, colour):
            faults.append(f"{name}: not in its colour")
        if not 0.0 <= x0 <= x1 <= WIDE:
            faults.append(f"{name}: off the chart")
    for n, cut in enumerate(CUTS):
        for name, (colour, _, _) in LINES.items():
            thing = bpy.data.objects.get(f"slice.{cut}.{name}")
            if thing is None or not coloured(thing, colour):
                faults.append(f"slice.{cut}.{name}: not there, or not in its colour")
                continue
            wanted = sliced(held, cut, name, middle(n)).reshape(-1, 2)
            at = corners(thing)
            if np.abs(at.min(axis=0) - wanted.min(axis=0)).max() > 0.03 or np.abs(at.max(axis=0) - wanted.max(axis=0)).max() > 0.03:
                faults.append(f"slice.{cut}.{name}: not at its place")
    return faults


def unpainted(held: Mapping[str, Any]) -> list[str]:
    """What of the open page is not painted as the arrays have it: every band must hold its own faces, in its own colour."""
    which, faults = banded(held["other.off"][held["other.faces"]].mean(axis=1)), []
    for seen in SEEN:
        for band, (_, colour) in enumerate(BANDS):
            many, thing = int((which == band).sum()), bpy.data.objects.get(f"{seen}.{band}")
            if (0 if thing is None else len(thing.data.polygons)) != many:
                faults.append(f"{seen}.{band}: not the faces of its band")
            elif thing is not None and max(abs(float(a) - float(b)) for a, b in zip(thing.color, paint(colour), strict=True)) > 1e-4:
                faults.append(f"{seen}.{band}: not in its colour")
    return faults


def fresh(made: Callable[[Any], Any]) -> tuple[Any, Any]:
    """A page by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Page")
    box = made(group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> dict[str, Any]:
    """Two made-up birds, each a box, the second lying on its back with its head the other way."""

    def box(wide: float, high: float, long: float) -> Any:
        return np.array([[x * wide, y * high, z * long] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])

    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    steps = []
    for share in np.linspace(0.0, 1.0, 5):
        angle = math.pi * share
        by = np.eye(4)
        by[:3, :3] = 0.7**share * np.array([[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)], [0.0, math.sin(angle), math.cos(angle)]])
        by[:3, 3] = share * np.array([5.0, 7.0, -900.0])
        steps.append([by, by])
    ring = np.array([[[-1.0, -1.0], [1.0, -1.0]], [[1.0, -1.0], [1.0, 1.0]], [[1.0, 1.0], [-1.0, 1.0]], [[-1.0, 1.0], [-1.0, -1.0]]])
    hip = np.array([0.0, 10.0, 20.0])
    last = np.array(steps[-1][0])
    held = {
        "points": box(40.0, 50.0, 120.0), "faces": faces, "names": np.array(["trunk", "head"]), "shares": np.full((8, 2), 0.5), "fill": np.array([[0.0, -6.0 * (n // 2 % 2 == 0), 0.0] for n in range(8)]), "steps": np.array(steps), "hip": hip, "size.one": np.array(0.7),
        "other.points": box(30.0, 36.0, 80.0) + [5.0, 7.0, -900.0], "other.faces": faces, "other.hip": last[:3, :3] @ hip + last[:3, 3], "other.off": np.array([-4.0, -4.0, -2.0, 0.0, 2.0, 2.0, 5.0, 9.0]),
    }  # fmt: skip
    return held | {f"slice.{cut}.{name}": ring * wide for cut in CUTS for name, wide in (("bones", 20.0), ("own", 40.0), ("full", 35.0), ("other", 30.0))}


def tested() -> dict[str, int]:
    """Spoil the saved scene, the painted bird and the chart one thing at a time, and fail if any of it is not noticed."""
    held = made()
    table = {"ways": {way: {part: {"off": [0.4 + 0.3 * n + 0.2 * m, 9.0]} for n, part in enumerate((*PARTS, "front"))} for m, way in enumerate(WAYS)}, "drawn": {"corners": [8, 8]}}
    noticed = 0

    def nudged(name: str) -> None:
        bpy.data.objects[name].data.vertices[3].co.x += 1.0

    def later(name: str, path: str) -> None:
        """Move the last key of one thing's movement."""
        thing = bpy.data.objects[name]
        owner = thing.data.shape_keys if path == "eval_time" else thing
        action = owner.animation_data.action
        curves = [one for layer in action.layers for strip in layer.strips for bag in strip.channelbags for one in bag.fcurves if one.data_path.endswith(path)]
        point = max(curves[0].keyframe_points, key=lambda one: one.co.x)
        point.co.y += 0.05 if path != "eval_time" else 5.0

    def reshaped(number: int) -> None:
        bpy.data.objects["carried"].data.shape_keys.key_blocks[number].data[2].co.z += 1.0

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def repainted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    # Both birds stand upright with their heads ahead: their backs, which are up in one scan and down in the other, are up.
    birds = stood(held)
    for name, back, head in (("chicken", 3, 2), ("carried", 3, 2), ("tinamou", 1, 1)):
        shape = birds[name][0][-1]
        if shape[back][2] <= shape[:, 2].mean() or shape[head][0] <= shape[:, 0].mean():
            raise SystemExit(f"bones tinamou view self-test: the {name} does not stand upright with its head ahead")
    # The made-up chicken is turned over evenly, made smaller evenly and filled evenly. With the turn and the hip's way taken out, only the size and the filling are left.
    first, *rest = birds["carried"][0]
    if np.abs(first - birds["chicken"][0][0]).max() > 1e-9 or any(np.abs(shape - 0.7 ** ((n + 1) / 4) * (first + (n + 1) / 4 * held["fill"] @ UPRIGHT.T)).max() > 1e-6 for n, shape in enumerate(rest)):
        raise SystemExit("bones tinamou view self-test: the skin does not stand as it should on its way")
    sizes = [float(np.linalg.norm(holder(held, name, moment)[:3, 0])) / SIZE for name, moment in (("chicken", 0), ("carried", 0), ("carried", -1), ("tinamou", 0))]
    if np.abs(np.array(sizes) - [0.7, 0.7, 1.0, 1.0]).max() > 1e-9:
        raise SystemExit("bones tinamou view self-test: the chicken is not drawn smaller by the one size")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        count = saved(held, path)
        spoils: list[Callable[[], None]] = [
            lambda: nudged("chicken"), lambda: nudged("tinamou"), lambda: reshaped(0), lambda: reshaped(1), lambda: reshaped(4), lambda: later("carried", "eval_time"), lambda: later("carried", "location"), lambda: later("carried", "scale"),
            lambda: later("chicken", "rotation_quaternion"), lambda: later("tinamou", "rotation_quaternion"), lambda: removed("tinamou"), lambda: removed("carried"),
        ]  # fmt: skip
        for n, spoil in enumerate(spoils):
            bpy.ops.wm.open_mainfile(filepath=str(path))
            spoil()
            if not held_up(held, MOMENTS)[0]:
                raise SystemExit(f"bones tinamou view self-test: spoil {n} of the scene was not noticed")
            noticed += 1
    if across(0.0) != 0.0 or abs(across(MOST) - WIDE) > 1e-9 or len({OTHER, *(colour for colour, _ in WAYS.values())}) != 4:
        raise SystemExit("bones tinamou view self-test: the chart's rule or its colours are wrong")
    if banded(np.array([-9.0, -2.0, 0.0, 2.0, 5.0, 50.0])).tolist() != [0, 1, 2, 3, 4, 5]:
        raise SystemExit("bones tinamou view self-test: a place is painted in another band's colour")
    # A place 10 mm above and 4 mm to the right of the middle of a tinamou that lies on its back in its scan.
    if np.abs(sliced({"slice.ribs.other": held["slice.ribs.other"] + [3.0, 2.0], "slice.ribs.one": np.array([[7.0, -8.0]])}, "ribs", "one", (1.0, 2.0)) - [1.0 + 4.0 * SLICE, 2.0 + 10.0 * SLICE]).max() > 1e-9:
        raise SystemExit("bones tinamou view self-test: a slice is not the right way up")
    fresh(lambda into: charted(table, held, into))
    if misdrawn(table, held):
        raise SystemExit(f"bones tinamou view self-test: a good chart was refused: {misdrawn(table, held)[0]}")
    for name in ("bar.full.underside", "bar.size.foot", "slice.hips.own", "slice.ribs.full", "slice.shoulders.other"):
        for spoil_ in (slid, repainted, removed):
            fresh(lambda into: charted(table, held, into))
            spoil_(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                raise SystemExit(f"bones tinamou view self-test: {spoil_.__name__} {name} was not noticed")
            noticed += 1
    fresh(lambda into: painted(held, into))
    if unpainted(held):
        raise SystemExit(f"bones tinamou view self-test: a well painted bird was refused: {unpainted(held)[0]}")
    for spoil_ in (repainted, removed):
        fresh(lambda into: painted(held, into))
        spoil_("below.2")
        if not unpainted(held):
            raise SystemExit(f"bones tinamou view self-test: {spoil_.__name__} a band was not noticed")
        noticed += 1
    far = json.loads(json.dumps(table))
    far["ways"]["full"]["foot"]["off"][0] = MOST + 0.1
    fresh(lambda into: charted(far, held, into))
    if not any("off the chart" in one for one in misdrawn(far, held)):
        raise SystemExit("bones tinamou view self-test: a bar past the edge was not noticed")
    noticed += 1
    for other in ([9, 8], [8, 9]):
        try:
            as_told({"drawn": {"corners": other}}, held)
        except SystemExit:
            noticed += 1
        else:
            raise SystemExit("bones tinamou view self-test: another bird's table was taken")
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.birds, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files if not name.startswith("bones.")}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, args.out / "tinamou.blend"), "pictures": []}

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    birds, letters = bpy.data.collections["Birds"], view.group("Words")
    lettered(table, letters)
    bpy.context.scene.frame_set(0)
    view.only(birds, letters)
    path, webp = published("tinamou")
    view.draw(path, view.side_camera("First", *BOX, *SHEETS), *SHEETS, webp)
    if args.film:
        said["film"] = str(filmed(args.out / "tinamou.mp4", (birds, letters)))

    def both(into: Any) -> None:
        painted(held, into)
        explained(into)

    group, _ = fresh(both)
    faults = unpainted(held)
    path, webp = published("where")
    view.only(group)
    view.draw(path, view.side_camera("Second", *PAINT_BOX, *PAINT_SHEET), *PAINT_SHEET, webp)
    group, box = fresh(lambda into: charted(table, held, into))
    faults += misdrawn(table, held)
    if faults:
        raise SystemExit(f"bones tinamou view: {faults[0]}")
    path, webp = published("slices")
    step.flat(group, box, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
