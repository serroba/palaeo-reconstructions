"""Draw a scanned alligator, its skin on a caiman's bones, and the caiman in its own skin: a scene, two pictures and, with --film, the one turning into the other.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_tailor_view.py -- --publish docs/bones/v40 --film

It reads what `tools/bones_tailor.py` wrote, and nothing is worked out here.
The three stand by their hips at one scale and sway together. The one in the
middle is the alligator's own surface with a second shape, the one the
caiman's bones give it. The scene is saved, opened again, and every corner is
held against the arrays.

The second picture is three slices through the body, and how much room each
part takes.

`--self-test` stages made-up boxes, spoils the saved scene and the chart and
looks whether it is noticed, with no scan. The film needs ffmpeg.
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
from bones_view import BONE, INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v40" / "tailor.json"
OUT = ROOT / "build" / "bones" / "v40"
TAILOR = OUT / "tailor.npz"
SKIN, CARRIED, CAIMAN, PLAIN = paint("#7d8a78"), paint("#257de0"), paint("#e8662a"), paint("#8a8578")
# From the alligator's scan, whose third axis is ahead and second up, to Blender's, seen from the right: ahead, away and up. The caiman lies on its back in its scan.
UPRIGHT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
OVER = UPRIGHT @ np.diag([-1.0, -1.0, 1.0])
# The vertebra the three are stood by, which is over the hip.
HIP = 26.0
# Each animal on the page: how high its hip is and its colour.
ROWS = {"alligator": (9.25, SKIN), "carried": (5.95, CARRIED), "caiman": (2.3, CAIMAN)}
SIZE, ACROSS = 0.01, 0.2
# How many degrees round the animals are drawn, and in the film as many to each side, and how many from above.
ROUND, ABOVE = 28.0, 24.0
BOX = (-6.0, 5.2, -0.6, 12.35)
LEFT = -5.75
FILM, SHEETS = (1080, 1248), (1440, 1664)
# The film: how many moments it has, the ones between which the alligator takes the caiman's shape and the ones between which it goes back, how many are shown a second, and how often it is played.
TURN, SHAPED, BACK, RATE, TIMES = 192, (12, 60), (140, 184), 24, 2
EXACT = 2e-4
# The moments the saved scene is held against the arrays at: the still picture's, the first, one on the way, one at the far side, and the last.
MOMENTS = (0, 1, 37, 97, TURN)
CREDIT = "Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · changed: joined, mirrored and carried from one animal to the other"
OWN = "The caiman's head is a smooth wrap in the scan, and it has no hands there · its right legs mirror its left · colours chosen · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--tailor", type=Path, default=TAILOR, help="both animals, as tools/bones_tailor.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.


def stood(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any, Any]]:
    """Every surface in Blender's axes with its hip at nought: its corners, its faces, and the second shape if it has one."""

    def by(points: Any, line: str, turn: Any) -> Any:
        hip = held[line][int(np.abs(held["number"] - HIP).argmin())]
        return (points - hip) @ turn.T

    first, second = by(held["points"], "line", UPRIGHT), by(held["own"], "other.line", OVER)
    return {
        "alligator": (first, held["faces"], None),
        "carried": (first, held["faces"], second),
        "caiman": (by(held["other.points"], "other.line", OVER), held["other.faces"], None),
        "bones": (by(held["bones.points"], "other.line", OVER), held["bones.faces"], None),
    }


def holder(row: str, round_: float) -> Any:
    """Where an animal is held on the page when it is turned so far round."""
    out = np.eye(4)
    out[:3, :3] = SIZE * coat.seen_from(round_, ABOVE)
    out[:3, 3] = [ACROSS, 0.0, ROWS[row][0]]
    return out


def shape_at(moment: int) -> float:
    """How far the alligator has gone towards the caiman's shape, easing in and out, there and back."""

    def eased(first: int, last: int) -> float:
        over = min(1.0, max(0.0, (moment - first) / (last - first)))
        return over * over * (3.0 - 2.0 * over)

    return eased(*SHAPED) - eased(*BACK)


def round_at(moment: int) -> float:
    return ROUND * math.cos(math.tau * moment / TURN)


def stage(held: Mapping[str, Any]) -> None:
    """The three animals, swaying together. The first moment is one before the film's, and is the still picture's."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Animals")
    for name, (points, faces, second) in stood(held).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [name != "bones"] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = BONE if name == "bones" else ROWS[name][1]
        into.objects.link(thing)
        # The bones are kept in the scene, inside the caiman, and are not drawn.
        thing.hide_render = name == "bones"
        if second is not None:
            thing.shape_key_add(name="own")
            key = thing.shape_key_add(name="caiman")
            key.data.foreach_set("co", second.astype(np.float32).ravel())
        thing.rotation_mode = "QUATERNION"
        row = "caiman" if name == "bones" else name
        for frame in range(TURN + 1):
            place, turn, size = Matrix(holder(row, round_at(max(0, frame - 1))).tolist()).decompose()
            thing.location, thing.rotation_quaternion, thing.scale = place, turn, size
            thing.keyframe_insert("rotation_quaternion", frame=frame)
            if second is not None:
                key.value = 1.0 if frame == 0 else shape_at(frame - 1)
                key.keyframe_insert("value", frame=frame)
    scene.frame_start, scene.frame_end = 0, TURN
    bpy.context.view_layer.update()


def told(name: str) -> Any:
    """Where Blender puts the corners of one thing at this moment."""
    thing = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = np.empty(3 * len(thing.data.vertices), dtype=np.float32)
    thing.data.vertices.foreach_get("co", points)
    at = np.array(thing.matrix_world)
    return points.reshape(-1, 3) @ at[:3, :3].T + at[:3, 3]


def held_up(held: Mapping[str, Any], frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count = [], 0
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        moment = max(0, frame - 1)
        for name, (points, faces, second) in stood(held).items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            if second is not None:
                gone = 1.0 if frame == 0 else shape_at(moment)
                points = (1.0 - gone) * points + gone * second
            page = holder("caiman" if name == "bones" else name, round_at(moment))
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
        raise SystemExit(f"bones tailor view: {faults[0]}")
    return count


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse animals that are not the ones the table drawn beside them was written with."""
    if (len(held["points"]), len(held["other.points"])) != (table["drawn"]["alligator"], table["drawn"]["caiman"]):
        raise SystemExit("bones tailor view: the skins are not the ones the table was written with")


# The page.


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words, which stay through the film."""
    own, plain = table["ways"]["own"], table["ways"]["size"]
    view.words("An alligator's skin, cut to a caiman's bones", LEFT, 11.75, 0.47, into)
    view.words("Each of its bones was laid on the caiman's same bone, and the skin followed. The caiman's skin was not used.", LEFT, 11.4, 0.205, into, SOFT)
    for name, said, more in (
        ("alligator", "The alligator, as scanned", ""),
        ("carried", "Its skin on the caiman's bones", f"The trunk takes {100 * own['trunk']['room']:.0f}% of the caiman's own room, where one size for the whole animal gives {100 * plain['trunk']['room']:.0f}%."),
        ("caiman", "The caiman in its own skin", f"It is leaner than its bones tell: the skin above is {100 * own['neck']['room'] - 100:.0f}% too full at the neck and {100 * own['tail']['room'] - 100:.0f}% at the tail."),
    ):
        z = ROWS[name][0]
        view.words(said, LEFT, z + 1.62, 0.26, into)
        view.bar(f"key.{name}", LEFT, LEFT + 0.7, z + 1.5, z + 1.54, 2.0, ROWS[name][1], into)
        if more:
            view.words(more, LEFT, z - 1.4, 0.205, into)
    view.words("All three at one scale, stood by the hip.", LEFT, 0.45, 0.205, into)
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
    bpy.data.objects["bones"].hide_render = True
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


# The second picture: slices, and a row for each part of the body with a bar for each way.
PARTS = ("neck", "trunk", "tail", "upper arm", "forearm", "thigh", "shank", "foot")
WAYS = {"size": (PLAIN, "One size for the whole animal"), "own": (CARRIED, "Each bone's own length, width and depth")}
CUTS = {6: ("the neck", 0.032), 18: ("the ribs", 0.022), 36: ("the tail", 0.032)}
WIDE, MOST = 8.6, 2.5
ROW, THICK = 0.56, 0.17


def across(value: float) -> float:
    return WIDE * value / MOST


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it begins and ends, how high it is, and its colour."""
    return {
        f"bar.{way}.{part}": (0.0, across(table["ways"][way][part]["room"]), ROW * (len(PARTS) - n - 0.5) + 0.2 * (0.5 - m), colour)
        for n, part in enumerate(PARTS)
        for m, (way, (colour, _)) in enumerate(WAYS.items())
    }


def drawn(name: str, ends: Any, thick: float, y: float, colour: Any, into: Any) -> None:
    """An outline told by the two ends of each of its lines."""
    way = ends[:, 1] - ends[:, 0]
    long = np.linalg.norm(way, axis=1)
    ends, way = ends[long > 1e-9], way[long > 1e-9] / long[long > 1e-9, None]
    side = 0.5 * thick * np.column_stack([-way[:, 1], way[:, 0]])
    ahead = 0.3 * thick * way
    corners = np.stack([ends[:, 0] - ahead + side, ends[:, 1] + ahead + side, ends[:, 1] + ahead - side, ends[:, 0] - ahead - side], axis=1).reshape(-1, 2)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, z) for x, z in corners.tolist()], [], np.arange(len(corners)).reshape(-1, 4).tolist())
    thing = bpy.data.objects.new(name, mesh)
    thing.color = colour
    into.objects.link(thing)


def sliced(held: Mapping[str, Any], number: int, name: str, at: tuple[float, float], size: float) -> Any:
    """A slice through the caiman the right way up, seen from behind, about the middle of its backbone there."""
    hub = held["other.line"][int(np.abs(held["number"] - number).argmin()), :2]
    # Turned over and seen from behind, the caiman's first axis runs to the right and its second is down.
    return (held[f"slice.{number}.{name}"] - hub) * [1.0, -1.0] * size + np.array(at)


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top = -1.5, ROW * len(PARTS)
    view.words("Bones tell the shape, not how lean an animal is", left, top + 5.05, 0.38, into)
    view.words("Slices through the caiman's own skin and the alligator's skin carried to its bones", left, top + 4.72, 0.175, into, QUIET)
    for n, (number, (where, size)) in enumerate(CUTS.items()):
        x = left + 1.75 + 3.45 * n
        for name, (colour, y) in {"size": (PLAIN, 4.0), "own": (CARRIED, 3.0), "other": (CAIMAN, 2.0)}.items():
            drawn(f"slice.{number}.{name}", sliced(held, number, name, (x, top + 3.1), size), 0.028, y, colour, into)
        view.words(f"{where[0].upper()}{where[1:]}, at vertebra {number}{' (drawn smaller)' if size < 0.03 else ''}", x, top + 1.22, 0.165, into, INK, "CENTER")
    for n, (colour, said) in enumerate([*WAYS.values(), (CAIMAN, "The caiman's own skin")]):
        x = left + [0.0, 3.35, 7.75][n]
        view.bar("Key", x, x + 0.35, top + 0.83, top + 0.89, 2.0, colour, into)
        view.words(said, x + 0.45, top + 0.8, 0.165, into)
    view.words("How much room the carried skin takes, against the caiman's own", left, top + 0.32, 0.22, into)
    for value in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        view.bar("Rule", across(value) - 0.008, across(value) + 0.008, 0.0, top + 0.1, 6.0, CAIMAN if value == 1.0 else coat.GRID, into)
        view.words(f"{100 * value:.0f}%", across(value), -0.27, 0.17, into, QUIET, "CENTER")
    for n, part in enumerate(PARTS):
        view.words(part, -0.15, ROW * (len(PARTS) - n - 0.5) - 0.06, 0.2, into, INK, "RIGHT")
    for name, (x0, x1, z, colour) in bars(table).items():
        view.bar(name, x0, x1, z - 0.5 * THICK, z + 0.5 * THICK, 2.0, colour, into)
        _, way, part = name.split(".")
        view.words(f"{100 * table['ways'][way][part]['room']:.0f}", x1 + 0.06, z - 0.055, 0.15, into, QUIET)
    view.words("The head, the hands and the toes are left out. The caiman lay on its back in the scan, which may have flattened its ribs.", left, -0.65, 0.16, into, QUIET)
    view.words("Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0", left, -0.95, 0.115, into, QUIET)
    view.words("Of seven crocodilians the same authors scanned, this caiman is the leanest for its bones at the neck, forearm and foot · not reviewed by a specialist", left, -1.13, 0.115, into, QUIET)
    return (left - 0.2, 9.0, -1.35, top + 5.6)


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
        if not any(abs(x - x1 - 0.06) + abs(at - z + 0.055) < 1e-3 and said == f"{100 * table['ways'][way][part]['room']:.0f}" for x, at, said in written):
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
    for n, (number, (_, size)) in enumerate(CUTS.items()):
        for name, colour in {"size": PLAIN, "own": CARRIED, "other": CAIMAN}.items():
            thing = bpy.data.objects.get(f"slice.{number}.{name}")
            if thing is None or not coloured(thing, colour):
                faults.append(f"slice.{number}.{name}: not there, or not in its colour")
                continue
            wanted = sliced(held, number, name, (1.75 - 1.5 + 3.45 * n, ROW * len(PARTS) + 3.1), size).reshape(-1, 2)
            at = corners(thing)
            if np.abs(at.min(axis=0) - wanted.min(axis=0)).max() > 0.03 or np.abs(at.max(axis=0) - wanted.max(axis=0)).max() > 0.03:
                faults.append(f"slice.{number}.{name}: not at its place")
    return faults


def fresh(table: Mapping[str, Any], held: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, held, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> dict[str, Any]:
    """Two made-up animals, each a box, the second lying on its back, with a backbone of 56."""

    def box(wide: float, high: float, long: float, at: float) -> Any:
        return np.array([[x * wide, y * high, at + z * long] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])

    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    number = np.arange(1.0, 57.0)
    ring = np.array([[[-1.0, -1.0], [1.0, -1.0]], [[1.0, -1.0], [1.0, 1.0]], [[1.0, 1.0], [-1.0, 1.0]], [[-1.0, 1.0], [-1.0, -1.0]]])
    held = {"points": box(60.0, 40.0, 400.0, 0.0), "faces": faces, "own": box(50.0, 30.0, 300.0, -500.0) + [5.0, 7.0, 0.0], "other.points": box(45.0, 28.0, 300.0, -500.0), "other.faces": faces, "bones.points": box(4.0, 4.0, 290.0, -500.0), "bones.faces": faces, "number": number}
    held |= {"line": np.column_stack([0.0 * number, 0.0 * number, 400.0 - 14.0 * number]), "other.line": np.column_stack([0.0 * number + 2.0, 0.0 * number - 3.0, -200.0 - 11.0 * number])}
    return held | {f"slice.{number}.{name}": ring * wide for number in CUTS for name, wide in (("size", 40.0), ("own", 35.0), ("other", 30.0))}


def tested() -> dict[str, int]:
    """Spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    held = made()
    table = {"ways": {way: {part: {"room": 0.6 + 0.1 * n + 0.3 * m} for n, part in enumerate(PARTS)} for m, way in enumerate(WAYS)}, "drawn": {"alligator": 8, "caiman": 8}}
    noticed = 0

    def nudged(name: str) -> None:
        bpy.data.objects[name].data.vertices[3].co.x += 1.0

    def later(name: str, path: str) -> None:
        """Move the last key of one thing's movement."""
        thing = bpy.data.objects[name]
        owner = thing.data.shape_keys if path == "value" else thing
        action = owner.animation_data.action
        curves = [one for layer in action.layers for strip in layer.strips for bag in strip.channelbags for one in bag.fcurves if one.data_path.endswith(path)]
        point = max(curves[0].keyframe_points, key=lambda one: one.co.x)
        point.co.y += 0.05

    def reshaped() -> None:
        bpy.data.objects["carried"].data.shape_keys.key_blocks["caiman"].data[2].co.z += 1.0

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        count = saved(held, path)
        spoils: list[Callable[[], None]] = [
            lambda: nudged("alligator"), lambda: nudged("caiman"), lambda: nudged("bones"), reshaped, lambda: later("carried", "value"),
            lambda: later("alligator", "rotation_quaternion"), lambda: later("caiman", "rotation_quaternion"), lambda: slid("carried"), lambda: slid("bones"), lambda: removed("caiman"), lambda: removed("bones"),
        ]  # fmt: skip
        for spoil in spoils:
            bpy.ops.wm.open_mainfile(filepath=str(path))
            spoil()
            if not held_up(held, MOMENTS)[0]:
                raise SystemExit(f"bones tailor view self-test: spoil {spoils.index(spoil)} of the scene was not noticed")
            noticed += 1
    if across(0.0) != 0.0 or abs(across(MOST) - WIDE) > 1e-9 or len({CAIMAN, *(colour for colour, _ in WAYS.values())}) != 3:
        raise SystemExit("bones tailor view self-test: the chart's rule or its colours are wrong")
    # A place 10 mm above and 4 mm to one side of the middle of a caiman's backbone, which lies on its back in its scan.
    hub = held["other.line"][5, :2]
    if np.abs(sliced({**held, "slice.6.one": np.array([hub + [4.0, -10.0]])}, 6, "one", (1.0, 2.0), 0.1) - [1.4, 3.0]).max() > 1e-9:
        raise SystemExit("bones tailor view self-test: a slice is not the right way up")
    fresh(table, held)
    if misdrawn(table, held):
        raise SystemExit(f"bones tailor view self-test: a good chart was refused: {misdrawn(table, held)[0]}")
    for name in ("bar.own.trunk", "bar.size.foot", "slice.6.own", "slice.36.other"):
        for spoil_ in (slid, painted, removed):
            fresh(table, held)
            spoil_(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                raise SystemExit(f"bones tailor view self-test: {spoil_.__name__} {name} was not noticed")
            noticed += 1
    far = json.loads(json.dumps(table))
    far["ways"]["own"]["foot"]["room"] = MOST + 0.1
    fresh(far, held)
    if not any("off the chart" in one for one in misdrawn(far, held)):
        raise SystemExit("bones tailor view self-test: a bar past the edge was not noticed")
    noticed += 1
    for other in ({"alligator": 9, "caiman": 8}, {"alligator": 8, "caiman": 9}):
        try:
            as_told({"drawn": other}, held)
        except SystemExit:
            noticed += 1
        else:
            raise SystemExit("bones tailor view self-test: another animal's table was taken")
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.tailor, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(held, args.out / "tailor.blend"), "pictures": []}
    animals, letters = bpy.data.collections["Animals"], view.group("Words")
    lettered(table, letters)
    bpy.context.scene.frame_set(0)
    view.only(animals, letters)
    bpy.data.objects["bones"].hide_render = True
    view.draw(views / "tailor.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "tailor.webp" if args.publish else None)
    said["pictures"].append(str(views / "tailor.png"))
    if args.film:
        said["film"] = str(filmed(args.out / "tailored.mp4", (animals, letters)))
    group, box = fresh(table, held)
    faults = misdrawn(table, held)
    if faults:
        raise SystemExit(f"bones tailor view: {faults[0]}")
    step.flat(group, box, views / "slices.png", args.publish / "slices.webp" if args.publish else None)
    said["pictures"].append(str(views / "slices.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
