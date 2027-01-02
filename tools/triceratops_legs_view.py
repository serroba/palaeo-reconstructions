"""Draw the Triceratops with its new lower legs beside V1, at the same angles.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/triceratops_legs_view.py -- --publish docs/triceratops/v2 --film

It needs the parts and the joined skins of both versions, and V2's table. The first
picture shows both animals from three sides. The second shows one hind leg and one
front leg of each, close to. The third shows how the alligator's leg was cut, and how
deep the two versions' calves are beside a fossil's. The film shows both animals
turning round together, and then their legs. The scene is saved as a `.blend`, opened
again and held against the arrays before anything is drawn from it. `--self-test` does
the same to made-up boxes, and then spoils the scene and the chart to see that it is
noticed.

All lengths are in centimetres.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_view as view
import bpy
import numpy as np
import triceratops_view as first
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_tailor_view import told
from bones_view import INK, SOFT
from mathutils import Matrix
from triceratops_view import DARK, EXACT, TONE, UPRIGHT

ROOT = first.ROOT
TABLES = {name: ROOT / "docs" / "triceratops" / name / "triceratops.json" for name in ("v1", "v2")}
BUILD = ROOT / "build" / "triceratops"
VERSIONS = {"v1": "V1, as it was", "v2": "V2, with new lower legs"}

# Which parts a leg is cut from the joined skin by, and how high above the ground it is cut.
LEGS = {"hind": (("thigh", "knee", "shank", "ankle", "foot", "toe"), 95.0), "fore": (("upper arm", "elbow", "forearm", "wrist", "hand", "finger"), 74.0)}
# The film: the last moment of the whole animals, the last of all, how many a second, the page and the picture.
WHOLE, LAST, RATE = 150, 300, 24
BOX, FILM = (-5.0, 5.0, 0.0, 11.1), (1080, 1200)
# How far from above the whole animals are seen. The legs are seen level, as they are open at the top.
ABOVE = 6.0
# A centimetre on the film's page, and where each thing stands on it.
WIDE, NEAR = 0.0134, 0.04
ROWS = {"v1": 5.6, "v2": 1.05}
PLACES = {("v1", "hind"): (-2.3, 4.95), ("v2", "hind"): (2.3, 4.95), ("v1", "fore"): (-2.3, 1.05), ("v2", "fore"): (2.3, 1.05)}
MOMENTS = (1, 40, 110, WHOLE, WHOLE + 1, 220, LAST)
CREDIT = "Outlines: Dempsey and others, CC BY 4.0 · skull: Smithsonian Institution, CC0 · flesh: an alligator, Macaulay and others 2023, CC BY 4.0 · changed"
OWN = "A draft, in one chosen pose · its hide has no scales yet · not reviewed by a specialist"

GREY, BLUE, ORANGE, RULE = paint("#8a8578"), paint("#257de0"), paint("#e8662a"), paint("#b9bcc2")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--build", type=Path, default=BUILD, help="the folder with the parts and skins of v1 and v2")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# What is drawn.


def cut(held: Mapping[str, Any], leg: str) -> tuple[Any, Any]:
    """The right one of a pair of legs by itself, cut from the joined skin, with the middle of its foot at nought and its soles on the ground."""
    parts, high = LEGS[leg]
    points, faces = held["skin.points"], held["skin.faces"]
    ground = first.soles(held)
    named = np.array([str(name).startswith("right.") and first.bare(str(name)).startswith(parts) for name in held["skin.names"]])
    keep = named[held["skin.of"]][faces].all(axis=1) & (points[faces][:, :, 1] < ground + high).any(axis=1)
    used, where = np.unique(faces[keep], return_inverse=True)
    # What reaches over the cut is drawn down to it, so that the edge is even.
    own = np.minimum(points[used], [np.inf, ground + high, np.inf])
    sole = own[own[:, 1] < ground + 12.0]
    return own - [np.ptp(sole[:, 0]) / 2 + sole[:, 0].min(), ground, np.ptp(sole[:, 2]) / 2 + sole[:, 2].min()], where.reshape(faces[keep].shape)


def things(both: Mapping[str, Mapping[str, Any]]) -> dict[str, tuple[Any, Any, Any]]:
    """Everything in the scene: its corners, its faces and its colour."""
    out: dict[str, tuple[Any, Any, Any]] = {}
    for version, held in both.items():
        under = np.array([first.HUB, first.soles(held), 0.0])
        out[f"whole.{version}"] = held["skin.points"] - under, held["skin.faces"], TONE
        points, faces = first.eyes()
        out[f"eyes.{version}"] = points - under, faces, DARK
        out |= {f"{leg}.{version}": (*cut(held, leg), TONE) for leg in LEGS}
    return out


def shown(name: str, moment: int) -> bool:
    """Whether a thing is drawn at a moment."""
    return (moment <= WHOLE) == name.startswith(("whole.", "eyes."))


def turned(moment: float) -> float:
    """How many degrees round everything is: once while the animals are whole, and once while only their legs are drawn."""
    start, end = (1, WHOLE) if moment <= WHOLE else (WHOLE + 1, LAST)
    return 360.0 * (moment - start) / (end - start)


def place(name: str, moment: float) -> Any:
    """The map a thing is held by: how large it is drawn, how far it is turned and where it stands. It is the same for both versions but for where it stands."""
    what, version = name.split(".")
    size, (x, z) = (WIDE, (0.0, ROWS[version])) if what in ("whole", "eyes") else (NEAR, PLACES[version, what])
    out = np.eye(4)
    out[:3, :3] = size * coat.seen_from(turned(moment), ABOVE if size == WIDE else 0.0) @ UPRIGHT
    out[:3, 3] = x, 0.0, z
    return out


def stage(both: Mapping[str, Mapping[str, Any]]) -> None:
    """Every thing, held by its map at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Animals")
    for name, (points, faces, colour) in things(both).items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)
        thing.rotation_mode = "QUATERNION"
        for moment in range(1, LAST + 1):
            if shown(name, moment):
                thing.location, thing.rotation_quaternion, thing.scale = Matrix(place(name, moment).tolist()).decompose()
                for path in ("location", "rotation_quaternion", "scale"):
                    thing.keyframe_insert(path, frame=moment)
            if moment == 1 or shown(name, moment) != shown(name, moment - 1):
                thing.hide_render = not shown(name, moment)
                thing.keyframe_insert("hide_render", frame=moment)
    scene.frame_start, scene.frame_end = 1, LAST
    bpy.context.view_layer.update()


def held_up(both: Mapping[str, Mapping[str, Any]], frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count = [], 0
    every = things(both)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, (points, faces, colour) in every.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            thing = bpy.data.objects[name]
            if thing.hide_render == shown(name, frame):
                faults.append(f"{name}: {'hidden' if thing.hide_render else 'drawn'} at {frame}")
            if np.abs(np.array(thing.color) - colour).max() > 1e-4:
                faults.append(f"{name}: not in its colour")
            here = told(name)
            if here.shape != points.shape or len(thing.data.polygons) != len(faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            if shown(name, frame):
                count += len(here)
                by = place(name, frame)
                if np.abs(here - (points @ by[:3, :3].T + by[:3, 3])).max() > EXACT:
                    faults.append(f"{name}: not in its place at {frame}")
    return faults, count


def saved(both: Mapping[str, Mapping[str, Any]], path: Path) -> int:
    """Stage it, save it, open it again and hold it against the arrays."""
    stage(both)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    faults, count = held_up(both, MOMENTS)
    if faults:
        raise SystemExit(f"triceratops legs view: {faults[0]}")
    return count


# The film.


def captions(into: Any) -> None:
    """The words of the film, each while it is so."""
    left, top = BOX[0] + 0.3, BOX[3]
    view.words("Triceratops: new lower legs", left, top - 0.62, 0.46, into)
    first.lasting(view.words("The two drafts turn together. Only the lower legs differ", left, top - 1.02, 0.25, into, SOFT), 1, WHOLE)
    first.lasting(view.words("The right legs by themselves: hind leg above, front leg below", left, top - 1.02, 0.25, into, SOFT), WHOLE + 1, LAST)
    for version, said in VERSIONS.items():
        first.lasting(view.words(said, left, ROWS[version] + 3.75, 0.27, into), 1, WHOLE)
        first.lasting(view.words(said, PLACES[version, "hind"][0], top - 1.5, 0.27, into, INK, "CENTER"), WHOLE + 1, LAST)
    view.words(OWN, left, 0.36, 0.165, into, SOFT)
    view.words(CREDIT, left, 0.13, 0.105, into, SOFT)


def filmed(path: Path, drawn: tuple[Any, ...]) -> Path:
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *BOX, *FILM)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM
    view.only(*drawn)
    for frame in range(1, LAST + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-frames:v", str(LAST), "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The pictures.

SHEET = (1440, 1440)
ANIMALS, CLOSE = (-6.6, 6.6, -0.9, 12.3), (-6.6, 6.6, -0.9, 12.3)
COLUMNS = {"v1": -3.25, "v2": 3.25}
ANGLES = (("From the side", 0.0, 0.0), ("From nearly ahead", 52.0, 8.0), ("From nearly behind", -40.0, 8.0))


def headed(title: str, under: str, into: Any) -> None:
    left = ANIMALS[0] + 0.3
    view.words(title, left, 11.5, 0.46, into)
    view.words(under, left, 11.1, 0.22, into, SOFT)
    for version, said in VERSIONS.items():
        view.words(said, COLUMNS[version], 10.45, 0.27, into, INK, "CENTER")
    view.words(OWN, left, -0.35, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.65, 0.12, into, SOFT)


def animals(both: Mapping[str, Mapping[str, Any]], into: Any) -> None:
    """Both versions from three sides."""
    headed("Triceratops: new lower legs", "Both drafts at the same angles and the same size. Only the lower legs differ", into)
    every = things(both)
    for n, (said, round_, over) in enumerate(ANGLES):
        z = 7.35 - 3.45 * n
        view.words(said, ANIMALS[0] + 0.3, z + 2.55, 0.18, into, QUIET)
        for version, x in COLUMNS.items():
            for what in ("whole", "eyes"):
                points, faces, colour = every[f"{what}.{version}"]
                first.laid(f"{what}.{version}.{n}", points, faces, coat.seen_from(round_, over), (x, z), np.zeros(3), 0.0088, colour, into)


def legs(both: Mapping[str, Mapping[str, Any]], into: Any) -> None:
    """A hind leg and a front leg of both versions, from the side and from ahead."""
    headed("The right legs by themselves", "Cut from the joined skins, all at one size. Hind leg above, front leg below", into)
    every = things(both)
    for z, leg in ((6.15, "hind"), (1.2, "fore")):
        for version, x in COLUMNS.items():
            for off, round_, said in ((-1.4, 0.0, "from the side"), (1.55, 90.0, "from ahead")):
                points, faces, colour = every[f"{leg}.{version}"]
                first.laid(f"{leg}.{version}.{said}", points, faces, coat.seen_from(round_, 0.0), (x + off, z), np.zeros(3), 0.036, colour, into)
                view.words(said, x + off, z - 0.3, 0.17, into, QUIET, "CENTER")


# The chart.

HIGH, THICK = 5.0, 0.055
# Where each half of the chart begins, how wide it is, the most it shows, and how far apart its rules are.
HALVES = {"why": (0.0, 4.2, 6.0, 2.0), "how": (6.0, 4.9, 60.0, 20.0)}


def stroke(points: Any, thick: float = THICK) -> tuple[Any, Any]:
    """A line through points of the page, as one flat strip for each piece of it."""
    points = np.asarray(points, dtype=float)
    way = np.diff(points, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side, on = 0.5 * thick * way[:, ::-1] * [-1.0, 1.0], 0.3 * thick * way
    corners = np.stack([points[:-1] - on - side, points[1:] + on - side, points[1:] + on + side, points[:-1] - on + side], axis=1).reshape(-1, 2)
    return np.column_stack([corners[:, 0], np.zeros(len(corners)), corners[:, 1]]), np.arange(len(corners)).reshape(-1, 4)


def lines(table: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Every line of the chart: the places on the page it goes through, and its colour. Up is towards the knee."""
    leg, one = table["legs"]["alligator"], table["fossil"]["shank"]
    (left, wide, most, _), (left_, wide_, most_, _) = HALVES["why"], HALVES["how"]
    down = HIGH * (1.0 - (np.arange(len(leg["cut"])) + 0.5) / len(leg["cut"]))
    up = HIGH * (np.arange(len(one["every"][0])) + 0.5) / len(one["every"][0])
    return {
        "line.cut": (np.column_stack([left + wide * np.array(leg["cut"]) / most, down]), GREY),
        "line.whole": (np.column_stack([left + wide * np.array(leg["whole"]) / most, down]), BLUE),
        "line.v1": (np.column_stack([left_ + wide_ * np.array(one["every"][0]) / most_, up]), GREY),
        "line.v2": (np.column_stack([left_ + wide_ * np.array(one["every"][1]) / most_, up]), BLUE),
        "line.fossil": (np.column_stack([left_ + wide_ * np.array(one["long"]) / most_, HIGH * np.array(one["up"])]), ORANGE),
    }


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left = -1.0
    view.words("The low bulge came from how the alligator's leg was cut", left, HIGH + 2.0, 0.36, into)
    heads = {
        "why": ("The alligator's lower hind leg", "times as much room as its bones' outline", ((GREY, "cut at the folded knee, used in V1"), (BLUE, "whole, with the knee open, used in V2"))),
        "how": ("The Triceratops' calf, front to back", "centimetres, before the parts are joined", ((GREY, "V1"), (BLUE, "V2"), (ORANGE, "as the fossil's would be, if as long"))),
    }
    for half, (start, wide, most, apart) in HALVES.items():
        title, unit, keys = heads[half]
        view.words(title, start, HIGH + 1.45, 0.235, into)
        x = start
        for n, (colour, said) in enumerate(keys):
            z = HIGH + 1.1 - 0.27 * n
            view.bar("Key", x, x + 0.3, z + 0.03, z + 0.03 + THICK, 2.0, colour, into)
            view.words(said, x + 0.4, z, 0.165, into, QUIET)
        for n in range(round(most / apart) + 1):
            at = start + wide * n * apart / most
            view.bar("Rule", at - 0.008, at + 0.008, 0.0, HIGH, 6.0, RULE, into)
            view.words(f"{n * apart:g}", at, -0.27, 0.165, into, QUIET, "CENTER")
        view.words(unit, start, -0.55, 0.165, into, QUIET)
    for z, said in ((HIGH - 0.1, "knee"), (0.0, "ankle")):
        view.words(said, -0.15, z, 0.2, into, INK, "RIGHT")
    for name, (points, colour) in lines(table).items():
        corners, faces = stroke(points)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(corners.tolist(), [], faces.tolist())
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)
    view.words("The fossil is a Psittacosaurus with its skin, squashed flat: Bell and others 2022, doi:10.1038/s42003-022-03749-3, read off a figure by eye up to two fifths of its shin.", left, -0.98, 0.135, into, QUIET)
    view.words("Alligator: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0. Outlines: Dempsey and others, CC BY 4.0 · not reviewed by a specialist", left, -1.2, 0.135, into, QUIET)
    return (left - 0.2, 11.3, -1.45, HIGH + 2.55)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """Which lines of the open chart are not as the table has them."""
    faults = []
    for name, (points, colour) in lines(table).items():
        if name not in bpy.data.objects:
            faults.append(f"no {name}")
            continue
        here, want = told(name), stroke(points)[0]
        if here.shape != want.shape or np.abs(here - want).max() > 1e-5:
            faults.append(f"{name}: not through its numbers")
        if np.abs(np.array(bpy.data.objects[name].color) - colour).max() > 1e-4:
            faults.append(f"{name}: not in its colour")
    return faults


# The self-test.


def made() -> dict[str, dict[str, Any]]:
    """Two made-up animals that differ in one thing: a trunk with a hind leg and a front leg on its right, and a foot under each. The second has a thinner hind leg."""
    both = {}
    for version, thin in (("v1", 1.0), ("v2", 0.5)):
        parts = {
            "trunk": ((-60.0, 60.0, -30.0), (200.0, 140.0, 30.0)),
            "right.shank": ((-20.0 * thin, 10.0, 12.0), (20.0 * thin, 90.0, 28.0)), "right.foot": ((-20.0, 0.0, 10.0), (25.0, 10.0, 30.0)), "left.shank": ((-20.0, 0.0, -28.0), (20.0, 90.0, -12.0)),
            "right.forearm": ((130.0, 10.0, 12.0), (150.0, 90.0, 28.0)), "right.finger1": ((125.0, 0.0, 10.0), (155.0, 10.0, 30.0)),
        }  # fmt: skip
        boxes = [first.box(*ends) for ends in parts.values()]
        points, faces = first.together(boxes)
        both[version] = {"skin.points": points, "skin.faces": faces, "skin.names": np.array(list(parts)), "skin.of": np.repeat(np.arange(len(parts)), [len(one) for one, _ in boxes])}
    return both


def timed(both: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold what is drawn when, how it turns, that both versions are drawn alike, and what a leg is cut from, to what the film is to show."""
    names = set(things(both))
    wholes = {f"{what}.{version}" for what in ("whole", "eyes") for version in VERSIONS}
    for moment, some in ((1, wholes), (WHOLE, wholes), (WHOLE + 1, names - wholes), (LAST, names - wholes)):
        if {name for name in names if shown(name, moment)} != some:
            raise SystemExit(f"triceratops legs view: not what is to be drawn at {moment}")
    if [turned(moment) for moment in (1, WHOLE, WHOLE + 1, LAST)] != [0.0, 360.0, 0.0, 360.0]:
        raise SystemExit("triceratops legs view: it does not turn once in each part")
    for what in ("whole", "hind", "fore"):
        for moment in (30, 200):
            if np.abs(place(f"{what}.v1", moment)[:3, :3] - place(f"{what}.v2", moment)[:3, :3]).max() > 1e-12:
                raise SystemExit(f"triceratops legs view: {what} is not drawn alike in both versions")
    for version, wide in (("v1", 40.0), ("v2", 20.0)):
        points, _ = cut(both[version], "hind")
        over = points[points[:, 1] > 50.0]
        if len(points) != 16 or abs(float(np.ptp(over[:, 0])) - wide) > 1e-9 or abs(float(points[:, 1].min())) > 1e-9:
            raise SystemExit("triceratops legs view: a hind leg is not cut out by itself")


def tested() -> dict[str, int]:
    """Spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    both = made()
    timed(both)
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"triceratops legs view: not noticed: {what}")
        noticed += 1

    with tempfile.TemporaryDirectory() as folder:
        count = saved(both, Path(folder) / "made.blend")
    for name in things(both):
        thing, moment = bpy.data.objects[name], 40 if shown(name, 40) else 220
        colour = tuple(thing.color)
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(held_up(both, (moment,))[0], f"{name}: not in its colour")
        thing.color = colour
        first.nudged(thing, 5.0)
        expect(held_up(both, (moment,))[0], f"{name}: not in its place")
        first.nudged(thing, -5.0)
    if held_up(both, MOMENTS)[0]:
        raise SystemExit("triceratops legs view: put right again, the scene is still at fault")
    # One version drawn with the other's leg.
    one, other = bpy.data.objects["hind.v1"], bpy.data.objects["hind.v2"]
    one.data, other.data = other.data, one.data
    expect(held_up(both, (220,))[0], "hind.v1: not in its place")
    one.data, other.data = other.data, one.data
    whole = bpy.data.objects["whole.v2"]
    whole.animation_data_clear()
    whole.hide_render = False
    expect(held_up(both, (220,))[0], "whole.v2: drawn at 220")
    expect(held_up(both, (40,))[0], "whole.v2: not in its place")
    bpy.data.objects.remove(bpy.data.objects["fore.v2"])
    expect(held_up(both, (1,))[0], "no fore.v2")
    table: dict[str, Any] = {"legs": {"alligator": {"cut": [1.0, 2.0, 3.0, 4.0], "whole": [3.0, 5.0, 5.0, 4.0]}}, "fossil": {"shank": {"up": [0.1, 0.2, 0.4], "long": [20.0, 30.0, 45.0], "every": [[50.0, 55.0, 40.0], [20.0, 30.0, 40.0]]}}}
    charted(table, first.fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"triceratops legs view: {misdrawn(table)[0]}")
    for name, way in (("line.cut", ("legs", "alligator", "cut")), ("line.fossil", ("fossil", "shank", "long")), ("line.v2", ("fossil", "shank", "every", 1))):
        wrong = json.loads(json.dumps(table))
        into = wrong
        for key in way:
            into = into[key]
        into[1] *= 1.05
        expect(misdrawn(wrong), f"{name}: not through its numbers")
    line = bpy.data.objects["line.v1"]
    line.color = (0.0, 1.0, 0.0, 1.0)
    expect(misdrawn(table), "line.v1: not in its colour")
    bpy.data.objects.remove(line)
    expect(misdrawn(table), "no line.v1")
    return {"corners_held": count, "spoiled_noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    both, tables = {}, {name: json.loads(path.read_text(encoding="utf-8")) for name, path in TABLES.items()}
    for version, table in tables.items():
        both[version] = first.read(args.build / version / "pieces.npz", args.build / version / "skin.npz")
        first.as_told(table, both[version])
    out = args.build / "v2"
    views = out / "views"
    views.mkdir(parents=True, exist_ok=True)
    said: dict[str, Any] = {"corners_held": saved(both, out / "triceratops.blend"), "pictures": []}
    if args.film:
        letters = view.group("Words")
        captions(letters)
        said["film"] = str(filmed(out / "triceratops.mp4", (bpy.data.collections["Animals"], letters)))

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    if args.publish:
        args.publish.mkdir(parents=True, exist_ok=True)
    for name, draw, edge in (("both", animals, ANIMALS), ("legs", legs, CLOSE)):
        group = first.fresh()
        draw(both, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *edge, *SHEET), *SHEET, webp)
    group = first.fresh()
    around = charted(tables["v2"], group)
    bpy.context.view_layer.update()
    faults = misdrawn(tables["v2"])
    if faults:
        raise SystemExit(f"triceratops legs view: {faults[0]}")
    path, webp = published("why")
    step.flat(group, around, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
