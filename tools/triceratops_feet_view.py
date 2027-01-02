"""Draw the Triceratops with its new upper arms and feet beside V2, at the same angles.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/triceratops_feet_view.py -- --publish docs/triceratops/v3 --film

It needs the parts and the joined skins of V2 and V3, and both tables. The first
picture shows both animals from three sides. The second shows a hind and a front foot
of each, close to. The third shows the front leg of each from four sides. The fourth
shows how full an upper arm could be made, and how deep it is in the two versions. The
film shows both animals turning round together, and then their hind feet and front
legs. The scene is saved as a `.blend`, opened again and held against the arrays before
anything is drawn from it. `--self-test` does the same to made-up boxes, and then
spoils the scene and the chart to see that it is noticed.

The hooves are drawn darker than the skin: they are where the joined skin is no
further than a centimetre outside the hoof that was laid there. Much of this is copied
from `tools/triceratops_legs_view.py`, which draws V1 beside V2.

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
import triceratops_legs_view as before
import triceratops_view as first
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_tailor_view import told
from bones_view import INK, SOFT
from mathutils import Matrix
from triceratops_legs_view import BLUE, CREDIT, GREY, OWN, RULE, THICK, stroke
from triceratops_view import DARK, EXACT, TONE, UPRIGHT

ROOT = first.ROOT
TABLES = {name: ROOT / "docs" / "triceratops" / name / "triceratops.json" for name in ("v2", "v3")}
BUILD = ROOT / "build" / "triceratops"
VERSIONS = {"v2": "V2, as it was", "v3": "V3, with new upper arms and feet"}

# Which parts a leg or a foot is cut from the joined skin by, and how high above the ground it is cut.
HIND, FORE = ("thigh", "knee", "shank", "ankle", "foot", "toe"), ("upper arm", "elbow", "forearm", "wrist", "hand", "finger")
CUTS = {"hind foot": (HIND, 34.0), "fore foot": (FORE, 34.0), "arm": ((*FORE, "trunk", "neck"), 400.0)}
# The front leg is shown with the piece of the trunk between these places ahead, and from so far out from the middle.
BESIDE, OUT = (70.0, 215.0), -12.0
# How far outside the hoof that was laid the joined skin still counts as hoof.
CLEAR = 1.0
HORN = paint("#4a4038")
# The film: the last moment of the whole animals, the last of all, how many a second, the page and the picture.
WHOLE, LAST, RATE = 150, 300, 24
BOX, FILM = (-5.0, 5.0, 0.0, 11.1), (1080, 1200)
# How far from above the whole animals, the feet and the front legs are seen.
ABOVE = {"whole": 6.0, "foot": 14.0, "arm": 6.0}
# A centimetre on the film's page, and where each thing stands on it.
WIDE = {"whole": 0.0134, "foot": 0.056, "arm": 0.0165}
ROWS = {"v2": 5.6, "v3": 1.05}
PLACES = {("v2", "hind foot"): (-2.4, 6.1), ("v3", "hind foot"): (2.4, 6.1), ("v2", "arm"): (-2.4, 1.05), ("v3", "arm"): (2.4, 1.05)}
FILMED = ("hind foot", "arm")
MOMENTS = (1, 40, 110, WHOLE, WHOLE + 1, 220, LAST)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--build", type=Path, default=BUILD, help="the folder with the parts and skins of v2 and v3")
    parser.add_argument("--publish", type=Path, help="also write the four pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# What is drawn.


def hooved(held: Mapping[str, Any]) -> Any:
    """How far every corner of the joined skin is outside the nearest hoof, less what still counts as hoof: under nought, it is horn."""
    points = held["skin.points"]
    out = np.full(len(points), 9.0)
    for name in (str(one) for one in held["pieces"]):
        if name.endswith(" hoof"):
            corner, faces = held[f"{name}.points"], held[f"{name}.faces"]
            ways = np.cross(corner[faces[:, 1]] - corner[faces[:, 0]], corner[faces[:, 2]] - corner[faces[:, 0]])
            ways /= np.linalg.norm(ways, axis=1, keepdims=True)
            near = np.flatnonzero(((points > corner.min(axis=0) - 9.0) & (points < corner.max(axis=0) + 9.0)).all(axis=1))
            far = (points[near] @ ways.T - (ways * corner[faces[:, 0]]).sum(axis=1)).max(axis=1) - CLEAR
            out[near] = np.minimum(out[near], far)
    # A corner right on the edge would leave a triangle with no room in it.
    return np.where(np.abs(out) < 1e-6, 1e-6, out)


def parted(points: Any, faces: Any, far: Any) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """A surface cut in two where a number told at its corners goes through nought: what is over it, and what is under."""
    faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else faces
    out = []
    for sign in (1.0, -1.0):
        own = far * sign
        over = own[faces] > 0.0
        count, corner, made = len(points), [points], [faces[over.all(axis=1)]]
        for many in (1, 2):
            some = over.sum(axis=1) == many
            cut, which, row = faces[some], over[some], np.arange(int(some.sum()))
            lone = np.argmax(which if many == 1 else ~which, axis=1)
            a, b, c = (cut[row, (lone + n) % 3] for n in range(3))
            ab, ac = count + row, count + len(row) + row
            corner += [points[a] + (own[a] / (own[a] - own[one]))[:, None] * (points[one] - points[a]) for one in (b, c)]
            made += [np.column_stack([a, ab, ac])] if many == 1 else [np.column_stack([ab, b, c]), np.column_stack([ab, c, ac])]
            count += 2 * len(row)
        used, where = np.unique(np.concatenate(made), return_inverse=True)
        out.append((np.concatenate(corner)[used], where.reshape(-1, 3)))
    return out[0], out[1]


def cut(held: Mapping[str, Any], what: str) -> tuple[Any, Any, Any]:
    """The right foot or front leg by itself, cut from the joined skin, with its sole on the ground, and how far each corner is outside a hoof."""
    parts, high = CUTS[what]
    points, faces = held["skin.points"], held["skin.faces"]
    ground = first.soles(held)
    named = np.array([first.bare(str(name)).startswith(parts) and not str(name).startswith("left.") for name in held["skin.names"]])
    keep = named[held["skin.of"]][faces].all(axis=1) & (points[faces][:, :, 1] < ground + high).any(axis=1)
    if what == "arm":
        middle = points[faces].mean(axis=1)
        keep &= (middle[:, 0] > BESIDE[0]) & (middle[:, 0] < BESIDE[1]) & (middle[:, 2] > OUT)
    used, where = np.unique(faces[keep], return_inverse=True)
    # What reaches over the cut is drawn down to it, so that the edge is even.
    own = np.minimum(points[used], [np.inf, ground + high, np.inf])
    sole = own[own[:, 1] < ground + 12.0]
    under = [0.5 * (sole[:, 0].min() + sole[:, 0].max()), ground, 0.5 * (sole[:, 2].min() + sole[:, 2].max())]
    return own - under, where.reshape(faces[keep].shape), held["far"][used]


def things(both: Mapping[str, Mapping[str, Any]], some: tuple[str, ...] = FILMED) -> dict[str, tuple[Any, Any, Any]]:
    """Everything in the scene: its corners, its faces and its colour. The skin and the hooves of a thing are apart."""
    out: dict[str, tuple[Any, Any, Any]] = {}

    def add(name: str, points: Any, faces: Any, far: Any) -> None:
        skin, hoof = parted(points, faces, far)
        out[f"{name}.skin"] = *skin, TONE
        if len(hoof[1]):
            out[f"{name}.hoof"] = *hoof, HORN

    for version, held in both.items():
        under = np.array([first.HUB, first.soles(held), 0.0])
        add(f"whole.{version}", held["skin.points"] - under, held["skin.faces"], held["far"])
        points, faces = first.eyes()
        out[f"whole.{version}.eyes"] = points - under, faces, DARK
        for what in some:
            add(f"{what}.{version}", *cut(held, what))
    return out


def shown(name: str, moment: int) -> bool:
    """Whether a thing is drawn at a moment."""
    return (moment <= WHOLE) == name.startswith("whole.")


def turned(moment: float) -> float:
    """How many degrees round everything is: once while the animals are whole, and once while only their feet and front legs are drawn."""
    start, end = (1, WHOLE) if moment <= WHOLE else (WHOLE + 1, LAST)
    return 360.0 * (moment - start) / (end - start)


def place(name: str, moment: float) -> Any:
    """The map a thing is held by: how large it is drawn, how far it is turned and where it stands. It is the same for both versions but for where it stands."""
    what, version, _ = name.split(".")
    kind = what.split(" ")[-1]
    x, z = (0.0, ROWS[version]) if what == "whole" else PLACES[version, what]
    out = np.eye(4)
    out[:3, :3] = WIDE[kind] * coat.seen_from(turned(moment), ABOVE[kind]) @ UPRIGHT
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
        raise SystemExit(f"triceratops feet view: {faults[0]}")
    return count


# The film.


def captions(into: Any) -> None:
    """The words of the film, each while it is so."""
    left, top = BOX[0] + 0.3, BOX[3]
    view.words("Triceratops: new upper arms and feet", left, top - 0.62, 0.44, into)
    first.lasting(view.words("The two drafts turn together. Only the upper arms and the feet differ", left, top - 1.02, 0.25, into, SOFT), 1, WHOLE)
    first.lasting(view.words("The right hind foot above, and the right front leg below", left, top - 1.02, 0.25, into, SOFT), WHOLE + 1, LAST)
    for version, said in VERSIONS.items():
        first.lasting(view.words(said, left, ROWS[version] + 3.75, 0.27, into), 1, WHOLE)
        first.lasting(view.words(said, PLACES[version, "arm"][0], top - 1.5, 0.27, into, INK, "CENTER"), WHOLE + 1, LAST)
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

SHEET, PAGE = (1440, 1440), (-6.6, 6.6, -0.9, 12.3)
COLUMNS = {"v2": -3.25, "v3": 3.25}
# Each view of a foot or an arm: what it is called, how far round and how far from above it is seen, and where it stands beside the middle of its column.
FEET = (("from the side", 0.0, 0.0, -1.55, 2.2), ("from ahead", 90.0, 0.0, 1.6, 2.2), ("from above", 0.0, 90.0, -1.55, 0.55), ("from ahead and outside", 50.0, 20.0, 1.6, -0.15))
ARMS = (("from the side", 0.0, 0.0, -1.5, 5.6), ("from nearly ahead", 52.0, 8.0, 1.55, 5.6), ("from nearly behind", -40.0, 8.0, -1.5, 0.45), ("from ahead", 90.0, 0.0, 1.55, 0.45))


def headed(title: str, under: str, into: Any) -> None:
    left = PAGE[0] + 0.3
    view.words(title, left, 11.5, 0.46, into)
    view.words(under, left, 11.1, 0.22, into, SOFT)
    for version, said in VERSIONS.items():
        view.words(said, COLUMNS[version], 10.45, 0.27, into, INK, "CENTER")
    view.words(OWN, left, -0.35, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.65, 0.12, into, SOFT)


def drawn(every: Mapping[str, tuple[Any, Any, Any]], name: str, round_: float, over: float, at: tuple[float, float], size: float, into: Any) -> None:
    """A thing, its hooves and its eyes, seen one way at one place on the page."""
    for one, (points, faces, colour) in every.items():
        if one.startswith(f"{name}."):
            first.laid(f"{one}.{round_}", points, faces, coat.seen_from(round_, over), at, np.zeros(3), size, colour, into)


def animals(every: Mapping[str, tuple[Any, Any, Any]], into: Any) -> None:
    """Both versions from three sides."""
    headed("Triceratops: new upper arms and feet", "Both drafts at the same angles and the same size. Only the upper arms and the feet differ. Hooves are drawn darker", into)
    for n, (said, round_, over) in enumerate(before.ANGLES):
        z = 7.35 - 3.45 * n
        view.words(said, PAGE[0] + 0.3, z + 2.55, 0.18, into, QUIET)
        for version, x in COLUMNS.items():
            drawn(every, f"whole.{version}", round_, over, (x, z), 0.0088, into)


def feet(every: Mapping[str, tuple[Any, Any, Any]], into: Any) -> None:
    """A hind foot and a front foot of both versions, from four sides."""
    headed("The right feet by themselves", "Cut from the joined skins, all at one size. Hind foot above, front foot below. Hooves are drawn darker", into)
    for base, what in ((6.2, "hind foot"), (1.15, "fore foot")):
        for version, x in COLUMNS.items():
            for said, round_, over, off, up in FEET:
                drawn(every, f"{what}.{version}", round_, over, (x + off, base + up), 0.043, into)
                view.words(said, x + off, base + (1.95 if up > 2.0 else -0.95), 0.15, into, QUIET, "CENTER")


def arms(every: Mapping[str, tuple[Any, Any, Any]], into: Any) -> None:
    """The right front leg of both versions with the shoulder it hangs from, from four sides."""
    headed("The right front legs by themselves", "Cut from the joined skins with a piece of the trunk, all at one size", into)
    for version, x in COLUMNS.items():
        for said, round_, over, off, up in ARMS:
            drawn(every, f"arm.{version}", round_, over, (x + off, up), 0.0178, into)
            view.words(said, x + off, up - 0.3, 0.16, into, QUIET, "CENTER")


# The chart.

HIGH = 5.0
# Where the bars begin, how wide they are, the most they show and how far apart their rules are. Then the same of the lines.
LEFT = (3.3, 4.0, 4.0, 1.0)
RIGHT = (9.3, 4.9, 60.0, 20.0)
TALL = 0.42
AMOUNTS = (
    ("hide", "nothing but the hide"), ("edge on", "the fossil, if it lies edge on"), ("mammals", "a rule for mammals"), ("fossil", "the fossil, as it lies: V3"),
    ("least crocodilian", "the slimmest crocodilian"), ("crocodilians", "the middle crocodilian: V2"),
)  # fmt: skip


def bars(table: Mapping[str, Any]) -> dict[str, tuple[float, float, float, Any]]:
    """Every bar of the chart: where it ends, its foot and its top, and its colour."""
    start, wide, most, _ = LEFT
    out = {}
    for n, (which, _) in enumerate(AMOUNTS):
        foot = HIGH - 0.84 * (n + 1) + 0.2
        out[f"bar.{which}"] = (start + wide * table["arm"]["others"][which] / most, foot, foot + TALL, BLUE if which == "fossil" else GREY)
    return out


def lines(table: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Every line of the chart: the places on the page it goes through, and its colour. Up is towards the shoulder."""
    start, wide, most, _ = RIGHT
    every = table["arm"]["every"]
    up = HIGH * (np.arange(len(every[0])) + 0.5) / len(every[0])
    return {f"line.{name}": (np.column_stack([start + wide * np.array(one) / most, up]), colour) for name, one, colour in zip(("v2", "v3", "bone"), every, (GREY, BLUE, paint("#e8662a")), strict=True)}


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The fourth picture."""
    left = -0.9
    view.words("How full an upper arm could be, and how full it is now", left, HIGH + 2.0, 0.36, into)
    view.words("How many times the room of its bone's outline", left, HIGH + 1.45, 0.235, into)
    start, wide, most, apart = LEFT
    for n in range(round(most / apart) + 1):
        at = start + wide * n * apart / most
        view.bar("Rule", at - 0.008, at + 0.008, 0.0, HIGH, 6.0, RULE, into)
        view.words(f"{n * apart:g}", at, -0.27, 0.165, into, QUIET, "CENTER")
    for (name, (end, foot, top, colour)), (which, said) in zip(bars(table).items(), AMOUNTS, strict=True):
        view.bar(name, start, end, foot, top, 2.0, colour, into)
        view.words(said, start - 0.12, foot + 0.13, 0.19, into, INK if which == "fossil" else QUIET, "RIGHT")
        view.words(f"{table['arm']['others'][which]:.2f}", end + 0.1, foot + 0.13, 0.19, into, INK)
    start, wide, most, apart = RIGHT
    view.words("Its depth from front to back", start, HIGH + 1.45, 0.235, into)
    for n, (colour, said) in enumerate(((GREY, "V2"), (BLUE, "V3"), (paint("#e8662a"), "the bone's outline"))):
        x = start + 1.05 * n
        view.bar("Key", x, x + 0.3, HIGH + 1.13, HIGH + 1.13 + THICK, 2.0, colour, into)
        view.words(said, x + 0.4, HIGH + 1.1, 0.165, into, QUIET)
    for n in range(round(most / apart) + 1):
        at = start + wide * n * apart / most
        view.bar("Rule", at - 0.008, at + 0.008, 0.0, HIGH, 6.0, RULE, into)
        view.words(f"{n * apart:g}", at, -0.27, 0.165, into, QUIET, "CENTER")
    view.words("centimetres, before the parts are joined", start, -0.55, 0.165, into, QUIET)
    for z, said in ((HIGH - 0.1, "shoulder"), (0.0, "elbow")):
        view.words(said, start - 0.12, z, 0.19, into, INK, "RIGHT")
    for name, (points, colour) in lines(table).items():
        corners, faces = stroke(points)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(corners.tolist(), [], faces.tolist())
        thing = bpy.data.objects.new(name, mesh)
        thing.color = colour
        into.objects.link(thing)
    view.words("The fossil is a Psittacosaurus with its skin, squashed flat: Bell and others 2022, doi:10.1038/s42003-022-03749-3. Its arm is 4.5 times as wide as its bone at the thinnest.", left, -0.98, 0.135, into, QUIET)
    view.words("The bone of Triceratops: a scan of the Smithsonian Institution, CC0 · rule for mammals: Coatham and others 2021 · crocodilians: Macaulay and others 2023 · not reviewed by a specialist", left, -1.2, 0.135, into, QUIET)
    return (left - 0.2, 14.5, -1.45, HIGH + 2.55)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """Which bars and lines of the open chart are not as the table has them."""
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
    for name, (end, foot, top, colour) in bars(table).items():
        if name not in bpy.data.objects:
            faults.append(f"no {name}")
            continue
        here = told(name)
        if np.abs(np.array([here[:, 0].min(), here[:, 0].max(), here[:, 2].min(), here[:, 2].max()]) - [LEFT[0], end, foot, top]).max() > 1e-5:
            faults.append(f"{name}: not as long as its number")
        if np.abs(np.array(bpy.data.objects[name].color) - colour).max() > 1e-4:
            faults.append(f"{name}: not in its colour")
    return faults


# The self-test.


def made() -> dict[str, dict[str, Any]]:
    """Two made-up animals: a trunk with a hind leg and a front leg on its right, and a foot under each. The second has a thinner upper arm, a longer hind foot, and a hoof round the front end of it."""
    both = {}
    for version, thin, back in (("v2", 1.0, 20.0), ("v3", 0.5, 35.0)):
        parts = {
            "trunk": ((-60.0, 100.0, -30.0), (200.0, 140.0, 30.0)),
            "right.shank": ((-20.0, 10.0, 12.0), (20.0, 100.0, 28.0)), "right.foot": ((-back, 0.0, 10.0), (25.0, 10.0, 30.0)), "left.shank": ((-20.0, 0.0, -28.0), (20.0, 100.0, -12.0)),
            "right.upper arm": ((140.0 - 20.0 * thin, 50.0, 12.0), (140.0 + 20.0 * thin, 100.0, 28.0)), "right.hand": ((125.0, 0.0, 10.0), (155.0, 50.0, 30.0)),
        }  # fmt: skip
        boxes = [first.box(*ends) for ends in parts.values()]
        points, faces = first.together(boxes)
        both[version] = {"skin.points": points, "skin.faces": faces, "skin.names": np.array(list(parts)), "skin.of": np.repeat(np.arange(len(parts)), [len(one) for one, _ in boxes]), "pieces": np.array(list(parts))}
        if version == "v3":
            corner, sides = first.box((16.0, -1.0, 9.0), (26.0, 11.0, 31.0))
            both[version] |= {"pieces": np.array([*parts, "right.toe1 hoof"]), "right.toe1 hoof.points": corner, "right.toe1 hoof.faces": sides}
        both[version]["far"] = hooved(both[version])
    return both


def timed(both: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold what is drawn when, how it turns, that both versions are drawn alike, and what a foot, an arm and a hoof are cut from, to what the film is to show."""
    every = things(both)
    names = set(every)
    wholes = {name for name in names if name.startswith("whole.")}
    if {name.rsplit(".", 1)[1] for name in wholes} != {"skin", "hoof", "eyes"}:
        raise SystemExit("triceratops feet view: the whole animals are not skin, hooves and eyes")
    for moment, some in ((1, wholes), (WHOLE, wholes), (WHOLE + 1, names - wholes), (LAST, names - wholes)):
        if {name for name in names if shown(name, moment)} != some:
            raise SystemExit(f"triceratops feet view: not what is to be drawn at {moment}")
    if [turned(moment) for moment in (1, WHOLE, WHOLE + 1, LAST)] != [0.0, 360.0, 0.0, 360.0]:
        raise SystemExit("triceratops feet view: it does not turn once in each part")
    for what in ("whole", *FILMED):
        for moment in (30, 200):
            if np.abs(place(f"{what}.v2.skin", moment)[:3, :3] - place(f"{what}.v3.skin", moment)[:3, :3]).max() > 1e-12:
                raise SystemExit(f"triceratops feet view: {what} is not drawn alike in both versions")
    for version, long, wide in (("v2", 45.0, 40.0), ("v3", 60.0, 20.0)):
        foot, _, _ = cut(both[version], "hind foot")
        arm, _, _ = cut(both[version], "arm")
        high = arm[(arm[:, 1] > 49.0) & (arm[:, 1] < 99.0)]
        if abs(float(np.ptp(foot[:, 0])) - long) > 1e-9 or abs(float(foot[:, 1].min())) > 1e-9 or abs(float(foot[:, 1].max()) - CUTS["hind foot"][1]) > 1e-9:
            raise SystemExit("triceratops feet view: a hind foot is not cut out by itself")
        if abs(float(np.ptp(high[:, 0])) - max(wide, 30.0)) > 1e-9:
            raise SystemExit("triceratops feet view: a front leg is not cut out by itself")
    if "hind foot.v2.hoof" in names or "hind foot.v3.hoof" not in names:
        raise SystemExit("triceratops feet view: not the hooves that were laid")
    skin, hoof = every["hind foot.v3.skin"], every["hind foot.v3.hoof"]
    whole = cut(both["v3"], "hind foot")

    def area(points: Any, faces: Any) -> float:
        faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else faces
        return float(0.5 * np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1).sum())

    if abs(area(*skin[:2]) + area(*hoof[:2]) - area(*whole[:2])) > 1e-6 * area(*whole[:2]) or not 0.0 < area(*hoof[:2]) < 0.6 * area(*whole[:2]):
        raise SystemExit("triceratops feet view: the skin and its hooves are not the foot cut in two")


def tested() -> dict[str, int]:
    """Spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    both = made()
    timed(both)
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"triceratops feet view: not noticed: {what}")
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
        raise SystemExit("triceratops feet view: put right again, the scene is still at fault")
    # One version drawn with the other's front leg.
    one, other = bpy.data.objects["arm.v2.skin"], bpy.data.objects["arm.v3.skin"]
    one.data, other.data = other.data, one.data
    expect(held_up(both, (220,))[0], "arm.v2.skin: not in its place")
    one.data, other.data = other.data, one.data
    whole = bpy.data.objects["whole.v3.skin"]
    whole.animation_data_clear()
    whole.hide_render = False
    expect(held_up(both, (220,))[0], "whole.v3.skin: drawn at 220")
    expect(held_up(both, (40,))[0], "whole.v3.skin: not in its place")
    bpy.data.objects.remove(bpy.data.objects["hind foot.v3.hoof"])
    expect(held_up(both, (1,))[0], "no hind foot.v3.hoof")
    table: dict[str, Any] = {"arm": {"others": {which: 1.0 + 0.4 * n for n, (which, _) in enumerate(AMOUNTS)}, "every": [[50.0, 55.0, 40.0], [20.0, 30.0, 35.0], [10.0, 20.0, 15.0]]}}
    charted(table, first.fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"triceratops feet view: {misdrawn(table)[0]}")
    for n, name in enumerate(("v2", "v3", "bone")):
        wrong = json.loads(json.dumps(table))
        wrong["arm"]["every"][n][1] *= 1.05
        expect(misdrawn(wrong), f"line.{name}: not through its numbers")
    for which, _ in AMOUNTS:
        wrong = json.loads(json.dumps(table))
        wrong["arm"]["others"][which] *= 1.05
        expect(misdrawn(wrong), f"bar.{which}: not as long as its number")
    for name in ("line.v2", "bar.fossil"):
        thing = bpy.data.objects[name]
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(misdrawn(table), f"{name}: not in its colour")
        bpy.data.objects.remove(thing)
        expect(misdrawn(table), f"no {name}")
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
        both[version]["far"] = hooved(both[version])
    out = args.build / "v3"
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
    every = things(both, tuple(CUTS))
    for name, draw in (("both", animals), ("feet", feet), ("arms", arms)):
        group = first.fresh()
        draw(every, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *PAGE, *SHEET), *SHEET, webp)
    group = first.fresh()
    around = charted(tables["v3"], group)
    bpy.context.view_layer.update()
    faults = misdrawn(tables["v3"])
    if faults:
        raise SystemExit(f"triceratops feet view: {faults[0]}")
    path, webp = published("amount")
    step.flat(group, around, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
