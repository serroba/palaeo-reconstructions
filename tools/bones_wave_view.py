"""Draw the alligator's walk from above with its body straight, as Bones V44 left it, and with its hips, back and tail swinging: a scene of each, two pictures and, with --film, the two walks one over the other.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_wave_view.py -- --publish docs/bones/v45 --film

It reads what `tools/bones_wave.py` and `tools/bones_tail_back.py` wrote, and
nothing is worked out here. Every scene is saved, opened again, and its corners
held against the arrays.

The first picture is the animal from above at one moment with its body
straight and at three with it bent. The second is the steps it rests on: which
way the hips point in each, against the wave, and how far each animal's steps
are from what the others tell of them.

`--self-test` stages a made-up walk from above, spoils the chart and looks
whether it is noticed, with no scan. The first picture and the film need
ffmpeg.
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
import bones_tailor_view as cut
import bones_view as view
import bpy
import numpy as np
from bones.wave import Wave
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v45" / "wave.json"
OUT = ROOT / "build" / "bones" / "v45"
WALK = OUT / "coat.npz"
BEFORE = ROOT / "build" / "bones" / "v44" / "coat.npz"
BLUE, ORANGE, GREY, FAINT = paint("#257de0"), paint("#e8662a"), paint("#8a8578"), paint("#a9a59b")
LEFT, RIGHT = -5.5, 5.5
SIDES = (-5.7, 5.7)
# How much larger than a hundredth of life it is drawn from above, and where on the page its hip is.
LARGER, HIP = 1.0, 0.42
ABOVE = coat.seen_from(0.0, 90.0)
# The strips the film is made of, one over the other: how many dots high each is, and how high in it the line the animal goes along is.
FILM, RATE = 1080, 24
STRIPS = {"before": (400, 1.4), "now": (780, 6.55)}
NEAR = (coat.seen_from(38.0, 24.0), 1.16, (0.35, 2.15), False)
# How often the stride is played as it is and then slowly, each with how many moments go to a second.
PLAYED = ((4, 24), (2, 8))
# The first picture's rows from the top: which walk, at which of the moments of a stride, and what is said of it. Moment nought is as the right back foot comes down.
ROWS = (
    ("before", 25, "Straight", "Bones V44, with the neck and the head as they lay in the scanner. The left back foot has just come down"),
    ("now", 25, "Hips to the right", "The left back foot has just come down"),
    ("now", 37, "Half way", "The left back foot is under the hip"),
    ("now", 1, "Hips to the left", "The right back foot has just come down"),
)
SHEET, ROW_HIGH, HEAD_HIGH, FOOT_HIGH = 1440, 2.95, 1.35, 0.75
CREDIT = "Skin and bones: Macaulay and others 2023, CC BY 4.0 · Steps: Iijima and others 2021 and 2025, figshare 16669747 and 28485011, CC BY 4.0"
OWN = "Made up from the middle of other alligators' steps, not a recording of this one · colours chosen · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk with its body bent, as tools/bones_wave.py wrote it")
    parser.add_argument("--before", type=Path, default=BEFORE, help="the straight one, as tools/bones_tail_back.py wrote it")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up walk from above and spoil a made-up chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The walk.


def page_of(which: str) -> coat.Page:
    """How one of the two walks is put on the page: from above with its skin clear, and the bent one also whole and from nearer the ground."""
    high, line = STRIPS[which]
    seen = {"above": (ABOVE, LARGER, (HIP, line), True)}
    return coat.Page("Alligator", seen | ({"near": NEAR} if which == "now" else {}), (*SIDES, 0.0, (SIDES[1] - SIDES[0]) * high / FILM), LEFT, coat.SKIN, coat.CLEAR, 105.0)


def rungs(held: Mapping[str, Any], k: int, into: Any, page: coat.Page) -> None:
    """The line the animal goes along and marks across it that stay on the ground, as they are from above."""
    line = page.views["above"][2][1]
    view.bar("Line", LEFT, RIGHT, line - 0.012, line + 0.012, 28.0, SOFT, into)
    place, apart = coat.holder(held, "above", k, page), float(held["stride"]) / coat.MARKS
    for n in range(-7, 7):
        x = float((place[:3, :3] @ [apart * n, 0.0, 0.0] + place[:3, 3])[0])
        if LEFT < x < RIGHT:
            view.bar("Rung", x - 0.012, x + 0.012, line - 1.05, line + 1.05, 29.0, coat.GRID, into)
    if "near" in page.views:
        # `coat.marks` would put ticks under the clear one, so it is given the other alone.
        coat.marks(held, k, into, coat.Page(page.name, {"near": page.views["near"]}, page.box, page.left, page.skin, page.clear, 150.0, 0.62))


def headed(held: Mapping[str, Any], name: str) -> Any:
    """Which way a bone of the middle points at every moment, to the right of the way the animal goes, in degrees."""
    ahead = held["moves"][[str(one) for one in held["names"]].index(name)][:, :3, :3] @ [0.0, 0.0, 1.0]
    return np.degrees(np.arctan2(ahead[:, 2], ahead[:, 0]))


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a walk or steps that are not those the table was written with."""
    share = np.arange(held["moves"].shape[1]) / held["moves"].shape[1]
    chest, by = (Wave(*table["hips"]["wave"]), "trunk"), (Wave(table["shoulders"]["by"][1], table["shoulders"]["peak"]), "back.10")
    for one, name in (chest, by):
        if np.abs(headed(held, name) - one.at(share)).max() > 0.05:
            raise SystemExit(f"bones wave view: {name} does not swing as the table says")
    animals = [str(one) for one in held["steps.animal"]]
    if {name: animals[:-1].count(name) for name in animals[:-1]} != {name: one["steps"] for name, one in table["hips"]["animals"].items()} or len(np.unique(held["steps.whose"])) != len(animals):
        raise SystemExit("bones wave view: the steps are not the table's")
    if abs(float(held["steps.share"].min()) - table["hips"]["whole"]["from"]) > 1e-3:
        raise SystemExit("bones wave view: the stride with the foot in the air is not the table's")


# The pictures and the film.


def footed(into: Any, low: float) -> None:
    view.words(CREDIT, LEFT, low + 0.32, 0.135, into, SOFT)
    view.words(OWN, LEFT, low + 0.08, 0.135, into, SOFT)


def strip(path: Path, shown: tuple[Any, ...], box: tuple[float, float, float, float], wide: int) -> tuple[int, int]:
    """Draw one strip of a page as wide as the page, and say how large it came out."""
    high = 2 * round(wide * (box[3] - box[2]) / (box[1] - box[0]) / 2)
    view.only(*shown)
    view.draw(path, view.side_camera("Strip", *box, wide, high), wide, high)
    return wide, high


def stacked(strips: list[Path], path: Path, webp: Path | None) -> Path:
    """Put strips one under the other."""
    every = "".join(f"[{n}:v]" for n in range(len(strips)))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *(part for one in strips for part in ("-i", str(one))), "-filter_complex", f"{every}vstack=inputs={len(strips)}", "-frames:v", "1", str(path)], check=True)
    if webp is not None:
        # As `view.draw` writes the others.
        image, settings = bpy.data.images.load(str(path)), bpy.context.scene.render.image_settings
        settings.file_format, settings.quality, settings.color_mode = "WEBP", 90, "RGB"
        image.save_render(filepath=str(webp))
        settings.file_format = "PNG"
        bpy.data.images.remove(image)
    return path


def rows_of(which: str, held: Mapping[str, Any], folder: Path) -> dict[int, Path]:
    """The rows of the first picture that show the walk that is open, by their number."""
    page, out = page_of(which), {}
    line = page.views["above"][2][1]
    for n, (whose, k, said, more) in enumerate(ROWS):
        if whose != which:
            continue
        bpy.context.scene.frame_set(k + 1)
        ground, words = view.group("Row ground"), view.group("Row words")
        rungs(held, k, ground, coat.Page(page.name, {"above": page.views["above"]}, page.box, page.left, page.skin, page.clear))
        top = line + 1.62
        view.words(said, LEFT, top - 0.2, 0.29, words)
        view.words(more, LEFT, top - 0.48, 0.18, words, SOFT)
        out[n] = folder / f"row-{n}.png"
        strip(out[n], (bpy.data.collections["Animal"], ground, words), (*SIDES, top + 0.1 - ROW_HIGH, top + 0.1), SHEET)
        for one in (ground, words):
            for thing in list(one.objects):
                bpy.data.objects.remove(thing, do_unlink=True)
            bpy.data.collections.remove(one)
    return out


def titled(table: Mapping[str, Any], folder: Path) -> tuple[Path, Path]:
    """The strip over the rows of the first picture and the one under them."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    over, under = view.group("Over"), view.group("Under")
    view.words("An alligator's body bends as it walks", LEFT, 0.72, 0.5, over)
    view.words(f"From above. The hips swing {table['hips']['wave'][0]:.0f}° each way, by {table['hips']['steps'][0]} recorded steps of {len(table['hips']['animals'])} living alligators. How the rest follows is supposed.", LEFT, 0.32, 0.2, over, SOFT)
    footed(under, 0.0)
    out = folder / "over.png", folder / "under.png"
    strip(out[0], (over,), (*SIDES, 0.0, HEAD_HIGH), SHEET)
    strip(out[1], (under,), (*SIDES, -0.05, FOOT_HIGH - 0.05), SHEET)
    return out


def lettered(which: str, table: Mapping[str, Any], into: Any) -> None:
    """The words on one of the film's two strips."""
    if which == "before":
        view.words("The same steps, with the body straight and bent", LEFT, 3.65, 0.44, into)
        view.words("Before: a straight back and tail, and the neck as it lay in the scanner", LEFT, 2.95, 0.27, into)
        return
    view.words(f"Now: the hips swing {table['hips']['wave'][0]:.0f}° each way, as living alligators' do, and the back and the tail follow", LEFT, 7.88, 0.27, into)
    for n, said in enumerate(("The feet come down in the same places. The hips' swing is", "from recorded steps, and the neck was laid straight. How the", "shoulders, the back and the tail follow is supposed.")):
        view.words(said, 0.55, 4.92 - 0.27 * n, 0.19, into, SOFT)
    footed(into, 0.02)


def walking(which: str, table: Mapping[str, Any], held: Mapping[str, Any], folder: Path) -> None:
    """Every moment of one of the film's two strips, from the scene that is open."""
    page = page_of(which)
    folder.mkdir(parents=True, exist_ok=True)
    words, ground = view.group("Words"), view.group("Marks")
    lettered(which, table, words)
    scene = bpy.context.scene
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *page.box, FILM, STRIPS[which][0])
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM, STRIPS[which][0]
    view.only(bpy.data.collections["Animal"], words, ground)
    for k in range(held["moves"].shape[1]):
        scene.frame_set(k + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        rungs(held, k, ground, page)
        scene.render.filepath = str(folder / f"{k + 1:04d}.png")
        bpy.ops.render.render(write_still=True)


def joined(folders: Mapping[str, Path], path: Path) -> Path:
    """The two strips one over the other, played as it is and then slowly."""
    asked, ways = [], []
    for n, (times, pace) in enumerate(PLAYED):
        asked += [part for folder in folders.values() for part in ("-stream_loop", str(times - 1), "-framerate", str(pace), "-start_number", "1", "-i", str(folder / "%04d.png"))]
        ways.append(f"[{2 * n}:v][{2 * n + 1}:v]vstack,fps={RATE},format=yuv420p,setsar=1[p{n}]")
    ways.append("".join(f"[p{n}]" for n in range(len(PLAYED))) + f"concat=n={len(PLAYED)}:v=1[e]")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *asked, "-filter_complex", ";".join(ways), "-map", "[e]", "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)], check=True)
    return path


# The second picture. Over it, which way the hips point in each step, about its own middle, against the wave; under it, how far each animal's steps are from what the others tell and from no turn at all.
FIRST, LAST, WIDE = -0.2, 1.1, 7.4
MOST, TALL = 30.0, 4.0
LOW = 5.85
ROW, DOT, SCALE = 0.4, 0.075, 14.0


def along(share: Any) -> Any:
    return WIDE * (np.asarray(share) - FIRST) / (LAST - FIRST)


def up(degrees: Any) -> Any:
    return LOW + TALL * (np.asarray(degrees) + MOST) / (2.0 * MOST)


def curves(table: Mapping[str, Any], held: Mapping[str, Any]) -> dict[str, tuple[Any, float, Any]]:
    """Every line of the chart: the two ends of each of its pieces, how thick it is and its colour. The last step is the one with the foot in the air as well."""
    out: dict[str, tuple[Any, float, Any]] = {}

    def line(share: Any, degrees: Any) -> Any:
        at = np.column_stack([along(share), up(degrees)])
        return np.stack([at[:-1], at[1:]], axis=1)

    last = len(held["steps.animal"]) - 1
    for n in range(last + 1):
        good = held["steps.whose"] == n
        share, hips = held["steps.share"][good], held["steps.hips"][good]
        # Each is told about its own middle while the foot is down, as the table's misses are.
        hips = hips - hips[share >= 0.0].mean() + Wave(*table["hips"]["wave"]).at(share[share >= 0.0]).mean()
        out[f"step.{n}" if n < last else "whole"] = (line(share, hips), 0.022, FAINT) if n < last else (line(share, hips), 0.045, BLUE)
    share = np.linspace(FIRST, LAST, 121)
    return out | {"wave": (line(share, Wave(*table["hips"]["wave"]).at(share)), 0.06, ORANGE)}


def rows(table: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], str, float]]:
    """Each animal and the stride with the foot in the air: what the table has of it, what is said of it, and how high its row is."""
    animals = table["hips"]["animals"]
    many = len(animals) + 1
    out = {name: (one, f"{one['steps']} step{'s' if one['steps'] > 1 else ''}", ROW * (many - n) + 0.25) for n, (name, one) in enumerate(sorted(animals.items(), key=lambda one: -one[1]["steps"]))}
    return out | {"whole": (table["hips"]["whole"], "Foot in the air", 0.2)}


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every dot of the chart: how far across and how high its middle is, and its colour."""
    out = {}
    for name, (one, _, z) in rows(table).items():
        out[f"none.{name}"] = WIDE * one["by none"] / SCALE, z, GREY
        out[f"others.{name}"] = WIDE * one["by the others"] / SCALE, z, BLUE if name == "whole" else ORANGE
    return out


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, hips = -2.0, table["hips"]
    top = LOW + TALL
    view.words(f"Living alligators' hips swing {hips['wave'][0]:.0f}° each way as they walk", left, top + 1.35, 0.36, into)
    view.words("Which way the hips point in each recorded step, about its own middle", left, top + 1.02, 0.175, into, QUIET)
    for x, colour, said in ((0.0, FAINT, f"{hips['steps'][0]} steps, foot down"), (2.75, ORANGE, "The wave used here"), (5.35, BLUE, "The one stride seen whole")):
        view.bar("Key", left + x, left + x + 0.32, top + 0.6, top + 0.66, 2.0, colour, into)
        view.words(said, left + x + 0.42, top + 0.57, 0.165, into)
    for degrees in (-20, -10, 0, 10, 20):
        z = float(up(degrees))
        view.bar("Rule", 0.0, WIDE, z - 0.006, z + 0.006, 6.0, coat.GRID, into)
        view.words(f"{abs(degrees)}°" + (" right" if degrees == 20 else " left" if degrees == -20 else ""), -0.15, z - 0.055, 0.155, into, QUIET, "RIGHT")
    x = float(along(0.0))
    view.bar("Rule", x - 0.007, x + 0.007, LOW, top + 0.2, 5.0, SOFT, into)
    view.words("the foot comes down", x + 0.08, top + 0.12, 0.155, into, QUIET)
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        view.words(f"{share:g}", float(along(share)), LOW - 0.25, 0.155, into, QUIET, "CENTER")
    view.words("of a stride", left, LOW - 0.25, 0.155, into, QUIET)
    for name, (ends, thick, colour) in curves(table, held).items():
        cut.drawn(name, ends, thick, {"wave": 1.0, "whole": 2.0}.get(name, 4.0), colour, into)
    # The other half.
    every = rows(table)
    over = max(z for _, _, z in every.values())
    view.words("Each animal's steps, guessed from the other animals alone", left, over + 0.98, 0.3, into)
    for x, colour, said in ((0.0, ORANGE, "Off by, with the others' wave"), (3.4, GREY, "with no turn at all")):
        view.ball(f"Key.{x}", (left + x + 0.08, 0.0, over + 0.65), DOT, colour, into)
        view.words(said, left + x + 0.25, over + 0.59, 0.165, into)
    for degrees in (0, 5, 10):
        x = WIDE * degrees / SCALE
        view.bar("Rule", x - 0.007, x + 0.007, 0.0, over + 0.22, 6.0, coat.GRID, into)
        view.words(f"{degrees}°", x, -0.24, 0.155, into, QUIET, "CENTER")
    view.words("Nearer with it", WIDE + 1.0, over + 0.32, 0.155, into, QUIET, "RIGHT")
    for name, (one, said, z) in every.items():
        view.words(said, -0.2, z - 0.055, 0.17, into, INK, "RIGHT")
        a, b = sorted(marks(table)[f"{what}.{name}"][0] for what in ("none", "others"))
        view.bar(f"line.{name}", a, b, z - 0.018, z + 0.018, 4.0, FAINT, into)
        view.words(f"{one['nearer']} of {one['steps']}" if "steps" in one else "no", WIDE + 1.0, z - 0.055, 0.16, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table).items():
        view.ball(name, (x, 0.0 if name.startswith("others.") else 1.0, z), DOT, colour, into)
    view.words("Steps: Iijima and others 2021 and 2025, figshare 16669747 and 28485011, CC BY 4.0 · not reviewed by a specialist", left, -0.6, 0.125, into, QUIET)
    return (left - 0.2, WIDE + 1.2, -0.85, top + 1.85)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its steps."""
    faults = []

    def flat(name: str, colour: Any) -> Any:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            return None
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    for name, (x, z, colour) in marks(table).items():
        at = flat(name, colour)
        if at is not None and np.abs((at.min(axis=0) + at.max(axis=0)) / 2.0 - [x, z]).max() > 2e-3:
            faults.append(f"{name}: not at its place")
        if not 0.0 <= x <= WIDE:
            faults.append(f"{name}: off the chart")
    for name, (ends, _, colour) in curves(table, held).items():
        at = flat(name, colour)
        wanted = ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-9].mean(axis=1)
        if at is not None and (len(at) != 4 * len(wanted) or np.abs(at.reshape(-1, 4, 2).mean(axis=1) - wanted).max() > 2e-3):
            faults.append(f"{name}: not along its step")
        if ends[..., 0].min() < -1e-9 or ends[..., 0].max() > WIDE + 1e-9 or ends[..., 1].min() < LOW or ends[..., 1].max() > LOW + TALL:
            faults.append(f"{name}: off the chart")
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


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """A made-up body of three bones in the scan's axes, bent as it goes, with two animals' steps and the table that goes with them."""
    held = coat.made()
    hips, chest, count = Wave(8.0, 0.5), Wave(5.0, 0.0), 8
    moves = np.tile(np.eye(4), (3, count, 1, 1))
    share = np.arange(count) / count
    for n, one in enumerate((hips, chest, Wave(0.0, 0.0))):
        for k, degrees in enumerate(one.at(share)):
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            # From the scan, to its left, up and headwards, to ahead, up and to the right.
            moves[n, k, :3, :3] = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
            moves[n, k, :3, 3] = [60.0 * k / count, 30.0, 0.0]
    steps = [("a", Wave(9.0, 0.5), 0.0), ("a", Wave(7.0, 0.5), 0.0), ("b", Wave(8.0, 0.55), 0.0), ("b", Wave(8.0, 0.55), -0.15)]
    shares = [np.linspace(low, 0.8, 21) for _, _, low in steps]
    held |= {"moves": moves, "names": np.array(["trunk", "back.10", "head"]), "steps.animal": np.array([one[0] for one in steps]), "steps.whose": np.repeat(np.arange(4), 21), "steps.share": np.concatenate(shares), "steps.hips": np.concatenate([one.at(at) + 3.0 for (_, one, _), at in zip(steps, shares, strict=True)])}
    animals = {"a": {"steps": 2, "by the others": 1.0, "by none": 5.0, "nearer": 2}, "b": {"steps": 1, "by the others": 1.5, "by none": 5.5, "nearer": 1}}
    return held, {"hips": {"wave": [hips.size, hips.peak], "steps": [3, 3], "animals": animals, "whole": {"from": -0.15, "by the others": 5.0, "by none": 4.0}}, "shoulders": {"by": [3.0, chest.size, 7.0], "peak": chest.peak}}


def tested() -> dict[str, int]:
    """Stage the made-up walk from above, spoil the chart and the table one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def failed(said: str) -> None:
        raise SystemExit(f"bones wave view self-test: {said}")

    as_told(table, held)
    changed = [json.loads(json.dumps(table)) for _ in range(5)]
    changed[0]["hips"]["wave"][0] += 0.1
    changed[1]["shoulders"]["peak"] += 0.05
    changed[2]["hips"]["animals"]["a"]["steps"] = 3
    changed[3]["hips"]["whole"]["from"] = -0.1
    changed[4]["shoulders"]["by"][1] = 3.0
    others = [*((one, held) for one in changed), (table, {**held, "steps.whose": np.minimum(held["steps.whose"], 2)}), (table, {**held, "names": np.array(["back.10", "trunk", "head"])})]
    for one, two in others:
        try:
            as_told(one, two)
        except SystemExit:
            noticed += 1
        else:
            failed("another walk's table was taken")
    # From above the way ahead is to the right of the page, the animal's right side is down it and its back is towards the camera, which looks along the second axis.
    count = 0
    with tempfile.TemporaryDirectory() as folder:
        for which in STRIPS:
            page = page_of(which)
            count += coat.saved(held, Path(folder) / f"{which}.blend", 1, page)
            if len(page.views) != (2 if which == "now" else 1):
                failed("a walk is not seen as often as it should be")
            into = view.group("Marks")
            rungs(held, 3, into, page)
            bpy.context.view_layer.update()
            across = sorted(float(np.mean([(one.matrix_world @ corner.co).x for corner in one.data.vertices])) for one in into.objects if one.name.startswith("Rung"))
            size, line = coat.MILLIMETRES * LARGER, page.views["above"][2][1]
            # A third of a stride of sixty is twenty, and three eighths of the stride have gone by under a hip that stays.
            wanted = [x for x in (HIP + size * (20.0 * n - 22.5) for n in range(-7, 7)) if LEFT < x < RIGHT]
            if len(across) != len(wanted) or max(abs(a - b) for a, b in zip(across, wanted, strict=True)) > 1e-5:
                failed("the marks do not stay on the ground")
            drawn = [np.array([tuple(one.matrix_world @ corner.co) for corner in one.data.vertices]) for one in into.objects if one.name == "Line"]
            if len(drawn) != 1 or abs(drawn[0][:, 2].mean() - line) > 1e-6:
                failed("the line the animal goes along is not under its hips")
    place = coat.holder(held, "above", 0, page_of("before"))[:3, :3] @ coat.UPRIGHT / (coat.MILLIMETRES * LARGER)
    if np.abs(place - [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]).max() > 1e-9:
        failed("the walk is not seen from above")
    fresh(table, held)
    if misdrawn(table, held):
        failed(f"a good chart was refused: {misdrawn(table, held)[0]}")
    # The wave is at its most half way, at 8 of 30 degrees over the middle.
    top = max(np.array(bpy.data.objects["wave"].matrix_world @ one.co)[2] for one in bpy.data.objects["wave"].data.vertices)
    if abs(top - (LOW + TALL * 38.0 / 60.0 + 0.03)) > 5e-3:
        failed("the wave is not as high as it should be")
    for name, colour in {"wave": "#e8662a", "whole": "#257de0", "step.0": "#a9a59b", "others.a": "#e8662a", "others.whole": "#257de0", "none.a": "#8a8578", "line.a": "#a9a59b"}.items():
        if np.abs(np.array(bpy.data.objects[name].color) - paint(colour)).max() > 1e-4:
            failed(f"{name} is not in the colour the key gives it")
    if len(bpy.data.objects["step.0"].data.vertices) != 4 * 20:
        failed("a step is drawn with another's moments")
    # While the foot is down the whole stride is drawn about the same middle as the wave.
    (ends, _, _), down = curves(table, held)["whole"], held["steps.share"][held["steps.whose"] == 3] >= 0.0
    points = np.vstack([ends[:1, 0], ends[:, 1]])[down]
    if abs(points[:, 1].mean() - float(up(Wave(8.0, 0.5).at(np.linspace(-0.15, 0.8, 21)[down]).mean()))) > 1e-6:
        failed("the whole stride is not told about its middle while the foot is down")
    dots, joined = ([np.array([tuple(bpy.data.objects[name].matrix_world @ one.co) for one in bpy.data.objects[name].data.vertices])[:, 2] for name in some] for some in (("none.a", "others.a"), ("line.a",)))
    if max(abs(np.ptp(one) / 2.0 + one.min() - np.ptp(joined[0]) / 2.0 - joined[0].min()) for one in dots) > 2e-3:
        failed("two dots are not joined at their height")

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def raised(name: str) -> None:
        bpy.data.objects[name].location.z += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    changes: tuple[Callable[[str], None], ...] = (slid, raised, painted, removed)
    for name in ("step.1", "whole", "wave", "none.a", "others.whole"):
        for change in changes:
            fresh(table, held)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                failed(f"{change.__name__} {name} on the chart was not noticed")
            noticed += 1
    far, steep = json.loads(json.dumps(table)), {**held, "steps.hips": held["steps.hips"] * 4.0}
    far["hips"]["animals"]["b"]["by none"] = 15.0
    for one, two in ((far, held), (table, steep)):
        fresh(one, two)
        if not any("off the chart" in fault for fault in misdrawn(one, two)):
            failed("something off the chart was not noticed")
        noticed += 1
    # Each step is told about its own middle, so how the hips point on the whole changes nothing.
    turned = curves(table, {**held, "steps.hips": held["steps.hips"] + 7.0})
    if max(np.abs(turned[name][0] - ends).max() for name, (ends, _, _) in curves(table, held).items()) > 1e-9:
        failed("a step is not told about its own middle")
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    walks = {}
    for which, path in (("before", args.before), ("now", args.walk)):
        with np.load(path, allow_pickle=False) as one:
            walks[which] = {name: one[name] for name in one.files}
    as_told(table, walks["now"])
    if len({(one["moves"].shape[1], float(one["stride"]), len(one["points"])) for one in walks.values()}) != 1:
        raise SystemExit("bones wave view: the two walks are not of the same steps")
    said: dict[str, Any] = {"corners_held": {}, "pictures": []}
    pieces: dict[int, Path] = {}
    folders = {which: args.out / "frames" / which for which in walks}
    for which, held in walks.items():
        said["corners_held"][which] = coat.saved(held, args.out / f"walk-{which}.blend", 8, page_of(which))
        pieces |= rows_of(which, held, views)
        if args.film:
            walking(which, table, held, folders[which])
    over, under = titled(table, views)
    said["pictures"].append(str(stacked([over, *(pieces[n] for n in sorted(pieces)), under], views / "wave.png", args.publish / "wave.webp" if args.publish else None)))
    if args.film:
        said["film"] = str(joined(folders, args.out / "wave.mp4"))
    group, box = fresh(table, walks["now"])
    faults = misdrawn(table, walks["now"])
    if faults:
        raise SystemExit(f"bones wave view: {faults[0]}")
    step.flat(group, box, views / "proof.png", args.publish / "proof.webp" if args.publish else None)
    said["pictures"].append(str(views / "proof.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
