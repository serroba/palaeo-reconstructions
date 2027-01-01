"""Draw the chicken's walk with its neck stiff, as Bones V43 left it, and with its head held still: a scene of each, two pictures and, with --film, the two walks one over the other.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_steady_view.py -- --publish docs/bones/v47 --film

It reads what `tools/bones_steady.py` and `tools/bones_chicken.py` wrote, and
nothing is worked out here. Every scene is saved, opened again, and its corners
held against the arrays.

In the film the camera stands still over the ground and the chicken walks past
it, for only so can it be seen that the head stays where it is. A dot is left
where the eye was at every moment, and a post stands where it is held.

The second picture is the filmed chicken's eye against this one's, and how high
living chickens hold theirs.

`--self-test` stages a made-up walk, spoils the chart and looks whether it is
noticed, with no scan. The first picture and the film need ffmpeg.
"""

from __future__ import annotations

import argparse
import json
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
import bones_wave_view as above
import bpy
import numpy as np
from bones import skin
from bones_chicken_view import SKIN
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v47" / "steady.json"
OUT = ROOT / "build" / "bones" / "v47"
WALK = OUT / "steady.npz"
BEFORE = ROOT / "build" / "bones" / "v43" / "chicken.npz"
BLUE, ORANGE, GREY, PALE = paint("#257de0"), paint("#e8662a"), paint("#8a8578"), paint("#cbc6ba")
LEFT, RIGHT, SIDES = above.LEFT, above.RIGHT, above.SIDES
SIDE = coat.seen_from(0.0, 0.0)
# How much larger than a hundredth of life the walk that goes past and the one seen through are, and how many strides go past.
PAST, CLOSE, STRIDES = 0.84, 1.0, 2
# How many of the skin's corners are asked whether they fit the film, and how much room they need, in the page's own units. Left out corners are nearer than that to one that is asked.
ENOUGH, ROOM = 12000, 0.04
# How high on the page the ground is each time the chicken is there, and where its hips are.
GROUND = {"before": {"side": 0.3}, "now": {"side": 0.3, "through": 6.0}}
HIP = {"side": 0.0, "through": -1.1}
# The film's strips from the top: what it shows, and how many dots high it is.
FILM, RATE = 1080, 24
STRIPS = {"over": 150, "before": 356, "between": 62, "now": 308, "under": 62, "through": 412}
# How often the whole way is gone, and how many of its moments each frame goes on by: about as fast as it walks, and then slowly.
PLAYED = ((3, 6), (2, 1))
SHEET, HEAD_HIGH, FOOT_HIGH = 1440, 1.3, 0.75
# How far under the ground and over it a strip of the first picture goes.
ROW = (-0.25, 3.95)
# The size of the dots the eye leaves, and how many moments apart they are.
DOT, APART = 0.045, 2
CREDIT = "Skin and bones: Macaulay and others 2023 · Head: a chicken filmed by Grossi and others 2014 · Neck: Kambic and others 2017 · Steps: Bishop and others 2021 · all CC BY"
OWN = "Worked out from other birds, not a recording of this one · colours chosen · not reviewed by a specialist"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk with its head held still, as tools/bones_steady.py wrote it")
    parser.add_argument("--before", type=Path, default=BEFORE, help="the one with its neck stiff, as tools/bones_chicken.py wrote it")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up walk and spoil a made-up chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a walk that is not the one the table was written with."""
    half = (len(held["eye"]) + 1) // 2
    rest = np.flatnonzero(held["rests"])
    rest = rest[rest < half]
    for name, told in (("eye", "here"), ("stiff_eye", "stiff")):
        if abs(float(np.ptp(held[name][rest, :2], axis=0).max()) - table["still"][told]) > 0.01:
            raise SystemExit("bones steady view: the eye does not stay as the table says")
    if len(held["joints"]) != table["neck"]["lengths"] + 1:
        raise SystemExit("bones steady view: the neck is not the table's")


# The walk.


def page_of(which: str) -> coat.Page:
    """How one of the two walks is put on the page."""
    size = {"side": PAST, "through": CLOSE}
    views = {name: (SIDE, size[name], (HIP[name], low), name == "through") for name, low in GROUND[which].items()}
    return coat.Page("Chicken", views, (*SIDES, 0.0, 5.0), LEFT, SKIN, (*SKIN[:3], 0.28))


def passed(held: Mapping[str, Any], gone: int) -> float:
    """How far to the left of its place the camera stands after so many moments, for the ground to stay still under it: the chicken is staged as if it walked on the spot."""
    far = coat.MILLIMETRES * PAST * float(held["stride"])
    return far * (0.5 * STRIDES - gone / held["moves"].shape[1])


def on_page(held: Mapping[str, Any], places: Any, name: str, k: int, page: coat.Page) -> Any:
    """Places over the ground, ahead, up and to the right, as they are on the page at one moment of the stride: across and up."""
    there = coat.holder(held, name, k, page) @ coat.square(coat.UPRIGHT)
    return (places @ there[:3, :3].T + there[:3, 3])[:, [0, 2]]


def trail(eye: Any, stride: float, gone: int) -> Any:
    """Where the eye has been from the first moment of the film to this one."""
    many = len(eye)
    at = np.arange(0, gone + 1, APART)
    return eye[at % many] + np.outer(at // many, [stride, 0.0, 0.0])


def posts(held: Mapping[str, Any]) -> Any:
    """Where the eye is held, once for each step that goes past."""
    many = len(held["eye"])
    rest = np.flatnonzero(held["rests"])
    runs = np.split(rest, np.flatnonzero(np.diff(rest) > 1) + 1)
    # A hold that goes on over the end of the stride is one and the same.
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == many - 1:
        runs = runs[1:]
    once = np.array([held["eye"][run[-1]] for run in runs])
    return np.concatenate([once + [float(held["stride"]) * n, 0.0, 0.0] for n in range(-1, STRIDES + 1)])


def grounded(held: Mapping[str, Any], name: str, gone: int, aside: float, colour: Any, post: bool, into: Any, page: coat.Page) -> None:
    """The ground with ticks that stay on it, the eye's trail, and the posts."""
    many, stride = held["moves"].shape[1], float(held["stride"])
    k, round_ = gone % many, gone // many
    low = page.views[name][2][1]
    left, right = SIDES[0] + aside, SIDES[1] + aside
    view.bar("Ground", left, right, low - 0.03, low, 29.0, SOFT, into)
    ticks = np.column_stack([stride / coat.MARKS * np.arange(-9, 10), np.full(19, -float(held["sole"])), np.zeros(19)])
    for x, _ in on_page(held, ticks, name, k, page):
        if left < x < right:
            view.bar("Mark", x - 0.012, x + 0.012, low - 0.13, low, 29.0, SOFT, into)
    back = [stride * round_, 0.0, 0.0]
    for n, (x, z) in enumerate(on_page(held, trail(held["eye" if post else "stiff_eye"] if "stiff_eye" in held else held["eye"], stride, gone) - back, name, k, page)):
        if left < x < right:
            view.ball(f"Trail.{n}", (x, -4.0, z), DOT, colour, into)
    if post:
        at = on_page(held, posts(held) - back, name, k, page)
        # Where the walk is gone along with, only the post that the eye is nearest to.
        eye = on_page(held, held["eye"][k : k + 1], name, k, page)[0, 0]
        for x, z in at if name == "side" else at[[np.abs(at[:, 0] - eye).argmin()]]:
            if left < x < right:
                view.bar("Post", x - 0.018, x + 0.018, low, z, 28.0, PALE, into)


# The pictures and the film.


def footed(into: Any, low: float) -> None:
    view.words(CREDIT, LEFT, low + 0.32, 0.125, into, SOFT)
    view.words(OWN, LEFT, low + 0.08, 0.125, into, SOFT)


def said_of(table: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """What is said of each strip."""
    still = table["still"]
    return {
        "before": ("Before: a stiff neck", f"Bones V43. In each hold below, this eye would go {still['stiff']:.0f} mm"),
        "now": ("Now: the head waits for the body", f"Ahead and up the eye stays still while it is held, and is then thrust on. It sways {still['aside'][0]:.0f} mm aside with the body"),
        "begins": ("As a hold begins", "The neck reaches ahead of the body"),
        "ends": ("As it ends", f"The body has come {still['stiff']:.0f} mm on, under the head"),
    }


def holds(held: Mapping[str, Any]) -> tuple[int, int]:
    """The first and the last moment of a hold that lies within the stride."""
    rest = np.flatnonzero(held["rests"])
    runs = np.split(rest, np.flatnonzero(np.diff(rest) > 1) + 1)
    run = max((one for one in runs if one[0] > 0), key=len)
    return int(run[0]), int(run[-1])


def rows_of(which: str, table: Mapping[str, Any], held: Mapping[str, Any], folder: Path) -> dict[int, Path]:
    """The rows of the first picture that show the walk that is open, by their number."""
    page, out, many = page_of(which), {}, held["moves"].shape[1]
    first, last = holds(held) if which == "now" else (0, 0)
    asked = [(0, "side", "before", int(1.62 * many))] if which == "before" else [(1, "side", "now", int(1.62 * many)), (2, "through", "begins", first), (3, "through", "ends", last)]
    for n, name, key, gone in asked:
        bpy.context.scene.frame_set(gone % many + 1)
        ground, words, line = view.group("Row ground"), view.group("Row words"), GROUND[which][name]
        aside = passed(held, gone) if name == "side" else 0.0
        grounded(held, name, gone if name == "side" else gone % many, aside, GREY if which == "before" else ORANGE, which == "now", ground, page)
        head, more = said_of(table)[key]
        view.words(head, LEFT + aside, line + ROW[1] - 0.32, 0.29, words)
        view.words(more, LEFT + aside, line + ROW[1] - 0.6, 0.18, words, SOFT)
        out[n] = folder / f"row-{n}.png"
        above.strip(out[n], (bpy.data.collections["Animal"], ground, words), (SIDES[0] + aside, SIDES[1] + aside, line + ROW[0], line + ROW[1]), SHEET)
        for one in (ground, words):
            for thing in list(one.objects):
                bpy.data.objects.remove(thing, do_unlink=True)
            bpy.data.collections.remove(one)
    return out


def worded(path: Path, lines: list[tuple[str, float, float, Any]], box: tuple[float, float], wide: int) -> Path:
    """A strip with nothing but words: each told by how high it is, how large, and its colour."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    into = view.group("Words")
    for text, z, size, colour in lines:
        view.words(text, LEFT, z, size, into, colour)
    above.strip(path, (into,), (*SIDES, *box), wide)
    return path


def titled(folder: Path) -> tuple[Path, Path]:
    """The strip over the rows of the first picture and the one under them."""
    over = worded(folder / "over.png", [("The chicken holds its head still as it walks", 0.72, 0.5, INK), ("Seen by a camera that stands still. A dot is where the eye was at each moment; a post is where it is held. The steps are the same.", 0.34, 0.185, SOFT)], (0.0, HEAD_HIGH), SHEET)
    under = worded(folder / "under.png", [(CREDIT, 0.32, 0.125, SOFT), (OWN, 0.08, 0.125, SOFT)], (-0.05, FOOT_HIGH - 0.05), SHEET)
    return over, under


def high(strip: str) -> float:
    """How high a strip of the film is, in the page's own units."""
    return (SIDES[1] - SIDES[0]) * STRIPS[strip] / FILM


def still_strips(table: Mapping[str, Any], folder: Path) -> dict[str, Path]:
    """The film's strips that do not change."""
    said, folder = said_of(table), folder / "still"
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "over": worded(folder / "over.png", [("The chicken holds its head still as it walks", high("over") - 0.58, 0.46, INK), (f"{said['before'][0]}. A dot is left where the eye was", 0.28, 0.27, INK)], (0.0, high("over")), FILM),
        "between": worded(folder / "between.png", [(f"{said['now'][0]}", 0.2, 0.27, INK)], (0.0, high("between")), FILM),
        "under": worded(folder / "under.png", [("The same, going along with it, bones showing", 0.2, 0.27, INK)], (0.0, high("under")), FILM),
    }


def foot_of(strip: str) -> float:
    """How far under the ground a strip of the film begins."""
    return 0.68 if strip == "through" else 0.2


def spread(strip: str, held: Mapping[str, Any], every: int = 8) -> tuple[float, float]:
    """How much room a strip of the film has over the skin's highest place and under its lowest, at every so many moments, told from some of its corners."""
    name = "through" if strip == "through" else "side"
    page = page_of("before" if strip == "before" else "now")
    few = slice(None, None, 1 + len(held["points"]) // ENOUGH)
    points, shares, foot = held["points"][few].astype(np.float64), held["shares"][few].astype(np.float64), page.views[name][2][1] - foot_of(strip)
    at = np.concatenate([on_page(held, skin.skinned(points, shares, held["moves"][:, k]), name, k, page)[:, 1] for k in range(0, held["moves"].shape[1], every)])
    return float(foot + high(strip) - at.max()), float(at.min() - foot)


def cut_off(strip: str, held: Mapping[str, Any], every: int = 8) -> bool:
    """Whether the skin goes over the top of a strip of the film, or under its foot, or comes too near to either."""
    return min(spread(strip, held, every)) < ROOM


def walking(strip: str, held: Mapping[str, Any], folder: Path) -> None:
    """Every moment of one of the film's strips, from the scene that is open."""
    if cut_off(strip, held):
        raise SystemExit(f"bones steady view: the chicken does not fit its strip of the film, {strip}")
    which, name = ("before" if strip == "before" else "now"), ("through" if strip == "through" else "side")
    page, many, low = page_of(which), held["moves"].shape[1], GROUND[which][name]
    folder.mkdir(parents=True, exist_ok=True)
    words, ground = view.group(f"{strip} words"), view.group(f"{strip} marks")
    if strip == "through":
        footed(words, low - 0.62)
    scene = bpy.context.scene
    scene.display.render_aa = "8"
    foot = low - foot_of(strip)
    camera = view.side_camera(strip, *SIDES, foot, foot + high(strip), FILM, STRIPS[strip])
    scene.camera, middle = camera, camera.location.x
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM, STRIPS[strip]
    view.only(bpy.data.collections["Animal"], words, ground)
    for gone in range(many * (STRIDES if name == "side" else 1)):
        scene.frame_set(gone % many + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        aside = passed(held, gone) if name == "side" else 0.0
        camera.location.x = middle + aside
        grounded(held, name, gone, aside, GREY if which == "before" else ORANGE, which == "now", ground, page)
        scene.render.filepath = str(folder / f"{gone + 1:04d}.png")
        bpy.ops.render.render(write_still=True)


def joined(folders: Mapping[str, Path], still: Mapping[str, Path], many: int, path: Path) -> Path:
    """All strips one over the other, played about as fast as it walks and then slowly."""
    listed = path.parent / "frames" / "lists"
    listed.mkdir(parents=True, exist_ok=True)
    frames = [gone for times, every in PLAYED for _ in range(times) for gone in range(0, many * STRIDES, every)]
    asked = []
    for strip in STRIPS:
        if strip in still:
            asked += ["-loop", "1", "-framerate", str(RATE), "-t", f"{len(frames) / RATE:.4f}", "-i", str(still[strip])]
            continue
        round_ = many if strip == "through" else many * STRIDES
        one = listed / f"{strip}.txt"
        one.write_text("".join(f"file '{(folders[strip] / f'{gone % round_ + 1:04d}.png').resolve()}'\nduration {1.0 / RATE:.6f}\n" for gone in frames), encoding="utf-8")
        asked += ["-f", "concat", "-safe", "0", "-i", str(one)]
    every = "".join(f"[{n}:v]fps={RATE},format=yuv420p,setsar=1[s{n}];" for n in range(len(STRIPS))) + "".join(f"[s{n}]" for n in range(len(STRIPS)))
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", *asked, "-filter_complex", f"{every}vstack=inputs={len(STRIPS)}:shortest=1[e]", "-map", "[e]", "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )
    return path


# The second picture. Over it, how far the eye has gone against the time, both in steps, in the film and here; under it, how high the eye is held.
WIDE, FIRST, LAST = 9.0, -0.9, 1.75
LOW, TALL = 4.35, 1.32
NEAREST, FURTHEST = 0.9, 1.8
LANE, BEAD = 0.52, 0.07


def across(time: Any) -> Any:
    return WIDE * (np.asarray(time, dtype=float) - FIRST) / (LAST - FIRST)


def up(way: Any) -> Any:
    return LOW + TALL * (np.asarray(way, dtype=float) + 0.9)


def over(high_: Any) -> Any:
    """How far across the lower chart a height of the eye is."""
    return WIDE * (np.asarray(high_, dtype=float) - NEAREST) / (FURTHEST - NEAREST)


def curves(held: Mapping[str, Any]) -> dict[str, tuple[Any, float, Any]]:
    """The two lines of the chart: the ends of each of their pieces, how thick they are and their colour."""
    out = {}
    for name, colour in (("stiff", GREY), ("here", ORANGE)):
        told = held[f"seen.{name}"]
        # One stride is two steps, and the next begins where it ends.
        every = np.concatenate([told + [2.0 * n, 2.0 * n] for n in (-1, 0, 1)])
        every = every[(every[:, 0] >= FIRST) & (every[:, 0] <= LAST)]
        at = np.column_stack([across(every[:, 0]), up(every[:, 1])])
        out[name] = np.stack([at[:-1], at[1:]], axis=1), 0.05, colour
    return out


def lanes(table: Mapping[str, Any]) -> dict[str, tuple[str, list[float], Any]]:
    """The rows of the lower chart: what is said of each, every height in it, and its colour."""
    beside = table["beside"]
    return {
        "photographs": ("Nine chickens, photographed", beside["photographs"]["high"], BLUE),
        "film": ("One chicken, filmed: two holds", beside["film"]["high"], BLUE),
        "here": ("This one", [table["place"]["eye"]["high"]], ORANGE),
        "tipped": ("This one, tipped up as before", [table["tipped"]["eye"]["high"]], GREY),
    }


def marks(table: Mapping[str, Any], held: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every dot of the chart: how far across and how high its middle is, and its colour."""
    out = {f"film.{n}": (float(across(time)), float(up(way)), BLUE) for n, (time, way) in enumerate(held["seen.film"]) if FIRST <= time <= LAST}
    every = lanes(table)
    return out | {f"high.{name}.{n}": (float(over(one)), LANE * (len(every) - 1 - row), colour) for row, (name, (_, highs, colour)) in enumerate(every.items()) for n, one in enumerate(highs)}


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top, film = -3.1, float(up(1.95)), table["film"]
    view.words("The head goes as a living chicken's does", left, top + 1.1, 0.36, into)
    view.words("How far ahead the eye has got, over the ground, as time goes on. Where the line is level the head stands still", left, top + 0.77, 0.175, into, QUIET)
    for x, colour, said in ((0.0, BLUE, "Filmed chicken, each picture"), (3.7, ORANGE, "This one"), (5.7, GREY, "Stiff neck, Bones V43")):
        view.bar("Key", left + x, left + x + 0.32, top + 0.37, top + 0.43, 2.0, colour, into)
        view.words(said, left + x + 0.42, top + 0.34, 0.165, into)
    for way in (0, 1):
        view.bar("Rule", 0.0, WIDE, float(up(way)) - 0.006, float(up(way)) + 0.006, 6.0, coat.GRID, into)
        view.words(("held here", "and here, a step on")[way], -0.2, float(up(way)) - 0.055, 0.155, into, QUIET, "RIGHT")
    for time in (0, 1):
        view.bar("Rule", float(across(time)) - 0.006, float(across(time)) + 0.006, LOW - 0.1, top + 0.05, 6.0, coat.GRID, into)
        view.words("a thrust begins", float(across(time)), LOW - 0.32, 0.155, into, QUIET, "CENTER")
    for name, (ends, thick, colour) in curves(held).items():
        cut.drawn(name, ends, thick, 3.0, colour, into)
    view.words(f"The course was laid on the film's three thrusts, and is {100 * film['off']:.1f}% of a step off. The filmed eye is seen still for {100 * film['seen']:.0f}% of a step, this one for {100 * table['beside']['here']:.0f}%; a tinamou at this speed, {100 * table['beside']['seen']:.0f}%", left, LOW - 0.72, 0.16, into)
    every = lanes(table)
    high_ = LANE * (len(every) - 1)
    view.words("How high the eye is held, in heights of the back", left, high_ + 1.0, 0.3, into)
    view.words("Not fitted: it is where the neck is bent least", left, high_ + 0.68, 0.175, into, QUIET)
    for value in (1.0, 1.2, 1.4, 1.6, 1.8):
        x = float(over(value))
        view.bar("Rule", x - 0.006, x + 0.006, -0.22, high_ + 0.3, 6.0, coat.GRID, into)
        view.words(f"{value:.1f}", x, -0.46, 0.155, into, QUIET, "CENTER")
    for n, (said, _, _) in enumerate(every.values()):
        view.words(said, -0.2, LANE * (len(every) - 1 - n) - 0.055, 0.17, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table, held).items():
        view.ball(name, (x, 0.0, z), BEAD, colour, into)
    view.words("Film: Grossi and others 2014, CC BY · Photographs: Wikimedia Commons, read by eye; their backs are told with the feathers on, this one's without · not reviewed by a specialist", left, -0.85, 0.12, into, QUIET)
    return (left - 0.2, WIDE + 0.5, -1.1, top + 1.6)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its arrays."""
    faults = []

    def flat(name: str, colour: Any) -> Any:
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            return None
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        return np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]

    for name, (x, z, colour) in marks(table, held).items():
        at = flat(name, colour)
        if at is not None and np.abs((at.min(axis=0) + at.max(axis=0)) / 2.0 - [x, z]).max() > 2e-3:
            faults.append(f"{name}: not at its place")
        if not 0.0 <= x <= WIDE:
            faults.append(f"{name}: off the chart")
    for name, (ends, _, colour) in curves(held).items():
        at = flat(name, colour)
        wanted = ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-9].mean(axis=1)
        if at is not None and (len(at) != 4 * len(wanted) or np.abs(at.reshape(-1, 4, 2).mean(axis=1) - wanted).max() > 2e-3):
            faults.append(f"{name}: not along its course")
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
    """A made-up body of three bones whose eye is held for two of its three moments, and the table that goes with it."""
    held = coat.made()
    held["eye"] = np.array([[10.0, 90.0, 0.0], [50.0, 90.0, 1.0], [50.0, 90.0, 1.5]])
    held["stiff_eye"] = np.array([[20.0, 92.0, 0.0], [40.0, 94.0, 1.0], [60.0, 92.0, 1.5]])
    held |= {"rests": np.array([False, True, True]), "joints": np.zeros((3, 3))}
    time = np.linspace(0.0, 2.0, 24, endpoint=False)
    held |= {"seen.film": np.column_stack([time[:8] - 0.5, time[:8] - 0.5]), "seen.here": np.column_stack([time, np.floor(time)]), "seen.stiff": np.column_stack([time, time - 0.5])}
    table = {
        "walk": {"stride": 60.0}, "still": {"here": 0.0, "stiff": 0.0, "aside": [1.0, 1.0]}, "neck": {"lengths": 2}, "film": {"off": 0.01, "seen": 0.4}, "place": {"swing": 0.5, "eye": {"high": 1.4}}, "tipped": {"eye": {"high": 1.5}},
        "beside": {"photographs": {"high": [1.0, 1.3, 1.7]}, "film": {"high": [1.05, 1.1]}, "seen": 0.45, "here": 0.4},
    }  # fmt: skip
    return held, table


def tested() -> dict[str, int]:
    """Stage the made-up walk, spoil the chart and the table one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def failed(said: str) -> None:
        raise SystemExit(f"bones steady view self-test: {said}")

    # The one moment of its first half that it might rest in is the only one asked.
    as_told(table, held)
    changed: list[tuple[dict[str, Any], dict[str, Any]]] = [({**table, "still": {"here": 0.0, "stiff": 1.0}}, held), ({**table, "still": {"here": 1.0, "stiff": 0.0}}, held), ({**table, "neck": {"lengths": 3}}, held)]
    # Of four moments the first two are its first half, and there the eye goes on by forty and by twenty.
    longer = {**held, "eye": np.vstack([held["eye"], held["eye"][:1]]), "stiff_eye": np.vstack([held["stiff_eye"], held["stiff_eye"][:1]]), "rests": np.array([True, True, False, False])}
    as_told({**table, "still": {"here": 40.0, "stiff": 20.0}}, longer)
    changed.append((table, longer))
    for one, two in changed:
        try:
            as_told(one, two)
        except SystemExit:
            noticed += 1
        else:
            failed("another walk's table was taken")
    count, size = 0, coat.MILLIMETRES * PAST
    with tempfile.TemporaryDirectory() as folder:
        for which in GROUND:
            page = page_of(which)
            count += coat.saved(held, Path(folder) / f"{which}.blend", 1, page)
            if list(page.views) != (["side"] if which == "before" else ["side", "through"]):
                failed("a walk is not seen as often as it should be")
            into = view.group("Marks")
            grounded(held, "side", 4, passed(held, 4), ORANGE, which == "now", into, page)
            bpy.context.view_layer.update()
            if ("Post" in bpy.data.objects) != (which == "now"):
                failed("posts stand where no head is held, or none where one is")
            # After four moments there are three dots, at every other one.
            if sum(one.name.startswith("Trail") for one in into.objects) != 3:
                failed("the eye does not leave its dots")
    page = page_of("now")
    place = coat.holder(held, "side", 0, page)[:3, :3] @ coat.UPRIGHT / size
    if np.abs(place - [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]).max() > 1e-9:
        failed("the walk is not seen from its right side")
    # A place on the ground stays where it is for a camera that stands still, through both strides.
    there = [on_page(held, np.array([[35.0 - 60.0 * (gone // 3), 10.0, 0.0]]), "side", gone % 3, page)[0] - [passed(held, gone), 0.0] for gone in range(6)]
    if np.ptp(there, axis=0).max() > 1e-9:
        failed("the camera does not stand still")
    # And the chicken is in the middle of the page halfway.
    if abs(passed(held, 3)) > 1e-9:
        failed("the chicken does not go past the middle of the page")
    if np.abs(trail(held["eye"], 60.0, 5) - [[10.0, 90.0, 0.0], [50.0, 90.0, 1.5], [110.0, 90.0, 1.0]]).max() > 1e-9:
        failed("the eye's trail is not where it was")
    if np.abs(posts(held)[:, 0] - [-10.0, 50.0, 110.0, 170.0]).max() > 1e-9 or holds(held) != (1, 2):
        failed("the posts are not where the head is held")
    # The made-up body is so small that it fits, and ten times as high it does not.
    for strip in ("before", "now", "through"):
        tall = {**held, "points": held["points"] * 10.0}
        if cut_off(strip, held, 1) or not cut_off(strip, tall, 1):
            failed("what does not fit its strip of the film was not noticed")
        noticed += 1
    fresh(table, held)
    if misdrawn(table, held):
        failed(f"a good chart was refused: {misdrawn(table, held)[0]}")
    for name, colour in {"film.2": "#257de0", "high.photographs.1": "#257de0", "high.here.0": "#e8662a", "here": "#e8662a", "stiff": "#8a8578"}.items():
        if np.abs(np.array(bpy.data.objects[name].color) - paint(colour)).max() > 1e-4:
            failed(f"{name} is not in the colour the key gives it")
    # A height of 1.35 is half way between 0.9 and 1.8.
    if abs(float(over(1.35)) - 0.5 * WIDE) > 1e-9 or abs(float(across(0.425)) - 0.5 * WIDE) > 1e-9:
        failed("the chart is not drawn to scale")

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def raised(name: str) -> None:
        bpy.data.objects[name].location.z += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    changes: tuple[Callable[[str], None], ...] = (slid, raised, painted, removed)
    for name in ("film.2", "high.photographs.1", "high.here.0", "here", "stiff"):
        for change in changes:
            fresh(table, held)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                failed(f"{change.__name__} {name} on the chart was not noticed")
            noticed += 1
    far = json.loads(json.dumps(table))
    far["place"]["eye"]["high"] = 1.9
    fresh(far, held)
    if not any("off the chart" in fault for fault in misdrawn(far, held)):
        failed("something off the chart was not noticed")
    return {"corners_held": count, "noticed": noticed + 1}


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
        raise SystemExit("bones steady view: the two walks are not of the same steps")
    walks["before"]["eye"] = walks["now"]["stiff_eye"]
    said: dict[str, Any] = {"corners_held": {}, "pictures": []}
    pieces: dict[int, Path] = {}
    folders = {strip: args.out / "frames" / strip for strip in ("before", "now", "through")}
    for which, held in walks.items():
        said["corners_held"][which] = coat.saved(held, args.out / f"walk-{which}.blend", 8, page_of(which))
        pieces |= rows_of(which, table, held, views)
        if args.film:
            for strip, folder in folders.items():
                if (strip == "before") == (which == "before"):
                    walking(strip, held, folder)
    first, last = titled(views)
    said["pictures"].append(str(above.stacked([first, *(pieces[n] for n in sorted(pieces)), last], views / "steady.png", args.publish / "steady.webp" if args.publish else None)))
    if args.film:
        said["film"] = str(joined(folders, still_strips(table, args.out / "frames"), walks["now"]["moves"].shape[1], args.out / "steady.mp4"))
    group, box = fresh(table, walks["now"])
    faults = misdrawn(table, walks["now"])
    if faults:
        raise SystemExit(f"bones steady view: {faults[0]}")
    step.flat(group, box, views / "proof.png", args.publish / "proof.webp" if args.publish else None)
    said["pictures"].append(str(views / "proof.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
