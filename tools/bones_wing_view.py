"""Draw the chicken folding its wings, and its walk with them half open, as Bones V47 left it, and folded: a scene of each, two pictures and, with --film, a film.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_wing_view.py -- --publish docs/bones/v48 --film

It reads what `tools/bones_wing.py` wrote, and nothing is worked out here.
Every scene is saved, opened again, and its corners held against the arrays.

The film first folds the wings while the chicken stands still, and then has it
walk. Over it, all the while, is the chicken with its wings half open.

The second picture is the folded wing against the dots of the photograph it was
laid by, and how far open and how steep its lengths are against fossil birds
and two mounted skeletons.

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
import bones_steady_view as level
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
TABLE = ROOT / "docs" / "bones" / "v48" / "wing.json"
OUT = ROOT / "build" / "bones" / "v48"
WALK = OUT / "wing.npz"
BLUE, ORANGE, GREY, PALE = level.BLUE, level.ORANGE, level.GREY, level.PALE
LEFT, SIDES = above.LEFT, above.SIDES
# How much larger than a hundredth of life the chicken is, and how each of its views is turned: from its right side, from ahead and over it, and from straight above.
LARGER = 0.84
TURNS = {"side": coat.seen_from(0.0, 0.0), "ahead": coat.seen_from(62.0, 20.0), "over": coat.seen_from(0.0, 90.0)}
# Where its hips are over the page in each view, and how far over the line its ground is: from above, the line of its back is.
PLACES = {"side": (-3.55, 0.3), "ahead": (0.35, 0.62), "over": (3.55, 1.95)}
# The second line of views, seen through, and how much higher on the page it is.
THROUGH = 6.0
RAIL = 1.9
# From ahead the marks on the ground are strips, so long to each side, and are drawn so near to the hips.
NEAR, ASIDE = 190.0, 90.0
# The film's strips from the top: what it shows, and how many dots high it is.
FILM, RATE = 1080, 24
STRIPS = {"title": 150, "before": 372, "between": 62, "now": 372, "under": 62, "through": 372}
# The film's order: how long it waits, folds and waits, in frames, and then how often the stride is gone and how many of its moments each frame goes on by: about as fast as it walks, and then slowly.
WAIT = 14
PLAYED = ((6, 6), (2, 1))
SHEET, HEAD_HIGH, FOOT_HIGH = 1440, 1.3, 0.75
# How far under the ground and over it a strip of the first picture goes, and how much room the skin needs within a strip.
ROW, ROOM = (-0.3, 4.35), 0.04
CREDIT = "Skin and bones: Macaulay and others 2023 · Fold: read from a photograph by Wells and others 2012 · Head, neck and steps: as in Bones V47 · all CC BY"
OWN = "Worked out from other birds, not a recording of this one · colours chosen · not reviewed by a specialist"
# The bones of the right wing.
BONES = ("right.RHumerus", "right.RForearm", "right.RHand")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--walk", type=Path, default=WALK, help="the walks as tools/bones_wing.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up walk and spoil a made-up chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def parted(held: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The three courses that are written one beside the other, each as a walk of its own, with how far apart the marks on the ground are. While the wings are folded the chicken goes nowhere."""
    told = {**held, "apart": float(held["stride"]) / coat.MARKS}
    return {"before": {**told, "moves": held["open"]}, "now": told, "folding": {**told, "moves": held["folding"], "stride": 0.0}}


def opened(held: Mapping[str, Any], k: int) -> tuple[float, float]:
    """How far the right elbow and the right wrist are open at one moment, in degrees."""
    names = [str(one) for one in held["names"]]
    at = [names.index(name) for name in BONES]
    places = [held["moves"][n, k, :3, :3] @ end + held["moves"][n, k, :3, 3] for n, end in [*((n, held["heads"][n]) for n in at), (at[-1], held["tails"][at[-1]])]]
    out = []
    for n in (1, 2):
        one, other = places[n - 1] - places[n], places[n + 1] - places[n]
        out.append(float(np.degrees(np.arccos(one @ other / np.linalg.norm(one) / np.linalg.norm(other)))))
    return out[0], out[1]


def as_told(table: Mapping[str, Any], courses: Mapping[str, Mapping[str, Any]]) -> None:
    """Refuse courses that are not those the table was written with: half open before, folded now, and folding from the one to the other."""
    for which, k, told in (("before", 0, "lay"), ("now", -1, "found"), ("folding", 0, "lay"), ("folding", -1, "found")):
        if max(abs(one - other) for one, other in zip(opened(courses[which], k), table[told]["open"], strict=True)) > 0.05:
            raise SystemExit(f"bones wing view: {which}, the wing is not as far open as the table says")


# The walk.


def page_of(which: str) -> coat.Page:
    """How one of the courses is put on the page: three views on the first line, and, where the wings are folded, two of them again over it, seen through."""
    views = {name: (turn, LARGER, PLACES[name], False) for name, turn in TURNS.items()}
    if which != "before":
        views |= {f"{name} through": (TURNS[name], LARGER, (across, PLACES[name][1] + THROUGH), True) for name, across in (("side", -2.6), ("over", 2.6))}
    return coat.Page("Chicken", views, (*SIDES, 0.0, 5.0), LEFT, SKIN, (*SKIN[:3], 0.28), strips=90.0)


def grounded(held: Mapping[str, Any], k: int, page: coat.Page, through: bool, into: Any) -> None:
    """The ground: a line with ticks where the chicken is seen from its side, and strips where it is seen from ahead. From above there is none, for the line of the back is where the ground would be."""
    for name, (_, _, (across, low), _) in page.views.items():
        if name.endswith("through") != through or name.startswith("over"):
            continue
        # The marks go by with the ground. A chicken that goes nowhere has them where its walk begins.
        place, sole = coat.holder(held, name, k, page), -float(held["sole"])
        gone = float(held["stride"]) * k / held["moves"].shape[1]
        marked = [held["apart"] * n for n in range(-9, 18)]
        if name == "ahead":
            for at in (one for one in marked if abs(one - gone) < NEAR):
                mesh = bpy.data.meshes.new("Strip")
                mesh.from_pydata(([[at + x, y, sole] for x, y in ((-1.2, -ASIDE), (1.2, -ASIDE), (1.2, ASIDE), (-1.2, ASIDE))] @ place[:3, :3].T + place[:3, 3] + [0.0, 6.0, 0.0]).tolist(), [], [(0, 1, 2, 3)])
                thing = bpy.data.objects.new("Strip", mesh)
                thing.color = coat.GRID
                into.objects.link(thing)
            continue
        left, right = across - RAIL, across + RAIL
        view.bar("Ground", left, right, low - 0.03, low, 29.0, SOFT, into)
        for at in marked:
            x = float((place @ [at, 0.0, sole, 1.0])[0])
            if left < x < right:
                view.bar("Mark", x - 0.012, x + 0.012, low - 0.13, low, 29.0, SOFT, into)


# The pictures and the film.


def said_of(table: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """What is said of each strip."""
    (elbow, wrist), (shut, bent), (was, now) = table["lay"]["open"], table["found"]["open"], table["wide"]
    return {
        "before": ("Before: wings half open, as they were scanned", f"Bones V47. Elbow {elbow:.0f} degrees open, wrist {wrist:.0f}. The chicken is {was / 10:.0f} cm wide"),
        "now": ("Now: wings folded", f"Elbow {shut:.0f} degrees open, wrist {bent:.0f}. The chicken is {now / 10:.0f} cm wide, and its steps, neck and head are as they were"),
        "through": ("The same, bones showing", "The upper arm lies along the back, the forearm comes forward under it, and the hand goes back and down"),
    }


def rows_of(which: str, table: Mapping[str, Any], held: Mapping[str, Any], folder: Path) -> dict[int, Path]:
    """The rows of the first picture that show the walk that is open, by their number."""
    page, out, k = page_of(which), {}, held["moves"].shape[1] // 4
    bpy.context.scene.frame_set(k + 1)
    for n, key in [(0, "before")] if which == "before" else [(1, "now"), (2, "through")]:
        through = key == "through"
        ground, words, line = view.group("Row ground"), view.group("Row words"), THROUGH if through else 0.0
        grounded(held, k, page, through, ground)
        head, more = said_of(table)[key]
        view.words(head, LEFT, line + ROW[1] - 0.34, 0.29, words)
        view.words(more, LEFT, line + ROW[1] - 0.62, 0.17, words, SOFT)
        out[n] = folder / f"row-{n}.png"
        above.strip(out[n], (bpy.data.collections["Animal"], ground, words), (*SIDES, line + ROW[0], line + ROW[1]), SHEET)
        emptied(ground, words)
    return out


def emptied(*groups: Any) -> None:
    for one in groups:
        for thing in list(one.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        bpy.data.collections.remove(one)


def titled(folder: Path) -> tuple[Path, Path]:
    """The strip over the rows of the first picture and the one under them."""
    over = level.worded(folder / "over.png", [("The chicken folds its wings", 0.72, 0.5, INK), ("Each closes on the elbow and the wrist it has, and lies as a photographed living chicken's does. Seen from the side, from ahead and from above.", 0.34, 0.172, SOFT)], (0.0, HEAD_HIGH), SHEET)
    under = level.worded(folder / "under.png", [(CREDIT, 0.32, 0.125, SOFT), (OWN, 0.08, 0.125, SOFT)], (-0.05, FOOT_HIGH - 0.05), SHEET)
    return over, under


def high(strip: str) -> float:
    """How high a strip of the film is, in the page's own units."""
    return (SIDES[1] - SIDES[0]) * STRIPS[strip] / FILM


def still_strips(folder: Path) -> dict[str, Path]:
    """The film's strips that do not change."""
    folder = folder / "still"
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "title": level.worded(folder / "title.png", [("The chicken folds its wings", high("title") - 0.58, 0.46, INK), ("Before: half open, as they were scanned", 0.28, 0.27, INK)], (0.0, high("title")), FILM),
        "between": level.worded(folder / "between.png", [("Now: folded, as a photographed chicken's are", 0.2, 0.27, INK)], (0.0, high("between")), FILM),
        "under": level.worded(folder / "under.png", [("The same, bones showing", 0.2, 0.27, INK)], (0.0, high("under")), FILM),
    }


def foot_of(strip: str) -> float:
    """How high on the page a strip of the film begins."""
    return THROUGH - 0.62 if strip == "through" else -0.1


def spread(strip: str, which: str, held: Mapping[str, Any], every: int = 8) -> float:
    """The least room that a strip of the film has round the skin, over it, under it and at its sides, at every so many moments, told from some of its corners."""
    page = page_of(which)
    few = slice(None, None, 1 + len(held["points"]) // level.ENOUGH)
    points, shares, foot, least = held["points"][few].astype(np.float64), held["shares"][few].astype(np.float64), foot_of(strip), np.inf
    for name in (name for name in page.views if name.endswith("through") == (strip == "through")):
        for k in range(0, held["moves"].shape[1], every):
            at = level.on_page(held, skin.skinned(points, shares, held["moves"][:, k]), name, k, page)
            least = min(least, foot + high(strip) - at[:, 1].max(), at[:, 1].min() - foot, at[:, 0].min() - SIDES[0], SIDES[1] - at[:, 0].max())
    return float(least)


def walking(strip: str, which: str, held: Mapping[str, Any], folder: Path) -> None:
    """Every moment of one of the film's strips, from the scene that is open."""
    room = spread(strip, which, held)
    if room < ROOM:
        raise SystemExit(f"bones wing view: the chicken does not fit its strip of the film, {strip} {which}: {room:.2f}")
    page, foot = page_of(which), foot_of(strip)
    folder.mkdir(parents=True, exist_ok=True)
    words, scene = view.group(f"{strip} words"), bpy.context.scene
    if strip == "through":
        view.words(CREDIT, LEFT, foot + 0.32, 0.125, words, SOFT)
        view.words(OWN, LEFT, foot + 0.08, 0.125, words, SOFT)
    scene.display.render_aa = "8"
    camera = view.side_camera(strip, *SIDES, foot, foot + high(strip), FILM, STRIPS[strip])
    for k in range(held["moves"].shape[1]):
        scene.frame_set(k + 1)
        ground = view.group("Film ground")
        grounded(held, k, page, strip == "through", ground)
        view.only(bpy.data.collections["Animal"], words, ground)
        view.draw(folder / f"{k + 1:04d}.png", camera, FILM, STRIPS[strip])
        emptied(ground)
    emptied(words)


def order(walked: int, steps: int) -> list[tuple[str, int, int]]:
    """The film frame by frame: which course the lower strips show and at which moment, and at which moment the upper one is."""
    fold = [("folding", k, 0) for k in [0] * WAIT + list(range(steps)) + [steps - 1] * WAIT]
    return fold + [("now", k, k) for times, every in PLAYED for _ in range(times) for k in range(0, walked, every)]


def joined(folders: Path, unmoved: Mapping[str, Path], frames: list[tuple[str, int, int]], path: Path) -> Path:
    """All strips one over the other."""
    asked = []
    for strip in STRIPS:
        if strip in unmoved:
            asked += ["-loop", "1", "-framerate", str(RATE), "-t", f"{len(frames) / RATE:.4f}", "-i", str(unmoved[strip])]
            continue
        one = folders / f"{strip}.txt"
        of = [folders / "before" / "before" / f"{first + 1:04d}.png" if strip == "before" else folders / strip / which / f"{k + 1:04d}.png" for which, k, first in frames]
        one.write_text("".join(f"file '{each.resolve()}'\nduration {1.0 / RATE:.6f}\n" for each in of), encoding="utf-8")
        asked += ["-f", "concat", "-safe", "0", "-i", str(one)]
    every = "".join(f"[{n}:v]fps={RATE},format=yuv420p,setsar=1[s{n}];" for n in range(len(STRIPS))) + "".join(f"[s{n}]" for n in range(len(STRIPS)))
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", *asked, "-filter_complex", f"{every}vstack=inputs={len(STRIPS)}:shortest=1[e]", "-map", "[e]", "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )
    return path


# The second picture. Over it, the folded wing as the photograph sees it, in millimetres from the near elbow; under it, how far open and how steep its lengths are.
SCALE, MIDDLE, LOW = 0.062, (0.6, 7.55), 0.0
WIDE, MOST = 7.6, 80.0
# How large this wing's dots are, and the others', which show round one that lies on them.
LANE, BEAD, HALO = 0.56, 0.075, 0.125


def put(at: Any) -> tuple[float, float]:
    """Where a place of the wing is on the chart, told in millimetres from the elbow, towards the head and up."""
    return float(MIDDLE[0] + SCALE * at[0]), float(MIDDLE[1] + SCALE * at[1])


def over(degrees: float) -> float:
    """How far across the lower chart an angle is."""
    return WIDE * degrees / MOST


def lanes(table: Mapping[str, Any]) -> list[tuple[str, str, list[float], float]]:
    """The rows of the lower chart: its name, what is said of it, what others have, and what this wing has."""
    beside, (elbow, wrist) = table["beside"], table["found"]["open"]
    mounts = list(beside["mounts"].values())
    return [
        ("elbow", "Elbow, how far open", [beside["fossils"]["elbow"]], elbow),
        ("wrist", "Wrist, how far open", [beside["fossils"]["wrist"]], wrist),
        ("arm", "Upper arm, rising behind", [one["upper arm"] for one in mounts], beside["here"]["upper arm"]),
        ("forearm", "Forearm, falling ahead", [one["forearm"] for one in mounts], beside["here"]["forearm"]),
        ("hand", "Hand, falling behind", [one["hand"] for one in mounts], beside["here"]["hand"]),
    ]


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every dot of the chart: how far across and how high its middle is, and its colour."""
    seen, here = table["picture"]["photograph"], table["picture"]["here"]
    out = {f"photograph.{name}": (*put(seen[name]), BLUE) for name in ("wrist", "tip")} | {f"here.{name}": (*put(here[name]), ORANGE) for name in ("shoulder", "wrist", "tip")}
    out["here.elbow"] = (*put((0.0, 0.0)), ORANGE)
    every = lanes(table)
    for row, (name, _, others, own) in enumerate(every):
        line = LOW + LANE * (len(every) - 1 - row)
        out |= {f"{name}.other.{n}": (over(one), line, GREY) for n, one in enumerate(others)} | {f"{name}.here": (over(own), line, ORANGE)}
    return out


def course(table: Mapping[str, Any]) -> Any:
    """The wing's three lengths on the chart, by the ends of each."""
    here = table["picture"]["here"]
    at = np.array([put(here["shoulder"]), put((0.0, 0.0)), put(here["wrist"]), put(here["tip"])])
    return np.stack([at[:-1], at[1:]], axis=1)


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top, found, shaken = -3.1, 9.15, table["found"], table["shaken"]
    view.words("The folded wing, against the photograph", left, top, 0.36, into)
    view.words(f"The right wing's bones as the camera saw them, the head to the right. They are {found['off']:.1f} mm off the photograph's dots, which is how it was laid", left, top - 0.33, 0.165, into, QUIET)
    for x, colour, said in ((0.0, BLUE, "Photographed living chicken"), (3.5, ORANGE, "This one")):
        view.ball("Key", (left + x + 0.1, 0.0, top - 0.68), HALO if colour == BLUE else BEAD, colour, into)
        view.words(said, left + x + 0.3, top - 0.74, 0.165, into)
    cut.drawn("wing", course(table), 0.06, 3.0, ORANGE, into)
    for name, said, (x, z), side in (("shoulder", "shoulder", (0.2, 0.0), "LEFT"), ("elbow", "elbow", (-0.25, 0.0), "RIGHT"), ("wrist", "wrist", (0.25, -0.05), "LEFT"), ("tip", "tip of the hand", (-0.25, -0.1), "RIGHT")):
        at = put(table["picture"]["here"].get(name, (0.0, 0.0)))
        view.words(said, at[0] + x, at[1] + z - 0.05, 0.165, into, QUIET, side)
    bar = MIDDLE[0] + 4.6
    view.bar("Length", bar, bar + 20.0 * SCALE, 4.6, 4.63, 2.0, INK, into)
    view.words("2 cm", bar + 10.0 * SCALE, 4.38, 0.155, into, QUIET, "CENTER")
    every = lanes(table)
    high_ = LOW + LANE * (len(every) - 1)
    view.words("And against what it was not laid by", left, high_ + 1.35, 0.3, into)
    view.words("In degrees. The upper arm agrees with both skeletons; the forearm is steeper than in either, and the hand flatter", left, high_ + 1.05, 0.165, into, QUIET)
    for x, colour, said in ((0.0, GREY, "Fossil birds, the middle of 35 (elbow, wrist); two mounted chicken skeletons (the rest)"), (7.6, ORANGE, "This one")):
        view.ball("Key", (left + x + 0.1, 0.0, high_ + 0.73), HALO if colour == GREY else BEAD, colour, into)
        view.words(said, left + x + 0.3, high_ + 0.67, 0.165, into)
    for value in range(0, int(MOST) + 1, 20):
        x = over(value)
        view.bar("Rule", x - 0.006, x + 0.006, LOW - 0.25, high_ + 0.3, 6.0, coat.GRID, into)
        view.words(f"{value}", x, LOW - 0.5, 0.155, into, QUIET, "CENTER")
    for n, (_, said, _, _) in enumerate(every):
        view.words(said, -0.2, LOW + LANE * (len(every) - 1 - n) - 0.055, 0.17, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table).items():
        view.ball(name, (x, -1.0 if colour == ORANGE else 0.0, z), BEAD if colour == ORANGE else HALO, colour, into)
    view.words(f"Were each of the photograph's dots {shaken['by']:.0f} of its dots off, the elbow would come out {shaken['elbow'][1]:.0f} degrees otherwise and the wrist {shaken['wrist'][1]:.0f}", left, LOW - 0.86, 0.15, into, QUIET)
    view.words("Photograph: Wells and others 2012 · Fossils: Uno and Hirasawa 2023 · Skeletons: Wikimedia Commons, read by eye · not reviewed by a specialist", left, LOW - 1.14, 0.12, into, QUIET)
    return (left - 0.2, WIDE + 0.5, LOW - 1.35, top + 0.5)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table."""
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
    at, wanted = flat("wing", ORANGE), course(table).mean(axis=1)
    if at is not None and (len(at) != 4 * len(wanted) or np.abs(at.reshape(-1, 4, 2).mean(axis=1) - wanted).max() > 2e-3):
        faults.append("wing: not along its course")
    return faults


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """A made-up body whose three bones are a wing, half open, folded, and folding from the one to the other, and the table that goes with it."""
    held = coat.made()
    joints = np.array([[0.0, 60.0, 0.0], [0.0, 60.0, 60.0], [0.0, 120.0, 60.0], [0.0, 120.0, 120.0]])

    def about(point: Any, degrees: float) -> Any:
        """A turn about the way ahead in the scan, the one the made-up wing lies square to."""
        a, out = np.radians(degrees), np.eye(4)
        out[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        out[:3, 3] = point - out[:3, :3] @ point
        return out

    def course_of(shares: Any) -> Any:
        every = []
        for share in shares:
            fore = about(joints[1], -40.0 * share)
            every.append([np.eye(4), fore, fore @ about(joints[2], 30.0 * share)])
        return np.moveaxis(np.array(every), 0, 1)

    held |= {"names": np.array(BONES), "heads": joints[:3], "tails": joints[1:], "parents": np.array([-1, 0, 1])}
    held |= {"open": course_of([0.0, 0.0, 0.0]), "moves": course_of([1.0, 1.0, 1.0]), "folding": course_of([0.0, 0.5, 1.0]), "stride": 60.0}
    picture = {"wrist": [30.0, -28.0], "tip": [-9.0, -52.0], "far elbow": -23.0, "back": 6.0}
    table = {
        "lay": {"open": [90.0, 90.0]}, "found": {"open": [50.0, 60.0], "off": 0.3}, "wide": [300.0, 130.0], "picture": {"photograph": picture, "here": {**picture, "tip": [-8.0, -51.0], "shoulder": [64.0, -16.0]}}, "shaken": {"by": 5.0, "elbow": [39.0, 3.0], "wrist": [59.0, 4.0]},
        "beside": {"fossils": {"elbow": 31.0, "wrist": 52.0}, "mounts": {"one": {"upper arm": 8.0, "forearm": 12.0, "hand": 36.0}, "other": {"upper arm": 11.0, "forearm": 17.0, "hand": 54.0}}, "here": {"upper arm": 8.0, "forearm": 37.0, "hand": 23.0}},
    }  # fmt: skip
    return held, table


def tested() -> dict[str, int]:
    """Stage the made-up walk, spoil the chart and the table one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    courses, noticed = parted(held), 0

    def failed(said: str) -> None:
        raise SystemExit(f"bones wing view self-test: {said}")

    as_told(table, courses)
    if max(abs(one - other) for one, other in zip(opened(courses["folding"], 1), (70.0, 75.0), strict=True)) > 1e-6:
        failed("half way, the made-up wing is not half folded")
    for wrong, other in (
        ({**table, "lay": {"open": [91.0, 90.0]}}, courses),
        ({**table, "found": {**table["found"], "open": [50.0, 61.0]}}, courses),
        (table, {**courses, "before": courses["now"]}),
        (table, {**courses, "now": courses["before"]}),
        (table, {**courses, "folding": courses["now"]}),
        (table, {**courses, "folding": courses["before"]}),
    ):
        try:
            as_told(wrong, other)
        except SystemExit:
            noticed += 1
        else:
            failed("another wing's table was taken")
    count = 0
    with tempfile.TemporaryDirectory() as folder:
        for which, one in courses.items():
            page = page_of(which)
            count += coat.saved(one, Path(folder) / f"{which}.blend", 1, page)
            if len(page.views) != (3 if which == "before" else 5):
                failed("a walk is not seen as often as it should be")
            into = view.group("Marks")
            grounded(one, 1, page, False, into)
            if not any(thing.name.startswith("Strip") for thing in into.objects) or sum(thing.name.startswith("Ground") for thing in into.objects) != 1:
                failed("the ground is not under the walk")
    # The side is seen with the head to the right and the back up; from above the animal's own right is down on the page.
    for name, wanted in (("side", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), ("over", [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])):
        if np.abs((TURNS[name] @ coat.UPRIGHT)[[0, 2]] - wanted).max() > 1e-9:
            failed(f"the walk is not seen as it should be: {name}")
    # The place on the ground that a mark is at goes back by a third of the stride in each of three moments.
    page = page_of("now")
    there = [level.on_page(courses["now"], np.array([[20.0, 0.0, 0.0]]), "side", k, page)[0, 0] for k in range(3)]
    if np.abs(np.diff(there) + 20.0 * coat.MILLIMETRES * LARGER).max() > 1e-9:
        failed("the ground does not go by as the chicken walks")
    # While the wings are folded it goes nowhere, and its marks are as far apart as when it walks.
    if np.abs(coat.holder(courses["folding"], "side", 2, page) - coat.holder(courses["folding"], "side", 0, page)).max() > 0.0 or courses["folding"]["apart"] != 20.0:
        failed("the chicken does not stand still while its wings are folded")
    for strip, which in (("before", "before"), ("now", "now"), ("through", "now"), ("now", "folding")):
        # One is too tall, and one is no taller than it was but too far back.
        tall, back = ({**courses[which], "points": held["points"] * large - np.array([far, 0.0, 0.0])} for large, far in ((10.0, 0.0), (1.0, 500.0)))
        if spread(strip, which, courses[which], 1) < ROOM or spread(strip, which, tall, 1) >= ROOM or spread(strip, which, back, 1) >= ROOM:
            failed("what does not fit its strip of the film was not noticed")
        noticed += 2
    with tempfile.TemporaryDirectory() as folder:
        try:
            walking("now", "now", {**courses["now"], "points": held["points"] * 10.0}, Path(folder))
        except SystemExit:
            noticed += 1
        else:
            failed("a film was drawn of a chicken that does not fit in it")
    frames = order(96, 48)
    if frames[: WAIT + 2] != [("folding", 0, 0)] * (WAIT + 1) + [("folding", 1, 0)] or frames[48 + 2 * WAIT] != ("now", 0, 0) or frames[49 + 2 * WAIT] != ("now", 6, 6) or any(k != first for which, k, first in frames if which == "now"):
        failed("the film is not in its order")
    fresh(table)
    if misdrawn(table):
        failed(f"a good chart was refused: {misdrawn(table)[0]}")
    for name, colour in {"photograph.wrist": "#257de0", "elbow.other.0": "#8a8578", "hand.other.1": "#8a8578", "hand.here": "#e8662a", "wing": "#e8662a"}.items():
        if np.abs(np.array(bpy.data.objects[name].color) - paint(colour)).max() > 1e-4:
            failed(f"{name} is not in the colour the key gives it")
    if abs(over(40.0) - 0.5 * WIDE) > 1e-9 or np.abs(np.subtract(put((10.0, 0.0)), put((0.0, 10.0))) - [10.0 * SCALE, -10.0 * SCALE]).max() > 1e-9:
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
    for name in ("photograph.tip", "here.shoulder", "here.elbow", "wrist.other.0", "forearm.here", "wing"):
        for change in changes:
            fresh(table)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table):
                failed(f"{change.__name__} {name} on the chart was not noticed")
            noticed += 1
    far = json.loads(json.dumps(table))
    far["beside"]["here"]["forearm"] = 81.0
    fresh(far)
    if not any("off the chart" in fault for fault in misdrawn(far)):
        failed("something off the chart was not noticed")
    return {"corners_held": count, "noticed": noticed + 1}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views, frames = args.out / "views", args.out / "frames"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.walk, allow_pickle=False) as one:
        courses = parted({name: one[name] for name in one.files})
    as_told(table, courses)
    said: dict[str, Any] = {"corners_held": {}, "pictures": []}
    pieces: dict[int, Path] = {}
    for which, held in courses.items():
        if which == "folding" and not args.film:
            continue
        said["corners_held"][which] = coat.saved(held, args.out / f"walk-{which}.blend" if which != "folding" else args.out / "folding.blend", 8, page_of(which))
        if which != "folding":
            pieces |= rows_of(which, table, held, views)
        if args.film:
            for strip in ("before",) if which == "before" else ("now", "through"):
                walking(strip, which, held, frames / strip / which)
    first, last = titled(views)
    said["pictures"].append(str(above.stacked([first, *(pieces[n] for n in sorted(pieces)), last], views / "wing.png", args.publish / "wing.webp" if args.publish else None)))
    if args.film:
        said["film"] = str(joined(frames, still_strips(frames), order(courses["now"]["moves"].shape[1], courses["folding"]["moves"].shape[1]), args.out / "wing.mp4"))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones wing view: {faults[0]}")
    step.flat(group, box, views / "proof.png", args.publish / "proof.webp" if args.publish else None)
    said["pictures"].append(str(views / "proof.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
