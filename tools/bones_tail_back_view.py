"""Draw the alligator's tail bones as published, as Bones V39 had them and put back as they lay: a scene, three pictures and, with --film, the bones going back and the walk beside Bones V39's.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_tail_back_view.py -- --publish docs/bones/v44 --film

It reads what `tools/bones_tail_back.py` and, for the film, what
`tools/bones_coat.py` wrote, and nothing is worked out here. In the film each
length goes from where it was published to where it lay, turning about its
front end on the one before it. The way between is drawn and not measured.
Then the two walks are shown one over the other at the same moments. Every
scene is saved, opened again, and its corners held against the arrays.

The second picture is the joint of trunk and tail close by, before and after.
The third is how far the place each length was given stands out from
all others, for the alligator and for the caiman whose answer is known, and
how high in the tail the bones lie.

`--self-test` stages a made-up tail, spoils the saved scene and the chart and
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
import bones_mend_view as mend
import bones_recorded_view as step
import bones_tailor_view as cut
import bones_view as view
import bpy
import numpy as np
from bones_mend_view import Thing
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import BONE, INK, SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v44" / "tail.json"
OUT = ROOT / "build" / "bones" / "v44"
TAIL, WALK = OUT / "tail.npz", OUT / "coat.npz"
BLUE, PALE, ORANGE, GREY = paint("#257de0"), paint("#a9c8ee"), paint("#e8662a"), paint("#8a8578")
CLEAR = coat.CLEAR
# From the scan's axes, to its left, up and headwards, to Blender's. From its right side the head is on the right; from above its right side is down the page.
SEEN = {"side": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), "above": np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])}
MIDDLE, SIZE = np.array([-6.0, -57.0, -492.0]), 0.0178
LEFT = -5.5
SHEETS, BOX = (1440, 2222), (-5.7, 5.7, -0.45, 17.14)
# How high the words over each state of the tail are, and how far under them its middle is, each way it is seen.
ROWS = {"published": 15.25, "was": 10.3, "back": 5.35}
UNDER = {"side": 1.3, "above": 3.25}
# The joint of trunk and tail close by, from its right side: the middle of it in the scan, how large it is drawn, and how high the words over each state are.
CLOSE_MIDDLE, CLOSE = np.array([0.0, -64.0, -257.0]), 0.06
CLOSE_ROWS, CLOSE_UNDER = {"was": 12.45, "back": 6.45}, 3.05
CLOSE_SHEETS, CLOSE_BOX = (1440, 1806), (-5.7, 5.7, -0.45, 13.85)
# The film: how long it stands as published, goes back and lies as it lay, in moments, and then how often the stride is played.
STANDS, GOES, LIES, TIMES = 30, 84, 48, 5
RATE = 24
LAST = STANDS + GOES + LIES - 1
MOMENTS = (0, STANDS + 20, STANDS + 50, LAST)
FILM, FILM_BOX = (1080, 1080), (-5.7, 5.7, -0.5, 10.9)
FILM_AT = {"side": 7.55, "above": 4.95}
# The two walks, one over the other: how many dots high each is, and how high in it the ground is.
WALKS = {"was": (600, 1.05), "back": (480, 1.15)}
LARGER, HIP = 1.33, 2.4
TRUNK = "trunk"
SAID = {
    "published": ("As published", "The scan's authors set the tail's bones straight, to weigh it. The skin was left as it lay."),
    "was": ("As Bones V39 had them", "Laid in the skin by the line of the tail and a guess at how high in it they lie."),
    "back": ("As they lay in the scanner", "Put back by the scan's own grid and by the corners two lengths share where they were cut. The skin was not asked."),
}
CREDIT = "Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · changed: the tail's bones turned back"
OWN = "Six lengths, as the authors cut them, in two blues · colours chosen · not reviewed by a specialist"
WALK_CREDIT = "Skin and bones: Macaulay and others 2023, CC BY 4.0 · Walk: Iijima and others 2021 and 2025, figshare 16669747 and 28485011, CC BY 4.0"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--tail", type=Path, default=TAIL, help="the tail as tools/bones_tail_back.py wrote it")
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk with the tail put back, from the same tool")
    parser.add_argument("--before", type=Path, default=coat.COAT, help="Bones V39's walk, as tools/bones_coat.py wrote it")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up tail, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.


def gone_back(moment: int) -> float:
    """How far the lengths have gone back at a moment of the film: slowly at both ends."""
    along = min(1.0, max(0.0, (moment - STANDS) / GOES))
    return along * along * (3.0 - 2.0 * along)


def page(seen: str, up: float, size: float = SIZE, middle: Any = MIDDLE) -> Any:
    """From the scan to the page, one way it is seen, with the middle of what is drawn so high."""
    out = np.eye(4)
    out[:3, :3] = size * SEEN[seen]
    out[:3, 3] = [0.0, 0.0, up] - out[:3, :3] @ middle
    return out


def chain(held: Mapping[str, Any]) -> dict[str, Any]:
    """The lengths as `bones_mend_view.on_the_way` asks for pieces: each on the one before it, turning about its front end."""
    names = [str(one) for one in held["names"]]
    at = np.tile(np.eye(4), (len(names) + 1, 1, 1))
    at[1:, :3, :3], at[1:, :3, 3] = held["turns"], held["moves"]
    return {"pieces": np.array([TRUNK, *names]), "onto": np.array(["", TRUNK, *names[:-1]]), "at": at, "pivot": np.concatenate([np.zeros((1, 3)), held["fronts"]])}


def things(held: Mapping[str, Any]) -> dict[str, Thing]:
    """All there is in the scene of the tail."""
    out: dict[str, Thing] = {}
    linked, ways = chain(held), {}
    whole, trunk = (held["skin.points"], held["skin.faces"]), (held["trunk.points"], held["trunk.faces"])

    def way(moment: int) -> dict[str, Any]:
        if moment not in ways:
            ways[moment] = mend.on_the_way(linked, gone_back(moment))
        return ways[moment]

    def still(at: Any) -> Callable[[int], Any]:
        return lambda _: at

    for n, name in enumerate(str(one) for one in held["names"]):
        good = held["length"] == n
        faces = (np.cumsum(good) - 1)[held["faces"][good[held["faces"][:, 0]]]]
        colour = PALE if n % 2 else BLUE
        for state, high in ROWS.items():
            points = held[state][good]
            if n == 0 and state in CLOSE_ROWS:
                near = still(page("side", CLOSE_ROWS[state] - CLOSE_UNDER, CLOSE, CLOSE_MIDDLE))
                out[f"close.{state}.{name}"], out[f"close.{state}.{TRUNK}"] = Thing(points, faces, colour, "Close", near), Thing(*trunk, BONE, "Close", near)
            for seen in SEEN:
                out[f"{state}.{seen}.{name}"] = Thing(points, faces, colour, "Stills", still(page(seen, high - UNDER[seen])))
                if state == "published":
                    out[f"film.{seen}.{name}"] = Thing(points, faces, colour, "Film", lambda moment, seen=seen, name=name: page(seen, FILM_AT[seen]) @ way(moment)[name], (0, 1, 2, 3))
    for seen in SEEN:
        out[f"film.{seen}.{TRUNK}"] = Thing(*trunk, BONE, "Film", still(page(seen, FILM_AT[seen])), (0, 1, 2, 3))
        out[f"film.{seen}.skin"] = Thing(*whole, CLEAR, "Film", still(page(seen, FILM_AT[seen])), (0, 1, 2, 3), True)
        for state, high in ROWS.items():
            out[f"{state}.{seen}.{TRUNK}"] = Thing(*trunk, BONE, "Stills", still(page(seen, high - UNDER[seen])))
            out[f"{state}.{seen}.skin"] = Thing(*whole, CLEAR, "Stills", still(page(seen, high - UNDER[seen])), None, True)
    return out


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse a tail that is not the one the table drawn beside it was written with."""
    if [str(one) for one in held["names"]] != list(table["lengths"]):
        raise SystemExit("bones tail back view: the lengths are not the table's")
    for n, (name, one) in enumerate(table["lengths"].items()):
        good, turn = held["length"] == n, held["turns"][n]
        back = held["published"][good] @ turn.T + held["moves"][n]
        if good.sum() != one["corners"] or np.abs(back - held["back"][good]).max() > 1e-3:
            raise SystemExit(f"bones tail back view: {name} does not go where it is told to")
        turned = math.degrees(math.acos(min(1.0, max(-1.0, (float(np.trace(turn)) - 1.0) / 2.0))))
        if abs(turned - one["turned"]) > 0.02 or abs(float(np.linalg.norm(held["was"][good] - held["back"][good], axis=1).mean()) - one["was"]["off"]) > 0.02:
            raise SystemExit(f"bones tail back view: {name} is not as far off or as turned as the table says")


# The pages.


def footed(into: Any, credit: str = CREDIT, own: str = OWN) -> None:
    view.words(credit, LEFT, 0.05, 0.135, into, SOFT)
    view.words(own, LEFT, -0.2, 0.135, into, SOFT)


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words of the first picture."""
    view.words("The alligator's tail bones, back where they lay", LEFT, 16.45, 0.5, into)
    view.words("The hind end of a scanned alligator, its skin made clear, from its right side and from above. The head is to the right.", LEFT, 16.08, 0.2, into, SOFT)
    for state, z in ROWS.items():
        said, more = SAID[state]
        view.words(said, LEFT, z, 0.29, into)
        view.words(more, LEFT, z - 0.3, 0.18, into, SOFT)
        view.words(f"{100 * table['out'][state]:.{1 if table['out'][state] > 0.1 else 2}f}% outside the skin", 5.5, z, 0.21, into, INK, "RIGHT")
    footed(into)


def lettered_close(table: Mapping[str, Any], into: Any) -> None:
    """The words of the second picture."""
    view.words("The step behind the hip is gone", LEFT, 13.15, 0.5, into)
    for state, said, more in (
        ("was", "As this project had it until now", "The tail begins too low, and the vertebra that the cut goes through is in two halves."),
        ("back", "As it lay in the scanner", f"The tail begins {table['file']['moved'][1]:.1f} mm higher, and the vertebra is whole."),
    ):
        view.words(said, LEFT, CLOSE_ROWS[state], 0.29, into)
        view.words(more, LEFT, CLOSE_ROWS[state] - 0.32, 0.2, into, SOFT)
    footed(into, CREDIT, "The trunk in bone, the first length of the tail in blue, from the right side · colours chosen · not reviewed by a specialist")


def lettered_film(table: Mapping[str, Any], into: Any) -> list[Any]:
    """The words of the film's first part, and the line that goes with each stretch of it."""
    view.words("Putting an alligator's tail bones back", LEFT, 10.2, 0.5, into)
    lines = []
    for said in ("As published: the authors set the bones straight", "Each length goes back to its place in the scan", f"As they lay: {100 * table['out']['back']:.2f}% of the bones' points are outside the skin"):
        view.words(said, LEFT, 9.65, 0.29, into)
        lines.append(into.objects[-1])
    view.words("From its right side", LEFT, 8.75, 0.19, into, SOFT)
    view.words("From above", LEFT, 6.2, 0.19, into, SOFT)
    view.words("The scan is made of small blocks, and the surfaces made from it have their corners on the blocks' edges.", LEFT, 2.95, 0.2, into)
    view.words("That grid tells how each length was turned. The corners that two lengths share along the cut between", LEFT, 2.63, 0.2, into)
    view.words("them tell where it lay. The skin was not used, so it can judge.", LEFT, 2.31, 0.2, into)
    view.words(f"The place used in this project until now was {min(one['was']['off'] for one in table['lengths'].values()):.0f} to {max(one['was']['off'] for one in table['lengths'].values()):.0f} mm off.", LEFT, 1.83, 0.2, into)
    footed(into, CREDIT, f"The way between the two is drawn, not measured · {OWN}")
    return lines


def drawn_over(folder: Path, k: int) -> None:
    scene = bpy.context.scene
    scene.render.filepath = str(folder / f"{k + 1:04d}.png")
    bpy.ops.render.render(write_still=True)


def readied(folder: Path, box: tuple[float, float, float, float], size: tuple[int, int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *box, *size)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = size


def going_back(table: Mapping[str, Any], folder: Path) -> None:
    """The film's first part, from the scene that is open."""
    words = view.group("Film words")
    lines = lettered_film(table, words)
    view.only(bpy.data.collections["Film"], words)
    readied(folder, FILM_BOX, FILM)
    for moment in range(LAST + 1):
        bpy.context.scene.frame_set(moment + 1)
        part = (moment >= STANDS) + (moment >= STANDS + GOES)
        for n, line in enumerate(lines):
            line.hide_render = n != part
        drawn_over(folder, moment)


def walk_page(which: str) -> coat.Page:
    """How one of the two walks is put on its own strip of the film."""
    high, ground = WALKS[which]
    wide = FILM_BOX[1] - FILM_BOX[0]
    return coat.Page("Alligator", {"tail": (coat.seen_from(0.0, 0.0), LARGER, (HIP, ground), True)}, (FILM_BOX[0], FILM_BOX[1], 0.0, wide * high / FILM[0]), LEFT, coat.SKIN, CLEAR)


def walking(table: Mapping[str, Any], held: Mapping[str, Any], which: str, out: Path, folder: Path) -> int:
    """One of the two walks: staged, saved, held against its arrays, and drawn."""
    here = walk_page(which)
    looked = coat.saved(held, out / f"walk-{which}.blend", 8, here)
    into, ground = view.group("Words"), view.group("Marks")
    z = WALKS[which][1]
    view.bar("Ground", LEFT, 5.45, z - 0.02, z, 30.0, SOFT, into)
    if which == "was":
        view.words("The same walk, the same moments", LEFT, 5.62, 0.42, into)
        view.words("Before: the tail's bones as Bones V39 laid them", LEFT, 4.95, 0.27, into)
        view.words("Seen from the right. The skin is clear, the tail is held straight, and the walk is made up from other alligators' steps.", LEFT, 0.45, 0.185, into, SOFT)
    else:
        view.words("Now: the tail's bones as the scan has them, and no step behind the hip", LEFT, 4.45, 0.27, into)
        footed(into, WALK_CREDIT, "Not a recording of this animal · the colours are chosen · not reviewed by a specialist")
        view.words(f"At most {100 * table['walk']['out'][1]:.1f}% of the points on the bones are outside the skin.", LEFT, 0.5, 0.185, into, SOFT)
    readied(folder, here.box if which == "was" else (here.box[0], here.box[1], -0.3, here.box[3] - 0.3), (FILM[0], WALKS[which][0]))
    view.only(bpy.data.collections["Animal"], into, ground)
    for k in range(held["moves"].shape[1]):
        bpy.context.scene.frame_set(k + 1)
        for thing in list(ground.objects):
            bpy.data.objects.remove(thing, do_unlink=True)
        coat.marks(held, k, ground, here)
        drawn_over(folder, k)
    return looked


def joined(first: Path, second: Mapping[str, Path], path: Path) -> Path:
    """The bones going back, and after it the two walks one over the other, as one film."""
    walks = [part for folder in second.values() for part in ("-stream_loop", str(TIMES - 1), "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"))]
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(RATE), "-start_number", "1", "-i", str(first / "%04d.png"), *walks,
         "-filter_complex", "[0:v]format=yuv420p,setsar=1[a];[1:v]format=yuv420p,setsar=1[b];[2:v]format=yuv420p,setsar=1[c];[b][c]vstack[d];[a][d]concat=n=2:v=1[e]",
         "-map", "[e]", "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The third picture. Over it, for each length, how far its place stands out from those next to it and how far the next best place does; under it, how high in the tail the bones lie.
WIDE, MOST, ROW, DOT, GAP = 5.6, 200.0, 0.4, 0.075, 0.62
LINE = paint("#b9c0ca")
ORDER = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
LOW, HIGH, LONG, TALL = -4.75, 0.7, 7.4, 2.9
CURVES = {"high.was": (GREY, "The alligator's, as Bones V39 had them"), "high.back": (BLUE, "The alligator's, put back"), "high.caiman": (ORANGE, "A caiman's, never moved")}


def across(value: float) -> float:
    """How far along its scale a number is, each step of the scale being so many times the last."""
    return WIDE * math.log(max(value, 1.0)) / math.log(MOST)


def rows(table: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], float]]:
    """Each length that was put on the one before it, by its animal and name, and how high its row is."""
    out = {}
    count = len(table["lengths"]) + len(table["tried"])
    for animal, some, over in (("alligator", table["lengths"], GAP), ("caiman", table["tried"], 0.0)):
        for name, one in some.items():
            out[f"{animal}.{name}"] = one, ROW * (count - len(out) - 0.5) + over
    return out


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every mark of the chart: how far across and how high its middle is, and its colour."""
    out = {}
    for name, (one, z) in rows(table).items():
        out[f"next.{name}"] = across(one["stands"][1]), z, GREY
        out[f"put.{name}"] = across(one["stands"][0]), z, BLUE if name.startswith("alligator") else ORANGE
    return out


def curves(held: Mapping[str, Any]) -> dict[str, Any]:
    """The line of each tail's bones on the chart: along it from the trunk to the tip, and how high in it."""
    out = {}
    for name in CURVES:
        at, high = (held["high.caiman"][:, 0], held["high.caiman"][:, 1]) if name == "high.caiman" else (held["at"], held[name][:, 0])
        along = (at[0] - at) / (at[0] - at[-1])
        line = np.column_stack([LONG * along, LOW + TALL * high / HIGH])
        out[name] = np.stack([line[:-1], line[1:]], axis=1)
    return out


def off(millimetres: float) -> str:
    return f"{millimetres:.0f} mm off" if millimetres >= 1.0 else f"{millimetres:.3f} mm off"


def charted(table: Mapping[str, Any], held: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, every = -2.35, rows(table)
    top = max(z for _, z in every.values()) + 0.5 * ROW
    view.words("One place stands out for each length, until few corners are left", left, top + 1.75, 0.33, into)
    view.words("How many more corners two lengths share at a place than at the ones next to it, by the root of those", left, top + 1.42, 0.175, into, QUIET)
    for x, colour, said in ((0.0, BLUE, "Alligator, where it was put"), (2.75, ORANGE, "Caiman, the same"), (4.75, GREY, "Next best place")):
        view.ball(f"Key.{x}", (left + x + 0.08, 0.0, top + 1.03), DOT, colour, into)
        view.words(said, left + x + 0.25, top + 0.97, 0.165, into)
    for value in (1, 3, 10, 30, 100):
        view.bar("Rule", across(value) - 0.007, across(value) + 0.007, 0.0, top + 0.05, 6.0, coat.GRID, into)
        view.words(str(value), across(value), -0.24, 0.155, into, QUIET, "CENTER")
    view.words("Corners shared", WIDE + 0.95, top + 0.28, 0.155, into, QUIET, "RIGHT")
    for animal, some in (("Alligator", "lengths"), ("Caiman, thrown about first", "tried")):
        first = every[f"{animal.split(',')[0].lower()}.{next(iter(table[some]))}"][1]
        view.words(animal, left, first + 0.36, 0.175, into)
        if some == "tried":
            view.words("Came back", WIDE + 2.15, first + 0.36, 0.155, into, QUIET, "RIGHT")
    for name, (one, z) in every.items():
        animal, own = name.split(".")
        n = list(table["lengths" if animal == "alligator" else "tried"]).index(own)
        view.words(f"{ORDER[n]} on {ORDER[n - 1] if n else 'trunk'}", -0.2, z - 0.055, 0.17, into, INK, "RIGHT")
        a, b = sorted(marks(table)[f"{what}.{name}"][0] for what in ("next", "put"))
        view.bar(f"line.{name}", a, b, z - 0.018, z + 0.018, 4.0, LINE, into)
        view.words(str(one["shared"][0]), WIDE + 0.95, z - 0.055, 0.16, into, INK, "RIGHT")
        if "off" in one:
            view.words(off(one["off"]), WIDE + 2.15, z - 0.055, 0.16, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table).items():
        view.ball(name, (x, 0.0 if name.startswith("put.") else 1.0, z), DOT, colour, into)
    view.words("The caiman's bones were never moved. Each length was turned and moved at random, then put back by the same rule.", left, -0.6, 0.16, into, QUIET)
    # The other half.
    over = LOW + TALL
    view.words("Put back, the bones lie as high in the tail as the caiman's", left, over + 0.72, 0.3, into)
    for n, (colour, said) in enumerate(CURVES.values()):
        x = left + [0.0, 3.55, 6.15][n]
        view.bar("Key", x, x + 0.32, over + 0.36, over + 0.41, 2.0, colour, into)
        view.words(said, x + 0.4, over + 0.33, 0.165, into)
    for share in (0.0, 0.2, 0.4, 0.6):
        z = LOW + TALL * share / HIGH
        view.bar("Rule", 0.0, LONG, z - 0.006, z + 0.006, 6.0, coat.GRID, into)
        view.words(f"{100 * share:.0f}%", -0.12, z - 0.055, 0.155, into, QUIET, "RIGHT")
    view.words("of the way up", left, LOW + TALL * 0.6 / HIGH - 0.055, 0.155, into, QUIET)
    view.words("the tail", left, LOW + TALL * 0.6 / HIGH - 0.28, 0.155, into, QUIET)
    for x, said, side in ((0.0, "at the trunk", "LEFT"), (LONG, "at the tip", "RIGHT")):
        view.words(said, x, LOW - 0.25, 0.155, into, QUIET, side)
    for n, (name, ends) in enumerate(curves(held).items()):
        cut.drawn(name, ends, 0.035, 3.0 - n, CURVES[name][0], into)
    view.words("Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · not reviewed by a specialist", left, LOW - 0.62, 0.12, into, QUIET)
    return (left - 0.2, 8.0, LOW - 0.85, top + 2.25)


def misdrawn(table: Mapping[str, Any], held: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table and its cuts."""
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
    for name, ends in curves(held).items():
        at = flat(name, CURVES[name][0])
        wanted = ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-9].mean(axis=1)
        if at is not None and (len(at) != 4 * len(wanted) or np.abs(at.reshape(-1, 4, 2).mean(axis=1) - wanted).max() > 2e-3):
            faults.append(f"{name}: not along its cuts")
        if ends[..., 1].min() < LOW or ends[..., 1].max() > LOW + TALL:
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
    """A made-up tail of three boxes that were set straight, and a table to go with it."""

    def box(low: float, high: float) -> Any:
        return np.array([[x, y, z] for x in (-5.0, 5.0) for y in (-60.0, -50.0) for z in (low, high)])

    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    published = np.concatenate([box(-400.0, -300.0), box(-500.0, -400.0), box(-600.0, -500.0)])
    turns, moves, before, onto = [], [], np.eye(3), np.zeros(3)
    fronts = np.array([[0.0, -55.0, -300.0], [0.0, -55.0, -400.0], [0.0, -55.0, -500.0]])
    for n, front in enumerate(fronts):
        a = math.radians(4.0 + 3.0 * n)
        # Each is turned by its own angle on the one before it, about its front end, and the first is moved as well.
        own = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
        there = before @ front + onto + ([1.0, 6.0, 2.0] if n == 0 else [0.0, 0.0, 0.0])
        before = before @ own
        onto = there - before @ front
        turns.append(before)
        moves.append(onto)
    length = np.repeat(np.arange(3), 8)
    back = np.concatenate([published[length == n] @ turns[n].T + moves[n] for n in range(3)])
    at = np.linspace(-310.0, -590.0, 8)
    held = {
        "names": np.array(["TailA", "TailB", "TailC"]), "faces": np.concatenate([faces + 8 * n for n in range(3)]), "length": length, "published": published, "was": back + [0.0, -7.0, 0.0], "back": back, "fronts": fronts, "turns": np.array(turns), "moves": np.array(moves),
        "skin.points": box(-650.0, -290.0) * [3.0, 1.0, 1.0], "skin.faces": faces, "trunk.points": box(-300.0, -200.0), "trunk.faces": faces, "at": at, "high.was": np.column_stack([np.linspace(0.3, 0.33, 8), np.zeros(8)]), "high.back": np.column_stack([np.linspace(0.55, 0.4, 8), np.zeros(8)]),
        "high.caiman": np.column_stack([at * 1.5, np.linspace(0.53, 0.38, 8), np.zeros(8)]),
    }  # fmt: skip
    lengths = {
        str(name): {"corners": 8, "turned": math.degrees(math.acos((float(np.trace(turns[n])) - 1.0) / 2.0)), "shared": [90 - 30 * n, 3, 4], "stands": [40.0 - 15.0 * n, 4.0], "was": {"off": 7.0}} for n, name in enumerate(held["names"])
    }
    tried = {f"Tail{n + 1}": {"shared": [80 - 9 * n, 2, 5], "stands": [60.0 / (n + 1), 4.0], "off": 25.0 if n == 8 else 0.001} for n in range(9)}
    return held, {"lengths": lengths, "tried": tried, "out": {"published": 0.25, "was": 0.01, "back": 0.002}, "walk": {"out": [0.002, 0.004]}}


def tested() -> dict[str, int]:
    """Spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def failed(said: str) -> None:
        raise SystemExit(f"bones tail back view self-test: {said}")

    def nudged(name: str) -> None:
        bpy.data.objects[name].data.vertices[3].co.x += 1.0

    def turned(name: str) -> None:
        action = bpy.data.objects[name].animation_data.action
        curves_ = [one for layer in action.layers for strip in layer.strips for bag in strip.channelbags for one in bag.fcurves if one.data_path == "rotation_quaternion"]
        for point in curves_[0].keyframe_points:
            point.co.y += 0.05

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    as_told(table, held)
    every = things(held)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        count = mend.saved(every, path, MOMENTS, LAST)
        still = ("published.side.TailA", "was.above.TailB", "back.side.TailC", "back.above.skin", "back.side.trunk", "close.was.TailA", "close.back.trunk")
        spoils = [*((turned, name) for name in ("film.side.TailB", "film.above.TailC")), *((nudged, name) for name in ("published.side.TailB", "film.side.skin")), *((change, name) for change in (slid, painted, removed) for name in still)]
        for change, name in spoils:
            bpy.ops.wm.open_mainfile(filepath=str(path))
            change(name)
            if not mend.held_up(every, MOMENTS)[0]:
                failed(f"{change.__name__} {name} was not noticed")
            noticed += 1
    # It begins as published and ends as it lay, and half way each length is still on the one before it.
    first, half, last = (mend.on_the_way(chain(held), share) for share in (0.0, 0.5, 1.0))
    if max(np.abs(first[name] - np.eye(4)).max() for name in first) > 1e-6 or max(np.abs(held["published"][held["length"] == n] @ last[str(name)][:3, :3].T + last[str(name)][:3, 3] - held["back"][held["length"] == n]).max() for n, name in enumerate(held["names"])) > 1e-9:
        failed("the lengths do not go from as published to as they lay")
    joint = np.array([*held["fronts"][1], 1.0])
    if np.abs(half["TailA"] @ joint - half["TailB"] @ joint).max() > 1e-6 or np.abs(half["TailB"] - first["TailB"]).max() < 0.1:
        failed("a length comes off the one before it on the way")
    if (gone_back(STANDS), gone_back(STANDS + GOES // 2), gone_back(STANDS + GOES), gone_back(LAST)) != (0.0, 0.5, 1.0, 1.0):
        failed("the film's stretches do not follow each other")
    # Headwards is to the right both ways. From the side up is up and its right side is towards the camera, which looks along the second axis; from above its left is up the page.
    ways = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    if np.abs(ways @ SEEN["side"].T - [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).max() > 0.0 or np.abs(ways @ SEEN["above"].T - [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]).max() > 0.0 or min(np.linalg.det(one) for one in SEEN.values()) < 0.0:
        failed("the tail is not seen the right way round")
    fresh(table, held)
    if misdrawn(table, held):
        failed(f"a good chart was refused: {misdrawn(table, held)[0]}")
    for name in ("put.alligator.TailB", "next.caiman.Tail3", "high.back", "high.caiman"):
        for change in (slid, painted, removed):
            fresh(table, held)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table, held):
                failed(f"{change.__name__} {name} on the chart was not noticed")
            noticed += 1
    far, tall = json.loads(json.dumps(table)), {**held, "high.was": held["high.was"] + [0.5, 0.0]}
    far["lengths"]["TailA"]["stands"][0] = 300.0
    for one, two in ((far, held), (table, tall)):
        fresh(one, two)
        if not any("off the chart" in fault for fault in misdrawn(one, two)):
            failed("something off the chart was not noticed")
        noticed += 1
    changed = json.loads(json.dumps(table))
    changed["lengths"]["TailB"]["turned"] += 0.1
    fewer = json.loads(json.dumps(table))
    fewer["lengths"]["TailC"]["corners"] = 9
    others = [(changed, held), (fewer, held), (table, {**held, "was": held["was"] + [0.0, -0.1, 0.0]}), (table, {**held, "names": np.array(["TailA", "TailC", "TailB"])}), (table, {**held, "back": held["back"] + 0.01}), (table, {**held, "length": np.array([0] * 7 + [1] * 9 + [2] * 8)})]
    for one, two in others:
        try:
            as_told(one, two)
        except SystemExit:
            noticed += 1
        else:
            failed("another tail's table was taken")
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)

    def opened(path: Path) -> dict[str, Any]:
        with np.load(path, allow_pickle=False) as one:
            return {name: one[name] for name in one.files}

    held = opened(args.tail)
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": mend.saved(things(held), args.out / "tail.blend", MOMENTS, LAST), "pictures": []}
    letters = view.group("Words")
    lettered(table, letters)
    bpy.context.scene.frame_set(1)
    view.only(bpy.data.collections["Stills"], letters)
    view.draw(views / "tail.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "tail.webp" if args.publish else None)
    said["pictures"].append(str(views / "tail.png"))
    near = view.group("Close words")
    lettered_close(table, near)
    view.only(bpy.data.collections["Close"], near)
    view.draw(views / "step.png", view.side_camera("Close", *CLOSE_BOX, *CLOSE_SHEETS), *CLOSE_SHEETS, args.publish / "step.webp" if args.publish else None)
    said["pictures"].append(str(views / "step.png"))
    if args.film:
        frames = args.out / "frames"
        going_back(table, frames / "going")
        walks = {"was": opened(args.before), "back": opened(args.walk)}
        if len({(one["moves"].shape[1], float(one["stride"]), len(one["points"])) for one in walks.values()}) != 1:
            raise SystemExit("bones tail back view: the two walks are not of the same steps")
        said["walks_held"] = {name: walking(table, one, name, args.out, frames / name) for name, one in walks.items()}
        said["film"] = str(joined(frames / "going", {name: frames / name for name in walks}, args.out / "tail-back.mp4"))
    group, box = fresh(table, held)
    faults = misdrawn(table, held)
    if faults:
        raise SystemExit(f"bones tail back view: {faults[0]}")
    step.flat(group, box, views / "proof.png", args.publish / "proof.webp" if args.publish else None)
    said["pictures"].append(str(views / "proof.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
