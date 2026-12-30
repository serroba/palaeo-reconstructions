"""Tell the rule that poses a leg a handful of numbers about a living animal's walk, and say how far its leg lands from the recorded one.

    python tools/bones_few.py --bird pcbi.1008843.s006.zip --steps osim_analysis.zip
    python tools/bones_few.py --bird pcbi.1008843.s006.zip --steps osim_analysis.zip --verify

The first writes the table and the poses for the picture tool, and the
second fails unless the saved table is what is found.

Bones V19 and V20 told the rule where a living animal's body was and where
its foot was at each moment, and it posed the leg between them. For an animal
nobody has seen walk there are no such moments. There is a track, a skeleton
and what one is ready to suppose.

So here the rule is told eight numbers, `tools/bones/few.py`, read from the
recording itself: how high the hip is, how long a stride, how long the foot is
down, where it is set, how the body is tilted, how a foot is lifted. The body
then goes level, straight and at an even pace. How far the knee and the ankle
then lie from the recorded ones is what the handful is worth.

What it leaves out is put back one thing at a time, to say what each costs:
how the body turned, where the hip went, where the foot went. And the numbers
a track and a skeleton do not give are set as this project's Tyrannosaurus has
them, to say what supposing them costs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_gator as gator
import bones_sway
import numpy as np
from bones import clear, few, osim, simm, sway, swing, walks
from bones.few import Few
from bones.legs import ALLIGATOR, TYRANNOSAURUS, Leg
from bones.recorded import Asked, answered, chosen, each, measures, median
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "bones" / "v29"
OUT, FILM, FELL = FOLDER / "few.json", ROOT / "build" / "bones" / "v29", ROOT / "docs" / "bones" / "v24" / "fall.json"
VERSION = "bones-v29"

# The walk of this project's Tyrannosaurus the supposed numbers are taken from.
IN_USE = walks.KEEPS_GOING
# How the leg leans, as Bones V19 and V20 found best for both lines.
LEAN = "hips"
# What the rule is told: where everything was; the numbers; the numbers with one thing as it was recorded; and the numbers with some of another animal's.
FULL, TOLD, TURNED, CARRIED, STEPPED, OURS = "full", "told", "turned", "carried", "stepped", "ours"
# The hip's path put back in one direction at a time.
ALONG = {"ahead": swing.AHEAD, "up": swing.UP, "side": swing.RIGHT}
# The two of the supposed numbers that tell on a foot that is down, supposed one at a time.
ALONE = {"supposed_down": "down", "supposed_ahead": "ahead"}
WAYS = (FULL, TOLD, TURNED, CARRIED, *ALONG, STEPPED, OURS, *ALONE)
# The numbers a track and a skeleton give, and the tilt, which each file counts from a rest of its own. The others have to be supposed.
SEEN = ("hip", "stride", "aside", "tilt")
DOWN, UP, PICKS = 12, 8, 8
# The segment of the Tyrannosaurus file that begins at the base of the right foot's toes.
TOES = "phalanx1"
MEASURES = ("knee", "ankle", "hip", "knee_from_hip")
# The two strides the pictures show, and the two ways of telling drawn on them.
SHOWN, DRAWN = {"tinamou": "tinamou.walk.right", "alligator": f"alligator.air.{gator.WHOLE}"}, (FULL, TOLD)
JOBS = 8
# How many parts a stride is told in.
TENTHS = 10
# How far apart two findings of one number may be, how many figures are written, and the decimals past which there is nothing.
AGREES, WRITTEN, NOUGHT = 2e-3, 4, 9

ABOUT = {
    "units": "shares of the animal's own thigh from hip to knee for how far off; hip heights for the numbers, with the hip's own height in metres and the tilt in degrees",
    "numbers": "each kind of walk as the eight numbers of tools/bones/few.py, the middle one over its legs, and between the least and the most of them. hip: how high the hip is over the point the foot stands on, on the average while it is down. stride: how far the body goes in one, by the hip a whole stride later, or by the straight line nearest to its way where less than a stride was recorded."
    " down: the share of it the foot is down. aside: how far outside the hip the foot is set. ahead: how far ahead of the hip the foot is halfway through its time down. tilt: how far the body's front is raised, from the rest of each file's own axes, so that it"
    " compares within a file and not between two. lift and out: the highest a foot is lifted and the farthest out of its straight way, as in docs/bones/v28/pass.json. An alligator's come from the one step that has its swing. tyrannosaurus: this project's own walk, no recorded one",
    "strays": "how far the recorded hip and foot are from where the leg's own eight numbers put them, in hip heights, for each tenth of a stride from when the foot comes down: the middle of the moments recorded in it. out is away from the body."
    " An alligator's steps were recorded until the foot left the ground, and one with its swing before it, which is told apart",
    "legs": "how far off the leg is with the foot down and in the air. knee, ankle, hip: from where each was recorded. knee_from_hip: the knee's once the hip's own is taken away. Each recorded leg counts once, by its middle moment, and the number is the middle one of the legs'."
    " A moment at which the leg does not reach is not_found and counts as farther off than any",
    "ways": "full: told where the body and the foot were, as in docs/bones/v19 and v20. told: told the eight numbers of that very leg. turned, carried, stepped: told those, but the body's turning, the hip's whole path or the foot's path as recorded."
    " ahead, up, side: only that part of the hip's path as recorded. ours: told those, but how long the foot is down, how far ahead it is set and how it is lifted as this project's Tyrannosaurus does, in hip heights. supposed_down, supposed_ahead: only how long it is down, or how far ahead it is set, as the Tyrannosaurus does. The leg leans as Bones V19 and V20 found best, let out at the hip",
    "none": "a pose picked by no rule, told the eight numbers: the knee of the middle one, at how many moments the rule's is nearer, and in how many legs",
    "strides": "the two strides that are drawn, at the moments drawn: the middle one's knee with the foot down and in the air, of those at which the leg reached",
    "not_measured": "a step that has no stride time in the authors' table, which is left out; the toes; whether anyone could have known the eight numbers beforehand",
}


@dataclass(frozen=True)
class Walk:
    """One recorded leg with all the rule may be told of it."""

    kind: str
    name: str
    animal: str
    leg: Leg
    model: simm.Model
    body: Array
    ground: Array
    joints: Array
    angles: Array
    down: NDArray[np.bool_]
    # How many moments a stride takes, what share of it the foot is down, and the way out from the body: one for a right leg.
    stride: float
    share: float
    outward: float
    # What of it is asked: with the foot down and in the air.
    asked: tuple[int, ...]

    @property
    def axes(self) -> Array:
        way: Array = self.ground[0, :3, :3]
        return way

    @property
    def along(self) -> tuple[Array, Array]:
        """The hip and the foot along the ground's axes."""
        return self.joints[:, 0] @ self.axes, self.joints[:, 3] @ self.axes

    @property
    def turns(self) -> list[Array]:
        """How the body is turned in the ground's axes: nought where its front, its back and its right are the ground's ahead, up and right."""
        return [self.axes.T @ one[:3, :3] @ bird.BODY_AXES for one in self.body]

    @property
    def numbers(self) -> Few:
        return few.read(*self.along, self.turns, self.down, self.stride, self.share, self.outward)


# What tells the rule where a walk's body and its foot's ground are at a moment: as `told` does.
Telling = Callable[[Walk, Few, str, int, few.Moment, Array], tuple[Array, Array]]


def prints(walk: Walk) -> Array:
    """Where the foot stands at each moment, or comes down next, along the ground's axes. A print the record does not have is a stride on from the last."""
    foot, spans = walk.along[1], few.spans(walk.down)
    out = np.full_like(foot, np.nan)
    for on, first, last in spans:
        if on:
            out[first:last] = foot[first:last].mean(axis=0)
    for on, first, last in spans:
        if not on:
            out[first:last] = out[last] if last < len(foot) else out[first - 1] + np.array([walk.numbers.stride, 0.0, 0.0])
    return out


def told(walk: Walk, numbers: Few, way: str, k: int, at: few.Moment, stands: Array) -> tuple[Array, Array]:
    """Where the rule is told the body and the foot's ground are at a moment."""
    if way == FULL:
        return walk.body[k], walk.ground[k]
    hip, foot = (place + stands for place in few.places(numbers, at, walk.outward))
    turn = few.level(numbers.tilt)
    if way == TURNED:
        turn = walk.turns[k]
    if way == CARRIED:
        hip = walk.along[0][k]
    if way in ALONG:
        hip[ALONG[way]] = walk.along[0][k][ALONG[way]]
    if way == STEPPED:
        foot = walk.along[1][k]
    body, ground = np.eye(4), np.eye(4)
    body[:3, :3] = walk.axes @ turn @ bird.BODY_AXES.T
    socket = walk.body[k][:3, :3].T @ (walk.joints[k, 0] - walk.body[k][:3, 3])
    body[:3, 3] = walk.axes @ hip - body[:3, :3] @ socket
    ground[:3, :3], ground[:3, 3] = walk.axes, walk.axes @ foot
    return body, ground


def supposed(numbers: Few, ours: Few) -> Few:
    """The numbers with those that have to be supposed taken from another animal, as shares of the hip's height."""
    theirs = ours.times(numbers.hip / ours.hip)
    return replace(theirs, **{name: getattr(numbers, name) for name in SEEN})


def birds(deposit: bird.Deposit) -> list[Walk]:
    """Both legs of the walking tinamou and of the running one."""
    out = []
    for gait in bird.GAITS:
        stride = paces(deposit, gait)
        cases = [bird.case(deposit.read, *deposit.motions[gait], gait, side) for side in bird.SIDES]
        every = [bird.case(deposit.read, *deposit.motions[other], other, side) for other in bird.GAITS for side in bird.SIDES]
        ranges = bird.filed(deposit.read, every, gait)
        for one in cases:
            share = timed(one.down, stride)
            at = bird.moments(one)
            asked = [at["ground"][n] for n in chosen(len(at["ground"]), DOWN)] + [at["air"][n] for n in chosen(len(at["air"]), UP)]
            out.append(Walk(f"tinamou.{gait}", f"tinamou.{gait}.{one.side}", f"tinamou.{gait}", one.leg, bird.ranged(one, ranges), one.body, one.ground, one.joints, one.angles, one.down, stride, share, float(bird.SIDES[one.side]), tuple(asked)))
    return out


def paces(deposit: bird.Deposit, gait: str) -> float:
    """How many moments a bird's stride takes: from when its weight passes from one foot to the other until it does so again the same way, as Bones V23 has it."""
    changes = sway.changes(*(bones_sway.forces(deposit.motions[gait][1], side)[0][:, swing.UP] for side in bird.SIDES))
    whole = bones_sway.whole(changes)
    return float(whole.stop - 1 - whole.start)


def timed(down: NDArray[np.bool_], stride: float) -> float:
    """What share of a stride the foot is down, by the time in the air the record has whole."""
    off = [last - first for was, first, last in few.spans(down)[1:-1] if not was]
    if not off:
        raise SystemExit("bones few: no time in the air was recorded whole")
    return 1.0 - float(np.mean(off)) / stride


def alligators(steps: Sequence[gator.Step], whole: gator.Step, gaits: Mapping[str, tuple[float, float]]) -> list[Walk]:
    """Every recorded step of a living alligator, and the one with its swing. `gaits` has each step's stride in seconds and the share of it the foot was down, as the authors give them. A step they give none for is left out."""
    among = {animal: gator.ranges(steps, animal) for animal in sorted({one.animal for one in steps})}
    air = gator.in_the_air(whole, steps)
    out = []
    for one in (one for one in (*steps, whole) if one.trial in gaits):
        seconds, share = gaits[one.trial]
        off = air if one is whole else 0
        apart = float(np.diff(one.times).mean())
        asked = chosen(off, UP) if off else chosen(len(one.times), gator.MOMENTS)
        kind = "alligator.air" if off else "alligator"
        out.append(Walk(kind, f"{kind}.{one.trial}", one.animal, ALLIGATOR, osim.ranged(one.model, among[one.animal]), one.body, one.ground, one.joints, one.angles, np.arange(len(one.times)) >= off, seconds / apart, share, 1.0, tuple(asked)))
    return out


def tyrannosaurus(film: Mapping[str, Any], toes: str = TOES) -> Few:
    """The numbers of this project's own walk, by its right leg. Its foot is told by the base of the toes, as the living animals' are, and not by the piece of ground it stands in, which its file puts at their tips."""
    name, order = IN_USE.name, [str(one) for one in film["segments"]]
    span = slice(*(int(k) for k in film[f"{name}.stride"]))
    world = film[f"{name}.world"][span]
    down = film[f"{name}.down"][span][:, 0].astype(bool)
    hip, foot, body = (world[:, order.index(one)] for one in (TYRANNOSAURUS.bones[0], toes, TYRANNOSAURUS.body))
    # The stride's last frame is the first of the next.
    return few.read(hip[:, :3, 3], foot[:, :3, 3], body[:, :3, :3], down, float(len(down) - 1), float(down[:-1].mean()), 1.0)


def off(walk: Walk, rows: Array, k: int) -> list[float]:
    """How far the knee, the ankle and the hip lie from the recorded ones, and the knee once the hip's miss is taken away, in thighs. A pose that was not found is farther off than any."""
    if not np.isfinite(rows).all():
        return [math.inf] * len(MEASURES)
    got = measures(rows, walk, k)
    hip, knee = walk.joints[k, 0], walk.joints[k, 1]
    thigh = float(np.linalg.norm(knee - hip))
    rows = np.atleast_2d(rows)
    away = np.linalg.norm(rows[:, :3] - hip, axis=1) / thigh
    alone = np.linalg.norm(rows[:, 3:6] - rows[:, :3] - (knee - hip), axis=1) / thigh
    return median(np.column_stack([got[:, :2], away, alone]))


def asked(walkers: Sequence[Walk], ours: Few) -> tuple[list[Asked], list[tuple[int, str, int]]]:
    """Every pose the rule is asked for, and which walk, which way of telling and which moment each is of."""
    jobs, of = [], []
    for n, one in enumerate(walkers):
        at, stands, numbers = few.phases(one.down, one.stride, one.share), prints(one), one.numbers
        guess = supposed(numbers, ours)
        said = {OURS: guess, **{way: replace(numbers, **{name: getattr(guess, name)}) for way, name in ALONE.items()}}
        for way in WAYS:
            for k in one.asked:
                body, ground = told(one, said.get(way, numbers), way, k, at[k], stands[k])
                jobs.append(Asked(one.leg, one.model, body, ground, 1000 * n + k, PICKS if way == TOLD else 0, (LEAN,)))
                of.append((n, way, k))
    return jobs, of


def summed(walkers: Sequence[Walk], of: Sequence[tuple[int, str, int]], found: Sequence[Mapping[str, Array]]) -> dict[str, Any]:
    """For each kind of walk, foot down and foot in the air: how far off the leg is by each way of telling. Every recorded leg counts once, by its middle moment."""
    rows: dict[tuple[int, str, bool], list[list[float]]] = {}
    none: dict[tuple[int, bool], list[float]] = {}
    nearer: dict[tuple[int, bool], int] = {}
    for (n, way, k), answer in zip(of, found, strict=True):
        down = bool(walkers[n].down[k])
        rows.setdefault((n, way, down), []).append(off(walkers[n], answer[LEAN], k))
        if way == TOLD and len(answer["none"]):
            none.setdefault((n, down), []).append(off(walkers[n], answer["none"], k)[0])
            nearer[n, down] = nearer.get((n, down), 0) + int(rows[n, way, down][-1][0] < none[n, down][-1])
    out: dict[str, Any] = {}
    for kind in dict.fromkeys(one.kind for one in walkers):
        mine = [n for n, one in enumerate(walkers) if one.kind == kind]
        for down in (True, False):
            if (mine[0], TOLD, down) not in rows:
                continue
            part: dict[str, Any] = {"legs": len(mine), "moments": sum(len(rows[n, TOLD, down]) for n in mine)}
            for way in WAYS:
                middle = np.median([np.median(np.array(rows[n, way, down]), axis=0) for n in mine], axis=0)
                if not np.isfinite(middle).all():
                    fail(f"{kind}: told {way}, half the legs do not reach at half their moments")
                part[way] = dict(zip(MEASURES, (round(float(one), NOUGHT) for one in middle), strict=True))
                part[way]["not_found"] = sum(math.isinf(one[0]) for n in mine for one in rows[n, way, down])
            chance = {n: float(np.median(none[n, down])) for n in mine if (n, down) in none}
            part["none"] = {
                "knee": float(np.median(list(chance.values()))),
                "nearer": sum(nearer.get((n, down), 0) for n in mine),
                "legs_nearer": sum(float(np.median(np.array(rows[n, TOLD, down])[:, 0])) < one for n, one in chance.items()),
            }
            out[f"{kind.removesuffix('.air')}.{'down' if down else 'air'}"] = part
    return out


def numbered(walkers: Sequence[Walk], ours: Few) -> dict[str, Any]:
    """Each kind of walk as its numbers in hip heights, the middle one of its legs' with the least and the most of them, and the hip's height itself. An alligator is lifted in the one step that has its swing."""
    kinds = {kind: [one.numbers for one in walkers if one.kind.removesuffix(".air") == kind] for kind in dict.fromkeys(one.kind.removesuffix(".air") for one in walkers)}
    out: dict[str, dict[str, Any]] = {}
    for kind, all_of in {**kinds, "tyrannosaurus": [ours]}.items():
        rows = np.array([astuple(replace(one.shared, hip=one.hip)) for one in all_of])
        out[kind] = dict(zip(Few.__dataclass_fields__, (round(float(np.nanmedian(column)), NOUGHT) for column in rows.T), strict=True))
        out[kind]["between"] = {name: [round(float(do(column)), NOUGHT) for do in (np.nanmin, np.nanmax)] for name, column in zip(Few.__dataclass_fields__, rows.T, strict=True)}
    return out


def strays(walkers: Sequence[Walk]) -> dict[str, Any]:
    """Where in the stride the recorded hip and foot depart from their own eight numbers, in hip heights: for each tenth of a stride from when the foot comes down, the middle moment's."""
    parts: dict[str, list[list[Array]]] = {}
    for one in walkers:
        numbers, stands = one.numbers, prints(one)
        hip, foot = one.along
        for k, at in enumerate(few.phases(one.down, one.stride, one.share)):
            gone = at.share * one.share if at.down else one.share + at.share * (1.0 - one.share)
            by = np.array([hip[k], foot[k]]) - stands[k] - few.places(numbers, at, one.outward)
            by[:, swing.RIGHT] *= one.outward
            # A moment on the line between two parts is in the later one, whatever its last digit says.
            parts.setdefault(one.kind, [[] for _ in range(TENTHS)])[min(int(TENTHS * gone + 1e-9), TENTHS - 1)].append(by / numbers.hip)
    out: dict[str, Any] = {}
    for kind, tenths in parts.items():
        middle = [np.median(rows, axis=0) if rows else None for rows in tenths]
        out[kind] = {f"{what}_{way}": [None if at is None else round(float(at[n, axis]), 3) for at in middle] for n, what in enumerate(("hip", "foot")) for way, axis in (("ahead", swing.AHEAD), ("up", swing.UP), ("out", swing.RIGHT))}
        out[kind]["moments"] = [len(rows) for rows in tenths]
    return out


def study(walkers: Sequence[Walk], ours: Few, jobs: int = 1) -> dict[str, Any]:
    wanted, of = asked(walkers, ours)
    return {"numbers": numbered(walkers, ours), "strays": strays(walkers), "legs": summed(walkers, of, each(answered, wanted, jobs))}


def played(walk: Walk, moments: Sequence[int], jobs: int = 1, ways: Sequence[str] = DRAWN, tell: Telling = told) -> tuple[list[dict[str, Array]], dict[str, Array], NDArray[np.bool_]]:
    """The leg at many moments of one stride, told each of two ways, everything and the numbers unless others are given: the poses, where the rule was told the body was, and at which moments the leg did not reach. There the nearest pose that was found is drawn."""
    at, stands, numbers = few.phases(walk.down, walk.stride, walk.share), prints(walk), walk.numbers
    where = {way: [tell(walk, numbers, way, k, at[k], stands[k]) for k in moments] for way in ways}
    got = each(answered, [Asked(walk.leg, walk.model, body, ground, leans=(LEAN,)) for way in ways for body, ground in where[way]], jobs)
    rows = {way: np.array([one[LEAN] for one in got[n * len(moments) : (n + 1) * len(moments)]]) for n, way in enumerate(ways)}
    bodies: dict[str, Array] = {way: np.array([body for body, _ in where[way]]) for way in ways}
    lost = np.array([~np.isfinite(rows[way]).all(axis=1) for way in ways])
    for way, gone in zip(ways, lost, strict=True):
        there = np.flatnonzero(~gone)
        if not len(there):
            fail(f"{walk.name}: the leg told {way} reaches at no moment")
        for k in np.flatnonzero(gone):
            kept = there[np.argmin(np.abs(there - k))]
            rows[way][k], bodies[way][k] = rows[way][kept], bodies[way][kept]
    return [{way: rows[way][n] for way in ways} for n in range(len(moments))], bodies, lost


def strode(walk: Walk, moments: Sequence[int], rows: Sequence[Mapping[str, Array]], lost: NDArray[np.bool_], ways: Sequence[str] = DRAWN) -> dict[str, Any]:
    """How far off the knee is in the stride that is drawn, by the moments drawn at which the leg reached."""
    out: dict[str, Any] = {"leg": walk.name, "moments": len(moments)}
    knees = np.array([[off(walk, row[way], k)[0] for k, row in zip(moments, rows, strict=True)] for way in ways])
    down = walk.down[list(moments)]
    for way, knee, gone in zip(ways, knees, lost, strict=True):
        out[way] = {"down": float(np.median(knee[down & ~gone])), "air": float(np.median(knee[~down & ~gone])), "not_found": int(gone.sum())}
    return out


def gaited(path: Path) -> dict[str, tuple[float, float]]:
    """How long each recorded alligator's stride took and what share of it the foot was down, as its authors give them."""
    with zipfile.ZipFile(path) as archive:
        rows = csv.DictReader(io.StringIO(archive.read(f"{gator.FOLDER}/stride_gait.csv").decode("utf-8-sig")))
        return {row["trial"]: (float(row["stride_duration_s"]), float(row["duty_factor"])) for row in rows if row["stride_duration_s"] and row["duty_factor"]}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--poses", type=Path, default=IN_USE.poses, help="the walk in use, from tools/bones_fall.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the two strides' poses are written for the picture tool, one file for each animal")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many moments are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones few: {message}")


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    film = walks.held(args.poses)
    fell = json.loads(FELL.read_text(encoding="utf-8"))
    if clear.marked(film, [str(name) for name in film["walks"]]) != fell["source"]["poses_sha256"]:
        fail("the Tyrannosaurus's poses are not the ones the saved table was made from")
    deposit = bird.opened(args.bird)
    steps, whole, shapes = gator.opened(args.steps)
    walkers = birds(deposit) + alligators(steps, whole, gaited(args.steps))
    found = study(walkers, tyrannosaurus(film), args.jobs)
    by_name = {one.name: one for one in walkers}
    shown = {animal: by_name[name] for animal, name in SHOWN.items()}
    kept = {animal: range(len(walk.down))[bird.FILMED if animal == "tinamou" else slice(None)] for animal, walk in shown.items()}
    drawn = {animal: played(walk, kept[animal], args.jobs) for animal, walk in shown.items()}
    found["strides"] = {animal: strode(walk, kept[animal], drawn[animal][0], drawn[animal][2]) for animal, walk in shown.items()}
    source = {"bird": bird.SOURCE, "alligator": gator.SOURCE, "tyrannosaurus": {"table": fell["version"], "walk": IN_USE.name, "poses_sha256": fell["source"]["poses_sha256"]}}
    table = {"about": ABOUT, "version": VERSION, "source": source, **tidy(found, WRITTEN)}
    parts = {"alligator.down": "alligators", "tinamou.walk.down": "a walking bird", "tinamou.run.down": "a running one"}
    said = "bones few: told eight numbers the knee of the leg that stands is " + ", ".join(f"{found['legs'][part][TOLD]['knee']:.2f} thighs off in {words}" for part, words in parts.items())
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.mkdir(parents=True, exist_ok=True)
    for animal, (rows, bodies, lost) in drawn.items():
        if animal == "tinamou":
            film = bird.seen(deposit, bird.case(deposit.read, *deposit.motions["walk"], "walk", "right"), rows, DRAWN, bodies)
        else:
            film = {**gator.shown(whole, rows, shapes, DRAWN, bodies), "down": shown[animal].down}
        np.savez_compressed(args.film / f"{animal}.npz", **film, lost=lost)
    print(said)


if __name__ == "__main__":
    main()
