"""Move a living bird's hip over its feet as a falling body goes, as a standing one does and at an even pace, and say which puts the knee nearest to where it was.

    python tools/bones_over.py --bird pcbi.1008843.s006.zip
    python tools/bones_over.py --bird pcbi.1008843.s006.zip --verify

The first writes the table and the poses for the picture tool, and the
second fails unless the saved table is what is found.

This project's Tyrannosaurus was first walked with its weight over the feet
that are down in every frame, so that it stops over each foot. Bones V24 has
it keep going instead, as a weight does that falls from foot to foot. Whether
that is how a two-legged animal's leg goes was not asked of the leg: V24 asked
only where a bird's weight was.

Bones V29 told the leg rule eight numbers about a walk and had the hip go at an
even pace. Here the hip is moved from there as each of the two bodies would
move it, `tools/bones/over.py`, and the rule poses the leg again. All three
are told the same eight numbers of that very leg. The falling one is told how
long the stride took and how high the weight was as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_few as told
import bones_let_out as let_out
import bones_sway
import numpy as np
from bones import balance, clear, few, legs, over, simm, sway, swing, walks
from bones.few import Few
from bones.over import Way
from bones.recorded import Asked, answered, each
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "bones"
OUT, FILM = DOCS / "v31" / "over.json", ROOT / "build" / "bones" / "v31" / "tinamou.npz"
VERSION = "bones-v31"
IN_USE = walks.KEEPS_GOING
JOBS = 8
AGREES, WRITTEN = 2e-3, 4

# How the hip goes ahead and to the side of an even pace: not at all, as a falling body's, as a standing one's, each of those only ahead, as the bird's own weight went ahead,
# and as the hip itself went ahead.
EVEN, FALLS, STANDS, FALLS_AHEAD, STANDS_AHEAD, WEIGHT, HIP = "even", "falls", "stands", "falls_ahead", "stands_ahead", "weight", "hip"
WAYS = (EVEN, FALLS, STANDS, FALLS_AHEAD, STANDS_AHEAD, WEIGHT, HIP)
SAID = (FALLS, STANDS)
# The two ways whose legs are drawn, and the stride they are drawn on.
DRAWN, SHOWN = (FALLS, STANDS), "tinamou.walk.right"
PICKS = told.PICKS

ABOUT = {
    "what": "how a two-legged body goes over its feet through a stride: at an even pace, as a weight that falls from foot to foot or as one that stands over each foot, asked of the legs of a walking and a running tinamou",
    "units": "hip heights for how far the hip goes ahead of and behind an even pace, and shares of the bird's own thigh from hip to knee for how far off the knee is",
    "goes": "from the least to the most while the foot is down, the middle of the two legs. falls and stands: by a body on two feet of an even walk by the leg's own eight numbers, ahead and to the side. weight: how far the bird's own weight strayed from an even pace, ahead."
    " hip: the same of the hip itself, ahead and to the side, which also carries what one step had longer than the next. alike: how closely the falling body's way and the hip's own go together from moment to moment while the foot is down, one being wholly, nothing not at all and less than nothing the other way, for each leg: ahead, to the side, and ahead with the bird's weight in place of its hip. loose: how far the hip went ahead of and behind the bird's weight, and to the side of it",
    "strides_in": "how many times over the weight would fall in the time of one stride: the stride's time over the square root of the weight's height over gravity. It says how alike in this animals of unlike size are",
    "knee": "how far off the knee is with the foot down and in the air: the middle moment's of each leg, and the mean of the two. even: the eight numbers and an even pace, as Bones V29 had it. falls, stands: the hip moved from there as that body goes, ahead and to the side. falls_ahead, stands_ahead: only ahead."
    " weight: ahead as the bird's weight went. hip: ahead as the hip itself went, as Bones V29 had it. none: a pose picked by no rule, with the hip at an even pace. nearer: at how many of the moments, of both legs, the knee is nearer than at an even pace. not_found: at how many the leg did not reach",
    "tyrannosaurus": "how far the same two bodies would carry this project's Tyrannosaurus ahead of and behind an even pace and to the side, by its own eight numbers, at the paces the swing of its tail allows, by Bones V23. No leg is asked there, since nothing of it was recorded",
    "stride": "the stride that is drawn, at the moments drawn: the middle one's knee with the foot down and in the air, of those at which the leg reached",
    "not_measured": "an alligator, which its front legs hold up as well; how the two bodies go when one step is longer than the next, as the bird's were; whether a bird's weight went as it is told here, since a simulation moved the bird a little",
}  # fmt: skip


@dataclass(frozen=True)
class Going:
    """One recorded leg with every way its hip may go: how far ahead of an even pace, and out to the leg's own side, at each moment of the record."""

    walk: told.Walk
    ways: Mapping[str, Array]
    said: Mapping[str, Way]
    # How far out to its side the hip itself went.
    aside: Array
    # How far the hip is ahead of the weight, and out to its side.
    loose: Array
    # How many times over the weight would fall in the time of a stride.
    strides_in: float


def weighed(deposit: bird.Deposit, gait: str) -> Array:
    """Where the bird's weight was at each moment of the record."""
    model, motion = deposit.read.model, deposit.motions[gait][0]
    free = legs.wide(model)
    worlds = [simm.placed(free, {name: float(motion.column(name)[k]) for name in motion.names}, "ground") for k in range(len(motion.times))]
    return np.array([balance.weighed(model, {name: world[name] for name, one in model.segments.items() if one.mass})[1] for world in worlds])


def strayed(ahead: Array, stride: float, down: NDArray[np.bool_]) -> Array:
    """How far a way ahead strays from an even pace, nothing on the average while the foot is down."""
    off = ahead - few.paced(ahead, stride) * np.arange(len(ahead))
    out: Array = off - off[down].mean()
    return out


def going(walk: told.Walk, half: float, weight: Array, apart: float) -> Going:
    """Every way the hip of a recorded leg may go. `half` is half the way between the hips, `weight` where the weight was along the ground's axes and `apart` how long after a moment the next one is."""
    numbers, moments = walk.numbers, few.phases(walk.down, walk.stride, walk.share)
    high = float(weight[:, swing.UP].mean())
    said = {name: over.way(numbers, half, height, walk.stride * apart) for name, height in ((FALLS, high), (STANDS, 0.0))}
    rows = {name: np.array([one.at(moment) for moment in moments]) for name, one in said.items()}
    nought = np.zeros(len(moments))
    even = np.array([few.places(numbers, moment, walk.outward)[0] for moment in moments]) + told.prints(walk)
    hip = walk.along[0] - even
    ways = {
        EVEN: np.zeros((len(moments), 2)),
        **rows,
        FALLS_AHEAD: np.column_stack([rows[FALLS][:, 0], nought]),
        STANDS_AHEAD: np.column_stack([rows[STANDS][:, 0], nought]),
        WEIGHT: np.column_stack([strayed(weight[:, swing.AHEAD], walk.stride, walk.down), nought]),
        HIP: np.column_stack([hip[:, swing.AHEAD], nought]),
    }
    loose = (walk.along[0] - weight)[:, [swing.AHEAD, swing.RIGHT]] * (1.0, walk.outward)
    return Going(walk, ways, said, walk.outward * hip[:, swing.RIGHT], loose, falls_in(walk.stride * apart, high))


def goings(deposit: bird.Deposit) -> list[Going]:
    """Both legs of the walking bird and of the running one."""
    out = []
    walkers = told.birds(deposit)
    for gait in bird.GAITS:
        pair = [one for one in walkers if one.kind == f"tinamou.{gait}"]
        half = 0.5 * abs(float((pair[0].along[0] - pair[1].along[0])[:, swing.RIGHT].mean()))
        weight, apart = weighed(deposit, gait), float(np.diff(deposit.motions[gait][0].times).mean())
        out += [going(one, half, weight @ one.axes, apart) for one in pair]
    return out


def place(ways: Mapping[str, Array], walk: told.Walk, numbers: Few, way: str, k: int, at: few.Moment, stands: Array) -> tuple[Array, Array]:
    """Where the rule is told the body and the foot's ground are at a moment: as at an even pace, and the body moved from there."""
    body, ground = told.told(walk, numbers, told.TOLD, k, at, stands)
    ahead, out = ways[way][k]
    body[:3, 3] += walk.axes[:, swing.AHEAD] * ahead + walk.axes[:, swing.RIGHT] * walk.outward * out
    return body, ground


def knees(every: Sequence[Going], jobs: int = 1) -> dict[str, dict[str, Any]]:
    """How far off the knee is by each way the hip may go, for each kind of walk, foot down and foot in the air."""
    asked, of = [], []
    for n, one in enumerate(every):
        walk = one.walk
        at, stands, numbers = few.phases(walk.down, walk.stride, walk.share), told.prints(walk), walk.numbers
        for way in WAYS:
            for k in walk.asked:
                body, ground = place(one.ways, walk, numbers, way, k, at[k], stands[k])
                asked.append(Asked(walk.leg, walk.model, body, ground, 1000 * n + k, PICKS if way == EVEN else 0, (told.LEAN,)))
                of.append((n, way, k))
    rows: dict[tuple[int, str, bool], list[float]] = {}
    for (n, way, k), found in zip(of, each(answered, asked, jobs), strict=True):
        walk = every[n].walk
        rows.setdefault((n, way, bool(walk.down[k])), []).append(told.off(walk, found[told.LEAN], k)[0])
        if way == EVEN:
            rows.setdefault((n, "none", bool(walk.down[k])), []).append(told.off(walk, found["none"], k)[0])
    out: dict[str, dict[str, Any]] = {}
    for gait in bird.GAITS:
        mine = [n for n, one in enumerate(every) if one.walk.kind == f"tinamou.{gait}"]
        out[gait] = {}
        for part, down in (("down", True), ("air", False)):
            told_by = {way: float(np.mean([np.median(rows[n, way, down]) for n in mine])) for way in (*WAYS, "none")}
            if not all(math.isfinite(one) for one in told_by.values()):
                fail(f"the {gait}: a leg does not reach at half its moments")
            pairs = {way: [(a, b) for n in mine for a, b in zip(rows[n, way, down], rows[n, EVEN, down], strict=True)] for way in WAYS[1:]}
            out[gait][part] = {
                "off": told_by,
                "moments": sum(len(rows[n, EVEN, down]) for n in mine),
                "nearer": {way: sum(a < b for a, b in both) for way, both in pairs.items()},
                "not_found": {way: sum(math.isinf(one) for n in mine for one in rows[n, way, down]) for way in WAYS},
            }
    return out


def spread(rows: Sequence[Array], down: Sequence[NDArray[np.bool_]], hips: Sequence[float]) -> float:
    """From the least to the most while the foot is down, in hip heights, the middle of the legs."""
    return float(np.mean([np.ptp(row[on]) / hip for row, on, hip in zip(rows, down, hips, strict=True)]))


def together(one: Array, other: Array) -> float:
    return float(np.corrcoef(one, other)[0, 1])


def gone(every: Sequence[Going]) -> dict[str, Any]:
    """How far each way takes the hip ahead of and behind an even pace, in hip heights, and how alike the falling body's is to the bird's own weight's."""
    out: dict[str, Any] = {}
    for gait in bird.GAITS:
        mine = [one for one in every if one.walk.kind == f"tinamou.{gait}"]
        hips = [one.walk.numbers.hip for one in mine]
        down = [one.walk.down for one in mine]
        out[gait] = {
            **{way: [float(np.mean([one.said[way].spread[axis] / hip for one, hip in zip(mine, hips, strict=True)])) for axis in (0, 1)] for way in SAID},
            WEIGHT: spread([one.ways[WEIGHT][:, 0] for one in mine], down, hips),
            HIP: [spread(rows, down, hips) for rows in ([one.ways[HIP][:, 0] for one in mine], [one.aside for one in mine])],
            "alike": {
                "ahead": [together(one.ways[FALLS][on, 0], one.ways[HIP][on, 0]) for one, on in zip(mine, down, strict=True)],
                "side": [together(one.ways[FALLS][on, 1], one.aside[on]) for one, on in zip(mine, down, strict=True)],
                "weight": [together(one.ways[FALLS][on, 0], one.ways[WEIGHT][on, 0]) for one, on in zip(mine, down, strict=True)],
            },
            "loose": [spread([one.loose[:, axis] for one in mine], down, hips) for axis in (0, 1)],
            "strides_in": mine[0].strides_in,
        }
    return out


def falls_in(seconds: float, height: float) -> float:
    return seconds / math.sqrt(height / sway.GRAVITY)


def rex(ours: Few, half: float, height: float) -> dict[str, Any]:
    """How far the two bodies would carry the Tyrannosaurus's hips ahead of and behind an even pace, at each pace its tail's swing allows."""
    out: dict[str, Any] = {STANDS: [far / ours.hip for far in over.way(ours, half, 0.0, 1.0).spread], "hip_m": ours.hip, "paces": {}}
    for name, rate in bones_sway.PACES.items():
        spread = over.way(ours, half, height, 2.0 / rate).spread
        out["paces"][name] = {"steps_a_second": rate, FALLS: [far / ours.hip for far in spread], "strides_in": falls_in(2.0 / rate, height)}
    return out


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--poses", type=Path, default=IN_USE.poses, help="the walk in use, from tools/bones_fall.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the poses the pictures show are written")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many poses are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones over: {message}")


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    film = walks.held(args.poses)
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in {"joined": let_out.JOINED, "fell": told.FELL}.items()}
    if clear.marked(film, [str(name) for name in film["walks"]]) != tables["fell"]["source"]["poses_sha256"]:
        fail("the Tyrannosaurus's poses are not the ones the saved table was made from")
    deposit = bird.opened(args.bird)
    every = goings(deposit)
    shown = next(one for one in every if one.walk.name == SHOWN)
    kept = range(len(shown.walk.down))[bird.FILMED]
    rows, bodies, lost = told.played(shown.walk, kept, args.jobs, DRAWN, partial(place, shown.ways))
    half = 0.5 * float(tables["joined"]["both"]["hip_centres_apart"]["carried"])
    found = {
        "goes": gone(every),
        "knee": knees(every, args.jobs),
        "stride": {"leg": SHOWN, **told.strode(shown.walk, kept, rows, lost, DRAWN)},
        "tyrannosaurus": rex(told.tyrannosaurus(film), half, float(tables["fell"]["height_m"])),
    }
    source = {"bird": bird.SOURCE, "numbers": {"table": "bones-v29"}, "tyrannosaurus": {"table": tables["fell"]["version"], "walk": IN_USE.name, "poses_sha256": tables["fell"]["source"]["poses_sha256"]}}
    table = {"about": ABOUT, "version": VERSION, "source": source, **tidy(found, WRITTEN)}
    said = "bones over: the knee of the foot that is down is " + " and ".join(
        f"{off[EVEN]:.2f} thighs off at an even pace, {off[FALLS]:.2f} as a falling body goes and {off[STANDS]:.2f} as a standing one does in a bird that {gait}s" for gait, off in ((gait, found["knee"][gait]["down"]["off"]) for gait in bird.GAITS)
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    held: dict[str, Any] = bird.seen(deposit, bird.case(deposit.read, *deposit.motions["walk"], "walk", "right"), rows, DRAWN, bodies)
    np.savez_compressed(args.film, **held, lost=lost)
    print(said)


if __name__ == "__main__":
    main()
