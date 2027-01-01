"""Let the crocodile base's tail down to the ground and trail it along, by how living ones carry theirs.

    build/env/.venv/bin/python -I tools/bones_droop.py
    build/env/.venv/bin/python -I tools/bones_droop.py --verify

The walk of Bones V45 holds the tail out behind the animal as level as a
plank. Living crocodilians do not. Most of their trackways have a mark the
tail left, and in photographs of them walking the tail leaves the hips level,
bends down and lies on the ground from about half way.

Here the scanned tail is taken for twelve stiff lengths, each with the weight
of its own flesh and a spring where it meets the next, hung from the hips and
let down. One number says how stiff the whole is. It is set by the outline of
one tail, measured in a photograph of an alligator on a level road, and asked
of what it was not set by: where two other animals' tails touch the ground,
and how much of an alligator's weight its tail was found to put there.

Seen from above, the part that is held up bends evenly from where the hips
point to where the trail points, and the part on the ground follows where its
front end goes. `tools/bones/droop.py` has the sums.

Only the twelve bones of the tail move otherwise than in Bones V45. It reads
what that study and Bones V44 wrote under `build/`, and no scan.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as hang
import numpy as np
from bones import coat, droop, skin, wave
from bones.droop import Rest, Row, Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_coat import Hung

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v46"
OUT = ROOT / "docs" / "bones" / "v46" / "droop.json"
FILM = ROOT / "build" / "bones" / "v46" / "coat.npz"
LEVEL, WALK = ROOT / "build" / "bones" / "v44" / "coat.npz", ROOT / "build" / "bones" / "v45" / "coat.npz"
AGREES, WRITTEN = 1e-3, 4
# The photograph the stiffness is set by, as it was measured on a screen on which it is 1186 dots wide: the hip, the tip of the tail, the road under the tail, and how low the tail's underside is at so many places. Between the last place on the road and the first off it the tail cannot be told from its own shadow.
PHOTO: dict[str, Any] = {
    "page": "https://commons.wikimedia.org/wiki/File:Alligator_Walking,_NPSPhoto,_R._Cammauf_(9099204053).jpg",
    "by": "R. Cammauf, Everglades National Park, National Park Service, 13 March 2006", "rights": "public domain", "animal": "American alligator, on a level road", "read_on": "2027-01-01",
    "hip": 585.0, "tip": 133.0, "road": 497.0, "give": 2.0,
    "under": [
        [150, 495], [170, 495], [190, 496], [210, 496], [230, 496], [250, 497], [270, 497], [290, 497], [310, 497], [320, 497],
        [350, 489], [360, 487], [370, 485], [380, 482], [390, 478], [400, 475], [410, 472], [420, 468], [430, 465], [440, 461],
        [450, 458], [460, 455], [470, 452], [480, 448], [490, 447], [500, 445], [510, 443], [520, 441], [530, 439], [540, 436],
    ],
}  # fmt: skip
# The other two in which a whole tail is seen from the side on a walking animal. Only the hip, the tip and where the tail first meets the ground could be told, each by eye.
OTHERS: dict[str, Any] = {
    "alligator": {"page": "https://commons.wikimedia.org/wiki/File:Creole_Nature_Trail_-_Gator_Walking_Across_Path_-_NARA_-_7717858.jpg", "by": "Federal Highway Administration, in the US National Archives, 7717858", "rights": "public domain", "animal": "American alligator, on uneven grass", "hip": 690.0, "tip": 1195.0, "touch": 923.0},
    "crocodile": {"page": "https://commons.wikimedia.org/wiki/File:Walking_crocodile_(106032333).jpg", "by": "Wildmishra, from 500px", "rights": "CC BY 3.0", "animal": "crocodile whose species is not given, on sand", "hip": 612.0, "tip": 172.0, "touch": 398.0},
}
SOURCES: dict[str, Any] = {
    "photo": PHOTO,
    "others": OTHERS,
    # How much of an alligator its tail weighs, as the first of these gives it from two others, of which the second is the older.
    "share": {"doi": ["10.1111/joa.14011", "10.1242/jeb.00774"], "share": [0.20, 0.28]},
    # What the tail was found to bear of a walking alligator. Only the paper's abstract could be read here, and it has no such number: this is what a search shows others quoting from it.
    "load": {"doi": "10.1242/jeb.00774", "share": 0.118, "read": "at second hand"},
    "marks": {"doi": ["10.1080/10420940.2017.1350856"]},
}
# The skin of the tail is cut across so often, in millimetres, and what a limb holds so much of is left out.
SLAB, LIMB = 4.0, 0.3
# How a joint's stiffness goes with the width and the depth of the tail there: as a solid bar's does when it is bent downwards, or otherwise.
LAWS: dict[str, tuple[float, float]] = {"bar": (1.0, 3.0), "sheet": (1.0, 2.0), "same": (0.0, 0.0)}
USED = "bar"
# The tail is said to touch where it is so near the ground, as a share of the way from the hip to its tip: less cannot be seen in the photographs.
SEEN = 0.01
RUBBED = (0.5, 1.0)
# A ring of skin round a joint is what the bones on both its sides each hold so much of, if that is so many corners.
RING, FEW = 0.3, 20
HIPS = "trunk"

ABOUT = {
    "units": "degrees, millimetres of the scan, or shares. A place along the tail is told as a share of the way from the hip joint to the tip, seen from the side. A weight is a share of the whole animal's",
    "tail": "share: how much of the body's room the tail behind its first joint takes, by the hull round each slice of it; published: what others weighed. clear: how far the underside is off the ground while the tail is held level, [least, most]. long: the length of its bones",
    "level": "how far the underside of the tail held level is from the photographed one, as the root of the mean square, in hundredths of the way from the hip to the tip; rigid: the same for a tail let down at the hips alone until its tip touches. read: how far one dot of reading the photograph either way comes to, times the dots that it may be wrong by",
    "laws": "three ways for the joints to share the stiffness: bar, as the width times the cube of the depth of the tail at each, which is how a solid bar resists; sheet, as the width times the square; same, all alike. off: how far the best of each is from the photographed tail, as in level; high: how much higher the hips of that best one are than the scan's. stiff: how stiff the first length is, as the whole animal's weight times a square millimetre. touch: where the underside comes within a hundredth of the ground. load: what the tail puts on the ground; centre: where that acts as one",
    "used": "the bar, at the scan's own height. off: as above. bends: how far each joint bends, down being more; slope: the steepest any length is. touch, load and centre: as above. unheld: the most the load could be, were nothing at the hips to hold the tail up, if it rests where the load acts and if it rests where it first touches. seen: where the tails in the three photographs touch, and in the first by how much the reading may be out",
    "stiffness": "the same with half and twice the stiffness, and with the ground pulling back half as hard as the tail presses on it and just as hard",
    "above": "held: how many lengths are held up, the trail beginning at the joint nearest to where the load acts. sway: how far to each side each joint and the tip go. joint: the most any joint bends to one side. mark: how far to each side the first place that trails goes, and the tip. before: the most of the sway in Bones V45. sooner: mark, were the trail to begin where the tail is first seen to touch.",
    "skin": "the walk of docs/bones/v45 and this one, by the measures docs/bones/v39 explains, both by the same corners of the bones. round: how thick the tail's skin is round its joints beside the scan, [least, most] of all joints and moments, and joints is of how many. sunk: how far below the ground the lowest corner of the tail is at any moment",
    "supposed": "that the tail's flesh weighs the same everywhere and the body's as much, lungs and all; that the tail is straight when nothing bends it, as the scan's bones are laid; that what holds it up is springs at its joints and a living animal does no more with its muscles than that; that it leaves the hips level and the hips neither rise nor tip; that the scanned alligator carries its tail as the photographed one does for its size; that a length on the ground never slips sideways, where a real one would cut its corners and leave a straighter mark; and all that docs/bones/v45 supposes of the walk",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones droop: {message}")


# The scanned tail.


@dataclass(frozen=True)
class Tail:
    """The scanned tail held level: its bones' names, its joints and far end ahead, up and to the right of the ground under the hips, the hip joint's place ahead, and slices of its flesh: where the middle and the lowest of each is, seen from the side, its share of the body, its width and its depth."""

    names: list[str]
    joints: Array
    hip: float
    middle: Array
    under: Array
    weight: Array
    wide: Array
    deep: Array

    @property
    def far(self) -> float:
        """From the hip joint to the tip, seen from the side."""
        return float(self.hip - self.joints[-1, 0])

    def of(self, places: Array) -> Whole:
        """Which length each place along the tail is of."""
        out: Whole = np.clip(np.searchsorted(-self.joints[1:-1, 0], -places, side="right"), 0, len(self.names) - 1)
        return out

    def along(self, back: Array | float) -> Any:
        """So far behind the first joint, as a share of the way from the hip to the tip."""
        return (self.hip - self.joints[0, 0] + back) / self.far


def carried(film: Mapping[str, Any], k: int) -> Array:
    """Where the skin is at one moment."""
    return skin.skinned(film["points"], film["shares"], film["moves"][:, k])


def called(film: Mapping[str, Any]) -> list[str]:
    return [str(name) for name in film["names"]]


def at(move: Array, place: Array) -> Array:
    out: Array = move[:3, :3] @ place + move[:3, 3]
    return out


def sliced(film: Mapping[str, Any]) -> Tail:
    """The tail of a walk that holds it level, as it stands at the first moment."""
    from scipy.spatial import ConvexHull

    names, moves = called(film), film["moves"][:, 0]
    own = [name for name in names if name.startswith("tail.")]
    rows = [names.index(name) for name in own]
    joints = np.array([*(at(moves[n], film["heads"][n]) for n in rows), at(moves[rows[-1]], film["tails"][rows[-1]])])
    hip = float(at(moves[names.index("right.RFemur")], film["heads"][names.index("right.RFemur")])[0])
    there = carried(film, 0)
    limbs = film["shares"][:, [n for n, name in enumerate(names) if name.startswith(hang.SIDES)]].sum(axis=1)
    flesh = there[(limbs < LIMB) & (there[:, 0] < joints[0, 0])]
    which = np.floor((joints[0, 0] - flesh[:, 0]) / SLAB).astype(int)
    found = []
    for n in range(which.max() + 1):
        ring = flesh[which == n]
        if len(ring) < FEW:
            continue
        hull = ConvexHull(ring[:, 1:])
        found.append([n, joints[0, 0] - (n + 0.5) * SLAB, ring[hull.vertices, 1].mean(), *ring[ring[:, 1].argmin(), :2], hull.volume * SLAB, np.ptp(ring[:, 2]), np.ptp(ring[:, 1])])
    # A slice with too few corners to be measured is as the ones beside it have it, and keeps its weight.
    told = np.column_stack([np.interp(np.arange(found[0][0], found[-1][0] + 1), np.array(found)[:, 0], one) for one in np.array(found).T[1:]])
    return Tail(own, joints, hip, told[:, :2], told[:, 2:4], told[:, 4] / coat.volume(there, coat.halved(film["faces"])), told[:, 5], told[:, 6])


def as_row(tail: Tail, law: tuple[float, float]) -> Row:
    """The tail as the sums ask for it. A joint's spring gives over half of each length beside it. The hips do not give."""
    own, many = tail.of(tail.middle[:, 0]), len(tail.names)
    weight = np.bincount(own, tail.weight, many)
    middle = np.column_stack([np.bincount(own, tail.weight * tail.middle[:, way], many) / weight for way in range(2)])
    wide, deep = (np.bincount(own, one, many) / np.bincount(own, minlength=many) for one in (tail.wide, tail.deep))
    there = np.array([np.r_[one[0], 0.5 * (one[1:] + one[:-1])] for one in (wide, deep)])
    hard = there[0] ** law[0] * there[1] ** law[1]
    long = -np.diff(tail.joints[:, 0])
    span = np.r_[0.5 * long[0], 0.5 * (long[1:] + long[:-1])]
    return Row(tail.joints[:, :2], weight, middle, tail.under, tail.of(tail.under[:, 0]), hard / hard[0] / span)


# The photograph.


def photographed() -> tuple[Array, Array]:
    """The underside of the photographed tail: where each place is along it, and how high, both as shares of the way from the hip to the tip."""
    under, far = np.array(PHOTO["under"], dtype=float), PHOTO["hip"] - PHOTO["tip"]
    return (PHOTO["hip"] - under[:, 0]) / far, (PHOTO["road"] - under[:, 1]) / far


def off(tail: Tail, posed: droop.Posed) -> float:
    """How far a tail's underside is from the photographed one: the root of the mean square, in hundredths of the way from the hip to the tip."""
    along, high = photographed()
    return 100.0 * float(np.sqrt(np.mean((droop.outline(posed, along * tail.far - (tail.hip - tail.joints[0, 0])) / tail.far - high) ** 2)))


def nearest(tail: Tail, row: Row) -> tuple[float, float]:
    """How stiff the tail must be and how much higher the hips, for its underside to come nearest to the photographed one."""
    from scipy.optimize import minimize

    def missed(asked: Array) -> float:
        return off(tail, droop.let_down(row.higher(100.0 * asked[1]), float(np.exp(asked[0]))).at)

    size = float(row.weight.sum()) * tail.far**2
    found = min((minimize(missed, (np.log(part * size), 0.0), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9, "maxfev": 400}) for part in (0.03, 0.1)), key=lambda one: float(one.fun))
    return float(np.exp(found.x[0])), 100.0 * float(found.x[1])


def rigid(row: Row) -> droop.Posed:
    """The row bent at its first joint alone, until it touches the ground."""
    from scipy.optimize import brentq

    def lowest(turn: float) -> float:
        return float(droop.posed(row, np.full(len(row.weight), turn)).under[:, 1].min())

    return droop.posed(row, np.full(len(row.weight), brentq(lowest, 0.0, 0.5)))


def told(tail: Tail, rest: Rest) -> dict[str, float]:
    return {"touch": float(tail.along(droop.touches(rest.at, SEEN * tail.far))), "load": rest.load, "centre": float(tail.along(rest.centre))}


def unheld(tail: Tail, rest: Rest) -> list[float]:
    """What the tail would put on the ground if nothing at the hips held it up, were it to rest where the load acts, and where it first touches."""
    lever = float(tail.weight @ (tail.joints[0, 0] - tail.middle[:, 0]))
    return [lever / rest.centre, lever / droop.touches(rest.at, SEEN * tail.far)]


def touching(one: Mapping[str, Any]) -> float:
    return float((one["touch"] - one["hip"]) / (one["tip"] - one["hip"]))


def seen() -> dict[str, Any]:
    """Where the photographed tails first touch the ground. In the first that is between the last place on the road and the first off it."""
    along, high = photographed()
    lifted = high > PHOTO["give"] / (PHOTO["hip"] - PHOTO["tip"]) * 1.5
    return {"first": [float(along[lifted].max()), float(along[~lifted].min())], **{name: touching(one) for name, one in OTHERS.items()}}


# The walk.


def turning(level: Mapping[str, Any], walk: Mapping[str, Any]) -> Array:
    """How far the hips are turned to the right at every moment of a walk, beside one that does not turn them."""
    one, other = (film["moves"][called(film).index(HIPS), :, :3, :3] for film in (walk, level))
    by = np.einsum("kij,klj->kil", one, other)
    out: Array = np.degrees(np.arctan2(by[:, 2, 0], by[:, 0, 0]))
    return out


def trail(tail: Tail, rest: Rest, hips: wave.Wave, held: int, stride: float, moments: int) -> tuple[Array, Array]:
    """The heading of every length at every moment, and where every joint and the tip are, ahead and to the right of where the hips began."""
    long = -np.diff(rest.at.joints[:, 0])

    def root(share: Array) -> Array:
        by = np.radians(hips.at(share))
        return np.column_stack([stride * share + tail.joints[0, 0] * np.cos(by), tail.joints[0, 0] * np.sin(by)])

    headings = droop.trailed(root, hips.at, list(long), held, stride, moments)
    return headings, droop.back_along(root(np.arange(moments) / moments), headings, list(long))


def dragged(level: Mapping[str, Any], walk: Mapping[str, Any], tail: Tail, rest: Rest, headings: Array) -> Array:
    """Every bone's matrices, with those of the tail let down and trailing."""
    moves = np.array(walk["moves"], dtype=float)
    straight, names = called(level), called(walk)
    for k in range(moves.shape[1]):
        ahead = level["moves"][straight.index(HIPS), k, :3, 3] - level["moves"][straight.index(HIPS), 0, :3, 3]
        first = names.index(tail.names[0])
        by = droop.placed(tail.joints + ahead, rest.turns, headings[k], at(moves[first, k], walk["heads"][first]))
        for name, one in zip(tail.names, by, strict=True):
            moves[names.index(name), k] = one @ level["moves"][straight.index(name), k]
    return moves


def hung(film: Mapping[str, Any], moves: Array) -> Hung:
    """The skin of a saved walk on bones that move so, with some of every bone's corners."""
    whose = film["bones.whose"]
    some = np.concatenate([(mine := np.flatnonzero(whose == n))[:: max(1, len(mine) // hang.CORNERS)] for n in np.unique(whose)])
    return Hung(film["points"], coat.halved(film["faces"]), film["shares"].astype(float), film["bones.points"][some], whose[some], called(film), moves)


def rings(one: Hung, names: Sequence[str]) -> dict[str, Whole]:
    """The skin round each joint of the tail that has enough of it, by the length behind the joint."""
    row = [one.names.index(name) for name in (HIPS, *names)]
    found = {one.names[b]: np.flatnonzero(np.minimum(one.shares[:, a], one.shares[:, b]) > RING) for a, b in pairwise(row)}
    return {name: ring for name, ring in found.items() if len(ring) >= FEW}


def sunk(one: Hung, names: Sequence[str], moments: Sequence[int]) -> float:
    """How far below the ground the tail's lowest corner is at any moment; less than nought is above it."""
    mine = one.shares[:, [one.names.index(name) for name in names]].sum(axis=1) > 0.5
    return -float(min(skin.skinned(one.points[mine], one.shares[mine], one.moves[:, k])[:, 1].min() for k in moments))


def worn(one: Hung, names: Sequence[str]) -> dict[str, Any]:
    """How the skin fares in a walk."""
    moments, joints = range(0, one.moves.shape[1], hang.EVERY), rings(one, names)
    if len(joints) < len(names) // 2:
        fail(f"only {len(joints)} joints of the tail have skin round them")
    found = hang.measured(one, skin.skinned, moments, coat.volume(one.points, one.faces), joints)
    thick = np.array(list(found.pop("girth").values()))
    return found | {"round": [float(thick[:, 0].min()), float(thick[:, 1].max())], "joints": len(joints), "sunk": sunk(one, names, moments)}


def studied(level: Mapping[str, Any], walk: Mapping[str, Any]) -> tuple[dict[str, Any], Array, dict[str, Any]]:
    """The table, every bone's matrices, and what the pictures ask for."""
    tail = sliced(level)
    stride, moments = float(walk["stride"]), walk["moves"].shape[1]
    laws: dict[str, Any] = {}
    stiff = {}
    for name, law in LAWS.items():
        row = as_row(tail, law)
        stiff[name], high = nearest(tail, row)
        rest = droop.let_down(row.higher(high), stiff[name])
        laws[name] = {"off": off(tail, rest.at), "high": high, "stiff": stiff[name], **told(tail, rest)}
    row = as_row(tail, LAWS[USED])
    rest = droop.let_down(row, stiff[USED])
    others = {"half": droop.let_down(row, 0.5 * stiff[USED]), "twice": droop.let_down(row, 2.0 * stiff[USED]), **{f"rubbed {by:g}": droop.let_down(row, stiff[USED], by) for by in RUBBED}}
    hips, _ = wave.fitted(np.arange(moments) / moments, turning(level, walk))
    back = rest.at.joints[0, 0] - rest.at.joints[:, 0]
    held, sooner = (int(np.clip(np.abs(back - place).argmin(), 1, len(tail.names) - 1)) for place in (rest.centre, droop.touches(rest.at, SEEN * tail.far)))
    headings, ends = trail(tail, rest, hips, held, stride, moments)
    _, early = trail(tail, rest, hips, sooner, stride, moments)
    sway = 0.5 * np.ptp(ends[:, :, 1], axis=0)
    moves = dragged(level, walk, tail, rest, headings)
    before, now = hung(walk, np.array(walk["moves"], dtype=float)), hung(walk, moves)
    names, tip = called(walk), tail.names[-1]
    was = np.array([[at(walk["moves"][names.index(name), k], walk["heads"][names.index(name)])[2] for name in tail.names] + [at(walk["moves"][names.index(tip), k], walk["tails"][names.index(tip)])[2]] for k in range(moments)])
    flat = droop.posed(row, np.zeros(len(tail.names)))
    result = {
        "tail": {"share": float(tail.weight.sum()), "published": SOURCES["share"]["share"], "clear": [float(tail.under[:, 1].min()), float(tail.under[:, 1].max())], "long": float(np.linalg.norm(np.diff(tail.joints, axis=0), axis=1).sum())},
        "level": {"off": off(tail, flat), "rigid": off(tail, rigid(row)), "read": 100.0 * PHOTO["give"] / (PHOTO["hip"] - PHOTO["tip"])},
        "laws": laws,
        "used": {"off": off(tail, rest.at), "bends": np.degrees(rest.bends).tolist(), "slope": float(np.degrees(rest.turns.max())), **told(tail, rest), "unheld": unheld(tail, rest), "published load": SOURCES["load"]["share"], "seen": seen()},
        "stiffness": {name: {**told(tail, one), "bend": float(np.degrees(np.abs(one.bends).max()))} for name, one in others.items()},
        "above": {"held": held, "sway": sway.tolist(), "joint": float(np.abs(np.diff(np.column_stack([hips.at(np.arange(moments) / moments), headings]), axis=1)).max()), "mark": [float(sway[held]), float(sway[-1])], "before": float(0.5 * np.ptp(was, axis=0).max()), "sooner": [float(0.5 * np.ptp(early[:, sooner, 1])), float(0.5 * np.ptp(early[:, -1, 1]))]},
        "skin": {"level": worn(before, tail.names), "dragged": worn(now, tail.names)},
    }  # fmt: skip
    photo = photographed()
    drawn = {"photo.along": photo[0], "photo.high": photo[1], "level.under": flat.under, "rest.under": rest.at.under, "rest.joints": rest.at.joints, "hip": np.array(tail.hip), "far": np.array(tail.far), "mark": ends, "held": np.array(held)}
    return result, moves, drawn


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--level", type=Path, default=LEVEL, help="the walk with a straight tail that tools/bones_tail_back.py wrote")
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk that swings, which tools/bones_wave.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the walk is written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    with np.load(args.level) as one, np.load(args.walk) as two:
        level, walk = {name: one[name] for name in one.files}, {name: two[name] for name in two.files}
    if level["points"].shape != walk["points"].shape or np.abs(level["points"] - walk["points"]).max() > 1e-6:
        fail("the two walks are not of the same skin")
    result, moves, drawn = studied(level, walk)
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    used, above = result["used"], result["above"]
    line = (
        f"bones droop: let down, the tail touches the ground {100 * used['touch']:.0f}% of the way from the hip to its tip, {used['off']:.2f} hundredths of that way from the photographed one where it was {result['level']['off']:.1f} held level"
        f"; it puts {100 * used['load']:.1f}% of the animal on the ground, no joint bends over {max(abs(one) for one in used['bends']):.0f} degrees, and its mark sways {above['mark'][0]:.0f} mm"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    kept = {name: one for name, one in walk.items() if not name.startswith("steps.") and name != "moves"}
    np.savez_compressed(args.film, **kept, moves=moves, **drawn)
    print(line)


if __name__ == "__main__":
    main()
