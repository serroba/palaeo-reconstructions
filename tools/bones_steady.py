"""Let the walking chicken hold its head still: a neck of joints on a level body, and a head that goes as a filmed chicken's does.

    python tools/bones_steady.py --bird pcbi.1008843.s006.zip
    python tools/bones_steady.py --bird pcbi.1008843.s006.zip --verify

The first writes the table and what the picture tool draws. The second fails
unless the saved table is what is found. Both need what `tools/bones_mend.py`
wrote, and `tools/bones_coat_join.py` for `chicken-toes-apart`.

`tools/bones_chicken.py` walks the scanned chicken with its neck and head as
stiff as they lay, and with its trunk tipped up as a tinamou's is. Here the
legs go on as they did. The trunk is turned about the hips until its back is
level, as a filmed chicken's is. The neck is cut in lengths as long as its
bones repeat, and may bend where and as far as a turkey's does. The head's
course over the ground is a filmed chicken's. Where the head is held, how high
and how far ahead, is not taken from any film: `tools/bones/steady.py` seeks
the place that bends the neck least, and the film and some photographs are
held against what it finds.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_chicken as stiff
import bones_coat as hang
import bones_four as four
import bones_mend as mended
import numpy as np
from bones import coat, gait, skin, steady
from bones.gait import RIGHT
from bones.mend import Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_coat import Hung
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v47"
OUT = ROOT / "docs" / "bones" / "v47" / "steady.json"
FILM = ROOT / "build" / "bones" / "v47" / "steady.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "scan": mended.SOURCES["scan"],
    "stride": bird.SOURCE,
    "film": {"doi": "10.1371/journal.pone.0088458", "file": "Video S1, the control bird", "licence": "CC BY", "read": "in a browser, from the copy on Wikimedia Commons"},
    "neck": {"doi": "10.1186/s12983-017-0223-z", "figures": [6, 10], "licence": "CC BY 4.0", "read": "by eye, off the figures"},
    "beside": {"doi": "10.1111/ibi.12115", "what": "how long a tinamou holds its head still at each speed"},
    "photographs": {"from": "https://commons.wikimedia.org/wiki/Category:Walking_chickens", "read": "by eye, against a grid", "named": ["Australorps henne", "Busteni - chicken", "Cory's chickens 03", "Cory's chickens 08", "Cory's chickens 09", "Mirîşk", "Poule 02, Sayada", "Schwedisches Blumenhuhn, Henne", "Weißes Haushuhn"]},
}

# A filmed chicken, seen from its right side as it walks. One row for each picture of the film that differs from the last: how far ahead its eye is, how far down the eye is, and how far ahead a dark patch on its side is, in the film's own dots. Found by matching a piece of one picture in the others.
SEEN = np.array([
    (243.9, 184.8, 165.7), (262.9, 182.5, 178.7), (285.1, 183.0, 191.7), (307.2, 186.2, 206.5), (328.5, 187.9, 218.6), (345.9, 189.8, 228.6), (358.4, 189.9, 236.4),
    (364.8, 190.8, 243.8), (365.6, 190.6, 249.6), (366.0, 191.0, 255.0), (365.8, 190.9, 260.0), (365.7, 191.1, 265.9), (365.7, 191.2, 272.4), (368.4, 190.9, 280.3),
    (384.3, 187.3, 289.4), (412.0, 186.6, 301.5), (439.2, 188.1, 316.1), (463.5, 191.1, 331.3), (483.5, 193.3, 346.3), (498.2, 195.9, 360.3), (505.9, 196.8, 371.8),
    (507.4, 197.3, 382.1), (507.3, 197.2, 390.9), (507.4, 197.1, 400.2), (507.3, 197.0, 408.5), (507.4, 197.0, 416.8), (513.8, 195.3, 426.8),
    (532.6, 192.7, 440.9), (556.8, 191.3, 455.8), (581.0, 192.7, 471.9), (603.1, 193.4, 486.2), (620.9, 194.9, 498.2), (633.1, 195.5, 508.5),
])  # fmt: skip
# Read by eye off the same film: in which pictures a foot comes down, where the ground and the back's top are, how far ahead the shank of the standing foot meets the ground in each hold, and how far under its eye and ahead of it the tip of its beak is.
LANDS, GROUND, BACK, SHANK, BEAK = (14.0, 26.5), 347.0, 203.0, (230.0, 361.0), ((29.0, 15.0), (27.0, 16.5), (22.0, 16.0), (22.0, 18.0))
# An eye that goes on by less than this share of a step between two pictures is seen as still.
STILL = 0.01
# How many pictures before a hold and after its last but one the head may be foremost and hindmost over the body.
ABOUT_IT = (5, 5)
# The nine photographs named above, of chickens that walk, seen from the side: how high the eye and the top of the back are over the ground, in hundredths of the picture's height.
PHOTOGRAPHS = ((63.3, 57.3), (60.7, 48.0), (55.3, 42.7), (66.0, 46.7), (79.0, 60.3), (56.0, 53.3), (75.3, 44.3), (70.7, 63.3), (67.0, 58.7))
# How far each joint of a turkey's neck goes: between which two bones of the neck, counted from the skull, the middle of the way it bends, more than nothing upwards, how far it bends from end to end, and how far it can be wrung, in degrees.
TURKEY = {3.5: (-19.0, 64.0, 54.0), 4.5: (-14.0, 70.0, 44.0), 5.5: (5.5, 73.0, 10.0), 6.5: (28.0, 74.0, 8.0), 8.5: (23.5, 55.0, 12.0), 9.5: (25.0, 72.0, 12.0)}
# A tinamou holds its head for so much of a bob, and for so much less with every metre a second. Its hip is so high over the ground, in millimetres.
TINAMOU, HIGH = (0.59, 0.31), 170.0

# The lumps the neck's bones are in, from the body, those whose waves tell how long one bone is, and between which two lengths that is sought, in millimetres.
LUMPS, WAVY, SOUGHT = ("Neck4", "Neck3", "Neck1"), ("Neck4", "Neck3"), (9.0, 19.0)
HEAD = "Skull"
# How far apart the places along a lump are, and how much of it each is the middle of.
ALONG, WIDE = 4.0, 3.0
# In the scan's own pose, where the ring of bone in the eye is, and the tip of the beak.
EYE, TIP = np.array([-12.1, 14.7, -284.6]), np.array([-8.7, 1.5, -321.6])
# The way ahead, up and to the right of a bone as it was published.
AXES = np.column_stack([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
# A length with fewer corners of bone than this has no bone of its own, and a line of so many places stands for it.
BARE, ROD = 200, 12
# Where the back's top is asked, ahead of the hips and behind them, and how near the middle.
OVER, MIDDLE, SPANS = (-110.0, 40.0), 10.0, 12
# The head's place is sought from these, ahead of the neck's first joint and over it, at every so many moments.
FROM, SPARSE = ((40.0, 110.0), (60.0, 80.0)), 4
# How much of what wrings the neck is let in where it meets the skull, in degrees, as in the joints nearest to it.
AT_SKULL = 54.0
RING = 0.3
# How many lengths the neck is also tried with.
OTHERS = (9, 11, 12)

ABOUT = {
    "units": "millimetres, degrees, or shares; [least, most] over the moments",
    "film": "period: pictures to a step; steps: how far the head goes in each of the three thrusts, in the film's dots, the middle one alone seen whole; share: how much of a step the eye rests wholly when a smooth course is laid on it, and seen: how much of it the eye goes on by less than a hundredth of a step between two pictures; sharp: how much more sharply a thrust starts than it ends, one where it does not; begins: how long after a foot comes down a thrust begins, as a share of a step; off: how far the eye is from that course; swing: how far the head goes back over the body about each hold, from where it is foremost to where it is hindmost, in steps",
    "bone": "how far apart the waves of two lumps of the neck's bones are, in height and in width, and how strongly they come again",
    "neck": "long: how long it is from its first joint to the skull; lengths: how many that makes; bare: those the scan has no bones of; wrung: how far it lay wrung in the scanner",
    "walk": "as tools/bones_chicken.py has it: a stride, and how fast it goes, in metres a second",
    "trunk": "how far the back rises ahead: in the scan, as tools/bones_chicken.py walks it, and here",
    "place": "where the head is held. effort: how far the joints are from their middles, in shares of their reach; ahead and up: where the skull's joint is from the neck's first; eye: how high it is, in heights of the back, and how far ahead of the standing foot, and of the breast as a hold begins and as it ends, in the same; swing: how far the head goes back over the body, in steps",
    "tipped": "the same with the trunk as it was",
    "beside": "the film's and the photographs' own, in heights of the back with its feathers; seen: how much of a step a tinamou would be seen to hold its head at this speed",
    "used": "how much of its reach each joint uses at most, from the body to the head",
    "skull": "how far the skull is bent on the neck, more than nothing upwards",
    "still": "how far the eye goes ahead or up while it is held, here and with the neck stiff; aside: how far it goes to its side with the body, in both",
    "otherwise": "where the head would be held were the neck cut in so many lengths, and the most any joint would use of its reach",
    "skin": "as in docs/bones/v39/coat.json; neck: the least and the most girth at each of its joints",
    "ground": "as in docs/bones/v43/chicken.json",
    "supposed": "that the chicken's neck bends where and as far as a turkey's; that what bends its joints least is where the head is held; that the bones the scan lacks are as long as the others; that the head goes from side to side with the body, turns to no side and keeps its tilt; that the wings and the tail stay as they lay",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones steady: {message}")


@dataclass(frozen=True)
class Bob:
    """How a filmed head goes: pictures to a step, how long the step is, for which share of it the head rests, how far into a step a thrust begins, and how sharply it starts. `seen` has each picture's time, in steps from where a thrust begins, and how far the eye has gone since, in steps."""

    period: float
    step: float
    share: float
    begins: float
    sharp: float
    seen: Array
    said: dict[str, Any]


def bobbed() -> Bob:
    """A smooth course laid on the filmed eye, each of its three thrusts with a start and a length of its own, and what else the film tells."""
    at, eye = np.arange(len(SEEN), dtype=float), SEEN[:, 0]

    def course(asked: Array) -> Array:
        # `first` is where the eye is held between the first thrust and the second.
        first, lasts, sharp, *more = asked
        begins, steps = more[:3], more[3:]
        out: Array = first - steps[0] + sum(far * steady.thrust((at - one) / lasts, sharp) for one, far in zip(begins, steps, strict=True))
        return out

    low, high = [300.0, 4.0, 0.3, -5.0, 8.0, 20.0, *[100.0] * 3], [420.0, 13.0, 2.0, 3.0, 15.0, 28.0, *[200.0] * 3]
    found = min((least_squares(lambda asked: course(asked) - eye, [366.0, lasts, 0.8, -1.0, 12.0, 25.0, *[140.0] * 3], bounds=(low, high), x_scale=[10.0, 1.0, 0.1, 1.0, 1.0, 1.0, *[10.0] * 3]) for lasts in (6.0, 8.0, 10.0)), key=lambda one: float(one.cost))
    first, lasts, sharp, *more = (float(one) for one in found.x)
    starts, steps = np.array(more[:3]), more[3:]
    period, step = float(np.diff(starts).mean()), steps[1]
    share = 1.0 - lasts / period
    still = np.flatnonzero(np.abs(np.diff(eye)) < STILL * step)
    holds = [run for run in np.split(still, np.flatnonzero(np.diff(still) > 1) + 1) if len(run) > 1]
    over = eye - SEEN[:, 2]
    after = (starts[1:] - LANDS) / period
    said = {
        "period": period, "steps": steps, "share": share, "sharp": sharp, "seen": float(np.mean([len(run) for run in holds]) / period), "begins": float(after.mean()), "off": float(np.sqrt(np.mean(found.fun**2)) / step),
        # From where the head is foremost over the body, in the end of a thrust, to where it is hindmost, as the next has just begun.
        "swing": [float(np.ptp(over[max(run[0] - ABOUT_IT[0], 0) : run[-1] + ABOUT_IT[1]])) / step for run in holds], "holds": len(holds),
    }  # fmt: skip
    return Bob(period, step, share, float(after.mean()), sharp, np.column_stack([(at - starts[1]) / period, (eye - first) / step]), said)


def seen_still(eye: Array, stride: float, period: float) -> float:
    """For which share of a stride an eye would be seen as still, in pictures as far apart as the film's."""
    moments = len(eye)
    later = np.arange(moments) + 0.5 * moments / period
    gone = np.interp(later, np.arange(2 * moments), np.concatenate([eye, eye + stride])) - eye
    return float((np.abs(gone) < STILL * 0.5 * stride).mean())


def eyes() -> dict[str, Any]:
    """Where living chickens hold their eye: one of a film, and some of photographs, in heights of the back."""
    tall = GROUND - BACK
    held = [float(np.median(SEEN[run, k])) for run in (slice(8, 13), slice(21, 26)) for k in (0, 1)]
    ahead, down = np.array(held[::2]), np.array(held[1::2])
    high = sorted(eye / back for eye, back in PHOTOGRAPHS)
    return {"film": {"high": sorted(((GROUND - down) / tall).tolist()), "foot": sorted(((ahead - SHANK) / tall).tolist())}, "photographs": {"high": high, "middle": float(np.median(high))}}


@dataclass(frozen=True)
class Apart:
    """The trunk's bones without the neck's and the head's, those of the neck's lumps, and the skull, all where they lay."""

    torso: tuple[Array, Whole]
    lumps: dict[str, tuple[Array, Whole]]
    skull: tuple[Array, Whole]


def parted(kept: Mapping[str, Any]) -> Apart:
    """What `tools/bones_chicken.py` has as one stiff trunk, in its pieces."""
    names = [str(name) for name in kept["pieces"]]
    at = dict(zip(names, kept["at"], strict=True))
    torso, lumps, skull = [], {}, []
    for file in mended.BONES:
        points, faces, piece = kept[f"bone.{file}.points"].astype(float), kept[f"bone.{file}.faces"], kept[f"bone.{file}.piece"]
        for n in np.unique(piece):
            name = names[int(n)]
            if name in (*stiff.LEG, *stiff.PIECES):
                continue
            corners, triangles = hang.cut(points, faces, piece == n)
            one = (mended.moved(corners, at[name]), triangles)
            if file == "Neck":
                lumps[name] = one
            elif name == HEAD:
                skull.append(one)
            else:
                torso.append(one)
                if name in mended.FORE:
                    torso.append((mended.moved(one[0], kept["fore"]), triangles[:, ::-1]))
    if set(lumps) != set(LUMPS) or not skull:
        fail("the neck's bones are not in the lumps they were")
    return Apart(hang.together(torso), {name: lumps[name] for name in LUMPS}, hang.together(skull))


def through(points: Array, last: Array) -> tuple[Array, Array]:
    """The middles of a lump along its own length, in order from the side nearer to `last`, and how far along each corner is."""
    middle = points.mean(axis=0)
    way = np.linalg.svd(points - middle, full_matrices=False)[2][0]
    way = way * np.sign((middle - last) @ way)
    far = (points - middle) @ way
    asked = np.arange(far.min() + WIDE, far.max() - WIDE + 1e-9, ALONG)
    return np.array([points[np.abs(far - one) < WIDE].mean(axis=0) for one in asked]), far


def waves(points: Array, last: Array) -> list[list[float]]:
    """How far apart the waves along a lump are, in its height and in its width, and how strongly they come again."""
    _, far = through(points, last)
    middle = points.mean(axis=0)
    _, _, ways = np.linalg.svd(points - middle, full_matrices=False)
    bins = np.floor(far - far.min()).astype(int)
    out = []
    for way in ways[1:]:
        across = (points - middle) @ way
        wide = np.array([np.ptp(across[bins == n]) for n in range(bins.max() + 1) if (bins == n).sum() > 3])
        out.append(list(steady.repeat(wide, 1.0, *SOUGHT)))
    return out


@dataclass(frozen=True)
class Jointed:
    """The neck in the scan: its joints from the body to the skull, each length's ways, its bones, which lengths have none, and how each joint bends."""

    joints: Array
    frames: Array
    bones: list[tuple[Array, Whole]]
    bare: list[int]
    neck: steady.Neck
    said: dict[str, Any]


def jointed(apart: Apart, skull: Array, ahead_of: Array, many: int = 0) -> Jointed:
    """Cut the neck in lengths along the middle of its bones: as many as its bones tell, or as many as are asked for. `skull` is what puts the skull where it lay, and `ahead_of` is the foremost place of the back's bones."""
    line, last, bone = [], ahead_of, {}
    for name, (points, _) in apart.lumps.items():
        if name in WAVY:
            bone[name] = waves(points, last)
        middles, _ = through(points, last)
        line.append(middles)
        last = middles[-1]
    told = np.array([found for both in bone.values() for found in both])
    one = float(told[:, 0] @ told[:, 1] / told[:, 1].sum())
    path = np.concatenate(line)
    long = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    many = many or round(long / one)
    joints = steady.evenly(path, many)
    # The joint between the second bone of the neck and the third is the nearest to the skull that is asked of the turkey.
    number = np.arange(many)[::-1] + 2.5
    middle, reach, lets = (np.interp(number, list(TURKEY), [row[n] for row in TURKEY.values()]) for n in range(3))
    neck = steady.Neck(np.linalg.norm(np.diff(joints, axis=0), axis=1), middle, 0.5 * reach)
    frames, wrung = steady.frames(joints, AXES, skull[:3, :3] @ AXES, np.append(lets, AT_SKULL))
    points, faces = hang.together(list(apart.lumps.values()))
    away = np.stack([away_from(points, begin, end) for begin, end in pairwise(joints)])
    whose = away.argmin(axis=0)
    bones, bare = [], []
    for n in range(many):
        if (whose == n).sum() < BARE:
            bare.append(n)
            bones.append((joints[n] + np.linspace(0.05, 0.95, ROD)[:, None] * (joints[n + 1] - joints[n]), np.zeros((0, 3), dtype=np.int64)))
        else:
            bones.append(hang.cut(points, faces, whose == n))
    return Jointed(joints, frames, bones, bare, neck, {"bone": {**bone, "long": one}, "neck": {"long": long, "lengths": many, "bare": [n + 1 for n in bare], "wrung": wrung}})


def away_from(points: Array, begin: Array, end: Array) -> Array:
    """How far places are from a straight line between two others."""
    way = end - begin
    share = np.clip((points - begin) @ way / (way @ way), 0.0, 1.0)
    out: Array = np.linalg.norm(points - begin - share[:, None] * way, axis=1)
    return out


def tops(points: Array) -> Array:
    """How high the back is along its middle, in the scan: how far back, and how far up."""
    near = points[np.abs(points[:, 0] - np.median(points[:, 0])) < MIDDLE]
    edges = np.linspace(*OVER, SPANS + 1)
    return np.array([(0.5 * (low + high), near[(near[:, 2] >= low) & (near[:, 2] < high), 1].max()) for low, high in pairwise(edges)])


def rises(moves: Array) -> Array:
    """How far the way ahead in the scan's trunk points up at every moment, in degrees."""
    ahead = -moves[:, :3, 2]
    out: Array = np.degrees(np.arctan2(ahead[:, 1], np.hypot(ahead[:, 0], ahead[:, 2])))
    return out


def sloped(points: Array, moves: Array) -> tuple[float, float]:
    """How far the back rises ahead in the scan, and by how much the trunk must be tipped down ahead for it to be level as it walks, in degrees."""
    line = tops(points)
    slope = float(np.degrees(np.arctan(np.polyfit(-line[:, 0], line[:, 1], 1)[0])))
    return slope, float(rises(moves).mean()) + slope


def levelled(moves: Array, hip: Array, down: float) -> Array:
    """The trunk tipped down ahead by so much about the line through the hips, at every moment, with the middle between them where it was."""
    turn = gait.turned(np.array(-down), RIGHT)[0] @ moves[:, :3, :3]
    return stiff.placed(turn, hip, np.einsum("kij,j->ki", moves[:, :3, :3], hip) + moves[:, :3, 3])


@dataclass(frozen=True)
class Headed:
    """Where the head goes: the neck's first joint and the skull's at every moment, how each length points up, how far each joint is bent, when the head rests, and how far the thinking about it came."""

    root: Array
    goal: Array
    base: Array
    bends: Array
    rests: steady.Flags
    tilt: float
    effort: float


def headed(neck: steady.Neck, trunk: Array, first: Array, bob: Bob, stride: float, tilt: float) -> Headed:
    """Hold the head as a filmed chicken does, where it bends the neck least."""
    moments = len(trunk)
    root = np.einsum("kij,j->ki", trunk[:, :3, :3], first) + trunk[:, :3, 3]
    base = rises(trunk)
    along, rests = steady.held(moments, 2, 0.5 * stride, bob.share, bob.begins, bob.sharp)
    over = along - root[:, 0]
    middle = float(root[:, 1].mean())

    def goal(asked: Array) -> Array:
        return np.column_stack([over - over.max() + asked[0], middle + asked[1] - root[:, 1]])

    some = slice(0, moments, SPARSE)
    last: list[Array] = []

    def effort(asked: Array) -> float:
        # A guess is near the one before, and so are its bends.
        for begin in (*last, None):
            bends, reached = steady.bent(neck, base[some], goal(asked)[some], begin)
            if reached.all():
                last[:] = [bends]
                return steady.effort(neck, bends)
        return float("inf")

    # Where the head is not reached the worst is told, and a little more the further off.
    worst = 9.0
    found = [minimize(lambda asked: min(effort(asked), worst), start, method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1e-7, "maxiter": 200}) for start in FROM]
    best = min(found, key=lambda one: float(one.fun))
    if best.fun >= worst:
        fail("the neck does not reach any place the head could be held at")
    there = goal(best.x)
    bends, reached = steady.bent(neck, base, there)
    if not reached.all():
        fail("the neck does not reach the head at every moment")
    return Headed(root, there, base, bends, rests, tilt, steady.effort(neck, bends))


def beak(skull: bool = True) -> float:
    """How far below level the line from the eye to the tip of the beak points: in the skull as published, or in the film."""
    down, ahead = (EYE[1] - TIP[1], EYE[2] - TIP[2]) if skull else np.array(BEAK).mean(axis=0)[::-1]
    return float(np.degrees(np.arctan2(down, ahead)))


def necked(jointed_: Jointed, skull: Array, held: Headed) -> Array:
    """What puts every length of the neck, and then the skull, where it walks, from where it lay: one row for each, and every moment in it."""
    places = steady.along(jointed_.neck, held.base, held.bends)
    ways = held.base[:, None] + np.cumsum(held.bends, axis=1)
    out = []
    for n, (joint, frame) in enumerate(zip(jointed_.joints, jointed_.frames, strict=False)):
        at = held.root + np.column_stack([places[:, n], np.zeros(len(places))])
        out.append(stiff.placed(np.stack([upright(one) @ frame.T for one in ways[:, n]]), joint, at))
    at = held.root + np.column_stack([places[:, -1], np.zeros(len(places))])
    out.append(stiff.placed(np.tile(upright(held.tilt) @ (skull[:3, :3] @ AXES).T, (len(places), 1, 1)), jointed_.joints[-1], at))
    return np.array(out)


def upright(up: float) -> Array:
    """The ways of a bone that stays in the upright plane ahead and points up by so many degrees."""
    c, s = np.cos(np.radians(up)), np.sin(np.radians(up))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def neck_rings(hung: Hung, many: int) -> dict[str, Whole]:
    """The skin round each joint of the neck, from the body to the skull."""
    row = ["trunk", *(f"neck.{n + 1}" for n in range(many)), "head"]
    shares = hung.shares[:, [hung.names.index(name) for name in row]]
    out = {}
    for n in range(many + 1):
        out[str(n + 1)] = np.flatnonzero(np.minimum(shares[:, : n + 1].sum(axis=1), shares[:, n + 1 :].sum(axis=1)) > RING)
        if len(out[str(n + 1)]) < 20:
            fail(f"only {len(out[str(n + 1)])} corners of the skin are round joint {n + 1} of the neck")
    return out


def looked(held: Headed, trunk: Array, points: Array, foot: Array, offset: Array, step: float) -> dict[str, Any]:
    """How the head is held, in heights of the back, to be held against living birds. `points` is the trunk's own skin in the scan, and `offset` where the eye is from the skull's joint."""
    over = points[(points[:, 2] > OVER[0]) & (points[:, 2] < 20.0)]
    breast = points[points[:, 1] < -5.0]
    some = range(0, len(trunk), SPARSE)
    back = float(np.mean([(over @ trunk[k, 1, :3] + trunk[k, 1, 3]).max() for k in some]))
    eye = held.goal + held.root[:, :2] + offset
    runs = np.flatnonzero(held.rests)
    runs = runs[runs < len(trunk) // 2]
    fore = [float(eye[k, 0] - (breast @ trunk[k, 0, :3] + trunk[k, 0, 3]).max()) for k in (runs[0], runs[-1])]
    return {
        "effort": held.effort, "ahead": [float(held.goal[:, 0].min()), float(held.goal[:, 0].max())], "up": float(held.goal[:, 1].mean()), "back": back,
        "eye": {"high": float(eye[:, 1].mean()) / back, "foot": float(eye[runs, 0].mean() - foot[runs, 0].mean()) / back, "breast": [one / back for one in fore]},
        "swing": float(np.ptp(held.goal[:, 0])) / step,
    }  # fmt: skip


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="S1 Model File of Bishop and others (2021)")
    parser.add_argument("--joined", type=Path, default=stiff.FILM.with_name("apart.npz"), help="the skin tools/bones_coat_join.py --animal chicken-toes-apart made")
    parser.add_argument("--mended", type=Path, default=stiff.BUILT / "mend.npz", help="the pieces as tools/bones_mend.py laid them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skin, its shares and the walk are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    made, kept = stiff.loaded(args.joined), stiff.loaded(args.mended)
    film, scan = stiff.filmed(bird.opened(args.bird)), stiff.scanned(kept)
    leg = stiff.jointed(film, scan)
    walk = stiff.walked(film, scan, leg)
    bob = bobbed()
    apart, skull = parted(kept), scan.at[HEAD]
    spine = apart.torso[0]
    foremost = spine[np.argmin(np.where(np.abs(spine[:, 0] - np.median(spine[:, 0])) < MIDDLE, spine[:, 2], np.inf))]
    neck = jointed(apart, skull, foremost)
    # The eye from the skull's joint, with the beak as far below level as the film's.
    tilt = beak() - beak(skull=False)
    joint = np.linalg.solve(skull, np.append(neck.joints[-1], 1.0))[:3]
    offset = (upright(tilt) @ AXES.T @ (EYE - joint))[:2]

    # The trunk's own skin, by the part of the body it is round.
    at = np.clip(np.rint((made["points"] - made["low"]) / float(made["cell"])).astype(np.int64), 0, np.array(made["part"].shape) - 1)
    own = made["points"][made["part"][tuple(at.T)] == int(np.flatnonzero(made["names"] == "Torso")[0])]
    hip = 0.5 * (leg.joints["hip"] + mended.moved(leg.joints["hip"][None], scan.hind)[0])
    was = walk.moves["trunk"]
    slope, down = sloped(own, was)
    trunk = levelled(was, hip, down)
    step = 0.5 * walk.stride
    foot = walk.joints[-1]
    held, tipped = (headed(neck.neck, one, neck.joints[0], bob, walk.stride, tilt) for one in (trunk, was))

    otherwise = {}
    for count in OTHERS:
        one = jointed(apart, skull, foremost, count)
        there = headed(one.neck, trunk, one.joints[0], bob, walk.stride, tilt)
        eye_ = looked(there, trunk, own, foot, offset, step)["eye"]
        otherwise[str(count)] = {"high": eye_["high"], "foot": eye_["foot"], "used": float(np.abs(steady.used(one.neck, there.bends)).max())}

    names, solid, triangles, moves = stiff.every_bone(scan, walk)
    many = len(neck.bones)
    fore = ["trunk", *(f"neck.{n + 1}" for n in range(many)), "head"]
    solid = [apart.torso[0], *(points for points, _ in neck.bones), apart.skull[0], *solid[1:]]
    triangles = [apart.torso[1], *(faces for _, faces in neck.bones), apart.skull[1], *triangles[1:]]
    moves = np.concatenate([trunk[None], necked(neck, skull, held), moves[1:]])
    names = [*fore, *names[1:]]
    plain, strung, _ = stiff.dressed(made, stiff.Body(names, solid, triangles, moves, scan, leg))
    rings = {**stiff.rings(plain), **neck_rings(plain, many)}
    strung = replace(strung, shares=coat.fewest(strung.shares, hang.KEEP))
    # What only stands for bones the scan lacks is not asked whether it is inside the skin.
    bony = ~np.isin(strung.whose, [1 + n for n in neck.bare])
    strung = replace(strung, marks=strung.marks[bony], whose=strung.whose[bony])
    at_ = range(0, stiff.MOMENTS, stiff.EVERY)
    room = coat.volume(strung.points, strung.faces)
    still = coat.lines(strung.points, strung.faces, hang.APART)
    worn = hang.measured(strung, skin.skinned, at_, room, rings)
    girth = worn.pop("girth")
    eye = np.einsum("kij,j->ki", moves[1 + many][:, :3, :3], mended.moved(EYE[None], skull)[0]) + moves[1 + many][:, :3, 3]
    before = np.einsum("kij,j->ki", was[:, :3, :3], mended.moved(EYE[None], skull)[0]) + was[:, :3, 3]
    rest = np.flatnonzero(held.rests)
    rest = rest[rest < stiff.MOMENTS // 2]
    speed = walk.stride / walk.seconds / 1000.0
    alike = speed * float(np.sqrt(HIGH / walk.said["stride"]["over"]["hip"]))
    bend = held.tilt - (held.base + held.bends.sum(axis=1))
    result: dict[str, Any] = {
        "film": bob.said,
        **neck.said,
        "walk": {"stride": walk.stride, "speed": speed},
        "trunk": {"scan": slope, "before": slope + float(rises(was).mean()), "here": slope + float(rises(trunk).mean())},
        "place": looked(held, trunk, own, foot, offset, step),
        "tipped": looked(tipped, was, own, foot, offset, step),
        "otherwise": otherwise,
        "beside": {**eyes(), "seen": TINAMOU[0] - TINAMOU[1] * alike, "here": seen_still(eye[:, 0], walk.stride, bob.period)},
        "used": np.abs(steady.used(neck.neck, held.bends)).max(axis=0).tolist(),
        "skull": [float(bend.min()), float(bend.max())],
        "still": {"here": float(np.ptp(eye[rest, :2], axis=0).max()), "stiff": float(np.ptp(before[rest, :2], axis=0).max()), "aside": [float(np.ptp(one[rest, 2])) for one in (eye, before)]},
        "skin": {
            "scan": {"twice": still.room(2) / 1000.0, "out": float((still.within(strung.marks) < 1).mean())},
            "walk": worn, "girth": {name: girth[name] for name in stiff.RINGS}, "neck": [girth[str(n + 1)] for n in range(many + 1)], "drawn_out": stiff.drawn_out(strung, at_),
        },
        "ground": stiff.stood(strung, at_),
        "chosen": {"cube": stiff.CUBE, "keep": hang.KEEP, "moments": stiff.MOMENTS, "measured": len(at_), "tilt": tilt},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    place = result["place"]
    # The eye in steps, against the time in steps, from where a thrust begins: here, and with the neck stiff about the same middle.
    turn = np.arange(stiff.MOMENTS) / (0.5 * stiff.MOMENTS) - bob.begins
    gone = (eye[:, 0] - eye[rest[-1], 0]) / step + np.ceil(turn[rest[-1]])
    shaken = (before[:, 0] - eye[:, 0]) / step
    told = (
        f"bones steady: ahead and up the eye stays within {result['still']['here']:.1f} mm while it is held, where it went {result['still']['stiff']:.0f} mm with the neck stiff; it is held {place['eye']['high']:.2f} heights of the back over the ground and {place['eye']['foot']:.2f} ahead of the standing foot"
        f"; no joint uses more than {100 * max(result['used']):.0f}% of its reach; the neck keeps at least {100 * min(low for low, _ in result['skin']['neck']):.0f}% of its girth"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{told} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    drawn = [four.coarser(one, faces) if len(faces) else (one[:0], faces) for one, faces in zip(solid, triangles, strict=True)]
    corners, faces = hang.together(drawn)
    legs_ = ["trunk", *(name for name in strung.names if name not in fore)]
    heads, tails, parents = stiff.rig_of(legs_, scan, leg)
    begins = dict(zip(legs_, zip(heads, tails, [legs_[n] if n >= 0 else "" for n in parents], strict=True), strict=True))
    begins |= {name: (neck.joints[n], neck.joints[n + 1], fore[n]) for n, name in enumerate(fore[1:-1])}
    begins["head"] = (neck.joints[-1], mended.moved(TIP[None], skull)[0], fore[-2])
    more: dict[str, Any] = {
        "seen.film": bob.seen, "seen.here": np.column_stack([turn, gone]), "seen.stiff": np.column_stack([turn, gone + shaken - shaken.mean()]),
        "bones.points": corners, "bones.faces": faces, "bones.whose": np.repeat(np.arange(len(names)), [len(one) for one, _ in drawn]),
    }  # fmt: skip
    np.savez_compressed(
        args.film, points=strung.points, faces=made["faces"], shares=strung.shares.astype(np.float32), names=np.array(strung.names), moves=strung.moves, stride=walk.stride, seconds=walk.seconds,
        heads=np.array([begins[name][0] for name in strung.names]), tails=np.array([begins[name][1] for name in strung.names]), parents=np.array([strung.names.index(begins[name][2]) if begins[name][2] else -1 for name in strung.names]),
        sole=np.array(float(np.mean(result["ground"]["sole"]))), eye=eye, stiff_eye=before, rests=held.rests, joints=neck.joints, bare=np.array(neck.bare),
        **more,
    )  # fmt: skip
    print(told)


if __name__ == "__main__":
    main()
