"""Fold the walking chicken's wings: on the hinges they have, and laid on its sides as a photographed living chicken's lie.

    python tools/bones_wing.py
    python tools/bones_wing.py --verify

The first writes the table and what the picture tool draws. The second fails
unless the saved table is what is found. Both need what `tools/bones_mend.py`,
`tools/bones_coat_join.py` for `chicken-toes-apart` and `tools/bones_steady.py`
wrote.

The scanned chicken lay in the scanner with its wings half open, and every
chicken here has walked so. `tools/bones/wing.py` closes the right one at its
elbow and its wrist, each about the hinge the scan has there, and turns it
about the shoulder. Five numbers tell how: two for the hinges and three for the
shoulder. They are found from a photograph of a living chicken of a strain that
grows no feathers, which stands with its wings folded and hides nothing of
them, and from one thing that is asked: that the forearm and the hand lie on
the body and the thigh. Nothing else is fitted to. How fossil birds lie and how two museums'
chicken skeletons are mounted is held against what comes out.

The left wing is the right one in a mirror, as it has been. Nothing but the
wings and the skin they carry is changed: the steps, the neck and the head are
those of `tools/bones_steady.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_chicken as stiff
import bones_coat as hang
import bones_four as four
import bones_mend as mended
import bones_steady as level
import numpy as np
from bones import coat, skin, wing
from bones.mend import Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_coat import Hung
from scipy.ndimage import binary_closing
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v48"
OUT = ROOT / "docs" / "bones" / "v48" / "wing.json"
FILM = ROOT / "build" / "bones" / "v48" / "wing.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "scan": mended.SOURCES["scan"],
    "photograph": {"doi": "10.1186/1471-2164-13-257", "figure": 1, "what": "a living chicken that grows no feathers, standing", "licence": "CC BY 2.0", "read": "in a browser, by eye, against a grid"},
    "fossils": {"doi": "10.1186/s40851-023-00204-x", "what": "how open the elbows and wrists of fossil birds lie in the rock", "licence": "CC BY 4.0"},
    "mounts": {"from": ["https://commons.wikimedia.org/wiki/File:Chicken_skeleton.jpg", "https://commons.wikimedia.org/wiki/File:Rooster_skeleton.jpg"], "what": "two mounted skeletons of chickens, photographed from the side", "licence": "CC BY-SA 4.0", "read": "in a browser, by eye"},
}

# The photographed chicken, which looks to the left: where the middle of its near elbow and of its near wrist are, and the tip of that wing, in the picture's own dots across and down. How far across the top of the far elbow is from that of the near one. How far down the top of its back is, just behind the elbow.
ELBOW, WRIST, TIP = (466.5, 307.7), (369.7, 390.5), (494.7, 468.0)
GAP, BACK = -69.0, 290.0
# How far off a dot of the picture is let be, how far the wing is let be held off the body or pressed into it, both in millimetres, and how many in a hundred of a piece's corners may go further in.
OFF, LIES, DEEPEST = 3.0, 3.0, 2.0
# The same is found again with every dot moved about by so much, in the picture's dots, so many times.
SHAKEN, TIMES = 5.0, 12
# At every so many moments of the stride the thigh is also asked.
SELDOM = 16
# Where the shoulder's turn is sought from: how far the upper arm rises behind, how far it goes out, in degrees, and how far it is rolled about itself from where it lay.
FROM = ((14.0, 5.0, 0.0), (10.0, 10.0, 90.0), (12.0, 0.0, 180.0), (12.0, 0.0, -90.0))
# Fossil birds: the middle one of the elbows and of the wrists, and where the mean of the elbows lies, with the range it is sure to be in to nineteen in twenty.
FOSSILS = {"elbow": 31.3, "wrist": 52.2, "mean": 40.2, "within": 8.4}
# Two mounted skeletons, seen square from the side and looking to the left, in the dots of the picture drawn 3840 wide: the head of the upper arm, the elbow, the forearm's two ends, the first long bone of the hand, and the top of the notarium, the grown-together bones of the back between the shoulders, from its front to its end.
MOUNTS = {
    "Chicken skeleton": {"upper arm": ((1492, 948), (2085, 870)), "forearm": ((2110, 930), (1445, 1060)), "hand": ((1420, 1130), (1680, 1320)), "back": ((2100, 715), (2395, 718))},
    "Rooster skeleton": {"upper arm": ((1860, 2490), (2475, 2425)), "forearm": ((2440, 2470), (1810, 2600)), "hand": ((1870, 2700), (1990, 2900)), "back": ((2190, 2290), (2470, 2315))},
}

UPPER, FORE, HAND = mended.FORE
TRUNK = "trunk"
# How much of the nearest corners of two bones tell where they meet, and how much of a bone's end its tip is.
MEETS, END = 400, 4.0
# The parts of the joined skin that a wing lies on, with the thigh, which is taken where it stands while the foot is under the hip. How many empty cubes are kept round them, and how many of a length's corners one is asked of.
BODY, THIGH, ROOM, THIN = ("Torso", "Neck4", "Tail"), "RFemur", 40, 4
# How much of the upper arm, from the shoulder on, is the shoulder's own flesh and is not asked how deep it lies.
SHOULDER = 28.0
# How far from the shoulder a bone is asked how near it comes to the body's: nearer to it they meet.
JOINT = 20.0
# How deep two bones are looked for in each other, and how far apart the lines are that tell it.
DEEP, LINES = 25.0, 0.3
# How much higher than at their lowest the toes may be while they bear the chicken.
LOW = 1.0
# Where the top of the back is asked, behind the shoulders and ahead of the hips, and the top of the notarium, both ahead, and how near the middle.
OVER, NOTARIUM, MIDDLE = (20.0, 50.0), (50.0, 85.0), 6.0
# How many steps the folding is measured and filmed in.
STEPS = 48
# How many bodies are measured at a time.
WORKERS = 4
RING = 0.3

ABOUT = {
    "units": "millimetres, degrees, millilitres, or shares; [least, most] over the moments",
    "lay": "how the right wing lay in the scanner. long: its three lengths, from the shoulder to the elbow, the wrist and the tip of the skin; open: how far the elbow and the wrist are open; aside: how far the hand is turned out of the plane of the other two about the forearm's line, which closing them does not change",
    "found": "open: how far the elbow and the wrist are open when it is folded; rises: how far the upper arm rises behind, over level, and out: how far it goes out from the body; turned: by how much the shoulder is turned from how it lay; looks: by how much the photographed chicken is turned towards the camera, and dots: how many of the picture's make a millimetre; off: how far the picture's dots are from where this wing would show them, by the root of their mean square, and each; lies: how far the forearm's skin and the hand's are off the body, less than nothing if they are pressed in",
    "picture": "where the photograph has the wrist, the tip, the far elbow and the top of the back, and where this wing would show them, in millimetres from the near elbow, towards the head and up",
    "shaken": "the middle and the spread of the same when every dot of the picture is moved about by so much, in the picture's dots",
    "otherwise": "fossils: the same with the hinges as far open as the middle one of the fossils; free: with the wing asked nothing of the body, the hinges as found",
    "beside": "fossils: how far open birds' elbows and wrists lie in the rock; mounts: how far the upper arm rises behind over the top of the notarium, and how far the forearm and the hand go down, in two mounted skeletons, seen from the side; here: the same of this wing",
    "left": "how far the left forearm's skin and hand's are off the body, where the mirror puts them",
    "unlike": "how far the skin is, at the most, from that of docs/bones/v47 in the same walk while the wings lie as they lay",
    "bones": "how near the bones of each length come to those of the body, leaving out the shoulder's own",
    "ends": "how deep the bones that meet at the elbow and at the wrist go into each other, as they lay and folded. The scan's bones have gaps, so it is told roughly",
    "pressed": "how much of each length, as it was cut in the scan and as stiff as a board, would be in the body: before, as it lay, and folded. What is within so far of the shoulder is not counted",
    "skin": "as in docs/bones/v39/coat.json, in the walk with the wings as they lay and folded, and while they are folded; girth: at the joints of the right wing",
    "wide": "how wide the chicken is over its wings, as they lay and folded",
    "body": "how wide apart the lay comes out when the thigh is taken at other moments of the stride: the least and the most of each",
    "supposed": "that the scanned chicken folds its wings as the photographed one does, though it is of another breed; that the elbow and the wrist are hinges that stand as they lay in the scanner; that the left wing is the right one in a mirror; that the wings are still while it walks; that flesh gives way where the upper arm goes into the side",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones wing: {message}")


# The bones and the joints.


@dataclass(frozen=True)
class Wings:
    """The scan's bones in the place where it lay: the trunk's without the wings', the right wing's three, and the skins they were cut in. All are told ahead, up and to the right."""

    trunk: tuple[Array, Whole]
    bones: dict[str, tuple[Array, Whole]]
    hides: dict[str, Array]
    mirror: Array


# What takes places told ahead, up and to the right to the scan's own ways.
TO_SCAN = np.eye(4)
TO_SCAN[:3, :3] = level.AXES


def turned(points: Array) -> Array:
    """Places of the scan told ahead, up and to the right."""
    out: Array = points @ level.AXES
    return out


def in_scan(points: Array) -> Array:
    """Places told ahead, up and to the right in the scan's own ways."""
    out: Array = points @ level.AXES.T
    return out


def winged(kept: Mapping[str, Any]) -> Wings:
    """What `tools/bones_steady.py` has as one stiff trunk, with the wings taken off it."""
    names = [str(name) for name in kept["pieces"]]
    at = dict(zip(names, kept["at"], strict=True))
    trunk, bones = [], {}
    for file in mended.BONES:
        points, faces, piece = kept[f"bone.{file}.points"].astype(float), kept[f"bone.{file}.faces"], kept[f"bone.{file}.piece"]
        for n in np.unique(piece):
            name = names[int(n)]
            if name in (*stiff.LEG, *stiff.PIECES, level.HEAD) or file == "Neck":
                continue
            corners, triangles = hang.cut(points, faces, piece == n)
            one = (turned(mended.moved(corners, at[name])), triangles)
            if name in mended.FORE:
                bones[name] = one
            else:
                trunk.append(one)
    if set(bones) != set(mended.FORE):
        fail("the scan has not the three bones of a wing")
    hides = {name: turned(mended.moved(kept[f"skin.{name}.points"].astype(float), at[name])) for name in mended.FORE}
    return Wings(hang.together(trunk), bones, hides, TO_SCAN.T @ kept["fore"] @ TO_SCAN)


def meeting(one: Array, other: Array) -> Array:
    """Where two bones meet: the middle of the corners of each that are the nearest to the other."""
    both = []
    for points, near in ((one, other), (other, one)):
        far = cKDTree(near).query(points)[0]
        both.append(points[np.argsort(far, kind="stable")[:MEETS]].mean(axis=0))
    out: Array = np.mean(both, axis=0)
    return out


def jointed(wings: Wings) -> Array:
    """The shoulder, the elbow, the wrist and the tip of the wing's skin, where they lay."""
    upper, fore, hand = (wings.bones[name][0] for name in mended.FORE)
    joints = [meeting(upper, wings.trunk[0]), meeting(upper, fore), meeting(fore, hand)]
    hide = wings.hides[HAND]
    along = wing.unit(hand.mean(axis=0) - joints[-1])
    far = (hide - joints[-1]) @ along
    return np.array([*joints, hide[far > far.max() - END].mean(axis=0)])


# The photograph.


@dataclass(frozen=True)
class Seen:
    """What the photograph tells, in its own dots: how far the wrist and the tip are from the near elbow, towards the head and up, how far the far elbow is from the near one towards the head, and how far the near elbow is over the top of the back."""

    wrist: Array
    tip: Array
    gap: float
    over: float


def looked(shake: Array | None = None) -> Seen:
    """The photograph's dots, each moved by so much if that is asked."""
    by = np.zeros(8) if shake is None else shake
    elbow, wrist, tip = np.array(ELBOW) + by[:2], np.array(WRIST) + by[2:4], np.array(TIP) + by[4:6]
    return Seen((elbow - wrist), (elbow - tip), -(GAP + by[6]), (BACK + by[7]) - elbow[1])


@dataclass(frozen=True)
class Lay:
    """How a wing is folded: the shoulder's turn as a way that is as long as the turn is large, how far the two hinges are open, and how the photographed bird stands to the camera."""

    turn: Array
    open: tuple[float, float]
    looks: float
    dots: float
    cost: float

    def joints(self, row: Array) -> Array:
        return wing.placed(row, wing.posed(row, self.turn, self.open))


@dataclass(frozen=True)
class Asked:
    """What a lay is held to: the wing's four places, its mirror, how high the back is, the body, and some of the forearm's and the hand's skin."""

    row: Array
    mirror: Array
    back: float
    body: wing.Field
    hides: tuple[Array, Array]


def misses(lay: Lay, asked: Asked, seen: Seen) -> Array:
    """How far each of the photograph's numbers is from what this wing would show, in millimetres."""
    there = lay.joints(asked.row)
    across = wing.carried(there[1][None], asked.mirror)[0]
    ways = wing.shown(np.array([there[2] - there[1], there[3] - there[1], across - there[1]]), lay.looks)
    return np.concatenate([ways[0] - seen.wrist / lay.dots, ways[1] - seen.tip / lay.dots, [ways[2, 0] - seen.gap / lay.dots, there[1, 1] - asked.back - seen.over / lay.dots]])


def resting(lay: Lay, asked: Asked) -> Array:
    """How far the forearm and the hand are off the body."""
    matrices = wing.posed(asked.row, lay.turn, lay.open)
    return np.array([asked.body.rests(wing.carried(hide, one), DEEPEST) for hide, one in zip(asked.hides, matrices[1:], strict=True)])


def begun(row: Array, rises: float, out: float, rolled: float) -> Array:
    """A turn of the shoulder to begin with: one that points the upper arm so, and then rolls it about itself."""
    r, o = np.radians([rises, out])
    to = np.array([-np.cos(r) * np.cos(o), np.sin(r), np.cos(r) * np.sin(o)])
    own = wing.unit(row[1] - row[0])
    return (Rotation.from_rotvec(to * np.radians(rolled)) * Rotation.from_rotvec(wing.unit(np.cross(own, to)) * np.radians(wing.angle(own, to)))).as_rotvec()


def folded(asked: Asked, seen: Seen, hinges: tuple[float, float] | None = None, touch: bool = True, near: Lay | None = None) -> Lay:
    """The lay that shows what the photograph does and has the wing lie on the body. With `hinges` they are so far open, and without `touch` nothing is asked of the body. With `near` it is sought from there alone."""

    def lay_of(given: Array) -> Lay:
        return Lay(given[:3], (float(given[5]), float(given[6])) if hinges is None else hinges, float(given[3]), float(given[4]), 0.0)

    def left(given: Array) -> Array:
        lay = lay_of(given)
        row = [misses(lay, asked, seen) / OFF]
        return np.concatenate([*row, resting(lay, asked) / LIES] if touch else row)

    low, high = [*[-7.0] * 3, 0.0, 1.0], [*[7.0] * 3, 50.0, 6.0]
    scale = [0.1, 0.1, 0.1, 5.0, 0.3]
    more = ([10.0, 15.0], [110.0, 150.0], [10.0, 10.0], [40.0, 55.0]) if hinges is None else ([], [], [], [])
    starts = [[*begun(asked.row, *way), 20.0, 2.6, *more[3]] for way in FROM] if near is None else [[*near.turn, near.looks, near.dots, *(near.open if hinges is None else ())]]
    found = [least_squares(left, start, bounds=([*low, *more[0]], [*high, *more[1]]), x_scale=[*scale, *more[2]]) for start in starts]
    best = min(found, key=lambda one: float(one.cost))
    return replace(lay_of(best.x), cost=float(best.cost))


def into(one: tuple[Array, Whole], other: tuple[Array, Whole]) -> float:
    """How deep two bones' ends go into each other: how far the corner of either that is the furthest inside the other is from the nearest corner of it."""
    deepest = 0.0
    for (points, _), (ends, faces) in ((one, other), (other, one)):
        far = cKDTree(ends).query(points)[0]
        near = np.flatnonzero(far < DEEP)
        inside = near[coat.lines(ends, faces, LINES).within(points[near]) > 0] if len(near) else near
        deepest = max(deepest, float(far[inside].max()) if len(inside) else 0.0)
    return deepest


def pointed(row: Array) -> tuple[float, float]:
    """How far an upper arm rises behind, and how far it goes out."""
    way = wing.unit(row[1] - row[0])
    return float(np.degrees(np.arcsin(way[1]))), float(np.degrees(np.arctan2(way[2], -way[0])))


def told(lay: Lay, asked: Asked, seen: Seen) -> dict[str, Any]:
    """A lay in the table's words."""
    missed = misses(lay, asked, seen)
    rises, out = pointed(lay.joints(asked.row))
    way = Rotation.from_rotvec(lay.turn).magnitude()
    return {
        "open": list(lay.open), "rises": rises, "out": out, "turned": float(np.degrees(way)), "looks": lay.looks, "dots": lay.dots, "off": float(np.sqrt(np.mean(missed**2))), "each": missed.tolist(),
        "lies": resting(lay, asked).tolist(),
    }  # fmt: skip


def pictured(lay: Lay, asked: Asked, seen: Seen) -> dict[str, Any]:
    """The photograph's dots and what this wing would show there, in millimetres from the near elbow, towards the head and up."""
    there = lay.joints(asked.row)
    across = wing.carried(there[1][None], asked.mirror)[0]
    here = wing.shown(np.array([*there, across]) - there[1], lay.looks)
    return {
        "photograph": {"wrist": (seen.wrist / lay.dots).tolist(), "tip": (seen.tip / lay.dots).tolist(), "far elbow": seen.gap / lay.dots, "back": -seen.over / lay.dots},
        "here": {"shoulder": here[0].tolist(), "wrist": here[2].tolist(), "tip": here[3].tolist(), "far elbow": float(here[4, 0]), "back": float(asked.back - there[1, 1])},
    }


# What it is held against.


def line(ends: tuple[tuple[int, int], tuple[int, int]]) -> float:
    """How far a line in a picture that looks to the left falls towards the tail, in degrees."""
    (x, y), (u, v) = ends
    return float(np.degrees(np.arctan2(v - y, u - x))) if u > x else float(np.degrees(np.arctan2(y - v, x - u)))


def mounted() -> dict[str, dict[str, float]]:
    """How the two mounted skeletons' wings are folded, seen from the side: how far the upper arm rises behind over the back's own line, and how far the forearm goes down ahead and the hand behind."""
    out = {}
    for name, seen in MOUNTS.items():
        back = line(seen["back"])
        out[name] = {"upper arm": back - line(seen["upper arm"]), "forearm": back - line(seen["forearm"]), "hand": line(seen["hand"]) - back}
    return out


def notarium(trunk: Array) -> float:
    """How far the top of the back's grown-together bones rises behind, in degrees."""
    near = trunk[np.abs(trunk[:, 2] - np.median(trunk[:, 2])) < MIDDLE]
    at = np.arange(NOTARIUM[0], NOTARIUM[1], 2.5)
    high = [near[np.abs(near[:, 0] - one) < 2.5][:, 1].max() for one in at]
    return float(-np.degrees(np.arctan(np.polyfit(at, high, 1)[0])))


class Body(wing.Field):
    """The body's distances, asked at places told ahead, up and to the right."""

    def __init__(self, field: wing.Field) -> None:
        super().__init__(field.low, field.cell, field.far)

    def at(self, points: Array) -> Array:
        return super().at(in_scan(points))


def standing(film: Mapping[str, Any], side: str = "right") -> int:
    """The moment at which a foot is under the hip and bears the chicken: of all at which its toes are as low as they get, the one where they are least ahead of the hip or behind it."""
    names = [str(name) for name in film["names"]]
    thigh, toe = names.index(f"{side}.{THIGH}"), names.index(f"{side}.{stiff.LONGEST}")
    hip, foot = (np.einsum("kij,j->ki", film["moves"][n][:, :3, :3], film["heads"][n]) + film["moves"][n][:, :3, 3] for n in (thigh, toe))
    low = foot[:, 1] < foot[:, 1].min() + LOW
    return int(np.where(low, np.abs(foot[:, 0] - hip[:, 0]), np.inf).argmin())


def borne(made: Mapping[str, Any], film: Mapping[str, Any], k: int, side: str = "right") -> Body:
    """What a wing lies on: the trunk as it lay, and the thigh of its side moved to where it is at a moment of the stride."""
    parts = [str(name) for name in made["names"]]
    low, cell, names = made["low"], float(made["cell"]), [str(name) for name in film["names"]]
    full = np.isin(made["part"], [parts.index(name) for name in BODY])
    to = np.linalg.inv(film["moves"][names.index(TRUNK), k]) @ film["moves"][names.index(f"{side}.{THIGH}"), k]
    cubes = np.rint((wing.carried(np.argwhere(made["part"] == parts.index(f"{side}.{THIGH}")) * cell + low, to) - low) / cell).astype(int)
    full[tuple(cubes[((cubes >= 0) & (cubes < full.shape)).all(axis=1)].T)] = True
    # Cubes that are turned leave some between them empty.
    return Body(wing.Field.of(binary_closing(full), low, cell, ROOM))


# The skin.


def shares_of(wings: Wings, film: Mapping[str, Any], made: Mapping[str, Any]) -> tuple[Array, list[str]]:
    """The shares of the steady chicken's rig, with what the trunk held of the wings given to the wings. Everything else keeps what it had."""
    clouds = [in_scan(wings.trunk[0])]
    names = []
    for side in hang.SIDES:
        for name in mended.FORE:
            own = wings.bones[name][0]
            clouds.append(in_scan(own if side == "right" else wing.carried(own, wings.mirror)))
            names.append(f"{side}.{name}")
    clouds.append(film["bones.points"][film["bones.whose"] != 0])
    found = hang.shared(hang.filled(clouds, made, stiff.CUBE), made)[:, :-1]
    whole = found.sum(axis=1)
    part = np.where(whole[:, None] > 1e-9, found / np.maximum(whole, 1e-9)[:, None], np.eye(len(clouds) - 1)[0])
    was = film["shares"].astype(float)
    held = was[:, [0]] * part
    return np.concatenate([held[:, [0]], was[:, 1:], held[:, 1:]], axis=1), names


def strung(film: Mapping[str, Any], shares: Array, names: list[str], moves: Array, joints: Array, mirror: Array, marks: tuple[Array, Whole]) -> Hung:
    """The skin on all its bones, with helpers along the upper arms and in the wings' joints."""
    hung = Hung(film["points"], coat.halved(film["faces"]), shares, *marks, [*(str(name) for name in film["names"]), *names], moves)
    for side in hang.SIDES:
        row = in_scan(joints if side == "right" else wing.carried(joints, mirror))
        hung, _ = hang.let_in(hung, f"{side}.{UPPER}", TRUNK, row[0], row[1], at_near=True)
        for before, behind, joint in ((TRUNK, f"{side}.{UPPER}", row[0]), (f"{side}.{UPPER}", f"{side}.{FORE}", row[1]), (f"{side}.{FORE}", f"{side}.{HAND}", row[2])):
            hung = stiff.folded(hung, before, behind, joint)
    return replace(hung, shares=coat.fewest(hung.shares, hang.KEEP))


def wing_moves(joints: Array, mirror: Array, lay: Lay, shares: Array) -> Array:
    """What each bone of the two wings does in the trunk's own place, when so much of the folding is done: one row for each bone, and every share in it."""
    right = np.stack([wing.between(joints, lay.turn, lay.open, float(share)) for share in shares], axis=1)
    left = mirror @ right @ np.linalg.inv(mirror)
    return np.asarray(TO_SCAN @ np.concatenate([right, left]) @ TO_SCAN.T)


def rings(plain: Array, names: Sequence[str]) -> dict[str, Whole]:
    """The skin round each joint of the right wing. `plain` has the shares with no helpers."""
    row = [names.index(name) for name in (TRUNK, *(f"right.{name}" for name in mended.FORE))]
    shares = plain[:, row]
    out = {}
    for n, joint in enumerate(("shoulder", "elbow", "wrist")):
        out[joint] = np.flatnonzero(np.minimum(shares[:, : n + 1].sum(axis=1), shares[:, n + 1 :].sum(axis=1)) > RING)
        if len(out[joint]) < 20:
            fail(f"only {len(out[joint])} corners of the skin are round the {joint}")
    return out


def over(hung: Hung, k: int, trunk: Array) -> float:
    """How wide the skin is at a moment, along the way that is to the right of the trunk."""
    there = mended.moved(skin.skinned(hung.points, hung.shares, hung.moves[:, k]), np.linalg.inv(trunk))
    return float(np.ptp(there[:, 0]))


def unlike(hung: Hung, film: Mapping[str, Any]) -> float:
    """How far the skin is, at the most, from where it was in the walk this one is made from, while the wings lie as they lay."""
    most = 0.0
    for k in range(0, film["moves"].shape[1], stiff.EVERY):
        was = skin.skinned(film["points"], film["shares"].astype(float), film["moves"][:, k])
        most = max(most, float(np.linalg.norm(skin.skinned(hung.points, hung.shares, hung.moves[:, k]) - was, axis=1).max()))
    return most


def saved(path: Path, film: Mapping[str, Any], hung: Hung, wings: Wings, row: Array, moments: int) -> None:
    """What the picture tool draws: the skin, its shares, the bones, and every bone's course, as `tools/bones_steady.py` writes them, with the three courses one after another."""
    names = [str(name) for name in film["names"]]
    heads, tails, parents = dict(zip(names, film["heads"], strict=True)), dict(zip(names, film["tails"], strict=True)), {name: names[n] if n >= 0 else "" for name, n in zip(names, film["parents"], strict=True)}
    solid = [(in_scan(wings.trunk[0]), wings.trunk[1])]
    others = film["bones.whose"] != 0
    solid.append(hang.cut(film["bones.points"], film["bones.faces"], others))
    whose = [np.zeros(0, dtype=int), film["bones.whose"][others]]
    drawn = [four.coarser(*solid[0]), solid[1]]
    whose[0] = np.zeros(len(drawn[0][0]), dtype=int)
    for side in hang.SIDES:
        places = in_scan(row if side == "right" else wing.carried(row, wings.mirror))
        for n, name in enumerate(mended.FORE):
            own = f"{side}.{name}"
            heads[own], tails[own], parents[own] = places[n], places[n + 1], f"{side}.{mended.FORE[n - 1]}" if n else TRUNK
            for helper in (one for one in hung.names if one.startswith(f"{own}.")):
                short = helper.endswith(".fold")
                heads[helper], tails[helper], parents[helper] = places[n], places[n] + (0.25 if short else 1.0) * (places[n + 1] - places[n]), parents[own] if short else own
            corners, triangles = wings.bones[name]
            one = (in_scan(corners), triangles) if side == "right" else (in_scan(wing.carried(corners, wings.mirror)), triangles[:, ::-1])
            drawn.append(four.coarser(*one))
            whose.append(np.full(len(drawn[-1][0]), hung.names.index(own)))
    points, faces = hang.together(drawn)
    kept: dict[str, Any] = {name: film[name] for name in ("faces", "stride", "seconds", "sole", "eye", "rests", "joints", "bare")}
    kept |= {"bones.points": points, "bones.faces": faces, "bones.whose": np.concatenate(whose)}
    np.savez_compressed(
        path, points=hung.points, shares=hung.shares.astype(np.float32), names=np.array(hung.names), moves=hung.moves[:, moments : 2 * moments], open=hung.moves[:, :moments], folding=hung.moves[:, 2 * moments :],
        heads=np.array([heads[name] for name in hung.names]), tails=np.array([tails[name] for name in hung.names]), parents=np.array([hung.names.index(parents[name]) if parents[name] else -1 for name in hung.names]),
        **kept,
    )  # fmt: skip


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--joined", type=Path, default=stiff.FILM.with_name("apart.npz"), help="the skin tools/bones_coat_join.py --animal chicken-toes-apart made")
    parser.add_argument("--mended", type=Path, default=stiff.BUILT / "mend.npz", help="the pieces as tools/bones_mend.py laid them")
    parser.add_argument("--walked", type=Path, default=level.FILM, help="the chicken tools/bones_steady.py walked")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skin, its shares and the walk are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    made, kept, film = (stiff.loaded(path) for path in (args.joined, args.mended, args.walked))
    if str(made["sha256"]) != SOURCES["scan"]["sha256"]:
        fail("the skin was made of another scan")
    wings = winged(kept)
    row = jointed(wings)
    parts = [str(name) for name in made["names"]]
    low, cell = made["low"], float(made["cell"])
    # The trunk and the thigh as the wings are laid on them, on the left too, and at other moments of the stride.
    asked_of = [(standing(film), "right"), (standing(film, "left"), "left"), *((k, "right") for k in range(0, film["moves"].shape[1], SELDOM))]
    with ThreadPoolExecutor(WORKERS) as pool:
        body, other, *strode = pool.map(lambda one: borne(made, film, *one), asked_of)
    own = turned(made["points"])
    own = own[body.at(own) < cell]
    back = float(own[(own[:, 0] > OVER[0]) & (own[:, 0] < OVER[1])][:, 1].max())
    asked = Asked(row, wings.mirror, back, body, (wings.hides[FORE][::THIN], wings.hides[HAND][::THIN]))
    seen = looked()
    lay = folded(asked, seen)
    there = lay.joints(row)

    rng = np.random.default_rng(0)
    shaken = [told(folded(asked, one, near=lay), asked, one) for one in (looked(rng.normal(0.0, SHAKEN, 8)) for _ in range(TIMES))]
    spread = {name: [float(np.median(values)), float(np.std(values))] for name, values in {"elbow": [one["open"][0] for one in shaken], "wrist": [one["open"][1] for one in shaken], **{key: [one[key] for one in shaken] for key in ("rises", "out", "looks")}}.items()}
    others = {"fossils": folded(asked, seen, hinges=(FOSSILS["elbow"], FOSSILS["wrist"])), "free": folded(asked, seen, hinges=lay.open, touch=False)}

    strides = [told(folded(one, seen, near=lay), one, seen) for one in (replace(asked, body=each) for each in strode)]

    left = [other.rests(wing.carried(wing.carried(wings.hides[name][::THIN], one), wings.mirror), DEEPEST) for name, one in zip((FORE, HAND), wing.posed(row, lay.turn, lay.open)[1:], strict=True)]

    # How near the bones come, and how much of each length would be in the body were it stiff.
    done = wing.posed(row, lay.turn, lay.open)
    solid = cKDTree(wings.trunk[0])
    clear, pressed = {}, {}
    for name, one in zip(mended.FORE, done, strict=True):
        corners = wings.bones[name][0]
        corners = corners[np.linalg.norm(corners - row[0], axis=1) > JOINT]
        clear[name] = float(solid.query(wing.carried(corners, one))[0].min())
        cubes = turned(np.argwhere(made["part"] == parts.index(f"right.{name}")) * cell + low)
        cubes = cubes[np.linalg.norm(cubes - row[0], axis=1) > SHOULDER]
        pressed[name] = [float((body.at(each) < 0.0).sum()) * cell**3 / 1000.0 for each in (cubes, wing.carried(cubes, one))]

    # How deep the bones that meet at the elbow and the wrist go into each other, as they lay and folded.
    solid_of = [[(wing.carried(wings.bones[name][0], one), wings.bones[name][1]) for name, one in zip(mended.FORE, each, strict=True)] for each in (np.tile(np.eye(4), (3, 1, 1)), done)]
    ends = {joint: [into(each[n], each[n + 1]) for each in solid_of] for n, joint in enumerate(("elbow", "wrist"))}

    # The rig, and the walk with the wings as they lay, then folded, then being folded.
    shares, names = shares_of(wings, film, made)
    moments = film["moves"].shape[1]
    steps = np.linspace(0.0, 1.0, STEPS)
    gone = np.concatenate([np.zeros(moments), np.ones(moments), steps])
    trunk = film["moves"][:, np.concatenate([np.arange(moments), np.arange(moments), np.zeros(STEPS, dtype=int)])]
    moves = np.concatenate([trunk, trunk[0] @ wing_moves(row, wings.mirror, lay, gone)])
    bony = [(film["bones.points"][film["bones.whose"] == n], n) for n in np.unique(film["bones.whose"]) if n > 0]
    bony = [(in_scan(wings.trunk[0]), 0), *bony]
    many = len(film["names"])
    for n, name in enumerate(names):
        side, _, own_ = name.partition(".")
        corners = wings.bones[own_][0]
        bony.append((in_scan(corners if side == "right" else wing.carried(corners, wings.mirror)), many + n))
    marks = [(points[:: max(1, len(points) // hang.CORNERS)], n) for points, n in bony]
    marked = np.concatenate([points for points, _ in marks]), np.concatenate([np.full(len(points), n) for points, n in marks])
    hung = strung(film, shares, names, moves, row, wings.mirror, marked)
    joints = rings(shares, [*(str(name) for name in film["names"]), *names])
    room = coat.volume(hung.points, hung.faces)
    walks = {"before": range(0, moments, stiff.EVERY), "now": range(moments, 2 * moments, stiff.EVERY), "folding": range(2 * moments, 2 * moments + STEPS, 6)}
    worn = {name: hang.measured(hung, skin.skinned, at, room, joints) for name, at in walks.items()}
    wide = [over(hung, k, film["moves"][0, 0]) for k in (0, moments)]
    rises = notarium(wings.trunk[0])
    ways = np.diff(there, axis=0)
    result: dict[str, Any] = {
        "lay": {"long": np.linalg.norm(np.diff(row, axis=0), axis=1).tolist(), "open": list(wing.bends(row)), "aside": wing.out_of_plane(row)},
        "found": told(lay, asked, seen),
        "picture": pictured(lay, asked, seen),
        "shaken": {"by": SHAKEN, "times": TIMES, **spread},
        "body": {"at": standing(film), **{name: [float(min(values)), float(max(values))] for name, values in {"elbow": [one["open"][0] for one in strides], "wrist": [one["open"][1] for one in strides], "rises": [one["rises"] for one in strides]}.items()}},
        "otherwise": {name: told(one, asked, seen) for name, one in others.items()},
        "beside": {"fossils": FOSSILS, "mounts": mounted(), "here": {"back": rises, "upper arm": wing.slope(-ways[0]) * -1.0 - rises, "forearm": -wing.slope(ways[1]) + rises, "hand": -wing.slope(ways[2]) - rises}},
        "left": left,
        "bones": clear,
        "ends": ends,
        "pressed": pressed,
        "skin": worn,
        "wide": wide,
        "unlike": unlike(hung, film),
        "chosen": {"off": OFF, "lies": LIES, "deepest": DEEPEST, "keep": hang.KEEP, "helpers": hang.HELPERS, "back": back},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    found = result["found"]
    said = (
        f"bones wing: folded, the elbow is {found['open'][0]:.0f} degrees open and the wrist {found['open'][1]:.0f}, where they lay {result['lay']['open'][0]:.0f} and {result['lay']['open'][1]:.0f}; the photographed chicken is matched to {found['off']:.1f} mm"
        f"; over its wings the chicken is {wide[1]:.0f} mm wide, where it was {wide[0]:.0f}; its skin keeps {100 * worn['now']['room'][0]:.1f} to {100 * worn['now']['room'][1]:.1f}% of its room, and the wing's joints at least {100 * min(low_ for low_, _ in worn['now']['girth'].values()):.0f}% of their girth"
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
    saved(args.film, film, hung, wings, row, moments)
    print(said)


if __name__ == "__main__":
    main()
