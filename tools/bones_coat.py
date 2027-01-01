"""Hang a scanned alligator's own skin on its own bones, walk it, and measure what the walk does to the skin.

    build/env/.venv/bin/python -I tools/bones_coat.py --scan Alligator.zip

`tools/bones_four.py` walks the scanned alligator's bones on four legs. The
same scan holds its skin, which `tools/bones_coat_join.py` made whole. Here
each place of the skin is given to the bones inside it, by shares that
spread from the bones through the body, and is carried by them through the
walk in three ways that others use. How much room the body takes, how much of
it twice, how far the skin is stretched, how thick each joint stays, and
whether the bones stay inside it, are measured at even moments of the stride
and beside the scan.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fore as arms
import bones_four as walk
import numpy as np
from bones import coat, laid, skin
from bones.simm import Array, Mesh
from bones.table import differing, dump, named, tidy
from bones_fore import Scanned, framed
from numpy.typing import NDArray
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v39"
OUT = ROOT / "docs" / "bones" / "v39" / "coat.json"
JOINED = ROOT / "build" / "bones" / "v39" / "joined.npz"
WALK = ROOT / "build" / "bones" / "v37" / "walk.npz"
FILM = ROOT / "build" / "bones" / "v39" / "coat.npz"
AGREES, WRITTEN = 6e-3, 4
# In millimetres: the side of a cube of the body, and how far apart the lines are that are stood up through the skin.
CUBE, APART = 2.0, 0.7
# How many bones may hold one place. Four is what the glTF format takes at once.
KEEP = 4
# The moments of the stride that are measured, of its 48, and how many of a bone's corners are asked after at most.
EVERY, CORNERS = 4, 6000
# The moment at which the right wrist is drawn each way.
NEAR = 12
# A triangle of skin is called stretched when it is over this many times as long some way, and squeezed when under one part in as many.
LONG = 1.5
BLEND, DUAL, STRUNG = "blend", "dual", "strung"
# How many helpers the twist of a long bone is strung over. A forearm is wrung at its far end by the hand; an upper arm and a thigh at their near end, by the trunk that does not turn with them.
HELPERS = 4
WRUNG = {"RForearm": "hand.palm", "RHumerus": "trunk", "RFemur": "trunk"}
# The ring of a joint is the skin that the bones on both its sides each hold at least so much of.
RING = 0.3
JOINTS = {
    "shoulder": (("trunk", "right.blade"), "right.RHumerus"), "elbow": (("right.RHumerus",), "right.RForearm"), "wrist": (("right.RForearm",), "right.hand.palm"),
    "hip": (("trunk",), "right.RFemur"), "knee": (("right.RFemur",), "right.RTibFib"), "ankle": (("right.RTibFib",), "right.foot.palm"),
}  # fmt: skip
SIDES = ("right", "left")
# What the bones along the body's middle are called, or begin with. A trunk may be one bone or be broken along its back.
MIDDLE, BACK = ("trunk", "tail.", "back.", "head"), ("back.", "head")
# The tail's bones are published straight and its skin as it lay, bent. In millimetres along the scan: where the two part, the stretch behind the legs that shows how high in the tail the bones lie, and how far apart the tail is cut across. Then how many stiff lengths the bones are laid as.
BENDS_AT, ALIKE, ACROSS = -370.0, (-490.0, -390.0), 10.0
LENGTHS = 12
# How much higher than wide the tail must be before it is said to lean.
TALL = 1.3
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])
SOURCES: dict[str, Any] = {
    "scan": arms.SCAN,
    "shares": {"doi": ["10.1145/1276377.1276466", "10.1145/2485895.2485919"]},
    DUAL: {"doi": ["10.1145/1230100.1230107", "10.1145/1409625.1409627"]},
}

ABOUT = {
    "units": "millimetres, millilitres, degrees, or shares; [least, most] over the moments measured",
    "skin": "pieces: how much room the authors' pieces of skin hold, with the right limbs' again as the left ones'; whole: how much the one skin made of them holds; off: how far the pieces' corners that are not on a cut are from it, the middle and the ninety-ninth of a hundred, which is where a gap was made; leaned: the parts that only leaned on each other, with a gap left between them",
    "tail": "behind where the published bones, which are straight, leave the skin, which lay bent: how long the bones are and the line in the skin they are laid along, to its tip; high: how high in the tail the bones lie, of its height; lean: how far the tail leans over to its left behind the legs and at its tip, by its skin and by its bones, and how far the two are apart at most; bends: the most that one stiff length is bent from the one before it; published and laid: the share of the bones' corners there that the skin does not go round, as published and as laid here",
    "scan": "in the scan's own pose: out, the share of the bones' corners that the skin does not go round, and which bones they are of",
    "ways": "blend mixes where the bones would put a place; dual mixes the bones' turns and slides as dual quaternions; strung is blend with the twists let into the skin by helpers along the limb: the hand's from the elbow to the wrist, and the upper arm's and the thigh's from their far ends to the trunk. girth: how thick each right joint is beside the scan, by how far the skin that the bones on both its sides hold is from its own middle. room: the room the body takes, as a share of the room in the scan. twice: the room the skin goes round more than once. out: the share of the bones' corners that are outside the skin; worst: the bones with the largest share of theirs outside at any moment. long and short: the share of the skin's area that is over 1.5 times as long some way as in the scan, or under two thirds; hundredth: how many times as long the most stretched hundredth of the skin is at least",
    "turns": "how far each right bone is turned from where it lay in the scan, as seen from the bone before it",
    "twists": "the part of such a turn that goes round the long bone's own line: the hand's for the forearm, and for the upper arm and the thigh their own",
    "ground": "sole: how far the skin goes under the ground the bones were stood on. belly: how far the lowest skin that the trunk alone holds, ahead of the tail, is over the lowest skin of all; chest: the same for the trunk's own bones over the bones' ground",
    "supposed": "that the left limbs are the right ones in a mirror; that the skin is held by the bone and by nothing else, with no muscle that swells or slides under it; that a limb's skin takes up a twist evenly along the bone, with nothing measured of how a living one does; that the trunk, the neck and the head are one stiff piece and the tail is held straight behind it, as in the walk, but rolled upright, which the walk left leaning; that the bones lie in the middle of the bent and leaning tail from side to side, and as high in it to its tip as they do behind the legs; and all that docs/bones/v37 supposes of the walk itself",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones coat: {message}")


@dataclass(frozen=True)
class Bone:
    """One bone, or some that go together: its corners and triangles in the scan, the matrix from there to the axes the walk tells it by, and which of the walk's bones it is. `ends` is where it begins and ends in the scan, if that is told, and `after` which bone it hangs from, if not the usual one."""

    points: Array
    faces: NDArray[np.int64]
    rest: Array
    by: str
    ends: Array | None = None
    after: str = ""


def together(sheets: Sequence[tuple[Array, NDArray[np.int64]]]) -> tuple[Array, NDArray[np.int64]]:
    """Some surfaces as one."""
    before = np.cumsum([0, *(len(points) for points, _ in sheets)])
    return np.concatenate([points for points, _ in sheets]), np.concatenate([faces + first for (_, faces), first in zip(sheets, before, strict=False)])


def cut(points: Array, faces: NDArray[np.int64], within: NDArray[np.bool_]) -> tuple[Array, NDArray[np.int64]]:
    """The part of a surface whose corners are within."""
    return points[within], (np.cumsum(within) - 1)[faces[within[faces].all(axis=1)]]


def matrix(turn: Array, move: Array) -> Array:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = turn, move
    return out


def flat(meshes: Mapping[str, Mesh], wrist: Array, names: tuple[str, str, str], digits: Mapping[str, tuple[str, ...]], by: tuple[str, str]) -> dict[str, Bone]:
    """A hand's or a foot's bones: those of the palm together and each finger's, which `flat_hand` straightened by itself. `by` is what the walk calls the palm and the fingers."""
    there, _, long = arms.flat_hand(meshes, wrist, names, digits)
    block, palm, finger = names
    parts: dict[str, list[tuple[Array, Array]]] = {"palm": []}
    called: dict[str, list[str]] = {"palm": []}
    at = 0
    for n, (digit, ones) in enumerate({"": (), **digits}.items()):
        for name, part in ((block if n == 0 else f"{palm}{n}", "palm"), *((f"{finger}{digit}{one}", digit) for one in ones)):
            points = meshes[name].points
            parts.setdefault(part, []).append((points, there[at : at + len(points)]))
            called.setdefault(part, []).append(name)
            at += len(points)
    out = {}
    for part, both in parts.items():
        was, new = (np.concatenate([one[n] for one in both]) for n in range(2))
        moved = laid.matched(was, new)
        if abs(moved.size - 1.0) > 1e-6 or np.abs(moved.at(was) - new).max() > 1e-6:
            fail(f"the {by[0]}'s {part} is not laid flat as one piece")
        ahead = long if part != "palm" and by[1] != by[0] else 0.0
        faces = together([(meshes[name].points, arms.cornered(meshes[name])) for name in called[part]])[1]
        out[f"{by[0]}.{part}"] = Bone(was, faces, matrix(moved.turn, moved.move - [ahead, 0.0, 0.0]), by[0] if part == "palm" else by[1])
    return out


def leaned(points: Array) -> float:
    """How far a cloud's longest way across leans from upright, in degrees, to the animal's left as positive."""
    way = np.linalg.eigh(np.cov((points - np.median(points, axis=0)).T))[1][:, 1]
    return float(np.degrees(np.arctan(way[0] / way[1])))


def tail_line(hide: tuple[Array, NDArray[np.int64]], bones: Array) -> tuple[Callable[[Array], Array], Callable[[Array], Array], dict[str, Any]]:
    """Where in the bent and leaning tail its bones lie, and how far it leans, at any place along the scan."""
    points, faces = hide
    end = float(points[:, 2].min())
    at = np.arange(BENDS_AT, end + 0.5 * ACROSS, -ACROSS)
    sheets = [coat.outline(points, faces, float(z)) for z in at]
    # A tail as wide as it is high does not lean any way. It is taken to stand upright where it leaves the trunk.
    leans: list[tuple[float, float]] = []
    for sheet in sheets:
        # It may lean by more than half a right angle, so each cut is asked beside the one before.
        leans.append(coat.lean(sheet, leans[-1][0] if leans and leans[-1][1] > TALL else 0.0))
    sure = np.array([ratio > TALL for _, ratio in leans])
    where, found = np.concatenate([np.full(int(sure.sum()), BENDS_AT), at[sure]]), np.concatenate([np.zeros(int(sure.sum())), [angle for (angle, _), ok in zip(leans, sure, strict=True) if ok]])
    lean = smooth(where, found, 3)
    # How high in the tail its bones lie, where bones and skin still agree, is kept to the tip.
    high = []
    for z, sheet in zip(at, sheets, strict=True):
        if ALIKE[0] <= z <= ALIKE[1]:
            low, top = sheet[:, :, 1].min(), sheet[:, :, 1].max()
            high.append((np.median(bones[np.abs(bones[:, 2] - z) < 0.5 * ACROSS][:, 1]) - low) / (top - low))
    middles = np.array([coat.midway(sheet, float(angle), float(np.median(high))) for sheet, angle in zip(sheets, lean(at), strict=True)])
    x, y = smooth(at, middles[:, 0], 5), smooth(at, middles[:, 1], 5)
    own = np.array([leaned(bones[np.abs(bones[:, 2] - z) < ACROSS][:, :2]) for z in at])
    told = {"high": float(np.median(high)), "lean": {"skin": [float(found[sure.sum() :][0]), float(found[-1])], "bones": [float(own[sure][0]), float(own[sure][-1])], "apart": float(np.abs(own[sure] - found[sure.sum() :]).max())}}
    return lambda z: np.stack([x(z), y(z), z], axis=-1), lean, told


def smooth(at: Array, values: Array, many: int) -> Callable[[Array], Array]:
    """One gentle curve through what was found along the tail."""
    curve = np.polynomial.Polynomial.fit(at, values, many)
    return lambda z: np.asarray(curve(z), dtype=float)


def lengths(points: Array, faces: NDArray[np.int64]) -> tuple[Array, NDArray[np.int64]]:
    """The ends of the straight tail's stiff lengths, and which of them each corner is of, by the piece of bone it is on: 0 for what stays with the trunk."""
    straight = np.array([[0.0, float(np.median(points[np.abs(points[:, 2] - z) < ACROSS][:, 1])), z] for z in np.linspace(BENDS_AT, float(points[:, 2].min()), LENGTHS + 1)])
    whose = np.zeros(len(points), dtype=np.int64)
    for sheet in arms.pieces(points, faces):
        whose[sheet] = min(LENGTHS, int(np.searchsorted(-straight[:, 2], -points[sheet][:, 2].mean())))
    return straight, whose


def laid_in(points: Array, faces: NDArray[np.int64], hide: tuple[Array, NDArray[np.int64]], trunk: Array) -> tuple[tuple[Array, NDArray[np.int64]], dict[str, Bone], dict[str, Any]]:
    """The straight tail in its bent skin: what stays with the trunk, the rest as stiff lengths that each hang on the one before, and what was found of the two. No piece of bone is cut. In the walk each length is straight behind the trunk again, and rolled upright by as much as the skin leans."""
    end = float(hide[0][:, 2].min())
    straight, whose = lengths(points, faces)
    place, lean, told = tail_line(hide, points)
    # The line goes on a little past the tip, in case the bones are the longer.
    z = np.arange(BENDS_AT, end - 20.0, -0.1)
    line = place(z)
    joints, passed = [line[0]], 0
    for long in np.linalg.norm(np.diff(straight, axis=0), axis=1):
        reach = np.linalg.norm(line[passed:] - joints[-1], axis=1) >= long
        if not reach.any():
            fail("the tail's bones are longer than its skin")
        passed += int(np.argmax(reach))
        joints.append(line[passed])
    out, bends = {}, []
    before = np.array([0.0, 0.0, -1.0])
    for n in range(1, LENGTHS + 1):
        one, two = (each / np.linalg.norm(each) for each in (straight[n] - straight[n - 1], joints[n] - joints[n - 1]))
        axis = np.cross(one, two)
        far = float(np.linalg.norm(axis))
        turn = coat.about(axis / far, float(np.degrees(np.arctan2(far, one @ two)))) if far > 1e-9 else np.eye(3)
        put = matrix(turn, joints[n - 1] - turn @ straight[n - 1])
        upright = coat.about(np.array([0.0, 0.0, 1.0]), float(lean(np.array(0.5 * (joints[n - 1][2] + joints[n][2])))))
        rolled = matrix(upright, straight[n - 1] - upright @ straight[n - 1])
        own, triangles = cut(points, faces, whose == n)
        out[f"tail.{n}"] = Bone(own @ turn.T + put[:3, 3], triangles, trunk @ rolled @ np.linalg.inv(put), "trunk", np.array(joints[n - 1 : n + 1]))
        bends.append(float(np.degrees(np.arccos(np.clip(before @ two, -1.0, 1.0)))))
        before = two
    along = np.linalg.norm(np.diff(line[z >= end], axis=0), axis=1).sum()
    told |= {"bones": float(np.linalg.norm(np.diff(straight, axis=0), axis=1).sum()), "skin": float(along), "bends": max(bends)}
    return cut(points, faces, whose == 0), out, told


Laying = Callable[[Array, NDArray[np.int64], tuple[Array, NDArray[np.int64]], Array], tuple[tuple[Array, NDArray[np.int64]], dict[str, Bone], dict[str, Any]]]


def bones_of(meshes: Mapping[str, Mesh], front: Scanned, back: Scanned, hide: tuple[Array, NDArray[np.int64]], laying: Laying = laid_in) -> tuple[dict[str, Bone], dict[str, Any]]:
    """The trunk with all that is fixed to it, the tail in its skin, and every bone of the right limbs; and what was found of the tail. `laying` puts the tail in its skin."""
    torso, faces = meshes["Torso"].points, arms.cornered(meshes["Torso"])
    sheets = arms.pieces(torso, faces)[:12]
    blades = [one for one in sheets if arms.GIRDLE[0] < torso[one].mean(axis=0)[2] < arms.GIRDLE[1] and arms.PIECES[0] < len(one) < arms.PIECES[1]]
    of_blade = np.zeros(len(torso), dtype=bool)
    of_blade[np.concatenate(blades)] = True
    right = np.zeros(len(torso), dtype=bool)
    right[np.concatenate([one for one in blades if torso[one].mean(axis=0)[0] < 0.0])] = True
    fixed = [cut(torso, faces, ~of_blade), *((meshes[name].points, arms.cornered(meshes[name])) for name in ("Neck", "Skull-left", "Skull-right"))]
    level = matrix(arms.LAID, np.array([0.0, 0.0, walk.across(back)]) - arms.LAID @ back.shoulder)
    fore, tail, told = laying(meshes["WholeTail"].points * walk.TAIL + walk.TAIL_TO, arms.cornered(meshes["WholeTail"]), hide, level)
    out = {
        "trunk": Bone(*together([*fixed, fore]), level, "trunk"),
        **tail,
        "blade": Bone(*cut(torso, faces, right), matrix(arms.LAID, -arms.LAID @ front.shoulder), "blade"),
    }
    for limb, names in ((front, ("RHumerus", "RForearm")), (back, ("RFemur", "RTibFib"))):
        for name, near, far in zip(names, (limb.shoulder, limb.elbow), (limb.elbow, limb.wrist), strict=True):
            out[name] = Bone(meshes[name].points, arms.cornered(meshes[name]), np.linalg.inv(framed(near, far, limb.axis)), name)
    return out | flat(meshes, front.wrist, arms.HAND, arms.DIGITS, ("hand", "hand")) | flat(meshes, back.wrist, walk.FOOT, walk.TOES, ("foot", "toes")), told


def as_walked(bones: Mapping[str, Bone], held: Mapping[str, Any]) -> None:
    """Refuse bones that are not the walk's own, corner for corner, once they are laid by the axes the walk tells them by."""
    for by in dict.fromkeys(one.by for one in bones.values()):
        shape = held[f"shape.{by}.points"]
        mine = np.concatenate([one.points @ one.rest[:3, :3].T + one.rest[:3, 3] for one in bones.values() if one.by == by])
        # The walk draws the largest bones by fewer corners, so there the boxes are compared.
        same = np.abs(np.sort(mine, axis=0) - np.sort(shape, axis=0)).max() < 1e-3 if len(mine) == len(shape) else np.abs(np.array([mine.min(axis=0) - shape.min(axis=0), mine.max(axis=0) - shape.max(axis=0)])).max() < 2.0 * walk.GRAIN
        if by != "trunk" and not same:
            fail(f"the walk's {by} is another bone")


def split(name: str) -> tuple[str, str]:
    """The side a bone is on and what it is, with no side for the trunk and the tail."""
    side, _, own = name.partition(".")
    return (side, own) if side in SIDES else ("", name)


def sided(bones: Mapping[str, Bone]) -> list[str]:
    """What the bones are called: those of the middle, then the right ones and the left ones."""
    alone = [name for name in bones if name.startswith(MIDDLE)]
    return [*alone, *(f"{side}.{name}" for side in SIDES for name in bones if name not in alone)]


def corners(bones: Mapping[str, Bone], name: str) -> Array:
    """A bone's corners in the scan. A left one is the right one in a mirror."""
    side, own = split(name)
    return bones[own].points * ([-1.0, 1.0, 1.0] if side == "left" else [1.0, 1.0, 1.0])


def skeleton(bones: Mapping[str, Bone]) -> tuple[Array, NDArray[np.int64], NDArray[np.int64]]:
    """Every bone in the scan's pose, drawn by fewer corners where it has many, and whose each corner is."""
    sheets = []
    for name in sided(bones):
        faces = bones[split(name)[1]].faces
        sheets.append(walk.coarser(corners(bones, name), faces[:, ::-1] if name.startswith("left") else faces))
    return *together(sheets), np.repeat(np.arange(len(sheets)), [len(points) for points, _ in sheets])


PARENTS = {"blade": "trunk", "RHumerus": "blade", "RForearm": "RHumerus", "hand.palm": "RForearm", "RFemur": "trunk", "RTibFib": "RFemur", "foot.palm": "RTibFib"}


def jointed(bones: Mapping[str, Bone], names: Sequence[str]) -> tuple[Array, Array, NDArray[np.int64]]:
    """Where every bone of a rig begins and ends in the scan, and which one it hangs from: the first, the trunk, from none. A helper lies along its own bone and hangs from it."""
    heads, tails, parents = [], [], []
    for name in names:
        side, own = split(name)
        if (ends_ := bones[own].ends if own in bones else None) is not None:
            heads.append(ends_[0])
            tails.append(ends_[1])
            parents.append(names.index(bones[own].after or tail_after(own)))
            continue
        bone, helper = own.split(".twist.")[0], ".twist." in own
        back, one = np.linalg.inv(bones[bone].rest), bones[bone]
        along = one.points @ one.rest[0, :3] + one.rest[0, 3]
        # The trunk begins between the hips, a long bone at its joint and a finger where it leaves the palm.
        first, last = (0.0, 100.0) if bone in ("trunk", "blade") else (float(along.min()) if bone.split(".")[0] in ("hand", "foot") and not bone.endswith("palm") else 0.0, float(along.max()))
        middle = np.array([0.0, 0.0, aside(one, along, first)]) if bone.split(".")[0] in ("hand", "foot") else np.zeros(3)
        ends = [(back @ [at, middle[1], middle[2], 1.0])[:3] * ([-1.0, 1.0, 1.0] if side == "left" else [1.0, 1.0, 1.0]) for at in (first, last)]
        heads.append(ends[0])
        tails.append(ends[1])
        above = bone if helper else one.after or PARENTS.get(bone, f"{bone.split('.')[0]}.palm" if bone != "trunk" else "")
        parents.append(-1 if not above else names.index(above if above in names else f"{side}.{above}"))
    return np.array(heads), np.array(tails), np.array(parents)


def tail_after(name: str) -> str:
    """Which bone a length of the tail hangs from: the one before it, and the first from the trunk."""
    number = int(name.split(".")[1])
    return "trunk" if number == 1 else f"tail.{number - 1}"


def aside(one: Bone, along: Array, first: float) -> float:
    """How far to the side a finger lies where it begins."""
    near = along < first + 3.0
    return float((one.points[near] @ one.rest[2, :3] + one.rest[2, 3]).mean())


def moves(bones: Mapping[str, Bone], held: Mapping[str, Any]) -> Array:
    """For every bone and every moment, the matrix from the scan to where the walk has it."""
    out = []
    for name in sided(bones):
        side, own = split(name)
        if not side:
            out.append(held[f"{walk.SLIDING}.{bones[own].by}"] @ bones[own].rest)
            continue
        world = held[f"{walk.SLIDING}.{side}.{bones[own].by}"]
        # The walk draws a left bone from its right one's corners in a mirror, across the walk's third axis. Across the scan that is its first.
        out.append(world @ bones[own].rest if side == "right" else world @ np.diag([1.0, 1.0, -1.0, 1.0]) @ bones[own].rest @ MIRROR)
    return np.array(out)


def fleshed(bones: Mapping[str, Bone], made: Mapping[str, Any]) -> coat.Flesh:
    """The body in cubes, filled with every bone's share."""
    return filled([corners(bones, name) for name in sided(bones)], made, CUBE)


def filled(clouds: Sequence[Array], made: Mapping[str, Any], cube: float) -> coat.Flesh:
    """A joined skin's body in cubes of such a side, filled with the share of every bone, each told by its corners in the scan."""
    cell, low = float(made["cell"]), made["low"]
    many = np.floor(np.array(made["field"].shape) * cell / cube).astype(int)
    near = np.stack(np.meshgrid(*(np.clip(np.rint(np.arange(n) * cube / cell).astype(int), 0, made["field"].shape[way] - 1) for way, n in enumerate(many)), indexing="ij"), axis=-1)
    field, part = made["field"][tuple(np.moveaxis(near, -1, 0))], made["part"][tuple(np.moveaxis(near, -1, 0))]
    # The outermost cubes reach a little out of the skin, so that every place of it has one.
    part = np.where(field < 0.35 * cube, part, -1)
    holder = np.full(part.shape, -1)
    for k, cloud in enumerate(clouds):
        cubes = np.unique(np.rint((cloud - low) / cube).astype(np.int64), axis=0)
        cubes = cubes[((cubes >= 0) & (cubes < part.shape)).all(axis=1)]
        free = holder[tuple(cubes.T)] < 0
        holder[tuple(cubes[free].T)] = k
    return coat.spread(low, cube, part, made["joined"], holder, len(clouds))


def shared(flesh: coat.Flesh, made: Mapping[str, Any]) -> Array:
    """The shares of every corner of the skin."""
    points = made["points"]
    at = np.clip(np.rint((points - made["low"]) / float(made["cell"])).astype(np.int64), 0, np.array(made["part"].shape) - 1)
    part = made["part"][tuple(at.T)]
    if (part < 0).any():
        fail(f"{int((part < 0).sum())} corners of the skin belong to no part of the body")
    return coat.taken(flesh, points, part)


@dataclass(frozen=True)
class Hung:
    """The skin at rest, its triangles and shares, some of every bone's corners and whose they are, and every bone's matrices."""

    points: Array
    faces: NDArray[np.int64]
    shares: Array
    marks: Array
    whose: NDArray[np.int64]
    names: list[str]
    moves: Array


def helped(hung: Hung, ends: Mapping[str, tuple[Array, Array]], wrung_by: Mapping[str, str] = WRUNG) -> tuple[Hung, dict[str, Array]]:
    """The same skin with helpers in the long bones that are wrung, and the twist they let in at every moment of the right ones. `ends` is where each right bone begins and ends in the scan, and `wrung_by` what wrings it: a bone of the middle at its near end, or one of its own side at its far one."""
    told = {}
    for side in SIDES:
        for bone, by in wrung_by.items():
            near, far = (one * ([1.0, 1.0, 1.0] if side == "right" else [-1.0, 1.0, 1.0]) for one in ends[bone])
            hung, wrung = let_in(hung, f"{side}.{bone}", by if by in hung.names else f"{side}.{by}", near, far, by in hung.names)
            if side == "right":
                told[bone] = wrung
    return hung, told


def let_in(hung: Hung, bone: str, by: str, near: Array, far: Array, at_near: bool) -> tuple[Hung, Array]:
    """The skin with helpers strung along one long bone from `near` to `far`, which another wrings at its near end or at its far one, and by how much it is wrung at every moment."""
    long = float(np.linalg.norm(far - near))
    axis, own, other = (far - near) / long, hung.names.index(bone), hung.names.index(by)
    # What is at the wrung end is turned so much more than the bone, about the bone's line.
    wrung = coat.twist(np.einsum("kji,kjl->kil", hung.moves[own][:, :3, :3], hung.moves[other][:, :3, :3]), axis)
    along = (hung.points - near) @ axis / long
    matrices = list(hung.moves)
    for n in range(1, HELPERS + 1):
        turned = np.tile(np.eye(4), (len(wrung), 1, 1))
        turned[:, :3, :3] = [coat.about(axis, float(angle) * n / HELPERS) for angle in wrung]
        turned[:, :3, 3] = near - turned[:, :3, :3] @ near
        matrices.append(hung.moves[own] @ turned)
    names = [*hung.names, *(f"{bone}.twist.{n}" for n in range(1, HELPERS + 1))]
    return replace(hung, shares=coat.strung(hung.shares, own, 1.0 - along if at_near else along, HELPERS), names=names, moves=np.array(matrices)), wrung


def rings(hung: Hung) -> dict[str, NDArray[np.int64]]:
    """The skin round each right joint."""
    out = {}
    for joint, (before, after) in JOINTS.items():
        # A trunk broken along its back is still the trunk.
        near = [n for n, name in enumerate(hung.names) if name in before or ("trunk" in before and name.startswith(BACK))]
        one, other = hung.shares[:, near].sum(axis=1), hung.shares[:, hung.names.index(after)]
        out[joint] = np.flatnonzero(np.minimum(one, other) > RING)
        if len(out[joint]) < 20:
            fail(f"only {len(out[joint])} corners of the skin are round the {joint}")
    return out


def marked(hung: Hung, matrices: Array) -> Array:
    """Where the bones' corners go."""
    own = matrices[hung.whose]
    out: Array = np.einsum("nij,nj->ni", own[:, :3, :3], hung.marks) + own[:, :3, 3]
    return out


def outside(hung: Hung, inside: NDArray[np.int64]) -> Array:
    """The share of every bone's corners that the skin does not go round."""
    out: Array = np.bincount(hung.whose, weights=(inside < 1).astype(float), minlength=len(hung.names)) / np.maximum(np.bincount(hung.whose, minlength=len(hung.names)), 1)
    return out


def measured(hung: Hung, carry: Callable[[Array, Array, Array], Array], at: Sequence[int], room: float, joints: Mapping[str, NDArray[np.int64]]) -> dict[str, Any]:
    """One way of carrying the skin through the walk."""
    whole = {name: coat.girth(hung.points[ring]) for name, ring in joints.items()}

    def seen(k: int) -> tuple[list[float], Array, list[float]]:
        matrices = hung.moves[:, k]
        there = carry(hung.points, hung.shares, matrices)
        stood = coat.lines(there, hung.faces, APART)
        inside = stood.within(marked(hung, matrices))
        size, most, least = coat.stretch(hung.points, there, hung.faces)
        order = np.argsort(-most, kind="stable")
        row = [
            stood.room(1) / room, stood.room(2) / 1000.0, float((inside < 1).mean()), coat.share_over(most, size, LONG), coat.share_over(-least, size, -1.0 / LONG),
            float(most[order][np.searchsorted(np.cumsum(size[order]), 0.01 * size.sum())]),
        ]  # fmt: skip
        return row, outside(hung, inside), [coat.girth(there[ring]) / whole[name] for name, ring in joints.items()]

    with ThreadPoolExecutor(coat.WORKERS) as pool:
        found, bones, thick = (np.array(each) for each in zip(*pool.map(seen, at), strict=True))
    out: dict[str, Any] = {name: [float(found[:, n].min()), float(found[:, n].max())] for n, name in enumerate(("room", "twice", "out", "long", "short", "hundredth"))}
    out["girth"] = {name: [float(thick[:, n].min()), float(thick[:, n].max())] for n, name in enumerate(joints)}
    worst = bones.max(axis=0)
    out["worst"] = {hung.names[int(n)]: float(worst[int(n)]) for n in np.argsort(-worst, kind="stable")[:4]}
    return out


def turns(hung: Hung) -> dict[str, list[float]]:
    """How far each right bone is turned from where it lay in the scan, seen from the one before it."""
    before = {"RHumerus": "trunk", "RForearm": "right.RHumerus", "hand.palm": "right.RForearm", "RFemur": "trunk", "RTibFib": "right.RFemur", "foot.palm": "right.RTibFib"}
    out = {}
    for name, other in before.items():
        one, two = (hung.moves[hung.names.index(each)][:, :3, :3] for each in (f"right.{name}", other))
        trace = np.einsum("kij,kij->k", one, two)
        angle = np.degrees(np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0)))
        out[name] = [float(angle.min()), float(angle.max())]
    return out


def ground(hung: Hung, made: Mapping[str, Any], at: Sequence[int], ahead: float) -> dict[str, Any]:
    """Where the lowest skin is, under the feet and under the belly. `ahead` is where the tail begins, along the scan."""
    trunk = hung.names.index("trunk")
    belly = (hung.shares[:, trunk] > 0.99) & (hung.points[:, 2] > ahead)
    bones = (hung.whose == trunk) & (hung.marks[:, 2] > ahead)
    soles, clear, chest = [], [], []
    for k in at:
        there = skin.skinned(hung.points, hung.shares, hung.moves[:, k])[:, 1]
        soles.append(-float(there.min()))
        clear.append(float(there[belly].min() - there.min()))
        chest.append(float(marked(hung, hung.moves[:, k])[bones, 1].min()))
    return {"sole": [min(soles), max(soles)], "belly": [min(clear), max(clear)], "chest": [min(chest), max(chest)]}


def fitted(made: Mapping[str, Any]) -> dict[str, float]:
    """How far the pieces' own corners are from the skin made of them, those on a cut left out."""
    given = made["corners"].astype(np.float64)
    _, which, many = np.unique(np.round(given, 3), axis=0, return_inverse=True, return_counts=True)
    at = np.rint((given - made["low"]) / float(made["cell"])).astype(np.int64)
    # Deep inside the whole body is where a cut's lid is.
    alone = (many[which.reshape(-1)] == 1) & (made["field"][tuple(at.T)] > -0.8 * float(made["cell"]))
    far = cKDTree(np.concatenate([made["points"], made["points"][made["faces"]].mean(axis=1)])).query(given[alone][::7])[0]
    return {"middle": float(np.median(far)), "most": float(np.percentile(far, 99.0))}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--joined", type=Path, default=JOINED, help="the skin tools/bones_coat_join.py made")
    parser.add_argument("--walk", type=Path, default=WALK, help="the walk tools/bones_four.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skin and its shares are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    meshes = walk.opened(args.scan)
    with np.load(args.joined) as one, np.load(args.walk) as other:
        made, held = {name: one[name] for name in one.files}, {name: other[name] for name in other.files}
    if str(made["sha256"]) != arms.SCAN["sha256"]:
        fail("the skin was made of another scan")
    (front, _), back = arms.fitted(meshes), walk.hind_leg(meshes)
    bones, tail = bones_of(meshes, front, back, (made["points"], coat.halved(made["faces"])))
    as_walked(bones, held)
    names = sided(bones)
    shares = shared(fleshed(bones, made), made)
    some = {name: corners(bones, name)[:: max(1, len(corners(bones, name)) // CORNERS)] for name in names}
    hung = Hung(
        made["points"], coat.halved(made["faces"]), shares, np.concatenate(list(some.values())), np.repeat(np.arange(len(names)), [len(one) for one in some.values()]), names, moves(bones, held)
    )
    strung, twists = helped(hung, {"RHumerus": (front.shoulder, front.elbow), "RForearm": (front.elbow, front.wrist), "RFemur": (back.shoulder, back.elbow)})
    joints = rings(hung)
    hung, strung = (replace(one, shares=coat.fewest(one.shares, KEEP)) for one in (hung, strung))
    at = range(0, hung.moves.shape[1], EVERY)
    room = coat.volume(hung.points, hung.faces)
    still = coat.lines(hung.points, hung.faces, APART)
    missed = outside(hung, still.within(hung.marks))
    straight = meshes["WholeTail"].points * walk.TAIL + walk.TAIL_TO
    for said, corners_ in (("published", straight[straight[:, 2] < BENDS_AT]), ("laid", np.concatenate([one.points for name, one in bones.items() if name.startswith("tail.")]))):
        tail[said] = float((still.within(corners_) < 1).mean())
    result: dict[str, Any] = {
        "skin": {
            "pieces": float(made["sizes"].sum()) / 1000.0, "whole": room / 1000.0, "corners": len(hung.points), "faces": len(made["faces"]), "specks": int(made["specks"]), "off": fitted(made), "leaned": made["parted"].tolist(),
        },
        "scan": {
            "corners": len(hung.marks), "twice": still.room(2) / 1000.0, "out": float((still.within(hung.marks) < 1).mean()),
            "worst": {names[int(n)]: float(missed[int(n)]) for n in np.argsort(-missed, kind="stable")[:4]},
        },
        "tail": tail,
        "ways": {BLEND: measured(hung, skin.skinned, at, room, joints), DUAL: measured(hung, coat.dual, at, room, joints), STRUNG: measured(strung, skin.skinned, at, room, joints)},
        "turns": turns(hung),
        "twists": {name: [float(np.abs(one).min()), float(np.abs(one).max())] for name, one in twists.items()},
        "ground": ground(strung, made, at, float(back.shoulder[2])),
        "chosen": {"cube": CUBE, "keep": KEEP, "helpers": HELPERS, "lengths": LENGTHS, "moments": len(at), "gap": float(made["how"][1]), "cell": float(made["cell"])},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    plain, best = result["ways"][BLEND], result["ways"][STRUNG]
    line = (
        f"bones coat: the scanned alligator's own skin keeps {100 * best['room'][0]:.1f} to {100 * best['room'][1]:.1f}% of its room through the walk, and its joints at least {100 * min(low for low, _ in best['girth'].values()):.0f}% of their girth, or {100 * min(low for low, _ in plain['girth'].values()):.0f}% with no helpers along the limbs"
        f"; {100 * best['out'][1]:.2f}% of the bones' corners are outside it at most, where {100 * result['scan']['out']:.2f}% are in the scan"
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
    heads, tails, parents = jointed(bones, strung.names)
    solid, triangles, whose = skeleton(bones)
    drawn: dict[str, Any] = {f"near.{way}": carry(one.points, one.shares, one.moves[:, NEAR]).astype(np.float32) for way, one, carry in ((BLEND, hung, skin.skinned), (DUAL, hung, coat.dual), (STRUNG, strung, skin.skinned))}
    arm = [n for n, name in enumerate(names) if name.startswith(("right.RForearm", "right.hand"))]
    drawn |= {"near.skin": hung.shares[:, arm].sum(axis=1) > 0.6, "near.wrist": held[f"{walk.SLIDING}.joints"][0, NEAR, 2], "sole": np.array(float(np.mean(result["ground"]["sole"])))}
    drawn |= {"bones.points": solid, "bones.faces": triangles, "bones.whose": whose, "heads": heads, "tails": tails, "parents": parents}
    np.savez_compressed(args.film, **drawn, points=strung.points, faces=made["faces"], shares=strung.shares.astype(np.float32), names=np.array(strung.names), moves=strung.moves, stride=held["stride"])
    print(line)


if __name__ == "__main__":
    main()
