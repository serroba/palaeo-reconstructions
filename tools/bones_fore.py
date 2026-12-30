"""Give the crocodile base a front leg: its joints from a scanned alligator's bones, and where its elbow goes from living ones.

    build/env/.venv/bin/python -I tools/bones_fore.py --angles "Tables A3-12_limb joint angles.xlsx" \\
        --sizes "Tables A1-2_body size speed and stride parameters.xlsx" --steps osim_analysis.zip --scan Alligator.zip

No deposit here has a living alligator's front leg joint by joint. Iijima and
others (2021) give three angles of its upper bone and the bend of its elbow,
and `docs/bones/v35` found what those angles mean. So where the elbow and the
wrist were, from the shoulder, is known through the time the hand is down.

Here a rule is told only where the wrist was and asked for the elbow. Four
are tried: straight behind the line from the shoulder to the wrist, straight
out to the side of it, as far round as the other animals' elbows are, and the
leg rule the back leg is posed by. The back leg is asked the same with its
recorded steps.

Then the joints of a front leg are fitted to the bones of a scanned
alligator, and its bones are set by one living step and by two of the rules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_gator as gator
import bones_tipped as published
import numpy as np
from bones import fore, osim
from bones.simm import Array, Mesh
from bones.table import differing, dump, named, tidy
from bones_tipped import FRONT, HIND, POINTS, SIZES, SOURCES, Step
from gator import shapes
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v36"
OUT = ROOT / "docs" / "bones" / "v36" / "fore.json"
FILM = ROOT / "build" / "bones" / "v36" / "arm.npz"
STRAIGHT, SIDE, OTHERS, RULE, NONE = "straight", "side", "others", "rule", "none"
WAYS = (STRAIGHT, SIDE, OTHERS, RULE, NONE)
# How much of the other animals' angles is left out at each end of what is taken for a range, in hundredths, since the odd moment is read wrongly, and what else was tried.
LEFT, LEFTS = 2.5, (0.0, 1.0, 5.0, 10.0, 25.0)
ROUND = np.arange(-180.0, 180.0, 5.0)
AGREES, WRITTEN = 6e-3, 4
SCAN = {"doi": "10.1038/s41467-023-37317-y", "file": "Alligator.zip", "sha256": "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"}
BONES = "Alligator/Bones/"
# How much of each end of the upper bone its joint is fitted to, in millimetres, and what else was tried.
HEAD, HEADS = 4.0, (3.0, 5.0, 7.0)
ELBOW, ELBOWS = 8.0, (6.0, 10.0, 12.0)
WRIST = 3.0
DIGITS = {"I": ("a", "b"), "II": ("a", "b"), "III": ("a", "b", "c"), "IV": ("a", "b", "c"), "V": ("",)}
HAND = ("RCarpals", "RMC", "RFD")
MIDDLE = "3"
# The shoulder blade and the coracoid of each side are the four largest pieces of the trunk within these places along it, the backbone left out.
GIRDLE, PIECES = (-5.0, 50.0), (3000, 20000)
# From the scan's own axes to ahead, up and to the right.
LAID = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
BODIES = ("Body", "Humerus", "Forearm", "Hand")
DRAWN = "al05"

ABOUT = {
    "units": "lengths of the animal's own upper bone for how far off a joint is; lengths of the limb from the shoulder to the wrist, or from the hip to the ankle, for places; degrees; millimetres of the scan where named",
    "elbow": "how far off the elbow is, told only where the wrist was from the shoulder, with the hand on the ground: the middle moment of each animal's steps, and the middle one of the seven animals. straight: straight behind the line from the shoulder to the wrist. side: straight out to the animal's side from it. others: as far round from there as the middle one of the other six animals' elbows is."
    " rule: where the leg rule has it, the shoulder's three angles nearest the middle of the other six animals' ranges, each as a share of its range. left: the rule again, with so many hundredths of the others' angles left out at each end of a range and not 2.5. none: the middle of every place it could be",
    "knee": "the same of the back leg, by its recorded steps: told where the ankle was from the hip. straight: straight ahead of the line from the hip to the ankle",
    "shares": "the elbow again, were the upper bone a half or three fifths of the limb and not as the scanned one's",
    "seen": "how far off a back leg's knee is by the published angles, read as this study reads the front leg's, from the same step recorded in full, in thighs: about how well a front leg's own elbow is known",
    "weights": "kilograms, the middle of each animal's steps",
    "out": "how far round from straight behind an elbow is, or from straight ahead a knee, toward the animal's side: the middle moment of each animal, 0 straight and 90 straight out",
    "kin": "how far off the wrist and the elbow are, told no more than the length of the animal's own limb and the middle path of the other six animals' wrists, with the elbow by the leg rule and the other six animals' ranges. still: the wrist held at the middle of that path all through",
    "base": "what a front leg of another animal of this line can be posed by, from all seven. share: the upper bone's of the limb. low, high: the shoulder's extension, abduction and rotation, which are how far back the upper bone swings in the plane the limb folds in, how far out that plane leans and how far the forearm in it faces out, all nought with the upper bone straight down and the forearm folded straight ahead. path: the wrist from the shoulder, out, back and down, at twenty-one even moments from the hand's landing to its leaving",
    "scan": "the front leg of a scanned alligator. shoulder: the middle of a sphere fitted to the head of the upper bone. elbow: the middle of a cylinder fitted to its far end, and that cylinder's axis. wrist: halfway from the far end of the forearm to the wrist bones. moved: how far each goes when more or less of the bone is fitted, the most. socket: how far the shoulder is from the middle of the hollow of the shoulder blade."
    " square: the angle between the elbow's axis and the upper bone. upper, lower: from joint to joint",
    "drawn": "one step of a living alligator set on the scanned bones, as drawn: how far off the elbow is put straight out to the side and by the leg rule, the middle moment",
    "not_measured": "any front leg joint by joint here, though others have filmed them by X-ray; how the hand was held; how the shoulder blade moved, which it does in living crocodilians",
}


@dataclass(frozen=True)
class Limb:
    """One step of a living limb: where the middle and the far joint were from the near one, at the moments both are known."""

    animal: str
    name: str
    weight: float
    upper: float
    lower: float
    moments: NDArray[np.intp]
    middle: Array
    far: Array


def fail(message: str) -> None:
    raise SystemExit(f"bones fore: {message}")


def fronts(steps: Sequence[Step], weights: Mapping[str, float], upper: float) -> list[Limb]:
    """Every published step of a front leg as places, the whole limb one long."""
    out = []
    for step in steps:
        middle, far = published.far_of(step, published.TIPPED, upper, 1.0 - upper)
        at = np.flatnonzero(np.isfinite(far).all(axis=1))
        if len(at):
            out.append(Limb(step.animal, step.name, weights[step.name], upper, 1.0 - upper, at, middle[at], far[at]))
    return out


def hinds(steps: Sequence[gator.Step]) -> list[Limb]:
    """Every recorded step of a back leg, the whole limb one long."""
    out = []
    for step in steps:
        one = published.seen(step)
        long = one.upper + one.lower
        out.append(Limb(step.animal, step.trial, step.weight, one.upper / long, one.lower / long, np.arange(POINTS), one.joints[:, 1] / long, one.joints[:, 2] / long))
    return out


def by_animal(limbs: Sequence[Limb]) -> dict[str, list[Limb]]:
    """The steps of each animal, the lightest first."""
    order = sorted({one.animal for one in limbs}, key=lambda name: float(np.median([one.weight for one in limbs if one.animal == name])))
    return {name: [one for one in limbs if one.animal == name] for name in order}


def middle_out(limbs: Sequence[Limb], way: float) -> float:
    return float(np.median(np.concatenate([fore.swivel(one.middle, one.far, way) for one in limbs])))


def ranges(turns: Mapping[str, Array], name: str, left: float = LEFT) -> tuple[Array, Array]:
    """The least and the most of the near joint's three angles over every animal but one."""
    low, high = np.percentile(np.concatenate([one for other, one in turns.items() if other != name]), (left, 100.0 - left), axis=0)
    return low, high


def turned(animals: Mapping[str, Sequence[Limb]], way: float) -> dict[str, Array]:
    return {name: np.concatenate([fore.turns(one.middle, one.far, way) for one in rows]) for name, rows in animals.items()}


def ruled(limbs: Sequence[Limb], way: float) -> dict[str, Any]:
    """How far off the middle joint is by each rule, told only where the far one is, each animal by what the others show."""
    animals = by_animal(limbs)
    out_by = {name: middle_out(rows, way) for name, rows in animals.items()}
    turns = turned(animals, way)
    found: dict[Any, dict[str, float]] = {how: {} for how in (*WAYS, *LEFTS)}
    for name, rows in animals.items():
        others = float(np.median([by for other, by in out_by.items() if other != name]))
        off: dict[Any, list[Array]] = {how: [] for how in found}
        for one in rows:

            def missed(by: float | Array, one: Limb = one) -> Array:
                gone: Array = np.linalg.norm(fore.folded(one.far, one.upper, one.lower, by, way) - one.middle, axis=1) / one.upper
                return gone

            off[STRAIGHT].append(missed(0.0))
            off[OTHERS].append(missed(others))
            off[SIDE].append(missed(90.0))
            for how, left in ((RULE, LEFT), *((left, left) for left in LEFTS)):
                off[how].append(missed(fore.nearest(one.far, one.upper, one.lower, *ranges(turns, name, left), way)))
            off[NONE].append(np.median([missed(float(by)) for by in ROUND], axis=0))
        for how, one_by in found.items():
            one_by[name] = float(np.median(np.concatenate(off[how])))
    middles = {how: float(np.median(list(one.values()))) for how, one in found.items()}
    return {**{how: {"middle": middles[how], "animals": found[how]} for how in WAYS}, "left": {f"{left:g}": middles[left] for left in LEFTS}, "out": out_by}


def path_of(rows: Sequence[Limb]) -> Array:
    """The middle of an animal's far joints at each of the twenty-one moments, not a number where none is known."""
    out = np.full((POINTS, 3), np.nan)
    for k in range(POINTS):
        at = [one.far[one.moments == k][0] for one in rows if (one.moments == k).any()]
        if at:
            out[k] = np.median(at, axis=0)
    return out


def middle_path(paths: Iterable[Array]) -> Array:
    """The middle of several animals' paths."""
    out: Array = np.nanmedian(list(paths), axis=0)
    return out


def based(limbs: Sequence[Limb]) -> dict[str, Any]:
    """What all the animals together give another front leg to be posed by."""
    animals = by_animal(limbs)
    low, high = ranges(turned(animals, fore.BACK), "")
    return {"share": limbs[0].upper, "low": low.tolist(), "high": high.tolist(), "path": middle_path(path_of(rows) for rows in animals.values()).tolist()}


def seen_off(steps: Sequence[Step], recorded: Sequence[gator.Step]) -> dict[str, Any]:
    """How far off the published angles of a back leg put its knee, from the same step recorded in full."""
    full = {one.trial: published.seen(one) for one in recorded}
    off: dict[str, list[Array]] = {}
    for step in steps:
        if step.name in full:
            one = full[step.name]
            gone = np.linalg.norm(published.far_of(step, published.TIPPED, one.upper, one.lower)[0] - one.joints[:, 1], axis=1) / one.upper
            off.setdefault(step.animal, []).append(gone[np.isfinite(gone)])
    animals = {name: float(np.median(np.concatenate(rows))) for name, rows in off.items()}
    return {"middle": float(np.median(list(animals.values()))), "steps": sum(len(rows) for rows in off.values()), "animals": animals}


def guessed(limbs: Sequence[Limb], way: float = fore.BACK) -> dict[str, Any]:
    """How far off both joints are told only the others' path and their ranges."""
    animals = by_animal(limbs)
    turns = turned(animals, way)
    paths = {name: path_of(rows) for name, rows in animals.items()}
    found: dict[str, dict[str, float]] = {"elbow": {}, "wrist": {}, "still": {}}
    for name, rows in animals.items():
        path = middle_path(one for other, one in paths.items() if other != name)
        elbow, wrist, still = [], [], []
        for one in rows:
            far = path[one.moments]
            wrist.append(np.linalg.norm(far - one.far, axis=1) / one.upper)
            still.append(np.linalg.norm(np.median(path, axis=0) - one.far, axis=1) / one.upper)
            by = fore.nearest(far, one.upper, one.lower, *ranges(turns, name), way)
            elbow.append(np.linalg.norm(fore.folded(far, one.upper, one.lower, by, way) - one.middle, axis=1) / one.upper)
        for what, off in (("elbow", elbow), ("wrist", wrist), ("still", still)):
            found[what][name] = float(np.median(np.concatenate(off)))
    return {what: {"middle": float(np.median(list(one.values()))), "animals": one} for what, one in found.items()}


# The scanned front leg.


@dataclass(frozen=True)
class Scanned:
    """The bones of a scanned front leg in the scan's own axes and millimetres, and its joints."""

    meshes: Mapping[str, Mesh]
    shoulder: Array
    elbow: Array
    # The line the elbow turns about, square to nothing in particular, out to the animal's side.
    axis: Array
    wrist: Array

    @property
    def upper(self) -> float:
        return float(np.linalg.norm(self.elbow - self.shoulder))

    @property
    def lower(self) -> float:
        return float(np.linalg.norm(self.wrist - self.elbow))


def cornered(mesh: Mesh) -> NDArray[np.int64]:
    """A mesh's faces as triangles."""
    return np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)


def pieces(points: Array, faces: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """The corners of each piece of a mesh that hangs together, the largest first."""
    same, inverse = np.unique(np.round(points, 3), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    edges = np.concatenate([inverse[faces[:, :2]], inverse[faces[:, 1:]]])
    _, label = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(same),) * 2), directed=False)
    of = label[inverse]
    return [np.flatnonzero(of == one) for one in np.argsort(-np.bincount(of), kind="stable")]


def end_of(points: Array, along: Array, deep: float) -> Array:
    """The corners of a bone within so much of its end the way `along` points."""
    at = points @ along
    out: Array = points[at > at.max() - deep]
    return out


def long_way(points: Array, toward: Array) -> Array:
    """The way a bone runs, toward a place."""
    way = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
    out: Array = way * np.sign(way @ (toward - points.mean(axis=0)))
    return out


def head_at(upper: Array, along: Array, deep: float) -> Array:
    out: Array = shapes.fit_sphere(end_of(upper, -along, deep))["centre"]
    return out


def elbow_at(upper: Array, along: Array, deep: float) -> tuple[Array, Array]:
    """The middle and the axis of the far end of the upper bone."""
    points = end_of(upper, along, deep)
    one = shapes.fit_cylinder(points, np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0])
    # Out to the side of the animal's right is against the scan's own first axis.
    return one["centre"], one["axis"] * (-1.0 if one["axis"][0] > 0.0 else 1.0)


def fitted(meshes: Mapping[str, Mesh]) -> tuple[Scanned, dict[str, Any]]:
    """The joints of the scanned front leg, and how far they can be trusted."""
    upper, fore_arm, wrist_bones = (meshes[name].points for name in ("RHumerus", "RForearm", "RCarpals"))
    along, down = long_way(upper, fore_arm.mean(axis=0)), long_way(fore_arm, wrist_bones.mean(axis=0))
    shoulder, (elbow, axis) = head_at(upper, along, HEAD), elbow_at(upper, along, ELBOW)
    wrist = 0.5 * (end_of(fore_arm, down, WRIST).mean(axis=0) + wrist_bones.mean(axis=0))
    torso = meshes["Torso"]
    faces = cornered(torso)
    # The hollow the head sits in, on whichever bone is nearest to it.
    normals = np.zeros_like(torso.points)
    across = np.cross(torso.points[faces[:, 1]] - torso.points[faces[:, 0]], torso.points[faces[:, 2]] - torso.points[faces[:, 0]])
    for n in range(3):
        np.add.at(normals, faces[:, n], across)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    socket = shapes.fit_socket(torso.points, normals, end_of(upper, -along, HEAD).mean(axis=0), 8.0, 0.3)
    one = Scanned(meshes, shoulder, elbow, axis, wrist)
    tried = [elbow_at(upper, along, deep) for deep in ELBOWS]
    return one, {
        "shoulder": shoulder.tolist(),
        "elbow": elbow.tolist(),
        "axis": axis.tolist(),
        "wrist": wrist.tolist(),
        "upper": one.upper,
        "lower": one.lower,
        "share": one.upper / (one.upper + one.lower),
        "socket": float(np.linalg.norm(socket["centre"] - shoulder)),
        "square": float(np.degrees(np.arccos(abs(axis @ (elbow - shoulder)) / one.upper))),
        "moved": {
            "shoulder": max(float(np.linalg.norm(head_at(upper, along, deep) - shoulder)) for deep in HEADS),
            "elbow": max(float(np.linalg.norm(centre - elbow)) for centre, _ in tried),
            "axis": max(math.degrees(math.acos(min(1.0, abs(float(other @ axis))))) for _, other in tried),
        },
    }


def opened(path: Path) -> dict[str, Mesh]:
    """The bones of the scanned front leg, and the trunk with its shoulder blades."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCAN["sha256"]:
        fail(f"{path.name} is not the scan this study read")
    names = ["RHumerus", "RForearm", "RCarpals", "Torso", *(f"RMC{n}" for n in range(1, 6)), *(f"RFD{digit}{one}" for digit, ones in DIGITS.items() for one in ones)]
    with zipfile.ZipFile(path) as archive:
        return {name: osim.read_mesh(archive.read(f"{BONES}{name}.obj").decode("utf-8", "replace")) for name in names}


def turn_to(way: Array, to: Array) -> Array:
    """The least turn that takes one way to another."""
    axis, share = np.cross(way, to), float(way @ to)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    out: Array = np.eye(3) + skew + skew @ skew / (1.0 + share)
    return out


def flat_hand(meshes: Mapping[str, Mesh], wrist: Array, named: tuple[str, str, str] = HAND, digits: Mapping[str, tuple[str, ...]] = DIGITS) -> tuple[Array, NDArray[np.int64], float]:
    """The hand laid flat and pointing ahead, from the wrist, ahead, up and to the right, with its fingers straightened as they lie on it, and how long it is to the base of its fingers.

    The scan's fingers are curled. Each is turned as one piece about the end of its own hand bone until it runs on from it.
    A foot is laid the same way by the names of its own bones: `named` is what the wrist's, the hand's and the fingers' are called.
    """
    block, long, short = named
    palm = {n: meshes[f"{long}{n}"].points for n in range(1, len(digits) + 1)}
    ends = {n: end_of(points, long_way(points, points.mean(axis=0) + points.mean(axis=0) - wrist), 1.0).mean(axis=0) for n, points in palm.items()}
    ahead = ends[int(MIDDLE)] - wrist
    ahead /= np.linalg.norm(ahead)
    # Across the hand from its first finger to its last, which on a right hand laid down is from its left to its right.
    across = ends[len(digits)] - ends[1]
    across -= ahead * (across @ ahead)
    across /= np.linalg.norm(across)
    turn = np.stack([ahead, np.cross(across, ahead), across])
    points, faces, count = [], [], 0

    def put(mesh: Mesh, at: Array) -> None:
        nonlocal count
        points.append(at)
        faces.append(cornered(mesh) + count)
        count += len(at)

    put(meshes[block], (meshes[block].points - wrist) @ turn.T)
    for n, (digit, ones) in enumerate(digits.items(), 1):
        put(meshes[f"{long}{n}"], (palm[n] - wrist) @ turn.T)
        finger = [(meshes[f"{short}{digit}{one}"].points - ends[n]) @ turn.T for one in ones]
        tip = finger[-1].mean(axis=0)
        level = turn @ (ends[n] - wrist) * [1.0, 0.0, 1.0]
        by = turn_to(tip / np.linalg.norm(tip), level / np.linalg.norm(level))
        for one, at in zip(ones, finger, strict=True):
            put(meshes[f"{short}{digit}{one}"], at @ by.T + turn @ (ends[n] - wrist))
    return np.concatenate(points), np.concatenate(faces), float(np.linalg.norm(ends[int(MIDDLE)] - wrist))


def framed(near: Array, far: Array, hinge: Array) -> Array:
    """The place and the axes of a bone: from its near joint, along it, square to it in the plane it folds in, and the hinge made square to it."""
    along = (far - near) / np.linalg.norm(far - near)
    across = hinge - along * (hinge @ along)
    across /= np.linalg.norm(across)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.stack([along, np.cross(across, along), across], axis=1), near
    return out


def shown(step: Limb, arm: Scanned, swivels: Mapping[str, Array], travel: float) -> dict[str, Any]:
    """The scanned bones at every moment of one living step: where its angles have them, and where each rule has the elbow with the wrist where it was.

    Each bone is told from its own near joint, and the trunk from the shoulder. Everything is ahead, up and to the right, in millimetres, with the ground at nought.
    """
    hand, hand_faces, palm = flat_hand(arm.meshes, arm.wrist)
    out: dict[str, Any] = {"bone.Hand.all.points": hand, "bone.Hand.all.faces": hand_faces}
    torso = arm.meshes["Torso"]
    faces = cornered(torso)
    kept = [one for one in pieces(torso.points, faces)[:12] if GIRDLE[0] < torso.points[one].mean(axis=0)[2] < GIRDLE[1] and PIECES[0] < len(one) < PIECES[1]]
    if len(kept) != 4:
        fail(f"{len(kept)} pieces of the trunk were taken for the two shoulder blades and the two coracoids")
    new = np.full(len(torso.points), -1)
    chosen = np.sort(np.concatenate(kept))
    new[chosen] = np.arange(len(chosen))
    out["bone.Body.all.points"], out["bone.Body.all.faces"] = torso.points[chosen] - arm.shoulder, new[faces[(new[faces] >= 0).all(axis=1)]]
    out["skin.Body.all.points"], out["skin.Body.all.faces"] = torso.points - arm.shoulder, faces
    for body, name, near, far_end in (("Humerus", "RHumerus", arm.shoulder, arm.elbow), ("Forearm", "RForearm", arm.elbow, arm.wrist)):
        was = framed(near, far_end, arm.axis)
        out[f"bone.{body}.all.points"], out[f"bone.{body}.all.faces"] = (arm.meshes[name].points - near) @ was[:3, :3], cornered(arm.meshes[name])
    out["bodies"] = np.array(BODIES)
    count = len(step.far)
    long = arm.upper + arm.lower
    # Out, back and down to ahead, up and to the right; the shoulder as high as leaves the wrist its own height over the ground at its lowest.
    far = step.far @ fore.TURNED.T * long
    rest = float(-hand[:, 1].min())
    shoulder = np.stack([travel * long * step.moments / (POINTS - 1.0), np.full(count, rest - far[:, 1].min()), np.zeros(count)], axis=1)
    out["times"], out["ground"] = step.moments / (POINTS - 1.0), np.tile(np.eye(4), (count, 1, 1))
    places = {"recorded": step.middle, **{how: fore.folded(step.far, step.upper, step.lower, by) for how, by in swivels.items()}}
    for how, elbows in places.items():
        world, joints = np.tile(np.eye(4), (count, len(BODIES), 1, 1)), np.zeros((count, 4, 3))
        for k in range(count):
            elbow, wrist = shoulder[k] + elbows[k] @ fore.TURNED.T * long, shoulder[k] + far[k]
            # With the elbow behind, this points out to the animal's right as the scan's own axis does, and it goes round with the elbow.
            hinge = np.cross(elbow - shoulder[k], wrist - elbow)
            # Raised, the hand tips down until its longest finger is on the ground.
            drop = min(1.0, max(0.0, (wrist[1] - rest) / float(hand[:, 0].max())))
            pitch = np.eye(4)
            pitch[:3, :3], pitch[:3, 3] = [[math.sqrt(1.0 - drop**2), drop, 0.0], [-drop, math.sqrt(1.0 - drop**2), 0.0], [0.0, 0.0, 1.0]], wrist
            girdle = np.eye(4)
            girdle[:3, :3], girdle[:3, 3] = LAID, shoulder[k]
            world[k] = [girdle, framed(shoulder[k], elbow, hinge), framed(elbow, wrist, hinge), pitch]
            joints[k] = [shoulder[k], elbow, wrist, wrist + pitch[:3, 0] * palm]
        out[f"{how}.world"], out[f"{how}.joints"] = world, joints
    return {**out, "down": np.ones(count, dtype=bool), "lost": np.zeros((2, count), dtype=bool)}


def pictured(limbs: Sequence[Limb], animal: str) -> Limb:
    """Which step of an animal is drawn: of those with every moment known, the middle one by how far off its elbow is put straight behind."""
    rows = [(float(np.median(np.linalg.norm(fore.folded(one.far, one.upper, one.lower, 0.0) - one.middle, axis=1))), one.name, one) for one in limbs if one.animal == animal and len(one.moments) == POINTS]
    if not rows:
        fail(f"no step of {animal} has every moment")
    return sorted(rows, key=lambda one: one[:2])[(len(rows) - 1) // 2][2]


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--angles", type=Path, required=True, help=SOURCES["angles"]["file"])
    parser.add_argument("--sizes", type=Path, required=True, help=SOURCES["sizes"]["file"])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--scan", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where one step is written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    angles, sizes = published.checked(args.angles, SOURCES["angles"]), published.checked(args.sizes, SOURCES["sizes"])
    arm, about = fitted(opened(args.scan))
    steps = published.steps_of(angles, sizes, FRONT)
    weights = {str(row[2]): float(row[3]) for row in sizes[SIZES[FRONT]].values() if isinstance(row.get(3), float)}
    limbs = fronts(steps, weights, about["share"])
    elbow = ruled(limbs, fore.BACK)
    recorded, _, _ = gator.opened(args.steps)
    legs = hinds(recorded)
    knee = ruled(legs, fore.AHEAD)
    one = pictured(limbs, DRAWN)
    step = next(row for row in steps if row.name == one.name)
    animals = by_animal(limbs)
    swivels = {SIDE: np.full(POINTS, 90.0), RULE: fore.nearest(one.far, one.upper, one.lower, *ranges(turned(animals, fore.BACK), one.animal))}
    film = shown(one, arm, swivels, step.speed * step.lasts / step.long)
    off = {how: float(np.median(np.linalg.norm(film[f"{how}.joints"][:, 1] - film["recorded.joints"][:, 1], axis=1)) / arm.upper) for how in swivels}
    shares = {f"{share:.1f}": ruled(fronts(steps, weights, share), fore.BACK) for share in (0.5, 0.6)}
    result: dict[str, Any] = {
        "animals": {name: {"steps": len(rows)} for name, rows in animals.items()},
        "weights": {name: float(np.median([row.weight for row in rows])) for name, rows in [*by_animal(legs).items(), *animals.items()]},
        "elbow": elbow,
        "knee": knee,
        "shares": {share: {how: one[how]["middle"] for how in WAYS} for share, one in shares.items()},
        "seen": seen_off(published.steps_of(angles, sizes, HIND), recorded),
        "kin": guessed(limbs),
        "base": based(limbs),
        "scan": about,
        "drawn": {"step": one.name, "moments": POINTS, **off},
    }
    table = {"about": ABOUT, "version": VERSION, "source": {**SOURCES, "alligator": gator.SOURCE, "scan": SCAN}, **tidy(result, WRITTEN)}
    line = (
        f"bones fore: told only where the wrist is, {len(animals)} alligators' elbows are {elbow[RULE]['middle']:.2f} of an upper arm off by the leg rule, {elbow[STRAIGHT]['middle']:.2f} put straight behind, {elbow[SIDE]['middle']:.2f} straight out and {elbow[NONE]['middle']:.2f} by none"
        f"; knees are {knee[RULE]['middle']:.2f} of a thigh off by the rule and {knee[NONE]['middle']:.2f} by none"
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
    np.savez_compressed(args.film, **film)
    print(line)


if __name__ == "__main__":
    main()
