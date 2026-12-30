"""Stand the crocodile base on four legs, and ask how far its shoulders must move for its hands to stay where they are put.

    build/env/.venv/bin/python -I tools/bones_four.py --angles "Tables A3-12_limb joint angles.xlsx" \\
        --sizes "Tables A1-2_body size speed and stride parameters.xlsx" --steps osim_analysis.zip --scan Alligator.zip

`tools/bones_fore.py` gave the base a front leg whose shoulder stands still
in the trunk. A living alligator's does not. Here every published step of a
front leg is asked how much of the body's way over the hand its shoulder and
elbow make. What is left is the shoulder's own way, and X-ray films by others
say what that was in other alligators.

Then a scanned alligator is walked on four legs, the front ones and the back
ones each told by what living alligators' did, with the shoulders sliding and
with them still.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_fore as arms
import bones_gator as gator
import bones_tipped as published
import numpy as np
from bones import fore, four, osim
from bones.few import eased
from bones.four import Gait
from bones.simm import Array, Mesh
from bones.table import differing, dump, named, tidy
from bones_fore import Limb, Scanned, by_animal, cornered, end_of, framed, long_way
from bones_tipped import FRONT, HIND, POINTS, SIZES, SOURCES, Step
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v37"
OUT = ROOT / "docs" / "bones" / "v37" / "four.json"
FILM = ROOT / "build" / "bones" / "v37" / "walk.npz"
SLIDING, STILL = "sliding", "still"
AGREES, WRITTEN = 6e-3, 4
# What X-ray films of other alligators gave: the shares of the stride made by the shoulder and the elbow, and by what carries the shoulder: the backbone's turning, the breastbone's, and the coracoid's sliding on it.
XRAY: dict[str, Any] = {"doi": "10.1242/jeb.186791", "shoulder": 0.401, "elbow": 0.311, "backbone": 0.062, "breastbone": 0.111, "coracoid": 0.101}
# Supposed: a front foot comes down half a stride after the back one of its side, and how high a foot is lifted, in lengths of its limb. The deposit's `limb_phase`, seen only after the walk was made, is 0.45 to 0.50 for the middle step of each of seven animals.
AFTER, LIFT = 0.5, 0.12
MOMENTS = 48
# The base of the scanned back leg's joints, and how much of each bone's end they are fitted to, in millimetres, as Alligator V7 has them.
HIP, KNEE = 7.0, 8.0
FOOT = ("RTarsals", "RMT", "RHD")
TOES = {"I": ("a", "b"), "II": ("a", "b", "c"), "III": ("a", "b", "c", "d"), "IV": ("a", "b", "c")}
# The scan's tail is told in metres and elsewhere. This puts it by the trunk, about where it was, as docs/alligator/README.md says.
TAIL, TAIL_TO = 1000.0, (0.0, 500.0, 2273.0)
# The part of its time down for which a back foot's toes stay where they were put: the last of it is spent peeling off.
PLANTED = 0.8
# A bone of more corners than this is drawn by the middle of those in each cell of so many millimetres.
MANY, GRAIN = 12000, 1.2
# A hand is taken to be planted from the first of the twenty-one moments to the last but one, since by the last the wrist is on its way ahead again. The others are tried to see what the choice does.
HELD = (0, 19)
WINDOWS = (HELD, (0, 20), (0, 18), (1, 19), (2, 18), (2, 16))
MIDDLE_THIRD = slice(POINTS // 3, 2 * POINTS // 3 + 1)
BONES = ("blade", "RHumerus", "RForearm", "hand", "RFemur", "RTibFib", "foot", "toes")

ABOUT = {
    "units": "lengths of the limb from the shoulder to the wrist, or from the hip to the ankle, unless a key says otherwise; shares; degrees; millimetres of the scan where named",
    "share": "what share of the body's way over a planted hand the shoulder and the elbow make over the first nineteen twentieths of the time down: the middle of each animal's steps, and the middle one of the seven animals. going: how far the body goes in that time. slide: what is left, which the shoulder itself must go. windows: the middle animal's share over that and five other parts of the time down, by their first and last twentieth. spans: the least and the most each animal's share is over the six",
    "xray": "the same share by X-ray films of other alligators, as the abstract of the paper named gives it for the shoulder and the elbow, and what it gives for the backbone, the breastbone and the coracoid together, which carry the shoulder. Its stride is measured to a point near the wrist",
    "stride": "how far an animal goes in a whole stride, by its front leg's length and by its back leg's, and the share of the stride each foot is down: the middle of each animal's steps, and the middle one of the animals. The front and the back were not measured in the same steps",
    "foot": "the back foot, from the recorded steps: the hip's height over the base of the toes, how far ahead of the hip that base is halfway through the time down, were the hip to go at an even pace, and how far out; at twenty-one even moments of the time down, how far the foot is tipped up, nought being as it is in the middle third, and how far its toes point out; and how far the hip strays from an even pace",
    "ranges": "the hip's extension, abduction and rotation in the recorded steps, as tools/bones/fore.py tells them",
    "walk": "the scanned alligator's walk. stride: in millimetres, by its front leg, by its back leg, and the one it takes, halfway between. slide: how far the shoulder goes in the trunk, in the stride it takes and in each of the other two. slips: how far a planted hand goes over the ground with the shoulder still. share: what share of the body's way over a planted hand the limb's joints make in it. turns: the most any bone turns from one moment to the next, forty-eight to the stride. under: how far any part of a hand or a foot is under the ground at the worst. belly: how high the lowest of the trunk is. longest: the most of each limb's length that is used from its near joint to its far one. raised: how far the front of the trunk is raised from how the scan lies",
    "supposed": "that a front foot comes down half a stride after the back one of its side; how a foot goes through the air and how high; that the hands point ahead; that the body goes at an even pace; that the back and the tail stay straight; that all of the shoulder's own way is made by the shoulder blade",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones four: {message}")


def middle(rows: Sequence[Any]) -> Any:
    """The middle one of several, number by number, leaving out what is not known."""
    return np.nanmedian(np.array(rows, dtype=float), axis=0)


def gone(step: Step, limb: Limb, over: tuple[int, int] = HELD) -> tuple[float, float]:
    """How far the body goes over a part of the time down, as much of it as the wrist is known for, in lengths of the limb, and what share of it the limb's joints make."""
    within = (limb.moments >= over[0]) & (limb.moments <= over[1])
    first, last = int(limb.moments[within][0]), int(limb.moments[within][-1])
    going = step.speed * step.lasts / step.long * (last - first) / (POINTS - 1.0)
    return going, four.done(limb.far[within, 1], going)


def shared(steps: Sequence[Step], limbs: Sequence[Limb]) -> dict[str, Any]:
    """How much of the body's way over the hand each animal's shoulder and elbow make."""
    of = {step.name: step for step in steps}
    every = {over: {name: middle([gone(of[one.name], one, over) for one in rows]).tolist() for name, rows in by_animal(limbs).items()} for over in WINDOWS}
    animals = every[HELD]
    going, share = middle(list(animals.values()))
    return {
        "middle": float(share), "going": float(going), "slide": float(middle([one * (1.0 - by) for one, by in animals.values()])), "animals": {name: by for name, (_, by) in animals.items()},
        "windows": {f"{first}-{last}": float(middle(list(rows.values()))[1]) for (first, last), rows in every.items()},
        "spans": {name: [min(rows[name][1] for rows in every.values()), max(rows[name][1] for rows in every.values())] for name in animals},
    }


def strides(sizes: Mapping[str, Any]) -> dict[str, Any]:
    """The stride and the share of it a foot is down, by each leg."""
    out: dict[str, Any] = {}
    for leg in (FRONT, HIND):
        rows: dict[str, list[tuple[float, float]]] = {}
        for row in sizes[SIZES[leg]].values():
            speed, against, share, stride = (row.get(at) for at in (5, 6, 8, 9))
            if all(isinstance(one, float) for one in (speed, against, stride)):
                # The table gives speed against the root of gravity times the leg's length, and the stride in lengths of the animal.
                long = speed**2 / (published.GRAVITY * against**2)
                rows.setdefault(str(row[1]), []).append((stride * row[4] / long, share if isinstance(share, float) else math.nan))
        animals = {name: middle(one).tolist() for name, one in rows.items()}
        stride, down = middle(list(animals.values()))
        out[leg] = {"stride": float(stride), "down": float(down), "animals": animals}
    return out


def footed(steps: Sequence[gator.Step]) -> dict[str, Any]:
    """Where the living alligators' back feet were from their hips, and how they were tipped and swivelled."""
    rows: dict[str, list[Array]] = {}
    for step in steps:
        joints = step.joints @ step.ground[0, :3, :3]
        long = float(np.linalg.norm(joints[0, 1] - joints[0, 0]) + np.linalg.norm(joints[0, 2] - joints[0, 1]))
        hip, ankle, toes = (joints[:, one] / long for one in (0, 2, 3))
        along = (toes - ankle) / np.linalg.norm(toes - ankle, axis=1)[:, None]
        share = np.linspace(0.0, 1.0, len(joints))
        tip, swivel = (np.interp(np.linspace(0.0, 1.0, POINTS), share, one) for one in (np.degrees(np.arcsin(-along[:, 1])), np.degrees(np.unwrap(np.arctan2(along[:, 2], along[:, 0])))))
        going = hip[-1, 0] - hip[0, 0]
        on = share <= PLANTED
        place = [
            float(np.median(hip[:, 1] - toes[:, 1].min())), float(np.mean(((toes - hip)[:, 0] + going * (share - 0.5))[on])), float(np.median((toes - hip)[:, 2])),
            float(np.ptp(hip[:, 0] - going * share)),
        ]
        rows.setdefault(step.animal, []).append(np.concatenate([place, tip - np.median(tip[MIDDLE_THIRD]), swivel]))
    got = middle([middle(one) for one in rows.values()])
    return {"high": float(got[0]), "ahead": float(got[1]), "out": float(got[2]), "strays": float(got[3]), "tip": got[4 : 4 + POINTS].tolist(), "swivel": got[4 + POINTS :].tolist()}


# The scanned animal.


def hind_leg(meshes: Mapping[str, Mesh]) -> Scanned:
    """The joints of the scanned back leg, fitted as the front one's are."""
    thigh, shank, ankle_bones = (meshes[name].points for name in ("RFemur", "RTibFib", "RTarsals"))
    along, down = long_way(thigh, shank.mean(axis=0)), long_way(shank, ankle_bones.mean(axis=0))
    knee, axis = arms.elbow_at(thigh, along, KNEE)
    # Out to the right is against the scan's first axis only for a leg that hangs. This one lies out to the side, so its knee's axis is told by which way the shank folds.
    hip, ankle = arms.head_at(thigh, along, HIP), 0.5 * (end_of(shank, down, arms.WRIST).mean(axis=0) + ankle_bones.mean(axis=0))
    axis = axis * (1.0 if axis @ np.cross(knee - hip, ankle - knee) > 0.0 else -1.0)
    return Scanned(meshes, hip, knee, axis, ankle)


def opened(path: Path) -> dict[str, Mesh]:
    """The scanned bones of `tools/bones_fore.py` with the back leg's, the neck's and the skull's."""
    names = ["RFemur", "RTibFib", "RTarsals", *(f"RMT{n}" for n in range(1, 5)), *(f"RHD{digit}{one}" for digit, ones in TOES.items() for one in ones), "Neck", "Skull-left", "Skull-right"]
    # The front leg's reader refuses a scan that is not the one.
    out = arms.opened(path)
    with zipfile.ZipFile(path) as archive:
        return out | {name: osim.read_mesh(archive.read(f"{arms.BONES}{name}.obj").decode("utf-8", "replace")) for name in (*names, "WholeTail")}


def coarser(points: Array, faces: NDArray[np.int64]) -> tuple[Array, NDArray[np.int64]]:
    """A bone of many corners by fewer: one for each cell that has any, in their middle."""
    if len(points) <= MANY:
        return points, faces
    _, of = np.unique(np.floor(points / GRAIN).astype(np.int64), axis=0, return_inverse=True)
    of = of.reshape(-1)
    count = np.bincount(of).astype(float)
    new = np.stack([np.bincount(of, weights=points[:, way]) / count for way in range(3)], axis=1)
    left = of[faces]
    left = left[(left[:, 0] != left[:, 1]) & (left[:, 1] != left[:, 2]) & (left[:, 2] != left[:, 0])]
    return new, left


def shapes_of(meshes: Mapping[str, Mesh], front: Scanned, back: Scanned) -> tuple[dict[str, tuple[Array, NDArray[np.int64]]], float, float]:
    """Every bone drawn, each from the joint it hangs by, and how high over the ground the wrist and the base of the toes are with the hand and the foot flat."""
    torso = meshes["Torso"].points
    faces = cornered(meshes["Torso"])
    girdle = [one for one in arms.pieces(torso, faces)[:12] if arms.GIRDLE[0] < torso[one].mean(axis=0)[2] < arms.GIRDLE[1] and arms.PIECES[0] < len(one) < arms.PIECES[1] and torso[one].mean(axis=0)[0] < 0.0]
    if len(girdle) != 2:
        fail(f"{len(girdle)} pieces of the trunk were taken for the right shoulder blade and its coracoid")
    both = [one for one in arms.pieces(torso, faces)[:12] if arms.GIRDLE[0] < torso[one].mean(axis=0)[2] < arms.GIRDLE[1] and arms.PIECES[0] < len(one) < arms.PIECES[1]]

    def part(of: Sequence[NDArray[np.int64]], other: bool = False) -> tuple[Array, NDArray[np.int64]]:
        """Those pieces of the trunk alone, or all but them."""
        within = np.zeros(len(torso), dtype=bool)
        within[np.concatenate(list(of))] = True
        within ^= other
        new = np.cumsum(within) - 1
        return torso[within], new[faces[within[faces].all(axis=1)]]

    out: dict[str, tuple[Array, NDArray[np.int64]]] = {}
    skulls = [(meshes[name].points, cornered(meshes[name])) for name in ("Neck", "Skull-left", "Skull-right")]
    tail = (meshes["WholeTail"].points * TAIL + TAIL_TO, cornered(meshes["WholeTail"]))
    blade = part(girdle)
    out["blade"] = ((blade[0] - front.shoulder) @ arms.LAID.T, blade[1])
    for name, (points, corners) in (("trunk", part(both, True)), ("neck", skulls[0]), ("skull.left", skulls[1]), ("skull.right", skulls[2]), ("tail", tail)):
        out[name] = ((points - back.shoulder) @ arms.LAID.T + [0.0, 0.0, across(back)], corners)
    for limb, (upper, lower) in ((front, ("RHumerus", "RForearm")), (back, ("RFemur", "RTibFib"))):
        for name, near, far in ((upper, limb.shoulder, limb.elbow), (lower, limb.elbow, limb.wrist)):
            was = framed(near, far, limb.axis)
            out[name] = ((meshes[name].points - near) @ was[:3, :3], cornered(meshes[name]))
    hand, hand_faces, _ = arms.flat_hand(meshes, front.wrist)
    foot, foot_faces, long = arms.flat_hand(meshes, back.wrist, FOOT, TOES)
    out["hand"], (out["foot"], out["toes"]) = (hand, hand_faces), bent(meshes, foot, foot_faces, long)
    return {name: coarser(*one) for name, one in out.items()}, float(-hand[:, 1].min()), float(-foot[:, 1].min())


def bent(meshes: Mapping[str, Mesh], foot: Array, faces: NDArray[np.int64], long: float) -> tuple[tuple[Array, NDArray[np.int64]], tuple[Array, NDArray[np.int64]]]:
    """A foot laid flat in two pieces that bend where the toes begin: the foot from its ankle, and the toes from the base of the middle one."""
    toes = np.concatenate([np.zeros(len(meshes[FOOT[0]].points), dtype=bool)] + [
        np.concatenate([np.zeros(len(meshes[f"{FOOT[1]}{n}"].points), dtype=bool), np.ones(sum(len(meshes[f"{FOOT[2]}{digit}{one}"].points) for one in ones), dtype=bool)])
        for n, (digit, ones) in enumerate(TOES.items(), 1)
    ])
    out = []
    for within, base in ((~toes, 0.0), (toes, long)):
        new = np.cumsum(within) - 1
        out.append((foot[within] - [base, 0.0, 0.0], new[faces[within[faces].all(axis=1)]]))
    return out[0], out[1]


def across(limb: Scanned) -> float:
    """How far to the right of the scan's middle a near joint is."""
    return float((arms.LAID @ limb.shoulder)[2])


def sole(meshes: Mapping[str, Mesh], ankle: Array) -> float:
    """How long the foot is from the ankle to the base of its middle toe."""
    return arms.flat_hand(meshes, ankle, FOOT, TOES)[2]


# The walk.


def placed(turn: Array, at: Array) -> Array:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = turn, at
    return out


def pitched(sine: float, swivel: float = 0.0) -> Array:
    """A hand or a foot tipped, its heel up, by the sine of the angle, and then pointing so many degrees out to the right."""
    cosine = math.sqrt(max(0.0, 1.0 - sine**2))
    c, s = math.cos(math.radians(swivel)), math.sin(math.radians(swivel))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def limbed(near: Array, far: Array, limb: Scanned, low: Array, high: Array, way: float) -> tuple[Array, Array, Array]:
    """The two bones of a limb between its ends, by the rule, and where its middle joint is."""
    long = limb.upper + limb.lower
    # Ahead, up and to the right to out, back and down, in lengths of the limb.
    told = (far - near)[None] @ fore.TURNED / long
    by = fore.nearest(told, limb.upper / long, limb.lower / long, low, high, way)
    joint = near + fore.folded(told, limb.upper / long, limb.lower / long, by, way)[0] @ fore.TURNED.T * long
    hinge = np.cross(joint - near, far - joint)
    return framed(near, joint, hinge), framed(joint, far, hinge), joint


def walked(front: Scanned, back: Scanned, gait: Gait, base: Mapping[str, Any], foot: Mapping[str, Any], ranges: tuple[Array, Array], flat: tuple[float, float], sole_long: float, reach: float, sliding: bool) -> dict[str, Array]:
    """One stride of the scanned animal: the trunk's place, and every right and left bone's, at even moments.

    A left leg is a right one in a mirror half a stride later. `flat` is how high the wrist and the base of the toes are over the ground.
    """
    long, leg = front.upper + front.lower, back.upper + back.lower
    # A foot tipped the other way would have its heel in the ground.
    path, tip, swivel = np.array(base["path"]) @ fore.TURNED.T * long, np.maximum(np.array(foot["tip"]), 0.0), np.array(foot["swivel"])
    slide = four.slides(-path[:, 0], gait.stride * gait.front)
    high = flat[0] - float(path[:, 1].min())
    hip_high = flat[1] + foot["high"] * leg
    # The shoulder's middle place in the scan, from the hip's, with the trunk turned so that both are as high as they should be.
    between = arms.LAID @ (front.shoulder - back.shoulder)
    want = math.asin((high - hip_high) / math.hypot(between[0], between[1]))
    raised = want - math.atan2(between[1], between[0])
    ahead = math.cos(want) * math.hypot(between[0], between[1])
    c, s = math.cos(raised), math.sin(raised)
    trunk_turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out: dict[str, Any] = {"trunk": np.zeros((MOMENTS, 4, 4)), "joints": np.zeros((2, MOMENTS, 6, 3)), "down": np.zeros((2, MOMENTS, 2), dtype=bool), "slide": np.zeros((2, MOMENTS)), "raised": np.array(math.degrees(raised))}
    out |= {f"{side}.{name}": np.zeros((MOMENTS, 4, 4)) for side in ("right", "left") for name in BONES}
    low, top = np.array(base["low"]), np.array(base["high"])
    for k in range(MOMENTS):
        at = k / MOMENTS
        out["trunk"][k] = placed(trunk_turn, np.array([gait.stride * at, hip_high, 0.0]))
        for s, side in enumerate(("right", "left")):
            # The front leg: where the wrist is from the shoulder's middle place in the body, and the shoulder's own way.
            down, share, came = four.through(at, gait.starts(True, bool(s)), gait.front)
            rest = np.array([gait.stride * at + ahead, high, across(front)])
            still = path[0] if down else four.flown(path[-1], path[0], share, LIFT * long)
            if down:
                still, moved = four.along(path, share), float(four.along(slide, share))
                # A planted hand stays where it was when it came down.
                wrist = rest + [slide[0] + gait.stride * (came - at), 0.0, 0.0] + [path[0][0], still[1], still[2]]
            else:
                moved = float(four.flown(np.array([slide[-1], 0.0]), np.array([slide[0], 0.0]), share, 0.0)[0])
                lifted = np.array([slide[-1] + path[-1][0], path[-1][1], path[-1][2]])
                wrist = rest + four.flown(lifted + [gait.stride * (came + gait.front - at), 0.0, 0.0], np.array([slide[0] + path[0][0], path[0][1], path[0][2]]) + [gait.stride * (came + 1.0 - at), 0.0, 0.0], share, LIFT * long)
            if not sliding:
                moved, wrist = 0.0, rest + still
            shoulder = rest + [moved, 0.0, 0.0]
            upper, lower, elbow = limbed(shoulder, wrist, front, low, top, fore.BACK)
            hand = placed(pitched(min(1.0, max(0.0, (wrist[1] - flat[0]) / reach))), wrist)
            # The back leg: the base of the toes stays where it was put, and the ankle goes over it.
            down_b, share_b, came_b = four.through(at, gait.starts(False, bool(s)), gait.back)
            hip = np.array([gait.stride * at, hip_high, across(back)])
            print_ = np.array([gait.stride * (came_b + 0.5 * gait.back) + foot["ahead"] * leg, flat[1], across(back) + foot["out"] * leg])
            toes = print_ if down_b else four.flown(print_, print_ + [gait.stride, 0.0, 0.0], share_b, LIFT * leg)
            turn, out_by = (float(four.along(one, share_b)) if down_b else float(one[-1] + (one[0] - one[-1]) * eased(share_b)) for one in (tip, swivel))
            tipped_foot = pitched(math.sin(math.radians(turn)), out_by)
            ankle = toes - tipped_foot[:, 0] * sole_long
            thigh, shank, knee = limbed(hip, ankle, back, *ranges, fore.AHEAD)
            rows = (placed(trunk_turn, shoulder), upper, lower, hand, thigh, shank, placed(tipped_foot, ankle), placed(pitched(0.0, out_by), toes))
            for name, one in zip(BONES, rows, strict=True):
                out[f"{side}.{name}"][k] = one
            out["joints"][s, k] = [shoulder, elbow, wrist, hip, knee, ankle]
            out["down"][s, k], out["slide"][s, k] = (down, down_b), moved
    # A left leg is worked out as a right one and seen in a mirror.
    mirror = np.diag([1.0, 1.0, -1.0, 1.0])
    for name in BONES:
        out[f"left.{name}"] = mirror @ out[f"left.{name}"] @ mirror
    out["joints"][1, :, :, 2] *= -1.0
    return out


def lowest(walk: Mapping[str, Array], points: Mapping[str, Array], names: Sequence[str]) -> float:
    """How high over the ground the lowest corner of some bones is, over the whole stride. A left leg does what a right one does."""
    held = [(walk[name if name in walk else f"right.{name}"], points[name]) for name in names]
    return min(float((one[:, 1, :3] @ at.T + one[:, 1, 3:]).min()) for one, at in held)


def quickest(walk: Mapping[str, Array]) -> float:
    """The most any bone of a right leg turns from one moment to the next, in degrees."""
    most = 0.0
    for name in BONES:
        turn = walk[f"right.{name}"][:, :3, :3]
        cosine = 0.5 * (np.einsum("kij,kij->k", np.roll(turn, -1, axis=0), turn) - 1.0)
        most = max(most, float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max()))
    return most


def measured_walk(walks: Mapping[str, Mapping[str, Any]], points: Mapping[str, Array], front: Scanned, back: Scanned, back_by: Array, by: tuple[float, float], gait: Gait) -> dict[str, Any]:
    """What the scanned animal's walk comes to."""
    out: dict[str, Any] = {"stride": {"by_front": by[0], "by_back": by[1], "taken": gait.stride}, "raised": float(walks[SLIDING]["raised"])}
    joints = walks[SLIDING]["joints"]
    out["slide"] = float(np.ptp(walks[SLIDING]["slide"][0]))
    # The way back of the wrist from the shoulder is the same whatever the stride, so the shoulder has the rest of it to go.
    out["slide_by"] = {leg: float(np.ptp(four.slides(back_by, one * gait.front))) for leg, one in zip((FRONT, HIND), by, strict=True)}
    out["share"], out["turns"] = four.done(back_by, gait.stride * gait.front), max(quickest(walk) for walk in walks.values())
    out["longest"] = {
        "front": float(np.linalg.norm(joints[:, :, 2] - joints[:, :, 0], axis=2).max() / (front.upper + front.lower)),
        "back": float(np.linalg.norm(joints[:, :, 5] - joints[:, :, 3], axis=2).max() / (back.upper + back.lower)),
    }
    out["under"], out["belly"] = -lowest(walks[SLIDING], points, ("hand", "foot", "toes")), lowest(walks[SLIDING], points, ("trunk",))
    out["slips"] = {}
    for how, walk in walks.items():
        # The right hand comes down once and stays down past the end of the stride, where it is a stride further on.
        down, x = walk["down"][0, :, 0], walk["joints"][0, :, 2, 0]
        first = int(np.flatnonzero(down & ~np.roll(down, 1))[0])
        row = [x[(first + n) % MOMENTS] + gait.stride * ((first + n) // MOMENTS) for n in range(int(down.sum()))]
        out["slips"][how] = float(np.ptp(row))
    return out


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--angles", type=Path, required=True, help=SOURCES["angles"]["file"])
    parser.add_argument("--sizes", type=Path, required=True, help=SOURCES["sizes"]["file"])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--scan", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the walk is written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    angles, sizes = published.checked(args.angles, SOURCES["angles"]), published.checked(args.sizes, SOURCES["sizes"])
    meshes = opened(args.scan)
    (front, about), back = arms.fitted(meshes), hind_leg(meshes)
    steps = published.steps_of(angles, sizes, FRONT)
    weights = {str(row[2]): float(row[3]) for row in sizes[SIZES[FRONT]].values() if isinstance(row.get(3), float)}
    limbs = arms.fronts(steps, weights, about["share"])
    recorded, _, _ = gator.opened(args.steps)
    base, share, stride, foot = arms.based(limbs), shared(steps, limbs), strides(sizes), footed(recorded)
    ranges = arms.ranges(arms.turned(by_animal(arms.hinds(recorded)), fore.AHEAD), "")
    long, leg = front.upper + front.lower, back.upper + back.lower
    by = (stride[FRONT]["stride"] * long, stride[HIND]["stride"] * leg)
    gait = Gait(0.5 * (by[0] + by[1]), stride[HIND]["down"], stride[FRONT]["down"] * HELD[1] / (POINTS - 1.0), AFTER)
    told = {**base, "path": base["path"][HELD[0] : HELD[1] + 1]}
    shapes, wrist_high, toes_high = shapes_of(meshes, front, back)
    walks = {
        how: walked(front, back, gait, told, foot, ranges, (wrist_high, toes_high), sole(meshes, back.wrist), float(shapes["hand"][0][:, 0].max()), how == SLIDING)
        for how in (SLIDING, STILL)
    }
    result: dict[str, Any] = {
        "weights": {name: float(np.median([row.weight for row in rows])) for name, rows in by_animal(limbs).items()},
        "share": share,
        "xray": {"share": XRAY["shoulder"] + XRAY["elbow"], "carried": XRAY["backbone"] + XRAY["breastbone"] + XRAY["coracoid"]},
        "stride": stride,
        "foot": foot,
        "ranges": {"low": ranges[0].tolist(), "high": ranges[1].tolist()},
        "scan": {"front": long, "back": leg, "sole": sole(meshes, back.wrist)},
        "walk": measured_walk(walks, {name: one for name, (one, _) in shapes.items()}, front, back, np.array(told["path"])[:, 1] * long, by, gait),
    }
    table = {"about": ABOUT, "version": VERSION, "source": {**SOURCES, "alligator": gator.SOURCE, "scan": arms.SCAN, "xray": XRAY}, **tidy(result, WRITTEN)}
    walk = result["walk"]
    line = (
        f"bones four: {len(share['animals'])} alligators' shoulders and elbows make {share['middle']:.2f} of the body's way over the hand, where X-ray films of others gave {result['xray']['share']:.2f}"
        f"; on four legs the scanned one's shoulder goes {walk['slide']:.0f} mm in a stride of {walk['stride']['taken']:.0f}, and with it still a planted hand slips {walk['slips'][STILL]:.0f} mm"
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
    held: dict[str, Any] = {f"shape.{name}.{what}": one for name, both in shapes.items() for what, one in zip(("points", "faces"), both, strict=True)}
    held |= {f"{how}.{name}": one for how, walk_ in walks.items() for name, one in walk_.items()}
    np.savez_compressed(args.film, stride=np.array(gait.stride), **held)
    print(line)


if __name__ == "__main__":
    main()
