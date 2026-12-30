"""Give the rule that poses the Tyrannosaurus leg a living bird's hips and feet, and say how far its leg lands from the bird's own.

    python tools/bones_bird.py --bird pcbi.1008843.s006.zip
    python tools/bones_bird.py --bird pcbi.1008843.s006.zip --verify

The first writes the table and the poses for the picture tool, and the
second fails unless the saved table is what is found.

`tools/bones_gator.py` asked the same of eight alligators, on the other line
of archosaurs alive today. Tyrannosaurus is on the birds' line, so a walking
bird is the nearer test. Bishop and others (2021) published a leg of bones
and joints for the elegant crested tinamou, a ground bird of half a
kilogram, with one slow walk and one grounded run played on it.

The question, the description of a leg, the rule and the measures are the
alligator study's, from `tools/bones/recorded.py` and `tools/bones/legs.py`.
At each moment the rule is told where the bird's body was and where the
joint at the base of its toes was. What the foot does about that point is
left to the rule.

The motion is not the raw measurement. The birds were filmed by X-ray, but
no stride was filmed whole: the authors filled the gaps from other strides,
some of the other leg, and placed the pelvis by the heads of the thigh bones
where it was out of sight. A simulation then moved the motion a little until
it and the forces agreed. They print how far: 1 to 4 degrees at the hip, the
knee and the ankle, and 9 to 32 at the toes, which is why the toes are left
out here. So the bird's leg here is called the filmed one and not the
measured one, and its two legs in one gait are not two witnesses.

The rule needs to know how far each joint may turn. The file says, and its
ranges are what the rule is told first, as it is told the Tyrannosaurus
file's. The alligator files say nothing, so there each animal was told what
the others did. That is asked here too, the walk told the least and the most
of the run, which was another bird's, and the run those of the walk. But one
stride of one other bird is little: at some moments its ranges let no pose
reach the foot's place, and those are counted and left out.

The reading of the file is held to where its forces say each foot pressed,
which nothing else here is read from. Only the walk's forces were measured,
on plates. The run was on a treadmill and its forces were worked out, and in
both the authors' simulation presses through the toes. So this shows that the
bones are put where the authors had them and is no witness to the bird.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import sys
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import legs, osim, simm
from bones.legs import Leg
from bones.recorded import (
    LEANS,
    Asked,
    ahead,
    answered,
    chosen,
    each,
    measures,
    median,
    recorded,
)
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v20"
OUT = ROOT / "docs" / "bones" / "v20" / "bird.json"
POSES = ROOT / "build" / "bones" / "v20" / "poses.npz"
SOURCE = {
    "record": "https://doi.org/10.1371/journal.pcbi.1008843.s006",
    "file": "pcbi.1008843.s006.zip",
    "bytes": 9195435,
    "sha256": "063a8c3872a0dea43db9da58a08fb5c456e1317dbd7d7c8172bb6c7e34a94c2d",
}
MODEL = "DDT09_Tinamou_Model.osim"


@dataclass(frozen=True)
class Gait:
    """One recorded motion: its files, the bird it was filmed on, and how far the authors' simulation moved the hip's two swings, left leg and right as the article prints them, in degrees."""

    motion: str
    forces: str
    bird: str
    moved: tuple[float, float]


# The birds and the amounts are the article's own: its text, and its Table 3 for the hip's extension and abduction.
GAITS = {
    "walk": Gait("Tinamou_Walk_Kinematics.mot", "Tinamou_Walk_GRFs.mot", "DDT09", (math.hypot(1.123, 1.156), math.hypot(1.177, 1.237))),
    "run": Gait("Tinamou_GroundedRun_Kinematics.mot", "Tinamou_GroundedRun_GRFs.mot", "DDT04", (math.hypot(0.956, 0.340), math.hypot(0.976, 0.418))),
}
SIDES = {"right": 1, "left": -1}
# The ways ahead, up and to the right in the body's frame, which are the alligator file's too.
BODY_AXES = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
HIP_TURNS = ("hip_extension", "hip_abduction", "hip_rotation")
FOOT_TURNS = ("foot_swivel", "foot_lift", "foot_roll")
# What each joint is called on either leg, in the order `legs.tinamou` has them.
JOINTS = tuple(name.removeprefix("R_") for name in legs.tinamou(1).joints)
# A foot is on the ground while it carries more than this share of the bird's weight.
CARRIES, GRAVITY = 0.05, 9.81
DIGITS = ("II", "III", "IV")

# How many moments of each leg in each gait are asked with the foot on the ground and in the air, and how many poses are picked by no rule at each.
DOWN, UP, PICKS = 24, 12, 8
# How far the middle of one joint's range is moved to see what hangs on it, in degrees, and at how many moments of each leg in each gait.
MOVED, MOVED_AT, MOVES_IN = 20.0, 4, "upright"
# Which moments of the walk's right leg are kept for the picture tool.
FILMED = slice(None, None, 3)
JOBS = 8
AGREES, WRITTEN = 2e-3, 4

ABOUT = {
    "units": "shares of the bird's own thigh from hip to knee, degrees, millimetres and kilograms",
    "told": "what the rule is given at each moment: where the body was and which way it was turned, where the joint at the base of the toes was, and how far each joint may turn",
    "leans": "the pose the rule stays nearest, as in docs/bones/v19/gator.json. upright: as the rule was written for the Tyrannosaurus. hips: the same with the hip's two sideways turns at the middle of their ranges."
    " middle: every joint at the middle of its range. none: poses drawn anywhere in the ranges and moved until the foot is in its place",
    "ground": "moments with the foot carrying weight, with the ranges the file gives its joints. Each leg in each gait counts once, by its middle moment. knee and ankle: how far each lies from the filmed one, in thighs, as the mean of the four."
    " cases: the knee of each. gaits: the knee of each gait's two legs. nearer: at how many of a gait's moments the knee is nearer than the middle one of the poses picked by no rule at that moment."
    " joints: how far each is turned from the filmed one, more than nought toward the greater angle. not_found: poses the solver did not settle on, over all three leans",
    "air": "the same with the foot off the ground",
    "other_bird": "the same as ground with the least and the most of the other gait's motion, which was another bird's, for ranges. Moments whose foot no pose in them reaches are not_found and are left out",
    "moved": "what hangs on the middles: how far the knee lies off with the upright lean as it is, and with one middle at a time moved by moved_deg down and up",
    "adjusted": "how far the authors' own simulation moved the knee about the hip, in thighs, by the hip's extension and abduction in the article's Table 3",
    "outside": "the share of the ground's moments at which the bird turned some joint farther than the ranges go, so that no pose in them is the filmed one",
    "pressed": "how far, along the ground, the centre of the force the file gives for a foot lies from the nearest corner of its toes' bones. It is their simulation's, which let each foot touch the ground at one round pad put under the toes, so it says how the file was read and not where a bird presses",
    "not_measured": "the pelvis where the X-rays did not show it; the toes, which are left out; the birds' balance; more than one stride of either bird; a bird that is not small",
}

T = Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class Case:
    """One leg in one gait: where the body and the foot were at each moment, how the joints were turned, and when the foot carried weight."""

    gait: str
    side: str
    leg: Leg
    model: simm.Model
    times: Array
    body: Array
    ground: Array
    angles: Array
    joints: Array
    down: NDArray[np.bool_]


def lying(model: simm.Model, leg: Leg, foot: str, toe: Array) -> Array:
    """The ways ahead, up and to the right of the foot as it lies flat, as the columns of a turn in its own frame.

    Ahead is along the bone, from the ankle to the base of the toes. To the
    right is the line the ankle turns about, as near as it can be, taken the
    way round that has the foot's upper side face ahead when the leg hangs.
    """
    free = legs.wide(model)
    ankle = simm.placed(free, {}, foot)[leg.bones[2]][:3, 3]
    way = (toe - ankle) / np.linalg.norm(toe - ankle)
    straight, bent = (simm.placed(free, {leg.fold[2]: turn}, leg.bones[1])[foot][:3, :3] for turn in (0.0, leg.bend))
    turned = straight.T @ bent
    line = np.array([turned[2, 1] - turned[1, 2], turned[0, 2] - turned[2, 0], turned[1, 0] - turned[0, 1]])
    right = line - (line @ way) * way
    right = right / np.linalg.norm(right)
    # Hanging straight, the foot points down, and up from it when it lies flat is ahead of the leg.
    hang = legs.hanging(leg, model)
    front = simm.placed(free, {}, leg.bones[0])[foot][:3, :3].T @ hang[:, 0]
    if np.cross(right, way) @ front < 0:
        right = -right
    return np.stack([way, np.cross(right, way), right], axis=1)


def case(read: osim.Read, motion: osim.Motion, forces: osim.Motion, gait: str, side: str) -> Case:
    """One leg of the model with the motion played on it."""
    way = SIDES[side]
    leg = legs.tinamou(way)
    word, own = side.capitalize(), side[0].upper()
    if np.abs(motion.times - forces.times).max() > 1e-5:
        raise SystemExit(f"bones bird: the {gait}'s motion and its forces are not told at the same moments")
    foot = f"{word}_pes"
    toe = simm.placed(read.model, {}, foot)[f"{word}_MTP_joint{osim.AT}"][:3, 3]
    thigh, flat = legs.hanging(leg, read.model), lying(read.model, leg, foot, toe)
    hip = osim.hung(read.model, f"{word}_hip", BODY_AXES, thigh, HIP_TURNS, way)
    model = osim.standing(hip, foot, toe, leg.ground, FOOT_TURNS, flat, way)
    legs.fits(leg, model)
    legs.hangs(leg, model)
    free = legs.wide(read.model)
    worlds = [simm.placed(free, {name: float(motion.column(name)[k]) for name in motion.names}, "ground") for k in range(len(motion.times))]
    joints = np.array([[*(world[name][:3, 3] for name in leg.bones), simm.moved(toe[None], world[foot])[0]] for world in worlds])
    axes = ahead(np.array([world[leg.body][:3, 3] for world in worlds]))
    ground = np.tile(np.eye(4), (len(worlds), 1, 1))
    ground[:, :3, :3], ground[:, :3, 3] = axes, joints[:, 3]
    told = {name: motion.column(name) for name in motion.names}
    told.update(zip(HIP_TURNS, np.array([osim.hip_turns(BODY_AXES.T @ world[leg.body][:3, :3].T @ world[leg.bones[0]][:3, :3] @ thigh, way) for world in worlds]).T, strict=True))
    told.update(zip(FOOT_TURNS, np.array([osim.foot_turns(axes.T @ world[foot][:3, :3] @ flat, way) for world in worlds]).T, strict=True))
    weight = GRAVITY * sum(one.mass for one in read.model.segments.values())
    return Case(gait, side, leg, model, motion.times, np.array([world[leg.body] for world in worlds]), ground, np.stack([told[name] for name in leg.joints], axis=1), joints, forces.column(f"{own}_ground_force_vy") > CARRIES * weight)


def others(cases: Sequence[Case], but: str) -> dict[str, tuple[float, float]]:
    """The least and the most each joint was turned through by the bird of the other gait, both legs together."""
    rows = np.vstack([one.angles for one in cases if one.gait != but])
    return {name: (float(low), float(high)) for name, low, high in zip(JOINTS, rows.min(axis=0), rows.max(axis=0), strict=True)}


def filed(read: osim.Read, cases: Sequence[Case], but: str) -> dict[str, tuple[float, float]]:
    """The ranges the file gives its joints. The hip's are told anew, by the least and the most of all they allow together.

    The heel's lift is what the file's joint at the base of the toes is with
    the toes flat, the other way round. The file knows nothing of how a foot
    swivels and rolls on the ground, so those two stay the other bird's.
    """
    given = {name.removeprefix("R_"): (one.low, one.high) for name, one in read.model.coordinates.items() if name.startswith("R_")}
    leg = legs.tinamou(1)
    thigh = legs.hanging(leg, read.model)
    free = legs.wide(read.model)
    corners = itertools.product(*(np.linspace(*given[name], 7) for name in HIP_TURNS))
    turned = np.array([osim.hip_turns(BODY_AXES.T @ simm.placed(free, {f"R_{name}": float(at) for name, at in zip(HIP_TURNS, corner, strict=True)}, leg.body)[leg.bones[0]][:3, :3] @ thigh) for corner in corners])
    out = {**others(cases, but), **{name: given[name] for name in JOINTS if name in given}, "foot_lift": (-given["MTP_angle"][1], -given["MTP_angle"][0])}
    return {**out, **{name: (float(turned[:, k].min()), float(turned[:, k].max())) for k, name in enumerate(HIP_TURNS)}}


def ranged(one: Case, ranges: T) -> simm.Model:
    return osim.ranged(one.model, dict(zip(one.leg.joints, (ranges[name] for name in JOINTS), strict=True)))


def moments(one: Case) -> dict[str, list[int]]:
    """The moments asked: some of those with the foot on the ground, and some of those with it in the air."""
    out = {}
    for part, wanted, count in (("ground", one.down, DOWN), ("air", ~one.down, UP)):
        at = np.flatnonzero(wanted)
        out[part] = [int(at[k]) for k in chosen(len(at), count)]
    return out


def summed(cases: Sequence[Case], at: Sequence[Sequence[int]], found: Sequence[Mapping[str, Array]]) -> dict[str, Any]:
    """What the rule came to over some moments of each case. Each counts once, by its middle moment, and the number is the mean of the four."""
    answers = iter(found)
    rows: dict[str, list[list[float]]] = {name: [] for name in (*LEANS, "none")}
    stood = []
    nearer: dict[str, dict[str, int]] = {name: dict.fromkeys(GAITS, 0) for name in LEANS}
    counted = dict.fromkeys(GAITS, 0)
    lost, far = 0, dict.fromkeys(LEANS, 0.0)
    for one, asked in zip(cases, at, strict=True):
        here = [(k, next(answers)) for k in asked]
        stood.append(median(np.concatenate([measures(recorded(one, k), one, k) for k in asked]))[2])
        chance = [median(measures(answer["none"], one, k))[0] if len(answer["none"]) else math.nan for k, answer in here]
        counted[one.gait] += len(chance) - int(np.isnan(chance).sum())
        for name, medians in rows.items():
            got = np.concatenate([measures(answer[name], one, k) for k, answer in here])
            if not np.isfinite(got[:, 0]).any():
                raise SystemExit(f"bones bird: no pose of the {one.gait}'s {one.side} leg reaches its foot at any moment asked")
            medians.append(median(got))
            if name != "none":
                lost += int(np.isnan(got[:, 0]).sum())
                nearer[name][one.gait] += int((got[:, 0] < np.array(chance)).sum())
                far[name] = max(far[name], float(np.nanmax(got[:, 0])))
    table = {name: np.array(one) for name, one in rows.items()}
    said: dict[str, Any] = {"moments": len(found), "not_found": lost, "moments_of": counted, "filmed_thigh_from_down_deg": float(np.mean(stood))}
    for name, middles in table.items():
        said[name] = {
            "knee": float(middles[:, 0].mean()),
            "ankle": float(middles[:, 1].mean()),
            "thigh_from_down_deg": float(middles[:, 2].mean()),
            "cases": {f"{case.gait} {case.side}": float(middles[n, 0]) for n, case in enumerate(cases)},
            "gaits": {gait: float(np.mean([middles[n, 0] for n, case in enumerate(cases) if case.gait == gait])) for gait in GAITS},
        }
        if name != "none":
            said[name]["worst_moment_knee"] = far[name]
            said[name]["nearer"] = nearer[name]
            said[name]["joints"] = {joint: float(middles[:, 3 + j].mean()) for j, joint in enumerate(JOINTS)}
    return said


def jobs_for(cases: Sequence[Case], ranges: Mapping[str, T], at: Sequence[Sequence[int]], picks: int) -> list[Asked]:
    """The rule's jobs at some moments of each case, each case with the ranges of its gait."""
    out = []
    for n, (one, asked) in enumerate(zip(cases, at, strict=True)):
        model = ranged(one, ranges[one.gait])
        out += [Asked(one.leg, model, one.body[k], one.ground[k], 1000 * n + k, picks) for k in asked]
    return out


def moves(cases: Sequence[Case], ranges: Mapping[str, T], at_once: int) -> dict[str, Any]:
    """How far the knee goes astray when one middle at a time is moved, at some moments of each case with the foot on the ground."""
    turned = [JOINTS.index(name) for name in (*(name.removeprefix("R_") for name in legs.tinamou(1).fold), *legs.tinamou(1).hip)]
    ways: list[tuple[tuple[int, float], ...]] = [(), *(((joint, by),) for joint in turned for by in (-MOVED, MOVED))]
    jobs, asked = [], []
    for one in cases:
        model, down = ranged(one, ranges[one.gait]), moments(one)["ground"]
        for k in (down[n] for n in chosen(len(down), MOVED_AT)):
            jobs += [Asked(one.leg, model, one.body[k], one.ground[k], leans=(MOVES_IN,), moved=tuple((one.leg.joints[j], by) for j, by in way)) for way in ways]
            asked += [(one, k)] * len(ways)
    knees = np.array([measures(got[MOVES_IN], one, k)[0, 0] for got, (one, k) in zip(each(answered, jobs, at_once), asked, strict=True)]).reshape(-1, len(ways))
    middle = median(knees)
    return {"moved_deg": MOVED, "moments": len(knees), "as_it_is": middle[0], "joints": {JOINTS[ways[n][0][0]]: [middle[n], middle[n + 1]] for n in range(1, len(ways), 2)}}


def pressed(read: osim.Read, motion: osim.Motion, forces: osim.Motion, one: Case, toes: Array) -> dict[str, float]:
    """How far, along the ground, the centre of the force on a foot lies from the nearest corner of its toes' bones: the middle moment's and the farthest, in millimetres."""
    word, own = one.side.capitalize(), one.side[0].upper()
    gaps = []
    for k in moments(one)["ground"]:
        world = simm.placed(legs.wide(read.model), {name: float(motion.column(name)[k]) for name in motion.names}, "ground")
        centre = np.array([forces.column(f"{own}_ground_force_p{axis}")[k] for axis in "xz"])
        gaps.append(1000.0 * float(np.linalg.norm(simm.moved(toes, world[f"{word}_digits"])[:, [0, 2]] - centre, axis=1).min()))
    return {"middle_mm": float(np.median(gaps)), "farthest_mm": max(gaps)}


@dataclass(frozen=True)
class Deposit:
    """What is read of the file: the model, the motions and the forces of each gait, and the bones' shapes by their files' names."""

    read: osim.Read
    motions: Mapping[str, tuple[osim.Motion, osim.Motion]]
    shapes: Mapping[str, simm.Mesh]


def study(deposit: Deposit, at_once: int = 1) -> tuple[dict[str, Any], Case, list[dict[str, Array]]]:
    """What the table holds, and the rule's answers at every moment of the walk's right leg."""
    cases = [case(deposit.read, *deposit.motions[gait], gait, side) for gait in GAITS for side in SIDES]
    told = {"other_bird": {gait: others(cases, gait) for gait in GAITS}, "file": {gait: filed(deposit.read, cases, gait) for gait in GAITS}}
    asked = {part: [moments(one)[part] for one in cases] for part in ("ground", "air")}
    shown = cases[0]
    plan = {
        "ground": jobs_for(cases, told["file"], asked["ground"], PICKS),
        "air": jobs_for(cases, told["file"], asked["air"], PICKS),
        "other_bird": jobs_for(cases, told["other_bird"], asked["ground"], PICKS),
        "film": jobs_for([shown], told["file"], [range(len(shown.times))[FILMED]], 0),
    }
    answers = iter(each(answered, [job for jobs in plan.values() for job in jobs], at_once))
    found = {name: [next(answers) for _ in jobs] for name, jobs in plan.items()}
    outside = {
        name: float(np.mean([any(not low <= angle <= high for angle, (low, high) in zip(one.angles[k], of[one.gait].values(), strict=True)) for one, at in zip(cases, asked["ground"], strict=True) for k in at]))
        for name, of in told.items()
    }
    toes = {side: np.vstack([deposit.shapes[f"{side[0].upper()}_Digit_{digit}.obj"].points for digit in DIGITS]) for side in SIDES}
    table = {
        "asked": {"birds": len({one.bird for one in GAITS.values()}), "cases": len(cases), "picked_by_no_rule_at_each": PICKS, "outside": outside},
        "ground": summed(cases, asked["ground"], found["ground"]),
        "air": summed(cases, asked["air"], found["air"]),
        "other_bird": summed(cases, asked["ground"], found["other_bird"]),
        "moved": moves(cases, told["file"], at_once),
        "adjusted": {f"{one.gait} {one.side}": math.radians(GAITS[one.gait].moved[0 if one.side == "left" else 1]) for one in cases},
        "ranges": {name: {gait: {joint: list(ends) for joint, ends in ranges.items()} for gait, ranges in of.items()} for name, of in told.items()},
        "read": {
            "thigh_m": float(np.linalg.norm(shown.joints[0, 1] - shown.joints[0, 0])),
            "weight_kg": sum(one.mass for one in deposit.read.model.segments.values()),
            "pressed": {f"{one.gait} {one.side}": pressed(deposit.read, *deposit.motions[one.gait], one, toes[one.side]) for one in cases},
        },
    }
    return table, shown, found["film"]


def opened(path: Path) -> Deposit:
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != SOURCE["sha256"] or len(data) != SOURCE["bytes"]:
        raise SystemExit(f"bones bird: {path.name} is not the file this study read: {len(data)} bytes, sha256 {found}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        read = osim.read(archive.read(MODEL))
        motions = {name: (osim.motion(archive.read(one.motion).decode("utf-8")), osim.motion(archive.read(one.forces).decode("utf-8"))) for name, one in GAITS.items()}
        files = {one.file: one.scale for drawn in read.drawn.values() for one in drawn}
        shapes = {file: osim.read_mesh(archive.read(f"geometry/{file}").decode("utf-8"), scale) for file, scale in files.items()}
    return Deposit(read, motions, shapes)


def seen(deposit: Deposit, one: Case, found: Sequence[Mapping[str, Array]], ways: Sequence[str] = LEANS, told: Mapping[str, Array] | None = None) -> dict[str, Array]:
    """What the picture tool needs: the bones, each in a frame that begins at its joint, and where each is at each moment kept, filmed and by the rule each way. `told` is where the rule was told the bird's body was at those moments, where that is not where it was."""
    word, own = one.side.capitalize(), one.side[0].upper()
    # What each is called on the page, the body whose mesh it is, the frame it is told in, and the files.
    bones = {
        "Body": ("Body", "Body", ("Pelvis.obj",)),
        "Thigh": (f"{word}_thigh", one.leg.bones[0], (f"{own}_Femur.obj",)),
        "Shank": (f"{word}_crus", one.leg.bones[1], (f"{own}_TBT_fibula.obj",)),
        "Foot": (f"{word}_pes", one.leg.bones[2], (f"{own}_TMT.obj",)),
        "Toes": (f"{word}_digits", f"{word}_digits", tuple(f"{own}_Digit_{digit}.obj" for digit in DIGITS)),
    }
    out: dict[str, Array] = {"bodies": np.array(list(bones)), "times": one.times[FILMED], "ground": one.ground[FILMED], "down": one.down[FILMED]}
    drawn = [("bone", name, body, frame, files) for name, (body, frame, files) in bones.items()] + [("skin", "Body", "Body", "Body", ("Head_neck.obj", "Trunk_wings.obj"))]
    for kind, name, body, frame, files in drawn:
        inward = np.linalg.inv(simm.placed(deposit.read.model, {}, body)[frame])
        for file in files:
            mesh = deposit.shapes[file]
            out[f"{kind}.{name}.{file}.points"] = simm.moved(mesh.points, inward)
            out[f"{kind}.{name}.{file}.faces"] = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
    motion = deposit.motions[one.gait][0]
    kept = range(len(one.times))[FILMED]
    worlds = [simm.placed(legs.wide(deposit.read.model), {name: float(motion.column(name)[k]) for name in motion.names}, "ground") for k in kept]
    out["recorded.world"] = np.array([[world[frame] for _, frame, _ in bones.values()] for world in worlds])
    out["recorded.joints"] = one.joints[FILMED]
    for lean in ways:
        rows, bodies = np.array([got[lean] for got in found]), (told or {}).get(lean, one.body[FILMED])
        posed = [simm.placed(legs.wide(one.model), dict(zip(one.leg.joints, (float(v) for v in row[12:]), strict=True)), one.leg.body) for row in rows]
        # The rule says nothing of the toes, so its leg ends at their base.
        out[f"{lean}.world"] = np.array([[body @ world[frame] for _, frame, _ in list(bones.values())[:-1]] for body, world in zip(bodies, posed, strict=True)])
        out[f"{lean}.joints"] = rows[:, :12].reshape(-1, 4, 3)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--poses", type=Path, default=POSES, help="where the poses are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many moments are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    args = parser.parse_args(argv)
    deposit = opened(args.bird)
    found, one, film = study(deposit, args.jobs)
    table = {"about": ABOUT, "version": VERSION, "source": SOURCE, **tidy(found, WRITTEN)}
    knee = {name: found["ground"][name]["knee"] for name in (*LEANS, "none")}
    said = f"bones bird: {found['asked']['cases']} legs in motion of {found['asked']['birds']} birds · the knee is {knee['upright']:.2f} thighs off by the rule as written, {knee['hips']:.2f} with the hip's sideways turns centred, {knee['middle']:.2f} with every joint centred and {knee['none']:.2f} by no rule"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones bird: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.poses.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.poses, **seen(deposit, one, film))  # type: ignore[arg-type]
    print(said)


if __name__ == "__main__":
    main()
