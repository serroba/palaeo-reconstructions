"""Give the rule that poses the Tyrannosaurus leg a living alligator's hips and feet, and say how far its leg lands from the recorded one.

    python tools/bones_gator.py --steps osim_analysis.zip --leg "Hutchinson Trex SIMM 2005-2013.zip"
    python tools/bones_gator.py --steps osim_analysis.zip --leg "Hutchinson Trex SIMM 2005-2013.zip" --verify

The first writes the table and the poses for the picture tool, and the
second fails unless the saved table is what is found.

Every pose of the walking Tyrannosaurus rests on one rule: the hips and the
feet are put where the study wants them, and of the poses that keep the feet
there the one nearest the middle of the joints' ranges is taken. Nothing
could be said of how good a rule that is, for nobody has recorded a
Tyrannosaurus. An alligator has been recorded. Iijima, Blob and Hutchinson
(2025) deposited a leg of bones and joints for each of eight alligators with
the joint angles of 51 steps, fitted to markers filmed on the animals.

At each moment the rule is told where the alligator's body was and where one
point of its foot was, and nothing else of that animal. Its leg is then set
beside the recorded one: how far away its knee and its ankle are, as a share
of the thigh's length, and how far each joint is turned from the recording.

The files give the joints no ranges, and the rule needs them. For each
animal they are the least and the most each joint was turned through in the
steps of the *other* animals. So the rule knows how alligators in general
use their joints and nothing of how this one did.

The two files count their hips' angles from different poses, the
Tyrannosaurus's from a leg hanging straight down and the alligator's from
one splayed out sideways. So the alligator's hip is first told as the
Tyrannosaurus's is, which moves no bone.

The rule leans toward a leg that folds in an upright plane facing straight
ahead. An alligator's does not: its knee stands out to the side. So the rule
is also run leant toward the middle of the hip's two sideways turns, and
toward the middle of every joint: `tools/bones/legs.py` tells the three. Two things are set
beside them, to say what a rule is worth:

- **a pose picked by no rule**: one drawn anywhere in the same ranges and
  moved until the foot is in its place. A rule that does no better says
  nothing;
- **the recording's own looseness**: how far the fitted leg lies from the
  markers it was fitted to.

The same three are asked of the published Tyrannosaurus leg as it stands,
through the same description of a leg, to say how much hangs on the choice
there.

The reading of the files is held to the authors' own: the markers are fitted
afresh, and the angles that come out are set beside theirs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_stand
import numpy as np
from bones import legs, osim, simm, stand
from bones.legs import ALLIGATOR, TYRANNOSAURUS
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v19"
OUT = ROOT / "docs" / "bones" / "v19" / "gator.json"
POSES = ROOT / "build" / "bones" / "v19" / "poses.npz"
SOURCE = {
    "record": "https://doi.org/10.6084/m9.figshare.28485011.v1",
    "file": "osim_analysis.zip",
    "bytes": 42861305,
    "sha256": "efbb65dbb67edad8dd1d739def9b1f37aa50180b55a4982de148b89be583a83f",
}
FOLDER = "osim_analysis_ver3"
# The step that was also recorded through its swing, and the folder it is in.
WHOLE, WHOLE_IN = "al05f90", "osim_al05f90_wholeStride"
# Deinosuchus is an alligator's step played on a model the size of an extinct animal, and nobody recorded it.
MADE_UP = "Deinosuchus"

THIGH, SHANK, FOOT = "Thigh_proximal", "Crus", "Pes_digit"
TOE = "mt"
# The Tyrannosaurus file's names for its thigh and its shank.
REX = ("femur", "tibiotarsus")
TURNS = ("foot_swivel", "foot_lift", "foot_roll")
JOINTS = ALLIGATOR.joints
# The hip's joint in the alligator's file, the ways ahead, up and to the right in its body's frame, and what the hip's turns are called once it is told as every hip here is.
HIP = "Hip"
BODY_AXES = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
HIP_TURNS = (ALLIGATOR.fold[0], ALLIGATOR.hip[0], ALLIGATOR.hip[1])
# The bones drawn, by the body that carries them.
BONES = {ALLIGATOR.body: ("pelvis.obj",), THIGH: ("Femur_proximal.obj",), "Thigh_distal": ("femur_distal.obj",), SHANK: ("tibia_fibula.obj", "ast.obj"), FOOT: ("cal.obj", "mt.obj", "digit.obj")}
SKIN = {ALLIGATOR.body: ("trunk.obj", "head.obj", "tail.obj")}

ABOUT = {
    "units": "shares of the animal's own thigh from hip to knee, degrees, kilograms, and metres for the Tyrannosaurus",
    "told": "what the rule is given at each moment: where the body was and which way it was turned, and where the marker at the base of the toes was."
    " And the ranges of the joints, which are the least and the most in the steps of the other animals",
    "leans": "the pose the rule stays nearest. upright: the joints that fold the leg at the middle of their ranges and the others at nought, a leg that folds in an upright plane facing straight ahead,"
    " as the rule was written for the Tyrannosaurus. hips: the same with the hip's two sideways turns at the middle of their ranges too. middle: every joint at the middle of its range."
    " none: poses drawn anywhere in the ranges and moved until the foot is in its place",
    "steps": "the part of each step with the foot on the ground, asked at so many moments spread evenly over it. knee and ankle: how far each lies from the recorded one, in thighs."
    " Each step counts once, by its middle moment, and the number is the middle step's. worst_step_knee: the farthest step's. thigh_from_down_deg: the angle between the thigh and straight down."
    " steps_nearer_than_none: the steps whose knee is nearer than a pose picked by no rule puts it. not_found: poses the solver did not settle on, over all three leans",
    "loose": "how far the leg as its authors fitted it lies from the filmed markers of the knee and the ankle, in thighs. No rule can be judged finer than this",
    "joints": "for each joint and each lean, how far it is turned from the recording whichever way, and which way: more than nought is turned too far toward the greater angle",
    "animals": "the same knees by animal, lightest first",
    "ranges": "the least and the most each joint was turned through in every recorded step of all eight animals. The ranges the rule is given leave out the animal it is asked about",
    "outside": "the share of the asked moments at which the animal turned some joint farther than any of the others did, so that no pose in the ranges is the recorded one",
    "swing": "the one step recorded with its swing: the moments with the foot in the air, and those with it on the ground, told as steps are but over moments. jumps: the farthest the knee goes from one moment to the next, in thighs",
    "moved": "what hangs on the middles: at some moments of one step of each animal, how far the knee lies from the recorded one with the hips lean as it is and with one middle at a time moved by moved_deg down and up",
    "read": "the markers fitted afresh from a little off the authors' angles. off_deg: the farthest any joint then turns from theirs, the middle fit and the worst."
    " left_over: how much of the markers' miss the authors' fit leaves above the fresh one's, as a share, the middle fit and the worst. Never less than nought but for rounding: the fresh fit is the better",
    "tyrannosaurus": "the right leg of the published model as the standing study stands it, posed through the same description of a leg. knee_from_upright_m: how far the other two leans put its knee from where the first does",
    "not_measured": "a leg on the bird line against a recording; the animal's balance, for the model has one leg and the alligator stood on four; the toes, which are one piece with the foot here",
}

# How many moments of each step are asked, how many poses are picked by no rule at each, and how many moments the markers are fitted at.
MOMENTS, PICKS, FITTED = 8, 8, 4
# How far the middle of one joint's range is moved to see what hangs on it, in degrees, and at how many moments of one step of each animal.
MOVED, MOVED_AT = 20.0, 4
# The poses a rule may lean toward, and the one the middles are moved in.
LEANS, MOVES_IN = ("upright", "hips", "middle"), "hips"
# How nearly the shared description has to come to the standing study's own pose, in degrees.
SAME = 0.01
# The authors fitted the step with its swing and the step without it apart. How nearly the second has to be the end of the first, in degrees.
APART = 1.0
JOBS = 8
AGREES, WRITTEN = 2e-3, 4

T = TypeVar("T")
S = TypeVar("S")


@dataclass(frozen=True)
class Step:
    """One recorded step: the animal's leg, and at each moment where its body and its foot were and how its joints were turned."""

    animal: str
    trial: str
    weight: float
    model: simm.Model
    times: Array
    body: Array
    ground: Array
    angles: Array
    # The hip, the knee, the ankle and the toe's marker, as the leg was fitted.
    joints: Array
    names: tuple[str, ...]
    markers: Array
    held_at: Mapping[str, tuple[str, Array]]
    # The angles as the authors wrote them, and the model they are the angles of.
    asked: Mapping[str, Array]
    theirs: simm.Model


def each(do: Callable[[S], T], jobs: Sequence[S], at_once: int) -> list[T]:
    if at_once <= 1:
        return [do(job) for job in jobs]
    with multiprocessing.get_context("spawn").Pool(at_once) as pool:
        return pool.map(do, jobs, chunksize=max(1, len(jobs) // (4 * at_once)))


def swivel_lift_roll(turn: Array) -> tuple[float, float, float]:
    """The three turns, about up, right and the way walked, that make up a foot's turn on its piece of ground.

    Two sets of three make up any turn: one with the heel short of upright
    and one with it past upright. The one that swivels and rolls the foot
    less is taken, so a heel that goes over the toes is told as that.
    """
    lift = float(np.degrees(np.arcsin(np.clip(turn[1, 0], -1.0, 1.0))))
    swivel, roll = (float(np.degrees(one)) for one in (np.arctan2(-turn[2, 0], turn[0, 0]), np.arctan2(-turn[1, 2], turn[1, 1])))
    other = [(one + 180.0) % 360.0 - 180.0 for one in (swivel + 180.0, 180.0 - lift, roll + 180.0)]
    if abs(other[0]) + abs(other[2]) < abs(swivel) + abs(roll):
        return other[0], other[1], other[2]
    return swivel, lift, roll


def places(world: Mapping[str, Array], toe: Array) -> Array:
    """Where the hip, the knee, the ankle and the toe's marker are."""
    return np.array([world[THIGH][:3, 3], world[SHANK][:3, 3], world[FOOT][:3, 3], simm.moved(toe[None], world[FOOT])[0]])


def ahead(path: Array) -> Array:
    """The ground's axes under a step: the way the body went, up and to the right."""
    way = path[-1] - path[0]
    way[1] = 0.0
    way = way / np.linalg.norm(way)
    up = np.array([0.0, 1.0, 0.0])
    return np.stack([way, up, np.cross(way, up)], axis=1)


def step(archive: zipfile.ZipFile, folder: str, animal: str, trial: str, weight: float) -> Step:
    """A recorded step, read from the model scaled to the animal and the motion fitted to its markers."""

    def words(name: str) -> str:
        return archive.read(f"{FOLDER}/{folder}/{name}").decode("utf-8")

    read = osim.read(archive.read(f"{FOLDER}/{folder}/Alligator_hind_{animal}_scaled.osim"))
    motion = osim.motion(words(f"{trial}_IK.mot"))
    for name in motion.names:
        if name not in read.model.coordinates and np.any(motion.column(name)):
            raise SystemExit(f"bones gator: {trial} turns {name}, which its model locks")
    asked = {name: motion.column(name) for name in read.model.coordinates}
    foot, toe = read.markers[TOE]
    if foot != FOOT:
        raise SystemExit(f"bones gator: {trial}'s toe marker is on {foot}")
    thigh = legs.hanging(read.model, *ALLIGATOR.bones, ALLIGATOR.knee)
    model = osim.standing(osim.hung(read.model, HIP, BODY_AXES, thigh, HIP_TURNS), FOOT, toe, ALLIGATOR.ground, TURNS)
    legs.fits(ALLIGATOR, model)
    legs.hangs(ALLIGATOR, model)
    worlds = [simm.placed(read.model, {name: float(asked[name][k]) for name in asked}) for k in range(len(motion.times))]
    joints = np.array([places(world, toe) for world in worlds])
    axes = ahead(np.array([world[THIGH][:3, 3] for world in worlds]))
    ground = np.tile(np.eye(4), (len(worlds), 1, 1))
    ground[:, :3, :3], ground[:, :3, 3] = axes, joints[:, 3]
    feet = {name: column for name, column in zip(TURNS, np.array([swivel_lift_roll(axes.T @ world[FOOT][:3, :3]) for world in worlds]).T, strict=True)}
    hips = {name: column for name, column in zip(HIP_TURNS, np.array([osim.hip_turns(BODY_AXES.T @ world[ALLIGATOR.body][:3, :3].T @ world[THIGH][:3, :3] @ thigh) for world in worlds]).T, strict=True)}
    angles = np.stack([{**asked, **feet, **hips}[name] for name in JOINTS], axis=1)
    names, markers = osim.filmed(words(f"{trial}.trc"))
    if len(markers) != len(worlds):
        raise SystemExit(f"bones gator: {trial} has {len(worlds)} moments of angles and {len(markers)} of markers")
    return Step(animal, trial, weight, model, motion.times, np.array([world[ALLIGATOR.body] for world in worlds]), ground, angles, joints, names, markers, read.markers, asked, read.model)


def ranges(steps: Sequence[Step], but: str) -> dict[str, tuple[float, float]]:
    """The least and the most each joint was turned through in the steps of every animal but one."""
    others = np.vstack([one.angles for one in steps if one.animal != but])
    return {name: (float(low), float(high)) for name, low, high in zip(JOINTS, others.min(axis=0), others.max(axis=0), strict=True)}


def chosen(count: int, moments: int) -> list[int]:
    """So many moments of a step, evenly from its first to its last."""
    return sorted({round(float(k)) for k in np.linspace(0, count - 1, min(moments, count))})


@dataclass(frozen=True)
class Asked:
    """One moment of one step, and what the rule is told of it."""

    model: simm.Model
    body: Array
    ground: Array
    seed: int = 0
    picks: int = 0
    leans: tuple[str, ...] = LEANS
    # How far the pose leant toward is moved in some joints, in degrees.
    moved: tuple[tuple[str, float], ...] = ()


def lies(job: Asked, values: Mapping[str, float]) -> Array:
    """Where a pose puts the hip, the knee, the ankle and the toe's marker, and then how it turns each joint."""
    world = simm.placed(job.model, values, ALLIGATOR.body)
    centres = [simm.moved(world[name][None, :3, 3], job.body)[0] for name in (THIGH, SHANK, FOOT, ALLIGATOR.ground)]
    return np.concatenate([np.array(centres).ravel(), [values[name] for name in JOINTS]])


def answered(job: Asked) -> dict[str, Array]:
    """The leg by the rule with each of the poses it may lean toward, and by no rule. A pose not found is not a number."""
    out: dict[str, Array] = {}
    for name in job.leans:
        toward = legs.leaning(ALLIGATOR, job.model)[name]
        found = legs.posed(ALLIGATOR, job.model, job.body, job.ground, {joint: at + dict(job.moved).get(joint, 0.0) for joint, at in toward.items()})
        out[name] = lies(job, found.values) if found.least else np.full(12 + len(JOINTS), np.nan)
    random = np.random.default_rng(job.seed)
    drawn = [legs.any_pose(ALLIGATOR, job.model, job.body, job.ground, random) for _ in range(job.picks)]
    out["none"] = np.array([lies(job, one) for one in drawn if one is not None]).reshape(-1, 12 + len(JOINTS))
    return out


def fitted(one: Step, k: int) -> tuple[float, float, float]:
    """The markers of a moment fitted afresh: how far the joints then turn from the authors' angles at most, and how much of the markers' miss each fit leaves."""
    from scipy.optimize import least_squares

    free = [name for name in one.asked]
    theirs = np.array([one.asked[name][k] for name in free])
    slides = np.array([name[-2:] in ("Tx", "Ty", "Tz") for name in free])
    size = np.where(slides, 0.01, 10.0)

    def miss(by: Array) -> Array:
        world = simm.placed(one.theirs, dict(zip(free, (float(v) for v in theirs + by * size), strict=True)), "ground")
        gaps: Array = np.array([simm.moved(one.held_at[name][1][None], world[one.held_at[name][0]])[0] for name in one.names]) - one.markers[k]
        return gaps.ravel()

    # Begun a little off their answer, so that staying there would show.
    found = least_squares(lambda by: 100.0 * miss(by), np.full(len(free), 0.05), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(np.abs(found.x * size)[~slides].max()), float(np.linalg.norm(miss(np.zeros(len(free))))), float(np.linalg.norm(miss(found.x)))


def fitted_at(job: tuple[Step, int]) -> tuple[float, float, float]:
    return fitted(*job)


def measures(rows: Array, one: Step, k: int) -> Array:
    """For each pose: how far the knee and the ankle lie from the recorded ones, in thighs, how far the thigh is from straight down, and how far each joint is turned from the recording."""
    rows = np.atleast_2d(rows)
    hip, knee, ankle = one.joints[k, :3]
    thigh = float(np.linalg.norm(knee - hip))
    off = [np.linalg.norm(rows[:, 3 * n : 3 * n + 3] - at, axis=1) / thigh for n, at in ((1, knee), (2, ankle))]
    down = np.degrees(np.arccos(np.clip((rows[:, 1] - rows[:, 4]) / thigh, -1.0, 1.0)))
    return np.column_stack([*off, down, rows[:, 12:] - one.angles[k]])


def median(rows: Array) -> list[float]:
    out: list[float] = np.nanmedian(np.atleast_2d(rows), axis=0).tolist()
    return out


def looseness(one: Step) -> list[float]:
    """How far the fitted knee and ankle markers lie from the filmed ones, in thighs: the middle moment's."""
    out = []
    for name in ("knee", "ankle"):
        body, at = one.held_at[name]
        gaps = []
        for k in range(len(one.times)):
            world = simm.placed(one.theirs, {joint: float(column[k]) for joint, column in one.asked.items()}, "ground")
            thigh = float(np.linalg.norm(one.joints[k, 1] - one.joints[k, 0]))
            gaps.append(float(np.linalg.norm(simm.moved(at[None], world[body])[0] - one.markers[k, one.names.index(name)])) / thigh)
        out.append(float(np.median(gaps)))
    return out


def recorded(one: Step, k: int) -> Array:
    return np.concatenate([one.joints[k].ravel(), one.angles[k]])


def summed(steps: Sequence[Step], at: Sequence[Sequence[int]], found: Sequence[dict[str, Array]]) -> dict[str, Any]:
    """What the rule came to over many steps. Every step counts once, by its middle moment, however long it is."""
    answers = iter(found)
    by_step: dict[str, list[list[float]]] = {name: [] for name in (*LEANS, "none", "recorded")}
    turned: dict[str, list[list[float]]] = {name: [] for name in LEANS}
    lost = 0
    for one, moments in zip(steps, at, strict=True):
        here = [(k, next(answers)) for k in moments]
        for name in LEANS:
            rows = np.concatenate([measures(got[name], one, k) for k, got in here])
            lost += int(np.isnan(rows[:, 0]).sum())
            by_step[name].append(median(rows))
            turned[name].append(median(np.abs(rows[:, 3:])))
        by_step["none"].append(median(np.concatenate([measures(got["none"], one, k) for k, got in here])))
        by_step["recorded"].append(median(np.concatenate([measures(recorded(one, k), one, k) for k, _ in here])))
    loose = np.array([looseness(one) for one in steps])
    table = {name: np.array(rows) for name, rows in by_step.items()}
    animals = sorted({(one.weight, one.animal) for one in steps})
    said: dict[str, Any] = {"moments": len(found), "not_found": lost, "recorded": {"thigh_from_down_deg": float(np.median(table["recorded"][:, 2]))}}
    for name in (*LEANS, "none"):
        said[name] = {"knee": float(np.median(table[name][:, 0])), "ankle": float(np.median(table[name][:, 1])), "worst_step_knee": float(table[name][:, 0].max()), "thigh_from_down_deg": float(np.median(table[name][:, 2]))}
        if name != "none":
            said[name]["steps_nearer_than_none"] = int((table[name][:, 0] < table["none"][:, 0]).sum())
    said["loose"] = {"knee": float(np.median(loose[:, 0])), "ankle": float(np.median(loose[:, 1]))}
    said["joints"] = {
        joint: {name: [float(np.median(np.array(turned[name])[:, j])), float(np.median(table[name][:, 3 + j]))] for name in LEANS} for j, joint in enumerate(JOINTS)
    }
    said["animals"] = {}
    for weight, animal in animals:
        mine = np.array([one.animal == animal for one in steps])
        said["animals"][animal] = {"weight_kg": weight, "steps": int(mine.sum()), **{name: float(np.median(table[name][mine, 0])) for name in (*LEANS, "none")}, "loose": float(np.median(loose[mine, 0]))}
    return said


def stood(archive: Path) -> dict[str, Any]:
    """The published Tyrannosaurus leg as the standing study stands it, leant each way through the shared description."""
    source = json.loads(bones_stand.FOUND.read_text(encoding="utf-8"))["sources"]["leg"]
    before = json.loads(bones_stand.OUT.read_text(encoding="utf-8"))
    model = bones_stand.joints(archive, source)
    legs.fits(TYRANNOSAURUS, model)
    legs.hangs(TYRANNOSAURUS, model)
    st = bones_stand.stance(model)
    folded = before["poses"]["folded"]
    yaw, pitch, roll = (float(turn) for turn in folded["turn"])
    body = stand.moved(st.rest, folded["by"], yaw, pitch, roll, st.pivot)
    knees, poses, thigh = {}, {}, math.nan
    for name, toward in legs.leaning(TYRANNOSAURUS, model).items():
        held = legs.posed(TYRANNOSAURUS, model, body, st.plants[TYRANNOSAURUS.ground], toward)
        if not held.least:
            raise SystemExit(f"bones gator: the Tyrannosaurus leg leant {name} was not posed")
        world = simm.placed(model, held.values, TYRANNOSAURUS.body)
        knees[name] = simm.moved(world[REX[1]][None, :3, 3], body)[0]
        thigh = float(np.linalg.norm(world[REX[1]][:3, 3] - world[REX[0]][:3, 3]))
        poses[name] = {joint: held.values[joint] for joint in TYRANNOSAURUS.joints}
    if max(abs(poses["upright"][joint] - folded["values"][joint]) for joint in TYRANNOSAURUS.joints) > SAME:
        raise SystemExit("bones gator: through the shared description the Tyrannosaurus leg does not come to the pose the standing study found")
    return {"hips_down_m": -float(folded["by"][1]), "thigh_m": thigh, "poses": poses, "knee_from_upright_m": {name: float(np.linalg.norm(knees[name] - knees["upright"])) for name in LEANS[1:]}}


def moves(steps: Sequence[Step], among: Mapping[str, Mapping[str, tuple[float, float]]], at_once: int) -> dict[str, Any]:
    """How far the knee goes astray when one middle at a time is moved, at some moments of the first step of each animal."""
    first = [next(one for one in steps if one.animal == animal) for animal in sorted(among)]
    ways: list[tuple[tuple[str, float], ...]] = [(), *(((joint, by),) for joint in (*ALLIGATOR.fold, *ALLIGATOR.hip) for by in (-MOVED, MOVED))]
    jobs, asked = [], []
    for one in first:
        model = osim.ranged(one.model, among[one.animal])
        for k in chosen(len(one.times), MOVED_AT):
            jobs += [Asked(model, one.body[k], one.ground[k], leans=(MOVES_IN,), moved=way) for way in ways]
            asked += [(one, k)] * len(ways)
    knees = np.array([measures(got[MOVES_IN], one, k)[0, 0] for got, (one, k) in zip(each(answered, jobs, at_once), asked, strict=True)]).reshape(-1, len(ways))
    middle = median(knees)
    return {"moved_deg": MOVED, "moments": len(knees), "as_it_is": middle[0], "joints": {ways[n][0][0]: [middle[n], middle[n + 1]] for n in range(1, len(ways), 2)}}


def in_the_air(whole: Step, steps: Sequence[Step]) -> int:
    """How many moments the step recorded with its swing has before the foot is down, which is where the same step without it begins."""
    stance = next(one for one in steps if one.trial == whole.trial)
    air = len(whole.times) - len(stance.times)
    if air < 1 or float(np.abs(whole.angles[air:] - stance.angles).max()) > APART:
        raise SystemExit("bones gator: the step with its swing does not end in the step without it")
    return air


def swung(whole: Step, air: int, found: Sequence[dict[str, Array]]) -> dict[str, Any]:
    """The step recorded with its swing, moment by moment."""
    rows = {name: np.array([measures(got[name], whole, k)[0] for k, got in enumerate(found)]) for name in LEANS}
    none = [measures(got["none"], whole, k)[:, 0] for k, got in enumerate(found)]
    thigh = float(np.linalg.norm(whole.joints[0, 1] - whole.joints[0, 0]))
    out: dict[str, Any] = {"trial": whole.trial, "moments": {"air": air, "ground": len(whole.times) - air}, "seconds": float(whole.times[-1] - whole.times[0]), "thigh_m": thigh}
    for part, span in (("air", slice(0, air)), ("ground", slice(air, None))):
        out[part] = {**{name: float(np.nanmedian(rows[name][span, 0])) for name in LEANS}, "none": float(np.median(np.concatenate(none[span])))}
    out["jumps"] = {
        **{name: float(np.nanmax(np.linalg.norm(np.diff(np.array([got[name][3:6] for got in found]), axis=0), axis=1))) / thigh for name in LEANS},
        "recorded": float(np.linalg.norm(np.diff(whole.joints[:, 1], axis=0), axis=1).max()) / thigh,
    }
    return out


def study(steps: Sequence[Step], whole: Step, leg: Path, at_once: int = 1) -> tuple[dict[str, Any], list[dict[str, Array]]]:
    """What the table holds, and the answers at every moment of the step recorded with its swing."""
    air = in_the_air(whole, steps)
    among = {animal: ranges(steps, animal) for animal in sorted({one.animal for one in steps})}
    at = [chosen(len(one.times), MOMENTS) for one in steps]
    jobs = [Asked(osim.ranged(one.model, among[one.animal]), one.body[k], one.ground[k], 1000 * n + k, PICKS) for n, (one, moments) in enumerate(zip(steps, at, strict=True)) for k in moments]
    over = osim.ranged(whole.model, among[whole.animal])
    jobs += [Asked(over, whole.body[k], whole.ground[k], 1000 * len(steps) + k, PICKS) for k in range(len(whole.times))]
    found = each(answered, jobs, at_once)
    count = sum(len(moments) for moments in at)
    outside = [
        any(not among[one.animal][name][0] <= one.angles[k, j] <= among[one.animal][name][1] for j, name in enumerate(JOINTS)) for one, moments in zip(steps, at, strict=True) for k in moments
    ]
    fits = [(one, k) for one in steps for k in chosen(len(one.times), FITTED)]
    fresh = np.array(each(fitted_at, fits, at_once))
    over_all = np.vstack([one.angles for one in steps])
    read: dict[str, Any] = {"fits": len(fits), "animals": {}}
    for animal in dict.fromkeys(one.animal for one in sorted(steps, key=lambda one: one.weight)):
        mine = fresh[[one.animal == animal for one, _ in fits]]
        left = mine[:, 1] / mine[:, 2] - 1.0
        read["animals"][animal] = {"off_deg": [float(np.median(mine[:, 0])), float(mine[:, 0].max())], "left_over": [float(np.median(left)), float(left.max())], "least_left_over": float(left.min())}
    table = {
        "asked": {"animals": len(among), "steps": len(steps), "moments_of_each": MOMENTS, "picked_by_no_rule_at_each": PICKS, "outside": float(np.mean(outside))},
        "steps": summed(steps, at, found[:count]),
        "swing": swung(whole, air, found[count:]),
        "moved": moves(steps, among, at_once),
        "ranges": {name: [float(over_all[:, j].min()), float(over_all[:, j].max())] for j, name in enumerate(JOINTS)},
        "read": read,
        "tyrannosaurus": stood(leg),
    }
    return table, found[count:]


def opened(path: Path) -> tuple[list[Step], Step, dict[str, Array]]:
    """Every recorded step of a living alligator, the one with its swing, and the bones of that animal in their bodies' frames."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != SOURCE["sha256"] or len(data) != SOURCE["bytes"]:
        raise SystemExit(f"bones gator: {path.name} is not the deposit this study read: {len(data)} bytes, sha256 {found}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        told = list(csv.DictReader(io.StringIO(archive.read(f"{FOLDER}/stride_gait.csv").decode("utf-8-sig"))))
        steps = [step(archive, "osim", row["animal"], row["trial"], float(row["weight_kg"])) for row in told if MADE_UP not in row["animal"]]
        same = next(one for one in steps if one.trial == WHOLE)
        whole = step(archive, WHOLE_IN, same.animal, WHOLE, same.weight)
        read = osim.read(archive.read(f"{FOLDER}/{WHOLE_IN}/Alligator_hind_{same.animal}_scaled.osim"))
        files = {name.rsplit("/", 1)[-1].lower(): name for name in archive.namelist() if name.startswith(f"{FOLDER}/{WHOLE_IN}/geometry/")}
        shapes: dict[str, Any] = {}
        for kind, table in (("bone", BONES), ("skin", SKIN)):
            for body, wanted in table.items():
                scales = {one.file.lower(): one.scale for one in read.drawn[body]}
                for file in wanted:
                    mesh = osim.read_mesh(archive.read(files[file.lower()]).decode("utf-8"), scales[file.lower()])
                    corners = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
                    shapes[f"{kind}.{body}.{file}.points"], shapes[f"{kind}.{body}.{file}.faces"] = mesh.points, corners
    return steps, whole, shapes


def shown(whole: Step, found: Sequence[dict[str, Array]], shapes: Mapping[str, Array]) -> dict[str, Array]:
    """What the picture tool needs: the bones, and where each body is at each moment, recorded and by the rule each way."""
    out: dict[str, Array] = {**shapes, "times": whole.times, "ground": whole.ground, "air": np.array(0)}
    bodies = list(BONES)
    out["bodies"] = np.array(bodies)
    for name in ("recorded", *LEANS):
        rows = whole.angles if name == "recorded" else np.array([got[name][12:] for got in found])
        placed = []
        for k, row in enumerate(rows):
            world = simm.placed(osim.ranged(whole.model, {joint: (-math.inf, math.inf) for joint in JOINTS}), dict(zip(JOINTS, (float(v) for v in row), strict=True)), ALLIGATOR.body)
            placed.append([whole.body[k] @ world[body] for body in bodies])
        out[f"{name}.world"] = np.array(placed)
        out[f"{name}.joints"] = whole.joints if name == "recorded" else np.array([got[name][:12].reshape(4, 3) for got in found])
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the published Tyrannosaurus leg, which the inventory's table names")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--poses", type=Path, default=POSES, help="where the poses are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many moments are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    args = parser.parse_args(argv)
    steps, whole, shapes = opened(args.steps)
    found, moments = study(steps, whole, args.leg, args.jobs)
    table = {"about": ABOUT, "version": VERSION, "source": SOURCE, **tidy(found, WRITTEN)}
    knee = {name: found["steps"][name]["knee"] for name in (*LEANS, "none")}
    said = f"bones gator: {len(steps)} steps of {found['asked']['animals']} alligators · the knee is {knee['upright']:.2f} thighs off by the rule as written, {knee['hips']:.2f} with the hip's sideways turns centred, {knee['middle']:.2f} with every joint centred and {knee['none']:.2f} by no rule"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones gator: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.poses.parent.mkdir(parents=True, exist_ok=True)
    drawn = shown(whole, moments, shapes)
    drawn["air"] = np.array(found["swing"]["moments"]["air"])
    np.savez_compressed(args.poses, **drawn)  # type: ignore[arg-type]
    print(said)


if __name__ == "__main__":
    main()
