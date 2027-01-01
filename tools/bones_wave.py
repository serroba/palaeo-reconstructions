"""Let the crocodile base's back and tail swing as it walks, by how living alligators' hips did.

    build/env/.venv/bin/python -I tools/bones_wave.py --steps osim_analysis.zip --scan Alligator.zip
    build/env/.venv/bin/python -I tools/bones_wave.py --steps osim_analysis.zip --scan Alligator.zip --verify

The walk of Bones V37 holds the trunk and the tail as straight as a plank. No
crocodilian walks so. The same recorded steps its back legs come from also
say which way the hips point, and nobody here had asked.

They are asked now: in each step how far the hips turn from the way the
animal goes, and whether one even wave to the stride tells it. Each animal is
guessed from the others, and against no turn at all.

The shoulders were not recorded in those steps. How far they swing is taken
from X-ray films of other alligators, and when from the front feet. The back
between is bent evenly, vertebra by vertebra. The neck bends back so that the
head points ahead, and the tail so that its tip stays on the line the animal
goes along. `tools/bones/wave.py` has the sums.

Then the scanned alligator of Bones V44 is walked again so. Every foot stays
where it was, and so does each shoulder along the way the animal goes, since
that is what the living arms were seen to need. What changes is how much of
it the shoulder blade must slide.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as hang
import bones_fore as arms
import bones_four as walk
import bones_gator as gator
import bones_tail_back as back_there
import numpy as np
from bones import coat, fore, mend, tailor, wave
from bones.lattice import Put
from bones.mend import Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones.wave import Wave
from bones_coat import Bone
from bones_fore import Scanned
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v45"
OUT = ROOT / "docs" / "bones" / "v45" / "wave.json"
FILM = ROOT / "build" / "bones" / "v45" / "coat.npz"
FOUR, FORE = ROOT / "docs" / "bones" / "v37" / "four.json", ROOT / "docs" / "bones" / "v36" / "fore.json"
BEFORE = ROOT / "docs" / "bones" / "v44" / "tail.json"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "steps": gator.SOURCE,
    "scan": arms.SCAN,
    # How much of the stride the backbone's turning made at the shoulder, and how far that went from animal to animal.
    "xray": {"doi": "10.1242/jeb.186791", "backbone": walk.XRAY["backbone"], "give": 0.037},
    # How far the trunk bends in a walk, left and right together, as this paper gives it from three others.
    "bends": {"doi": "10.1098/rsos.150439", "degrees": [20.0, 30.0]},
    # How far each joint of a crocodile's back lets it bend to one side, by its bones: at the chest, at the loins and at the hips.
    "joints": {"doi": "10.1098/rsos.150439", "degrees": [22.3, 20.2, 13.4]},
}
# The markers on the animal's own middle line, by the names in the deposit: on the hips and on the loins.
LINE = ("pel", "lumber")
# The vertebra the shoulder blades and the breastbone go with, and the last one ahead of the hips.
CHEST, LAST = 10, 24
SKULL, HIPS, HEAD = ("Skull-left", "Skull-right"), "trunk", "head"
# The breastbone is the one piece of the trunk that lies so near the middle and so far under the backbone, in millimetres.
NEAR, UNDER = 10.0, 25.0
# The skull is held against its own mirror image by one in so many of its corners, in so many rounds: by then more of either moves it by less than a tenth of a degree.
TENTH, ROUNDS = 12, 300
# To the animal's right in the scan.
RIGHT = np.array([-1.0, 0.0, 0.0])
SIDES = {"right": 1.0, "left": -1.0}
MIRROR = np.diag([1.0, 1.0, -1.0, 1.0])

ABOUT = {
    "units": "degrees, millimetres of the scan, or shares of a stride that begins as the right back foot comes down. A turn is to the right",
    "hips": "which way the hips point, against the way the animal goes, in the recorded steps. steps: how many were asked, of how many: the others were not timed or were seen for less than half a stride. animals: for each, how many steps, the middle one of the waves fitted to them, [how far each way, the share of the stride at which the hips point furthest right], and how far they are from the wave told by the other animals and from none, [the middle one of its steps], and in how many the wave is the nearer. wave: the middle one of the animals. left: what one wave does not tell of a step it is fitted to, the middle one of all steps. about: which way the hips point on the whole, the middle one of all steps and the furthest nine in ten. markers: the same wave by two markers on the animal's back alone. opposite: at the moments seen twice, half a stride apart, how far the hips point one way and then the other, and how far the two are from being opposite. whole: the one stride recorded with the foot in the air as well, against the wave of the other animals and against none, for the part of it when the foot is in the air, each about its middle while the foot was down",
    "shoulders": "how far the shoulders swing each way if the backbone's turning makes the share of the stride that X-ray films gave it, [with the least of it they gave, with the middle one, with the most]; on line: how far they would swing for the middle between them to stay on the line the hips go along, asked of the scan alone",
    "neck": "how the neck and the head lay in the scan, against the straight trunk: how far the head pointed to its right and how far its right side was tipped down, both by the plane it is its own mirror image in; joint and skull: the most that any joint of the neck was turned to lay it straight, and that of the skull; back: how far any vertebra behind the neck points to one side, which was left",
    "bend": "how far the trunk bends to one side and the other together, from the hips to the shoulders, with each of those; halves: the same between the middles of its front and its back half; joint: the most any one joint of the back bends to one side, of how many joints; published: what others gave for the whole trunk",
    "walk": "straight is the walk of Bones V37 and V44, bent is this one. slide: how far the shoulder blade goes in the trunk, as before and with each swing of the shoulders. aside: how far to each side the middle of the shoulders goes, and the snout. thigh: how far the thigh's far end goes ahead and back while the foot is down, told as the thigh's angle from a wall across the hips: recorded, by the middle one of each animal's steps [the least animal, the middle one, the most], and in the two walks. longest: the most of each limb's length that is used. turns: the most any bone of a limb turns from one moment to the next. firm: how far a planted hand or foot strays",
    "tail": "tip and most: how far to each side the tip of the tail goes, and that joint of it that goes furthest; joint: the most that two lengths of it are bent, the first against the hips. used: turning by the same at every joint, so that the tip stays on the line the animal goes along; limp: were it only to trail behind the hips; stiff: were it fixed to them. apart: how far the back feet's toes are apart across the way the animal goes. long: how long the tail's bones are",
    "skin": "the walk of docs/bones/v44 and this one, by the same measures, which docs/bones/v39 explains",
    "supposed": "that the middle of the hips goes straight ahead at an even pace; that the shoulders swing by the same kind of wave as the hips, timed by the front feet as the hips' is by the back ones; that the back bends as much at every joint; that the neck is held straight but for that, that the head points ahead and that the neck brings it there evenly; that the tail's tip stays on the line the animal goes along and the tail bends evenly to it; that nothing tips or rolls; and all that docs/bones/v37 supposes of the feet",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones wave: {message}")


# How living alligators' hips swing.


@dataclass(frozen=True)
class Swing:
    """One recorded step: which way the hips pointed at each share of the stride, by the skeleton fitted to all the markers and by the two on the back alone."""

    animal: str
    trial: str
    share: Array
    hips: Array
    line: Array


def lasting(path: Path) -> dict[str, float]:
    """How long the whole stride of each step took, in seconds, where that was written down."""
    with zipfile.ZipFile(path) as archive:
        rows = csv.DictReader(io.StringIO(archive.read(f"{gator.FOLDER}/stride_gait.csv").decode("utf-8-sig")))
        return {row["trial"]: float(row["stride_duration_s"]) for row in rows if row["stride_duration_s"]}


def pointing(ways: Array) -> Array:
    """The angle of some ways seen from above, told ahead, up and to the right."""
    out: Array = np.degrees(np.unwrap(np.arctan2(ways[:, 2], ways[:, 0])))
    return out


def swing(step: gator.Step, lasts: float, air: int = 0) -> Swing:
    """What one step says of the hips. `air` is how many of its moments are before the foot comes down."""
    ways = step.ground[0, :3, :3]
    ahead = np.einsum("kij,j->ki", step.body[:, :3, :3], np.array(gator.BODY_AXES)[:, 0])
    behind, before = (step.markers[:, step.names.index(name)] for name in LINE)
    return Swing(step.animal, step.trial, (step.times - step.times[air]) / lasts, pointing(ahead @ ways), pointing((before - behind) @ ways))


def swings(steps: Sequence[gator.Step], lasts: Mapping[str, float]) -> list[Swing]:
    """The steps whose stride was timed and that were seen for half of it: less does not tell a swing from the way an animal points on the whole."""
    every = [swing(step, lasts[step.trial]) for step in steps if step.trial in lasts]
    return [one for one in every if np.ptp(one.share) >= 0.5]


def by_animal(rows: Sequence[Swing]) -> dict[str, list[Swing]]:
    return {name: [one for one in rows if one.animal == name] for name in sorted({one.animal for one in rows})}


def waves_of(rows: Sequence[Swing], line: bool = False) -> dict[str, Wave]:
    """The middle one of the waves of each animal's steps."""
    return {name: wave.middle([wave.fitted(one.share, one.line if line else one.hips)[0] for one in some]) for name, some in by_animal(rows).items()}


def asked(rows: Sequence[Swing], whole: Swing) -> tuple[Wave, dict[str, Any]]:
    """The wave of all the animals, and how well it tells one that it was not told of."""
    own, animals = waves_of(rows), {}
    for name, some in by_animal(rows).items():
        others = wave.middle([one for other, one in own.items() if other != name])
        near = np.array([[wave.missed(one.share, one.hips, by) for by in (others, None)] for one in some])
        animals[name] = {"steps": len(some), "wave": [own[name].size, own[name].peak], "by the others": float(np.median(near[:, 0])), "by none": float(np.median(near[:, 1])), "nearer": int((near[:, 0] < near[:, 1]).sum())}
    fits = [wave.fitted(one.share, one.hips) for one in rows]
    left = [wave.missed(one.share, one.hips, by) for one, (by, _) in zip(rows, fits, strict=True)]
    about = np.array([middle for _, middle in fits])
    twice = np.array([wave.opposite(one.share, one.hips) for one in rows if one.share[-1] > 0.55])
    every, line = wave.middle(list(own.values())), wave.middle(list(waves_of(rows, True).values()))
    others = wave.middle([one for name, one in own.items() if name != whole.animal])
    # Only what the step of the same name did not show: the foot in the air, before it comes down.
    air = whole.share < 0.0
    told = {name: float(np.sqrt(np.mean((off[air] - off[~air].mean()) ** 2))) for name, off in (("by the others", whole.hips - others.at(whole.share)), ("by none", whole.hips))}
    return every, {
        "animals": animals, "wave": [every.size, every.peak], "left": float(np.median(left)), "about": [float(np.median(about)), float(np.percentile(np.abs(about), 90.0))], "markers": [line.size, line.peak],
        "opposite": {"steps": len(twice), "apart": float(np.median(twice[:, 0])), "off": float(np.median(twice[:, 1]))},
        "whole": {"from": float(whole.share[0]), **told},
    }  # fmt: skip


def reaching(thigh: Array, hips: Array) -> Array:
    """How far a thigh points ahead of a wall across the hips, by the way it goes from the hip to the knee and the way the hips point."""
    out: Array = np.degrees(np.arcsin(np.einsum("ki,ki->k", thigh, hips) / np.linalg.norm(thigh, axis=1)))
    return out


def recorded_thighs(steps: Sequence[gator.Step]) -> list[float]:
    """How far the thigh went in the hips in living animals' steps: the least animal, the middle one and the most."""
    rows: dict[str, list[float]] = {}
    for step in steps:
        ahead = np.einsum("kij,j->ki", step.body[:, :3, :3], np.array(gator.BODY_AXES)[:, 0])
        rows.setdefault(step.animal, []).append(float(np.ptp(reaching(step.joints[:, 1] - step.joints[:, 0], ahead))))
    of = [float(np.median(one)) for one in rows.values()]
    return [min(of), float(np.median(of)), max(of)]


# The scan's back, vertebra by vertebra.


def between(told: tailor.Backbone, number: int) -> Array:
    """The middle of the joint between a vertebra and the one ahead of it; the first one's is with the skull."""
    at = max(number - 0.5, 1.0)
    return np.array([np.interp(at, told.number, told.line[:, way]) for way in range(3)])


def bone_of(points: Array, sheets: Sequence[Whole], told: tailor.Backbone) -> Whole:
    """Which vertebra every corner of the trunk goes with, by its number.

    The backbone is one piece in the scan and is broken half way between the
    vertebrae. Every other piece is stiff, and goes with the vertebra level
    with whichever of its corners is nearest the backbone: for a rib, its head.
    """
    many = np.clip(np.rint(told.count(points[:, 2])), 1, None).astype(np.int64)
    line = np.column_stack([np.interp(-points[:, 2], -told.line[:, 2], told.line[:, way]) for way in range(2)])
    off = points[:, :2] - line
    column = max(sheets, key=len)
    out = many.copy()
    for sheet in sheets:
        if sheet is column:
            continue
        if np.abs(points[sheet, 0]).max() < NEAR and off[sheet, 1].max() < -UNDER:
            out[sheet] = CHEST
            continue
        out[sheet] = many[sheet][np.linalg.norm(off[sheet], axis=1).argmin()]
    return out


def called(number: int) -> str:
    """What the rig calls a vertebra. Those of the hips are one with them."""
    return HIPS if number > LAST else f"back.{number}"


def broken(bones: Mapping[str, Bone], skull: int, told: tailor.Backbone) -> dict[str, Bone]:
    """The same bones with the trunk broken at every joint of the back and the neck, and at the skull, whose corners are the last so many of it."""
    whole = bones[HIPS]
    trunk = len(whole.points) - skull
    head = np.arange(len(whole.points)) >= trunk
    column, faces = hang.cut(whole.points, whole.faces, ~head)
    number = np.full(len(whole.points), 0)
    number[~head] = np.minimum(bone_of(column, arms.pieces(column, faces), told), LAST + 1)
    out: dict[str, Bone] = {}
    for one in range(LAST + 1, 0, -1):
        own, name = hang.cut(whole.points, whole.faces, number == one), called(one)
        if one > LAST:
            out[name] = Bone(*own, whole.rest, name)
        else:
            out[name] = Bone(*own, whole.rest, name, np.stack([between(told, one + 1), between(told, one)]), called(one + 1))
    own = hang.cut(whole.points, whole.faces, number == 0)
    snout = own[0][own[0][:, 2].argmax()]
    out[HEAD] = Bone(*own, whole.rest, HEAD, np.stack([between(told, 1), snout]), called(1))
    others = {name: replace(one, by=name) if name.startswith("tail.") else one for name, one in bones.items() if name != HIPS}
    return out | {name: replace(one, after=called(CHEST)) if name == "blade" else one for name, one in others.items()}


# The neck, which was bent in the scanner as the tail was.


def across_of(skull: Array) -> Array:
    """The line across a skull, towards the animal's right side, by the plane it is its own mirror image in."""
    turn, _, _ = mend.mirrored(skull[::TENTH], float(skull[:, 0].mean()), ROUNDS)
    # A mirror leaves all as it is but the way through it, which it turns about.
    out: Array = np.linalg.svd(np.eye(3) - turn)[0][:, 0]
    return out if out @ RIGHT > 0.0 else -out


def ends_of(bone: Bone) -> Array:
    """Where a bone of the middle begins and ends as it lay in the scan, with the trunk level and the hips' middle at nought."""
    assert bone.ends is not None
    out: Array = bone.ends @ bone.rest[:3, :3].T + bone.rest[:3, 3]
    return out


def pointing_at(ends: Array) -> Array:
    """How far to the right of straight ahead each of a row of bones points, by its two ends, in degrees."""
    way = ends[:, 1] - ends[:, 0]
    out: Array = np.degrees(np.arctan2(way[:, 2], way[:, 0]))
    return out


def straightened(bones: Mapping[str, Bone], across: Array) -> tuple[dict[str, Array], dict[str, Any]]:
    """What lays the neck and the head straight ahead of the chest, in the straight trunk with the hips' middle at nought; and how they lay.

    Every vertebra of the neck is turned about an upright line through the joint
    behind it until the next joint is straight ahead. The head is turned about
    its own joint, the shortest way, until the line across it is level and
    square to the way ahead.
    """
    names = [called(one) for one in range(CHEST - 1, 0, -1)]
    joints = np.array([ends_of(bones[name]) for name in names])
    turns = -np.diff(np.r_[0.0, pointing_at(joints)])
    laid = dict(zip(names, wave.bent(joints[:, 0], turns), strict=True))
    there, last = bones[HEAD].rest[:3, :3] @ across, ends_of(bones[HEAD])[0]
    by = Rotation.align_vectors(np.array([[0.0, 0.0, 1.0]]), there[None])[0].as_matrix()
    at = laid[names[-1]][:3, :3] @ last + laid[names[-1]][:3, 3]
    laid[HEAD] = hang.matrix(by, at - by @ last)
    back = pointing_at(np.array([ends_of(bones[called(one)]) for one in range(LAST, CHEST - 1, -1)]))
    return laid, {"head": float(np.degrees(np.arctan2(-there[0], there[2]))), "tipped": float(np.degrees(np.arcsin(-there[1]))), "joint": float(np.abs(turns).max()), "skull": mend.angle(laid[names[-1]][:3, :3].T @ by), "back": float(np.abs(back).max())}


# The walk.


@dataclass(frozen=True)
class Base:
    """The scanned animal as the walk asks for it: its limbs, how their joints were seen to turn, and the bones of its middle."""

    front: Scanned
    back: Scanned
    low: Array
    high: Array
    ranges: tuple[Array, Array]
    bones: dict[str, Bone]
    # What lays the bones of the neck straight before anything swings.
    laid: Mapping[str, Array] = field(default_factory=dict)

    def joint(self, name: str, end: int = 0) -> Array:
        """Where a bone of the middle begins or ends as it lay in the scan, with the trunk level and the hips' middle at nought."""
        out: Array = ends_of(self.bones[name])[end]
        return out

    def begins(self, name: str) -> Array:
        """Where a bone of the middle begins once the neck is straight."""
        by = self.laid.get(name, np.eye(4))
        out: Array = by[:3, :3] @ self.joint(name) + by[:3, 3]
        return out

    @property
    def row(self) -> list[str]:
        """The back and the neck from the hips to the head."""
        return [*(called(one) for one in range(LAST, 0, -1)), HEAD]

    @property
    def tail(self) -> list[str]:
        return [name for name in self.bones if name.startswith("tail.")]


def turned(base: Base, hips: Wave, shoulders: Wave, share: float) -> dict[str, float]:
    """How much more each bone of the back and the neck is turned than the one it hangs from."""
    one, other = float(hips.at(share)), float(shoulders.at(share))
    chest = LAST - CHEST + 1
    return dict(zip((HIPS, *base.row), (one, *wave.spread(one, other, chest), *wave.spread(other, 0.0, len(base.row) - chest)), strict=True))


def steps_of(ends: Array) -> Array:
    """The pieces of a straight row, seen from above, by where its joints and its end are from the hips' middle."""
    return np.vstack([ends[:1], np.diff(ends, axis=0)])[:, [0, 2]]


def tail_steps(base: Base) -> Array:
    return steps_of(np.array([base.joint(base.tail[0]), *(base.joint(name, 1) for name in base.tail)]))


def on_line(base: Base, hips: Wave) -> float:
    """How far the shoulders must swing each way for the middle between them to stay on the line the hips go along."""
    chest = LAST - CHEST + 1
    middle = [0.5 * (base.front.shoulder[way] * np.array([1.0, -1.0 if way == 0 else 1.0])).sum() for way in range(3)]
    level = base.bones[HIPS].rest
    steps = steps_of(np.array([*(base.joint(name) for name in base.row[:chest]), level[:3, :3] @ middle + level[:3, 3]]))
    return -(hips.size + chest * wave.back_to_line(steps, hips.size))


def limp(base: Base, held: Mapping[str, Any], hips: Wave) -> Array:
    """Where the ends of the tail's lengths would be at every moment, ahead and to the right, if it only trailed behind hips that swing so."""
    steps, stride = tail_steps(base), float(held["stride"])

    def lead(share: Array) -> Array:
        by = np.radians(hips.at(share))
        return np.column_stack([stride * share + steps[0, 0] * np.cos(by) - steps[0, 1] * np.sin(by), steps[0, 0] * np.sin(by) + steps[0, 1] * np.cos(by)])

    return wave.towed(lead, stride, np.hypot(*steps[1:].T), walk.MOMENTS)


def slid(shoulder: Array, along: float, by: Array) -> tuple[Array, float]:
    """Where a shoulder is that keeps its place along the way the animal goes, on a chest that has been moved, and how far its blade has slid on the chest for it. `shoulder` is its middle place on the straight trunk and `along` how far ahead of that it should be."""
    now, way = by[:3, :3] @ shoulder + by[:3, 3], by[:3, 0]
    far = float((shoulder[0] + along - now[0]) / way[0])
    out: Array = now + far * way
    return out, far


def swung(base: Base, held: Mapping[str, Any], hips: Wave, shoulders: Wave) -> dict[str, Any]:
    """The walk with the middle of the body swinging. The feet are where they were, and the arms and legs are worked out again from where the shoulders and the hips have gone."""
    how = walk.SLIDING
    out: dict[str, Any] = {name: np.array(one) for name, one in held.items() if name.startswith(f"{how}.") or name == "stride"}
    moments = len(held[f"{how}.trunk"])
    for name in (HIPS, *base.row, *base.tail):
        out[f"{how}.{name}"] = np.zeros((moments, 4, 4))
    tail = tail_steps(base)
    joints, slide = out[f"{how}.joints"], out[f"{how}.slide"]
    for k in range(moments):
        straight = held[f"{how}.trunk"][k]
        turns = turned(base, hips, shoulders, k / moments)
        behind = {HIPS: turns[HIPS], **dict.fromkeys(base.tail, wave.back_to_line(tail, turns[HIPS]))}
        moved: dict[str, Array] = {}
        for row in (turns, behind):
            at = [straight[:3, 3], *(straight[:3, :3] @ base.begins(name) + straight[:3, 3] for name in row if name != HIPS)]
            moved |= dict(zip(row, wave.bent(np.array(at), list(row.values())), strict=True))
        for name, by in moved.items():
            out[f"{how}.{name}"][k] = by @ straight @ base.laid.get(name, np.eye(4))
        chest = moved[called(CHEST)]
        for s, (side, way) in enumerate(SIDES.items()):
            across = np.array([1.0, 1.0, way])
            # A left leg is worked out as a right one and seen in a mirror.
            shoulder, _, wrist, hip, _, ankle = held[f"{how}.joints"][s, k]
            here, slide[s, k] = slid(shoulder - [held[f"{how}.slide"][s, k], 0.0, 0.0], float(held[f"{how}.slide"][s, k]), chest)
            there = moved[HIPS][:3, :3] @ hip + moved[HIPS][:3, 3]
            upper, lower, elbow = walk.limbed(here * across, wrist * across, base.front, base.low, base.high, fore.BACK)
            thigh, shank, knee = walk.limbed(there * across, ankle * across, base.back, *base.ranges, fore.AHEAD)
            joints[s, k] = [here, elbow * across, wrist, there, knee * across, ankle]
            # The walk keeps a left bone as its right one's corners in a mirror are carried, and a chest turned to the right is turned so for both blades.
            out[f"{how}.{side}.blade"][k] = walk.placed((chest @ straight)[:3, :3], here)
            for name, one in zip(("RHumerus", "RForearm", "RFemur", "RTibFib"), (upper, lower, thigh, shank), strict=True):
                out[f"{how}.{side}.{name}"][k] = one if way > 0 else MIRROR @ one @ MIRROR
    return out


def firm(base: Base, held: Mapping[str, Any]) -> float:
    """How far the far end of any forearm or shank is from the wrist or the ankle it should be at."""
    most = 0.0
    for s, side in enumerate(SIDES):
        for bone, limb, far in (("RForearm", base.front, 2), ("RTibFib", base.back, 5)):
            at = held[f"{walk.SLIDING}.{side}.{bone}"]
            most = max(most, float(np.abs(at[:, :3, 0] * limb.lower + at[:, :3, 3] - held[f"{walk.SLIDING}.joints"][s, :, far]).max()))
    return most


def thighs(held: Mapping[str, Any], ahead: Array) -> float:
    """How far the right thigh goes in the hips while its foot is down."""
    joints, down = held[f"{walk.SLIDING}.joints"][0], held[f"{walk.SLIDING}.down"][0, :, 1]
    return float(np.ptp(reaching(joints[:, 4] - joints[:, 3], ahead)[down]))


def shoulders_by(part: float, held: Mapping[str, Any], down: float, front: Scanned) -> float:
    """How far a chest swings each way if that alone carries the shoulder such a part of the way the body goes over a planted hand."""
    return math.degrees(math.asin(0.5 * part * float(held["stride"]) * down / walk.across(front)))


def aside(base: Base, held: Mapping[str, Any]) -> dict[str, float]:
    """How far the middle of the chest and the snout go to each side."""
    how = walk.SLIDING
    middle, snout = base.joint(called(CHEST), 1), base.joint(HEAD, 1)
    return {name: float(0.5 * np.ptp((held[f"{how}.{bone}"][:, 2, :3] @ at) + held[f"{how}.{bone}"][:, 2, 3])) for name, bone, at in (("shoulders", called(CHEST), middle), ("snout", HEAD, snout))}


def longest(base: Base, held: Mapping[str, Any]) -> dict[str, float]:
    joints = held[f"{walk.SLIDING}.joints"]
    return {name: float(np.linalg.norm(joints[:, :, far] - joints[:, :, near], axis=2).max() / (limb.upper + limb.lower)) for name, near, far, limb in (("front", 0, 2, base.front), ("back", 3, 5, base.back))}


def quickest(held: Mapping[str, Any]) -> float:
    return walk.quickest({name.removeprefix(f"{walk.SLIDING}."): one for name, one in held.items() if name.startswith(f"{walk.SLIDING}.")})


def in_walk(base: Base, held: Mapping[str, Any], now: Mapping[str, Any], tried: Mapping[str, tuple[Wave, Mapping[str, Any]]], recorded: Sequence[float]) -> dict[str, Any]:
    """What the straight walk and the bent one come to."""
    how = walk.SLIDING
    ahead, before = now[f"{how}.trunk"][:, :3, 0], held[f"{how}.trunk"][:, :3, 0]
    return {
        "slide": {"straight": float(np.ptp(held[f"{how}.slide"][0])), **{name: float(np.ptp(one[f"{how}.slide"][0])) for name, (_, one) in tried.items()}},
        "aside": aside(base, now), "thigh": {"recorded": list(recorded), "straight": thighs(held, before), "bent": thighs(now, ahead)},
        "longest": {"straight": longest(base, held), "bent": longest(base, now)}, "turns": {"straight": quickest(held), "bent": quickest(now)}, "firm": firm(base, now),
    }  # fmt: skip


def tail_ends(base: Base, held: Mapping[str, Any]) -> Array:
    """Where the root of the tail and the far end of each of its lengths are at every moment, ahead and to the right."""
    asked = [(base.tail[0], 0), *((name, 1) for name in base.tail)]
    where = [held[f"{walk.SLIDING}.{name}"] for name, _ in asked]
    return np.stack([one[:, :3, :3] @ base.joint(name, end) + one[:, :3, 3] for one, (name, end) in zip(where, asked, strict=True)], axis=1)[:, :, [0, 2]]


def in_tail(base: Base, held: Mapping[str, Any], now: Mapping[str, Any], hips: Wave) -> dict[str, Any]:
    """What the tail does, and what it would do if it only trailed or were stiff."""
    share = np.arange(walk.MOMENTS) / walk.MOMENTS
    out: dict[str, Any] = {}
    straight = wave.headings(np.cumsum(tail_steps(base), axis=0)[None])
    for name, ends in (("used", tail_ends(base, now)), ("limp", limp(base, held, hips))):
        turn = np.column_stack([hips.at(share), wave.headings(ends) - straight])
        sway = 0.5 * np.ptp(ends[:, :, 1], axis=0)
        out[name] = {"tip": float(sway[-1]), "most": float(sway.max()), "joint": float(np.abs(np.diff(turn, axis=1)).max())}
    far = tail_steps(base).sum(axis=0)
    out["stiff"] = {"tip": float(np.hypot(*far) * math.sin(math.radians(hips.size))), "joint": 0.0}
    toes = now[f"{walk.SLIDING}.right.toes"][:, 2, 3]
    return {**out, "apart": float(2.0 * np.median(toes)), "long": float(np.hypot(*tail_steps(base)[1:].T).sum())}


def bend(hips: Wave, tried: Mapping[str, tuple[Wave, Any]]) -> dict[str, Any]:
    """How far the trunk bends, left and right together."""
    joints = LAST - CHEST + 1
    # A row bent evenly points, at the middle of each of its halves, a quarter of the way in from each end.
    each = {name: 2.0 * float(np.hypot(*(hips.parts - one.parts))) for name, (one, _) in tried.items()}
    return {**each, "halves": 0.5 * each["middle"], "joint": 0.5 * each["middle"] / joints, "joints": joints, "published": SOURCES["bends"]["degrees"]}


# The scan.


def tail_of(path: Path) -> back_there.Tail:
    """The tail put back as Bones V44 found it, from what that study wrote."""
    with np.load(path) as film:
        names, length, turns, moves, fronts = [str(one) for one in film["names"]], film["length"], film["turns"], film["moves"], film["fronts"].astype(float)
    joints = {name: back_there.Joint(Put(turn, move, 1.0), {}) for name, turn, move in zip(names, turns, moves, strict=True)}
    return back_there.Tail(joints, {name: np.flatnonzero(length == n) for n, name in enumerate(names)}, joints[names[0]].put.of(fronts[:1])[0] - fronts[0])


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--scan", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--joined", type=Path, default=hang.JOINED, help="the alligator's skin tools/bones_coat_join.py made")
    parser.add_argument("--walk", type=Path, default=hang.WALK, help="the walk tools/bones_four.py wrote")
    parser.add_argument("--tail", type=Path, default=back_there.FILM, help="the tail tools/bones_tail_back.py put back")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skin, its shares and its bones are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    steps, whole, _ = gator.opened(args.steps)
    lasts = lasting(args.steps)
    seen = swings(steps, lasts)
    full = swing(whole, lasts[whole.trial], gator.in_the_air(whole, steps))
    hips, told = asked(seen, full)
    meshes = walk.opened(args.scan)
    with np.load(args.joined) as one, np.load(args.walk) as two:
        made, held = {name: one[name] for name in one.files}, {name: two[name] for name in two.files}
    if str(made["sha256"]) != arms.SCAN["sha256"]:
        fail("the skin was made of another scan")
    four, arm = (json.loads(path.read_text(encoding="utf-8")) for path in (FOUR, FORE))
    (front, _), back = arms.fitted(meshes), walk.hind_leg(meshes)
    bones, _ = hang.bones_of(meshes, front, back, (made["points"], coat.halved(made["faces"])), tail_of(args.tail))
    hang.as_walked(bones, held)
    skull = sum(len(meshes[name].points) for name in SKULL)
    column = np.concatenate([bones[HIPS].points[:-skull], *(one.points for name, one in bones.items() if name.startswith("tail."))])
    pieces = broken(bones, skull, tailor.backbone(column, 1.0, 1))
    laid, neck = straightened(pieces, across_of(bones[HIPS].points[-skull:]))
    base = Base(front, back, np.array(arm["base"]["low"]), np.array(arm["base"]["high"]), (np.array(four["ranges"]["low"]), np.array(four["ranges"]["high"])), pieces, laid)
    part, give, down = SOURCES["xray"]["backbone"], SOURCES["xray"]["give"], four["stride"]["front"]["down"]
    sizes = {name: shoulders_by(one, held, down, front) for name, one in (("least", part - give), ("middle", part), ("most", part + give))}
    tried = {name: (hips.later(walk.AFTER, size), swung(base, held, hips, hips.later(walk.AFTER, size))) for name, size in sizes.items()}
    now = tried["middle"][1]
    ends = {"RHumerus": (front.shoulder, front.elbow), "RForearm": (front.elbow, front.wrist), "RFemur": (back.shoulder, back.elbow)}
    strung, skin = back_there.walked(base.bones, made, now, ends, {**hang.WRUNG, "RHumerus": called(CHEST)})
    result: dict[str, Any] = {
        "hips": {"steps": [len(seen), len(steps)], **told},
        "shoulders": {"by": [one.size for one, _ in tried.values()], "peak": tried["middle"][0].peak, "on line": on_line(base, hips)},
        "neck": neck,
        "bend": bend(hips, tried),
        "walk": in_walk(base, held, now, tried, recorded_thighs(steps)),
        "tail": in_tail(base, held, now, hips),
        "skin": {"straight": json.loads(BEFORE.read_text(encoding="utf-8"))["walk"], "bent": skin},
    }
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    walked = result["walk"]
    line = (
        f"bones wave: living alligators' hips swing {hips.size:.1f} degrees each way, and {sum(one['nearer'] for one in told['animals'].values())} of {sum(one['steps'] for one in told['animals'].values())} steps are nearer the other animals' wave than none"
        f"; with it the shoulder blade slides {walked['slide']['middle']:.0f} mm where it slid {walked['slide']['straight']:.0f}, and the tail sways {result['tail']['used']['most']:.0f} mm"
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
    heads, tails, parents = hang.jointed(base.bones, strung.names)
    solid, triangles, of = hang.skeleton(base.bones)
    dotted: dict[str, Any] = {"bones.points": solid, "bones.faces": triangles, "bones.whose": of}
    # The recorded steps, one after another, for the chart: whose each moment is, when it is in the stride and which way the hips point. The last is the one with the foot in the air as well.
    every = [*seen, full]
    dotted |= {"steps.animal": np.array([one.animal for one in every]), "steps.whose": np.repeat(np.arange(len(every)), [len(one.share) for one in every]), "steps.share": np.concatenate([one.share for one in every]), "steps.hips": np.concatenate([one.hips for one in every])}
    np.savez_compressed(args.film, **dotted, heads=heads, tails=tails, parents=parents, points=strung.points, faces=made["faces"], shares=strung.shares.astype(np.float32), names=np.array(strung.names), moves=strung.moves, stride=held["stride"], sole=np.array(0.0))
    print(line)


if __name__ == "__main__":
    main()
