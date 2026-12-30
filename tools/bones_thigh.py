"""Play a living alligator's recorded stride on the scanned alligator's hip, beside the thigh of Alligator V7.

    build/env/.venv/bin/python -I tools/bones_thigh.py --steps osim_analysis.zip --built build

Alligator V7 set the scanned thigh by the mean of three published angles, and
read them wrongly, as `docs/bones/v35` shows. Its thigh went back through the
air by the same poses played backward. Iijima, Blob and Hutchinson (2025)
recorded one step of the same animal with its swing, joint by joint, and give
the bones it was fitted with.

So no angle is read here. The recorded animal's pelvis is laid on the scanned
one's and its thigh bone on the scanned one's, and the recorded pose goes over
with them. Then V7's own figures are asked again in the new poses: how the
thigh hangs, how near it comes to the pelvis, and what the two muscles that
pull it back to the tail do.

`--built` is the folder with the builds of Alligator V4 and V7 in it. V7's
poses are read as it published them, and its figures have to come out again
before any new one is believed.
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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_gator as gator
import numpy as np
from bones import laid, simm
from bones.legs import ALLIGATOR
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from gator import carry, landmarks, sections
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v38"
OUT = ROOT / "docs" / "bones" / "v38" / "thigh.json"
FILM = ROOT / "build" / "bones" / "v38" / "stride.npz"
V7 = ROOT / "docs" / "alligator-v7"
RECORDED, OLD = "recorded", "v7"
WAYS = (OLD, RECORDED)
# The scan's file runs to the tail, and is a mirror image of the animal. This gives the animal as it is: ahead, to its left, up.
SCAN = np.diag([-1.0, 1.0, 1.0])
# The recorded body's own axes, told the same way.
BODY = np.array([gator.BODY_AXES[:, 0], -gator.BODY_AXES[:, 2], gator.BODY_AXES[:, 1]])
# How far ahead of its end, in millimetres, the scanned trunk is taken for its pelvis.
PELVIS = 85.0
# What share of the pairs count when a bone is laid on another, and what else it might have been.
KEEP, KEEPS = 0.8, (0.5, 0.65, 0.95)
# The time the foot is down, by twentieths.
POINTS = 21
MUSCLES = {"brevis": 12, "longus": 11}
INSERTED = {"longus": "01", "brevis": "09"}
# Which of V7's 41 poses its muscles are worked out in again, and how near its published figures they have to come, in hundredths and in millimetres.
AGAIN, AGAIN_WITHIN = (0, 10, 20, 30, 40), 0.02
AGREES, WRITTEN = 6e-3, 4
# How far behind the hip and ahead of it, in millimetres, the drawn bones and muscles go.
BEHIND, AHEAD = 150.0, 60.0
JOBS = 8

ABOUT = {
    "units": "degrees, millimetres and hundredths; through: by twentieths of the time the foot is down",
    "stride": "the recorded stride: its moments in the air and on the ground, how long the record is and how long the whole stride took, and closes, how far the thigh is turned between its last moment and its first",
    "laid": "the recorded animal's bones on the scanned one's. size: how many times as large they were made. off: how far a point of theirs is from the nearest of the scan's, the middle one, and off_most, what nine in ten are within. hip, other_hip, head, knee: how far the recorded model's joints, which were not used, are from the centres Alligator V7 fitted to the scan. hinge: how far its knee's axis is turned from the one fitted. shin: how far the recorded shin, which was not used either, folds from the way the laid bone says, the middle moment, and shin_most the most. moved_by_choice: the most a pose turns if another share of the pairs counts",
    "low": "how far the thigh points below the pelvis's level", "back": "how far it points back of straight out to the side", "fold": "which way the knee folds, turned about the thigh from as nearly straight down as it can be, toward the tail",
    "turned": "how far V7's thigh is turned from the recorded one, all told. pointed: how far the way it runs is off",
    "others": "the same animal's other recorded steps at the same share of the time down. apart: how far two of them are turned from each other, the middle of all pairs. stride: how far each is from the stride played here. v7: how far each, that one too, is from V7's thigh",
    "steps": "low, back and fold for each of those steps",
    "gap": "from the thigh bone to the nearest point of the trunk's bones, the least and the most",
    "muscle": "for each of the two muscles, what it is changed by from the scan's own pose, in hundredths: its length along its middle, and its section near the hip. The least and the most; through, the length by twentieths",
    "faces": "at each muscle's place on the thigh, how far the way the bone's surface faces is from the way to the muscle's first hold on the tail: the least and the most",
    "supposed": "that the head of the thigh stays in the middle of its socket; the muscles' shapes, how they follow and where they hold, which are Alligator V7's; the tail's bend, which is Alligator V4's and goes back while the foot is in the air",
}  # fmt: skip


def fail(message: str) -> None:
    raise SystemExit(f"bones thigh: {message}")


# The scan.


@dataclass(frozen=True)
class Scan:
    """The scanned bones as the animal is, ahead, to its left and up in millimetres, with the centres and axes V7 fitted to them."""

    trunk: Array
    thigh: Array
    socket: Array
    other: Array
    head: Array
    knee: Array
    # Ahead, down and to the left.
    pelvis: Array
    # Along the bone to the knee, the way the knee folds, and its hinge.
    axes: Array


def scanned(built: Path) -> Scan:
    """The scanned trunk and right thigh. Refused if what is fitted to them is not what V7 published."""
    with np.load(built / "alligator-v7" / "assets" / "bone-Torso.npz") as opened:
        trunk, faces = opened["frames"][0].astype(float), opened["f"]
    with np.load(built / "alligator-v7" / "assets" / "rest-RFemur.npz") as opened:
        thighs = opened["frames"][0].astype(float)
    fit = landmarks.fitted(trunk, faces, thighs)
    said = json.loads((V7 / "landmarks.json").read_text(encoding="utf-8"))
    for mine, theirs in (("socket_r", "socket_right"), ("socket_l", "socket_left"), ("head", "femoral_head"), ("knee", "condylar_cylinder")):
        if math.dist(fit[mine]["centre"], said[theirs]["centre"]) > 1e-3:
            fail(f"the {mine} fitted to these bones is not where Alligator V7 has it")
    frames = fit["frames"]
    return Scan(
        trunk @ SCAN, thighs[thighs[:, 1] < 0.0] @ SCAN, SCAN @ fit["socket_r"]["centre"], SCAN @ fit["socket_l"]["centre"], SCAN @ fit["head"]["centre"], SCAN @ fit["knee"]["centre"],
        frames["pelvis"][:3, :3], frames["femur"][:3, :3],
    )  # fmt: skip


# The recording.


@dataclass(frozen=True)
class Bones:
    """The recorded animal's pelvis and thigh bone in millimetres, each in its own body's axes, with the model's joints."""

    pelvis: Array
    hip: Array
    thigh: Array
    knee: Array
    hinge: Array


def bones_of(step: gator.Step, shapes: Mapping[str, Array]) -> Bones:
    """Told ahead, to the left and up for the pelvis, whose right hip is given, and from the hip for the thigh."""
    world = simm.placed(step.theirs, {name: float(row[0]) for name, row in step.asked.items()})
    from_thigh = np.linalg.inv(world[gator.THIGH])
    lower, shank = from_thigh @ world["Thigh_distal"], from_thigh @ world[gator.SHANK]
    parts = [shapes[f"bone.{gator.THIGH}.Femur_proximal.obj.points"], simm.moved(shapes["bone.Thigh_distal.femur_distal.obj.points"], lower)]
    hip = np.linalg.inv(world[ALLIGATOR.body]) @ world[gator.THIGH]
    # The hinge is what a small bend of the knee turns about, told so that the shin comes out of the thigh's line by turning about it.
    knee = ALLIGATOR.fold[1]
    bent = simm.placed(step.theirs, {name: float(row[0]) + (1.0 if name == knee else 0.0) for name, row in step.asked.items()})
    turn = (from_thigh @ bent[gator.SHANK])[:3, :3] @ shank[:3, :3].T
    hinge = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    if float(np.linalg.norm(hinge)) < 1e-6:
        fail("the recorded knee has no hinge")
    ankle = (from_thigh @ world[gator.FOOT])[:3, 3]
    hinge *= np.sign(hinge @ np.cross(shank[:3, 3], ankle - shank[:3, 3])) / np.linalg.norm(hinge)
    return Bones(1e3 * shapes[f"bone.{ALLIGATOR.body}.pelvis.obj.points"] @ BODY.T, 1e3 * BODY @ hip[:3, 3], 1e3 * np.vstack(parts), 1e3 * shank[:3, 3], hinge)


def turns_of(step: gator.Step) -> Array:
    """How the recorded thigh is turned in the recorded pelvis, told ahead, to the left and up, at every moment."""
    out = []
    for k in range(len(step.times)):
        world = simm.placed(step.theirs, {name: float(row[k]) for name, row in step.asked.items()})
        out.append(BODY @ world[ALLIGATOR.body][:3, :3].T @ world[gator.THIGH][:3, :3])
    return np.array(out)


def limbs(step: gator.Step) -> tuple[Array, Array]:
    """The ways from the recorded hip to the knee and from the knee to the ankle in the recorded pelvis, told ahead, to the left and up, at every moment."""
    out = []
    for k in range(len(step.times)):
        world = simm.placed(step.theirs, {name: float(row[k]) for name, row in step.asked.items()})
        hip, knee, ankle = (world[name][:3, 3] for name in (gator.THIGH, gator.SHANK, gator.FOOT))
        turn = BODY @ world[ALLIGATOR.body][:3, :3].T
        out.append((turn @ (knee - hip), turn @ (ankle - knee)))
    return np.array([one for one, _ in out]), np.array([one for _, one in out])


def whole_stride(path: Path, trial: str) -> float:
    """How long the stride took, in seconds."""
    with zipfile.ZipFile(path) as archive:
        rows = csv.DictReader(io.StringIO(archive.read(f"{gator.FOLDER}/stride_gait.csv").decode("utf-8-sig")))
        return next(float(row["stride_duration_s"]) for row in rows if row["trial"] == trial)


# One on the other.


def laid_on(bones: Bones, scan: Scan, keep: float = KEEP) -> tuple[laid.Laid, laid.Laid]:
    """The recorded pelvis on the scanned one and the recorded thigh on the scanned one. The scan's fitted centres give the first guess and nothing more."""
    end = float(scan.trunk[:, 0].min())
    near = scan.trunk[scan.trunk[:, 0] < end + PELVIS]
    size = float(np.linalg.norm(scan.knee - scan.head) / np.linalg.norm(bones.knee))
    pelvis = laid.lay(bones.pelvis, near, laid.Laid(size, np.eye(3), scan.socket - size * bones.hip), keep, both=False)
    # Along the bone first, and then about it until the two hinges agree. Both are told so that the knee folds about them the same way.
    along = laid.toward(bones.knee, scan.knee - scan.head)
    axis, hinge = scan.axes[:, 0], along @ bones.hinge
    flat = hinge - axis * float(axis @ hinge)
    by = math.atan2(float(axis @ np.cross(flat, scan.axes[:, 2])), float(flat @ scan.axes[:, 2]))
    about: Array = Rotation.from_rotvec(by * axis).as_matrix()
    thigh = laid.lay(bones.thigh, scan.thigh, laid.Laid(size, about @ along, scan.head), keep, both=True)
    return pelvis, thigh


def over(turns: Array, pelvis: laid.Laid, thigh: laid.Laid) -> Array:
    """Recorded turns as turns of the scanned thigh from where the scan has it."""
    out: Array = pelvis.turn @ turns @ thigh.turn.T
    return out


def off(bone: laid.Laid, points: Array, onto: Array) -> dict[str, float]:
    far = cKDTree(onto).query(bone.at(points))[0]
    return {"size": bone.size, "off": float(np.median(far)), "off_most": float(np.quantile(far, 0.9))}


def told(bones: Bones, scan: Scan, turns: Array, ways: tuple[Array, Array]) -> tuple[dict[str, Any], laid.Laid, laid.Laid]:
    """How the bones lie on each other, held to what was not used to lay them."""
    pelvis, thigh = laid_on(bones, scan)
    played = over(turns, pelvis, thigh)
    others = [over(turns, *laid_on(bones, scan, keep)) for keep in KEEPS]
    # The recorded shin was not used to lay the thigh bone, so it tells whether the bone is turned right about its own length.
    seen = hanging(ways[0] @ pelvis.turn.T, ways[1] @ pelvis.turn.T, scan)["fold"] - hung(played, scan)["fold"]
    shin = np.abs((seen + 180.0) % 360.0 - 180.0)
    hips = [pelvis.at(bones.hip * [1.0, side, 1.0]) for side in (1.0, -1.0)]
    said: dict[str, Any] = {
        "pelvis": {**off(pelvis, bones.pelvis, scan.trunk), "hip": math.dist(hips[0], scan.socket), "other_hip": math.dist(hips[1], scan.other)},
        "thigh": {**off(thigh, bones.thigh, scan.thigh), "head": math.dist(thigh.at(np.zeros(3)), scan.head), "knee": math.dist(thigh.at(bones.knee), scan.knee), "hinge": math.degrees(math.acos(min(1.0, float(thigh.turn @ bones.hinge @ scan.axes[:, 2])))), "shin": float(np.median(shin)), "shin_most": float(shin.max())},
        "moved_by_choice": max(float(laid.apart(played, one).max()) for one in others),
    }
    return said, pelvis, thigh


# The poses.


def between(turns: Array, at: Array) -> Array:
    """Poses at places between moments that are counted from nought."""
    out: Array = Slerp(np.arange(len(turns)), Rotation.from_matrix(turns))(np.clip(at, 0, len(turns) - 1)).as_matrix()
    return out


def old_poses(scan: Scan) -> Array:
    """V7's right thigh through the time its foot is down, as published."""
    rows = json.loads((V7 / "hip.json").read_text(encoding="utf-8"))["-1"]
    turns: Array = SCAN @ np.array([row["rotation"] for row in rows]) @ SCAN
    moved = np.array([row["translation"] for row in rows]) @ SCAN
    if float(np.abs(scan.socket - turns @ scan.head - moved).max()) > 1e-3:
        fail("Alligator V7's thigh does not keep its head in the middle of its socket")
    return turns


def hung(turns: Array, scan: Scan) -> dict[str, Array]:
    """How the scanned thigh hangs in some poses."""
    return hanging(turns @ scan.axes[:, 0], turns @ scan.axes[:, 1], scan)


def hanging(along: Array, folds: Array, scan: Scan) -> dict[str, Array]:
    """How a thigh hangs that runs one way and whose knee folds another: below level, back of straight out, and which way it folds."""
    ahead, down, left = scan.pelvis.T
    along = along / np.linalg.norm(along, axis=1, keepdims=True)
    straight = down - along * (along @ down)[:, None]
    straight /= np.linalg.norm(straight, axis=1, keepdims=True)
    # Square to the bone and to the way straight down, on the side toward the tail when the bone points out to the right.
    side = np.cross(straight, along)
    return {
        "low": np.degrees(np.arcsin(np.clip(along @ down, -1.0, 1.0))),
        "back": np.degrees(np.arctan2(-(along @ ahead), -(along @ left))),
        "fold": np.degrees(np.arctan2((folds * side).sum(axis=1), (folds * straight).sum(axis=1))),
    }


def moved(turn: Array, points: Array, scan: Scan) -> Array:
    out: Array = (points - scan.head) @ turn.T + scan.socket
    return out


def gaps(turns: Array, scan: Scan) -> Array:
    tree = cKDTree(scan.trunk)
    return np.array([tree.query(moved(turn, scan.thigh, scan))[0].min() for turn in turns])


def eased(share: float) -> float:
    """Where in V4's bend the tail is when so much of the time down is over."""
    return share**2 * (3.0 - 2.0 * share)


def clock(air: int, count: int) -> Array:
    """What share of the time down each moment of the stride is beside. While the foot is in the air it goes back from the end to the start, as V7 plays it."""
    ground = count - air - 1
    return np.array([1.0 - k / air if k < air else (k - air) / ground for k in range(count)])


# The muscles, which are V7's and in its file's own axes.


@dataclass(frozen=True)
class Flesh:
    """What a muscle needs to be carried: V4's shapes through the bend of the tail, and points on the bones it keeps clear of."""

    bellies: Mapping[str, tuple[Array, NDArray[np.int32]]]
    still: Array
    thigh: Array


def flesh(built: Path) -> Flesh:
    base = built / "alligator-v4" / "assets"
    bellies, still = {}, []
    for group in MUSCLES:
        with np.load(base / f"v4-R Caudofemoralis {group}.npz") as opened:
            bellies[group] = (opened["frames"], opened["f"])
    for name in ("Torso", "Caudal"):
        with np.load(base / f"bone-{name}.npz") as opened:
            points, faces = opened["frames"][0].astype(float), opened["f"]
        # As V7 has it: what is near the hip.
        still.append(sections.samples(points, faces[points[faces, 0].min(axis=1) < 40.0]))
    with np.load(base / "bone-RFemur.npz") as opened:
        points = sections.samples(opened["frames"][0].astype(float), opened["f"])
    return Flesh(bellies, np.vstack(still), points[points[:, 1] < 0.0])


HELD: list[Flesh] = []


def hold(built: Path) -> None:
    HELD[:] = [flesh(built)]


def carried(job: tuple[Array, Array, float]) -> dict[str, Any]:
    """Both muscles with the thigh in one pose: their shapes, and what their length and their section near the hip are changed by, in hundredths."""
    turn, shift, bend = job
    held, out = HELD[0], {}
    points = np.vstack([held.still, held.thigh @ turn.T + shift])
    for group, ring in MUSCLES.items():
        frames, faces = held.bellies[group]
        rest = sections.frame({"frames": frames}, 0.0)
        shape, _ = carry.carried(sections.frame({"frames": frames}, bend), faces, group == "brevis", turn, shift, cKDTree(points), sections.volume(rest, faces))
        if group == "brevis":
            points = np.vstack([points, sections.samples(shape, faces)])
        (was, wide), (long, now) = sections.measure(rest), sections.measure(shape)
        out[group] = {"shape": shape, "length": 100.0 * (long / was - 1.0), "section": 100.0 * (now[ring] / wide[ring] - 1.0)}
    return out


def jobs_of(turns: Array, shares: Array, scan: Scan) -> list[tuple[Array, Array, float]]:
    return [(SCAN @ turn @ SCAN, SCAN @ (scan.socket - turn @ scan.head), eased(float(share))) for turn, share in zip(turns, shares, strict=True)]


def as_published(again: Sequence[Mapping[str, Any]], rows: Mapping[str, Any]) -> None:
    """Refuse to go on unless V7's own figures come out again."""
    for k, got in zip(AGAIN, again, strict=True):
        for group in MUSCLES:
            was = rows[f"R Caudofemoralis {group}"][OLD][k]
            for mine, theirs in (("length", "length_change_pct"), ("section", "area_change_pct")):
                if abs(got[group][mine] - was[theirs]) > AGAIN_WITHIN:
                    fail(f"Alligator V7's {group} at pose {k + 1} comes out {got[group][mine]:.2f} and not the {was[theirs]:.2f} it published for its {mine}")


def facing(turns: Array, scan: Scan) -> dict[str, Array]:
    """At each muscle's place on the thigh, the angle between the way the bone faces and the way to the muscle's first hold on the tail."""
    marks = json.loads((V7 / "anchors.json").read_text(encoding="utf-8"))[OLD]
    ways = json.loads((V7 / "frames.json").read_text(encoding="utf-8"))["insertions_right"]
    spot = {row["id"][:2]: SCAN @ np.array(row["anchor_mm"]) for row in marks}
    out = {}
    for group, mark in INSERTED.items():
        there = moved_all(turns, spot[mark], scan)
        pull = spot["02"] - there
        faces = turns @ (SCAN @ np.array(ways[mark][OLD]["outward"]))
        out[group] = np.degrees(np.arccos(np.clip((faces * pull).sum(axis=1) / np.linalg.norm(pull, axis=1), -1.0, 1.0)))
    return out


def moved_all(turns: Array, point: Array, scan: Scan) -> Array:
    """One point of the thigh in every pose."""
    out: Array = turns @ (point - scan.head) + scan.socket
    return out


# The answer.


def ends(rows: Array | Sequence[float]) -> list[float]:
    return [float(np.min(rows)), float(np.max(rows))]


def others_of(own: Array, steps: Sequence[Array], old: Array) -> dict[str, Any]:
    """How alike the animal's steps are, at twenty-one places of the time down, and how far V7 is from them."""
    pairs = [laid.apart(steps[a], steps[b]) for a in range(len(steps)) for b in range(a)]
    return {
        "steps": len(steps), "apart": float(np.median(pairs)), "stride": float(np.median([laid.apart(own, one) for one in steps])),
        "v7": float(np.median([laid.apart(old, one) for one in (own, *steps)])), "v7_least": min(float(np.median(laid.apart(old, one))) for one in (own, *steps)),
    }  # fmt: skip


def answered(scan: Scan, played: Array, air: int, old: Array, steps: Mapping[str, Array], bellies: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every figure of the table that needs no recording."""
    down = np.linspace(0.0, 1.0, POINTS)
    own, was = between(played[air:], down * (len(played) - air - 1)), between(old, down * (len(old) - 1))
    mine, theirs, flying = hung(own, scan), hung(was, scan), hung(played[:air], scan)
    turned = laid.apart(own, was)
    rest = {name: between(one, down * (len(one) - 1)) for name, one in steps.items()}
    pointed = np.degrees(np.arccos(np.clip(((own @ scan.axes[:, 0]) * (was @ scan.axes[:, 0])).sum(axis=1), -1.0, 1.0)))
    published = json.loads((V7 / "deformation.json").read_text(encoding="utf-8"))
    near = {RECORDED: gaps(played, scan), OLD: gaps(old, scan)}
    faces = {RECORDED: facing(played, scan), OLD: facing(old, scan)}

    def through(rows: Sequence[float]) -> list[float]:
        return list(np.interp(down * (len(rows) - 1), np.arange(len(rows)), rows))

    lengths = {group: {OLD: through([row["length_change_pct"] for row in published[f"R Caudofemoralis {group}"][OLD]]), RECORDED: through([one[group]["length"] for one in bellies[air:]])} for group in MUSCLES}
    return {
        **{name: {OLD: theirs[name].tolist(), RECORDED: mine[name].tolist(), "air": flying[name].tolist()} for name in ("low", "back", "fold")},
        "turned": {"middle": float(np.median(turned)), "most": float(turned.max()), "through": turned.tolist()},
        "pointed": {"middle": float(np.median(pointed)), "most": float(pointed.max()), "through": pointed.tolist()},
        "others": others_of(own, list(rest.values()), was),
        "steps": {name: {key: row.tolist() for key, row in hung(one, scan).items()} for name, one in rest.items()},
        "gap": {OLD: ends(near[OLD]), RECORDED: ends(near[RECORDED]), "least_at": int(near[RECORDED].argmin())},
        "muscle": {
            group: {
                what: {OLD: ends([row[key] for row in published[f"R Caudofemoralis {group}"][OLD]]), "ground": ends([one[group][what] for one in bellies[air:]]), "air": ends([one[group][what] for one in bellies[:air]])}
                for what, key in (("length", "length_change_pct"), ("section", "area_change_pct"))
            }
            | {"through": lengths[group]}
            for group in MUSCLES
        },
        "faces": {group: {OLD: ends(faces[OLD][group]), RECORDED: ends(faces[RECORDED][group][air:]), "air": ends(faces[RECORDED][group][:air])} for group in MUSCLES},
    }


def cropped(frames: Array, faces: NDArray[np.int32], scan: Scan) -> tuple[Array, NDArray[np.int64]]:
    """The part of a shape near the hip, by where its corners are at the first moment, and with its faces turned the way out again after the mirror."""
    x = frames[0][:, 0] - scan.socket[0]
    near = (x > -BEHIND) & (x < AHEAD)
    new = np.cumsum(near) - 1
    kept = faces[near[faces].all(axis=1)]
    return frames[:, near].astype(np.float32), new[kept][:, ::-1]


def drawn(built: Path, scan: Scan, played: Array, air: int, old: Array, bellies: Sequence[Mapping[str, Any]]) -> dict[str, Array]:
    """What the picture tool draws: both thighs and their muscles moment by moment, V7's at the same share of the time down."""
    shares = clock(air, len(played))
    assets = built / "alligator-v7" / "assets"
    published = json.loads((V7 / "deformation.json").read_text(encoding="utf-8"))
    with np.load(assets / "rest-RFemur.npz") as opened:
        points, faces = opened["frames"][0].astype(float), opened["f"]
    right = points[:, 1] < 0.0
    new = np.cumsum(right) - 1
    out: dict[str, Any] = {
        "air": np.array(air), "share": shares, "socket": scan.socket, "head": scan.head, "knee": scan.knee, "folds": scan.axes[:, 1],
        "thigh.points": scan.thigh, "thigh.faces": new[faces[right[faces].all(axis=1)]][:, ::-1],
        f"{RECORDED}.turn": played, f"{OLD}.turn": between(old, shares * (len(old) - 1)),
    }  # fmt: skip
    for way in WAYS:
        out[f"{way}.fold"] = hung(out[f"{way}.turn"], scan)["fold"]
    for name, file in (("trunk", "bone-Torso.npz"), ("tail", "bone-Caudal.npz")):
        with np.load(assets / file) as opened:
            rows, faces = opened["frames"].astype(float), opened["f"]
        bends = [eased(float(share)) for share in shares] if len(rows) > 1 else [0.0]
        out[f"{name}.points"], out[f"{name}.faces"] = cropped(np.array([sections.frame({"frames": rows}, bend) for bend in bends]) @ SCAN, faces, scan)
    for group in MUSCLES:
        with np.load(assets / f"v7-R Caudofemoralis {group}.npz") as opened:
            rows, faces = opened["frames"].astype(float), opened["f"]
        was = np.array([sections.frame({"frames": rows}, float(share)) for share in shares]) @ SCAN
        now = np.array([one[group]["shape"] for one in bellies]) @ SCAN
        # Cut together, so that both have the same corners.
        both, kept = cropped(np.concatenate([was, now]), faces, scan)
        out[f"{OLD}.{group}"], out[f"{RECORDED}.{group}"], out[f"{group}.faces"] = both[: len(was)], both[len(was) :], kept
        long = [row["length_change_pct"] for row in published[f"R Caudofemoralis {group}"][OLD]]
        out[f"{OLD}.{group}.length"] = np.interp(shares * (len(long) - 1), np.arange(len(long)), long)
        out[f"{RECORDED}.{group}.length"] = np.array([one[group]["length"] for one in bellies])
    return out


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--built", type=Path, required=True, help="the folder that holds alligator-v4 and alligator-v7 as built")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the stride is written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    steps, whole, shapes = gator.opened(args.steps)
    air, scan = gator.in_the_air(whole, steps), scanned(args.built)
    turns = turns_of(whole)
    lies, pelvis, thigh = told(bones_of(whole, shapes), scan, turns, limbs(whole))
    played, old = over(turns, pelvis, thigh), old_poses(scan)
    rest = {step.trial: over(turns_of(step), pelvis, thigh) for step in steps if step.animal == whole.animal and step.trial != whole.trial}
    asked = jobs_of(old[list(AGAIN)], np.array(AGAIN) / (len(old) - 1), scan) + jobs_of(played, clock(air, len(played)), scan)
    with ProcessPoolExecutor(args.jobs, initializer=hold, initargs=(args.built,)) as pool:
        bellies = list(pool.map(carried, asked))
    as_published(bellies[: len(AGAIN)], json.loads((V7 / "deformation.json").read_text(encoding="utf-8")))
    bellies = bellies[len(AGAIN) :]
    result: dict[str, Any] = {
        "stride": {
            "trial": whole.trial, "animal": whole.animal, "kilograms": whole.weight, "moments": {"air": air, "ground": len(played) - air},
            "seconds": float(whole.times[-1] - whole.times[0]), "whole_seconds": whole_stride(args.steps, whole.trial), "closes": float(laid.apart(played[-1], played[0])),
        },
        "laid": lies,
        **answered(scan, played, air, old, rest, bellies),
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": {"alligator": gator.SOURCE}, **tidy(result, WRITTEN)}
    line = f"bones thigh: V7's thigh is turned {result['turned']['middle']:.0f} degrees from the recorded one at the middle of the time down and {result['turned']['most']:.0f} at the most; the animal's own steps are {result['others']['apart']:.0f} apart"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **drawn(args.built, scan, played, air, old, bellies))  # type: ignore[arg-type]
    print(line)


if __name__ == "__main__":
    main()
