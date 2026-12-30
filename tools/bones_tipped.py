"""Ask what the published angles of living alligators' limbs mean, by holding them against the same steps recorded in full.

    build/env/.venv/bin/python -I tools/bones_tipped.py --angles "Tables A3-12_limb joint angles.xlsx" \\
        --sizes "Tables A1-2_body size speed and stride parameters.xlsx" --steps osim_analysis.zip

Iijima and others (2021) give three angles of the upper bone of the front and
of the back leg through the time the foot is down. This project's seventh
alligator read them as three turns, one after another. The same authors'
later deposit has the back legs of the same steps joint by joint. Here both
readings of `tools/bones/tipped.py` are held against it.

The front legs were never recorded so. What can be asked of them is how fast
the wrist goes back, since the animals' speeds were taken.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_gator as gator
import numpy as np
from bones import tipped
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from gator import measured
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v35"
OUT = ROOT / "docs" / "bones" / "v35" / "tipped.json"
FILM = ROOT / "build" / "bones" / "v35" / "alligator.npz"
TURNED, TIPPED = "turned", "tipped"
READINGS = (TURNED, TIPPED)
NAMES = ("retraction", "abduction", "rotation")
FRONT, HIND = "front", "hind"
SHEETS = {
    FRONT: ("humerus ret-pro (°)", "humerus abd-add (°)", "humerus lar (°)", "elbow flex-ext (°)"),
    HIND: ("femur ret-pro (°)", "femur abd-add (°)", "femur lar (°)", "knee flex-ext (°)"),
}
SIZES = {FRONT: "forelimb", HIND: "hindlimb"}
CLASSES = ("Small", "Medium", "Large")
# How long the upper bone is, of it and the lower one together. The back leg's is the middle of the recorded ones. The front one's is that of a scanned alligator's bones, end to end, 66.9 mm of 117.7, less a tenth.
UPPER = {HIND: 0.46, FRONT: 0.55}
LIKELY = {HIND: (0.44, 0.50), FRONT: (0.50, 0.60)}
GRAVITY = 9.81
POINTS = 21
# The part of the time down over which a far joint's speed is taken: from a tenth to two thirds, before the heel is far up.
STEADY = slice(2, 14)
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, dict[str, Any]] = {
    "angles": {"doi": "10.6084/m9.figshare.16669747", "file": "Tables A3-12_limb joint angles.xlsx", "bytes": 195032, "md5": measured.MD5},
    "sizes": {"doi": "10.6084/m9.figshare.16669747", "file": "Tables A1-2_body size speed and stride parameters.xlsx", "bytes": 27109, "md5": "ca1ff6cbb93ab34bdf97d6505d92ce76"},
}

ABOUT = {
    "units": "degrees; lengths of the leg from the hip to the ankle, or from the shoulder to the wrist, for places; shares of the time the foot is down",
    "readings": "turned: the three angles are turns, one after another, as docs/alligator-v7 read them. tipped: each is how far one axis of the bone tips from one plane. Both are told by tools/bones/tipped.py. Which way the lower bone folds once it has passed level is not in tipped angles, and is taken as what carries the far joint most evenly",
    "angle": "for each angle of the thigh, how far the recorded leg's own is from the published one, the middle of every moment of every step in both, and how alike they go, where 1 is wholly",
    "ankle": "how far off the ankle is from where the recorded leg has it, with the recorded leg's own lengths: the middle one, and by twentieths of the time the foot is down. knee: the same for the knee. known: the ankle, were the way the shin folds taken from the recording and not worked out. travel: how far the ankle goes back, from its foremost to its hindmost, the middle step's",
    "over": "of the moments at which the angles are known, the share at which the way the shin folds came out as recorded",
    "thigh": "the mean angles of a size of alligator, as docs/alligator-v7 played them, against the mean recorded thigh of the same animals. steps: how many were recorded. played: how many the mean angles are of. whole: how far it is turned from it, all told. bone: how far the way it runs is off. Middle and most over the time down",
    "speed": "how fast the ankle or the wrist goes back under the animal while the foot is flat, as a share of how fast it walked: a quarter of the steps lie below the first number, half below the second and three quarters below the third. likely: the middle one, were the upper bone the least and the greatest share of the leg it is likely to be. recorded: by the recorded legs",
    "path": "where the elbow and the wrist, or the knee and the ankle, are from the shoulder or the hip by the tipped reading: out, back and down, the middle of every step, by twentieths of the time the foot is down",
    "not_measured": "what the authors meant by their angles, which only they can say; any front leg joint by joint",
}


@dataclass(frozen=True)
class Step:
    """One published step: the upper bone's three angles, the bend of the middle joint, and how fast, how large and how long."""

    name: str
    animal: str
    size: str
    angles: Array
    bend: Array
    # In metres a second, metres from the near joint to the far one, and seconds the foot is down. Not a number where the table has none.
    speed: float
    long: float
    lasts: float


@dataclass(frozen=True)
class Seen:
    """The same step recorded in full: the hip, the knee and the ankle, out, back and down from the hip, at the same moments, and the bones' lengths."""

    joints: Array
    upper: float
    lower: float
    moments: NDArray[np.intp]


def fail(message: str) -> None:
    raise SystemExit(f"bones tipped: {message}")


def checked(path: Path, wanted: Mapping[str, Any]) -> dict[str, dict[int, dict[int, Any]]]:
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != wanted["md5"]:
        fail(f"{path.name} is not the table this study read")
    book: dict[str, dict[int, dict[int, Any]]] = measured.workbook(path)
    return book


def steps_of(angles: Mapping[str, Any], sizes: Mapping[str, Any], leg: str) -> list[Step]:
    """Every published step of one leg that has its angles, in the table's order."""
    by = [{trial: [math.nan if one is None else one for one in row] for _, _, trial, row in measured.trials(angles[sheet])} for sheet in SHEETS[leg]]
    out = []
    for _, row in sorted(sizes[SIZES[leg]].items()):
        name = row.get(2)
        # The headings are no step's name either.
        if not all(name in one for one in by):
            continue
        size, animal, _, _, _, speed, against, lasts, share = (row.get(at) for at in range(9))
        speed, against, lasts, share = (one if isinstance(one, float) else math.nan for one in (speed, against, lasts, share))
        curves = np.array([one[name] for one in by]).T
        # The table gives speed against the root of gravity times the leg's length, and so the length.
        out.append(Step(str(name), str(animal), str(size), curves[:, :3], curves[:, 3], speed, speed**2 / (GRAVITY * against**2), lasts * share))
    return out


def seen(step: gator.Step) -> Seen:
    """A recorded right leg at the twenty-one moments the table gives, from its first to its last with the foot down."""
    joints = step.joints @ step.ground[0, :3, :3]
    joints = (joints - joints[:, :1])[:, :3] @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    at = np.linspace(0, len(joints) - 1, POINTS)
    rows = np.array([[[np.interp(at, np.arange(len(joints)), joints[:, joint, way]) for way in range(3)] for joint in range(3)]])[0].transpose(2, 0, 1)
    upper, lower = (float(np.linalg.norm(joints[0, one + 1] - joints[0, one])) for one in (0, 1))
    return Seen(rows, upper, lower, np.round(at).astype(np.intp))


def read(step: Step, how: str, upper: float, lower: float) -> Array:
    """The upper bone's axes by one reading."""
    if how == TURNED:
        return tipped.turned(step.angles)
    return tipped.tipped(step.angles, tipped.smoothest(step.angles, step.bend, upper, lower))


def far_of(step: Step, how: str, upper: float, lower: float) -> tuple[Array, Array]:
    return tipped.limb(read(step, how, upper, lower), step.bend, upper, lower)


def by_turns(axes: Array) -> Array:
    """The three angles of a bone by turns: `turned` the other way about."""
    along, second, third = (axes[..., :, one] for one in range(3))
    out: Array = np.degrees(np.stack([np.arctan2(along[..., 1], along[..., 0]), -np.arcsin(np.clip(along[..., 2], -1.0, 1.0)), np.arctan2(second[..., 2], third[..., 2])], axis=-1))
    return out


def angled(both: Sequence[tuple[Step, Seen]]) -> dict[str, dict[str, Any]]:
    """How far each published angle is from the recorded thigh's own, by each reading."""
    out: dict[str, dict[str, Any]] = {name: {} for name in NAMES}
    own = np.array([tipped.of(one.joints[:, 1], one.joints[:, 2] - one.joints[:, 1]) for _, one in both])
    said = np.array([step.angles for step, _ in both])
    known = np.isfinite(said).all(axis=2)
    for how, got in ((TURNED, by_turns(own)), (TIPPED, tipped.told(own))):
        for n, name in enumerate(NAMES):
            # A turn of 190 degrees is one of 170 the other way.
            gap = (got[known][:, n] - said[known][:, n] + 180.0) % 360.0 - 180.0
            out[name][how] = {"off": float(np.median(np.abs(gap))), "alike": float(np.corrcoef(said[known][:, n] + gap, said[known][:, n])[0, 1])}
    return out


def missed(both: Sequence[tuple[Step, Seen]]) -> dict[str, dict[str, Any]]:
    """How far off the knee and the ankle are by each reading, and how far the ankle goes back."""
    out: dict[str, dict[str, Any]] = {}
    for how in READINGS:
        knees, ankles, travel, right, known = [], [], [], [], []
        for step, one in both:
            axes, long = read(step, how, one.upper, one.lower), one.upper + one.lower
            knee, ankle = tipped.limb(axes, step.bend, one.upper, one.lower)
            knees.append(np.linalg.norm(knee - one.joints[:, 1], axis=1) / long)
            ankles.append(np.linalg.norm(ankle - one.joints[:, 2], axis=1) / long)
            travel.append((np.nanmax(ankle[:, 1]) - np.nanmin(ankle[:, 1])) / long)
            folds = tipped.of(one.joints[:, 1], one.joints[:, 2] - one.joints[:, 1])[:, 2, 2]
            there = np.isfinite(ankles[-1])
            if how == TIPPED:
                sure = tipped.limb(tipped.tipped(step.angles, folds < 0.0), step.bend, one.upper, one.lower)[1]
                known.append(np.linalg.norm(sure - one.joints[:, 2], axis=1) / long)
            right.append((np.signbit(axes[there, 2, 2]) == np.signbit(folds[there])).mean())
        out[how] = {"knee": float(np.nanmedian(knees)), "ankle": float(np.nanmedian(ankles)), "through": [float(one) for one in np.nanmedian(ankles, axis=0)], "travel": float(np.median(travel)), "over": float(np.mean(right))}
        if known:
            out[how]["known"] = float(np.nanmedian(known))
    out["recorded"] = {"travel": float(np.median([np.ptp(one.joints[:, 2, 1]) / (one.upper + one.lower) for _, one in both]))}
    return out


def mean_axes(axes: Array) -> Array:
    """The mean of many bones' axes at each moment, set square again."""
    out = []
    for row in np.nanmean(axes, axis=0):
        left, _, right = np.linalg.svd(row)
        out.append(left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right)
    return np.array(out)


def thighs(both: Sequence[tuple[Step, Seen]], hind: Sequence[Step]) -> dict[str, dict[str, Any]]:
    """The mean angles of each size of alligator, read each way, against the mean recorded thigh of that size."""
    out: dict[str, dict[str, Any]] = {}
    for size in CLASSES:
        true = mean_axes(np.array([tipped.of(one.joints[:, 1], one.joints[:, 2] - one.joints[:, 1]) for step, one in both if step.size == size]))
        rows = [step for step in hind if step.size == size]
        mean = Step(size, size, size, np.nanmean([step.angles for step in rows], axis=0), np.nanmean([step.bend for step in rows], axis=0), math.nan, math.nan, math.nan)
        out[size] = {"steps": sum(step.size == size for step, _ in both), "played": len(rows)}
        for how in READINGS:
            axes = read(mean, how, UPPER[HIND], 1.0 - UPPER[HIND])
            whole = np.degrees(np.arccos(np.clip((np.einsum("kij,kij->k", true, axes) - 1.0) / 2.0, -1.0, 1.0)))
            bone = np.degrees(np.arccos(np.clip(np.einsum("ki,ki->k", true[:, :, 0], axes[:, :, 0]), -1.0, 1.0)))
            out[size][how] = {"whole": float(np.median(whole)), "whole_most": float(whole.max()), "bone": float(np.median(bone)), "bone_most": float(bone.max())}
    return out


def pace(far: Array, lasts: float) -> float:
    """How fast a far joint goes back while the foot is flat, in its own lengths a second."""
    at, back = np.linspace(0.0, lasts, POINTS)[STEADY], far[STEADY, 1]
    there = np.isfinite(back)
    return float(np.polyfit(at[there], back[there], 1)[0]) if there.sum() > 2 else math.nan


def quarters(rows: Sequence[float]) -> list[float]:
    return [float(one) for one in np.nanpercentile(rows, [25, 50, 75])]


def speeds(steps: Sequence[Step], leg: str) -> dict[str, Any]:
    """How fast the far joint goes back by each reading, as a share of how fast the animal walked."""
    timed = [step for step in steps if math.isfinite(step.speed * step.long * step.lasts)]
    out: dict[str, Any] = {"steps": len(timed)}
    for how in READINGS:
        shares = {upper: [pace(far_of(step, how, upper, 1.0 - upper)[1], step.lasts) * step.long / step.speed for step in timed] for upper in (UPPER[leg], *LIKELY[leg])}
        out[how] = {"share": quarters(shares[UPPER[leg]]), "likely": [float(np.nanmedian(shares[upper])) for upper in LIKELY[leg]]}
    return out


def pathed(steps: Sequence[Step], leg: str) -> dict[str, Any]:
    """Where the middle and the far joint go by the tipped reading, the middle of every step."""
    got = [far_of(step, TIPPED, UPPER[leg], 1.0 - UPPER[leg]) for step in steps]
    return {name: np.nanmedian([one[n] for one in got], axis=0).tolist() for n, name in enumerate(("middle", "far"))}


def pictured(steps: Sequence[tuple[Step, Seen]], animal: str) -> int:
    """Which step of an animal is drawn: of those with every angle known, the middle one by how far off the ankle is, read as before."""
    rows = []
    for n, (step, one) in enumerate(steps):
        if step.animal == animal and np.isfinite(step.angles).all() and np.isfinite(step.bend).all():
            ankle = far_of(step, TURNED, one.upper, one.lower)[1]
            rows.append((float(np.median(np.linalg.norm(ankle - one.joints[:, 2], axis=1))) / (one.upper + one.lower), n))
    if not rows:
        fail(f"no step of {animal} has every angle")
    return sorted(rows)[(len(rows) - 1) // 2][1]


def carried(world: Array, turn: Array, about: Array, to: Array) -> Array:
    """A bone turned about one place and taken to another."""
    out = np.array(world)
    out[:3, :3] = turn @ world[:3, :3]
    out[:3, 3] = turn @ (world[:3, 3] - about) + to
    return out


def drawn(step: Step, one: Seen, raw: gator.Step, shapes: Mapping[str, Array]) -> dict[str, Array]:
    """The recorded leg at the table's moments, and the same bones set by each reading: the thigh about the hip, the shin about the knee, and the foot carried on the shin as it was recorded."""
    out = gator.shown(raw, [], shapes, ())
    ways = raw.ground[0, :3, :3] @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    at = one.moments
    for name in ("times", "ground", "recorded.world", "recorded.joints"):
        out[name] = out[name][at]
    bodies = [str(name) for name in out["bodies"]]
    joints = out["recorded.joints"]

    def shins(upper: Array, lower: Array) -> Array:
        """A shin's axes: the way it runs, the thigh's second axis, and the one square to both."""
        axes = tipped.of(upper, lower)
        along = lower / np.linalg.norm(lower, axis=-1, keepdims=True)
        return np.stack([along, axes[..., 1], np.cross(along, axes[..., 1])], axis=-1)

    here = [(joints[:, n + 1] - joints[:, n]) @ ways for n in (0, 1)]
    for how in READINGS:
        knee, ankle = far_of(step, how, one.upper, one.lower)
        thigh = np.einsum("kij,klj->kil", tipped.of(knee, ankle - knee), tipped.of(*here))
        shin = np.einsum("kij,klj->kil", shins(knee, ankle - knee), shins(*here))
        world, places = np.array(out["recorded.world"]), np.array(joints)
        for k in range(len(at)):
            hip, was = joints[k, 0], joints[k, 1]
            now = hip + ways @ knee[k]
            by, under = (ways @ turn[k] @ ways.T for turn in (thigh, shin))
            for b, body in enumerate(bodies[1:], 1):
                world[k, b] = carried(world[k, b], by, hip, hip) if body.startswith("Thigh") else carried(world[k, b], under, was, now)
            places[k, 1], places[k, 2:] = now, now + (joints[k, 2:] - was) @ under.T
        out[f"{how}.world"], out[f"{how}.joints"] = world, places
    return {**out, "down": np.ones(len(at), dtype=bool), "lost": np.zeros((2, len(at)), dtype=bool)}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--angles", type=Path, required=True, help=SOURCES["angles"]["file"])
    parser.add_argument("--sizes", type=Path, required=True, help=SOURCES["sizes"]["file"])
    parser.add_argument("--steps", type=Path, required=True, help="osim_analysis.zip of the alligator deposit")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where one step is written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    angles, sizes = checked(args.angles, SOURCES["angles"]), checked(args.sizes, SOURCES["sizes"])
    legs = {leg: steps_of(angles, sizes, leg) for leg in (HIND, FRONT)}
    recorded, _, shapes = gator.opened(args.steps)
    full = {step.trial: step for step in recorded}
    both = [(step, seen(full[step.name])) for step in legs[HIND] if step.name in full]
    if not both:
        fail("no published step is among the recorded ones")
    legs_missed = missed(both)
    recorded_share = [pace(one.joints[:, 2], step.lasts) / step.speed for step, one in both if math.isfinite(step.speed * step.lasts)]
    n = pictured(both, "al05")
    shown = drawn(*both[n], full[both[n][0].name], shapes)
    result: dict[str, Any] = {
        "steps": {"both": len(both), **{leg: len(rows) for leg, rows in legs.items()}},
        "angle": angled(both),
        "leg": legs_missed,
        "thigh": thighs(both, legs[HIND]),
        "speed": {HIND: {**speeds(legs[HIND], HIND), "recorded": quarters(recorded_share)}, FRONT: speeds(legs[FRONT], FRONT)},
        "path": {leg: pathed(rows, leg) for leg, rows in legs.items()},
        "drawn": {"step": both[n][0].name, **{how: float(np.median(np.linalg.norm(shown[f"{how}.joints"][:, 2] - shown["recorded.joints"][:, 2], axis=1)) / (both[n][1].upper + both[n][1].lower)) for how in READINGS}},
    }
    table = {"about": ABOUT, "version": VERSION, "source": {**SOURCES, "alligator": gator.SOURCE}, **tidy(result, WRITTEN)}
    rotation = result["angle"]["rotation"]
    line = f"bones tipped: over {len(both)} steps the published rotation is {rotation[TIPPED]['off']:.1f} degrees from the recorded thigh's tip and {rotation[TURNED]['off']:.0f} from its turn; the ankle is {legs_missed[TIPPED]['ankle']:.2f} of a leg off and not {legs_missed[TURNED]['ankle']:.2f}"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **shown)  # type: ignore[arg-type]
    print(line)


if __name__ == "__main__":
    main()
