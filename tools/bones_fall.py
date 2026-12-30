"""Walk the published Tyrannosaurus leg with its body falling from foot to foot, as a living bird's does, over the footprints it walks on now.

The walk in use keeps the weight over the feet that are down in every frame.
A living bird does not (docs/bones/v23). Here the feet press where they did
and the weight is carried by the pendulum's equation instead, which is how
robots are walked: see `tools/bones/fall.py`. The old rule is the new one
with the weight at no height, so the walk in use has to come out of this
code as it was saved, or nothing is written.

    python -I tools/bones_fall.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --bird pcbi.1008843.s006.zip
    python -I tools/bones_fall.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --bird pcbi.1008843.s006.zip --verify

First both rules are tried on the living bird. Each is given only where and
when its feet were down and how high its weight is, and says where the weight
was. Then the Tyrannosaurus is walked:

- **stands**: the walk in use when this was made, Bones V21's, which is the control;
- **falls**: the new rule and nothing else changed, step for step in the same time;
- **slowest**, **likeliest**, **quickest**: the new rule at the three paces
  that van Bijlert, van Soest and Schulp (2021) give, with as much of a step
  on one foot as the bird spends;
- **strides**: the likeliest pace again, with steps as long as theirs.

The footprints of all but the last, the height of the pelvis, the way the
hips are let out, how high a foot is lifted and the solver are the walk in
use's own.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_bird as bird
import bones_clear
import bones_hip_walk
import bones_let_out as let_out
import bones_step
import bones_sway
import numpy as np
from bones import clear, fall, simm, stand, sway, walks
from bones.simm import Array
from bones.stand import Held
from bones.table import differing, dump, named, tidy
from bones_balance import Scales
from bones_hip_walk import each
from bones_stand import joints
from bones_step import Moment, Move

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v24"
DOCS = ROOT / "docs" / "bones"
OUT = DOCS / "v24" / "fall.json"
FILM = ROOT / "build" / "bones" / "v24" / "fall.npz"
SHOWN = ROOT / "build" / "bones" / "v24" / "shown.npz"
SWAYED = DOCS / "v23" / "sway.json"
STANDS, FALLS, STRIDES, LIKELIEST = "stands", "falls", "strides", "likeliest"
# The walk that was in use when this study was made, and that every walk here is held against.
IN_USE = walks.LET_OUT
# How long a step van Bijlert, van Soest and Schulp (2021) give a Tyrannosaurus with its hips 3.1 m up, in metres, from a tyrannosaurid's trackway made as much larger as its footprints are smaller.
THEIRS = 1.94
# How many frames a shift of the weight, a half step and a whole step take in the walk in use, and a whole step with the shift before it.
FRAMES = tuple(round(seconds * bones_step.FPS) for seconds in (bones_step.SHIFT, bones_step.HALF, bones_step.WHOLE))
STEP = FRAMES[0] + FRAMES[2]
# How long the body stands before the first foot moves and after the last, in seconds: the weight moves before the feet do.
STILL = 2.0
# How many poses of a stride are tried when the longest step is looked for, and how finely and how far.
TRIED, STRIDE, FINE, FAR = 26, 0.25, 0.01, 4.0
JOBS = 8
PIECE = let_out.PIECE
AGREES = 1e-4
# How near the control's bones have to be to the walk in use's, in metres.
SAME = 1e-5
WRITTEN = 6


@dataclass(frozen=True)
class Pace:
    """How one walk is carried and how quickly: by which rule, how many steps it takes a second and how long they are, or as the walk in use, and how high and how far out of its straight way a lifted foot goes."""

    falls: bool
    rate: float | None = None
    step_m: float | None = None
    lift_m: float = bones_step.CLEAR
    out_m: float = 0.0


WALKS = {STANDS: Pace(False), FALLS: Pace(True), **{name: Pace(True, rate) for name, rate in bones_sway.PACES.items()}, STRIDES: Pace(True, bones_sway.PACES[LIKELIEST], THEIRS)}

# The walks that are drawn.
SHOWS = (STANDS, LIKELIEST, STRIDES)

Asked = list[tuple[int, Moment]]
# Each foot's bones and the piece of ground under it, the right one first.
Feet = Sequence[tuple[str, str]]

ABOUT = {
    "units": "metres, seconds, metres a second, degrees, and shares between nothing and one, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0",
    "rules": "stands: the weight is where the feet press, which every walk here has been made by. falls: the weight is where a body at that height has to have it for its feet to press there, c - (h / g) c'' = p, after Kajita and others"
    " (2003). In both the feet press at the middle of the foot that is down alone, and the press goes evenly eased from one to the other while both are down. falls with a height of nothing is stands",
    "bird": "the walking tinamou's one stride. Each rule is given when each foot is down, the one spot it presses at on the average, the height of the weight and the length of the stride, and says where the weight is. off_m is how far from there it"
    " was, the median and the most, whole, ahead and to the side. straight: a weight that goes ahead evenly down the middle, which is no rule and has to be beaten. felt: how far from where the file's simulated forces press the sum over its"
    " parts' own motion puts it, which is a check of that sum",
    "control": "the walk named stands, held against the walk in use's saved poses: off_m is the most any of its bones is away from there. In the stride told of, as many triangles of each pair of bones also have to cross in each frame as were saved with it. The tool writes nothing otherwise",
    "walks": "falls: whether by the new rule. frame_s: how long after a frame the next is. A step is as many frames in every walk, so that frame for frame the feet are alike. found: the frames for which a pose was found, of asked."
    " off_target_m: the farthest the weight is from where it is told to be. from_ever_m: the farthest the weight is, in the stride told of, from where a walk with no start and no stop would have it. joints: for each coordinate its range, the least and"
    " the most used, and in how many frames it is at an end. quickest: the fastest any joint turns, and which",
    "stride": "one whole stride in the middle of the walk, from one change of feet to the third, told as Bones V23 tells it: its page and table say what each name is. Bones V23 told of the walk in use whole, with its start and its stop",
    "height_m": "the least and the most the weight is above the ground in that stride. The rule takes it to stay at one height, and the pelvis does",
    "felt": "where the ground has to press for every part of the body to move as it does in that stride, each part a point at its own mass centre. off_ahead_m and off_aside_m: how far that is from where the rule has the feet press, the median and the most."
    " inside_m: how far inside the bones of the feet that are down it is, the median and the least, less than nothing being outside them. outside: in how many frames, of the stride's. The model's foot has one toe of three and no flesh",
    "hurried": "the same of the walk in use, if it were played at the likeliest pace as it is",
    "crossing": "the clearance study's count of the frames of that stride in which a bone passes through another: legs, a bone of one leg through a bone of the other; pelvis, a bone of a leg through a bone of the file's pelvis; neither."
    " pubis_moved: the frames in which a leg passes through the pubis once it is moved across by_m, less than nothing being to the animal's left, and by which leg: the file has it to one side",
    "longest": "the longest step each rule and pace lets the leg take with the pelvis as high as in the walk in use: every one of 26 poses of a stride that goes on for ever was found, and for a step a centimetre longer not",
    "not": "a walk that muscles were asked for, or one measured. The pelvis is level and at one height and does not turn or tilt, a lifted foot is carried by the same rule as before, no tail or trunk moves on its own, and what a part's own turning takes is"
    " left out of felt",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the leg model")
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--shapes", type=Path, default=let_out.SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where every walk's poses and measures are written")
    parser.add_argument("--shown", type=Path, default=SHOWN, help="where the arrays for the picture tool are written")
    parser.add_argument("--jobs", type=int, default=JOBS)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def footfalls(stood: sway.Walked, press: Sequence[tuple[Array, Array]], on: Array) -> list[tuple[Any, Array]]:
    """The bird's footfalls through one stride: when each foot is down, and the one spot it presses at on the average.

    Only two of them are seen from when they land to when they lift. The
    others are the same two a stride before and a stride after.
    """
    count, spots = len(stood.times) - 1, []
    for n in range(2):
        falls = [one for one in sway.footfalls(stood) if one[0] == n]
        _, start, end, _ = max(falls, key=lambda one: one[2] - one[1])
        force, at = press[n]
        spot = np.average(at[start : end + 1][:, list(fall.GROUND)], axis=0, weights=force[start : end + 1, sway.UP])
        for _, first, last, _ in falls:
            down = np.zeros(count, dtype=bool)
            down[first : last + 1] = True
            # Of two feet that are down when the record begins, the one that lifts first landed first.
            spots.append(((first, last), down, spot + on * (0 if first == start else 1 if first > start else -1)))
    return [(down, spot) for _, down, spot in sorted(spots, key=lambda one: one[0])]


def foretold(deposit: bird.Deposit) -> tuple[dict[str, Any], dict[str, Array]]:
    """Where each rule says the walking bird's weight was, from its footfalls and its height alone, held to where it was, and the paths themselves with its footprints."""
    stood, extra = bones_sway.from_bird(deposit, "walk")
    motion, told = deposit.motions["walk"]
    kept = bones_sway.whole(sway.changes(*(bones_sway.forces(told, side)[0][:, sway.UP] for side in sway.SIDES)))
    press = [tuple(sway.turned(rows[kept], extra["way"]) for rows in bones_sway.forces(told, side)) for side in sway.SIDES]
    apart = float(np.diff(motion.times[kept]).mean())
    on = np.array([stood.weight[-1, sway.AHEAD] - stood.weight[0, sway.AHEAD], 0.0])
    height = float(stood.weight[:, sway.UP].mean())
    was = stood.weight[:-1][:, list(fall.GROUND)]
    pressed = fall.passed(footfalls(stood, press, on))  # type: ignore[arg-type]
    share = np.arange(len(was))[:, None] / len(was)
    said = {STANDS: pressed, FALLS: fall.round_and_round(pressed, apart, height, on), "straight": was[0] * [1, 0] + [0, was[:, 1].mean()] + share * on}
    out: dict[str, Any] = {}
    for name, path in said.items():
        whole = np.vstack([path, path[:1] + on])
        walked = sway.summed(replace(stood, weight=np.stack([whole[:, 0], stood.weight[:, sway.UP], whole[:, 1]], axis=1)))
        off = path - was
        out[name] = {
            "off_m": spread(np.linalg.norm(off, axis=1)),
            "off_ahead_m": spread(np.abs(off[:, 0])),
            "off_aside_m": spread(np.abs(off[:, 1])),
            "share": walked["share"],
            "one_foot": walked["one_foot"],
        }
    model = deposit.read.model
    parts = {name: one for name, one in model.segments.items() if one.mass}
    centres = np.array([[sway.turned(simm.moved(np.array([one.centre]), world[name]), extra["way"])[0] for name, one in parts.items()] for world in extra["worlds"]])
    whole_force = sum(force for force, _ in press)
    plates = sum(force[:, [sway.UP]] * at for force, at in press)[:, list(fall.GROUND)] / whole_force[:, [sway.UP]]  # type: ignore[index]
    off = np.abs(fall.felt([one.mass for one in parts.values()], centres, apart) - plates[1:-1])
    out["felt"] = {"off_ahead_m": spread(off[:, 0]), "off_aside_m": spread(off[:, 1])}
    paths = {"was": was, **said}
    drawn = {f"bird.{name}": np.vstack([path, path[:1] + on]) for name, path in paths.items()}
    return out, drawn | {f"bird.print.{k}": outline for k, (*_, outline) in enumerate(sway.footfalls(stood))}


def spread(row: Array) -> list[float]:
    """The middle of a row and the most."""
    return [float(np.median(row)), float(np.max(row))]


def counted(pace: Pace, alone: float) -> tuple[int, int, int]:
    """How many frames a shift of the weight, a half step and a whole step take: as in the walk in use, or with so much of a step on one foot, a step being as many frames in every walk."""
    if pace.rate is None:
        return FRAMES[0], FRAMES[1], FRAMES[2]
    # An even number, so that the middle of a shift is a frame.
    shift = 2 * round((1.0 - alone) * STEP / 2)
    return shift, FRAMES[0] + FRAMES[1] - shift, STEP - shift


def apart_s(pace: Pace) -> float:
    """How long after one frame the next is."""
    return 1.0 / bones_step.FPS if pace.rate is None else 1.0 / (pace.rate * STEP)


def planned(w: Scales, length: float, pace: Pace, alone: float) -> tuple[Asked, list[Move], slice]:
    """Every frame asked for before the weight is carried anywhere but where the feet press, the moves, and one whole stride in the middle: from one change of feet to the third."""
    first, moves = bones_step.walk(w, length)
    shift, half, whole = counted(pace, alone)
    counts = [{bones_step.SHIFT: shift, bones_step.HALF: half, bones_step.WHOLE: whole}[move.seconds] for move in moves]
    across = bones_step.lines(w)
    middle = float(np.mean(list(across.values())))
    asked = bones_step.moments(first, moves, counts, pace.lift_m, {foot: math.copysign(pace.out_m, line - middle) for foot, line in across.items()})
    still = round(STILL / apart_s(pace)) if pace.falls else 0
    asked = [asked[0]] * still + asked + [asked[-1]] * still
    # The weight goes onto the left foot in the third move and again in the seventh.
    begins = still + sum(counts[:2]) + shift // 2
    return asked, moves, slice(begins, begins + 2 * STEP + 1)


def pressed_at(w: Scales, asked: Asked) -> Array:
    """Where the feet are told to press at every frame, ahead and to the right."""
    return np.array([bones_step.about(w, moment) for _, moment in asked], dtype=np.float64)


def carried(w: Scales, asked: Asked, apart: float, height: float) -> Asked:
    """The same frames with the weight where a body at a height has to have it for its feet to press where they do."""
    there = fall.carried(pressed_at(w, asked), apart, height)
    return [(which, replace(moment, at=(float(at[0]), float(at[1])))) for (which, moment), at in zip(asked, there, strict=True)]


def centres(model: simm.Model, order: Sequence[str], worlds: Array) -> tuple[Array, Array]:
    """What each part of the model weighs, and where its mass centre is in every frame."""
    parts = [name for name in order if model.segments[name].mass]
    there = np.stack([simm.moved(np.array([model.segments[name].centre]), np.eye(4))[0] for name in parts])
    at = worlds[:, [order.index(name) for name in parts]]
    return np.array([model.segments[name].mass for name in parts]), np.einsum("fnij,nj->fni", at[:, :, :3, :3], there) + at[:, :, :3, 3]


def outside(walked: sway.Walked, press: Array) -> dict[str, Any]:
    """How far inside the bones of the feet that are down the ground has to press, less than nothing outside them: the median and the least, and in how many of the frames it is outside."""
    here = replace(walked, weight=np.stack([press[:, 0], walked.weight[:, sway.UP], press[:, 1]], axis=1))
    far = sway.inside(here)
    return {"inside_m": [float(np.median(far)), float(far.min())], "outside": int((far < 0.0).sum()), "of": len(far)}


def quickest(frames: Sequence[Mapping[str, Any]], apart: float) -> dict[str, Any]:
    """The fastest any joint turns, in degrees a second, and which."""
    names = list(frames[0]["values"])
    rates = np.abs(np.diff([[float(one["values"][name]) for name in names] for one in frames], axis=0)) / apart
    return {"deg_a_second": float(rates.max()), "joint": names[int(rates.max(axis=0).argmax())]}


def walked(job: tuple[Scales, float, float, Pace, float, float, Sequence[str]]) -> tuple[dict[str, Any], dict[str, Array]]:
    """One walk: what is told of it, and its poses as matrices."""
    w, drop, length, pace, alone, height, order = job
    asked, moves, kept = planned(w, pace.step_m or length, pace, alone)
    apart = apart_s(pace)
    pressed = pressed_at(w, asked)
    if pace.falls:
        asked = carried(w, asked, apart, height)
    told, frames = bones_hip_walk.taken(w, asked, moves, drop, {})
    if told["gave_out"] is not None:
        return told, {}
    out = bones_hip_walk.posed(w, frames, order)
    out |= {"pressed": pressed, "times": np.arange(len(frames)) * apart, "stride": np.array([kept.start, kept.stop]), "still": np.array(round(STILL / apart) if pace.falls else 0)}
    out["felt"] = fall.felt(*centres(w.st.model, order, out["world"]), apart)
    # The same stride of a walk that has always gone on and always will, to see how much of the start and the stop is left in this one's.
    row = out["pressed"][kept]
    ever = fall.round_and_round(row[:-1], apart, height if pace.falls else 0.0, row[-1] - row[0])
    told["from_ever_m"] = float(np.linalg.norm(out["weight"][kept][:-1, list(fall.GROUND)] - ever, axis=1).max())
    told["quickest"] = quickest(frames, apart)
    return told, out


def summed(told: Mapping[str, Any], film: Mapping[str, Any], name: str, pace: Pace, feet: Feet = bones_sway.FEET) -> dict[str, Any]:
    """What the table tells of a walk's balance through one whole stride."""
    kept, apart = slice(*(int(k) for k in film[f"{name}.stride"])), apart_s(pace)
    stood = bones_sway.trod(film, film, name, apart, STEP * apart, kept, feet)
    # The ground's press is known for every frame but the walk's first and last, and the stride lies between them.
    felt = np.asarray(film[f"{name}.felt"])[kept.start - 1 : kept.stop - 1]
    off = np.abs(felt - np.asarray(film[f"{name}.pressed"])[kept])
    return {
        "falls": pace.falls,
        "steps_a_second": 1.0 / (STEP * apart),
        "frame_s": apart,
        **{key: told[key] for key in ("asked", "found", "gave_out", "off_target_m", "from_ever_m", "joints", "reader", "quickest")},
        "stride": sway.summed(stood),
        "height_m": [float(part) for part in (stood.weight[:, sway.UP].min(), stood.weight[:, sway.UP].max())],
        "felt": {"off_ahead_m": spread(off[:, 0]), "off_aside_m": spread(off[:, 1]), **outside(stood, felt)},
    }


def hurried(film: Mapping[str, Any], model: simm.Model, rate: float, feet: Feet = bones_sway.FEET) -> dict[str, Any]:
    """Where the ground would have to press if the walk in use were played at another pace as it is."""
    order, apart = [str(name) for name in film["segments"]], 1.0 / (rate * STEP)
    kept = slice(*(int(k) for k in film[f"{STANDS}.stride"]))
    felt = fall.felt(*centres(model, order, np.asarray(film[f"{STANDS}.world"])), apart)[kept.start - 1 : kept.stop - 1]
    return {"steps_a_second": rate, **outside(bones_sway.trod(film, film, STANDS, apart, STEP * apart, kept, feet), felt)}


def longest(job: tuple[Scales, float, Pace, float, float]) -> dict[str, Any]:
    """The longest step for which every pose tried of one stride that goes on for ever is found."""
    w, drop, pace, alone, height = job
    apart = apart_s(pace)
    shift, _, whole = counted(pace, alone)

    def taken(length: float, _: Held | None) -> Held:
        first, moves = bones_step.stride(w, length)
        asked = bones_step.moments(first, moves, [shift, whole, shift, whole])
        pressed = pressed_at(w, asked)
        where = pressed[:-1] if not pace.falls else fall.round_and_round(pressed[:-1], apart, height, pressed[-1] - pressed[0])
        some = np.unique(np.linspace(0, len(where) - 1, TRIED).round().astype(int))
        tried = [(asked[k][0], replace(asked[k][1], at=(float(where[k, 0]), float(where[k, 1])) if pace.falls else None)) for k in some]
        frames, lost = bones_step.walked(w, tried, drop, bones_step.LOOSE)
        pose = frames[-1]["pose"] if frames else Held({}, np.inf, False, False, 0.0, ())
        return Held(pose.values, pose.off, lost is None, pose.least, pose.departs, pose.ends)

    reached, _ = stand.farthest(taken, FAR, STRIDE, FINE)
    return {"step_m": round(reached, 4), "stopped_by_the_search": reached >= FAR}


def crossings(film: Mapping[str, Any], shapes: Mapping[str, Any], order: Sequence[str], jobs: int, who: let_out.Subject = let_out.REX) -> tuple[dict[str, Any], dict[str, Array], dict[str, clear.Shape], dict[str, clear.Shape]]:
    """The clearance study's counts for one stride of every walk, what they are counts of, and the bones they were counted with."""
    parts, hips, _ = bones_clear.shaped(shapes, film, who.parts, who.pelvis)
    asked, hanging = bones_clear.pairs(who.parts), bones_clear.hung(list(hips), who.parts)
    # The file's pubis lies to one side, so the legs are held against it again with it moved across, as Bones V21 did.
    aside = {by: let_out.aside(hips[who.pubis], film["rest"][order.index(who.pelvis)], by) for by in let_out.SHIFTS}
    spans = {name: slice(*(int(k) for k in film[f"{name}.stride"])) for name in WALKS}
    pieces = [(name, first, min(first + PIECE, span.stop)) for name, span in spans.items() for first in range(span.start, span.stop, PIECE)]
    done = each(bones_clear.measured, [(parts, hips, order, film[f"{name}.world"][first:last], asked, hanging, who.pelvis) for name, first, last in pieces], jobs)
    moved = iter(each(let_out.pressed, [(parts, bone, who.pelvis, order, film[f"{name}.world"][span]) for name, span in spans.items() for bone in aside.values()], jobs))
    out: dict[str, Any] = {}
    series: dict[str, Array] = {}
    for name, span in spans.items():
        mine = [k for k, piece in enumerate(pieces) if piece[0] == name]
        found = {what: np.concatenate([done[k][what] for k in mine]) for what in done[0]}
        told = let_out.counted(found, {by: next(moved) for by in aside}, asked, hanging, list(parts), film[f"{name}.down"][span], who)
        out[name] = {what: told[what] for what in ("legs", "pelvis", "neither", "by_leg", "pubis_moved")} | {"of": span.stop - span.start}
        series |= {f"{name}.{what}": row for what, row in found.items()}
    return out, series, parts, hips


def study(
    deposit: bird.Deposit, filed: simm.Model, model: simm.Model, tables: Mapping[str, Any], shapes: Mapping[str, Any], now: walks.Walk, jobs: int = 1, who: let_out.Subject = let_out.REX, feet: Feet = bones_sway.FEET
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Everything the table holds but its source, the poses it was told from, and what the picture tool draws."""
    saved = walks.held(now.poses)
    w = let_out.readied(bones_balance.scales(model), let_out.leaned(model, {}, who.leg)[let_out.OWN])
    drop, length = float(tables["stood"]["own_height"]["drop_m"]), float(tables["walked"]["track"]["step_m"])
    alone = float(tables["swayed"]["walks"]["walk"]["one_foot"]["time"])
    height = float(saved[f"{now.name}.weight"][:, sway.UP].mean())
    order = sorted(model.segments)
    solved = each(walked, [(w, drop, length, pace, alone, height, order) for pace in WALKS.values()], jobs)
    lost = [f"{name}: {told['gave_out']}" for name, (told, _) in zip(WALKS, solved, strict=True) if told["gave_out"] is not None]
    if lost:
        raise SystemExit(f"bones fall: the leg does not reach: {', '.join(lost)}")
    film: dict[str, Any] = {
        "segments": np.array(order),
        "pelvis": np.array([who.pelvis]),
        "rest": np.array([simm.placed(filed, None, who.stands_in)[name] for name in order], dtype=np.float64),
        "bones": np.array([bone for name in order for bone in model.segments[name].bones]),
        "bone_segment": np.array([name for name in order for _ in model.segments[name].bones]),
        "walks": np.array(list(WALKS)),
    }
    film.update({f"{name}.{key}": item for name, (_, pose) in zip(WALKS, solved, strict=True) for key, item in pose.items()})
    off = float(np.abs(film[f"{STANDS}.world"] - saved[f"{now.name}.world"]).max())
    if off > SAME:
        raise SystemExit(f"bones fall: the walk in use is not walked as it was saved: a bone is {off:.2g} m away")
    crossed, series, parts, hips = crossings(film, shapes, order, jobs, who)
    kept = slice(*(int(k) for k in film[f"{STANDS}.stride"]))
    # Pair by pair and frame by frame, as many triangles cross as were saved with that walk.
    counts = {what: [int(np.count_nonzero(rows)) for rows in (series[f"{STANDS}.{what}"], saved[f"{now.name}.{what}"][kept])] for what in ("crossing", f"{who.pelvis}.crossing")}
    if any(not np.array_equal(series[f"{STANDS}.{what}"], saved[f"{now.name}.{what}"][kept]) for what in counts):
        raise SystemExit(f"bones fall: the walk in use does not cross as it was saved: {counts}")
    film |= series
    film |= {"parts": np.array(list(parts)), "hips": np.array(list(hips))}
    for name, shape in (*parts.items(), *hips.items()):
        film[f"shape.{name}.corners"], film[f"shape.{name}.faces"] = shape.corners, shape.faces
    film["marked"] = np.array(clear.marked(film, list(WALKS)))
    reach = each(longest, [(w, drop, WALKS[name], alone, height) for name in WALKS if name != STRIDES], jobs)
    told_of_bird, paths = foretold(deposit)
    found = {
        "bird": told_of_bird,
        "height_m": height,
        "one_foot": alone,
        "step_m": length,
        "control": {"walk": now.name, "off_m": off, "crosses_as_counted": True},
        "walks": {name: {"step_m": pace.step_m or length, **summed(told, film, name, pace, feet), "crossing": crossed[name]} for (name, pace), (told, _) in zip(WALKS.items(), solved, strict=True)},
        "hurried": hurried(film, model, bones_sway.PACES[LIKELIEST], feet),
        "longest": dict(zip([name for name in WALKS if name != STRIDES], reach, strict=True)),
    }
    shown = bones_sway.seen({name: (bones_sway.trod(film, film, name, apart_s(WALKS[name]), STEP * apart_s(WALKS[name]), feet=feet), bones_sway.legged(film, film, name)) for name in SHOWS})
    return found, film, shown | paths | {f"{name}.{key}": film[f"{name}.{key}"] for name in SHOWS for key in ("stride", "still")}


def steady(told: Any) -> Any:
    """A table without what is not the same from one run or one machine to the next."""
    return bones_hip_walk.quiet({**told, "control": {key: value for key, value in told["control"].items() if key != "off_m"}, "source": {key: value for key, value in told["source"].items() if key != "poses_sha256"}})


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    source = json.loads(let_out.FOUND.read_text(encoding="utf-8"))["sources"]["leg"]
    paths = {"stood": let_out.STOOD, "walked": let_out.WALKED, "joined": let_out.JOINED, "let_out": IN_USE.table, "swayed": SWAYED}
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    filed = joints(args.leg, source)
    model = bones_hip_walk.shaped(filed, float(tables["joined"]["both"]["hip_centres_apart"]["carried"]), True)
    with np.load(args.shapes, allow_pickle=False) as shapes:
        found, film, shown = study(bird.opened(args.bird), filed, model, tables, shapes, IN_USE, args.jobs)
    told = {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}
    marks = {"leg": told, "bird": bird.SOURCE, "paces": bones_sway.PACED, "tables": {name: one["version"] for name, one in tables.items()}, "poses_sha256": str(film["marked"])}
    table = {"about": ABOUT, "version": VERSION, "source": marks, **tidy(found, WRITTEN)}
    likely = found["walks"][LIKELIEST]["stride"]
    said = (
        f"bones fall: falling puts the bird's weight {1000 * found['bird'][FALLS]['off_m'][0]:.1f} mm from where it was and standing {1000 * found['bird'][STANDS]['off_m'][0]:.1f} mm · the Tyrannosaurus walks so in every frame of {len(WALKS) - 1} walks,"
        f" at the likeliest pace with {likely['one_foot']['way']:.2f} of its way on one foot · its longest step is {found['longest'][LIKELIEST]['step_m']:.2f} m where it was {found['longest'][STANDS]['step_m']:.2f}"
    )
    if args.verify:
        gap = differing(steady(json.loads(args.out.read_text(encoding="utf-8"))), steady(json.loads(dump(table))), within=AGREES)
        if gap:
            raise SystemExit(f"bones fall: the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **film)
    args.shown.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.shown, **shown)
    print(said)


if __name__ == "__main__":
    main()
