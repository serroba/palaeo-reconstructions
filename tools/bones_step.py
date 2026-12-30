"""Walk the published leg a few steps, standing still at every frame.

    python tools/bones_step.py --leg "Hutchinson Trex SIMM 2005-2013.zip"

The archive is the one `tools/bones_inventory.py` read, the stance and the
height are the ones `tools/bones_stand.py` found, and the weight is found as
`tools/bones_balance.py` finds it.

The way of walking is the one robotics calls static walking: a succession
of poses in each of which the body would stay up if it stopped there. With
both feet down the point of the ground under the mass centre is kept inside
the outline round both feet. Before a foot is lifted that point is brought
over the other foot, and it stays there until the lifted foot is down
again. Nothing here moves fast enough to need more than that, and nothing
here is how an animal walks.

For each frame the feet are told where to be and the weight which foot to
fall on: the middle of the part of that foot that is always down, or a
point between the middles of both. A foot swivels on the ground as the leg
above it moves, so that middle is read from the pose and not from where
the foot rests. The pelvis is kept level at one height, and where it has to
be for the weight to fall there is found by trying: the legs are solved for
a place, the model is weighed, and the pelvis is moved by what the weight
is off by.

What it writes:

- **how far the pelvis has to go to a side** for the weight to fall over
  one foot, as the file gives its masses;
- **the longest step** at each of a few heights of the hips: the longest
  for which every pose of a whole stride was found, and what gave out past
  it;
- **the walk** a film plays: a half step, two whole steps and a half step
  to finish, each frame with its pose, where its weight falls and how far
  inside the outline of the feet that are down;
- **a check**: every pose read from the ground under one foot as the joint
  file is written.

`--verify` writes nothing and fails unless the saved table is what it finds.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_stand
import numpy as np
import scipy
from bones import balance, simm, stand
from bones.simm import Array
from bones.stand import Held
from bones.table import differing, dump, tidy
from bones_balance import Scales
from bones_stand import eased, joints, written

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v5"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
WEIGHED = ROOT / "docs" / "bones" / "v4" / "balance.json"
OUT = ROOT / "docs" / "bones" / "v5" / "step.json"
FILM = ROOT / "build" / "bones" / "v5" / "film.json"
# How high a lifted foot's piece of ground is carried at the middle of its swing, in metres.
CLEAR = 0.15
# How near where it is told to fall the weight is put, in metres: for a pose that is written, and for one only tried.
TIGHT = 1e-7
LOOSE = 1e-4
# How far from where it is told to fall the weight of a written pose may be found, and how far outside an outline with no width it may lie.
ON = 1e-5
# How many times a pelvis is moved to bring the weight where it is told before giving up, and how much of what the weight is off by the pelvis is moved.
TURNS = 30
GAIN = 0.9
# The longest step: how many poses of each move are tried, how far apart the lengths first tried are, how finely the longest is found and how long is tried at most.
SAMPLES = 8
STRIDE = 0.25
FINE = 0.01
FAR = 6.0
# How many poses of each move the longest step is then tried through again, at the height the walk is made at.
DENSE = 24
# The heights the longest step is found at, as how far the hips are below rest, beside the standing study's own height.
DROPS = (0.1, 0.5, 0.8)
# The step the walk takes, as a share of the longest at its height, and the seconds a shift of weight, a half step and a whole step take.
SHARE = 0.75
SHIFT, HALF, WHOLE = 1.25, 1.5, 2.0
FPS = bones_stand.FPS
AGREES = 1e-4
# How near an end of its range a coordinate is counted as at it, in degrees.
ENDS = 1e-6

ABOUT = {
    "units": "metres, kilograms and degrees, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0",
    "walking": "static walking: every frame is a pose the body would stay in if it stopped there. With both feet down the weight falls inside the"
    " outline round both. Before a foot is lifted the weight is brought over the other foot, and it stays there until the lifted foot is down."
    " The pelvis is level at one height throughout and a lifted foot's piece of ground is carried level",
    "feet": "what of a foot is on the ground, as in the balance study: the centres of the joints of its one toe, so a foot is a line with no"
    " width. lines_z is where each foot's line lies across, pes_m the stretch of that line that is down in every pose, at rest",
    "shift": "with the feet side by side as the file rests them and the hips at drop_m below rest: how far the pelvis is from where it rests, to the"
    " right, when the weight falls midway between the feet and when it falls on the line of each foot. needs_m is how far the weight has to move"
    " from where it falls at rest to reach each line as it lies at rest, which is not the same to each side because the file puts the body's mass"
    " centre to one side",
    "longest": "at each height, the longest step for which every pose tried of a whole stride was found: the weight brought from the rear foot to the"
    " front one, the rear foot swung through to a step in front, and the same again on the other side. A step is the distance from one foot to the"
    " other when both are down, so a swung foot travels two. tried is how many poses of each move were tried, fine_m how finely the length was"
    " found, and gave_out the move of the next length tried at which no pose was found. dense says whether the longest was then found again"
    " through more poses of each move",
    "walk": "the walk the film plays: step_m long, share of the longest at its height. moves lists what is done in order: lifts is the foot carried,"
    " feet where each foot's piece of ground is at its end, forward of where the file rests it, and over which foot the weight is told to fall on"
    " at its end, as a share for each foot: all of it on one, or half on each for midway between the middles of both. For each move: the frames,"
    " how far the pelvis goes forward and to the right during it, and the least the weight is inside the outline of the feet that are down",
    "frames": "what the film's poses hold, one for each frame, under build/. by: the pelvis's shift from rest. values: the coordinates. feet: each"
    " foot's piece of ground, shifted from where the file rests it. down: the feet on the ground. shares: the share of each foot's middle in"
    " where the weight is told to fall, and over that place in this pose, forward and to the right. weight: where it falls. lines: the joints of"
    " each foot that would touch the ground, seen from above, whether the foot is down or carried. outline: the corners of the outline round"
    " what is down. inside_m: how far inside it the weight falls, which on a line is nothing at best. along_m: with one foot down, how far"
    " inside the ends of its line",
    "film": "least_inside_m: with both feet down, the least the weight is inside their outline. off_line_m: with one foot down, the farthest the"
    " weight is from its line. least_along_m: the least it is inside the ends of that line. chosen: the frames whose pose the choosing step ended"
    " at, of all",
    "joints": "for each coordinate of the joint file: range, the range the file gives it. used, the least and the most the walk's poses give it."
    " at_an_end, in how many of the walk's frames it is at an end of its range",
    "feet_down": "for each foot, of the frames it is on the ground in: all_joints_down, how many have every joint named for it on the ground, which"
    " is the toes flat. turns_deg, the least and the most its line is turned on the ground from where it rests, about the upright, positive with"
    " its front to the animal's right. A planted foot turns so as the leg over it leans, which is why where the weight is told to fall is read"
    " from the pose",
    "reader": "every pose written, read from the ground under the right foot as the joint file is written and moved to where that foot is: how far"
    " the pelvis and the other piece of ground lie from where they were asked for",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the leg model")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table, which names the archive")
    parser.add_argument("--stood", type=Path, default=STOOD, help="the standing study's table")
    parser.add_argument("--weighed", type=Path, default=WEIGHED, help="the balance study's table")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the film's poses are written, one for each frame")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args()


@dataclass(frozen=True)
class Move:
    """One thing done in a walk: the weight brought somewhere, with one foot carried on the way or none."""

    says: str
    seconds: float
    # How far forward of where the file rests it each foot's piece of ground is when the move ends.
    feet: dict[str, float]
    # Which foot the weight is told to fall on when it ends: each foot's share. All on one is the middle of that foot, half on each is midway between two.
    over: dict[str, float]
    lifts: str | None = None


@dataclass(frozen=True)
class Moment:
    """One frame's asking: where each foot's piece of ground is, which feet are down and which the weight is to fall on."""

    feet: dict[str, tuple[float, float, float]]
    down: tuple[str, ...]
    over: dict[str, float]
    # The spot the weight is to fall on instead, forward and to the right, wherever the feet swivel to. None in a walk that would stay up if it stopped.
    at: tuple[float, float] | None = None


def shifted(at: Array, by: Sequence[float]) -> Array:
    """A place moved without being turned."""
    out = np.array(at, dtype=np.float64)
    out[:3, 3] += np.asarray(by, dtype=np.float64)
    return out


def placed(w: Scales, values: Mapping[str, float], feet: Mapping[str, Sequence[float]]) -> dict[str, Array]:
    """The model read from the ground under the foot it stands in, with that piece of ground where the frame puts it."""
    return {name: shifted(at, feet[w.stands_in]) for name, at in simm.placed(w.st.model, values, w.stands_in).items()}


def lines(w: Scales) -> dict[str, float]:
    """Where each foot's line lies across, at rest."""
    return {foot: float(balance.touching(w.st.model, w.rest, w.rest, names)[0][2]) for foot, names in w.toes.items()}


def on_foot(w: Scales, foot: str) -> dict[str, float]:
    """The weight told to fall on one foot."""
    return {name: 1.0 if name == foot else 0.0 for name in w.st.plants}


def between(w: Scales) -> dict[str, float]:
    """The weight told to fall midway between the middles of the feet."""
    return dict.fromkeys(w.st.plants, 1.0 / len(w.st.plants))


def told(w: Scales, world: Mapping[str, Array], over: Mapping[str, float]) -> tuple[float, float]:
    """Where the weight is told to fall in a pose, forward and to the right: the middle of the part of each foot that is always down, in the shares given."""
    point = np.zeros(2)
    for foot, share in over.items():
        if share:
            point += share * balance.touching(w.st.model, world, w.rest, w.toes[foot])[:2].mean(axis=0)[[0, 2]]
    return (float(point[0]), float(point[1]))


def about(w: Scales, moment: Moment) -> tuple[float, float]:
    """Where that is with no foot swivelled: a first guess that needs no pose."""
    across = lines(w)
    return (
        sum(share * (moment.feet[foot][0] + w.middle) for foot, share in moment.over.items()),
        sum(share * across[foot] for foot, share in moment.over.items()),
    )


def judged(w: Scales, values: Mapping[str, float], moment: Moment) -> dict[str, Any]:
    """Where a pose's weight falls, where it was told to, and how far inside the outline of the feet that are down."""
    model = w.st.model
    world = placed(w, values, moment.feet)
    centre = balance.weighed(model, world)[1]
    here = np.array([float(centre[0]), float(centre[2])])
    each = {foot: balance.touching(model, world, w.rest, w.toes[foot]) for foot in w.st.plants}
    down = np.concatenate([each[foot] for foot in moment.down])
    corners = balance.outline(down[:, [0, 2]])
    out: dict[str, Any] = {
        "weight": [float(part) for part in centre],
        "over": list(told(w, world, moment.over) if moment.at is None else moment.at),
        "lines": {foot: [[float(point[0]), float(point[2])] for point in points] for foot, points in each.items()},
        "outline": [[float(forward), float(aside)] for forward, aside in corners],
        "inside_m": balance.within(here, corners),
    }
    if len(moment.down) == 1:
        # One foot down is a line: how far along it from its nearer end the weight lies.
        line = corners[1] - corners[0]
        long = float(np.linalg.norm(line))
        along = float((here - corners[0]) @ line) / long
        out["along_m"] = min(along, long - along)
    return out


def settled(
    w: Scales, moment: Moment, drop: float, guess: Sequence[float], before: Mapping[str, float] | None, tight: float = TIGHT
) -> tuple[list[float], Held] | None:
    """The pelvis's place, level and `drop` below rest, at which the weight falls where the moment says, and the pose there. None if a foot is lost.

    The legs are solved with the pelvis at a guess, the model is weighed,
    and the pelvis is moved by most of what the weight is off by: most of
    the mass moves with the pelvis, so the next weighing is off by a small
    share of the last.
    """
    model, st = w.st.model, w.st
    where = {name: shifted(st.plants[name], moment.feet[name]) for name in st.plants}
    here = [float(guess[0]), -drop, float(guess[2])]
    start = before
    for _ in range(TURNS):
        at = stand.moved(st.rest, here, 0.0, 0.0, 0.0, st.pivot)
        found = stand.hold(model, st.moved, at, where, lean=st.fold, start=start, tries=0)
        if not found.held:
            found = stand.hold(model, st.moved, at, where, lean=st.fold, start=start)
        if not found.held:
            return None
        world = placed(w, found.values, moment.feet)
        falls, want = balance.weighed(model, world)[1], told(w, world, moment.over) if moment.at is None else moment.at
        off = (want[0] - float(falls[0]), want[1] - float(falls[2]))
        if max(abs(off[0]), abs(off[1])) <= tight:
            return here, found
        here = [here[0] + off[0] / GAIN, here[1], here[2] + off[1] / GAIN]
        start = found.values
    return None


def moments(first: Moment, moves: Sequence[Move], counts: Sequence[int], clear: float = CLEAR, aside: Mapping[str, float] | None = None) -> list[tuple[int, Moment]]:
    """Every frame's asking through a walk: the first standing, then each move in as many frames as it is given, eased at both ends.

    A lifted foot goes `clear` up in the middle of its way and as far to its right as `aside` says for it, both by one round-topped path.
    """
    out = [(-1, first)]
    feet = {foot: at[0] for foot, at in first.feet.items()}
    over = dict(first.over)
    for which, (move, count) in enumerate(zip(moves, counts, strict=True)):
        if move.lifts is not None and (over[move.lifts] or move.over[move.lifts]):
            raise ValueError(f"{move.says}: a foot the weight is told to fall on cannot be lifted")
        for k in range(1, count + 1):
            share = eased(k / count)
            now = {foot: (feet[foot] + share * (move.feet[foot] - feet[foot]), 0.0, 0.0) for foot in feet}
            down = tuple(feet)
            if move.lifts is not None and k < count:
                top = math.sin(math.pi * share)
                now[move.lifts] = (now[move.lifts][0], clear * top, (aside or {}).get(move.lifts, 0.0) * top)
                down = tuple(foot for foot in feet if foot != move.lifts)
            out.append((which, Moment(now, down, {foot: over[foot] + share * (move.over[foot] - over[foot]) for foot in feet})))
        feet, over = dict(move.feet), dict(move.over)
    return out


def walked(w: Scales, asked: Sequence[tuple[int, Moment]], drop: float, tight: float = TIGHT) -> tuple[list[dict[str, Any]], int | None]:
    """A pose for each frame asked, each begun from the last, and the move at which a foot was lost if one was."""
    frames: list[dict[str, Any]] = []
    guess: Sequence[float] = (0.0, -drop, 0.0)
    if asked and asked[0][1].at is not None:
        # Where the first weight is carried off to from over the feet, the pelvis goes too.
        off = np.subtract(asked[0][1].at, about(w, asked[0][1]))
        guess = (float(off[0]), -drop, float(off[1]))
    before: Mapping[str, float] | None = None
    last: tuple[float, float] | None = None
    for which, moment in asked:
        here = about(w, moment) if moment.at is None else moment.at
        if last is not None:
            guess = (guess[0] + here[0] - last[0], guess[1], guess[2] + here[1] - last[1])
        found = settled(w, moment, drop, guess, before, tight)
        if found is None:
            return frames, which
        guess, pose = found
        before, last = pose.values, here
        frames.append({"move": which, "by": list(guess), "pose": pose, "moment": moment})
    return frames, None


def standing(feet: Mapping[str, float], over: Mapping[str, float]) -> Moment:
    """Both feet down, their pieces of ground so far forward of rest."""
    return Moment({foot: (forward, 0.0, 0.0) for foot, forward in feet.items()}, tuple(feet), dict(over))


def stride(w: Scales, length: float) -> tuple[Moment, list[Move]]:
    """One whole stride with the feet a step apart: weight to the front foot, the rear foot swung through, and the same on the other side."""
    right, left = tuple(w.st.plants)
    first = standing({right: 0.0, left: length}, on_foot(w, right))
    return first, [
        Move("weight onto the left foot", SHIFT, {right: 0.0, left: length}, on_foot(w, left)),
        Move("right foot through, a whole step", WHOLE, {right: 2 * length, left: length}, on_foot(w, left), right),
        Move("weight onto the right foot", SHIFT, {right: 2 * length, left: length}, on_foot(w, right)),
        Move("left foot through, a whole step", WHOLE, {right: 2 * length, left: 3 * length}, on_foot(w, right), left),
    ]


def walk(w: Scales, length: float) -> tuple[Moment, list[Move]]:
    """From standing with the feet side by side to standing so again three steps on: a half step, two whole steps and a half step."""
    right, left = tuple(w.st.plants)
    side_by_side = {right: 0.0, left: 0.0}
    _, whole = stride(w, length)
    done = {right: 3 * length, left: 3 * length}
    return standing(side_by_side, between(w)), [
        Move("weight onto the right foot", SHIFT, side_by_side, on_foot(w, right)),
        Move("left foot forward, half a step", HALF, {right: 0.0, left: length}, on_foot(w, right), left),
        *whole,
        Move("weight onto the left foot", SHIFT, {right: 2 * length, left: 3 * length}, on_foot(w, left)),
        Move("right foot up beside it, half a step", HALF, done, on_foot(w, left), right),
        Move("weight between the feet", SHIFT, done, between(w)),
    ]


def longest(w: Scales, drop: float, samples: int = SAMPLES, stride_m: float = STRIDE, fine: float = FINE, far: float = FAR) -> dict[str, Any]:
    """The longest step at a height for which every pose tried of a whole stride is found, and the move that gives out past it."""
    gave_out: list[str | None] = [None]

    def taken(length: float, _: Held | None) -> Held:
        first, moves = stride(w, length)
        frames, lost = walked(w, moments(first, moves, [samples] * len(moves)), drop, LOOSE)
        if lost is not None:
            gave_out[0] = "standing with the feet a step apart" if lost < 0 else moves[lost].says
        pose = frames[-1]["pose"] if frames else Held({}, np.inf, False, False, 0.0, ())
        return Held(pose.values, pose.off, lost is None, pose.least, pose.departs, pose.ends)

    reached, _ = stand.farthest(taken, far, stride_m, fine)
    return {"drop_m": drop, "step_m": round(reached, 4), "tried": samples, "fine_m": fine, "stopped_by_the_search": reached >= far, "gave_out": gave_out[0]}


def frame(w: Scales, one: Mapping[str, Any], says: str) -> dict[str, Any]:
    """A frame as it is written: the pelvis and the coordinates rounded as they are saved, and weighed as saved."""
    moment: Moment = one["moment"]
    values = written(one["pose"].values)
    return {
        "says": says,
        "by": [round(float(part), 7) + 0.0 for part in one["by"]],
        "turn": [0.0, 0.0, 0.0],
        "values": values,
        "feet": {foot: [round(float(part), 7) + 0.0 for part in at] for foot, at in moment.feet.items()},
        "down": list(moment.down),
        "shares": dict(moment.over),
        "chosen": bool(one["pose"].least),
        **judged(w, values, moment),
    }


def read_back(w: Scales, frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each written pose read the file's own way and moved to where the foot it is read from stands: how far the pelvis and the other foot lie from where they were asked for."""
    st = w.st
    worst_moved = worst_planted = 0.0
    for one in frames:
        world = placed(w, one["values"], one["feet"])
        at = stand.moved(st.rest, one["by"], 0.0, 0.0, 0.0, st.pivot)
        worst_moved = max(worst_moved, stand.apart(world[st.moved], at))
        worst_planted = max(worst_planted, max(stand.apart(world[name], shifted(st.plants[name], one["feet"][name])) for name in st.plants))
    return {"read_from": w.stands_in, "poses": len(frames), "worst_pelvis_m": worst_moved, "worst_planted_m": worst_planted}


def used(model: simm.Model, frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """For each coordinate: the range the joint file gives it, what a walk's poses give it, and in how many of them it is at an end of its range."""
    out: dict[str, Any] = {}
    for name, told in model.coordinates.items():
        values = [float(one["values"][name]) for one in frames]
        out[name] = {
            "range": [told.low, told.high],
            "used": [min(values), max(values)],
            "at_an_end": sum(min(value - told.low, told.high - value) <= ENDS for value in values),
        }
    return out


def turn(rests: Array, lies: Array) -> float:
    """How far a foot's line is turned on the ground from where it rests, in degrees, positive with its front to the right. Each line is its front end and the next joint back, forward and to the right."""
    was, now = rests[0] - rests[1], lies[0] - lies[1]
    return math.degrees(math.atan2(was[0] * now[1] - was[1] * now[0], was[0] * now[0] + was[1] * now[1]))


def trodden(w: Scales, frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """For each foot, of the frames it is down in: how many have every joint named on the ground, and how far its line turns from where it rests."""
    out: dict[str, Any] = {}
    for foot, names in w.toes.items():
        rests = balance.touching(w.st.model, w.rest, w.rest, names)[:2][:, [0, 2]]
        down = [one for one in frames if foot in one["down"]]
        turns = [turn(rests, np.array(one["lines"][foot][:2])) for one in down]
        out[foot] = {
            "frames_down": len(down),
            "all_joints_down": sum(len(one["lines"][foot]) == len(names) for one in down),
            "turns_deg": [min(turns), max(turns)],
        }
    return out


def filmed(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What a walk's frames say of it as a whole: how many there are, how well the weight is kept over the feet that are down and how far the pelvis goes to a side."""
    both = [one for one in frames if len(one["down"]) == 2]
    single = [one for one in frames if len(one["down"]) == 1]
    return {
        "frames": len(frames),
        "both_down": len(both),
        "one_down": len(single),
        "least_inside_m": min(one["inside_m"] for one in both),
        "off_line_m": max(-one["inside_m"] for one in single),
        "least_along_m": min(one["along_m"] for one in single),
        "off_target_m": max(max(abs(one["weight"][0] - one["over"][0]), abs(one["weight"][2] - one["over"][1])) for one in frames),
        "chosen": sum(one["chosen"] for one in frames),
        "pelvis_right_m": [min(one["by"][2] for one in frames), max(one["by"][2] for one in frames)],
        **bones_stand.steadiness(frames),
    }


def summed(frames: Sequence[Mapping[str, Any]], moves: Sequence[Move], counts: Sequence[int]) -> list[dict[str, Any]]:
    """Each move of the walk: what it is, and what the pelvis and the weight do during it."""
    out = []
    at = 1
    for move, count in zip(moves, counts, strict=True):
        mine = frames[at : at + count]
        before = frames[at - 1]
        out.append(
            {
                "says": move.says,
                "lifts": move.lifts,
                "feet": dict(move.feet),
                "over": dict(move.over),
                "frames": count,
                "pelvis_forward_m": mine[-1]["by"][0] - before["by"][0],
                "pelvis_right_m": mine[-1]["by"][2] - before["by"][2],
                "least_inside_m": min(one["inside_m"] for one in mine),
            }
        )
        at += count
    return out


def study(model: simm.Model, stood: Mapping[str, Any], weighed: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Everything the table holds but its source, and the film's poses."""
    w = bones_balance.scales(model)
    st = w.st
    right, left = tuple(st.plants)
    drop = stood["own_height"]["drop_m"]
    across = lines(w)
    side_by_side = {right: 0.0, left: 0.0}
    rest_falls = weighed["at_rest"]["weight"]
    shift: dict[str, Any] = {"drop_m": drop, "needs_m": {foot: across[foot] - rest_falls[2] for foot in st.plants}}
    for label, over in (("midway", between(w)), (right, on_foot(w, right)), (left, on_foot(w, left))):
        found = settled(w, standing(side_by_side, over), drop, (0.0, -drop, 0.0), None)
        if found is None:
            raise SystemExit(f"bones step: no pose stands with the weight over {label} and the feet side by side")
        shift[label] = {"pelvis_right_m": found[0][2], "pelvis_forward_m": found[0][0]}
    heights = [drop, *DROPS]
    found_longest = {f"{low:g}": longest(w, low, SAMPLES, STRIDE, FINE, FAR) for low in sorted(heights)}
    own = found_longest[f"{drop:g}"]
    # The longest at the walk's own height, tried again through more poses of each move.
    first, moves = stride(w, own["step_m"])
    _, lost = walked(w, moments(first, moves, [DENSE] * len(moves)), drop, LOOSE)
    own["dense"] = {"tried": DENSE, "found": lost is None}
    length = round(SHARE * own["step_m"], 2)
    first, moves = walk(w, length)
    counts = [round(move.seconds * FPS) for move in moves]
    asked = moments(first, moves, counts)
    solved, lost = walked(w, asked, drop)
    if lost is not None:
        raise SystemExit(f"bones step: no pose was found for frame {len(solved) + 1} of the walk, during: {moves[lost].says if lost >= 0 else 'standing'}")
    frames = [frame(w, one, moves[one["move"]].says if one["move"] >= 0 else "standing") for one in solved]
    table = {
        "stance": stood["stance"],
        "solver": {"scipy": scipy.__version__, "reach": stood["solver"]["reach"], "choose": stood["solver"]["choose"], "held_m": stand.HELD, "weight_within_m": TIGHT},
        "weight": {"total_kg": w.total, "at_rest": rest_falls},
        "feet": {"marks": {foot: list(names) for foot, names in w.toes.items()}, "pes_m": list(w.pes), "middle_m": w.middle, "lines_z": across},
        "height": {"drop_m": drop, "hip_height_m": stood["own_height"]["hip_height_m"], "clear_m": CLEAR},
        "shift": shift,
        "longest": found_longest,
        "walk": {"step_m": length, "share": SHARE, "of_m": own["step_m"], "travelled_m": 3 * length, "moves": summed(frames, moves, counts)},
        "film": {"fps": FPS, **filmed(frames)},
        "joints": used(model, frames),
        "feet_down": trodden(w, frames),
        "reader": read_back(w, frames),
    }
    return table, frames


def main() -> None:
    args = arguments()
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["leg"]
    stood = json.loads(args.stood.read_text(encoding="utf-8"))
    weighed = json.loads(args.weighed.read_text(encoding="utf-8"))
    if stood["source"]["sha256"] != source["sha256"] or weighed["source"]["sha256"] != source["sha256"]:
        raise SystemExit("bones step: the standing study's table or the balance study's was not written from the archive the inventory read")
    model = joints(args.leg, source)
    found, frames = study(model, stood, weighed)
    reader, film = found["reader"], found["film"]
    if max(reader["worst_pelvis_m"], reader["worst_planted_m"]) > stand.HELD:
        raise SystemExit(f"bones step: read the file's own way, a pose is not where it was asked for: {reader}")
    if film["off_target_m"] > ON or film["off_line_m"] > ON or film["least_inside_m"] < -ON or film["least_along_m"] < 0.0:
        raise SystemExit(f"bones step: a frame of the walk does not keep the weight over the feet that are down: {film}")
    table = {"about": ABOUT, "version": VERSION, "source": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}, **tidy(found, 7)}
    walk_found = found["walk"]
    said = (
        f"bones step: the longest step found at the walk's height is {walk_found['of_m']:.2f} m · the walk takes steps of {walk_found['step_m']:.2f} m"
        f" · {film['frames']} frames, {film['one_down']} on one foot · the weight within {1e6 * film['off_line_m']:.2g} micrometres of that foot's line"
    )
    if args.verify:
        saved, mine = json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table))
        for one in (saved, mine):
            one["reader"] = {key: item for key, item in one["reader"].items() if not key.startswith("worst")}
            one["film"] = {key: item for key, item in one["film"].items() if key not in ("off_line_m", "off_target_m")}
        gap = differing(saved, mine, within=AGREES)
        if gap:
            raise SystemExit(f"bones step: the saved table is not what was found: {gap}")
        print(said + " · agrees with step.json")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    args.film.write_text(json.dumps({"version": VERSION, "sha256": source["sha256"], "fps": FPS, "frames": frames}) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
