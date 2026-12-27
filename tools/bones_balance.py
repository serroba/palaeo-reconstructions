"""Weigh the published leg where it stands on its two planted feet, and say where its weight falls.

    python tools/bones_balance.py --leg "Hutchinson Trex SIMM 2005-2013.zip"

The archive is the one `tools/bones_inventory.py` read, and the places the
hips can go are the ones `tools/bones_stand.py` found. The joint file gives
every segment a mass and a mass centre, the pelvis segment the mass of the
whole body in front of and behind the hips. Placed in a pose, the model has
one mass centre, and the point of the ground under it is where its weight
falls.

A body standing still stays up only if that point lies inside the outline
of what touches the ground. `tools/bones/balance.py` says what touches: of
each foot, the part of the toe the file joins to the ground, which lies on
it in every pose, and the part behind it while the joint between them is
not bent. The test is made along the way the animal faces. Across it the
file does not agree with itself, which the table says and does not mend.

What it writes:

- **the weight**: each segment's mass and mass centre as the file gives
  them, the whole, and where it falls at rest, fore and aft and sideways;
- **the map**: for every place the standing study found for the hips in the
  leg's own plane, whether the weight can be kept over the feet there. Many
  poses hold the same feet, and they put the weight in different places, so
  three poses are looked for at each place: the one with the weight
  farthest back, the one with it farthest forward, and the one with it
  nearest the middle of the feet. A place marked as balanced has a pose
  that was found and weighed, so the mark is certain. A place marked as
  balanced in every pose rests on the two farthest poses being the
  farthest there are, which is a search's answer;
- **how far** the hips go forward and back, and down, before no pose found
  keeps the weight over the feet;
- **the standing study's own poses**, weighed;
- **a check with no solver**: the leg's hinges given angles drawn at
  random, both legs alike, and each pose's weight set beside the farthest
  back and forward the solver found at the places round it;
- **the poses** a film plays, each weighed.

A leg can fold more than one way, and a search begun beside the last pose
found stays with the way that pose folds. So the hinges are also stepped
evenly through their ranges with no solver, and every search is begun
again from the stepped pose nearest what it looks for.

`--verify` writes nothing and fails unless the saved table is what it finds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_stand
import numpy as np
import scipy
from bones import balance, simm, stand
from bones.simm import Array
from bones.stand import Cell, Held
from bones.table import differing, dump, tidy
from bones_stand import (
    CELL,
    LEFT,
    LEVELS,
    STANDS_IN,
    STEPPED,
    Stance,
    joints,
    sides,
    written,
)
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v4"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
OUT = ROOT / "docs" / "bones" / "v4" / "balance.json"
FILM = ROOT / "build" / "bones" / "v4" / "film.json"
AHEAD, ACROSS = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
# What marks each foot on the ground: the joints of its toe from the ground up. The tip, the joint within the toe, and the toe's base.
TOES = {"ground": ("foot", "phalanx_1", "mtp"), "ground2": ("foot_L", "phalanx_1_L", "mtp_L")}
# The coordinate that bends the joint within the toe and so lifts the part behind it off the ground.
BENDS = "phalanx_angle"
# How finely an edge is found, in metres, and how nearly a number found again has to be the number saved.
FINE = 0.001
AGREES = 1e-4
# How far outside the solver's farthest poses a pose stepped with no solver may put the weight before it is counted: the places are a tenth of a metre apart.
ALLOWED = 0.005
# The film: how far past each edge the hips are taken, how low as a share of how low they go, and the seconds each move takes.
PAST = 0.3
# How many poses are drawn at random to check the farthest poses the solver found.
DRAWN = 40000
LOW = 0.6

ABOUT = {
    "units": "metres, kilograms and degrees, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0",
    "weight": "each segment's mass and mass centre as the joint file gives them, the centre in the segment's own frame and where it lies at rest."
    " body is the segment the legs hang from, which the file gives the mass of everything that is not a leg",
    "feet": "what of a foot is on the ground, from the centres of its joints and not from its bones: pes_m is the stretch, fore and aft, of the part"
    " of the toes the file joins to the ground by a swivel, which lies on it in every pose. toes_m adds the part behind it, which lies on the ground"
    " while the joint within the toe is not bent. middle_m is the middle of pes_m. lines_z is where each foot's line lies across",
    "judged": "weight: the place of the model's one mass centre. covers: the stretch of ground the feet touch in that pose, fore and aft."
    " inside_m: how far inside it the weight falls, to its nearer end, and less than nothing when it falls outside. toes_flat: whether both"
    " feet have the back of the toe down. side_inside_m: the same across, between the lines of the two feet",
    "sideways": "the file as it is given. The feet are hips_apart_m apart at the hips, and the body's mass centre lies from_right_hip_m to the left"
    " of the right hip. hips_apart_if_centred_m is twice that: how far apart the hips would be if the body's mass centre lay midway between them."
    " It is this study's reading and no source's. Nothing below judges balance across the animal",
    "map": "the places the standing study marked # for the hips, with the pelvis level and midway between the feet and each leg in its own plane."
    " # the weight falls over pes_m in the pose found with it farthest back and in the one found with it farthest forward. o it falls over pes_m in"
    " the pose found with it nearest the middle. f it falls over the feet only in a pose with the toes flat. - no pose found keeps it over the feet."
    " + the standing study held the place only by taking a leg out of its plane, and out_of_plane says of those how many keep the weight over the"
    " feet in the pose found with it nearest the middle. . the standing study found no pose. spread is the most the weight's place differs"
    " between the two farthest poses at one place",
    "edges": "how far the hips go along one line before no pose found keeps the weight over the feet, to within fine_m. at_own_height: forward"
    " and back from drop_m below rest, the height the standing study's fold rule chose. on_pes: over pes_m. toes_flat: over toes_m with the toes"
    " kept flat. reach_m is how far the standing study found the feet can be held at all. down is straight down from rest",
    "rule": "at the standing study's own height: where the weight falls in the pose each of its two rules chose, and in the poses found here"
    " with it farthest back and farthest forward",
    "stood": "the standing study's named poses, weighed as they were saved",
    "poses": "this study's poses. by: the pelvis's shift from rest, forward, up and right. turn: yaw, pitch and roll. values: the coordinates."
    " how: which pose it is. Each is weighed as under judged",
    "scouts": "the right leg's hinges stepped evenly through their ranges with no solver, the hip set to keep the pelvis level, and the left leg given"
    " the same angles. A leg can fold more than one way, and a search begun beside the last pose found stays with the way that pose folds. So every"
    " search is also begun from the stepped pose nearest what it looks for, of those whose hips lie within a place of where it looks."
    " feet_kept_m: how far the left foot then lies from where it is planted, at worst",
    "drawn": "the check of the farthest poses: the same hinges given angles drawn at random, with no solver. The lead is how far ahead of the hips the"
    " weight falls. outside: the poses whose lead is more than allowed_m beyond the least and the greatest lead the solver found at the four places"
    " round it, and worst_outside_m by how much at worst. placed: the poses with solved places on all four sides",
    "film": "the pelvis's way through the film, as in the standing study, each frame's pose chosen by that study's fold rule and then weighed."
    " over_the_feet: the frames in which the weight falls over what the feet touch",
    "reader": "every pose written, read from the ground under the right foot as the joint file is written: how far the pelvis and the other"
    " piece of ground lie from where they were asked for. worst_weight_m: how far the weight found by summing down each leg from the pelvis"
    " lies from the weight found from that reading",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive the inventory's table names")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table")
    parser.add_argument("--stood", type=Path, default=STOOD, help="the standing study's table")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the film's poses are written, one for each frame")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args()


@dataclass(frozen=True)
class Scales:
    """A stance and what is needed to weigh it: the model at rest, its mass, what each leg carries and what its feet cover."""

    st: Stance
    # The segment the model is read from, which is one of the planted ones, and the coordinate that lifts the back of a toe.
    stands_in: str
    bends: str
    rest: dict[str, Array]
    total: float
    load: dict[str, balance.Carried]
    toes: dict[str, tuple[str, ...]]
    # The stretch fore and aft that is on the ground in every pose, the stretch with the toes flat, and the middle of the first.
    pes: tuple[float, float]
    flat: tuple[float, float]
    middle: float
    # The coordinates that keep a leg in its plane, and those with the ones that keep its toes flat.
    in_plane: dict[str, float]
    toes_flat: dict[str, float]


def scales(model: simm.Model, toes: Mapping[str, Sequence[str]] = TOES, bends: str = BENDS, stands_in: str = STANDS_IN, st: Stance | None = None) -> Scales:
    """A model made ready to weigh: stood as the standing study stands it, unless a stance is given."""
    st = st or bones_stand.stance(model, stands_in=stands_in)
    rest = simm.placed(model, None, stands_in)
    marks = {foot: tuple(names) for foot, names in toes.items()}
    if set(marks) != set(st.plants):
        raise ValueError("the feet marked are not the segments planted")
    down = {foot: balance.touching(model, rest, rest, names) for foot, names in marks.items()}
    if any(len(points) != len(marks[foot]) for foot, points in down.items()):
        raise ValueError("at rest a foot is not on the ground along every joint that marks it")
    pes = balance.covered(np.concatenate([points[:2] for points in down.values()]), AHEAD)
    flat = balance.covered(np.concatenate(list(down.values())), AHEAD)
    kept = {name: model.coordinates[name].default for name in sides(model, [bends])}
    return Scales(
        st,
        stands_in,
        bends,
        rest,
        balance.weighed(model, rest)[0],
        {foot: balance.carried(model, st.moved, foot) for foot in st.plants},
        marks,
        pes,
        flat,
        0.5 * (pes[0] + pes[1]),
        dict(st.flat),
        {**st.flat, **kept},
    )


def judged(w: Scales, values: Mapping[str, float] | None) -> dict[str, Any]:
    """Where the weight falls in a pose and how far inside what the feet touch, fore and aft and across."""
    model = w.st.model
    world = simm.placed(model, values, w.stands_in)
    centre = balance.weighed(model, world)[1]
    down = [balance.touching(model, world, w.rest, names) for names in w.toes.values()]
    points = np.concatenate(down)
    fore, side = balance.covered(points, AHEAD), balance.covered(points, ACROSS)
    return {
        "weight": [float(part) for part in centre],
        "covers": list(fore),
        "inside_m": balance.inside(float(centre[0]), fore),
        "toes_flat": all(len(points) == len(names) for points, names in zip(down, w.toes.values(), strict=True)),
        "side_covers": list(side),
        "side_inside_m": balance.inside(float(centre[2]), side),
    }


def body(w: Scales, at: Array) -> float:
    """Mass times distance forward of the segment the legs hang from, standing at `at`."""
    root = w.st.model.segments[w.st.moved]
    return root.mass * float((at @ np.array([*root.centre, 1.0]))[0])


def aims(w: Scales, at: Array, kind: str) -> dict[str, stand.Aim]:
    """For each leg, what puts the weight farthest back, farthest forward or nearest the middle of the feet.

    The legs are solved one at a time, so each is given half of what the
    body leaves to be carried. With the pelvis level and midway between the
    feet the legs are each other's mirror image and that is exact.
    """
    toward = 0.5 * (w.total * w.middle - body(w, at)) / w.total
    out: dict[str, stand.Aim] = {}
    for foot, load in w.load.items():

        def aim(values: Mapping[str, float], load: balance.Carried = load) -> tuple[float, Mapping[str, float]]:
            far, grows = balance.moment(w.st.model, at, load, values, AHEAD)
            far /= w.total
            if kind == "back":
                return far, {name: slope / w.total for name, slope in grows.items()}
            if kind == "forward":
                return -far, {name: -slope / w.total for name, slope in grows.items()}
            gap = far - toward
            return gap * gap, {name: 2.0 * gap * slope / w.total for name, slope in grows.items()}

        out[foot] = aim
    return out


def forward_of(w: Scales, found: Held) -> float:
    """Where a pose puts the weight, fore and aft."""
    return float(balance.weighed(w.st.model, simm.placed(w.st.model, found.values, w.stands_in))[1][0])


def short_of(w: Scales, found: Held, kind: str) -> float:
    """How far a pose is from what its kind asks for: the less the better."""
    far = forward_of(w, found)
    return far if kind == "back" else -far if kind == "forward" else abs(far - w.middle)


def posed(w: Scales, by: Sequence[float], kind: str, starts: Sequence[Mapping[str, float]] = (), pinned: Mapping[str, float] | None = None) -> Held:
    """The pose that holds both feet with the level pelvis shifted so far from rest and the weight where `kind` says.

    A leg can fold more than one way and each way has a farthest pose of
    its own, so the search is begun from every start given and the best of
    what it ends at is kept. Given none, or ending from none, it is begun
    from the solver's own starts.
    """
    at = stand.moved(w.st.rest, by, 0.0, 0.0, 0.0, w.st.pivot)
    seek = aims(w, at, kind)
    model, st = w.st.model, w.st
    ended = [found for start in starts if (found := stand.hold(model, st.moved, at, st.plants, lean=st.fold, start=start, pinned=pinned, tries=0, aims=seek)).least]
    if ended:
        return min(ended, key=lambda found: short_of(w, found, kind))
    return stand.hold(model, st.moved, at, st.plants, lean=st.fold, start=starts[0] if starts else None, pinned=pinned, wide=True, aims=seek)


@dataclass(frozen=True)
class Scouts:
    """Poses stepped with no solver, the pelvis level and both legs alike: where each puts the hips, how far ahead of them the weight, and its coordinates."""

    gaps: Array
    leads: Array
    flat: Array
    values: tuple[dict[str, float], ...]
    # How many poses were stepped, and how far the left foot lies from where it is planted at worst.
    stepped: int
    kept: float


def level(w: Scales, hinges: Sequence[str], rows: Sequence[Sequence[float]] | Array, levels: str = LEVELS) -> Scouts:
    """Give one leg's hinges each row of angles, set its hip to level the pelvis, give the other leg the same angles, and weigh what stands."""
    model, st = w.st.model, w.st
    foot = next(name for name in st.plants if levels in stand.turned_by(model, stand.chain(model, st.moved, name)))
    links = stand.chain(model, foot, st.moved)
    home = np.linalg.inv(st.rest[:3, :3])

    def pitch(values: Mapping[str, float]) -> float:
        turn = (st.plants[foot] @ stand.through(model, links, values))[:3, :3] @ home
        return float(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))

    per_degree = pitch({levels: 1.0})
    told = model.coordinates[levels]
    gaps, leads, flat, kept_values = [], [], [], []
    kept = 0.0
    for row in rows:
        values = dict(zip(hinges, (float(v) for v in row), strict=True))
        values[levels] = -pitch(values) / per_degree
        if not told.low <= values[levels] <= told.high:
            continue
        both = {**values, **{name + LEFT: at for name, at in values.items()}}
        world = simm.placed(model, both, foot)
        kept = max(kept, max(stand.apart(world[name], where) for name, where in st.plants.items()))
        gap = world[st.moved][:3, 3] - st.rest[:3, 3]
        gaps.append([float(gap[0]), float(gap[1])])
        leads.append(float(balance.weighed(model, world)[1][0]) - float(gap[0]))
        flat.append(abs(values.get(w.bends, model.coordinates[w.bends].default) - model.coordinates[w.bends].default) < 1e-9)
        kept_values.append(both)
    return Scouts(np.array(gaps), np.array(leads), np.array(flat, dtype=bool), tuple(kept_values), len(rows), kept)


def scout(w: Scales, scouts: Scouts, by: Sequence[float], kind: str, flat: bool = False, cell: float = CELL) -> list[dict[str, float]]:
    """A stepped pose to begin a search from: of those with hips within a place of here, the one nearest what the kind asks for."""
    near = (np.abs(scouts.gaps - np.array([by[0], by[1]])) <= cell).all(axis=1)
    if flat:
        near &= scouts.flat
    if not near.any():
        return []
    falls = scouts.leads + by[0]
    score = falls if kind == "back" else -falls if kind == "forward" else np.abs(falls - w.middle)
    return [scouts.values[int(np.flatnonzero(near)[np.argmin(score[near])])]]


def over(w: Scales, cells: Sequence[Cell], kind: str, pinned: Mapping[str, float] | None, scouts: Scouts | None = None, flat: bool = False, cell: float = CELL) -> dict[Cell, Held]:
    """The pose of one kind at each place, outward from where the hips rest, each begun from one beside it and from a stepped pose near it."""
    held: dict[Cell, Held] = {}
    for at in sorted(cells, key=lambda one: (abs(one[0]) + abs(one[1]), one)):
        by = (at[0] * cell, at[1] * cell, 0.0)
        starts = [held[(at[0] + i, at[1] + j)].values for i, j in stand.BESIDE if (at[0] + i, at[1] + j) in held][:1]
        if scouts is not None:
            starts += scout(w, scouts, by, kind, flat, cell)
        found = posed(w, by, kind, starts, pinned)
        if found.held:
            held[at] = found
    return held


def places(reach: Mapping[str, Any]) -> dict[Cell, str]:
    """The standing study's map as places and their marks."""
    return {(reach["across"][0] + along, reach["high"][1] - down): mark for down, row in enumerate(reach["rows"]) for along, mark in enumerate(row)}


def mark(back: float, forward: float, middle: float, flat: bool, pes: Sequence[float]) -> str:
    """A place's mark, from where its three poses put the weight and whether a pose with the toes flat keeps it over the feet.

    `#` is over the part of the toes that is always down in the pose with
    the weight farthest back and in the one with it farthest forward, and so
    in every pose between. `o` is over it in the pose nearest the middle
    only. `f` is over the feet only with the toes flat, and `-` in none.
    """
    if balance.inside(back, pes) >= 0.0 and balance.inside(forward, pes) >= 0.0:
        return "#"
    if balance.inside(middle, pes) >= 0.0:
        return "o"
    return "f" if flat else "-"


def mapped(w: Scales, reach: Mapping[str, Any], scouts: Scouts) -> tuple[dict[str, Any], dict[str, dict[Cell, Held]]]:
    """Every place of the standing study's map, marked by whether the weight can be kept over the feet there."""
    marks = places(reach)
    plane = [at for at, mark in marks.items() if mark == "#"]
    found = {kind: over(w, plane, kind, w.in_plane, scouts) for kind in ("middle", "back", "forward")}
    lost = [at for at in plane if any(at not in one for one in found.values())]
    if lost:
        raise SystemExit(f"bones balance: {len(lost)} places the standing study holds were not held here, the first {lost[0]}")
    falls = {kind: {at: forward_of(w, one) for at, one in held.items()} for kind, held in found.items()}
    behind = [at for at in plane if falls["middle"][at] < w.pes[0]]
    found["flat"] = over(w, behind, "middle", w.toes_flat, scouts, True)
    out: dict[Cell, str] = {}
    for at in plane:
        flat = at in found["flat"] and (one := judged(w, found["flat"][at].values))["toes_flat"] and one["inside_m"] >= 0.0
        out[at] = mark(falls["back"][at], falls["forward"][at], falls["middle"][at], bool(flat), w.pes)
    aside = [at for at, mark in marks.items() if mark == "+"]
    apart = over(w, aside, "middle", None)
    widest = max(plane, key=lambda at: falls["forward"][at] - falls["back"][at])
    drawn = [
        "".join(out.get((along, high), marks[(along, high)]) for along in range(reach["across"][0], reach["across"][1] + 1))
        for high in range(reach["high"][1], reach["high"][0] - 1, -1)
    ]
    counted = {mark: sum(one == mark for one in out.values()) for mark in "#of-"}
    table = {
        "cell_m": reach["cell_m"],
        "across": reach["across"],
        "high": reach["high"],
        "rows": drawn,
        "places": len(plane),
        "every_pose": counted["#"],
        "some_pose_on_pes": counted["o"],
        "only_toes_flat": counted["f"],
        "no_pose": counted["-"],
        "balanced": counted["#"] + counted["o"] + counted["f"],
        "ended": {kind: sum(one.least for one in held.values()) for kind, held in found.items()},
        "spread": {"most_m": falls["forward"][widest] - falls["back"][widest], "at": list(widest), "back": falls["back"][widest], "forward": falls["forward"][widest]},
        "out_of_plane": {"places": len(aside), "held": len(apart), "over_the_feet": sum(judged(w, one.values)["inside_m"] >= 0.0 for one in apart.values())},
    }
    return table, found


def edge(w: Scales, scouts: Scouts, drop: float, sign: float, axis: int, flat: bool, far: float, stride: float, how: str) -> tuple[float, dict[str, Any]]:
    """How far the hips go one way before no pose found keeps the weight over the feet, to the millimetre short of it, and the pose there."""
    pinned, stretch = (w.toes_flat, w.flat) if flat else (w.in_plane, w.pes)

    def place(distance: float) -> list[float]:
        by = [0.0, -drop, 0.0]
        by[axis] += sign * distance
        return by

    def one(distance: float, before: Held | None) -> Held:
        starts = ([before.values] if before else []) + scout(w, scouts, place(distance), "middle", flat)
        found = posed(w, place(distance), "middle", starts, pinned)
        return replace(found, held=found.held and balance.inside(forward_of(w, found), stretch) >= 0.0)

    reached, pose = stand.farthest(one, far, stride, FINE)
    if pose is None:
        raise SystemExit(f"bones balance: no pose keeps the weight over the feet {drop} m below rest, where an edge was to be looked for from")
    # The pose written is found again at the millimetre written, so that it is a pose of exactly that place.
    short = float(np.floor(reached * 1000.0 + 1e-9)) / 1000.0
    last = one(short, pose)
    if not last.held:
        raise SystemExit(f"bones balance: the weight is not over the feet {short} m along, a millimetre short of where it was last found to be")
    return short, entry(w, place(short), last.values, how)


def entry(w: Scales, by: Sequence[float], values: Mapping[str, float], how: str) -> dict[str, Any]:
    """A pose for the table: where the pelvis is, the coordinates as they are written down, and how those weigh."""
    told = written(values)
    return {"by": [round(float(part), 4) + 0.0 for part in by], "turn": [0.0, 0.0, 0.0], "how": how, "values": told, **judged(w, told)}


def stepped(w: Scales, counts: Mapping[str, int] = STEPPED) -> Scouts:
    """One leg's hinges stepped evenly through their ranges: what the searches are begun from."""
    model = w.st.model
    steps = [np.linspace(model.coordinates[name].low, model.coordinates[name].high, count) for name, count in counts.items()]
    return level(w, list(counts), list(itertools.product(*steps)))


def drawn(w: Scales, found: Mapping[str, Mapping[Cell, Held]], hinges: Sequence[str], count: int = DRAWN, cell: float = CELL) -> dict[str, Any]:
    """Draw poses at random with no solver, and set each one's weight beside the farthest back and forward the solver found at the places round it."""
    model = w.st.model
    random = np.random.default_rng(count)
    rows = random.uniform([model.coordinates[name].low for name in hinges], [model.coordinates[name].high for name in hinges], size=(count, len(hinges)))
    poses = level(w, hinges, rows)
    lead = {kind: {at: forward_of(w, one) - at[0] * cell for at, one in found[kind].items()} for kind in ("back", "forward")}
    placed = outside = 0
    worst = 0.0
    for gap, ahead in zip(poses.gaps, poses.leads, strict=True):
        low = (int(np.floor(gap[0] / cell)), int(np.floor(gap[1] / cell)))
        corners = [(low[0] + i, low[1] + j) for i in (0, 1) for j in (0, 1)]
        if not all(at in lead["back"] for at in corners):
            continue
        placed += 1
        beyond = max(min(lead["back"][at] for at in corners) - ahead, ahead - max(lead["forward"][at] for at in corners))
        if beyond > ALLOWED:
            outside += 1
            worst = max(worst, float(beyond))
    return {"hinges": list(hinges), "poses": count, "level": len(poses.leads), "placed": placed, "outside": outside, "feet_kept_m": poses.kept, "allowed_m": ALLOWED, "worst_outside_m": round(worst, 4)}


def two_ways(w: Scales, shown: Sequence[Mapping[str, Any]]) -> float:
    """The farthest the weight summed down each leg from the pelvis lies, fore and aft, from the weight read from the ground up."""
    worst = 0.0
    for one in shown:
        at = stand.moved(w.st.rest, one["by"], 0.0, 0.0, 0.0, w.st.pivot)
        summed = (body(w, at) + sum(balance.moment(w.st.model, at, load, one["values"], AHEAD)[0] for load in w.load.values())) / w.total
        worst = max(worst, abs(summed - one["weight"][0]))
    return worst


def study(model: simm.Model, stood: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Everything the table holds but its source, and the film's poses."""
    w = scales(model)
    st = w.st
    world = w.rest
    by_joint = {joint.name: joint for joint in model.joints}
    weight = {
        "total_kg": w.total,
        "at_rest": [float(part) for part in balance.weighed(model, world)[1]],
        "body": st.moved,
        "segments": {
            name: {"mass_kg": one.mass, "centre": list(one.centre), "at_rest": [float(part) for part in simm.moved(np.array([one.centre]), world[name])[0]]}
            for name, one in model.segments.items()
            if one.mass
        },
        "legs_kg": {foot: sum(one.mass for one, _ in load) for foot, load in w.load.items()},
    }
    lines = {foot: float(balance.covered(balance.touching(model, world, world, names), ACROSS)[0]) for foot, names in w.toes.items()}
    feet = {"marks": {foot: list(names) for foot, names in w.toes.items()}, "pes_m": list(w.pes), "toes_m": list(w.flat), "middle_m": w.middle, "lines_z": lines}
    rest = judged(w, None)
    root = model.segments[st.moved]
    centre_z = float(simm.moved(np.array([root.centre]), world[st.moved])[0][2])
    hips = [float(simm.centre(model, by_joint[name], world)[2]) for name in ("hip", "hip_L")]
    sideways = {
        "weight_z": rest["weight"][2],
        "feet_z": rest["side_covers"],
        "inside_m": rest["side_inside_m"],
        "from_midway_m": abs(rest["weight"][2] - 0.5 * sum(rest["side_covers"])),
        "hips_z": hips,
        "hips_apart_m": abs(hips[0] - hips[1]),
        "body_centre_z": centre_z,
        "from_right_hip_m": abs(centre_z - hips[0]),
        "beyond_left_hip_m": hips[1] - centre_z,
        "hips_apart_if_centred_m": 2.0 * abs(centre_z - hips[0]),
        "reach_right_m": stood["edges"]["from_own_height"]["right"]["reached"],
    }
    reach = stood["reach"]
    scouts = stepped(w)
    chart, found = mapped(w, reach, scouts)
    drop = stood["own_height"]["drop_m"]
    geometry = stood["edges"]["from_own_height"]
    edges: dict[str, Any] = {"fine_m": FINE}
    own: dict[str, dict[str, Any]] = {}
    ahead, own["forward_edge"] = edge(w, scouts, drop, 1.0, 0, False, 2.0, 0.05, "the farthest forward the hips go at this height with the weight over the feet")
    behind, own["back_edge"] = edge(w, scouts, drop, -1.0, 0, False, 2.0, 0.05, "the farthest back with the weight over the part of the toes that is always down")
    behind_flat, own["back_edge_flat"] = edge(w, scouts, drop, -1.0, 0, True, 2.0, 0.05, "the farthest back with the toes flat")
    edges["at_own_height"] = {
        "drop_m": drop,
        "forward": {"on_pes": ahead, "reach_m": geometry["forward"]["reached"]},
        "back": {"on_pes": behind, "toes_flat": behind_flat, "reach_m": geometry["back"]["reached"]},
    }
    deepest = stood["edges"]["down"]["in_plane"]["reached"]
    sunk, own["lowest"] = edge(w, scouts, 0.0, -1.0, 1, False, deepest, 0.05, "the lowest the hips go straight down with the weight over the feet")
    edges["down"] = {"on_pes": sunk, "reach_m": deepest}

    def folded(ahead: float) -> dict[str, Any]:
        return bones_stand.pose(st, (ahead, -drop, 0.0), (0.0, 0.0, 0.0), "fold")

    def off_middle(ahead: float) -> float:
        return float(judged(w, folded(ahead)["values"])["weight"][0]) - w.middle

    steady = round(float(brentq(off_middle, 0.0, edges["at_own_height"]["forward"]["on_pes"], xtol=1e-5)), 3)
    own["steadiest"] = entry(w, (steady, -drop, 0.0), folded(steady)["values"], "the standing study's fold rule, with the hips where it puts the weight over the middle of the feet")
    own["rest"] = entry(w, (0.0, 0.0, 0.0), stood["poses"]["rest"]["values"], "as the file rests it")
    own["too_far"] = entry(w, stood["poses"]["forward"]["by"], stood["poses"]["forward"]["values"], "the standing study's pose with the hips forward: the feet are held and the weight is not over them")
    named = {name: {key: one[key] for key in ("by", "turn")} | judged(w, one["values"]) for name, one in stood["poses"].items()}
    here = (0, round(-drop / reach["cell_m"]))
    spot = (0.0, -drop, 0.0)
    rule = {
        "drop_m": drop,
        "rest_rule": named["nearest_rest"]["weight"][0],
        "fold_rule": named["folded"]["weight"][0],
        "farthest_back": forward_of(w, posed(w, spot, "back", [found["back"][here].values, *scout(w, scouts, spot, "back")], w.in_plane)),
        "farthest_forward": forward_of(w, posed(w, spot, "forward", [found["forward"][here].values, *scout(w, scouts, spot, "forward")], w.in_plane)),
    }
    past_front = round(edges["at_own_height"]["forward"]["on_pes"] + PAST, 3)
    past_back = round(edges["at_own_height"]["back"]["toes_flat"] + PAST, 3)
    low = round(LOW * deepest, 3)
    stops = [
        {"says": "weight over the middle of the feet", "by": [steady, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 0.0},
        {"says": "hips forward", "by": [past_front, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.5},
        {"says": "hips back", "by": [-past_back, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 4.0},
        {"says": "to the middle", "by": [steady, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.5},
        {"says": "sinking", "by": [steady, -low, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.0},
        {"says": "rising", "by": [steady, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.0},
    ]
    frames = [{**one, **judged(w, one["values"])} for one in bones_stand.filmed(st, stops)]
    shown = [*own.values(), *frames]
    table = {
        "stance": stood["stance"],
        "solver": {
            "scipy": scipy.__version__,
            "reach": stood["solver"]["reach"],
            "choose": stood["solver"]["choose"] + ", made to bring least what puts the weight farthest back, farthest forward or nearest the middle of the feet",
            "held_m": stand.HELD,
        },
        "weight": weight,
        "feet": feet,
        "at_rest": {key: rest[key] for key in ("weight", "covers", "inside_m", "toes_flat")} | {"inside_pes_m": balance.inside(rest["weight"][0], w.pes)},
        "sideways": sideways,
        "map": chart,
        "edges": edges,
        "rule": rule,
        "stood": named,
        "poses": own,
        "scouts": {"stepped": dict(STEPPED), "levelled_by": LEVELS, "poses": scouts.stepped, "level": len(scouts.leads), "feet_kept_m": scouts.kept},
        "drawn": drawn(w, found, list(STEPPED)),
        "film": {
            "fps": bones_stand.FPS,
            "frames": len(frames),
            "stops": stops,
            "over_the_feet": sum(one["inside_m"] >= 0.0 for one in frames),
            **bones_stand.steadiness(frames),
        },
        "reader": {**bones_stand.read_back(st, STANDS_IN, shown), "worst_weight_m": two_ways(w, shown)},
    }
    return table, frames


def main() -> None:
    args = arguments()
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["leg"]
    stood = json.loads(args.stood.read_text(encoding="utf-8"))
    if stood["source"]["sha256"] != source["sha256"]:
        raise SystemExit("bones balance: the standing study's table was not written from the archive the inventory read")
    model = joints(args.leg, source)
    found, frames = study(model, stood)
    reader = found["reader"]
    if max(reader["worst_pelvis_m"], reader["worst_planted_m"], reader["worst_weight_m"], found["scouts"]["feet_kept_m"], found["drawn"]["feet_kept_m"]) > stand.HELD:
        raise SystemExit(f"bones balance: read the file's own way, a pose is not where it was asked for or not weighed the same: {reader}")
    table = {"about": ABOUT, "version": VERSION, "source": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}, **tidy(found, 7)}
    chart = found["map"]
    said = (
        f"bones balance: {found['weight']['total_kg']:.0f} kg · of {chart['places']} places for the hips {chart['balanced']} keep the weight over the feet in a pose found,"
        f" {chart['every_pose']} in every pose found · {len(frames)} frames, {found['film']['over_the_feet']} with the weight over the feet"
    )
    if args.verify:
        saved, mine = json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table))
        for one in (saved, mine):
            one["reader"] = {key: item for key, item in one["reader"].items() if not key.startswith("worst")}
        gap = differing(saved, mine, within=AGREES)
        if gap:
            raise SystemExit(f"bones balance: the saved table is not what was found: {gap}")
        print(said + " · agrees with balance.json")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    args.film.write_text(json.dumps({"version": VERSION, "sha256": source["sha256"], "fps": bones_stand.FPS, "frames": frames}) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
