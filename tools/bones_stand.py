"""Stand the published leg on its two planted feet with its pelvis free, and say where the hips can then go.

    python tools/bones_stand.py --leg "Hutchinson Trex SIMM 2005-2013.zip"

The archive is the one `tools/bones_inventory.py` read, and it is opened
only if it is the one that study's table names. The joint file is written
from the ground under the right foot up to the pelvis and down the left leg
to a second piece of ground. Here both pieces of ground are planted where
the file rests them, the pelvis is put somewhere, and `tools/bones/stand.py`
looks for the file's own coordinates, inside the file's own ranges, that
keep both where they are planted.

What it writes:

- **where the hips can go**, on a grid in the plane the animal walks in, with
  the pelvis level and midway between the feet: once using every coordinate,
  once with the ones that take a leg out of that plane left at rest. A place
  is marked only if a pose was found that holds both feet there, so a mark
  is certain and a blank is a search that found nothing. The second map is
  set beside the hips of several thousand poses stepped through the ranges
  directly, with no solver;
- **how far** the hips go straight down and up, and from a standing height
  forward, back and to each side, and how far the pelvis turns there;
- **which pose**. A planted foot fixes six of a leg's nine coordinates, so a
  rule has to choose among the poses that hold it. Two rules are run at the
  same hips: stay nearest the file's rest, and stay nearest the middle of
  the ranges of the four joints that fold the leg. The second is this
  study's choice for what it shows. It is a rule and not anatomy;
- **the poses** a film plays, one for each frame, each begun from the last.

Every pose written is read back the file's own way, from the ground under
the right foot, to see that the pelvis and the other piece of ground come
out where they were asked for.

`--verify` writes nothing and fails unless the saved table is what it finds.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import scipy
from bones import simm, stand
from bones.simm import Array
from bones.stand import Cell, Held
from bones.table import differing, dump, tidy
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v3"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
OUT = ROOT / "docs" / "bones" / "v3" / "stand.json"
FILM = ROOT / "build" / "bones" / "v3" / "film.json"
MOVED = "pelvis"
PLANTED = ("ground", "ground2")
STANDS_IN = "ground"
# The joints that fold a leg in the plane it walks in, and the ones that take it out of that plane.
FOLD = ("hip_extension", "knee_angle", "ankle_angle", "mtp_angle")
SIDEWAYS = ("toe_roll", "knee_varus", "hip_abduction", "hip_rotation")
# For the poses stepped through directly: the hinges stepped, and the one that then sets the pelvis level.
STEPPED = {"phalanx_angle": 7, "mtp_angle": 19, "ankle_angle": 13, "knee_angle": 14}
LEVELS = "hip_extension"
LEFT = "_L"
# The grid the hips are tried on, in metres, and how far it runs from where they rest: back, forward, down, up.
CELL = 0.1
BOX = (-3.6, 3.6, -3.2, 0.4)
# Every so many cells no held cell touched, one is tried from nothing.
PROBE = 5
# How finely an edge of reach is found, in metres and in degrees, and how near an end of its range a coordinate is said to be near it.
FINE = 0.001
FINE_TURN = 0.05
NEAR_END = 0.5
FPS = 24
# How nearly a number found again has to be the number saved: the solvers stop at a tolerance, not at an answer.
AGREES = 1e-4
# The film: where the pelvis goes, as shares of how far it can, and how many seconds each move takes.
SHARE = 0.6

ABOUT = {
    "units": "metres and degrees, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0",
    "planted": "the two pieces of ground the joint file ends in, each kept where the file rests it. The foot above each may still roll on it"
    " and lift at its toe joints, as the file's coordinates let it",
    "moved": "the pelvis, put where it is asked: shifted from where it rests and turned about the point of it midway between the feet,"
    " which is its own origin set 5 cm to the left. yaw about up, pitch about the axis to the right, roll about forward",
    "held": "both pieces of ground count as held when four marks fixed in each, its origin and a point half a metre along each of its axes,"
    " lie within held_m of where they are planted",
    "spare": "a planted foot fixes six of the coordinates between it and the pelvis. The rest are to spare, so many poses hold the same feet",
    "own_height": "how far below rest the fold rule puts the hips when it is given the height to choose as well: the level, centred place"
    " where its pose is nearest the pose it leans toward. It is where the film and the edges start from, and it is the rule's choice, not a measured stance",
    "lean": "the pose a rule stays nearest. rest: every coordinate where the file rests it. fold: the four joints that fold the leg"
    " at the middle of their ranges and the others at rest. Nearness is the sum over coordinates of the square of each one's share of its range",
    "solver": "starts: how many poses a search for a foot's pose may begin from, the pose beside it, the pose leant toward and four drawn from the ranges."
    " rounds: how many times the choosing solver is begun again where it stopped before a pose counts as held and not chosen",
    "rows": "box_m: how far from where they rest the hips were tried, back, forward, down and up, and cells how many places that is. A place is tried"
    " only if it is beside a held one, corners included, or is one of every fifth each way tried from nothing. across and high: the first and last"
    " column and row written, in cells from rest. The rows: where the hips can go with the pelvis level and midway between the feet, top row highest, each row from farthest back to farthest forward."
    " # a pose was found that holds both feet with the sideways coordinates at rest; + one was found only by using them; . none was found",
    "sampled": "the right leg's hinges stepped through their ranges with no solver, the hip set to keep the pelvis level,"
    " and each pose's hips set beside the # cells. outside: the poses none of whose four nearest cells is marked, which can happen at the"
    " rim, and farthest_outside_m how far the farthest of them lies from a marked cell. cells_reached: the marked cells some stepped pose lies beside",
    "edges": "the farthest the pelvis goes along one line before a foot is lost, to within fine_m or fine_deg. at_an_end: the coordinates the pose"
    " there has taken to within half a degree of an end of their range, leaving out the ones that rest at that end",
    "poses": "by: the pelvis's shift from rest, forward, up and right. turn: yaw, pitch and roll. values: the coordinates found."
    " departs: how far they are from the pose leant toward. chosen: whether the choosing step ended, which at the very edge of reach it may not",
    "film": "the pelvis's way through the film: each stop as what the film says while going there, a shift and a turn, the share of the fold"
    " rule leant toward, and the seconds taken to reach it. most_between_frames_deg: the most any coordinate changes from one frame to the next",
    "reader": "every pose written, read from the ground under the right foot as the joint file is written: how far the pelvis and the other"
    " piece of ground then lie from where they were asked for, by the same four marks",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive the inventory's table names")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the film's poses are written, one for each frame")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args()


def joints(path: Path, source: Mapping[str, Any]) -> simm.Model:
    """The joint file of the archive, if the archive is the one the inventory read."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != source["sha256"] or len(data) != source["bytes"]:
        raise SystemExit(f"bones stand: {path.name} is not the archive the inventory read: {len(data)} bytes, sha256 {found}")
    with zipfile.ZipFile(path) as archive:
        return simm.read_joints(archive.read(f"{source['folder']}/{source['joints']}").decode("latin-1"))


@dataclass(frozen=True)
class Stance:
    """A model with its feet planted where it rests them: what is moved, what is planted and the pose leant toward."""

    model: simm.Model
    moved: str
    rest: Array
    # The point of the moved segment it is turned about: its origin, set sideways to midway between the planted segments.
    pivot: Array
    plants: dict[str, Array]
    # The pose the fold rule leans toward, and the sideways coordinates where they rest.
    fold: dict[str, float]
    flat: dict[str, float]


def sides(model: simm.Model, stems: Sequence[str]) -> list[str]:
    """The coordinates of both legs that go by the given names."""
    return [name for name in model.coordinates if name.removesuffix(LEFT) in stems]


def stance(model: simm.Model, moved: str = MOVED, planted: Sequence[str] = PLANTED, stands_in: str = STANDS_IN, fold: Sequence[str] = FOLD, sideways: Sequence[str] = SIDEWAYS) -> Stance:
    rest = simm.placed(model, None, stands_in)
    middle = {name: 0.5 * (model.coordinates[name].low + model.coordinates[name].high) for name in sides(model, fold)}
    pivot = np.array(rest[moved][:3, 3])
    pivot[2] = float(np.mean([rest[name][2, 3] for name in planted]))
    return Stance(model, moved, rest[moved], pivot, {name: rest[name] for name in planted}, middle, {name: model.coordinates[name].default for name in sides(model, sideways)})


def stood(
    st: Stance,
    by: Sequence[float] = (0.0, 0.0, 0.0),
    turn: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    lean: Mapping[str, float],
    start: Mapping[str, float] | None = None,
    pinned: Mapping[str, float] | None = None,
    choose: bool = True,
    wide: bool = False,
    tries: int = stand.TRIES,
) -> Held:
    """The pose that holds both feet with the pelvis shifted and turned so far from rest."""
    at = stand.moved(st.rest, by, turn[0], turn[1], turn[2], st.pivot)
    return stand.hold(st.model, st.moved, at, st.plants, lean=lean, start=start, pinned=pinned, choose=choose, wide=wide, tries=tries)


def found_at(st: Stance, by: Sequence[float], turn: Sequence[float], before: Held | None, pinned: Mapping[str, float] | None) -> Held:
    """Whether the feet can be held there at all: from the pose beside it first, and from nothing before giving up."""
    if before is not None:
        near = stood(st, by, turn, lean=st.fold, start=before.values, pinned=pinned, choose=False, tries=1)
        if near.held:
            return near
    return stood(st, by, turn, lean=st.fold, pinned=pinned, choose=False)


def grid(box: Sequence[float] = BOX, cell: float = CELL) -> set[Cell]:
    back, forward, down, up = (round(edge / cell) for edge in box)
    return {(across, high) for across in range(back, forward + 1) for high in range(down, up + 1)}


def reach(st: Stance, cells: set[Cell], cell: float = CELL, probe: int = PROBE) -> tuple[dict[Cell, Held], dict[Cell, Held]]:
    """The cells at which both feet are held: with the sideways coordinates at rest, and with every coordinate."""

    def in_plane(at: Cell, before: Held | None) -> Held:
        return found_at(st, (at[0] * cell, at[1] * cell, 0.0), (0.0, 0.0, 0.0), before, st.flat)

    flat = stand.flood(in_plane, (0, 0), cells, probe)

    def every(at: Cell, before: Held | None) -> Held:
        # A pose that holds the feet with some coordinates at rest holds them with those coordinates free.
        return flat[at] if at in flat else found_at(st, (at[0] * cell, at[1] * cell, 0.0), (0.0, 0.0, 0.0), before, None)

    return flat, stand.flood(every, (0, 0), cells, probe)


def rows(flat: Mapping[Cell, Held], every: Mapping[Cell, Held], cells: set[Cell]) -> dict[str, Any]:
    """The two maps as rows of marks, trimmed to the cells where anything was found."""
    across = [cell[0] for cell in every]
    high = [cell[1] for cell in every]
    spans = (min(across) - 1, max(across) + 1, min(high) - 1, max(high) + 1)
    drawn = ["".join("#" if (i, j) in flat else "+" if (i, j) in every else "." for i in range(spans[0], spans[1] + 1)) for j in range(spans[3], spans[2] - 1, -1)]
    edge = sorted(cell for cell in every if cell[0] in (min(c[0] for c in cells), max(c[0] for c in cells)) or cell[1] in (min(c[1] for c in cells), max(c[1] for c in cells)))
    return {"across": [spans[0], spans[1]], "high": [spans[2], spans[3]], "rows": drawn, "held": {"in_plane": len(flat), "every": len(every)}, "at_the_box": len(edge)}


def sampled(st: Stance, stands_in: str, stepped: Mapping[str, int], levels: str, flat: Mapping[Cell, Held], cell: float = CELL) -> dict[str, Any]:
    """Step one leg's hinges through their ranges with no solver, and set where the hips then are beside the in-plane map."""
    model = st.model
    foot = next(name for name in st.plants if levels in stand.turned_by(model, stand.chain(model, st.moved, name)))
    links = stand.chain(model, stands_in, st.moved) if foot == stands_in else stand.chain(model, foot, st.moved)
    base = st.plants[foot]
    home = np.linalg.inv(st.rest[:3, :3])

    def pitch(values: Mapping[str, float]) -> tuple[float, Array]:
        at = base @ stand.through(model, links, values)
        turn = at[:3, :3] @ home
        return math.degrees(math.atan2(turn[1, 0], turn[0, 0])), at

    per_degree = pitch({levels: 1.0})[0]
    told = model.coordinates[levels]
    counted = {"poses": 0, "level": 0, "outside": 0}
    reached: set[Cell] = set()
    marked = np.array(sorted(flat), dtype=float) * cell
    farthest = 0.0
    steps = [np.linspace(model.coordinates[name].low, model.coordinates[name].high, count) for name, count in stepped.items()]
    for combination in itertools.product(*steps):
        values = dict(zip(stepped, (float(v) for v in combination), strict=True))
        counted["poses"] += 1
        closing = -pitch(values)[0] / per_degree
        if not told.low <= closing <= told.high:
            continue
        tilt, at = pitch({**values, levels: closing})
        gap = at[:3, 3] - st.rest[:3, 3]
        if abs(tilt) > 1e-9 or abs(gap[2]) > 1e-9 or float(np.abs(at[:3, :3] @ home - np.eye(3)).max()) > 1e-9:
            raise SystemExit("bones stand: a pose stepped through the hinges did not leave the pelvis level and in its plane")
        counted["level"] += 1
        low = (math.floor(gap[0] / cell), math.floor(gap[1] / cell))
        corners = {(low[0] + i, low[1] + j) for i in (0, 1) for j in (0, 1)}
        reached |= corners & set(flat)
        if not corners & set(flat):
            counted["outside"] += 1
            farthest = max(farthest, float(np.linalg.norm(marked - gap[:2], axis=1).min()))
    return {"stepped": dict(stepped), "levelled_by": levels, **counted, "farthest_outside_m": round(farthest, 3), "cells_reached": len(reached), "cells_held": len(flat)}


def edge(st: Stance, along: Callable[[float], tuple[Sequence[float], Sequence[float]]], far: float, stride: float, fine: float, pinned: Mapping[str, float] | None = None, first: Held | None = None) -> dict[str, Any]:
    """How far the pelvis goes along a line before a foot is lost, and what is then near the end of its range."""

    def one(distance: float, before: Held | None) -> Held:
        by, turn = along(distance)
        return found_at(st, by, turn, before or first, pinned)

    reached, pose = stand.farthest(one, far, stride, fine)
    if pose is None:
        raise SystemExit("bones stand: the feet are not held where an edge of reach was to be looked for from")
    by, turn = along(reached)
    last = stood(st, by, turn, lean=st.fold, start=pose.values, pinned=pinned, wide=True)
    return {"reached": round(reached, 4), "stopped_by_the_search": reached >= far, "at_an_end": moved_to_an_end(st.model, last.values)}


def moved_to_an_end(model: simm.Model, values: Mapping[str, float]) -> list[str]:
    """The coordinates a pose has taken to within half a degree of an end of their range, leaving out the ones that rest there."""
    return [name for name in stand.at_ends(model, values, NEAR_END) if abs(values[name] - model.coordinates[name].default) > NEAR_END]


def own_height(st: Stance, deepest: float) -> float:
    """How far below rest the fold rule puts the hips when it is given the height to choose as well, to the millimetre."""
    last: list[Held | None] = [None]

    def departs(drop: float) -> float:
        found = stood(st, (0.0, -drop, 0.0), lean=st.fold, start=last[0].values if last[0] else None)
        if not found.least:
            return math.inf
        last[0] = found
        return found.departs

    return round(float(minimize_scalar(departs, bounds=(0.0, deepest), method="bounded", options={"xatol": 1e-5}).x), 3)


def written(values: Mapping[str, float]) -> dict[str, float]:
    """Coordinates as they are written down: to a millionth of a degree."""
    return {name: round(float(at), 6) + 0.0 for name, at in values.items()}


def pose(st: Stance, by: Sequence[float], turn: Sequence[float], lean: str, pinned: Mapping[str, float] | None = None) -> dict[str, Any]:
    """One pose for the table: the least departing of those found from every start."""
    found = stood(st, by, turn, lean=st.fold if lean == "fold" else {}, pinned=pinned, wide=True, tries=2 * stand.TRIES)
    if not found.held:
        raise SystemExit(f"bones stand: no pose holds the feet with the pelvis moved by {list(by)} and turned by {list(turn)}")
    return {
        "by": [round(float(part), 4) + 0.0 for part in by],
        "turn": [round(float(part), 4) + 0.0 for part in turn],
        "lean": lean,
        "in_plane": pinned is not None,
        "values": written(found.values),
        "departs": round(found.departs, 4),
        "chosen": found.least,
        "at_an_end": moved_to_an_end(st.model, found.values),
    }


def eased(share: float) -> float:
    """A move that starts and ends at rest: no speed at either end."""
    return share * share * (3.0 - 2.0 * share)


def filmed(st: Stance, stops: Sequence[Mapping[str, Any]], fps: int = FPS) -> list[dict[str, Any]]:
    """One pose for each frame of the film, each found from the one before so that the legs do not jump."""
    frames: list[dict[str, Any]] = []
    before: Held | None = None
    here = stops[0]
    moves: list[tuple[Mapping[str, Any], Mapping[str, Any], float]] = [(here, here, 0.0)]
    for there in stops[1:]:
        count = round(there["seconds"] * fps)
        moves.extend((here, there, eased(k / count)) for k in range(1, count + 1))
        here = there
    for start, end, share in moves:
        by = [start["by"][k] + share * (end["by"][k] - start["by"][k]) for k in range(3)]
        turn = [start["turn"][k] + share * (end["turn"][k] - start["turn"][k]) for k in range(3)]
        fold = start["fold"] + share * (end["fold"] - start["fold"])
        lean = {name: fold * at + (1.0 - fold) * st.model.coordinates[name].default for name, at in st.fold.items()}
        found = stood(st, by, turn, lean=lean, start=before.values if before else None, tries=0 if before else stand.TRIES)
        if not found.least:
            found = stood(st, by, turn, lean=lean, start=before.values if before else None)
        if not found.least:
            raise SystemExit(f"bones stand: no pose was chosen for frame {len(frames) + 1} of the film")
        before = found
        frames.append({"by": [round(part, 6) + 0.0 for part in by], "turn": [round(part, 6) + 0.0 for part in turn], "values": written(found.values)})
    return frames


def read_back(st: Stance, stands_in: str, shown: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each pose read the file's own way, from the ground under one foot: how far the pelvis and the other ground lie from where they were asked for."""
    worst_moved = worst_planted = 0.0
    for one in shown:
        world = simm.placed(st.model, one["values"], stands_in)
        turn = one["turn"]
        at = stand.moved(st.rest, one["by"], turn[0], turn[1], turn[2], st.pivot)
        worst_moved = max(worst_moved, stand.apart(world[st.moved], at))
        worst_planted = max(worst_planted, max(stand.apart(world[name], where) for name, where in st.plants.items()))
    return {"read_from": stands_in, "poses": len(shown), "worst_pelvis_m": worst_moved, "worst_planted_m": worst_planted}


def steadiness(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The most any coordinate changes from one frame of the film to the next."""
    most, which = 0.0, ""
    for before, after in itertools.pairwise(frames):
        for name, at in after["values"].items():
            if abs(at - before["values"][name]) > most:
                most, which = abs(at - before["values"][name]), name
    return {"most_between_frames_deg": round(most, 3), "coordinate": which}


def study(model: simm.Model) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Everything the table holds but its source, and the film's poses."""
    st = stance(model)
    cells = grid()
    flat, every = reach(st, cells)
    spare = {
        foot: {"coordinates": len(stand.turned_by(model, stand.chain(model, st.moved, foot))), "fixed_by_planting": 6}
        for foot in st.plants
    }

    def shift(axis: int, sign: float, low: float = 0.0) -> Callable[[float], tuple[Sequence[float], Sequence[float]]]:
        return lambda far: ([sign * far * (axis == k) - low * (k == 1) for k in range(3)], (0.0, 0.0, 0.0))

    def turned(axis: int, sign: float, low: float) -> Callable[[float], tuple[Sequence[float], Sequence[float]]]:
        return lambda far: ((0.0, -low, 0.0), [sign * far * (axis == k) for k in range(3)])

    down = {"in_plane": edge(st, shift(1, -1.0), 3.2, 0.1, FINE, st.flat), "every": edge(st, shift(1, -1.0), 3.2, 0.1, FINE)}
    up = edge(st, shift(1, 1.0), 0.5, 0.02, FINE)
    drop = own_height(st, down["in_plane"]["reached"])
    stand_at = stood(st, (0.0, -drop, 0.0), lean=st.fold, wide=True)
    from_standing = {
        "forward": edge(st, shift(0, 1.0, drop), 3.6, 0.1, FINE, first=stand_at),
        "back": edge(st, shift(0, -1.0, drop), 3.6, 0.1, FINE, first=stand_at),
        "right": edge(st, shift(2, 1.0, drop), 2.0, 0.05, FINE, first=stand_at),
        "left": edge(st, shift(2, -1.0, drop), 2.0, 0.05, FINE, first=stand_at),
        "yaw_right": edge(st, turned(0, -1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
        "yaw_left": edge(st, turned(0, 1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
        "pitch_up": edge(st, turned(1, 1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
        "pitch_down": edge(st, turned(1, -1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
        "roll_right": edge(st, turned(2, 1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
        "roll_left": edge(st, turned(2, -1.0, drop), 180.0, 5.0, FINE_TURN, first=stand_at),
    }
    low = round(SHARE * down["in_plane"]["reached"], 3)
    far = {name: round(SHARE * one["reached"], 3) for name, one in from_standing.items()}
    poses = {
        "rest": pose(st, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "rest"),
        "folded": pose(st, (0.0, -drop, 0.0), (0.0, 0.0, 0.0), "fold"),
        "nearest_rest": pose(st, (0.0, -drop, 0.0), (0.0, 0.0, 0.0), "rest"),
        "low": pose(st, (0.0, -low, 0.0), (0.0, 0.0, 0.0), "fold"),
        "lowest_in_plane": pose(st, (0.0, -down["in_plane"]["reached"], 0.0), (0.0, 0.0, 0.0), "fold", st.flat),
        "lowest": pose(st, (0.0, -down["every"]["reached"], 0.0), (0.0, 0.0, 0.0), "fold"),
        "forward": pose(st, (far["forward"], -drop, 0.0), (0.0, 0.0, 0.0), "fold"),
        "back": pose(st, (-far["back"], -drop, 0.0), (0.0, 0.0, 0.0), "fold"),
        "right": pose(st, (0.0, -drop, far["right"]), (0.0, 0.0, 0.0), "fold"),
        "left": pose(st, (0.0, -drop, -far["left"]), (0.0, 0.0, 0.0), "fold"),
    }
    stops = [
        {"says": "as the file rests it", "by": [0.0, 0.0, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 0.0, "seconds": 0.0},
        {"says": "folding", "by": [0.0, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.5},
        {"says": "sinking", "by": [0.0, -low, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.5},
        {"says": "rising", "by": [0.0, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.5},
        {"says": "hips forward", "by": [far["forward"], -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.5},
        {"says": "hips back", "by": [-far["back"], -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.5},
        {"says": "to the middle", "by": [0.0, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.5},
        {"says": "hips to its right", "by": [0.0, -drop, far["right"]], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.25},
        {"says": "hips to its left", "by": [0.0, -drop, -far["left"]], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 2.0},
        {"says": "to the middle", "by": [0.0, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.25},
        {"says": "turning to its right", "by": [0.0, -drop, 0.0], "turn": [-far["yaw_right"], 0.0, 0.0], "fold": 1.0, "seconds": 1.25},
        {"says": "turning to its left", "by": [0.0, -drop, 0.0], "turn": [far["yaw_left"], 0.0, 0.0], "fold": 1.0, "seconds": 2.0},
        {"says": "to the middle", "by": [0.0, -drop, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 1.0, "seconds": 1.25},
        {"says": "unfolding", "by": [0.0, 0.0, 0.0], "turn": [0.0, 0.0, 0.0], "fold": 0.0, "seconds": 1.5},
    ]
    frames = filmed(st, stops)
    shown = [*poses.values(), *frames]
    found = {
        "stance": {
            "moved": st.moved,
            "rests_at": [round(float(part), 6) + 0.0 for part in st.rest[:3, 3]],
            "turned_about": [round(float(part), 6) + 0.0 for part in st.pivot],
            "planted": {name: [round(float(part), 6) + 0.0 for part in where[:3, 3]] for name, where in st.plants.items()},
        },
        "solver": {
            "scipy": scipy.__version__,
            "reach": "scipy.optimize.least_squares, method trf, with each coordinate bounded by its range",
            "choose": "scipy.optimize.minimize, method SLSQP, with the planted segment's place as six equalities",
            "held_m": stand.HELD,
            "marks_m": stand.REACH,
            "starts": 2 + stand.TRIES,
            "rounds": stand.ROUNDS,
            "lean": {"rest": {name: told.default for name, told in model.coordinates.items() if name in st.fold}, "fold": st.fold},
        },
        "spare": spare,
        "reach": {"cell_m": CELL, "box_m": list(BOX), "cells": len(cells), **rows(flat, every, cells), "sampled": sampled(st, STANDS_IN, STEPPED, LEVELS, flat)},
        "own_height": {"drop_m": drop, "hip_height_m": round(float(st.rest[1, 3]) - drop, 3), "rest_hip_height_m": round(float(st.rest[1, 3]), 3), "departs": round(stand_at.departs, 4)},
        "edges": {"fine_m": FINE, "fine_deg": FINE_TURN, "down": down, "up": up, "from_own_height": from_standing},
        "poses": poses,
        "film": {"fps": FPS, "frames": len(frames), "share_of_reach": SHARE, "stops": stops, **steadiness(frames)},
        "reader": read_back(st, STANDS_IN, shown),
    }
    return found, frames


def main() -> None:
    args = arguments()
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["leg"]
    model = joints(args.leg, source)
    found, frames = study(model)
    reader = found["reader"]
    if max(reader["worst_pelvis_m"], reader["worst_planted_m"]) > stand.HELD:
        raise SystemExit(f"bones stand: read the file's own way, a pose leaves the pelvis {reader['worst_pelvis_m']:.2g} m and a foot {reader['worst_planted_m']:.2g} m from where they were asked for")
    table = {"about": ABOUT, "version": VERSION, "source": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}, **tidy(found, 7)}
    said = (
        f"bones stand: {found['reach']['held']['every']} places for the hips hold both feet, {found['reach']['held']['in_plane']} of them in the leg's own plane"
        f" · down {found['edges']['down']['every']['reached']:.3f} m · {len(found['poses'])} poses and {len(frames)} frames read back within"
        f" {1e6 * max(reader['worst_pelvis_m'], reader['worst_planted_m']):.2g} micrometres"
    )
    if args.verify:
        saved, mine = json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table))
        # How far the reader lies from what was asked is a matter of rounding, and the solver's version is the reader's own.
        for one in (saved, mine):
            one["reader"] = {key: item for key, item in one["reader"].items() if not key.startswith("worst")}
        gap = differing(saved, mine, within=AGREES)
        if gap:
            raise SystemExit(f"bones stand: the saved table is not what was found: {gap}")
        print(said + " · agrees with stand.json")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    args.film.write_text(json.dumps({"version": VERSION, "sha256": source["sha256"], "fps": FPS, "frames": frames}) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
