"""Walk the published leg with its hips as far apart as the scanned hip puts them, and with its feet set towards one line.

Run from the repository root, with the leg archive as downloaded:

    python -I tools/bones_hip_walk.py --leg "Hutchinson Trex SIMM 2005-2013.zip"
    python -I tools/bones_hip_walk.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --verify

The walking study (docs/bones/v5) walked the leg as its joint file gives
it, with the two hip joints 0.200 m apart. The joining study
(docs/bones/v10) laid the file's two ilia on a scanned hip, and the joints
they carried landed 0.378 m apart. This tool gives the model that distance
and walks it again the same way: every frame a pose that would stay up if
it stopped, the weight over the feet that are down.

It writes:

- **four cases**, each the walking study whole: the hips as the file has
  them or as the scanned hip puts them, and the mass centre of the pelvis
  where the file puts it or midway between the hips. The first is the
  walking study itself, and the tool fails unless it is that study's table;
- **the track**: the walk at the scanned width with the feet as the file
  sets them under the hips, and then with each foot's piece of ground moved
  in towards the other until both feet are on one line, and how far the
  pelvis is carried from side to side at each;
- **how the scanned hip rides on the pelvis**: turned back by the turn the
  joining study turned both legs alike by, with the place midway between
  the two carried hip centres at the place midway between the hip joints;
- under build/, every walk's poses as matrices for the picture tool.

`--verify` writes nothing and fails unless the saved table is what it finds.
Only numpy and scipy are needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_step
import numpy as np
from bones import hips, simm, stand, trackway
from bones.simm import Array
from bones.table import differing, dump, tidy
from bones_balance import Scales
from bones_stand import STANDS_IN, joints
from bones_step import Moment

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v11"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
WALKED = ROOT / "docs" / "bones" / "v5" / "step.json"
JOINED = ROOT / "docs" / "bones" / "v10" / "join.json"
OUT = ROOT / "docs" / "bones" / "v11" / "walk.json"
FILM = ROOT / "build" / "bones" / "v11" / "film.npz"
# The two joints the legs hang from, the right one first.
HIPS = ("hip", "hip_L")
SIDES = ("right", "left")
# How far apart the feet are set, in metres, after the walk with them where the file sets them: the last is both on one line.
TRACKS = (0.25, 0.16, 0.08, 0.0)
# What of the walking study's table is kept for each case, and what of a table is not the same from one run to the next.
KEPT = ("weight", "feet", "shift", "longest", "walk", "film", "joints", "feet_down", "reader")
NOISE = ("worst_pelvis_m", "worst_planted_m", "off_line_m", "off_target_m")
AGREES = bones_step.AGREES
# How near the joining study's table has to be to the model it is used with, in metres: its figures are written to four places.
WRITTEN = 1e-3
JOBS = 4
# A fossil trackway of a tyrannosaurid, read for how far apart its feet's lines were: Trackway A of McCrea and others (2014), from the paper's first
# table and its text. The table gives its lengths to the tenth of a centimetre for footprints and to the centimetre for paces and strides.
# The text gives the trackmaker two hip heights: one with the leg straight, found from the length of a footprint, and one with the knee and
# the ankle bent. The model is walked with its knees bent, so the second is the one its own hip height is held against, and both are kept.
TRACKWAY: dict[str, Any] = {
    "work": "McCrea, Buckley, Farlow, Lockley, Currie, Matthews and Pemberton (2014)",
    "doi": "10.1371/journal.pone.0103613",
    "trackway": "A",
    "pace_cm": [174.0, 173.0],
    "stride_cm": 346.0,
    "pace_angulation_printed_deg": 117.0,
    "footprint_wide_cm": 51.9,
    "hip_height_m": 2.3,
    "hip_height_straight_m": 2.87,
}
ROUNDED_CM = 1.0

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class Case:
    """One model walked: whether its hips are set as far apart as the scanned hip puts them, and whether its pelvis's mass centre is put midway between them."""

    name: str
    wide: bool
    midline: bool


CASES = (Case("file", False, False), Case("wide", True, False), Case("file_midline", False, True), Case("wide_midline", True, True))
# The cases whose feet are then set to each track.
SERIES = ("wide", "wide_midline")

ABOUT = {
    "units": "metres, kilograms and degrees, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0",
    "walking": "static walking, as in the walking study: every frame is a pose the body would stay in if it stopped there. With both feet down the"
    " weight falls inside the outline round both. Before a foot is lifted the weight is brought over the other foot, and it stays there until the"
    " lifted foot is down. The pelvis is level at one height throughout and a lifted foot's piece of ground is carried level and straight forward",
    "hips": "the two joints the legs hang from and the segment both hang from. file_m: how far apart the joint file holds them. scanned_m: how far"
    " apart the joining study found the two hip joint centres once each ilium had carried its own to the scanned hip. each_out_m: how far each"
    " joint is moved out to give the model that distance. midway: where midway between them lies across, in that segment's frame. mass_centre:"
    " where the segment's mass centre lies across in that frame as the file gives it, and where this study puts it for the cases named midline",
    "cases": "four models, each put through the walking study whole and told as that study's table tells it: hips_m apart, and the pelvis's mass"
    " centre where the file has it or on the midline. carried_m is how far the pelvis goes from side to side through the walk, the difference of"
    " film.pelvis_right_m. In every case the feet are where the model rests them, each as far inside its hip as the file sets it",
    "control": "the case named file is the model untouched, and its table is held against the walking study's own, key by key, numbers within the"
    " share given. differs is where the two first differ, and the tool writes nothing unless it is null",
    "track": "each case with the hips at the scanned width walked again, in steps of step_m, with its feet set to a track. track_m is how far"
    " apart the two feet's lines are across, and set_in_m how far each foot's piece of ground is moved towards the other foot to make it so:"
    " none for the first, which is the case's own walk, and half the first track for the last, which has both feet on one line. For each: the"
    " frames asked for and found and the move at which none was found, if any, then what the walking study says of a walk, with carried_m as"
    " above and hips_held_m the least and the most the two hip joints are apart through the walk's poses. first_differs is where the first"
    " walk's film differs from the case's own, which has to be null",
    "riding": "how the scanned hip and tail are drawn on the walking pelvis. turn is the turn the joining study turned both legs alike by, which"
    " takes the model's directions to the scan's. scan_point is midway between the two hip joint centres as that study carried them, in the scan's"
    " frame, and pelvis_point midway between the model's hip joints, in the pelvis's frame. scan_to_pelvis is the matrix that takes a place in"
    " the scan's frame to the pelvis's: turned back by the turn, with the one point put at the other. carried_apart_m is how far apart the two"
    " carried centres are, whole and along each of the model's axes. joint_from_carried_cm is how far each hip joint of the model, set scanned_m"
    " apart, then lies from where that side's ilium carried its centre",
    "trackway": "a fossil trackway read for how far apart its two feet's lines were, and this study's arithmetic on it, which is no figure of the"
    " paper. read holds what was read from the paper's first table and its text: two paces in a row and the stride between their ends, in"
    " centimetres, the pace angulation the table prints for them, the mean width of a footprint and the two hip heights the paper estimates for the"
    " trackmaker, hip_height_straight_m with the leg straight and hip_height_m with the knee and the ankle bent. lines_apart_m is how far the middle footprint lies from the line through the other two, which in a straight trackway is how"
    " far apart the left foot's line and the right foot's are, and angulation_deg the angle between the two paces at the middle footprint:"
    " both follow from the three lengths alone. lines_apart_if_stride_rounded_m is the same with the stride longer and shorter by half of the"
    " last figure the table gives. of_hip_height is lines_apart_m as a share of the trackmaker's estimated hip height with the leg bent and"
    " of_hip_height_straight as a share of the one with the leg straight. here holds the model's"
    " hip height at the height it is walked at, how far apart its feet's lines are as the file sets them and with the hips at the scanned"
    " width, and each as a share of that hip height",
    "film": "what the picture tool reads, under build/: for each walk named, the untouched case as file and the others as their case and their"
    " place in its list of tracks, every frame's matrix from each segment's own frame to the ground's, the"
    " place of the mass centre, which feet are down and the pelvis's shift from rest. rest holds the same matrices for the model as the file"
    " gives it at rest, which is how the inventory placed the bones it wrote",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the leg model")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table, which names the archive")
    parser.add_argument("--stood", type=Path, default=STOOD, help="the standing study's table")
    parser.add_argument("--walked", type=Path, default=WALKED, help="the walking study's table, which the first case has to be")
    parser.add_argument("--joined", type=Path, default=JOINED, help="the joining study's table, which says how far apart the scanned hip puts the hips")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where every walk's poses are written as matrices")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many walks are solved at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def each(job: Callable[[T], R], asked: Sequence[T], jobs: int) -> list[R]:
    """One answer for each thing asked, in the order asked, several at once if more than one job is allowed."""
    if jobs <= 1 or len(asked) <= 1:
        return [job(one) for one in asked]
    with ProcessPoolExecutor(max_workers=min(jobs, len(asked))) as pool:
        return list(pool.map(job, asked))


def shaped(model: simm.Model, apart: float | None, midline: bool) -> simm.Model:
    """The model with its hips so far apart, or as they are, and its pelvis's mass centre midway between them, or where it is."""
    out = model if apart is None else hips.spread(model, apart, *HIPS)
    return hips.centred(out, *HIPS) if midline else out


def cased(job: tuple[simm.Model, Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One case: the walking study whole on a model as it is handed over, weighed at rest as that study's own model was."""
    model, stood = job
    weighed = {"at_rest": {"weight": bones_balance.judged(bones_balance.scales(model), None)["weight"]}}
    return bones_step.study(model, stood, weighed)


def set_in(asked: Sequence[tuple[int, Moment]], across: Mapping[str, float], by: float) -> list[tuple[int, Moment]]:
    """Every frame asked for, with each foot's piece of ground moved across towards the other foot's line by so much."""
    (one, at_one), (two, at_two) = across.items()
    if at_one == at_two and by:
        raise ValueError("the feet rest on one line, so neither can be set towards the other")
    way = 1.0 if at_two > at_one else -1.0
    shift = {one: way * by, two: -way * by}
    return [(which, replace(moment, feet={foot: (at[0], at[1], at[2] + shift[foot]) for foot, at in moment.feet.items()})) for which, moment in asked]


def held_apart(w: Scales, frames: Sequence[Mapping[str, Any]]) -> list[float]:
    """The least and the most the two hip joints are apart through a walk's poses."""
    _, one, two = hips.hang(w.st.model, *HIPS)
    gaps = []
    for frame in frames:
        world = bones_step.placed(w, frame["values"], frame["feet"])
        gaps.append(float(np.linalg.norm(world[one][:3, 3] - world[two][:3, 3])))
    return [min(gaps), max(gaps)]


def tracked(job: tuple[simm.Model, float, float, float | None]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One walk of a model with its feet set so far apart, or where it rests them: what the walk is told by, and its frames."""
    model, drop, length, track = job
    return trodden_to(bones_balance.scales(model), drop, length, track)


def trodden_to(w: Scales, drop: float, length: float, track: float | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The same of a model made ready to weigh, whatever pose its legs lean toward."""
    right, left = tuple(w.st.plants)
    across = bones_step.lines(w)
    rests = abs(across[left] - across[right])
    if track is not None and track < 0:
        raise ValueError("a track is how far apart the feet are set: nought or more")
    by = 0.0 if track is None else (rests - track) / 2
    first, moves = bones_step.walk(w, length)
    counts = [round(move.seconds * bones_step.FPS) for move in moves]
    asked = set_in(bones_step.moments(first, moves, counts), across, by)
    return taken(w, asked, moves, drop, {"track_m": rests if track is None else float(track), "set_in_m": by})


def taken(w: Scales, asked: Sequence[tuple[int, Moment]], moves: Sequence[bones_step.Move], drop: float, first: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A walk through every frame asked for: what it is told by, after what is told of it first, and its frames."""
    solved, lost = bones_step.walked(w, asked, drop)
    frames = [bones_step.frame(w, one, moves[one["move"]].says if one["move"] >= 0 else "standing") for one in solved]
    told: dict[str, Any] = {
        **first,
        "asked": len(asked),
        "found": len(frames),
        "gave_out": None if lost is None else (moves[lost].says if lost >= 0 else "standing"),
    }
    if lost is None:
        film = bones_step.filmed(frames)
        told.update(
            {
                **film,
                "carried_m": film["pelvis_right_m"][1] - film["pelvis_right_m"][0],
                "hips_held_m": held_apart(w, frames),
                "joints": bones_step.used(w.st.model, frames),
                "feet_down": bones_step.trodden(w, frames),
                "reader": bones_step.read_back(w, frames),
            }
        )
    return told, frames


def quiet(value: Any) -> Any:
    """A table without what is not the same from one run to the next."""
    if isinstance(value, dict):
        return {key: quiet(item) for key, item in value.items() if key not in NOISE}
    if isinstance(value, list):
        return [quiet(item) for item in value]
    return value


def paced(read: Mapping[str, Any], height: float, feet: Mapping[str, float]) -> dict[str, Any]:
    """What a trackway read says of how far apart its feet's lines were, beside how far apart the model's are."""
    first, second = (float(pace) for pace in read["pace_cm"])
    stride = float(read["stride_cm"])
    apart = trackway.beside(first, second, stride) / 100
    return {
        "read": dict(read),
        "angulation_deg": trackway.angulation(first, second, stride),
        "lines_apart_m": apart,
        "lines_apart_if_stride_rounded_m": [trackway.beside(first, second, stride + by * ROUNDED_CM / 2) / 100 for by in (1, -1)],
        "of_hip_height": apart / float(read["hip_height_m"]),
        "of_hip_height_straight": apart / float(read["hip_height_straight_m"]),
        "here": {"hip_height_m": height, "feet_m": dict(feet), "of_hip_height": {name: value / height for name, value in feet.items()}},
    }


def rode(join: Mapping[str, Any], model: simm.Model, wide: simm.Model, root: str) -> dict[str, Any]:
    """How the scan's frame is put on the pelvis, and how far each hip joint of the wide model then lies from where its ilium carried its centre."""
    both, *legs = hips.hang(model, *HIPS)
    rest = simm.placed(model, None, root)
    for side, leg in zip(SIDES, legs, strict=True):
        if float(np.linalg.norm(rest[leg][:3, 3] - np.array(join[side]["centre"]["model"]))) > WRITTEN:
            raise SystemExit(f"bones hip walk: the joining study's table does not have the {side} hip joint where this model rests it")
    turn = hips.turning(np.array(join["both"]["turned_alike"]["turn"], dtype=np.float64))
    carried = {side: np.array(join[side]["centre"]["carried"], dtype=np.float64) for side in SIDES}
    theirs = (carried["right"] + carried["left"]) / 2
    places = hips.places(model, *HIPS)
    ours = (places[0] + places[1]) / 2
    onto = np.linalg.inv(rest[both]) @ hips.riding(turn, theirs, simm.moved(np.array([ours]), rest[both])[0])
    back = np.linalg.inv(onto)
    between = turn.T @ (carried["right"] - carried["left"])
    return {
        "turn": [float(part) for part in join["both"]["turned_alike"]["turn"]],
        "scan_point": [float(part) for part in theirs],
        "pelvis_point": [float(part) for part in ours],
        "scan_to_pelvis": [[float(part) for part in row] for row in onto],
        "carried_apart_m": {"whole": float(np.linalg.norm(between)), "along": abs(float(between[0])), "up": abs(float(between[1])), "across": abs(float(between[2]))},
        "joint_from_carried_cm": {side: 100 * float(np.linalg.norm(simm.moved(np.array([place]), back)[0] - carried[side])) for side, place in zip(SIDES, hips.places(wide, *HIPS), strict=True)},
    }


def posed(w: Scales, frames: Sequence[Mapping[str, Any]], order: Sequence[str]) -> dict[str, Array]:
    """A walk's frames as the picture tool reads them: each segment's matrix, the mass centre, the feet that are down and the pelvis's shift."""
    worlds = [bones_step.placed(w, frame["values"], frame["feet"]) for frame in frames]
    return {
        "world": np.array([[world[name] for name in order] for world in worlds], dtype=np.float64),
        "weight": np.array([frame["weight"] for frame in frames], dtype=np.float64),
        "down": np.array([[foot in frame["down"] for foot in w.st.plants] for frame in frames], dtype=bool),
        "by": np.array([frame["by"] for frame in frames], dtype=np.float64),
    }


def study(
    model: simm.Model, stood: Mapping[str, Any], walked: Mapping[str, Any], join: Mapping[str, Any], root: str, tracks: Sequence[float] = TRACKS, jobs: int = 1
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything the table holds but its source, and what the picture tool reads."""
    between = join["both"]["hip_centres_apart"]
    was, scanned = hips.apart(model, *HIPS), float(between["carried"])
    if abs(was - float(between["model"])) > WRITTEN:
        raise SystemExit("bones hip walk: the joining study's table does not have the hips as far apart as this model's joint file does")
    both, _, _ = hips.hang(model, *HIPS)
    midway = hips.middle(model, *HIPS)
    shapes = {case.name: shaped(model, scanned if case.wide else None, case.midline) for case in CASES}
    solved = each(cased, [(shapes[case.name], stood) for case in CASES], jobs)
    cases: dict[str, Any] = {}
    for case, (table, _) in zip(CASES, solved, strict=True):
        sides = table["film"]["pelvis_right_m"]
        cases[case.name] = {
            "hips_m": hips.apart(shapes[case.name], *HIPS),
            "mass_centre": "midline" if case.midline else "file",
            "carried_m": sides[1] - sides[0],
            **{key: table[key] for key in KEPT},
        }
    own = solved[0][0]
    gap = differing(quiet({key: own[key] for key in KEPT}), quiet({key: walked[key] for key in KEPT}), within=AGREES)
    if gap:
        raise SystemExit(f"bones hip walk: the model untouched is not walked as the walking study walked it: {gap}")
    drop = float(stood["own_height"]["drop_m"])
    own_walks = {case.name: one for case, one in zip(CASES, solved, strict=True)}
    lengths = {float(own_walks[name][0]["walk"]["step_m"]) for name in SERIES}
    if len(lengths) != 1:
        raise SystemExit(f"bones hip walk: the cases with the hips at the scanned width do not take one length of step: {sorted(lengths)}")
    (length,) = lengths
    set_to = (None, *tracks)
    walks = each(tracked, [(shapes[name], drop, length, track) for name in SERIES for track in set_to], jobs)
    series: dict[str, Any] = {}
    filmed: dict[str, tuple[simm.Model, list[dict[str, Any]]]] = {CASES[0].name: (model, solved[0][1])}
    for k, name in enumerate(SERIES):
        mine = walks[k * len(set_to) : (k + 1) * len(set_to)]
        case_table, case_frames = own_walks[name]
        first, first_frames = mine[0]
        first_gap = None if first["gave_out"] else differing(quiet({key: first[key] for key in bones_step.filmed(case_frames)}), quiet({key: item for key, item in case_table["film"].items() if key != "fps"}), within=AGREES)
        if first["gave_out"] or first_gap or len(first_frames) != len(case_frames):
            raise SystemExit(f"bones hip walk: walked with its feet where it rests them, the case named {name} is not walked as it was the first time: {first_gap or first['gave_out']}")
        series[name] = {"first_differs": first_gap, "walks": [told for told, _ in mine]}
        filmed.update({f"{name}.{at}": (shapes[name], frames) for at, (told, frames) in enumerate(mine) if told["gave_out"] is None})
    found: dict[str, Any] = {
        "solver": own["solver"],
        "height": own["height"],
        "hips": {
            "joints": list(HIPS),
            "hang_from": both,
            "file_m": was,
            "scanned_m": scanned,
            "each_out_m": (scanned - was) / 2,
            "midway": midway,
            "mass_centre": {"file": float(model.segments[both].centre[hips.along(hips.ACROSS)]), "midline": midway},
            "mass_kg": float(model.segments[both].mass),
        },
        "cases": cases,
        "control": {"case": CASES[0].name, "keys": list(KEPT), "within": AGREES, "differs": gap},
        "track": {"step_m": length, "series": series},
        "trackway": paced(TRACKWAY, float(own["height"]["hip_height_m"]), {name: abs(float(np.subtract(*cases[name]["feet"]["lines_z"].values()))) for name in (CASES[0].name, SERIES[0])}),
        "riding": rode(join, model, shapes["wide"], root),
    }
    order = sorted(model.segments)
    film: dict[str, Any] = {
        "segments": np.array(order),
        "feet": np.array(list(bones_balance.scales(model).st.plants)),
        "pelvis": np.array([both]),
        "rest": np.array([simm.placed(model, None, root)[name] for name in order], dtype=np.float64),
        "scan_to_pelvis": np.array(found["riding"]["scan_to_pelvis"], dtype=np.float64),
        "bones": np.array([bone for name in order for bone in model.segments[name].bones]),
        "bone_segment": np.array([name for name in order for _ in model.segments[name].bones]),
        "walks": np.array(list(filmed)),
    }
    for name, (shape, frames) in filmed.items():
        film.update({f"{name}.{key}": item for key, item in posed(bones_balance.scales(shape), frames, order).items()})
    found["film"] = {"fps": bones_step.FPS, "walks": list(filmed), "segments": len(order), "bones": len(film["bones"])}
    return found, film


def unsound(name: str, film: Mapping[str, Any], reader: Mapping[str, Any]) -> str | None:
    """What is wrong with a walk that does not keep its weight over its feet or is not where it was asked for, if anything."""
    if max(reader["worst_pelvis_m"], reader["worst_planted_m"]) > stand.HELD:
        return f"{name}: read the file's own way, a pose is not where it was asked for: {dict(reader)}"
    if film["off_target_m"] > bones_step.ON or film["off_line_m"] > bones_step.ON or film["least_inside_m"] < -bones_step.ON or film["least_along_m"] < 0.0:
        return f"{name}: a frame of the walk does not keep the weight over the feet that are down"
    return None


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["leg"]
    stood = json.loads(args.stood.read_text(encoding="utf-8"))
    walked = json.loads(args.walked.read_text(encoding="utf-8"))
    join = json.loads(args.joined.read_text(encoding="utf-8"))
    if any(sha != source["sha256"] for sha in (stood["source"]["sha256"], walked["source"]["sha256"], join["source"]["leg"]["sha256"])):
        raise SystemExit("bones hip walk: a table handed over was not written from the archive the inventory read")
    model = joints(args.leg, source)
    found, film = study(model, stood, walked, join, STANDS_IN, jobs=args.jobs)
    series = found["track"]["series"]
    walks = [(name, one) for name, told in series.items() for one in told["walks"]]
    found_walks = [(name, one) for name, one in walks if one["gave_out"] is None]
    for name, told in (*found["cases"].items(), *((f"{name} at a track of {one['track_m']:.3f} m", {"film": one, "reader": one["reader"]}) for name, one in found_walks)):
        wrong = unsound(name, told["film"], told["reader"])
        if wrong:
            raise SystemExit(f"bones hip walk: {wrong}")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "leg": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")},
            "tail": join["source"]["tail"],
            "tables": {"stood": stood["version"], "walked": walked["version"], "joined": join["version"]},
        },
        **tidy(found, 7),
    }
    cases = found["cases"]
    narrowest = min((one for name, one in found_walks if name == SERIES[0]), key=lambda one: float(one["track_m"]))
    said = (
        f"bones hip walk: hips {found['hips']['file_m']:.3f} m apart as the file has them, {found['hips']['scanned_m']:.3f} m as the scanned hip puts them"
        f" · the pelvis carried {cases['file']['carried_m']:.3f} m from side to side and then {cases['wide']['carried_m']:.3f} m"
        f" · {len(found_walks)} of {len(walks)} walks found over the tracks set, the narrowest {narrowest['track_m']:.2f} m with the pelvis carried {narrowest['carried_m']:.3f} m"
    )
    if args.verify:
        gap = differing(quiet(json.loads(args.out.read_text(encoding="utf-8"))), quiet(json.loads(dump(table))), within=AGREES)
        if gap:
            raise SystemExit(f"bones hip walk: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **film)
    print(said)


if __name__ == "__main__":
    main()
