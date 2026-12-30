"""Walk the published Tyrannosaurus leg let out at the hip, as living alligators and a living bird were posed better, and see whether its bones fit better or worse.

Run from the repository root, with the leg archive as downloaded and after
`tools/bones_inventory.py --build` has written the bones:

    python -I tools/bones_let_out.py --leg "Hutchinson Trex SIMM 2005-2013.zip"
    python -I tools/bones_let_out.py --leg "Hutchinson Trex SIMM 2005-2013.zip" --verify

The rule that poses the leg takes, of the poses that hold the foot where it
is, the one nearest a pose it leans toward. As written that pose has the leg
in an upright plane, straight ahead. Tried on recorded alligators
(docs/bones/v19) and a recorded tinamou (docs/bones/v20) the rule did
better leaning toward the middle of the hip's own ranges. Nobody has
recorded a Tyrannosaurus, so whether it does better here cannot be asked.
What can be asked is whether the leg still walks, and whether its bones
pass through each other more or less.

The walk is the hip walk study's (docs/bones/v11), with the hips as far
apart as the scanned hip puts them and the mass centre on the midline: the
same steps, height, weights and solver. Only what the hip's two sideways
turns lean toward is changed, on both legs alike:

- **upright**: the rule as written, which is the control. It has to be that
  study's walk, and to cross as the clearance study (docs/bones/v12) counted,
  or nothing is written;
- **own**: the middle of the Tyrannosaurus file's own ranges. This is the
  rule that did better on the living animals, given this animal's ranges;
- **tinamou** and **alligator**: as many degrees as the middles of those
  animals' ranges, to see how far the answer hangs on the amount.

Each is walked with the feet under the hips and set in to 0.16 m apart, and
each walk's bones are measured by the clearance study's own code. The
file's pubis lies to the right of the midline and is lopsided, so which leg
meets it hangs on where it is put. The legs are held against it again with
it moved to the left by one to four centimetres, about twice as far as it
takes to centre it.

`--verify` writes nothing and fails unless the saved table is what it finds.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_clear
import bones_hip_walk
import numpy as np
from bones import clear, legs, simm
from bones.hips import apart
from bones.legs import Leg
from bones.simm import Array
from bones.table import differing, dump, tidy
from bones_balance import Scales
from bones_hip_walk import HIPS, SIDES, each, quiet
from bones_stand import LEFT, STANDS_IN, joints
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v21"
DOCS = ROOT / "docs" / "bones"
FOUND, STOOD, JOINED = bones_hip_walk.FOUND, bones_hip_walk.STOOD, bones_hip_walk.JOINED
WALKED, CLEARED = DOCS / "v11" / "walk.json", DOCS / "v12" / "clear.json"
ALLIGATOR, TINAMOU = DOCS / "v19" / "gator.json", DOCS / "v20" / "bird.json"
OUT = DOCS / "v21" / "let_out.json"
SHAPES = bones_clear.SHAPES
FILM = ROOT / "build" / "bones" / "v21" / "let_out.npz"
# The rule as written, and the leg let out by its own file's ranges.
UPRIGHT, OWN = "upright", "own"
# How the feet are set, in metres apart or where the model rests them, and which walk of the hip walk study's each is with the rule as written.
CASE = "wide_midline"
TRACKS: dict[str, tuple[float | None, int]] = {"under": (None, 0), "set_in": (0.16, 2)}
# How far the file's pubis is moved across, in metres, to see whether the answer hangs on where the file has it.
SHIFTS = (-0.01, -0.02, -0.03, -0.04)
# How many frames are measured at a time, how many jobs run at once, and how nearly a saved table has to agree.
PIECE = 40
JOBS = 8
AGREES = 1e-4
# How far from its mirror image a left leg may lie, in metres.
ALIKE = 1e-6

ABOUT = {
    "units": "metres and degrees, in the model's own axes: X forward, Y up, Z to the right, with the ground at Y = 0. A hip is told as every hip here is: abduction tilts the plane the leg folds in"
    " outward from upright, and rotation turns that plane outward from straight ahead",
    "leans": "the pose each rule leans toward, by the hip's two sideways turns. Every other joint is leant toward as the rule was written. upright: neither turned. own: the middle of the Tyrannosaurus"
    " file's ranges. tinamou and alligator: the middle of those animals' own ranges, in degrees, from the tables of the two studies that held this rule to them",
    "control": "the two walks with the rule as written, held against the hip walk study's saved walks and the clearance study's saved counts. The tool writes nothing unless both are as saved",
    "walks": "each lean with the feet under the hips and set in. track_m: how far apart the feet's lines are. found: the frames for which a pose was found, of asked. carried_m: how far the pelvis goes from side to side."
    " off_target_m: the farthest the weight falls from where it is told to. joints: for each coordinate, its range, the least and the most used and in how many frames it is at an end of its range",
    "knee": "for each leg, out_m: how far the knee's centre lies outward of the hip's, least, median and most over the walk, and moved_m: how far it lies from where the rule as written puts it in the same frame,"
    " both told from the hip, median and most",
    "crossing": "the clearance study's counts, of the walk's frames. legs: a bone of one leg passes through a bone of the other. pelvis: a bone of a leg passes through a bone of the file's pelvis, by which bone and by which leg."
    " neither: the frames in which neither happens. least_beside_m: the least sideways gap between the legs, less than nothing where they overlap",
    "pubis": "sideways_m: how far the file's pubis reaches to the left and to the right of the place midway between the hips. pubis_moved, under a walk's crossing: the frames in which a leg passes through"
    " the pubis once it is moved across by_m, less than nothing being to the animal's left, and by which leg. The scanned hip holds no pubis",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the leg model")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where every walk's poses and measures are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


@dataclass(frozen=True)
class Subject:
    """Whose legs are walked: how the leg is told, which segments of each carry bones from the hip down, what they hang from, its pubis and the piece of ground a pose is read from."""

    leg: Leg
    parts: tuple[tuple[str, ...], tuple[str, ...]]
    pelvis: str
    pubis: str
    stands_in: str


REX = Subject(legs.TYRANNOSAURUS, bones_clear.LEGS, bones_clear.PELVIS, "pubis3", STANDS_IN)


def halfway(ranges: Mapping[str, Sequence[float]], leg: Leg = REX.leg) -> dict[str, float]:
    """The middle of a recorded animal's ranges for the hip's two sideways turns, which every leg here is told by the same names."""
    return {name: (float(ranges[name][0]) + float(ranges[name][1])) / 2 for name in leg.hip}


def leaned(model: simm.Model, theirs: Mapping[str, Mapping[str, float]], leg: Leg = REX.leg) -> dict[str, dict[str, float]]:
    """What each rule leans the hip's two sideways turns toward: as written, by this file's own ranges, and by as many degrees as each other animal's."""
    own = legs.leaning(leg, model)
    out = {UPRIGHT: {name: own["upright"][name] for name in leg.hip}, OWN: {name: own["hips"][name] for name in leg.hip}, **{animal: dict(turns) for animal, turns in theirs.items()}}
    for lean, turns in out.items():
        for name, value in turns.items():
            if not model.coordinates[name].low <= value <= model.coordinates[name].high:
                raise ValueError(f"{lean}: {name} is leant toward {value:.1f} degrees, where its file does not let it go")
    return out


def readied(w: Scales, turns: Mapping[str, float]) -> Scales:
    """The same model made to lean both its hips' sideways turns toward so many degrees."""
    both = {f"{name}{side}": value for name, value in turns.items() for side in ("", LEFT)}
    if not set(both) <= set(w.st.model.coordinates):
        raise ValueError(f"the model has no coordinate {sorted(set(both) - set(w.st.model.coordinates))}")
    return replace(w, st=replace(w.st, fold={**w.st.fold, **both}))


def alike(model: simm.Model, turns: Mapping[str, float], pelvis: str, leg: Leg = REX.leg) -> None:
    """Refuse a model whose left leg, given the turns its right one is given, is not its mirror image: the two would not be let out the same way."""
    world = simm.placed(model, {f"{name}{side}": value for name, value in turns.items() for side in ("", LEFT)}, pelvis)
    middle = float(np.mean([world[f"{leg.bones[0]}{side}"][clear.SIDE, 3] for side in ("", LEFT)]))
    for bone in leg.bones:
        right, left = np.array(world[bone][:3, 3]), np.array(world[f"{bone}{LEFT}"][:3, 3])
        left[clear.SIDE] = 2 * middle - left[clear.SIDE]
        if float(np.abs(right - left).max()) > ALIKE:
            raise ValueError(f"with both hips turned {dict(turns)} the left {bone} is not the right one's mirror image")


def walked(job: tuple[Scales, float, float, float | None, Sequence[str]]) -> tuple[dict[str, Any], dict[str, Array]]:
    """One walk: what the hip walk study says of one, and its poses as matrices."""
    w, drop, length, track, order = job
    told, frames = bones_hip_walk.trodden_to(w, drop, length, track)
    return told, bones_hip_walk.posed(w, frames, order) if told["gave_out"] is None else {}


def knees(world: Array, control: Array, order: Sequence[str], leg: Leg = REX.leg) -> dict[str, Any]:
    """How far out of its hip each knee is held, and how far it is from where the rule as written holds it, both told from the hip."""
    out: dict[str, Any] = {}
    for side, end, outward in zip(SIDES, ("", LEFT), (1.0, -1.0), strict=True):
        hip, knee = (order.index(f"{bone}{end}") for bone in leg.bones[:2])
        here, there = (each[:, knee, :3, 3] - each[:, hip, :3, 3] for each in (world, control))
        across, off = outward * here[:, clear.SIDE], np.linalg.norm(here - there, axis=1)
        out[side] = {"out_m": [float(across.min()), float(np.median(across)), float(across.max())], "moved_m": [float(np.median(off)), float(off.max())]}
    return out


def aside(shape: clear.Shape, rest: Array, by: float) -> clear.Shape:
    """A bone of the pelvis moved straight across the animal, in the pelvis's own frame."""
    move = np.eye(4)
    move[clear.SIDE, 3] = by
    return clear.joined([(simm.moved(shape.corners, np.linalg.inv(rest) @ move @ rest), shape.faces)])


def pressed(job: tuple[Mapping[str, clear.Shape], clear.Shape, str, Sequence[str], Array]) -> NDArray[np.bool_]:
    """In which frames each part passes through one bone of the pelvis, by the clearance study's own count."""
    parts, bone, pelvis, order, world = job
    out = np.zeros((len(world), len(parts)), dtype=np.bool_)
    for frame, here in enumerate(world):
        there = bone.at(here[order.index(pelvis)])
        for k, (name, part) in enumerate(parts.items()):
            out[frame, k] = clear.crossed(part.at(here[order.index(name)]), there)[0] > 0
    return out


def counted(series: Mapping[str, Array], over: Mapping[float, NDArray[np.bool_]], asked: Any, hanging: Any, parts: Sequence[str], down: Array, who: Subject = REX) -> dict[str, Any]:
    """The counts of one walk's crossings this study tells."""
    whole = bones_clear.summed(series, asked, bones_clear.grouped(who.parts), hanging, down, who.parts, who.pelvis)
    pelvis = whole[who.pelvis]
    hung = np.asarray(series[f"{who.pelvis}.crossing"]) > 0

    def by_leg(through: Any, columns: Sequence[str]) -> dict[str, int]:
        return {side: int(through[:, [k for k, part in enumerate(columns) if part in leg]].any(axis=1).sum()) for side, leg in zip(SIDES, who.parts, strict=True)}

    return {
        "legs": whole["legs"]["through_frames"],
        "pelvis": pelvis["through_frames"],
        "neither": whole["clear_frames"],
        "by_bone": {name: one["through_frames"] for name, one in pelvis["bones"].items()},
        "by_leg": by_leg(hung, [part for part, _ in hanging]),
        "by_floor_m": whole["by_floor_m"],
        "least_beside_m": {name: one["least_beside_m"] for name, one in whole["groups"].items()},
        "pubis_moved": [{"by_m": by, "through": int(through.any(axis=1).sum()), "by_leg": by_leg(through, parts)} for by, through in over.items()],
    }


def study(
    filed: simm.Model, model: simm.Model, stood: Mapping[str, Any], before: Mapping[str, Any], cleared: Mapping[str, Any], shapes: Mapping[str, Any], theirs: Mapping[str, Mapping[str, float]], jobs: int = 1, who: Subject = REX
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything the table holds but its source, and what the picture tool reads.

    `filed` is the model as its file has it, where the bones were placed, and
    `model` the same with its hips and its mass centre where the walk has them.
    """
    leg, pelvis = who.leg, who.pelvis
    legs.fits(leg, model)
    legs.hangs(leg, model)
    leans = leaned(model, theirs, leg)
    for turns in leans.values():
        alike(model, turns, pelvis, leg)
    drop, length = float(stood["own_height"]["drop_m"]), float(before["track"]["step_m"])
    order = sorted(model.segments)
    plain = bones_balance.scales(model)
    names = [(f"{lean}.{feet}", lean, feet) for lean in leans for feet in TRACKS]
    rest = np.array([simm.placed(filed, None, who.stands_in)[name] for name in order], dtype=np.float64)
    film: dict[str, Any] = {
        "segments": np.array(order),
        "pelvis": np.array([pelvis]),
        "rest": rest,
        "bones": np.array([bone for name in order for bone in model.segments[name].bones]),
        "bone_segment": np.array([name for name in order for _ in model.segments[name].bones]),
        "walks": np.array([name for name, _, _ in names]),
    }
    parts, hips, told_of = bones_clear.shaped(shapes, film, who.parts, pelvis)
    shifted = {by: aside(hips[who.pubis], rest[order.index(pelvis)], by) for by in SHIFTS}
    asked, hanging = bones_clear.pairs(who.parts), bones_clear.hung(list(hips), who.parts)
    solved = each(walked, [(readied(plain, leans[lean]), drop, length, TRACKS[feet][0], order) for _, lean, feet in names], jobs)
    poses = {name: pose for (name, _, _), (_, pose) in zip(names, solved, strict=True) if pose}
    if any(f"{UPRIGHT}.{feet}" not in poses for feet in TRACKS):
        raise SystemExit("bones let out: the rule as written does not walk as the hip walk study walked it")
    # A walk is measured a few frames at a time, so that no job is much longer than another.
    pieces = [(name, first) for name, pose in poses.items() for first in range(0, len(pose["world"]), PIECE)]
    cut = [(order, poses[name]["world"][first : first + PIECE]) for name, first in pieces]
    done = each(bones_clear.measured, [(parts, hips, *piece, asked, hanging, pelvis) for piece in cut], jobs)
    moved = iter(each(pressed, [(parts, bone, pelvis, order, pose["world"]) for pose in poses.values() for bone in shifted.values()], jobs))
    series: dict[str, dict[str, Array]] = {}
    over: dict[str, dict[float, NDArray[np.bool_]]] = {}
    for name in poses:
        mine = [k for k, (walk, _) in enumerate(pieces) if walk == name]
        series[name] = {key: np.concatenate([done[k][key] for k in mine]) for key in done[0]}
        over[name] = {by: next(moved) for by in shifted}
    walks: dict[str, Any] = {}
    for (name, lean, feet), (told, _) in zip(names, solved, strict=True):
        walks[name] = {"lean": lean, "feet": feet, **told}
        if name in poses:
            world = poses[name]["world"]
            walks[name]["knee"] = knees(world, poses[f"{UPRIGHT}.{feet}"]["world"], order, leg)
            walks[name]["crossing"] = counted(series[name], over[name], asked, hanging, list(parts), poses[name]["down"], who)
    control = {}
    for feet, (_, at) in TRACKS.items():
        mine, saved, tallied = walks[f"{UPRIGHT}.{feet}"], before["track"]["series"][CASE]["walks"][at], cleared["walks"][f"{CASE}.{at}"]
        gap = differing(quiet({key: mine[key] for key in saved}), quiet(saved), within=AGREES)
        have, want = [mine["crossing"][key] for key in ("legs", "pelvis", "neither")], [tallied["legs"]["through_frames"], tallied[pelvis]["through_frames"], tallied["clear_frames"]]
        if gap or have != want:
            raise SystemExit(f"bones let out: with the rule as written and the feet {feet}, the walk is not the one saved: {gap or f'it crosses in {have} frames and not {want}'}")
        control[feet] = {"walk": f"{CASE}.{at}", "differs": gap, "crosses_as_counted": want}
    reaches = [float(value) for value in told_of[who.pubis]["sideways_m"]]
    found = {"step_m": length, "hips_m": apart(model, *HIPS), "leans": leans, "control": control, "pubis": {"sideways_m": reaches}, "walks": walks}
    film.update({f"{name}.{key}": item for name, pose in poses.items() for key, item in pose.items()})
    film.update({f"{name}.{key}": item for name, one in series.items() for key, item in one.items()})
    film.update({"pairs": np.array(["/".join(pair) for pair in asked]), "pelvis_pairs": np.array(["/".join(pair) for pair in hanging]), "parts": np.array(list(parts)), "hips": np.array(list(hips))})
    for name, shape in (*parts.items(), *hips.items()):
        film[f"shape.{name}.corners"], film[f"shape.{name}.faces"] = shape.corners, shape.faces
    film["walks"] = np.array(list(poses))
    film["marked"] = np.array(clear.marked(film, list(poses)))
    return found, film


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    source = json.loads(FOUND.read_text(encoding="utf-8"))["sources"]["leg"]
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in (("stood", STOOD), ("walked", WALKED), ("cleared", CLEARED), ("joined", JOINED), ("alligator", ALLIGATOR), ("tinamou", TINAMOU))}
    theirs = {"tinamou": halfway(tables["tinamou"]["ranges"]["file"]["walk"]), "alligator": halfway(tables["alligator"]["ranges"])}
    filed = joints(args.leg, source)
    model = bones_hip_walk.shaped(filed, float(tables["joined"]["both"]["hip_centres_apart"]["carried"]), True)
    with np.load(args.shapes, allow_pickle=False) as shapes:
        found, film = study(filed, model, tables["stood"], tables["walked"], tables["cleared"], shapes, theirs, args.jobs)
    for name, one in found["walks"].items():
        wrong = None if one["gave_out"] else bones_hip_walk.unsound(name, one, one["reader"])
        if wrong:
            raise SystemExit(f"bones let out: {wrong}")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "leg": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")},
            "tables": {name: one["version"] for name, one in tables.items()},
            "poses_sha256": str(film["marked"]),
        },
        **tidy(found, 6),
    }
    said = "bones let out: " + " · ".join(
        f"{name} {one['found']} of {one['asked']} frames" + ("" if one["gave_out"] else f", through the pelvis in {one['crossing']['pelvis']} and the other leg in {one['crossing']['legs']}") for name, one in found["walks"].items()
    )
    if args.verify:

        def steady(told: Any) -> Any:
            """A table without what is not the same from one run or one machine to the next."""
            return quiet({**told, "source": {key: value for key, value in told["source"].items() if key != "poses_sha256"}})

        gap = differing(steady(json.loads(args.out.read_text(encoding="utf-8"))), steady(json.loads(dump(table))), within=AGREES)
        if gap:
            raise SystemExit(f"bones let out: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **film)
    print(said)


if __name__ == "__main__":
    main()
