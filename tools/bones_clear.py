"""Measure whether the bones of one leg clear the bones of the other in every frame of the walks the hip walk study found.

    python -I tools/bones_clear.py
    python -I tools/bones_clear.py --verify

The hip walk study walked the published leg with its feet's lines from
0.338 m apart down to one line, and said that nothing checked whether one
bone cleared another. This reads the poses that study wrote under build/,
every frame of every walk, and the bones the inventory wrote there, and
measures each bone-bearing part of the right leg against each of the left:

- **through**: in how many frames triangles of one cross triangles of the
  other, and how long the line is along which the two surfaces cut each
  other;
- **apart**: the least distance between a corner of one and a corner of
  the other;
- **beside**: the sideways gap where the two are seen in the same place
  from the side, which is less than nothing where they overlap.

Each part of each leg is also measured against each bone of the pelvis,
through and apart. The thigh is jointed to the pelvis, so it is told
apart from the parts below the knee, which are jointed to none of its
bones.

`tools/bones/clear.py` says how each is measured and what it follows. The
deposit holds one toe, the right foot's, and its left foot is a stand-in
shape that is not a bone. Its other left bones are the right ones'
mirror images, so the left foot here carries the right toe's mirror image.

Written to docs/bones/v12/clear.json, with every frame's measures under
build/ for the picture tool. `--verify` writes nothing and fails unless the
saved table is what it finds. Only numpy and scipy are needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import clear, fit
from bones.simm import Array, moved
from bones.table import differing, dump, named, tidy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v12"
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
FILM = ROOT / "build" / "bones" / "v11" / "film.npz"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
WALKED = ROOT / "docs" / "bones" / "v11" / "walk.json"
OUT = ROOT / "docs" / "bones" / "v12" / "clear.json"
SERIES = ROOT / "build" / "bones" / "v12" / "clear.npz"

# The parts of each leg that carry bones, from the hip down, the right leg's and then the left's.
LEGS = (("femur", "tibiotarsus", "meta", "pes"), ("femur_L", "tibiotarsus_L", "meta_L", "pes_L"))
SIDES = ("right", "left")
# Which way is up.
UP = 1
# How many of those parts, counted from the hip, lie above the knee. The thigh is jointed to the pelvis and the parts below the knee are not.
THIGH = 1
# The part the legs hang from, whose bones are each measured in their own right.
PELVIS = "pelvis"
# Which pairs of a right part and a left part are summed together, by how many parts from the hip each is.
GROUPS: dict[str, Callable[[int, int], bool]] = {
    "thighs": lambda right, left: right < THIGH and left < THIGH,
    "thigh_and_below": lambda right, left: (right < THIGH) != (left < THIGH),
    "below_the_knee": lambda right, left: right >= THIGH and left >= THIGH,
}
# How nearly the saved poses have to agree with the hip walk study's table, in metres, and a saved table with what is found, as a share.
# The floors a walk's frames are also counted with, in metres: none, this study's, and the three longer ones the crossing depth study counted with.
FLOORS = (0.0, clear.FLOOR, 1e-5, 1e-4, 1e-3)
WRITTEN = 1e-6
AGREES = 1e-6
JOBS = 4

T = TypeVar("T")
R = TypeVar("R")

ABOUT = {
    "what": "whether the bones of the published Tyrannosaurus leg model clear each other in every frame of the walks the hip walk study found: each leg's against the other's, and each leg's against the pelvis's",
    "walks": "the hip walk study's eleven: the leg as its file has it, then with its hips at the scanned width and each foot's ground moved in by steps until both feet are on one line,"
    " as the file weighs the pelvis and with the pelvis's mass centre on the midline",
    "pair": "under pairs, a bone-bearing part of the right leg and one of the left, named right/left. A part's bones are taken as one surface",
    "through_frames": "frames in which a triangle of one crosses a triangle of the other, which is no pose the bones could take",
    "most_crossing": "the most pairs of triangles, one of each, that share a line longer than the floor in any frame",
    "floor_m": "under measure, how long a line two triangles must share to be counted as crossing. Two that share less only graze: where one leg is the mirror image of the other,"
    " triangles of the two meet at a point on the plane between them, and the length found for such a pair is what rounding leaves",
    "grazes": "of each walk, what the floor leaves out: the frames in which any two triangles only graze, the most such pairs of triangles in one frame, how often a pair of bones only grazes in a frame and crosses nowhere,"
    " and the frames in which bones only graze and none crosses, which without the floor would have been counted as frames a bone passes through another",
    "by_floor_m": "of each walk, the frames in which a part of one leg passes through a part of the other, and the frames in which a part of a leg passes through a bone of the pelvis,"
    " if two triangles are counted as crossing where they share more than each of five floors: none, this study's, and the three longer ones the crossing depth study counted with",
    "longest_cut_m": "the most those lines come to together in any frame, which is how long the line is along which the two surfaces cut each other, and longest_cut_frame the frame",
    "least_apart_m": "the least distance from a corner of one to a corner of the other. The surfaces are never farther apart and may be nearer by about a triangle's side",
    "seen_together_frames": "frames in which the two are seen in the same square from the side",
    "least_beside_m": "the least sideways gap over those frames: the right bone's least sideways place in a square less the left bone's greatest, the least over the squares they share."
    " Nothing or more and the two cannot touch. Less than nothing is how far one leg's bones would have to be moved to its own side, as they are, to pass wholly outside the other's",
    "overlap_frames": "frames in which that gap is less than nothing",
    "groups": "the same summed over the two thighs, over a thigh and a part below the other knee, and over the parts below both knees. A group's longest cut is the most its pairs' cuts come to together in one frame",
    "stretches": "the walk cut where the feet on the ground change. Of each stretch: its first and last frame, which feet are down, in how many of its frames any part of one leg passes through any part of the other,"
    " the least sideways gap of any pair in it with the pair and the frame, and in how many of its frames a part of a leg passes through a bone of the pelvis",
    "rest": "the same of the one pose the file sets with every coordinate at nothing, taken as a walk of one frame with both feet down. It is the file's own, with the hips as far apart as the file has them",
    "legs": "frames in which any part of one leg passes through any part of the other, and frames in which none does",
    "pelvis": "each part of each leg against each bone of the pelvis, named part/bone, with no sideways gap. through_frames counts the frames in which any part passes through any bone of it."
    " Under bones, of each bone of the pelvis: the frames in which any part of a leg passes through it, and the least distance from a corner of it to a corner of any part."
    " Only the pairs that cross in some frame of the walk are listed, and of the pairs that never do, the one that comes nearest."
    " The thigh is jointed to the pelvis, so the two are also summed apart: thighs for the two thighs, below_the_knee for the six parts that are jointed to no bone of the pelvis, each split by leg",
    "cut_below_hip_m": "how far below the centre of its leg's hip joint the part's triangles that cross lie, from the highest in any frame to the lowest. A cut lies within a triangle's side of that."
    " It tells a cut where a thigh is jointed to the pelvis from one far down the thigh",
    "wide_m": "under bones, how wide a part or a bone of the pelvis is from side to side as the file sets it at rest",
    "sideways_m": "under bones, from where to where it then reaches sideways, counted to the animal's right from the place midway between the two hip joints' centres",
    "clear_frames": "frames in which no part of a leg passes through a part of the other leg or a bone of the pelvis",
    "mirrored_from": "a part whose bones the deposit does not hold and which carries the mirror image of the other leg's",
    "not": "a walk. Every frame is a pose the hip walk study found, which would stay up if it stopped. A sideways gap is a measure of an overlap and not a pose,"
    " each foot has one toe of three, the left foot's is a mirror image, the pelvis's bones are where the file has them in every walk, and the scanned hip is not measured",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--film", type=Path, default=FILM, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table, which names the deposit the bones are from")
    parser.add_argument("--walked", type=Path, default=WALKED, help="the hip walk study's table, which the poses have to be those of")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--series", type=Path, default=SERIES, help="where every frame's measures are written for the picture tool")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many walks are measured at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def each(job: Callable[[T], R], asked: Sequence[T], jobs: int) -> list[R]:
    """One answer for each thing asked, in the order asked, several at once if more than one job is allowed."""
    if jobs <= 1 or len(asked) <= 1:
        return [job(one) for one in asked]
    with ProcessPoolExecutor(max_workers=min(jobs, len(asked))) as pool:
        return list(pool.map(job, asked))


def pairs(legs: Sequence[Sequence[str]] = LEGS) -> list[tuple[str, str]]:
    """Every part of the right leg with every part of the left."""
    return [(right, left) for right in legs[0] for left in legs[1]]


def grouped(legs: Sequence[Sequence[str]] = LEGS) -> dict[str, list[int]]:
    """Which pairs, by their place in the list of pairs, each group sums."""
    asked = [(right, left) for right in range(len(legs[0])) for left in range(len(legs[1]))]
    return {name: [k for k, (right, left) in enumerate(asked) if rule(right, left)] for name, rule in GROUPS.items()}


def hung(bones: Sequence[str], legs: Sequence[Sequence[str]] = LEGS) -> list[tuple[str, str]]:
    """Every part of either leg with every bone of the pelvis, the right leg's parts first and each from the hip down."""
    return [(part, bone) for leg in legs for part in leg for bone in bones]


def stem(bone: str) -> str:
    """A bone file's name without what follows its last dot."""
    return bone.rsplit(".", 1)[0]


def shaped(
    shapes: Mapping[str, Any], film: Mapping[str, Any], legs: Sequence[Sequence[str]] = LEGS, pelvis: str = PELVIS
) -> tuple[dict[str, clear.Shape], dict[str, clear.Shape], dict[str, Any]]:
    """Each bone-bearing part of the two legs as one surface in the part's own frame, each bone of the pelvis in the pelvis's, and what is told of each."""
    order = [str(name) for name in film["segments"]]
    held: dict[str, list[tuple[Array, Any]]] = {name: [] for name in order}
    files: dict[str, list[str]] = {name: [] for name in order}
    for bone, segment in zip(film["bones"], film["bone_segment"], strict=True):
        key = f"leg.{bone}"
        # The deposit's stand-in shapes, which are not bones, were not written by the inventory.
        if f"{key}.points" in shapes:
            back = np.linalg.inv(np.asarray(film["rest"][order.index(str(segment))], dtype=np.float64))
            held[str(segment)].append((moved(np.asarray(shapes[f"{key}.points"], dtype=np.float64), back), np.asarray(shapes[f"{key}.faces"])))
            files[str(segment)].append(str(bone))
    parts: dict[str, clear.Shape] = {}
    told: dict[str, Any] = {}
    for right, left in zip(*legs, strict=True):
        for name in (right, left):
            if held.get(name):
                parts[name] = clear.joined(held[name])
                told[name] = {"files": files[name]}
        for name, other in ((right, left), (left, right)):
            if name not in parts and other in parts:
                parts[name] = clear.mirrored(parts[other])
                told[name] = {"files": [], "mirrored_from": other}
        if right not in parts or left not in parts:
            raise SystemExit(f"bones clear: neither {right} nor {left} has a bone")
    hips = {stem(name): clear.joined([mesh]) for name, mesh in zip(files.get(pelvis, []), held.get(pelvis, []), strict=True)}
    if not hips:
        raise SystemExit(f"bones clear: {pelvis} has no bone")
    for name in hips:
        told[name] = {"files": [f"{name}.asc"], "of": pelvis}
    # The place midway between the two hips at rest: each thigh's frame is set at its hip joint's centre.
    midway = float(np.mean([np.asarray(film["rest"][order.index(leg[0])], dtype=np.float64)[clear.SIDE, 3] for leg in legs]))
    for name, shape in (*parts.items(), *hips.items()):
        across = shape.at(np.asarray(film["rest"][order.index(name if name in parts else pelvis)], dtype=np.float64)).corners[:, clear.SIDE]
        told[name].update(
            corners=len(shape.corners),
            triangles=len(shape.faces),
            open_edges=fit.closed(shape.faces),
            holds_m3=clear.volume(shape.corners, shape.faces),
            longest_side_m=clear.longest(shape),
            wide_m=float(across.max() - across.min()),
            sideways_m=[float(across.min() - midway), float(across.max() - midway)],
        )
    return parts, hips, told


Job = tuple[Mapping[str, clear.Shape], Mapping[str, clear.Shape], Sequence[str], Array, Sequence[tuple[str, str]], Sequence[tuple[str, str]], str]


def measured(job: Job) -> dict[str, Array]:
    """Every pair in every frame of one walk.

    Of a right part and a left one: how far apart, how many of their
    triangles cross and along how long a line, the sideways gap, which is
    not a number where the two share no square, and how many of their
    triangles only graze. Of a part and a bone of the pelvis, under names
    that begin with the pelvis's: the first three and the last, and how
    far below its leg's hip the part's triangles that cross lie, from the
    highest to the lowest, which are not numbers where none does.
    """
    parts, hips, order, world, asked, hanging, pelvis = job
    used = sorted({name for pair in asked for name in pair} | {part for part, _ in hanging})
    at = {name: order.index(name) for name in used}
    size, other = (len(world), len(asked)), (len(world), len(hanging))
    out = {"apart": np.zeros(size), "crossing": np.zeros(size), "cut": np.zeros(size), "beside": np.full(size, np.nan), "grazing": np.zeros(size), "longest": np.zeros(size)}
    out.update({f"{pelvis}.apart": np.zeros(other), f"{pelvis}.crossing": np.zeros(other), f"{pelvis}.cut": np.zeros(other), f"{pelvis}.grazing": np.zeros(other), f"{pelvis}.longest": np.zeros(other)})
    out.update({f"{pelvis}.from": np.full(other, np.nan), f"{pelvis}.to": np.full(other, np.nan)})
    # The thigh of each part's leg, whose frame the file sets at the hip joint's centre.
    thigh = {part: at[leg[0]] for leg in LEGS for part in leg if part in at and leg[0] in at}
    for frame in range(len(world)):
        here = {name: parts[name].at(world[frame, at[name]]) for name in used}
        there = {name: bone.at(world[frame, order.index(pelvis)]) for name, bone in hips.items()}
        trees = {name: cKDTree(one.corners) for name, one in here.items()}
        views = {name: clear.seen(one.fine) for name, one in here.items()}
        for k, (right, left) in enumerate(asked):
            one = clear.met(here[right], here[left], views[right], views[left], trees[right])
            out["apart"][frame, k], out["crossing"][frame, k], out["cut"][frame, k] = one.apart, one.crossing, one.cut
            out["grazing"][frame, k], out["longest"][frame, k] = one.grazing, one.longest
            if one.beside is not None:
                out["beside"][frame, k] = one.beside
        for k, (part, bone) in enumerate(hanging):
            far, _ = trees[part].query(there[bone].corners)
            length, where = clear.touching(here[part], there[bone])
            kept = length > clear.FLOOR
            out[f"{pelvis}.longest"][frame, k] = float(length.max(initial=0.0))
            length, where, out[f"{pelvis}.grazing"][frame, k] = length[kept], where[kept], int((~kept).sum())
            out[f"{pelvis}.apart"][frame, k], out[f"{pelvis}.crossing"][frame, k], out[f"{pelvis}.cut"][frame, k] = float(far.min()), len(length), float(length.sum())
            if len(length):
                below = float(world[frame, thigh[part]][UP, 3]) - where[:, :, UP]
                out[f"{pelvis}.from"][frame, k], out[f"{pelvis}.to"][frame, k] = float(below.min()), float(below.max())
    return out


def stretches(down: Any, sides: Sequence[str] = SIDES) -> list[tuple[int, int, str]]:
    """The walk cut where the feet on the ground change: each stretch's first and last frame, counted from one, and which feet are down in it.

    The hip walk study writes the right foot's ground first and the left
    foot's second, and a foot is named here by its leg.
    """
    held = np.asarray(down, dtype=bool)
    names = ["both" if right and left else sides[0] if right else sides[1] if left else "neither" for right, left in held]
    out: list[tuple[int, int, str]] = []
    start = 0
    for frame in range(1, len(names) + 1):
        if frame == len(names) or names[frame] != names[start]:
            out.append((start + 1, frame, names[start]))
            start = frame
    return out


def least(values: Array) -> tuple[float | None, int | None]:
    """The least of a row of numbers that may have gaps and the frame it is at, counted from one, or neither if all are gaps."""
    if not np.isfinite(values).any():
        return None, None
    frame = int(np.nanargmin(values))
    return float(values[frame]), frame + 1


def through(crossing: Array, cut: Array, apart: Array) -> dict[str, Any]:
    """What is said of one pair over a walk that does not need a side view: in how many frames it crosses, how much at the most, and how near it comes."""
    crossed = crossing > 0
    longest, nearest = int(np.argmax(cut)), int(np.argmin(apart))
    return {
        "through_frames": int(crossed.sum()),
        "most_crossing": int(crossing.max()),
        "longest_cut_m": float(cut[longest]),
        "longest_cut_frame": longest + 1 if crossed.any() else None,
        "least_apart_m": float(apart[nearest]),
        "least_apart_frame": nearest + 1,
    }


def reach(low: Array, high: Array) -> list[float] | None:
    """From the least of one row of numbers with gaps to the greatest of another, or None if all are gaps."""
    if not np.isfinite(low).any():
        return None
    return [float(np.nanmin(low)), float(np.nanmax(high))]


def together(crossing: Array, cut: Array, apart: Array) -> dict[str, Any]:
    """The same of several pairs taken together: frames in which any crosses, the most their cuts come to in one frame, and the nearest any comes."""
    crossed = (crossing > 0).any(axis=1)
    cuts = cut.sum(axis=1)
    return {
        "pairs": int(crossing.shape[1]),
        "through_frames": int(crossed.sum()),
        "longest_cut_m": float(cuts.max()),
        "longest_cut_frame": int(np.argmax(cuts)) + 1 if crossed.any() else None,
        "least_apart_m": float(apart.min()),
    }


def summed(
    series: Mapping[str, Array],
    asked: Sequence[tuple[str, str]],
    groups: Mapping[str, Sequence[int]],
    hanging: Sequence[tuple[str, str]],
    down: Any,
    legs: Sequence[Sequence[str]] = LEGS,
    pelvis: str = PELVIS,
) -> dict[str, Any]:
    """One walk's measures summed over its frames: pair by pair and group by group for the two legs, and for each leg against the pelvis."""
    crossed = series["crossing"] > 0
    both = np.asarray(down, dtype=bool).all(axis=1)
    by_pair: dict[str, Any] = {}
    for k, (right, left) in enumerate(asked):
        beside, frame = least(series["beside"][:, k])
        by_pair[f"{right}/{left}"] = {
            **through(series["crossing"][:, k], series["cut"][:, k], series["apart"][:, k]),
            "seen_together_frames": int(np.isfinite(series["beside"][:, k]).sum()),
            "overlap_frames": int((series["beside"][:, k] < 0.0).sum()),
            "least_beside_m": beside,
            "least_beside_frame": frame,
        }
    by_group: dict[str, Any] = {}
    for name, members in groups.items():
        members = list(members)
        gaps = series["beside"][:, members]
        seen = np.isfinite(gaps).any(axis=1)
        worst = np.full(len(gaps), np.nan)
        worst[seen] = np.nanmin(gaps[seen], axis=1)
        beside, frame = least(worst)
        which = None if frame is None else "{}/{}".format(*asked[members[int(np.nanargmin(gaps[frame - 1]))]])
        by_group[name] = {
            **together(series["crossing"][:, members], series["cut"][:, members], series["apart"][:, members]),
            "overlap_frames": int((worst < 0.0).sum()),
            "least_beside_m": beside,
            "least_beside_frame": frame,
            "least_beside_pair": which,
        }
    hit, cuts, far = series[f"{pelvis}.crossing"], series[f"{pelvis}.cut"], series[f"{pelvis}.apart"]
    low, high = series[f"{pelvis}.from"], series[f"{pelvis}.to"]
    # Only the pairs that cross in some frame are listed, and of the others the one that comes nearest.
    hip_pairs = {
        f"{part}/{bone}": {**through(hit[:, k], cuts[:, k], far[:, k]), "cut_below_hip_m": reach(low[:, k], high[:, k])}
        for k, (part, bone) in enumerate(hanging)
        if (hit[:, k] > 0).any()
    }
    never = [k for k in range(len(hanging)) if not (hit[:, k] > 0).any()]
    spared = None
    if never:
        when, column = (int(number) for number in np.unravel_index(int(np.argmin(far[:, never])), far[:, never].shape))
        spared = {"pair": "{}/{}".format(*hanging[never[column]]), "least_apart_m": float(far[when, never[column]]), "least_apart_frame": when + 1}
    hip_bones: dict[str, Any] = {}
    for bone in dict.fromkeys(bone for _, bone in hanging):
        members = [k for k, (_, name) in enumerate(hanging) if name == bone]
        hip_bones[bone] = {"through_frames": int((hit[:, members] > 0).any(axis=1).sum()), "least_apart_m": float(far[:, members].min())}
    hip_groups: dict[str, Any] = {}
    hung_through = (hit > 0).any(axis=1)
    for name, wanted in (("thighs", True), ("below_the_knee", False)):
        members = [k for k, (part, _) in enumerate(hanging) if any(part in leg[:THIGH] for leg in legs) == wanted]
        told = together(hit[:, members], cuts[:, members], far[:, members])
        told["cut_below_hip_m"] = reach(low[:, members], high[:, members])
        told["by_leg"] = {
            side: int((hit[:, [k for k in members if hanging[k][0] in leg]] > 0).any(axis=1).sum()) for side, leg in zip(SIDES, legs, strict=True)
        }
        hip_groups[name] = told
    anywhere = crossed.any(axis=1)
    grazed = np.hstack([series["grazing"], series[f"{pelvis}.grazing"]])
    only = (grazed > 0) & ~np.hstack([crossed, hit > 0])
    longest, hung_longest = series["longest"].max(axis=1), series[f"{pelvis}.longest"].max(axis=1)
    nearest = np.full(len(crossed), np.nan)
    seen = np.isfinite(series["beside"]).any(axis=1)
    nearest[seen] = np.nanmin(series["beside"][seen], axis=1)
    cut: list[dict[str, Any]] = []
    for first, last, name in stretches(down):
        beside, frame = least(nearest[first - 1 : last])
        at = None if frame is None else first + frame - 1
        cut.append(
            {
                "from": first,
                "to": last,
                "down": name,
                "through_frames": int(anywhere[first - 1 : last].sum()),
                "least_beside_m": beside,
                "least_beside_frame": at,
                "least_beside_pair": None if at is None else "{}/{}".format(*asked[int(np.nanargmin(series["beside"][at - 1]))]),
                "pelvis_through_frames": int(hung_through[first - 1 : last].sum()),
            }
        )
    return {
        "frames": len(crossed),
        "feet_down": {"both": int(both.sum()), "one": int((~both).sum())},
        "clear_frames": int((~anywhere & ~hung_through).sum()),
        "legs": {"through_frames": int(anywhere.sum()), "clear_frames": int((~anywhere).sum())},
        "grazes": {
            "frames": int((grazed > 0).any(axis=1).sum()),
            "most_in_a_frame": int(grazed.sum(axis=1).max()),
            "pairs_of_bones_only_grazing": int(only.sum()),
            "frames_only_grazing": int((only.any(axis=1) & ~anywhere & ~hung_through).sum()),
        },
        "by_floor_m": {f"{floor:g}": {"legs_through_frames": int((longest > floor).sum()), "pelvis_through_frames": int((hung_longest > floor).sum())} for floor in FLOORS},
        "stretches": cut,
        "groups": by_group,
        "pairs": by_pair,
        pelvis: {"through_frames": int(hung_through.sum()), "bones": hip_bones, "groups": hip_groups, "pairs": hip_pairs, "nearest_that_never_crosses": spared},
    }


def told_of(walked: Mapping[str, Any], walk: str) -> dict[str, Any]:
    """What the hip walk study's table says of one of its walks: how far apart its hips and its feet's lines are, where its mass centre is, and how its pelvis and feet go."""
    cases = walked["cases"]
    if "." not in walk:
        case = cases[walk]
        lines = case["feet"]["lines_z"]
        first, second = lines.values()
        return {"hips_m": case["hips_m"], "mass_centre": case["mass_centre"], "feet_lines_m": abs(float(first) - float(second)), "film": case["film"]}
    name, at = walk.split(".")
    one = walked["track"]["series"][name]["walks"][int(at)]
    return {"hips_m": cases[name]["hips_m"], "mass_centre": cases[name]["mass_centre"], "feet_lines_m": float(one["track_m"]), "film": one}


def unlike(walk: str, film: Mapping[str, Any], told: Mapping[str, Any]) -> str | None:
    """Why the poses handed over are not those of the walk the hip walk study's table tells of, or None."""
    world, down, by = film[f"{walk}.world"], np.asarray(film[f"{walk}.down"], dtype=bool), np.asarray(film[f"{walk}.by"], dtype=np.float64)
    said = told["film"]
    if len(world) != said["frames"] or int(down.all(axis=1).sum()) != said["both_down"]:
        return f"the poses of {walk} are not as many, or have not both feet down as often, as the hip walk study's table says"
    sides = (float(by[:, clear.SIDE].min()), float(by[:, clear.SIDE].max()))
    if max(abs(mine - theirs) for mine, theirs in zip(sides, said["pelvis_right_m"], strict=True)) > WRITTEN:
        return f"the pelvis of {walk} is not carried from side to side as the hip walk study's table says"
    return None


def study(shapes: Mapping[str, Any], film: Mapping[str, Any], walked: Mapping[str, Any], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything the table holds but its source, and every frame's measures for the picture tool."""
    walks = [str(name) for name in film["walks"]]
    if walks != walked["film"]["walks"]:
        raise SystemExit("bones clear: the poses handed over are not of the walks the hip walk study's table names")
    told = {walk: told_of(walked, walk) for walk in walks}
    for walk in walks:
        wrong = unlike(walk, film, told[walk])
        if wrong:
            raise SystemExit(f"bones clear: {wrong}")
    order = [str(name) for name in film["segments"]]
    parts, hips, bones = shaped(shapes, film)
    asked, groups, hanging = pairs(), grouped(), hung(list(hips))
    done = each(measured, [(parts, hips, order, np.asarray(film[f"{walk}.world"], dtype=np.float64), asked, hanging, PELVIS) for walk in walks], jobs)
    rest = measured((parts, hips, order, np.asarray(film["rest"], dtype=np.float64)[None], asked, hanging, PELVIS))
    found: dict[str, Any] = {
        "measure": {"square_m": clear.CELL, "points_within_m": clear.FINE * clear.CELL, "sideways": "xyz"[clear.SIDE], "floor_m": clear.FLOOR},
        "bones": bones,
        "pairs": [f"{right}/{left}" for right, left in asked],
        "groups": {name: [f"{asked[k][0]}/{asked[k][1]}" for k in members] for name, members in groups.items()},
        "pelvis_pairs": [f"{part}/{bone}" for part, bone in hanging],
        "rest": summed(rest, asked, groups, hanging, [[True, True]]),
        "walks": {},
    }
    series: dict[str, Any] = {"walks": np.array(walks), "pairs": np.array(found["pairs"]), "pelvis_pairs": np.array(found["pelvis_pairs"])}
    # The surfaces that were measured, each in its own part's frame and the pelvis's bones in the pelvis's, so that what is drawn is what was measured.
    series.update({"parts": np.array(list(parts)), "hips": np.array(list(hips)), "marked": np.array(clear.marked(film, walks))})
    for name, shape in (*parts.items(), *hips.items()):
        series[f"shape.{name}.corners"], series[f"shape.{name}.faces"] = shape.corners, shape.faces
    series.update({f"rest.{key}": values for key, values in rest.items()})
    for walk, one in zip(walks, done, strict=True):
        said = told[walk]
        found["walks"][walk] = {
            "hips_m": said["hips_m"],
            "mass_centre": said["mass_centre"],
            "feet_lines_m": said["feet_lines_m"],
            **summed(one, asked, groups, hanging, film[f"{walk}.down"]),
        }
        for key, values in one.items():
            series[f"{walk}.{key}"] = values
    return found, series


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    source = json.loads(args.found.read_text(encoding="utf-8"))["sources"]["leg"]
    walked = json.loads(args.walked.read_text(encoding="utf-8"))
    if walked["source"]["leg"]["sha256"] != source["sha256"]:
        raise SystemExit("bones clear: the hip walk study's table was not written from the archive the inventory read")
    with np.load(args.shapes, allow_pickle=False) as shapes, np.load(args.film, allow_pickle=False) as film:
        found, series = study(shapes, film, walked, jobs=args.jobs)
        mark = clear.marked(film, [str(name) for name in film["walks"]])
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "leg": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")},
            "tables": {"found": json.loads(args.found.read_text(encoding="utf-8"))["version"], "walked": walked["version"]},
            "poses": {"from": named(args.film, ROOT), "walks": len(found["walks"]), "sha256_of_matrices": mark},
        },
        **tidy(found, 7),
    }
    walks = found["walks"]
    below = {name: one["groups"]["below_the_knee"] for name, one in walks.items()}
    most = max(below, key=lambda name: below[name]["through_frames"])
    fewest = min(below, key=lambda name: below[name]["through_frames"])
    said = (
        f"bones clear: {len(walks)} walks · below the knee a bone of one leg passes through a bone of the other in {below[fewest]['through_frames']} frames of {walks[fewest]['frames']}"
        f" at the fewest ({fewest}, feet's lines {walks[fewest]['feet_lines_m']:.3f} m apart) and in {below[most]['through_frames']} at the most ({most}, {walks[most]['feet_lines_m']:.3f} m)"
        f" · a bone of a leg passes through a bone of the pelvis in {min(one[PELVIS]['through_frames'] for one in walks.values())}"
        f" to {max(one[PELVIS]['through_frames'] for one in walks.values())} frames of a walk"
        f" · neither happens in {min(one['clear_frames'] for one in walks.values())} to {max(one['clear_frames'] for one in walks.values())} frames of a walk"
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        gap = differing(saved, json.loads(dump(table)), within=AGREES)
        if gap:
            other = "" if saved["source"]["poses"]["sha256_of_matrices"] == mark else " (the poses handed over are not the ones the saved table was measured on)"
            raise SystemExit(f"bones clear: the saved table is not what was found{other}: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.series.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.series, **series)
    print(said)


if __name__ == "__main__":
    main()
