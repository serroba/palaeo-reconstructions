"""Set the scanned tail's joints straight by a rule, and say what that does to the tail.

    python -I tools/bones_tail_straight.py --shapes build/bones/v6/tail.npz --build build/bones/v9

The studies that bend a backbone bone by bone first set each joint to a
neutral pose: the two centrum ends that face each other parallel, and the
zygapophyses centred and overlapping as far as they go (Stevens 2013;
Jones et al. 2021, 2024; Díez Díaz et al. 2025). Their authors set it by
hand, a pair of bones at a time. The range and facets studies bent the
scanned tail from where the scan's authors put it, and said so as a
limit. This asks what a rule can do about that.

The rule is the first half of the neutral pose alone, which
`tools/bones/straight.py` tells of: hip to tip, each bone is moved as a
whole until its front end is parallel to the back end of the bone in
front and in line with it, the gap between the middles of the two ends
kept. Which way an end faces is measured twice: from its patch's
triangles, each counted by its area, as the joints study measures it, and
as the flat sheet closest to the patch's outer edge.

The table says how far the two measures of an end differ, how far each
vertebra's own two ends are from parallel, what the rule takes at each
joint, and what it does to the tail by each measure, all of the way and
half of the way: where the tip goes, how far the tail is then bent as it
lies, and on how many joints the facets study's marks are still found.
With `--build` the tail posed half of the way and all of the way by the
first measure is written under `build/`, with a table of its joints
beside the main table, in the form the joints study writes, so that the
range and facets tools bend it as they bent the scan.

Nothing here says where the animal held its tail. `--verify` reads
everything again and fails unless the tables are the saved ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bones import bend, chain, facets, straight
from bones.chain import Face, Shapes
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v9"
JOINTS = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
OUT = ROOT / "docs" / "bones" / "v9"
MAIN = "straight.json"
# The two measures of which way an end faces, and the one the tail is posed by to be bent again: the joints study's own.
MEASURES = ("area", "edge")
POSED_BY = "area"
# How near the joints and ends handed over must be to the ones the table holds, which are written to four figures.
SAME = 1e-3
SAID = {0.5: "half of the way", 1.0: "all of the way"}
# Two ends set parallel come out a millionth of a degree or so from it, which is the rounding of an arccosine near one. Less than this is written as nought.
NOUGHT = 1e-4

ABOUT = {
    "units": "metres and degrees, in the axes the first bones study turned the scan to: X forward, Y up, Z to the animal's right, with the scan's own origin",
    "rule": "hip to tip, each bone is moved as a whole, and none reshaped, until its front end is parallel to the back end of the bone in front and in line with it."
    " The gap between the middles of the two ends is kept. The hip part is not moved. This is the first half of the neutral pose of bone-only studies"
    " (Stevens 2013; Jones et al. 2021, 2024; Díez Díaz et al. 2025), whose authors set it by hand. The second half, the zygapophyses centred and"
    " overlapping as far as they go, is not set",
    "end": "one end of a centrum, as docs/bones/v6/tail.json found it: the largest patch of the bone's surface that faces along the tail",
    "area": "which way an end faces from its patch's triangles, each counted by its area: the joints study's own measure",
    "edge": "which way an end faces as the flat sheet closest to the patch's outer edge. A patch with holes has an edge round each: the outer is the one that reaches farthest across",
    "hip_end_row": "the degrees between the two measures of the hip part's end",
    "ends_row": "for each vertebra: the degrees between the two measures of its front end and of its back end; the degrees its own two ends are from parallel by area and by edge;"
    " by area, how far its two ends close towards each other below and to the animal's right, less than nought where they close above or to the left;"
    " and, by area, how much of the closing below is its front end's lean and how much its back end's, each from square to the line between the two ends' middles",
    "moves_row": "for each joint, by each measure, with the bone in front left where the scan has it: the degrees the line between the two ends' middles swings to lie"
    " the way the end in front faces, the degrees the bone behind turns about the middle of its own end, which is how far the two ends are from parallel,"
    " and how far the middle of the end behind goes",
    "share": "a share of the way is that share of each of those two angles at every joint",
    "posed": "what the tail comes to, by each measure, as it lies, half of the way and all of the way",
    "tip": "the middle of the last vertebra's back end",
    "turned": "the degrees a bone is turned from where the scan has it",
    "bent": "the turn from the line of the centrum in front of a joint to the line of the centrum behind it, as docs/bones/v6/tail.json reads it,"
    " summed along the tail from the second joint: with its sign, down and to the animal's right, and each joint's taken without its sign",
    "sides_found": "on how many joints the facets study's rule finds a pair of marks on both sides, on one side and on neither, with the values it was run with",
    "closest_ends": "the least distance between a corner of one end and a corner of the end that faces it, and its joint",
    "joint_axes": "a joint's axis along the tail is made as the joints study makes it. Its up is the up it had as the scan lies, carried with the bone in front of it:"
    " a tail set all of the way hangs under itself, and the frame's up would turn a joint over",
    "not_measured": "where the animal held its tail, how thick the cartilage of a joint was, and whether an end as found is the surface a joint turned on:"
    " a patch may take in a chevron's facet or leave out the steep part of a hollow",
}

POSE_ABOUT = {
    "units": ABOUT["units"],
    "joint_row": "the joint's centre, the gap between the two ends' middles, the least distance between a corner of one end and a corner of the other,"
    " the degrees between the two ends, how far the end behind lies to the side of the end in front seen along the joint's own axis, which is the way the two"
    " centra's lines run taken together and not the way an end faces, and how far the tail is bent there as it now lies: degrees down, and degrees to the animal's right",
    "axes_row": "the joint's axis along the tail towards the hip, and its axis up",
    "placed_row": "for each vertebra: the degrees it is turned from where the scan has it, and how far the middle of its front end has gone",
    "joint_axes": ABOUT["joint_axes"],
    "model": "as in docs/bones/v6/tail.json: `allow_deg` is how far each turn may be tried either way, and is not how far a joint could turn",
}


@dataclass(frozen=True)
class Tail:
    """The scanned tail as the joints study left it: its bones, what each link holds, and where each centrum end was found."""

    holds: list[list[str]]
    shapes: dict[str, tuple[Array, Any]]
    patches: dict[str, tuple[Any, Any]]
    centres: Array
    axes: Array
    allow: float


def read(path: Path, table: Mapping[str, Any]) -> Tail:
    """The bones and joints handed over, if they are the ones the joints table was written from."""
    try:
        centres, axes, holds, shapes = chain.handed(path, np.array([row[:3] for row in table["joints"]]), table["model"]["allow_deg"], SAME)
    except ValueError as error:
        raise SystemExit(f"bones tail straight: {error}") from error
    with np.load(path, allow_pickle=False) as data:
        patches = bend.ends(data, holds)
    return Tail(holds, shapes, patches, centres, axes, float(table["model"]["allow_deg"]))


def ends(found: Tail, measure: str) -> tuple[Face, list[tuple[Face, Face]]]:
    """The hip part's end and every vertebra's two ends by one measure of the way an end faces. The middle is the same by both."""
    out: list[list[Face]] = []
    for k, held in enumerate(found.holds):
        points, faces = found.shapes[held[0]]
        one = []
        for patch in found.patches[held[0]][0 if k else 1 :]:
            by_area = straight.face(points, faces, patch)
            one.append(by_area if measure == "area" else Face(by_area.centre, straight.edge(points, faces, patch, by_area.normal).normal))
        out.append(one)
    return out[0][0], [(front, back) for front, back in out[1:]]


def agreed(root: Face, found: Sequence[tuple[Face, Face]], table: Mapping[str, Any]) -> None:
    """Stop unless the ends found again by area lie where the joints table has them."""
    mine = np.array([root.centre, *(end.centre for pair in found for end in pair)])
    theirs = np.array([table["hip_end"]["centre"], *(part for row in table["vertebrae"] for part in (row[0:3], row[4:7]))])
    if mine.shape != theirs.shape or float(np.abs(mine - theirs).max()) > SAME:
        raise SystemExit("bones tail straight: the ends found again are not the ones the joints table holds")


def closes(front: Face, back: Face, axes: Array) -> tuple[float, float]:
    """How far a vertebra's two ends close towards each other below and to the right, in the axes of the joint in front of it."""
    fore, lift, across = axes.T
    rear = -back.normal
    below = np.arctan2(float(rear @ lift), float(rear @ fore)) - np.arctan2(float(front.normal @ lift), float(front.normal @ fore))
    right = np.arctan2(float(front.normal @ across), float(front.normal @ fore)) - np.arctan2(float(rear @ across), float(rear @ fore))
    return float(np.degrees(below)), float(np.degrees(right))


def leans(front: Face, back: Face, axes: Array) -> tuple[float, float]:
    """How much of a vertebra's closing below is its front end's and how much its back end's.

    Each end is held to the line between the two ends' middles: an end
    square to that line leans by nought, and one that brings the two ends
    closer together below leans by more. The two add up to the closing
    below.
    """
    fore, lift, _ = axes.T
    line = chain.unit(front.centre - back.centre)
    rear = -back.normal

    def pitch(way: Array) -> float:
        return float(np.arctan2(float(way @ lift), float(way @ fore)))

    return float(np.degrees(pitch(line) - pitch(front.normal))), float(np.degrees(pitch(rear) - pitch(line)))


def put(found: Tail, placed: Sequence[straight.Placed]) -> dict[str, tuple[Array, Any]]:
    """Every bone where its link has been put. A chevron goes with the vertebra it is drawn with."""
    return {name: (placed[k].put(found.shapes[name][0]), found.shapes[name][1]) for k, held in enumerate(found.holds) for name in held}


@dataclass(frozen=True)
class Pose:
    """The tail with its bones put somewhere: the bones, the joints, and each vertebra's two ends where they now are."""

    placed: list[straight.Placed]
    shapes: dict[str, tuple[Array, Any]]
    joints: list[chain.Joint]
    ends: list[tuple[Face, Face]]
    close: list[float]
    bends: list[tuple[float, float]]


def pose(found: Tail, root: Face, ends_: Sequence[tuple[Face, Face]], share: float) -> Pose:
    placed = straight.posed(root, ends_, share)
    shapes = put(found, placed)
    joints = straight.jointed(root, ends_, placed, found.axes[:, :, 1])
    moved = [(here.carried(front), here.carried(back)) for here, (front, back) in zip(placed[1:], ends_, strict=True)]
    close = []
    for k in range(len(joints)):
        front, hind = found.holds[k][0], found.holds[k + 1][0]
        behind = shapes[front][0][np.unique(shapes[front][1][found.patches[front][1]])]
        before = shapes[hind][0][np.unique(shapes[hind][1][found.patches[hind][0]])]
        close.append(straight.closest(behind, before))
    return Pose(placed, shapes, joints, moved, close, chain.bends(moved, joints))


def marked(found: Tail, posed: Pose) -> list[int]:
    """How many sides of each joint the facets study's rule finds a pair of marks on."""
    pairs = bend.pairs(np.array([one.centre for one in posed.joints]), np.array([one.axes for one in posed.joints]), [one.gap for one in posed.joints], found.holds, posed.shapes, found.patches)
    shapes: Shapes = posed.shapes
    return [sum(one is not None for one in facets.sought(pair, shapes).values()) for pair in pairs]


def comes_to(found: Tail, scan: Sequence[tuple[Face, Face]], posed: Pose) -> dict[str, Any]:
    """What a pose comes to along the tail."""
    turned = [straight.angle(here.turn) for here in posed.placed[1:]]
    bends = np.array(posed.bends)
    sides = marked(found, posed)
    tip = posed.ends[-1][1].centre
    return {
        "tip": tip.tolist(),
        "tip_moves": float(np.linalg.norm(tip - scan[-1][1].centre)),
        "last_vertebra_turned": turned[-1],
        "most_turned": [float(max(turned)), int(np.argmax(turned)) + 1],
        "bent_down": [float(bends[:, 0].sum()), float(np.abs(bends[:, 0]).sum())],
        "bent_right": [float(bends[:, 1].sum()), float(np.abs(bends[:, 1]).sum())],
        "sides_found": [sides.count(2), sides.count(1), sides.count(0)],
        "none_found_at": [k + 1 for k, count in enumerate(sides) if count == 0],
        "closest_ends": [float(min(posed.close)), int(np.argmin(posed.close)) + 1],
    }


def middle(values: Sequence[float]) -> list[float | int]:
    """The median of some values, the greatest, and which it is, counted from one."""
    return [float(np.median(values)), float(max(values)), int(np.argmax(values)) + 1]


def study(found: Tail, table: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, tuple[dict[str, Any], dict[str, Any]]]]:
    """The main table, and for each share of the way the posed tail's own table and its bones and joints."""
    by = {measure: ends(found, measure) for measure in MEASURES}
    root, scan = by[POSED_BY]
    agreed(root, scan, table)
    other_root, other = by["edge" if POSED_BY == "area" else "area"]
    own = {measure: [straight.between(front.normal, -back.normal) for front, back in by[measure][1]] for measure in MEASURES}
    leaning = [closes(front, back, found.axes[k]) for k, (front, back) in enumerate(scan)]
    differ = [[straight.between(mine.normal, theirs.normal) for mine, theirs in zip(here, there, strict=True)] for here, there in zip(scan, other, strict=True)]
    lean = [leans(front, back, found.axes[k]) for k, (front, back) in enumerate(scan)]
    rows = [[*two, own["area"][k], own["edge"][k], *leaning[k], *lean[k]] for k, two in enumerate(differ)]
    moves = {measure: straight.moves(*by[measure]) for measure in MEASURES}
    posed: dict[str, dict[str, Any]] = {}
    built: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for measure in MEASURES:
        posed[measure] = {}
        for name, share in (("as_it_lies", 0.0), *straight.SHARES.items()):
            here = pose(found, *by[measure], share)
            posed[measure][name] = comes_to(found, by[measure][1], here)
            if measure == POSED_BY and share:
                built[name] = (pose_table(found, here, share, posed[measure][name], table), saved(found, here))
    below = [row[4] for row in rows]
    main = {
        "rule": {"measures": list(MEASURES), "posed_by": POSED_BY, "shares": dict(straight.SHARES), "near": facets.NEAR, "least": facets.LEAST},
        "hip_end": [straight.between(root.normal, other_root.normal)],
        "ends": rows,
        "moves": {measure: [[one.swing, one.turn, one.step] for one in moves[measure]] for measure in MEASURES},
        "posed": posed,
        "series": {
            "vertebrae": len(scan),
            "joints": len(moves[POSED_BY]),
            "measures_differ_front": middle([row[0] for row in rows]),
            "measures_differ_back": middle([row[1] for row in rows]),
            "own_ends_from_parallel": {measure: middle(own[measure]) for measure in MEASURES},
            "close_below": sum(value > 0 for value in below),
            "close_above": sum(value < 0 for value in below),
            "close_below_summed": float(sum(below)),
            "close_right_summed": float(sum(row[5] for row in rows)),
            "front_ends_lean": [float(sum(front for front, _ in lean)), sum(front > 0 for front, _ in lean)],
            "back_ends_lean": [float(sum(back for _, back in lean)), sum(back > 0 for _, back in lean)],
            "swing": {measure: middle([one.swing for one in moves[measure]]) for measure in MEASURES},
            "turn": {measure: middle([one.turn for one in moves[measure]]) for measure in MEASURES},
            "turn_summed": {measure: float(sum(one.turn for one in moves[measure])) for measure in MEASURES},
            "step": {measure: middle([one.step for one in moves[measure]]) for measure in MEASURES},
            "turn_measures_differ": middle([abs(mine.turn - theirs.turn) for mine, theirs in zip(moves["area"], moves["edge"], strict=True)]),
        },
    }
    return main, built


def pose_table(found: Tail, here: Pose, share: float, comes: Mapping[str, Any], table: Mapping[str, Any]) -> dict[str, Any]:
    """A posed tail's joints in the form of the joints study's table, for the tools that bend a tail."""
    bent: list[tuple[float, float] | tuple[None, None]] = [(None, None), *here.bends]
    moved = [float(np.linalg.norm(here.placed[k + 1].shift + here.placed[k + 1].turn @ centre - centre)) for k, centre in enumerate(np.array([row[0:3] for row in table["vertebrae"]]))]
    return {
        "pose": {
            "share": share,
            "by": POSED_BY,
            "says": f"every bone moved {SAID[share]} to having the two centrum ends at each joint parallel and in line, as docs/bones/v9/{MAIN} tells of",
        },
        "joints": [[*one.centre.tolist(), one.gap, close, one.wedge if one.wedge > NOUGHT else 0.0, one.aside, *bend_] for one, close, bend_ in zip(here.joints, here.close, bent, strict=True)],
        "axes": [[*one.axes[:, 0].tolist(), *one.axes[:, 1].tolist()] for one in here.joints],
        "placed": [[straight.angle(one.turn), far] for one, far in zip(here.placed[1:], moved, strict=True)],
        "series": dict(comes),
        "model": dict(table["model"]),
    }


def saved(found: Tail, here: Pose) -> dict[str, Any]:
    """A posed tail's bones and joints as the joints study saves the scan's."""
    out: dict[str, Any] = {
        "centres": np.array([one.centre for one in here.joints]),
        "axes": np.array([one.axes for one in here.joints]),
        "holds": np.array(json.dumps(found.holds)),
        "allow": np.array(found.allow),
    }
    for name, (points, faces) in here.shapes.items():
        out[f"{name}.points"], out[f"{name}.faces"] = points, faces
    for k, held in enumerate(found.holds):
        front, back = found.patches[held[0]]
        if k:
            out[f"{held[0]}.front"] = front
        out[f"{held[0]}.back"] = back
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joints tools/bones_tail.py wrote with --build")
    parser.add_argument("--joints", type=Path, default=JOINTS, help="the table tools/bones_tail.py wrote, which the shapes must agree with")
    parser.add_argument("--out", type=Path, default=OUT, help="the folder the tables go in")
    parser.add_argument("--build", type=Path, help="also write each posed tail's bones and joints here, for the tools that bend a tail")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the tables are the saved ones")
    args = parser.parse_args(argv)
    table = json.loads(args.joints.read_text(encoding="utf-8"))
    main_, built = study(read(args.shapes, table), table)
    source = {"tail": table["source"]["tail"], "joints": named(args.joints, ROOT)}
    tables = {MAIN: tidy({"about": ABOUT, "version": VERSION, "source": source, **main_})}
    for name, (posed, _) in built.items():
        tables[f"{name}.json"] = tidy({"about": POSE_ABOUT, "version": VERSION, "source": {**source, "posed_by": f"docs/bones/v9/{MAIN}"}, **posed})
    series, whole = tables[MAIN]["series"], tables[MAIN]["posed"][POSED_BY]["whole"]
    said = (
        f"bones tail straight: {series['joints']} joints · the ends at a joint are {series['turn'][POSED_BY][0]:.1f}° from parallel at the median ·"
        f" set all of the way the tip goes {whole['tip_moves']:.2f} m and the last vertebra is turned {whole['last_vertebra_turned']:.0f}°"
    )
    if args.verify:
        for name, made in tables.items():
            gap = differing(made, json.loads((args.out / name).read_text(encoding="utf-8")))
            if gap:
                raise SystemExit(f"bones tail straight: {name} differs from the saved table at {gap}")
        print(f"{said} · agrees with {', '.join(tables)}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, made in tables.items():
        (args.out / name).write_text(dump(made) + "\n", encoding="utf-8")
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
        for name, (_, shapes) in built.items():
            np.savez_compressed(args.build / f"{name}.npz", **shapes)
    print(f"{said} · wrote {', '.join(tables)}")


if __name__ == "__main__":
    main()
