"""Say how far each joint of the scanned tail turns before its bones stop it.

    blender --background --python tools/bones_tail_range.py -- --shapes build/bones/v6/tail.npz

`tools/bones_tail.py` measured a joint in front of each vertebra of the
scanned tail. This bends each of those joints by the published experiment
of Jones, Brocklehurst and Pierce (2021), which `tools/bones/bend.py`
tells of: the vertebra behind is turned about the joint's centre half a
degree at a time, six ways, until the two bones overlap by more than an
allowance or the rims of the two centrum ends that face each other have
closed or opened too far. Each joint is bent eight times, with the gap a
tenth narrower and wider, the allowance smaller and larger, and the rims
held tighter and looser.

The bones are bent from where the scan has them. No bone is first set
straight, and at many joints the two vertebrae already pass through each
other a little before anything is turned. How much is in the table. The
experiment counts an overlap from what it is at rest, so those joints are
bent like the others. A tail whose bones another tool has moved first is
bent the same way when its bones and its joints' table are handed over
with `--shapes` and `--table`: the table then says how it was posed, and
what is written here says so after it.

How much two bones overlap is measured as Blender measures it: the area
of the surface of the solid that lies in both, which its Boolean modifier
makes. The marks on the rims are the corners of each end that lie
farthest up, down, right and left, where the experiment's authors place
theirs by hand.

Two things are measured beside the experiment's own answer. One is how
far the bones alone let a joint turn, with the rims not looked at: the
most the bones allow, as Díez Díaz et al. (2025) measure a sauropod's
tail. The other is the answer with each chevron counted as part of the
vertebra behind its joint, which the experiment's authors, working on
backs, had no cause to try.

The experiment's third limit, on the zygapophyses, is not applied. Bends
down and up are therefore given too large: see `tools/bones/bend.py`.

`--self-test` bends a made-up joint between two blocks, whose answers have
closed forms, then measures three ways wrongly and sees each noticed.
`--verify` bends the tail again and fails unless the table is the saved
one, which takes about fifteen minutes. With `--only 2,12,40` it bends
those joints alone and compares their rows, which takes one. `--sweeps`
also saves every overlap as it was measured at every step, so that
`tools/bones_tail_facets.py` can apply the limit on the zygapophyses
without bending the tail again.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import asin, atan, degrees, floor, hypot
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from bones import bend
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v7"
TABLE = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
OUT = ROOT / "docs" / "bones" / "v7" / "range.json"
# How near the joints handed over must be to the ones the table holds, which are written to four figures.
SAME = 1e-3
# Blender keeps a matrix as single-precision numbers, so a corner it places agrees with the arithmetic to about this.
PLACED = 1e-5
# Where the bones are when the joints' table does not say that they were moved.
AS_SCANNED = "every bone where the scan has it: no bone is set straight first"

ABOUT = {
    "units": "degrees, and shares of a surface or of a distance; metres where a length is given",
    "experiment": "the bending experiment of Jones, Brocklehurst & Pierce (2021, doi:10.1093/iob/obab026), as their paper and their published code give it;"
    " their code was read, not run and not copied",
    "from": "the joints of {found_by}, with {posed}",
    "way": "its name, the turn of the joint it is and whether that turn's positive way, and what it does",
    "overlap": "the area of the surface of what lies in both bones, as a share of the mean of the two vertebrae's areas."
    " At the first joint the bone in front is the hip part, which is no vertebra, and the share is of the first vertebra's own area",
    "marks": "the corners of each of the two facing centrum ends that lie farthest up, down, right and left of the joint's centre",
    "rest_row": "at rest, for each joint: the overlap of the two vertebrae, the overlap with each chevron counted with the vertebra behind its joint,"
    " the area the shares are of in square metres, and how far apart the up, down, right and left marks lie in metres",
    "runs": "eight to a joint and way: the gap narrower and wider by a tenth, the overlap allowed to grow by the smaller and the larger share,"
    " and the rims allowed to close or open by the smaller and the larger share",
    "reach": "the last angle, in half degrees from rest, at which nothing has gone too far",
    "reach_row": "for each joint: the least, the mean and the greatest reach of the eight runs,"
    " and how many of them were stopped by overlap, by squeezed rims, by stretched rims and by nothing before 45 degrees",
    "bones_alone_row": "the same with the rims not looked at, over the four runs that leaves: least, mean, greatest, and how many nothing stopped",
    "rims_alone_row": "the same with the overlap not looked at, over the four runs that leaves: least, mean and greatest",
    "with_chevrons_row": "as reach_row, with the overlap of every chevron either side of the joint counted too",
    "sides_differ": "the median and the greatest difference between a joint's mean reach one way and the other, and the joint with the greatest",
    "closest_marks_at_rest": "the least distance between two marks that face each other, as a share of the gap between the middles of their ends, and its joint",
    "median_reach_by_overlap_at_rest": "the median of the joints' mean reach where the two vertebrae do not overlap at rest, and where they do",
    "not_applied": "the experiment's limit on the zygapophyses, which needs marks placed by hand and which its authors found the usual stop of a bend down or up",
}


@dataclass
class Bench:
    """The bones as Blender objects where the scan has them, and how an overlap is measured and a bone is placed."""

    objects: dict[str, Any] = field(default_factory=dict)
    shut: dict[str, bool] = field(default_factory=dict)
    # What is kept of two solids, how far the joint's centre goes with the bone behind when the gap is changed, and
    # which way Blender turns for a positive angle. The self-test changes each to see that it is noticed.
    operation: str = "INTERSECT"
    midway: float = 0.5
    handed: int = 1

    def add(self, name: str, points: Array, faces: Any) -> None:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(np.asarray(points, dtype=np.float64).tolist(), [], np.asarray(faces).tolist())
        mesh.update()
        made = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(made)
        self.objects[name], self.shut[name] = made, bend.closed(np.asarray(faces))

    def clear(self) -> None:
        for made in self.objects.values():
            mesh = made.data
            bpy.data.objects.remove(made)
            bpy.data.meshes.remove(mesh)
        self.objects, self.shut = {}, {}

    def placed(self, centre: Array, axis: Array, angle: float, slide: Array) -> Matrix:
        """Where the bone behind a joint goes: slid along the tail, then turned about the joint's centre, which has gone part of the way with it."""
        about = Matrix.Translation((np.asarray(centre) + self.midway * np.asarray(slide)).tolist())
        turn = Matrix.Rotation(float(np.radians(self.handed * angle)), 4, np.asarray(axis).tolist())
        return about @ turn @ about.inverted() @ Matrix.Translation(np.asarray(slide).tolist())

    def common(self, one: str, other: str, matrix: Matrix) -> float:
        """The area of the surface of what lies in both of two bones, the second moved by a matrix."""
        first, second = self.objects[one], self.objects[other]
        second.matrix_world = matrix
        cut = first.modifiers.new("common", "BOOLEAN")
        cut.operation, cut.object = self.operation, second
        # The quick solver wants closed surfaces. The hip part has a few open edges far from the tail.
        cut.solver = "MANIFOLD" if self.shut[one] and self.shut[other] else "EXACT"
        graph = bpy.context.evaluated_depsgraph_get()
        graph.update()
        shown = first.evaluated_get(graph)
        mesh = shown.to_mesh()
        area = float(sum(face.area for face in mesh.polygons))
        shown.to_mesh_clear()
        first.modifiers.remove(cut)
        second.matrix_world = Matrix.Identity(4)
        return area


def overlaps(bench: Bench, pair: bend.Pair, matrix: Matrix) -> tuple[float, float]:
    """The overlap across a joint with what is behind it moved: of the two vertebrae, and with every chevron either side counted too."""
    alone = bench.common(pair.front[0], pair.hind[0], matrix)
    rest = sum(bench.common(one, other, matrix) for one in pair.front for other in pair.hind if (one, other) != (pair.front[0], pair.hind[0]))
    return alone / pair.area, (alone + rest) / pair.area


def swept(bench: Bench, pair: bend.Pair, way: bend.Way, wider: float) -> tuple[bend.Swept, bend.Swept]:
    """One turn of a joint measured a step at a time with its gap changed by a share: the vertebrae alone, and with the chevrons."""
    slide = bend.spaced(wider, pair.gap, pair.axes[:, 0])
    axis = pair.axes[:, bend.ABOUT[way.turn]]
    count = bend.steps()
    squeeze, stretch = bend.strained(pair, way, wider, count, bench.midway)
    most = max(bend.ALLOWANCES)
    alone: list[float] = []
    both: list[float] = []
    for k in range(count + 1):
        one, all_ = overlaps(bench, pair, bench.placed(pair.centre, axis, way.sign * bend.STEP * k, slide))
        alone.append(one)
        both.append(all_)
        if alone[-1] - alone[0] > most and both[-1] - both[0] > most:
            break
    return bend.Swept(np.array(alone), squeeze, stretch), bend.Swept(np.array(both), squeeze, stretch)


Turns = dict[str, dict[float, tuple[bend.Swept, bend.Swept]]]


def bent(bench: Bench, pair: bend.Pair, keep: list[Turns] | None = None) -> dict[str, dict[str, list[float | int]]]:
    """What the eight runs come to for each way a joint turns: with every limit, the bones alone, the rims alone, and with the chevrons.

    Every turn as it was measured is added to `keep`, if one is given.
    """
    out: dict[str, dict[str, list[float | int]]] = {kind: {} for kind in bend.KINDS}
    turns: Turns = {way.name: {wider: swept(bench, pair, way, wider) for wider in bend.SPACINGS} for way in bend.WAYS}
    for name, measured in turns.items():
        for kind, row in bend.rows(measured).items():
            out[kind][name] = row
    if keep is not None:
        keep.append(turns)
    return out


def sweeps(kept: Sequence[Turns]) -> dict[str, Array]:
    """Every overlap measured, a joint, a way, a gap and a step at a time: between the vertebrae alone, and with the chevrons.

    A turn is measured only until its overlap has passed every allowance.
    The steps after that are not numbers.
    """
    out = {name: np.full((len(kept), len(bend.WAYS), len(bend.SPACINGS), bend.steps() + 1), np.nan) for name in ("alone", "both")}
    for j, turns in enumerate(kept):
        for w, way in enumerate(bend.WAYS):
            for s, wider in enumerate(bend.SPACINGS):
                for name, one in zip(("alone", "both"), turns[way.name][wider], strict=True):
                    out[name][j, w, s, : len(one.overlap)] = one.overlap
    return out


def rested(bench: Bench, pair: bend.Pair) -> list[float]:
    """A joint before anything is turned: the two overlaps, the area they are shares of, and how far apart its four pairs of marks lie."""
    alone, both = overlaps(bench, pair, Matrix.Identity(4))
    return [alone, both, pair.area, *(float(far) for far in bend.apart(pair.front_marks, pair.hind_marks))]


def study(bench: Bench, found: Sequence[bend.Pair], keep: list[Turns] | None = None) -> dict[str, Any]:
    """The table's rows for every joint, and what they come to along the tail."""
    rest = [rested(bench, pair) for pair in found]
    each = [bent(bench, pair, keep) for pair in found]
    rows = {kind: {way.name: [one[kind][way.name] for one in each] for way in bend.WAYS} for kind in bend.KINDS}
    series = bend.along(rest, rows, [pair.gap for pair in found])
    return {
        "rule": {
            "step_deg": bend.STEP,
            "cap_deg": bend.CAP,
            "gap_wider_by": list(bend.SPACINGS),
            "overlap_may_grow_by": list(bend.ALLOWANCES),
            "rims_may_close_or_open_by": list(bend.STRAINS),
            "runs": len(bend.runs()),
            "marks": list(bend.MARKS),
            "stops": list(bend.STOPS),
        },
        "ways": [[way.name, way.turn, way.sign, way.says] for way in bend.WAYS],
        "rest": rest,
        **rows,
        "series": series,
    }


def read(path: Path, table: dict[str, Any]) -> tuple[Bench, list[bend.Pair]]:
    """The bones and joints handed over, if they are the ones the table was written from, set out to be bent."""
    try:
        found, shapes = bend.handed(path, table, SAME)
    except ValueError as error:
        raise SystemExit(f"bones tail range: {error}") from error
    bench = Bench()
    for name, (points, faces) in shapes.items():
        bench.add(name, points, faces)
    return bench, found


# The made-up joint: two blocks with a gap between them. The block in front is wider and higher than the one behind
# and reaches well below it, so that a corner of whatever turns towards it always meets its flat end. A narrower block
# hangs far enough under the one behind to meet that end, in a bend down, before the rims have closed too far.
GAP, WIDE, HIGH, LONG, HANGS = 0.04, 0.10, 0.07, 0.30, 0.21
TILT = bend.about(np.array([0.3, -0.5, 0.8]), 37.0)
PLACE = np.array([-1.2, 0.4, 0.25])
BOX = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box(low: Sequence[float], high: Sequence[float]) -> Array:
    """The eight corners of a box, in the order `BOX` joins them."""
    out: Array = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)
    return out


def made_up(bench: Bench) -> bend.Pair:
    """A joint between two blocks, tilted and away from nought, with the marks of its rims at the middles of the four sides of the gap."""
    solids = {
        "front": box([GAP / 2, -1.5 * (HIGH + HANGS), -2 * WIDE], [GAP / 2 + LONG, 2 * HIGH, 2 * WIDE]),
        "hind": box([-GAP / 2 - LONG, -HIGH, -WIDE], [-GAP / 2, HIGH, WIDE]),
        "hangs": box([-GAP / 2 - LONG / 2, -HIGH - HANGS, -WIDE / 2], [-GAP / 2, -HIGH, WIDE / 2]),
    }
    for name, corners in solids.items():
        bench.add(name, corners @ TILT.T + PLACE, BOX)
    own = np.array([[0.0, HIGH, 0.0], [0.0, -HIGH, 0.0], [0.0, 0.0, WIDE], [0.0, 0.0, -WIDE]])
    front, hind = (own + [GAP / 2, 0.0, 0.0]) @ TILT.T + PLACE, (own - [GAP / 2, 0.0, 0.0]) @ TILT.T + PLACE
    area = (bend.area(solids["front"], BOX) + bend.area(solids["hind"], BOX)) / 2
    return bend.Pair(("front",), ("hind", "hangs"), PLACE, TILT, GAP, front, hind, area)


def last_step(angle: float) -> float:
    """The last half degree before an angle."""
    return bend.STEP * floor(angle / bend.STEP)


def faults(bench: Bench) -> list[str]:
    """What is wrong with how a bench measures, tried on solids whose answers are known. Nothing, if it measures rightly."""
    found = []
    bench.clear()
    # Two boxes that share a smaller box of known size, and two that share nothing.
    bench.add("one", box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), BOX)
    bench.add("two", box([0.5, 0.2, 0.2], [1.5, 0.8, 0.8]), BOX)
    shared = bench.common("one", "two", Matrix.Identity(4))
    if abs(shared - 1.92) > 1e-6:
        found.append(f"two boxes that share a box of area 1.92 are said to share {shared:.6g}")
    apart = bench.common("one", "two", Matrix.Translation((2.0, 0.0, 0.0)))
    if apart != 0.0:
        found.append(f"two boxes that share nothing are said to share {apart:.6g}")
    # A joint whose bone behind is clear of the bone in front while what hangs under it is not: the two overlaps at rest are not one figure.
    bench.add("far", box([3.0, 0.0, 0.0], [4.0, 1.0, 1.0]), BOX)
    corners = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    hung = rested(bench, bend.Pair(("one",), ("far", "two"), np.zeros(3), np.eye(3), 1.0, corners, corners + [1.0, 0.0, 0.0], 6.0))
    if hung[0] != 0.0 or abs(hung[1] - 1.92 / 6.0) > 1e-6 or hung[2:] != [6.0, 1.0, 1.0, 1.0, 1.0]:
        found.append(f"a joint clear between its two bones, with a third sharing 1.92 of 6 with the bone in front, is said at rest to be {hung}")
    bench.clear()

    pair = made_up(bench)
    corners = np.array([list(corner.co) for corner in bench.objects["hind"].data.vertices])
    for way in bend.WAYS:
        for wider in (0.0, 0.1):
            slide = bend.spaced(wider, pair.gap, pair.axes[:, 0])
            axis = pair.axes[:, bend.ABOUT[way.turn]]
            matrix = np.array(bench.placed(pair.centre, axis, way.sign * 17.0, slide))
            mine = bend.turned(corners + slide, pair.centre + slide / 2, axis, way.sign * 17.0)
            off = float(np.abs(corners @ matrix[:3, :3].T + matrix[:3, 3] - mine).max())
            if off > PLACED:
                found.append(f"{way.name}, gap wider by {wider}: Blender puts a corner {off:.3g} m from where the arithmetic turns it")

    # The whole study of a tail of one joint, so that what gathers the rows is tried as well as what bends.
    whole = study(bench, [pair])
    told = {kind: {name: table[0] for name, table in whole[kind].items()} for kind in bend.KINDS}
    for name, out, extra in (("right", WIDE, 0.0), ("left", WIDE, 0.0), ("down", HIGH, HANGS), ("up", HIGH, 0.0)):
        # A corner of the block behind meets the flat end in front when the block has turned through twice this angle.
        touch = [last_step(degrees(2 * atan((1 + wider) * GAP / 2 / out))) for wider in bend.SPACINGS]
        wanted = [min(touch), sum(touch) / 2, max(touch), 0]
        if told["bones_alone"][name][0] < wanted[0] or told["bones_alone"][name][2] > wanted[2] + 3.0 or told["bones_alone"][name][3] != 0:
            found.append(f"{name}: the blocks alone stop at {told['bones_alone'][name]}, and a corner first meets the end at {wanted[:3]}")
        closed = []
        for wider, _, strain in bend.runs():
            gap = (1 + wider) * GAP
            closed.append(last_step(degrees(2 * (atan(gap / 2 / out) - asin((1 - strain) * gap / (2 * hypot(gap / 2, out)))))))
        if told["reach"][name] != [min(closed), float(np.mean(closed)), max(closed), 0, 8, 0, 0]:
            found.append(f"{name}: the rims stop the blocks at {told['reach'][name]}, and they close too far at {[min(closed), float(np.mean(closed)), max(closed)]}")
        hung = [last_step(degrees(2 * atan((1 + wider) * GAP / 2 / (out + extra)))) for wider in bend.SPACINGS]
        if extra and not (min(hung) <= told["with_chevrons"][name][0] <= told["with_chevrons"][name][2] < min(closed) and told["with_chevrons"][name][3] == 8):
            found.append(f"{name}: with the block that hangs under it the joint stops at {told['with_chevrons'][name]}, and that block first meets the end at {hung}")
        if not extra and told["with_chevrons"][name] != told["reach"][name]:
            found.append(f"{name}: the block that hangs under the joint changes a turn it has no part in")
    for name in ("roll_right", "roll_left"):
        if told["bones_alone"][name] != [bend.CAP, bend.CAP, bend.CAP, 4]:
            found.append(f"{name}: two blocks in line are said to stop each other from rolling, at {told['bones_alone'][name]}")
        if told["reach"][name][3:] != [0, 0, 8, 0]:
            found.append(f"{name}: a roll of the blocks is not stopped by its rims stretching: {told['reach'][name]}")
    rest = whole["rest"][0]
    if rest[:2] != [0.0, 0.0] or max(abs(far - GAP) for far in rest[3:]) > 1e-12:
        found.append(f"the blocks at rest are said to overlap or to lie other than the gap apart: {rest}")
    series = whole["series"]
    near, joint = series["closest_marks_at_rest"]
    if series["joints"] != 1 or any(series["reach_summed"][name] != told["reach"][name][:3] for name in told["reach"]) or abs(near - 1.0) > 1e-9 or joint != 1:
        found.append("a tail of one joint does not come to what its one joint does")
    bench.clear()
    return found


def self_test() -> None:
    wrong = faults(Bench())
    if wrong:
        raise SystemExit("bones tail range: a made-up joint is measured wrongly: " + "; ".join(wrong))
    spoiled = {
        "what lies in either bone is taken for what lies in both": Bench(operation="UNION"),
        "the joint's centre is left behind when the gap is changed": Bench(midway=0.0),
        "Blender turns a bone the other way from the arithmetic": Bench(handed=-1),
    }
    missed = [fault for fault, bench in spoiled.items() if not faults(bench)]
    if missed:
        raise SystemExit("bones tail range: a fault goes unnoticed: " + "; ".join(missed))
    print(f"bones tail range: a made-up joint between two blocks stops where its closed forms put it, six ways, and the check notices {len(spoiled)} faults where it should")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joints tools/bones_tail.py wrote with --build")
    parser.add_argument("--table", type=Path, default=TABLE, help="the table tools/bones_tail.py wrote, which the shapes must agree with")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="bend the tail again, and fail unless the table is the saved one")
    parser.add_argument("--only", help="with --verify, bend these joints alone and compare their rows, which takes a minute and not fifteen: 2,12,40")
    parser.add_argument("--sweeps", type=Path, help="also save every overlap as it was measured at every step, for tools/bones_tail_facets.py")
    parser.add_argument("--self-test", action="store_true", help="bend a made-up joint and measure it wrongly three ways, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def some(args: argparse.Namespace, bench: Bench, found: Sequence[bend.Pair]) -> None:
    """Bend a few joints again and fail unless their rows are the saved ones. What the rows come to along the tail is not looked at."""
    if not args.verify:
        raise SystemExit("bones tail range: a few joints make no table: --only goes with --verify")
    try:
        chosen = sorted({int(number) for number in args.only.split(",")})
    except ValueError:
        chosen = []
    if not chosen or chosen[0] < 1 or chosen[-1] > len(found):
        raise SystemExit(f"bones tail range: --only takes joints from 1 to {len(found)}, as 2,12,40")
    saved = json.loads(args.out.read_text(encoding="utf-8"))
    mine = study(bench, [found[number - 1] for number in chosen])
    for kind in ("rest", *bend.KINDS):
        tables = {"": (mine[kind], saved[kind])} if kind == "rest" else {name: (mine[kind][name], saved[kind][name]) for name in mine[kind]}
        for name, (new, old) in tables.items():
            gap = differing(tidy(new), [old[number - 1] for number in chosen])
            if gap:
                raise SystemExit(f"bones tail range: joints {chosen} differ from the saved table at {kind}.{name}.{gap}")
    print(f"bones tail range: joints {', '.join(str(number) for number in chosen)} bent again agree with {args.out.name}")


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    bench, found = read(args.shapes, table)
    if args.only:
        if args.sweeps:
            raise SystemExit("bones tail range: --sweeps saves the whole tail's turns, and --only bends a few joints")
        some(args, bench, found)
        return
    kept: list[Turns] = []
    found_by = named(args.table, ROOT)
    about = {**ABOUT, "from": ABOUT["from"].format(found_by=found_by, posed=table.get("pose", {}).get("says", AS_SCANNED))}
    whole = tidy({"about": about, "version": VERSION, "source": {"tail": table["source"]["tail"], "found_by": found_by}, **study(bench, found, kept)})
    if args.sweeps:
        args.sweeps.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.sweeps, ways=np.array([way.name for way in bend.WAYS]), gap_wider_by=np.array(bend.SPACINGS), step_deg=np.array(bend.STEP), **sweeps(kept))
    series = whole["series"]
    said = (
        f"bones tail range: {series['joints']} joints bent six ways, {whole['rule']['runs']} runs each ·"
        f" {series['overlap_at_rest']} overlap at rest, {series['past_the_larger_allowance_at_rest']} by more than the larger allowance ·"
        f" summed along the tail: {series['reach_summed']['right'][1]:.0f}° right, {series['reach_summed']['left'][1]:.0f}° left,"
        f" {series['reach_summed']['down'][1]:.0f}° down, {series['reach_summed']['up'][1]:.0f}° up"
    )
    if args.verify:
        gap = differing(whole, json.loads(args.out.read_text(encoding="utf-8")))
        if gap:
            raise SystemExit(f"bones tail range: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(whole) + "\n", encoding="utf-8")
    print(f"{said} · wrote {args.out.name}")


if __name__ == "__main__":
    main()
