"""Say how far each joint of the scanned tail bends down and up once the facets of its zygapophyses are looked at.

    python -I tools/bones_tail_facets.py --shapes build/bones/v6/tail.npz --sweeps build/bones/v7/sweeps.npz

`tools/bones_tail_range.py` bent each joint of the scanned tail by two of
the three limits of the experiment of Jones, Brocklehurst and Pierce
(2021), and said that its bends down and up were too large for want of the
third. This applies the third, which `tools/bones/facets.py` tells of: a
bend down stops when the zygapophyses of the two vertebrae have drawn
apart by more than a share of how far they overlap at rest, and a bend up
when they have slid over each other by more than that share.

The experiment's authors place two marks on the left zygapophyseal joint
by hand. Here the marks are found from the bones, on each side, and each
side found is run in its own right. Where no pair is found on either side
the joint keeps the answer of the other two limits.

No bone is bent again. The range tool, run with `--sweeps`, saves how much
the bones overlap at every step of every turn, and this reads that. It
first makes the range study's own rows again from what it reads, and
stops unless they are the saved ones.

Nothing is fitted and no bone is moved from where the scan's authors put
it. A tail whose bones another tool has moved first is read the same way
when its bones, its joints' table, its turns and its range table are
handed over: the joints' table then says how it was posed, and what is
written here says so after it. `--verify` reads everything again and
fails unless the table is the saved one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bones import bend, facets
from bones.chain import Shapes
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v8"
JOINTS = ROOT / "docs" / "bones" / "v6" / "tail.json"
RANGE = ROOT / "docs" / "bones" / "v7" / "range.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
SWEEPS = ROOT / "build" / "bones" / "v7" / "sweeps.npz"
OUT = ROOT / "docs" / "bones" / "v8" / "facets.json"
# How near the joints handed over must be to the ones the table holds, which are written to four figures.
SAME = 1e-3
# Where the bones are when the joints' table does not say that they were moved.
AS_SCANNED = "every bone where the scan has it"

Turns = dict[str, dict[float, tuple[bend.Swept, bend.Swept]]]

ABOUT = {
    "units": "degrees, and shares of a distance; metres where a length or a place is given",
    "experiment": "the bending experiment of Jones, Brocklehurst & Pierce (2021, doi:10.1093/iob/obab026), as their paper and their published code give it;"
    " their code was read, not run and not copied",
    "from": "the joints of {joints} and the turns {turns} was made from, with {posed}",
    "bend": "its name, the turn of the joint it is and whether that turn's positive way, and what it does",
    "marks": "on each side of a joint, the foremost corner of the process of the vertebra behind that reaches forward past the joint's centre above its own centrum end,"
    " and the rearmost corner of the vertebra in front that lies near that process. The experiment's authors place theirs by hand, on the left",
    "near": "within this share of the joint's gap of a corner of the process",
    "least": "a side whose two marks overlap along the tail by less than this share of the gap is taken to have no pair, and the limit is not applied on it",
    "rest_row": "for each joint, its left side and then its right: nothing where no pair is found, or else how far the two marks overlap along the tail,"
    " how many corners the process has, and where the mark on the vertebra behind and the mark on the vertebra in front lie",
    "runs": "eight to a side found, as in {turns}, with a run's share for the rims used for the facets too; a joint with no pair has its eight runs of the other limits",
    "reach": "the last angle, in half degrees from rest, at which nothing has gone too far",
    "reach_row": "for each joint: the least, the mean and the greatest reach of its runs,"
    " and how many of them were stopped by overlap, by squeezed rims, by stretched rims, by the facets and by nothing before 45 degrees",
    "facets_alone_row": "the same with the facets the only limit, over the four runs a side that leaves: least, mean, greatest, and how many nothing stopped. Nothing where no pair is found",
    "with_chevrons_row": "as reach_row, with the overlap of every chevron either side of the joint counted too",
    "by_side_row": "the mean reach of the eight runs of the left side and of the right, or nothing where that side has no pair",
    "before": "the same joints in {turns}, with the facets not looked at",
    "summed_by_side": "the sum along the tail of each joint's mean reach had one side alone been marked: the left where it has a pair and else the right, then the right and else the left",
    "sides_differ": "over the joints with a pair on both sides: the median and the greatest difference between the two sides' mean reach, and the joint with the greatest",
    "steadiness": "what the study comes to with what is near and the least overlap each set lower and higher",
    "not_measured": "whether a process is short or broken, which bone is from which specimen, and how far a living joint slid",
}


def read(shapes: Path, joints: Mapping[str, Any]) -> tuple[list[bend.Pair], Shapes]:
    """The joints as pairs to bend, and the bones, if the file handed over holds the ones the table was written from."""
    try:
        return bend.handed(shapes, joints, SAME)
    except ValueError as error:
        raise SystemExit(f"bones tail facets: {error}") from error


def measured(path: Path, pairs: Sequence[bend.Pair]) -> list[Turns]:
    """Every turn of every joint as the range tool measured it: the overlaps it saved, and the rims worked out again."""
    count = bend.steps()
    with np.load(path, allow_pickle=False) as data:
        ways, wider, step = [str(name) for name in data["ways"]], [float(share) for share in data["gap_wider_by"]], float(data["step_deg"])
        kept = {name: np.asarray(data[name], dtype=np.float64) for name in ("alone", "both")}
    wanted = (len(pairs), len(bend.WAYS), len(bend.SPACINGS), count + 1)
    if ways != [way.name for way in bend.WAYS] or wider != list(bend.SPACINGS) or step != bend.STEP or any(one.shape != wanted for one in kept.values()):
        raise SystemExit(f"bones tail facets: {path.name} does not hold these joints turned these ways")
    out: list[Turns] = []
    for j, pair in enumerate(pairs):
        turns: Turns = {}
        for w, way in enumerate(bend.WAYS):
            turns[way.name] = {}
            for s, share in enumerate(bend.SPACINGS):
                squeeze, stretch = bend.strained(pair, way, share, count)
                both = []
                for name in ("alone", "both"):
                    row = kept[name][j, w, s]
                    steps = int(np.isfinite(row).sum())
                    if steps < 1 or not np.isfinite(row[:steps]).all():
                        raise SystemExit(f"bones tail facets: {path.name} has a turn with a step missing before its last")
                    both.append(bend.Swept(row[:steps], squeeze, stretch))
                turns[way.name][share] = (both[0], both[1])
        out.append(turns)
    return out


def before(turns: Sequence[Turns]) -> dict[str, dict[str, list[list[float | int]]]]:
    """The range study's rows, made again from the turns it measured."""
    out: dict[str, dict[str, list[list[float | int]]]] = {kind: {way.name: [] for way in bend.WAYS} for kind in bend.KINDS}
    for one in turns:
        for name, measured_ in one.items():
            for kind, row in bend.rows(measured_).items():
                out[kind][name].append(row)
    return out


def study(pairs: Sequence[bend.Pair], shapes: Shapes, turns: Sequence[Turns], was: Mapping[str, Mapping[str, Sequence[Sequence[float]]]], near: float = facets.NEAR, least: float = facets.LEAST) -> dict[str, Any]:
    """The table's rows for every joint, and what they come to along the tail. `was` gives the rows with the facets not looked at."""
    found = [facets.sought(pair, shapes, near, least) for pair in pairs]
    rest = [facets.rested(pair, marks) for pair, marks in zip(pairs, found, strict=True)]
    each = [facets.bent(pair, marks, one) for pair, marks, one in zip(pairs, found, turns, strict=True)]
    rows = {kind: {name: [one[kind][name] for one in each] for name in facets.BENDS} for kind in (*facets.KINDS, "by_side")}
    earlier = {kind: {name: was[kind][name] for name in facets.BENDS} for kind in ("reach", "with_chevrons")}
    return {"rest": rest, **rows, "series": facets.along(rest, rows, earlier, [pair.gap for pair in pairs])}


def steadiness(pairs: Sequence[bend.Pair], shapes: Shapes, turns: Sequence[Turns], was: Mapping[str, Mapping[str, Sequence[Sequence[float]]]]) -> dict[str, Any]:
    """What the study comes to with each of the two shares the marks are found with set lower and higher, the other left as it is."""
    out: dict[str, Any] = {}
    for setting, values in facets.TRIED.items():
        out[setting] = {}
        for value in values:
            series = study(pairs, shapes, turns, was, **{setting: value})["series"]
            out[setting][f"{value:g}"] = {"sides_found": series["sides_found"], "reach_summed": {name: row[1] for name, row in series["reach_summed"].items()}}
    return out


def whole(pairs: Sequence[bend.Pair], shapes: Shapes, turns: Sequence[Turns], was: Mapping[str, Mapping[str, Sequence[Sequence[float]]]], source: Mapping[str, Any]) -> dict[str, Any]:
    """The table. `source` says which tail it is, the joints' table and the range table by name, and how the bones were posed."""
    told = {"joints": source["joints"], "turns": source["turns"], "posed": source["posed"]}
    made: dict[str, Any] = tidy(
        {
            "about": {key: says.format(**told) if key in ("from", "runs", "before") else says for key, says in ABOUT.items()},
            "version": VERSION,
            "source": {"tail": source["tail"], "joints": source["joints"], "turns": source["turns"]},
            "rule": {
                "step_deg": bend.STEP,
                "cap_deg": bend.CAP,
                "gap_wider_by": list(bend.SPACINGS),
                "overlap_may_grow_by": list(bend.ALLOWANCES),
                "rims_and_facets_may_move_by": list(bend.STRAINS),
                "runs_a_side": len(bend.runs()),
                "near": facets.NEAR,
                "least": facets.LEAST,
                "sides": [name for name, _ in facets.SIDES],
                "stops": list(facets.STOPS),
                "looked_at_in_order": {name: list(order) for name, order in facets.ORDER.items()},
            },
            "bends": [[one.name, one.turn, one.sign, one.says] for one in map(facets.way, facets.BENDS)],
            **study(pairs, shapes, turns, was),
            "steadiness": steadiness(pairs, shapes, turns, was),
        }
    )
    return made


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joints tools/bones_tail.py wrote with --build")
    parser.add_argument("--sweeps", type=Path, default=SWEEPS, help="the turns tools/bones_tail_range.py wrote with --sweeps")
    parser.add_argument("--joints", type=Path, default=JOINTS, help="the table tools/bones_tail.py wrote, which the shapes must agree with")
    parser.add_argument("--range", type=Path, default=RANGE, help="the table tools/bones_tail_range.py wrote, which the turns must agree with")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the table is the saved one")
    args = parser.parse_args(argv)
    joints = json.loads(args.joints.read_text(encoding="utf-8"))
    earlier = json.loads(args.range.read_text(encoding="utf-8"))
    pairs, shapes = read(args.shapes, joints)
    turns = measured(args.sweeps, pairs)
    was = before(turns)
    gap = differing(tidy(was), {kind: earlier[kind] for kind in bend.KINDS})
    if gap:
        raise SystemExit(f"bones tail facets: the turns in {args.sweeps.name} are not the ones {args.range.name} was made from: {gap}")
    source = {"tail": joints["source"]["tail"], "joints": named(args.joints, ROOT), "turns": named(args.range, ROOT), "posed": joints.get("pose", {}).get("says", AS_SCANNED)}
    made = whole(pairs, shapes, turns, was, source)
    series = made["series"]
    summed, earlier_sum = series["reach_summed"], series["reach_summed_before"]
    said = (
        f"bones tail facets: {series['joints']} joints · a pair of marks on both sides of {series['sides_found'][0]}, on one side of {series['sides_found'][1]}"
        f" and on neither of {series['sides_found'][2]} · summed along the tail: {summed['down'][1]:.0f}° down and not {earlier_sum['down'][1]:.0f}°,"
        f" {summed['up'][1]:.0f}° up and not {earlier_sum['up'][1]:.0f}°"
    )
    if args.verify:
        gap = differing(made, json.loads(args.out.read_text(encoding="utf-8")))
        if gap:
            raise SystemExit(f"bones tail facets: differs from the saved table at {gap}")
        print(f"{said} · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(made) + "\n", encoding="utf-8")
    print(f"{said} · wrote {args.out.name}")


if __name__ == "__main__":
    main()
