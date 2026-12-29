"""Turn every joint of the scanned Tyrannosaurus tail at once, each by the same share of how far it went alone, and say where the tail goes and what it meets first.

    python -I tools/bones_tail_sweep.py
    python -I tools/bones_tail_sweep.py --verify

The range study bent each of the tail's 41 joints alone to either side,
and the facets study bent each down and up. Both added up what the joints
gave and said that a sum is no pose. This poses the whole tail. Every
joint is turned one way together, each by the same share of its own
limit, from nothing to all of it, and at each share the bones are put
where the joints carry them. Four things are read from the poses, for a
swing to the right, to the left, down and up:

- **reach**: where the tip lies farthest to the side, or lowest or
  highest, and how far round the joints have then turned in all;
- **meets**: the first share at which two parts of the tail that are not
  neighbours, or a part and the hip, pass through each other;
- **ground**: the first share at which a bone of the tail is lower than
  the ground, with the hips as high as the standing study has the
  published legs hold them;
- **equal**: the same with one angle at every joint, which is how
  Mallison (2011) posed a tail, to see what a joint's own limit changes.

A joint's limit is the least, the mean or the greatest of the runs the
two studies made of it, with the chevrons counted, and each is followed.

`tools/bones/sweep.py` says how each is measured and what it follows. The
ground is a place on another animal: the hip joint centres are the
published leg model's, carried to this hip by the hip join study, and the
height is that model's.

Written to docs/bones/v14/sweep.json. `--verify` writes nothing and fails
unless the saved table is what it finds. Only numpy is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import bend, chain, clear, sweep
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v14"
JOINTS = ROOT / "docs" / "bones" / "v6" / "tail.json"
SHAPES = ROOT / "build" / "bones" / "v6" / "tail.npz"
SIDES = ROOT / "docs" / "bones" / "v7" / "range.json"
UPS = ROOT / "docs" / "bones" / "v8" / "facets.json"
JOIN = ROOT / "docs" / "bones" / "v10" / "join.json"
STOOD = ROOT / "docs" / "bones" / "v3" / "stand.json"
OUT = ROOT / "docs" / "bones" / "v14" / "sweep.json"

# The scan's axes: towards the head, up, and to the animal's right.
AXES = ("forward", "up", "right")
FORWARD, UP, RIGHT = 0, 1, 2
# Each way the tail is swung: the table its joints' limits are read from, and the axis its reach is measured along.
WAYS = {"right": ("sides", RIGHT), "left": ("sides", RIGHT), "down": ("ups", UP), "up": ("ups", UP)}
# Which of a joint's limits: the least, the mean and the greatest of its runs, as the first three numbers of its row.
ROWS = ("least", "mean", "most")
LIMITS = "with_chevrons"
# The row the equal angles are held against, and whose path is written.
MAIN = "mean"
# In how many equal steps of the way the tip's place is written.
STEPS = 20
# The hips' heights the ground is put under, as the standing study's table names them.
HEIGHTS = {"walked": "hip_height_m", "at_rest": "rest_hip_height_m"}
# How near the joints handed over must be to the ones the table holds, and how near the model at rest must put a corner to where it was handed over.
SAME = 1e-3
PLACED = 1e-9
WRITTEN = 6
AGREES = 1e-6

ABOUT = {
    "units": "metres, degrees, and shares of a joint's own limit between nothing and one",
    "method": "every joint turned together, each by the same share of how far it went when bent alone; Mallison (2011, Palaeontologia Electronica 14(2):10A)"
    " posed a stegosaur's tail with one angle at every joint, and that is here as `equal`",
    "axes": "a place is given forward, up and to the animal's right, as the scan has its axes; the tail runs backward from the hip",
    "limits": "each joint's limit to the right and to the left from the range study and down and up from the facets study, with the chevrons counted:"
    " the least, the mean and the greatest of that study's runs of the joint",
    "tip": "the corner of the last vertebra farthest from its joint; tip_moved_m is how far it has gone from where the scan has it",
    "turned_deg": "the joints' angles added up, which is how far round the last vertebra has turned",
    "half_by_joint": "the joint, counted from the hip, by which half of the whole turn has been made",
    "farthest": "of the shares tried, the one at which the tip lies farthest from where the scan has it, to the side for a swing to the right or the left"
    " and up or down for the other two; reach_m is how far that is",
    "whole": "every joint as far as it went alone, and at how many joints the two parts the joint joins then cross each other",
    "neighbours_crossing": "at how many joints the two parts the joint joins cross each other, which the search for a first crossing does not ask",
    "path_m": "tip_moved_m at every twentieth of the way from no share to all of it, for the mean limits",
    "meets": "the first share at which two parts cross that are two places or more from each other along the tail, the hip being the first part:"
    " the share before it at which nothing crossed, the share, and each two parts that cross there with how many pairs of their triangles cut"
    " each other and along how long a line. Nothing where no two cross at any share tried",
    "parts": "0 is the hip and 1 to 41 the vertebrae, each with the chevron that hangs under it",
    "ground": "the first share at which a corner of the tail lies below the ground, for each height of the hips. Nothing where none does",
    "heights": "how high the hip joints stand in the standing study's table: as the published legs are walked, and with those legs as their file has them at rest",
    "ground_under": "the hip joint centres the hip join study carried to this hip, the middle of the two, less the height",
    "rest_above_ground_m": "how far the tail's lowest corner lies above the ground where the scan has it",
    "equal": "one angle at every joint: the turn at which the tip reaches farthest, each joint's angle then, how many joints' own limits are less than"
    " that angle, and where the tip lies with the turn at which the tip by the joints' own mean limits reaches farthest, spread alike",
    "not_measured": "no muscle, ligament, cartilage or skin; no leg and no body in front of the hip; a part wholly inside another; a twist; two ways at once",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--joints", type=Path, default=JOINTS, help="the tail joints study's table")
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joints that study handed over")
    parser.add_argument("--sides", type=Path, default=SIDES, help="the range study's table")
    parser.add_argument("--ups", type=Path, default=UPS, help="the facets study's table")
    parser.add_argument("--join", type=Path, default=JOIN, help="the hip join study's table")
    parser.add_argument("--stood", type=Path, default=STOOD, help="the standing study's table")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def limits(tables: Mapping[str, Mapping[str, Any]], joints: int) -> dict[str, dict[str, Array]]:
    """Every joint's limit each way, by which of its runs: the least, the mean and the greatest."""
    out: dict[str, dict[str, Array]] = {}
    for way, (table, _) in WAYS.items():
        rows = np.array([row[: len(ROWS)] for row in tables[table][LIMITS][way]], dtype=np.float64)
        if rows.shape != (joints, len(ROWS)):
            raise SystemExit(f"bones tail sweep: the {table} table has no limit {way} for each of the {joints} joints")
        if bool(np.any(rows < 0.0)) or bool(np.any(np.diff(rows, axis=1) < 0.0)):
            raise SystemExit(f"bones tail sweep: a joint's limits {way} are not its least, its mean and its greatest in that order")
        out[way] = {name: rows[:, index] for index, name in enumerate(ROWS)}
    return out


def ground(join: Mapping[str, Any], stood: Mapping[str, Any]) -> dict[str, float]:
    """How high the ground lies in the scan's frame for each height of the hips."""
    centres = np.array([join[side]["centre"]["carried"] for side in ("right", "left")], dtype=np.float64)
    hips = float(centres[:, UP].mean())
    return {name: hips - float(stood["own_height"][key]) for name, key in HEIGHTS.items()}


def half(angles: Array) -> int:
    """The joint, counted from one, by which half of the angles' sum has been made."""
    summed = np.cumsum(angles)
    return int(np.argmax(summed >= summed[-1] / 2.0)) + 1


def moved(tail: sweep.Chain, turns: Mapping[str, float], rest: Array) -> Array:
    """How far the tip has gone from where the scan has it."""
    out: Array = tail.tip_at(turns) - rest
    return out


def path(tail: sweep.Chain, way: bend.Way, angles: Array, rest: Array, count: int) -> Array:
    """Where the tip goes as some angles are given from nothing to all of them, in `count` equal steps."""
    return np.array([moved(tail, sweep.values(angles * step / count, way), rest) for step in range(count + 1)])


def reach(found: Array, axis: int, total: float) -> dict[str, Any]:
    """Where on a path the tip lies farthest along one axis, and how far round the joints have then turned."""
    at = sweep.farthest(found, axis)
    share = at / (len(found) - 1)
    return {"share": share, "turned_deg": share * total, "tip_moved_m": found[at].tolist(), "reach_m": float(abs(found[at, axis]))}


def beside(tail: sweep.Chain, turns: Mapping[str, float]) -> int:
    """At how many joints of a pose the two parts the joint joins cross each other."""
    return sum(1 for one in sweep.meeting(tail.posed(turns), 1) if one.second - one.first == 1)


def crossing(tail: sweep.Chain, way: bend.Way, own: Array, rest: Array, step: float = sweep.STEP, within: float = sweep.WITHIN) -> dict[str, Any] | None:
    """The first share of some limits at which two parts that are not neighbours cross, which parts, and where the tip then is."""

    def met(share: float) -> list[sweep.Met]:
        return sweep.meeting(tail.posed(sweep.values(sweep.shared(own, share), way)))

    found = sweep.first(lambda share: bool(met(share)), step, within)
    if found is None:
        return None
    clear_to, share = found
    return {
        "clear_to_share": clear_to,
        "share": share,
        "turned_deg": share * float(own.sum()),
        "tip_moved_m": moved(tail, sweep.values(sweep.shared(own, share), way), rest).tolist(),
        "parts": [[one.first, one.second, one.crossing, one.cut] for one in met(share)],
    }


def grounded(tail: sweep.Chain, way: bend.Way, own: Array, under: Mapping[str, float], rest: Array, step: float = sweep.STEP, within: float = sweep.WITHIN) -> dict[str, Any]:
    """For each height of the hips, the first share of some limits at which a corner of the tail lies below the ground, and where the tip then is."""

    def below(level: float) -> Callable[[float], bool]:
        # The hip is no part of the tail: only what hangs behind the first joint is asked.
        return lambda share: sweep.lowest(tail.posed(sweep.values(sweep.shared(own, share), way))[1:], UP) < level

    out: dict[str, Any] = {}
    for name, level in under.items():
        found = sweep.first(below(level), step, within)
        out[name] = None if found is None else {
            "clear_to_share": found[0],
            "share": found[1],
            "turned_deg": found[1] * float(own.sum()),
            "tip_moved_m": moved(tail, sweep.values(sweep.shared(own, found[1]), way), rest).tolist(),
        }
    return out


def alike(tail: sweep.Chain, way: bend.Way, own: Mapping[str, Array], axis: int, rest: Array, by_limits: Mapping[str, Any], count: int) -> dict[str, Any]:
    """The swing with one angle at every joint, held against the swing by the joints' own limits."""
    joints = len(own[MAIN])
    total = float(own[MAIN].sum())
    found = reach(path(tail, way, sweep.equal(total, joints), rest, count), axis, total)
    each = found["turned_deg"] / joints
    same = by_limits["turned_deg"]
    tip = moved(tail, sweep.values(sweep.equal(same, joints), way), rest)
    return {
        "farthest": {"turned_deg": found["turned_deg"], "each_joint_deg": each, "tip_moved_m": found["tip_moved_m"], "reach_m": found["reach_m"]},
        "joints_with_less": {name: int((row < each).sum()) for name, row in own.items()},
        "same_turn": {
            "turned_deg": same,
            "each_joint_deg": same / joints,
            "tip_moved_m": tip.tolist(),
            "from_the_tip_by_limits_m": float(np.linalg.norm(tip - np.asarray(by_limits["tip_moved_m"]))),
        },
    }


def study(tail: sweep.Chain, own: Mapping[str, Mapping[str, Array]], under: Mapping[str, float], step: float = sweep.STEP, within: float = sweep.WITHIN) -> dict[str, Any]:
    """Everything this study finds: the plan, the tail at rest, and each way it is swung."""
    count = round(1.0 / step)
    if count < 1 or count % STEPS:
        raise ValueError(f"the way from no share to all of it is tried in a multiple of {STEPS} steps")
    rest = tail.tip_at({})
    low = sweep.lowest(tail.posed({})[1:], UP)
    ways: dict[str, Any] = {}
    for name, (_, axis) in WAYS.items():
        way = next(one for one in bend.WAYS if one.name == name)
        told: dict[str, Any] = {"does": way.says, "reach_along": AXES[axis]}
        for row in ROWS:
            angles = own[name][row]
            total = float(angles.sum())
            found = path(tail, way, angles, rest, count)
            told[row] = {
                "turned_deg": total,
                "half_by_joint": half(angles),
                "farthest": reach(found, axis, total),
                "whole": {"tip_moved_m": found[-1].tolist(), "neighbours_crossing": beside(tail, sweep.values(angles, way))},
                "meets": crossing(tail, way, angles, rest, step, within),
                "ground": grounded(tail, way, angles, under, rest, step, within),
            }
            if row == MAIN:
                told["path_m"] = found[:: count // STEPS].tolist()
        told["equal"] = alike(tail, way, own[name], axis, rest, told[MAIN]["farthest"], count)
        ways[name] = told
    plan = {
        "shares_tried": count + 1,
        "step": 1.0 / count,
        "found_within": within,
        "parts_apart": sweep.APART,
        "graze_floor_m": clear.FLOOR,
        "limits": LIMITS,
        "rows": list(ROWS),
        "main_row": MAIN,
        "ground_m": dict(under),
    }
    at_rest = {
        "joints": len(tail.parts) - 1,
        "parts": len(tail.parts),
        "tip_m": rest.tolist(),
        "tip_from_last_joint_m": float(np.linalg.norm(tail.tip)),
        "lowest_m": low,
        "neighbours_crossing": beside(tail, {}),
        "rest_above_ground_m": {name: low - level for name, level in under.items()},
    }
    return {"plan": plan, "tail": at_rest, "ways": ways}


def read(shapes: Path, joints: Mapping[str, Any]) -> sweep.Chain:
    """The tail as a chain, if the bones and joints handed over are the ones the joints' table holds and the model at rest puts them where the scan has them."""
    try:
        centres, axes, holds, held = chain.handed(shapes, np.array([row[:3] for row in joints["joints"]]), joints["model"]["allow_deg"], SAME)
    except ValueError as error:
        raise SystemExit(f"bones tail sweep: {error}") from error
    model, meshes = chain.jointed("the scanned tail, swung", centres, axes, holds, bend.CAP, held)
    astray = chain.astray(model, meshes, held, holds[0][0])
    if astray > PLACED:
        raise SystemExit(f"bones tail sweep: the joint model at rest puts a corner {astray:.2e} m from where the scan has it")
    return sweep.chained(model, meshes)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in (("joints", args.joints), ("sides", args.sides), ("ups", args.ups), ("join", args.join), ("stood", args.stood))}
    tail_source, leg_source = tables["joints"]["source"]["tail"], tables["stood"]["source"]
    for name in ("sides", "ups", "join"):
        if tables[name]["source"]["tail"]["sha256"] != tail_source["sha256"]:
            raise SystemExit(f"bones tail sweep: the {name} table was not written from the archive the tail's joints were found in")
    if tables["join"]["source"]["leg"]["sha256"] != leg_source["sha256"]:
        raise SystemExit("bones tail sweep: the hip join study's table was not written from the archive the standing study read")
    tail = read(args.shapes, tables["joints"])
    found = study(tail, limits(tables, len(tail.parts) - 1), ground(tables["join"], tables["stood"]))
    kept = ("what", "doi", "paper", "file", "bytes", "sha256", "licence")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "tail": {key: tail_source[key] for key in kept},
            "leg": {key: leg_source[key] for key in kept},
            "tables": {name: held["version"] for name, held in tables.items()},
            "shapes": named(args.shapes, ROOT),
        },
        **tidy(found, WRITTEN),
    }
    ways = found["ways"]
    met = {name: ways[name][MAIN]["meets"] for name in WAYS}
    down = ways["down"][MAIN]["ground"]["walked"]
    said = (
        f"bones tail sweep: with every joint at the same share of its own mean limit the tip reaches {ways['right'][MAIN]['farthest']['reach_m']:.2f} m to the right"
        f" and {ways['left'][MAIN]['farthest']['reach_m']:.2f} m to the left, the joints then turned {ways['right'][MAIN]['farthest']['turned_deg']:.0f}° and"
        f" {ways['left'][MAIN]['farthest']['turned_deg']:.0f}° in all, {ways['down'][MAIN]['farthest']['reach_m']:.2f} m down and {ways['up'][MAIN]['farthest']['reach_m']:.2f} m up"
        " · parts that are not neighbours first cross "
        + ", ".join(f"{name} at {one['turned_deg']:.0f}°" if one else f"{name} at no share" for name, one in met.items())
        + " · swung down it reaches the ground "
        + (f"at {down['turned_deg']:.0f}° with the hips as walked" if down else "at no share with the hips as walked")
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        gap = differing(saved, json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones tail sweep: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
