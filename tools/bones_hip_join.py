"""Lay the published legs' hip bones on the scanned hip, and say where the published hip joints fall on it.

    python -I tools/bones_hip_join.py --shapes build/bones/v1/bones.npz --build build/bones/v10

Two deposits hold a hip, of two animals. The leg model's pelvis is two
ilia set so close that its legs pass through each other, and its hip
joints are 0.200 m apart, so the first study took no width from it. The
scan's hip part is the vertebrae of the hip and both ilia in one surface,
with no joint marked on it. This lays each of the model's ilia on its
side of the scanned hip, as `tools/bones/fit.py` tells of, with no change
of size, and carries the model's hip joint centre along with its ilium.

The scanned hip is taken as its corners and many points spread over its
surface. Each ilium is points spread over its own surface. A fit is
started from many placings about the middle of its side of the hip, and
the closest ending is taken. The table says how close each ilium ends,
how many startings end where the closest does, and where the others end.
It says where each hip centre lands, how far from the scanned bone, and
how far apart the two are. It says how far the ending moves when fewer or
all of the points are counted, when other points are spread and when the
size is left free. It says how the two sides differ, and how far apart
the feet would be if each leg were carried whole with its ilium.

With `--build` the bones of both deposits are written in the scan's
frame under `build/`: the scan's as they are, each ilium as it was laid,
and each leg turned as the model's frame lies in the scan's and hung with
its hip centre where its ilium carried it.

This joins bones of two animals and says so. It says nothing of how a leg
was held. `--verify` reads everything again and fails unless the table is
the saved one.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bones import bend, fit
from bones.simm import Array
from bones.straight import angle
from bones.table import differing, dump, named, tidy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v10"
BONES = ROOT / "docs" / "bones" / "v1" / "bones.json"
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
OUT = ROOT / "docs" / "bones" / "v10"
MAIN = "join.json"
HIP = "tail.hip.1"
PELVIS = ("ilium", "ischium", "pubis")
LENGTH = np.array([1.0, 0.0, 0.0])
# The seeds of the points spread: over an ilium, over the hip to lay it on, over the hip to measure that, and over an ilium again.
ILIUM, ONTO, OWN, OTHER = 0, 1, 2, 3

ABOUT = {
    "units": "metres and degrees unless a name says centimetres or millimetres; x forward, y up and z to the animal's right, in the scan's frame",
    "method": (
        "each of the model's ilia is laid on the scanned hip by trimmed iterative closest point, turned and shifted and not changed in size:"
        " points spread over the ilium are each matched to the nearest point of the hip, the closest share of them is counted, the turn and"
        " shift that bring those pairs closest are found, and this is repeated until nothing moves"
    ),
    "hip": "the scanned hip is its corners and points spread over its surface; own_surface says how far a point of its own surface lies from the nearest of them",
    "starts": (
        "a fit is started with the ilium's middle on the middle of its side of the hip, shifted by each of the steps along, up and across and"
        " rolled about the length of the body by each of the rolls; endings lists where the startings that settled end, the closest first, with"
        " how many end within `same` of each by where the hip centre is carried"
    ),
    "left_between": "how far the ilium's points end from the nearest point of the hip: the root mean square of the share counted, and of all of them the median, nine in ten and the most",
    "centre": "the model's hip joint centre, carried with its ilium; to_own_ilium and to_scanned_hip are to the nearest corner and the nearest point, and inside says whether it lies within the scanned hip's surface",
    "moved_when": "the fit started again from its ending with one thing changed, and how far the hip centre then goes; a size found with only the closest share counted is no measure of the bone, since a smaller bone can always lie closer",
    "feet_apart": "between the two foot centres with every coordinate of the model at zero: as the model has them, with each leg carried whole by its own ilium's placing, and with both legs turned alike by the turn midway between the two",
    "limits": (
        "two animals: the model is of MOR 555 and the scan of RGM.792000, with parts of BHI 3033 that the mesh does not mark; the distance to the"
        " nearest point is small for any sheet laid on a sheet and does not say that two outlines agree; the scanned hip has no joint marked,"
        " so nothing here checks the centre against a socket; found by a rule, and nobody who knows these bones has looked"
    ),
}


@dataclass(frozen=True)
class Plan:
    """How a fit is run: how many points, where it starts from, and what counts as the same ending."""

    points: int = 6000
    dense: int = 400_000
    keep: float = fit.KEEP
    fewer: float = 0.6
    steps: int = 5000
    along: tuple[float, ...] = (-0.2, -0.1, 0.0, 0.1, 0.2)
    up: tuple[float, ...] = (-0.1, 0.0, 0.1)
    across: tuple[float, ...] = (-0.1, 0.0, 0.1)
    rolls: tuple[float, ...] = (-20.0, 0.0, 20.0)
    same: float = 0.01
    shown: int = 5


@dataclass(frozen=True)
class Side:
    ilium: str
    femur: str
    centre: str
    foot: str
    # Which way across the animal the side lies: its right is +z.
    sign: float


SIDES = {
    "right": Side("leg.ilium_R3.asc", "leg.femur.asc", "centre.hip", "centre.foot", 1.0),
    "left": Side("leg.ilium_L3.asc", "leg.femur_L.asc", "centre.hip_L", "centre.foot_L", -1.0),
}


class Shapes:
    """The bones and joint centres the first study wrote, by name."""

    def __init__(self, held: Mapping[str, Any]) -> None:
        self.held = {name: np.asarray(value) for name, value in held.items()}

    @classmethod
    def read(cls, path: Path) -> Shapes:
        with np.load(path, allow_pickle=False) as found:
            return cls({name: found[name] for name in found.files})

    def points(self, name: str) -> Array:
        return np.asarray(self.held[f"{name}.points"], dtype=np.float64)

    def faces(self, name: str) -> NDArray[np.int64]:
        return np.asarray(self.held[f"{name}.faces"]).astype(np.int64)

    def at(self, name: str) -> Array:
        return np.asarray(self.held[name], dtype=np.float64)

    def bones(self, start: str) -> list[str]:
        return sorted(name[: -len(".points")] for name in self.held if name.startswith(start) and name.endswith(".points"))


def agreed(shapes: Shapes, table: Mapping[str, Any]) -> None:
    """Fail unless the bones are the ones the first study's table tells of."""
    found = (len(shapes.points(HIP)), *(len(shapes.points(side.ilium)) for side in SIDES.values()))
    files = table["leg"]["bone_files"]
    told = (table["tail"]["hip_part"]["corners"], *(files[side.ilium.removeprefix("leg.")]["corners"] for side in SIDES.values()))
    if found != told:
        raise SystemExit(f"bones hip join: the shapes hold {found} corners in the hip and the two ilia, and the first study's table tells of {told}")


def cm(value: float) -> float:
    return 100.0 * float(value)


@dataclass(frozen=True)
class Target:
    """The scanned hip to lay an ilium on, and how finely it is given."""

    onto: fit.Onto
    corners: Array
    faces: NDArray[np.int64]
    # How far a point of the hip's own surface lies from the nearest of the points it is given as, at the median.
    own: float


def target(shapes: Shapes, plan: Plan) -> Target:
    corners, faces = shapes.points(HIP), shapes.faces(HIP)
    onto = fit.Onto(np.vstack([corners, fit.spread(corners, faces, plan.dense, ONTO)]))
    apart, _ = onto.nearest(fit.spread(corners, faces, plan.points, OWN))
    return Target(onto, corners, faces, float(np.median(apart)))


@dataclass(frozen=True)
class Laid:
    """One ilium as it was laid: the points spread over it, every fit started, and where they ended."""

    points: Array
    fits: list[fit.Fit]
    endings: list[fit.Ending]

    @property
    def best(self) -> fit.Fit:
        return self.endings[0].fit


def starting(points: Array, hip: Array, side: Side, plan: Plan) -> list[fit.Placing]:
    """The placings a side's fit is started from."""
    middle = (float(hip[:, 2].min()) + float(hip[:, 2].max())) / 2
    half = hip[side.sign * (hip[:, 2] - middle) > 0]
    first = fit.Placing(np.eye(3), half.mean(axis=0) - points.mean(axis=0))
    shifts = [np.array(step) for step in itertools.product(plan.along, plan.up, plan.across)]
    return fit.starts(first.put(points).mean(axis=0), shifts, [bend.about(LENGTH, roll) for roll in plan.rolls], first)


def lay(shapes: Shapes, hip: Target, side: Side, plan: Plan) -> Laid:
    points = fit.spread(shapes.points(side.ilium), shapes.faces(side.ilium), plan.points, ILIUM)
    fits = fit.many(points, hip.onto, starting(points, hip.corners, side, plan), plan.keep, False, plan.steps)
    endings = fit.endings(fits, shapes.at(side.centre), plan.same)
    if not endings:
        raise SystemExit(f"bones hip join: none of the {len(fits)} startings of {side.ilium} settled in {plan.steps} steps")
    return Laid(points, fits, endings)


def nearest(points: Array, of: Array) -> Array:
    """How far each point is from the nearest of another bone's corners."""
    out: Array = np.asarray(cKDTree(of).query(np.asarray(points, dtype=np.float64).reshape(-1, 3))[0], dtype=np.float64)
    return out


def moved_when(shapes: Shapes, hip: Target, side: Side, laid: Laid, plan: Plan) -> dict[str, Any]:
    """The fit started again from its ending with one thing changed."""
    probe, best = shapes.at(side.centre), laid.best
    there = best.placing.put(probe)
    other = fit.spread(shapes.points(side.ilium), shapes.faces(side.ilium), plan.points, OTHER)
    runs = {
        "fewer_counted": fit.settle(laid.points, hip.onto, best.placing, plan.fewer, False, plan.steps),
        "all_counted": fit.settle(laid.points, hip.onto, best.placing, 1.0, False, plan.steps),
        "other_points": fit.settle(other, hip.onto, best.placing, plan.keep, False, plan.steps),
        "size_free": fit.settle(laid.points, hip.onto, best.placing, plan.keep, True, plan.steps),
    }
    out: dict[str, Any] = {}
    for name, run in runs.items():
        out[name] = {"centre_moves_cm": cm(float(np.linalg.norm(run.placing.put(probe) - there))), "counted_rms_cm": cm(run.near), "settled": run.settled}
    out["fewer_counted"]["share"] = plan.fewer
    out["size_free"]["size"] = runs["size_free"].placing.size
    return out


def told(shapes: Shapes, hip: Target, side: Side, laid: Laid, plan: Plan) -> dict[str, Any]:
    """What is said of one side."""
    best, probe = laid.best, shapes.at(side.centre)
    there = best.placing.put(probe)
    steps = [one.steps for one in laid.fits if one.settled]
    femur = best.placing.put(shapes.points(side.femur))
    return {
        "bone": side.ilium,
        "points": len(laid.points),
        "starts": {"tried": len(laid.fits), "settled": len(steps), "agree": laid.endings[0].count, "steps": [float(np.median(steps)), max(steps)]},
        "endings": [
            {
                "count": ending.count,
                "counted_rms_cm": cm(ending.fit.near),
                "centre_from_closest_cm": cm(float(np.linalg.norm(ending.fit.placing.put(probe) - there))),
            }
            for ending in laid.endings[: plan.shown]
        ],
        "placing": {"turn": fit.about(best.placing.turn).tolist(), "turned": angle(best.placing.turn), "shift": best.placing.shift.tolist()},
        "left_between": {
            "counted_rms_cm": cm(best.near),
            "median_cm": cm(float(np.median(best.apart))),
            "nine_in_ten_cm": cm(float(np.percentile(best.apart, 90))),
            "most_cm": cm(float(best.apart.max())),
        },
        "centre": {
            "model": probe.tolist(),
            "carried": there.tolist(),
            "to_own_ilium_cm": cm(nearest(probe, shapes.points(side.ilium))[0]),
            "to_scanned_hip_cm": cm(hip.onto.nearest(there[None])[0][0]),
            "inside": bool(fit.inside(there[None], hip.corners, hip.faces)[0]),
        },
        "femur": {
            "corners": len(femur),
            "inside": int(fit.inside(femur, hip.corners, hip.faces).sum()),
            "to_own_ilium_cm": cm(nearest(shapes.points(side.femur), shapes.points(side.ilium)).min()),
            "to_scanned_hip_cm": cm(hip.onto.nearest(femur)[0].min()),
        },
        "moved_when": moved_when(shapes, hip, side, laid, plan),
    }


def hung(shapes: Shapes, laid: Mapping[str, Laid]) -> dict[str, fit.Placing]:
    """Each leg turned alike, by the turn midway between the two ilia's, and shifted to put its hip centre where its ilium carried it."""
    turn = fit.halfway(laid["right"].best.placing.turn, laid["left"].best.placing.turn)
    out = {}
    for name, side in SIDES.items():
        centre = shapes.at(side.centre)
        out[name] = fit.Placing(turn, laid[name].best.placing.put(centre) - turn @ centre)
    return out


def both(shapes: Shapes, hip: Target, laid: Mapping[str, Laid]) -> dict[str, Any]:
    """What is said of the two sides together."""
    right, left = SIDES["right"], SIDES["left"]
    own = {name: laid[name].best.placing for name in SIDES}
    alike = hung(shapes, laid)
    at = {name: own[name].put(shapes.at(side.centre)) for name, side in SIDES.items()}
    middle = (float(hip.corners[:, 2].min()) + float(hip.corners[:, 2].max())) / 2

    def apart(placed: Mapping[str, fit.Placing], what: str) -> float:
        return float(np.linalg.norm(placed["right"].put(shapes.at(getattr(right, what))) - placed["left"].put(shapes.at(getattr(left, what)))))

    def femora(placed: Mapping[str, fit.Placing]) -> float:
        return cm(nearest(placed["right"].put(shapes.points(right.femur)), placed["left"].put(shapes.points(left.femur))).min())

    as_is = {name: fit.LEFT_ALONE for name in SIDES}
    # The model's left ilium against its right one mirrored: laid on it with every corner counted, and where that carries the right centre.
    flip = np.array([1.0, 1.0, -1.0])
    mirrored, theirs = shapes.points(right.ilium) * flip, shapes.points(left.ilium)
    mirror = fit.settle(mirrored, fit.Onto(theirs), fit.Placing(np.eye(3), theirs.mean(axis=0) - mirrored.mean(axis=0)), 1.0, False, 3000)
    return {
        "hip_centres_apart": {"model": apart(as_is, "centre"), "carried": apart(own, "centre"), "scanned_hip_wide": float(np.ptp(hip.corners[:, 2]))},
        "sides_differ": {
            "along_cm": cm(at["left"][0] - at["right"][0]),
            "up_cm": cm(at["left"][1] - at["right"][1]),
            "from_the_middle_cm": {"right": cm(at["right"][2] - middle), "left": cm(middle - at["left"][2])},
            "turn_between": angle(own["left"].turn.T @ own["right"].turn),
        },
        "model_sides": {
            "left_ilium_from_right_mirrored_mm": 1000.0 * float(mirror.apart.max()),
            "left_centre_from_right_mirrored_cm": cm(float(np.linalg.norm(mirror.placing.put(shapes.at(right.centre) * flip) - shapes.at(left.centre)))),
        },
        "feet_apart": {"model": apart(as_is, "foot"), "carried_whole": apart(own, "foot"), "turned_alike": apart(alike, "foot")},
        "femora_least_apart_cm": {"model": femora(as_is), "carried_whole": femora(own), "turned_alike": femora(alike)},
        "turned_alike": {"turn": fit.about(alike["right"].turn).tolist(), "turned": angle(alike["right"].turn)},
    }


PLAN = Plan()


def study(shapes: Shapes, plan: Plan | None = None) -> tuple[dict[str, Any], dict[str, Laid]]:
    """The table, and each ilium as it was laid."""
    plan = plan or PLAN
    hip = target(shapes, plan)
    laid = {name: lay(shapes, hip, side, plan) for name, side in SIDES.items()}
    table = {
        "plan": {
            "points": plan.points,
            "hip_points": len(hip.onto.points),
            "keep": plan.keep,
            "steps": plan.steps,
            "same": plan.same,
            "shifts": {"along": list(plan.along), "up": list(plan.up), "across": list(plan.across)},
            "rolls": list(plan.rolls),
        },
        "hip": {"corners": len(hip.corners), "open_edges": fit.closed(hip.faces), "own_surface_median_cm": cm(hip.own)},
        **{name: told(shapes, hip, side, laid[name], plan) for name, side in SIDES.items()},
        "both": both(shapes, hip, laid),
    }
    return table, laid


def joined(shapes: Shapes, laid: Mapping[str, Laid]) -> dict[str, Any]:
    """Every bone in the scan's frame: the scan's as they are, each ilium as it was laid, and each leg hung by its hip centre."""
    out: dict[str, Any] = {}
    for name in shapes.bones("tail."):
        out[f"{name}.points"], out[f"{name}.faces"] = shapes.points(name), shapes.faces(name)
    alike = hung(shapes, laid)
    for name, side in SIDES.items():
        out[f"laid.{name}.points"], out[f"laid.{name}.faces"] = laid[name].best.placing.put(shapes.points(side.ilium)), shapes.faces(side.ilium)
    for name in shapes.bones("leg."):
        if any(part in name for part in PELVIS):
            continue
        placed = alike["left" if name.endswith("_L.asc") else "right"]
        out[f"{name}.points"], out[f"{name}.faces"] = placed.put(shapes.points(name)), shapes.faces(name)
    for name in sorted(shapes.held):
        if name.startswith("centre."):
            out[name] = alike["left" if name.endswith("_L") else "right"].put(shapes.at(name))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones and joint centres tools/bones_inventory.py wrote with --build")
    parser.add_argument("--bones", type=Path, default=BONES, help="the table tools/bones_inventory.py wrote, which the shapes must agree with")
    parser.add_argument("--out", type=Path, default=OUT, help="the folder the table goes in")
    parser.add_argument("--build", type=Path, help="also write every bone in the scan's frame here, for the tools that draw or pose the two together")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the table is the saved one")
    args = parser.parse_args(argv)
    first = json.loads(args.bones.read_text(encoding="utf-8"))
    shapes = Shapes.read(args.shapes)
    agreed(shapes, first)
    found, laid = study(shapes)
    keep = ("what", "doi", "paper", "file", "sha256", "licence")
    source: dict[str, Any] = {"bones": named(args.bones, ROOT), **{name: {key: first["sources"][name][key] for key in keep} for name in ("leg", "tail")}}
    source["tail"]["other_specimen"] = first["sources"]["tail"]["other_specimen"]
    table = tidy({"about": ABOUT, "version": VERSION, "source": source, **found})
    apart = table["both"]["hip_centres_apart"]
    said = (
        f"bones hip join: the model's ilia end {table['right']['left_between']['median_cm']:.2f} cm and {table['left']['left_between']['median_cm']:.2f} cm"
        f" from the scanned hip at the median · the hip centres land {apart['carried']:.3f} m apart and not {apart['model']:.3f} m"
    )
    if args.verify:
        gap = differing(table, json.loads((args.out / MAIN).read_text(encoding="utf-8")))
        if gap:
            raise SystemExit(f"bones hip join: {MAIN} differs from the saved table at {gap}")
        print(f"{said} · agrees with {MAIN}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / MAIN).write_text(dump(table) + "\n", encoding="utf-8")
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.build / "joined.npz", **joined(shapes, laid))
    print(f"{said} · wrote {MAIN}")


if __name__ == "__main__":
    main()
