"""Say where the weight of a standing Tyrannosaurus falls once its tail has weight of its own and is swung.

    python tools/bones_tail_weight.py            # write the table
    python tools/bones_tail_weight.py --verify   # fail unless the saved table is what is found

The published leg model gives its pelvis the mass of everything that is
not a leg, so the tail is in that lump and cannot move against it. Here
the tail's share, as Hutchinson and others (2011) estimated it for four
adults, is taken out of the lump and spread along the scanned tail's 41
vertebrae by the hull round each. Nothing is added: with the tail where
the scan has it the animal weighs what the file says and its weight falls
where the file puts it.

The animal stands as the walking study at the scanned hip's width stood
it, with its weight over the middle of its two feet. The tail is then
swung as the tail swing study swung it, every joint by the same share of
its own limit, and for each swing this says how far the animal's weight
goes, whether it leaves the ground the feet touch, and whether the tail
alone could bring it over one foot, which is what a step asks for. It also
says where the weight would fall with no tail at all.

A swing here ends where something ends it: the tail's own bones, as the
tail swing study found them, or the ground or a leg, which are asked here
of the pose the animal stands in.

It reads the saved tables of the studies before it and, from `build/`, the
tail's bones, the legs' bones and the standing pose. It moves nothing that
is not the tail.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_tail_sweep as swept
import numpy as np
from bones import balance, bend, clear, simm, sweep, tail_weight, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v15"
SWUNG = ROOT / "docs" / "bones" / "v14" / "sweep.json"
WEIGHED = ROOT / "docs" / "bones" / "v4" / "balance.json"
WALKED, FILM, LEGS = walks.UPRIGHT.table, walks.UPRIGHT.poses, walks.UPRIGHT.shapes
OUT = ROOT / "docs" / "bones" / "v15" / "weight.json"

FORWARD, UP, RIGHT = swept.FORWARD, swept.UP, swept.RIGHT
# The walk whose first frame is the stance: hips at the scanned width, the pelvis's mass centre midway between them.
STANCE = walks.UPRIGHT.name
CASE = "wide_midline"
THIGHS = ("femur", "femur_L")
# What can stop a swing, as the page names them.
OWN, GROUND, LEG, LIMIT = "its own bones", "the ground", "a leg", "its joints' limits"
# Hutchinson and others (2011), Table 4: the tail of each adult, in kilograms and as a share of that model's body, in its lightest and heaviest version.
PUBLISHED: dict[str, Any] = {
    "what": "body segment masses of four adult Tyrannosaurus, each fleshed out twice, as lightly and as heavily as its authors thought it could be",
    "paper": "10.1371/journal.pone.0026037",
    "table": "Table 4, the rows named Tail; the juvenile's two rows are left out",
    "licence": "CC BY",
    "read_on": "2026-12-29",
    "columns": ["specimen", "model", "tail_kg", "tail_share"],
    "rows": [
        ["Carnegie", "min", 858, 0.116],
        ["Sue", "min", 1171, 0.123],
        ["Stan", "min", 587, 0.099],
        ["MOR", "min", 1196, 0.207],
        ["Carnegie", "max", 2383, 0.164],
        ["Sue", "max", 3477, 0.188],
        ["Stan", "max", 1290, 0.119],
        ["MOR", "max", 2375, 0.221],
    ],
}
# The tail swing study's main row, and which of the three tails the page speaks of.
MAIN = swept.MAIN
TAILS = ("light", "middle", "heavy")
TAIL = "middle"
# van Bijlert and others (2021): the last three of their tail segments hold this much of the tail's mass. Where those begin is in a figure and was not read:
# the thirteenth vertebra is where the same paper says the tail's joints change, and stands in for it here.
STEEPER: dict[str, Any] = {"paper": "10.1098/rsos.201441", "share": 0.145, "behind": 13}
# The feet's lines the walking study set, beside the one its hips give: how far apart, in metres.
TRACKS = (0.25, 0.16, 0.08)
SHARES = 100
EVERY = 5
# A swing small enough to picture, beside the farthest ones: the joints turned this much in all.
QUARTER = 90.0
WRITTEN = 6
AGREES = 1e-6
# How near the two ways of finding the weight must come, and how near the stance's weight must be to what the walking study wrote down.
SAME = 1e-9
# How near, in degrees, the limits handed over must add up to what the tail swing study's table says they did.
TURNED = 1e-2
STANDS = 1e-6

ABOUT = {
    "units": "metres, kilograms, degrees, and shares between nothing and one",
    "axes": "places are in the walking study's frame: forward, up and to the animal's right, with the ground at nothing up, the front of the feet at nothing"
    " forward and the right foot's line at nothing to the right",
    "animal": "the leg model's masses and mass centres with its hips at the scanned width and its pelvis's centre midway between them, in the first frame of"
    " that walk: both feet down side by side and the weight over the middle of them",
    "lump": "the file gives its pelvis the mass of all that is not a leg. The tail's mass is taken out of it, so the whole animal weighs the same whichever"
    " tail it is given, and with the tail as scanned its weight falls in the same place",
    "tails": "light and heavy are the least and the greatest share of the body in the eight published adult models, and middle the median of the eight; each"
    " share is taken of the leg model's own total",
    "held": "each vertebra with its chevron carries the share of the tail that the hull round it is of the 41 hulls together; [share, and the centre of the"
    " hull forward, up and right in that vertebra's own frame]",
    "swings": "the tail swing study's: every joint by the same share of its own limit, with the least, the mean and the greatest of its runs",
    "stopped": "the share a swing goes to and what ends it there: the last share the tail swing study found clear of the tail's own bones; or the last found here"
    " with every corner of the tail above the ground, or with no vertebra crossing a bone of a leg; or the whole of the joints' limits. Nothing below is asked of a"
    " share past it",
    "leg": "the bones that cross where a leg ends the swing, the vertebra counted from the hip; nothing where no leg does",
    "quarter_turn": "the same with the joints turned 90 degrees in all; nothing where the swing is ended before it",
    "farthest": "of the shares tried, the one at which the tail's own mass centre is farthest from where the scan has it along the swing's axis, which is not"
    " where its tip is farthest: tail_moved_m is that centre's way and weight_moved_m the whole animal's, for each tail",
    "tip_farthest": "the same at the share at which the tail swing study found the tip farthest out; nothing where the swing is ended before it",
    "leaves_feet": "the first share at which the weight is outside the outline round what both feet touch, or nothing where it never is",
    "one_foot": "how far to the side the weight has to go to lie over one foot's line, and the first share of the mean limits at which the tail alone takes it"
    " there, with how far forward it has then gone; nothing where no share does. The pelvis is not moved and no foot is lifted",
    "carried": "how far the walking study carried the pelvis to each side to put the weight over that foot, and how far it would still have to be carried with"
    " the tail swung to the same side as far as takes the weight farthest, taking the weight to follow the pelvis as it did there",
    "no_tail": "where the weight would fall with the tail taken off and nothing put in its place",
    "steeper": "the middle tail's swings again with the weight falling away faster along it: each vertebra by a power of its hull, so that the share behind the"
    " named vertebra is the one named",
    "two_ways_within_m": "the weight of each pose written was found twice, from every part of the animal and from how far the tail's centre went, and nothing is"
    " written if the two are farther apart than this",
    "not_measured": "nothing that moves: no speed, no force, no spin. No muscle was asked whether it could hold the tail there. The head, neck and trunk are one"
    " lump that never moves",
}


@dataclass(frozen=True)
class Animal:
    """The parts of a standing animal, with the tail's share still in the pelvis, and what holds the tail to it."""

    names: tuple[str, ...]
    masses: Array
    at: Array
    pelvis: int
    # From the scan's frame to the ground's.
    seat: Array
    hips: Array
    # The corners of what each foot has on the ground, forward and to the right.
    feet: dict[str, Array]
    # The legs' bones, as surfaces where the pose has them.
    legs: dict[str, clear.Shape]


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--joints", type=Path, default=swept.JOINTS, help="the tail joints study's table")
    parser.add_argument("--shapes", type=Path, default=swept.SHAPES, help="the bones and joints that study handed over")
    parser.add_argument("--sides", type=Path, default=swept.SIDES, help="the range study's table")
    parser.add_argument("--ups", type=Path, default=swept.UPS, help="the facets study's table")
    parser.add_argument("--swung", type=Path, default=SWUNG, help="the tail swing study's table")
    parser.add_argument("--weighed", type=Path, default=WEIGHED, help="the balance study's table, which holds the leg model's masses")
    parser.add_argument("--walked", type=Path, default=WALKED, help="the table of the walks at the scanned hip's width")
    parser.add_argument("--film", type=Path, default=FILM, help="those walks' poses")
    parser.add_argument("--legs", type=Path, default=LEGS, help="the legs' bones as the clearance study handed them over")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def tails(rows: Sequence[Sequence[Any]]) -> dict[str, float]:
    """The least, the median and the greatest share of the body among the published tails."""
    held = np.array([row[3] for row in rows], dtype=np.float64)
    return {"light": float(held.min()), "middle": float(np.median(held)), "heavy": float(held.max())}


def standing(film: Mapping[str, Any], legs: Mapping[str, Any], weighed: Mapping[str, Any], walked: Mapping[str, Any], stance: str = STANCE) -> Animal:
    """The animal in the first frame of the walk at the scanned hip's width, weighed as that study weighed it."""
    if clear.marked(film, [str(name) for name in film["walks"]]) != str(legs["marked"]):
        raise SystemExit("bones tail weight: the legs' bones were not handed over with these poses")
    order = [str(name) for name in film["segments"]]
    pelvis = str(film["pelvis"][0])
    world = np.asarray(film[f"{stance}.world"][0], dtype=np.float64)
    names, masses, at = [], [], []
    for name, one in weighed["weight"]["segments"].items():
        own = np.array(one["centre"], dtype=np.float64)
        if name == pelvis:
            own[RIGHT] = walked["hips"]["mass_centre"]["midline"]
        names.append(name)
        masses.append(float(one["mass_kg"]))
        at.append(simm.moved(own[None, :], world[order.index(name)])[0])
    found = tail_weight.together(masses, np.array(at))[1]
    if float(np.abs(found - film[f"{stance}.weight"][0]).max()) > STANDS:
        raise SystemExit("bones tail weight: the standing pose does not weigh what the walking study found it to")
    told = walked["cases"][CASE]["feet"]
    feet = {foot: np.array([[end, line] for end in told["pes_m"]], dtype=np.float64) for foot, line in told["lines_z"].items()}
    seat = world[order.index(pelvis)] @ np.asarray(film["scan_to_pelvis"], dtype=np.float64)
    hips = np.mean([world[order.index(name)][:3, 3] for name in THIGHS], axis=0)
    none = np.empty((0, 3))
    bones = {part: clear.Shape(legs[f"shape.{part}.corners"], legs[f"shape.{part}.faces"].astype(np.int64), none).at(world[order.index(part)]) for part in map(str, legs["parts"])}
    return Animal(tuple(names), np.array(masses), np.array(at), names.index(pelvis), seat, hips, feet, bones)


def flat(place: Array) -> tuple[float, float]:
    """A place on the ground: how far forward and how far to the right."""
    return float(place[FORWARD]), float(place[RIGHT])


@dataclass(frozen=True)
class Weighed:
    """The animal with a tail that can move: what the tail's bones carry, and the whole's weight in any pose of it."""

    animal: Animal
    tail: sweep.Chain
    held: Array
    centres: Array

    @property
    def total(self) -> float:
        return float(self.animal.masses.sum())

    @property
    def weight(self) -> Array:
        """Where the weight falls with the tail as scanned, whatever it weighs."""
        return tail_weight.together(self.animal.masses, self.animal.at)[1]

    def tail_at(self, turns: Mapping[str, float]) -> Array:
        """Where a pose puts the tail's own mass centre, in the ground's frame."""
        out: Array = simm.moved(tail_weight.centre(self.tail, self.held, self.centres, turns)[None, :], self.animal.seat)[0]
        return out

    def rest_of(self, share: float) -> tuple[float, Array]:
        """What is left of the pelvis's lump once the tail is out of it, and where its mass centre has to lie."""
        lump = float(self.animal.masses[self.animal.pelvis])
        part = share * self.total
        return lump - part, tail_weight.without(lump, self.animal.at[self.animal.pelvis], part, self.tail_at({}))

    def summed(self, share: float, turns: Mapping[str, float]) -> Array:
        """Where the weight falls in a pose, from every part there is: the legs, what is left of the lump and each bone of the tail."""
        left, left_at = self.rest_of(share)
        keep = [k for k in range(len(self.animal.masses)) if k != self.animal.pelvis]
        masses = np.concatenate([self.animal.masses[keep], [left], share * self.total * self.held])
        bones = simm.moved(tail_weight.places(self.tail, self.centres, turns), self.animal.seat)
        return tail_weight.together(masses, np.vstack([self.animal.at[keep], left_at[None, :], bones]))[1]


def way_of(name: str) -> bend.Way:
    return next(one for one in bend.WAYS if one.name == name)


def carried_by(way: Array, held: Mapping[str, float]) -> dict[str, list[float]]:
    """How far the whole animal's weight goes when its tail's goes some way, for each tail."""
    return {name: (share * way).tolist() for name, share in held.items()}


def at_share(w: Weighed, name: str, own: Array, share: float, held: Mapping[str, float]) -> dict[str, Any]:
    """One pose of one swing: how far round it is, and how far the tail's weight and the animal's have gone."""
    way = w.tail_at(sweep.values(sweep.shared(own, share), way_of(name))) - w.tail_at({})
    return {"share": share, "turned_deg": share * float(own.sum()), "tail_moved_m": way.tolist(), "weight_moved_m": carried_by(way, held)}


def against(w: Weighed, turns: Mapping[str, float]) -> list[tuple[int, str]]:
    """Which bones of the tail cross which bones of the legs in a pose. The first bone behind the hip is 1."""
    out = []
    for k, shape in enumerate(w.tail.posed(turns)[1:], start=1):
        bone = shape.at(w.animal.seat)
        low, high = bone.corners.min(axis=0), bone.corners.max(axis=0)
        for name, leg in w.animal.legs.items():
            if bool(np.all(low <= leg.corners.max(axis=0)) and np.all(leg.corners.min(axis=0) <= high)) and clear.crossed(bone, leg)[0]:
                out.append((k, name))
    return out


def lowest(w: Weighed, turns: Mapping[str, float]) -> float:
    """How high above the ground a pose holds the lowest corner of the tail's bones."""
    return min(float(shape.at(w.animal.seat).corners[:, UP].min()) for shape in w.tail.posed(turns)[1:])


def stopped(w: Weighed, name: str, own: Array, told: Mapping[str, Any]) -> tuple[float, str, list[tuple[int, str]] | None]:
    """The share a swing goes to, what ends it there, and which bones cross if it is a leg."""
    ends = [(1.0, LIMIT)]
    if told["meets"] is not None:
        ends.append((float(told["meets"]["clear_to_share"]), OWN))

    def turned(share: float) -> dict[str, float]:
        return sweep.values(sweep.shared(own, share), way_of(name))

    below = sweep.first(lambda share: lowest(w, turned(share)) < 0.0)
    if below is not None:
        ends.append((below[0], GROUND))
    until, by = min(ends)
    # A leg is asked only as far as the swing goes without one.
    crossed = sweep.first(lambda share: share <= until and bool(against(w, turned(share))))
    if crossed is None:
        return until, by, None
    return crossed[0], LEG, against(w, turned(crossed[1]))


def swing(w: Weighed, name: str, own: Array, held: Mapping[str, float], told: Mapping[str, Any], ended: tuple[float, str], count: int = SHARES) -> tuple[dict[str, Any], Array]:
    """One swing by one row of limits as far as something ends it, and the way of the tail's mass centre through it."""
    axis = swept.WAYS[name][1]
    rest = w.tail_at({})
    until, by = ended
    # The shares tried are a hundredth apart, and the last is the one the swing is ended at.
    shares = [step / count for step in range(count + 1) if step / count < until] + [until]
    path = np.array([w.tail_at(sweep.values(sweep.shared(own, share), way_of(name))) - rest for share in shares])
    outline = balance.outline(np.concatenate(list(w.animal.feet.values())))
    base, whole = w.weight, float(own.sum())

    def outside(share: float) -> dict[str, float] | None:
        found = next((at for at, way in zip(shares, path, strict=True) if balance.within(flat(base + share * way), outline) < 0.0), None)
        return None if found is None else {"share": found, "turned_deg": found * whole}

    def pose(share: float) -> dict[str, Any] | None:
        return at_share(w, name, own, share, held) if share <= until else None

    out: dict[str, Any] = {
        "turned_deg": whole,
        "stopped": {"by": by, **at_share(w, name, own, until, held)},
        "farthest": at_share(w, name, own, shares[sweep.farthest(path, axis)], held),
        "quarter_turn": pose(QUARTER / whole),
        "tip_farthest": pose(float(told["farthest"]["share"])),
        "leaves_feet": {tail: outside(share) for tail, share in held.items()},
    }
    return out, np.column_stack([shares, path])


def one_foot(needs: float, path: Array, own: Array, held: Mapping[str, float]) -> dict[str, Any]:
    """The first share of a side swing at which each tail alone takes the weight as far to that side as it is asked to go."""
    out: dict[str, Any] = {}
    for tail, part in held.items():
        found = next((row for row in path if part * abs(row[1 + RIGHT]) >= needs), None)
        out[tail] = None if found is None else {"share": float(found[0]), "turned_deg": float(found[0] * own.sum()), "forward_m": float(part * found[1 + FORWARD])}
    return out


def study(animal: Animal, tail: sweep.Chain, own: Mapping[str, Mapping[str, Array]], told: Mapping[str, Any], walked: Mapping[str, Any], count: int = SHARES) -> dict[str, Any]:
    """Everything this study finds."""
    hulls = [tail_weight.hull(shape.corners) for shape in tail.shapes[1:]]
    volumes, centres = np.array([one[0] for one in hulls]), np.array([one[1] for one in hulls])
    held = tails(PUBLISHED["rows"])
    w = Weighed(animal, tail, tail_weight.shares(volumes), centres)
    base, rest = w.weight, w.tail_at({})
    front = max(float(points[:, 0].max()) for points in animal.feet.values())
    ways: dict[str, Any] = {}
    paths: dict[str, Array] = {}
    apart = 0.0
    ended: dict[str, tuple[float, str]] = {}
    for name in swept.WAYS:
        ways[name] = {"reach_along": swept.AXES[swept.WAYS[name][1]]}
        for row in swept.ROWS:
            until, by, leg = stopped(w, name, own[name][row], told["ways"][name][row])
            found, path = swing(w, name, own[name][row], held, told["ways"][name][row], (until, by), count)
            ways[name][row] = {**found, "leg": leg}
            if row == MAIN:
                ended[name], paths[name] = (until, by), path
                # Every fifth share tried, and the one the swing is ended at.
                ways[name]["tail_path"] = [*path[:-1][::EVERY].tolist(), path[-1].tolist()]
            for share, *way in (*path[::EVERY], path[-1]):
                turns = sweep.values(sweep.shared(own[name][row], float(share)), way_of(name))
                apart = max(apart, *(float(np.abs(w.summed(part, turns) - (base + part * np.array(way))).max()) for part in held.values()))
    if apart > SAME:
        raise SystemExit(f"bones tail weight: two ways of finding the weight are {apart:.2e} m apart")
    case = walked["cases"][CASE]
    lines = case["feet"]["lines_z"]
    apart_m = abs(float(lines["ground"]) - float(lines["ground2"]))
    feet = [
        {"lines_apart_m": line, "needs_m": line / 2.0, **{side: one_foot(line / 2.0, paths[side], own[side][MAIN], held) for side in ("right", "left")}}
        for line in (apart_m, *TRACKS)
    ]
    # How far the weight went to the side for each metre the pelvis was carried, in the walk whose stance this is.
    follows = apart_m / float(case["carried_m"])
    carried = {
        "pelvis_m": float(case["carried_m"]),
        "weight_follows": follows,
        "with_tail_m": {
            tail: sum(max(0.0, apart_m / 2.0 - share * float(np.abs(paths[side][:, 1 + RIGHT]).max())) for side in ("right", "left")) / follows for tail, share in held.items()
        },
    }
    gone = {tail: tail_weight.without(w.total, base, share * w.total, rest) for tail, share in held.items()}
    power = tail_weight.leaning(volumes, int(STEEPER["behind"]), float(STEEPER["share"]))
    lean = Weighed(animal, tail, tail_weight.shares(volumes, power), centres)
    steeper = {}
    for name in swept.WAYS:
        found = swing(lean, name, own[name][MAIN], {TAIL: held[TAIL]}, told["ways"][name][MAIN], ended[name], count)[0]
        steeper[name] = {key: found[key] for key in ("farthest", "leaves_feet")}
    return {
        "plan": {"shares_tried": count + 1, "limits": swept.LIMITS, "rows": list(swept.ROWS), "main_row": MAIN, "main_tail": TAIL, "spread": "hull volume"},
        "published": PUBLISHED,
        "animal": {
            "total_kg": w.total,
            "lump_kg": float(animal.masses[animal.pelvis]),
            "weight": base.tolist(),
            "hips": animal.hips.tolist(),
            "weight_ahead_of_hips_m": float(base[FORWARD] - animal.hips[FORWARD]),
            "outline": balance.outline(np.concatenate(list(animal.feet.values()))).tolist(),
            "inside_m": balance.within(flat(base), balance.outline(np.concatenate(list(animal.feet.values())))),
        },
        "tail": {
            "parts": len(tail.parts) - 1,
            "tails": {name: {"share": share, "kg": share * w.total} for name, share in held.items()},
            "centre": rest.tolist(),
            "behind_hips_m": float(animal.hips[FORWARD] - rest[FORWARD]),
            "hulls_m3": float(volumes.sum()),
            "behind_thirteenth": tail_weight.behind(w.held, int(STEEPER["behind"])),
            "held": np.column_stack([w.held, centres]).tolist(),
        },
        "rest_of_body": {
            name: {"kg": left, "centre": at.tolist(), "ahead_of_hips_m": float(at[FORWARD] - animal.hips[FORWARD])}
            for name, (left, at) in ((name, w.rest_of(share)) for name, share in held.items())
        },
        "no_tail": {name: {"weight": at.tolist(), "moved_m": float(at[FORWARD] - base[FORWARD]), "ahead_of_feet_m": float(at[FORWARD]) - front} for name, at in gone.items()},
        "ways": ways,
        "one_foot": feet,
        "carried": carried,
        "steeper": {**STEEPER, "power": power, "behind_hips_m": float(animal.hips[FORWARD] - lean.tail_at({})[FORWARD]), "ways": steeper},
        "two_ways_within_m": SAME,
    }


def handed(args: argparse.Namespace) -> tuple[dict[str, Any], sweep.Chain, dict[str, dict[str, Array]]]:
    """The tables this study reads, the tail and the limits of its joints, if they are all of one animal and one leg model."""
    tables = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in (("joints", args.joints), ("sides", args.sides), ("ups", args.ups), ("swung", args.swung), ("weighed", args.weighed), ("walked", args.walked))
    }
    tail_source, leg_source = tables["joints"]["source"]["tail"], tables["weighed"]["source"]
    for name in ("sides", "ups", "swung", "walked"):
        if tables[name]["source"]["tail"]["sha256"] != tail_source["sha256"]:
            raise SystemExit(f"bones tail weight: the {name} table was not written from the archive the tail's joints were found in")
    for name in ("swung", "walked"):
        if tables[name]["source"]["leg"]["sha256"] != leg_source["sha256"]:
            raise SystemExit(f"bones tail weight: the {name} table was not written from the archive the balance study weighed")
    tail = swept.read(args.shapes, tables["joints"])
    own = swept.limits(tables, len(tail.parts) - 1)
    for name, row in ((name, row) for name in swept.WAYS for row in swept.ROWS):
        if abs(float(own[name][row].sum()) - float(tables["swung"]["ways"][name][row]["turned_deg"])) > TURNED:
            raise SystemExit(f"bones tail weight: the swung table's {name} swing by the {row} limits was not made with the limits handed over")
    return tables, tail, own


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    tables, tail, own = handed(args)
    tail_source, leg_source = tables["joints"]["source"]["tail"], tables["weighed"]["source"]
    with np.load(args.film, allow_pickle=False) as film, np.load(args.legs, allow_pickle=False) as legs:
        animal = standing(film, legs, tables["weighed"], tables["walked"])
    found = study(animal, tail, own, tables["swung"], tables["walked"])
    kept = ("what", "doi", "paper", "file", "bytes", "sha256", "licence")
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            "tail": {key: tail_source[key] for key in kept},
            "leg": {key: leg_source[key] for key in kept},
            "tables": {name: held["version"] for name, held in tables.items()},
            "shapes": named(args.shapes, ROOT),
            "stance": f"{named(args.film, ROOT)}, the first frame of {STANCE}",
        },
        **tidy(found, WRITTEN),
    }
    right, left = (found["ways"][side][MAIN]["farthest"]["weight_moved_m"][TAIL][RIGHT] for side in ("right", "left"))
    said = (
        f"bones tail weight: a tail of {found['tail']['tails'][TAIL]['kg']:.0f} kg in an animal of {found['animal']['total_kg']:.0f} kg has its own weight"
        f" {found['tail']['behind_hips_m']:.2f} m behind the hips · swung to the side it takes the animal's weight {right:.3f} m to the right and {-left:.3f} m to the left,"
        f" where one foot is {found['one_foot'][0]['needs_m']:.3f} m away · with no tail the weight falls {found['no_tail'][TAIL]['ahead_of_feet_m']:.2f} m ahead of the feet"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones tail weight: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    print(said)


if __name__ == "__main__":
    main()
