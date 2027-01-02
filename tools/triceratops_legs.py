"""Give the Triceratops of V1 other lower legs: no calf that bulges low down, and no ankle that looks pinched under it.

    python tools/triceratops_legs.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/triceratops_view.py -- --join --pieces build/triceratops/v2/pieces.npz --skin build/triceratops/v2/skin.npz
    python tools/triceratops_legs.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip

It makes what `tools/triceratops.py` makes, in the same three steps, with the same
head, trunk, neck, tail, thighs, upper arms, hands, feet and pose. Only the flesh of
the two lower legs differs, and with it what joins them to the rest.

V1 took it from the skin of a scanned alligator as it was published, cut at its
joints. That alligator lay with its knee folded, and the cut ran slanting behind it,
so that the flesh behind the top of the shin went with the thigh. What was left of
the lower leg was thin at the knee and full at the ankle.

Here the alligator's whole skin is taken from its walking rig, at the moment of a
step when its knee, or its elbow, is open about as wide as the Triceratops' is. How
the flesh lies round the lower leg is told from that. How that of the hind one
runs out towards the ankle is read off a fossil: a Psittacosaurus, a small relation
of the horned dinosaurs, lies in the rock with its skin round its leg. How much
there is on the lower legs follows animals that stand on upright legs: the middle one
of 33 birds for the hind leg, and for the front leg a rule that was published for
mammals, as a bird's is a wing.

All lengths are in centimetres.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import triceratops as first
import triceratops_flesh as flesh
from bodyvolume import source
from bones import coat
from bones.outlined import Room
from bones.simm import Array
from bones.table import named, tidy
from triceratops import PARTS
from triceratops_flesh import Flesh

ROOT = first.ROOT
VERSION = "triceratops-v2"
OUT = ROOT / "docs" / "triceratops" / "v2" / "triceratops.json"
BUILD = ROOT / "build" / "triceratops" / "v2"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
SOURCES: dict[str, Any] = {
    **{name: one for name, one in first.SOURCES.items() if name != "trial"},
    "fossil": {"doi": "10.1038/s42003-022-03749-3", "figures": ["3e", "5a"], "animal": "Psittacosaurus sp., SMF R 4970", "how": "read off the screen by eye", "licence": "CC BY 4.0"},
    "mammals": {"doi": "10.1098/rsos.210836", "table": 1, "licence": "CC BY 4.0"},
}
SHANK, FOREARM = "shank", "forearm"
LOWER = (SHANK, FOREARM)
# What the alligator's rig calls the bone of each part, and which joint is opened for it.
BONES = {"upper arm": "RHumerus", "forearm": "RForearm", "thigh": "RFemur", "shank": "RTibFib"}
JOINTS = {"knee": ("thigh", "shank"), "elbow": ("upper arm", "forearm")}
# A corner of the skin is a lower leg's if more than so much of its hold is that part's bone's.
MOSTLY = 0.5
NEEDED = ("names", "heads", "tails", "moves", "shares", "points", "bones.points", "bones.whose")

# The fossil's legs, seen from the side: how far up from the ankle or the wrist, how deep the flesh is from front to back, and how deep the bones are. All are shares of how long the shin is from its ankle, or the ulna. They were read by eye and are good to about two hundredths.
FOSSIL = {
    SHANK: ((-0.03, 0.39, 0.19), (0.06, 0.47, 0.185), (0.13, 0.57, 0.17), (0.21, 0.68, 0.165), (0.31, 0.82, 0.16), (0.40, 0.96, 0.165)),
    FOREARM: ((0.18, 0.55, 0.27), (0.27, 0.55, 0.28), (0.43, 0.61, 0.31), (0.58, 0.64, 0.32), (0.68, 0.68, 0.33)),
}
# The heights at which the two versions are told, and in how many steps the alligator's leg is.
EVERY, EIGHTHS = tuple(0.05 + 0.1 * n for n in range(10)), 8
# The heights above the ground at which the joined legs are measured, and how far from one a corner may be.
HEIGHTS, SLICE = tuple(4.0 + 6.0 * n for n in range(15)), 1.5
# Which pieces of the joined skin a leg is, by how their names begin.
LEGS = {"hind": ("thigh", "knee", "shank", "ankle", "foot", "toe"), "fore": ("upper arm", "elbow", "forearm", "wrist", "hand", "finger")}
# A round leg that is squashed flat is half its girth wide.
SQUASHED = 0.5 * np.pi
# What was published for mammals, from their bones' hull to their skin: the two numbers of a line through the logarithms of kilograms, where a litre weighs one.
MAMMALS = {SHANK: (0.174, 0.92), FOREARM: (0.244, 0.91), "upper arm": (0.305, 0.88)}

ABOUT = {
    **{name: words for name, words in first.ABOUT.items() if name != "trial"},
    "flesh": first.ABOUT["flesh"] + ". For the shank and the forearm the three are instead: their bones under nothing but the hide, what is taken here, and the middle crocodilian",
    "balance": first.ABOUT["balance"] + ", and the lower legs with nothing but the hide and as full as the middle crocodilian's",
    "legs": "opened: how wide the alligator's knee and elbow were as it was published, how wide they are at the moment its flesh is told, and how wide the Triceratops' are. alligator: how many times as much as its bones' outline the alligator's lower hind leg holds in each eighth of its length from the knee down, cut as it was published and whole with the knee open. others: how many times as much as its outline a lower leg would hold as the middle living bird's, as the middle crocodilian's, by the mammals' rule at this size, and under nothing but the hide, and for the hind one if it were as deep for its length as the fossil's. birds: the same of living birds' lower hind legs, the least, a quarter of the way up, the middle one, three quarters, the most, and how many birds. amount: how many times as much it holds in V1 and here",
    "fossil": "for the heights up the lower leg at which the fossil was read: how deep the leg is from front to back in V1 and in V2, before the parts are joined, and how deep the fossil's would be if it were not squashed: as long as this one, and with bones as deep as this one's. every: how deep V1 and V2 are in the middle of each tenth of the lower leg, from its lower end up",
    "slices": "how deep the joined right legs are from front to back, hind and fore, in V1 and in V2, at so many centimetres above the ground",
    "v1": "what V1's table has, to compare: litres, tonnes, the share of its weight on its hands, and the litres of both lower hind legs, both forearms and both thighs",
}


# The alligator with its knee open.


def openness(heads: Array, tails: Array, moves: Array, upper: int, lower: int) -> Array:
    """How wide a joint is open at every moment, in degrees, by the two bones that meet there."""
    one = np.einsum("fij,j->fi", moves[upper][:, :3, :3], heads[upper] - tails[upper])
    other = np.einsum("fij,j->fi", moves[lower][:, :3, :3], tails[lower] - heads[lower])
    share = np.einsum("fi,fi->f", one, other) / np.linalg.norm(one, axis=1) / np.linalg.norm(other, axis=1)
    out: Array = np.degrees(np.arccos(np.clip(share, -1.0, 1.0)))
    return out


def opened(rig: Mapping[str, Any], wanted: Mapping[str, float], parts: Sequence[str] = LOWER) -> tuple[dict[str, tuple[Array, Array]], dict[str, list[float]]]:
    """Parts of the alligator's legs, the lower ones if nothing else is asked, at the moments of its step when its knee and its elbow are open most nearly as wide as wanted: the bones and the whole skin round each, laid as the outlines stand, and how wide each joint was, is and was wanted."""
    names = [str(name) for name in rig["names"]]
    at = {part: names.index(f"right.{bone}") for part, bone in BONES.items()}
    heads, tails, moves, shares = rig["heads"], rig["tails"], rig["moves"], rig["shares"].astype(float)
    still = np.eye(4)[None]
    out, wide = {}, {}
    for joint, (upper, lower) in JOINTS.items():
        over = openness(heads, tails, moves, at[upper], at[lower])
        moment = int(np.abs(over - wanted[joint]).argmin())
        wide[joint] = [float(openness(heads, tails, np.broadcast_to(still, (len(names), 1, 4, 4)), at[upper], at[lower])[0]), float(over[moment]), wanted[joint]]
        skin = coat.dual(rig["points"], shares, moves[:, moment])
        way = {part: moves[at[part], moment, :3, :3] @ (tails[at[part]] - heads[at[part]]) for part in (upper, lower)}
        for part, other in ((upper, lower), (lower, upper)):
            if part not in parts:
                continue
            move = moves[at[part], moment]
            bones = rig["bones.points"][rig["bones.whose"] == at[part]] @ move[:3, :3].T + move[:3, 3]
            own = [n for n, name in enumerate(names) if name.startswith(f"right.{BONES[part]}")]
            turn = flesh.upright(way[part], way[other], first.FOLDS[part][1], True)
            out[part] = bones @ turn.T, skin[shares[:, own].sum(axis=1) > MOSTLY] @ turn.T
    return out, wide


# How the flesh runs along the fossil's leg.


def excess(part: str) -> tuple[Array, Array]:
    """How far up the fossil's leg was read, and how much deeper than its bones it would be if it were not squashed."""
    up, deep, bones = np.array(FOSSIL[part]).T
    return up, deep / SQUASHED - bones


def tapered(one: Flesh, part: str) -> Flesh:
    """Flesh that lies round the leg as it did, and along it as the fossil's. Above where the fossil could be read it stays as thick."""
    up, more = excess(part)
    along = np.interp(1.0 - flesh.places(), up, more)
    return Flesh(one.over / one.over.mean(axis=1, keepdims=True) * (along / along.mean())[:, None], one.known)


def deep(room: Room, one: Flesh | None, up: Sequence[float]) -> list[float]:
    """How deep a hanging part is from front to back, so far up from its lower end."""
    reach = flesh.reaches(room, flesh.even_(0.0) if one is None else one) * np.cos(flesh.ways())
    return [float(x) for x in np.interp(up, (1.0 - flesh.places())[::-1], (reach.max(axis=1) - reach.min(axis=1))[::-1])]


# How much there is.


def mammal(part: str, litres: float) -> float:
    """How many times as much as its bones' hull of so many litres a mammal's part is told to hold."""
    add, times = MAMMALS[part]
    return float(10.0**add * litres**times / litres)


def birds(path: Path, region: str = "Shank") -> list[float]:
    """How many times as much as its hull a bird's part holds: the least, a quarter of the way up, the middle one, three quarters, the most, and how many birds."""
    shares = [one.skin[region] / one.hull[region] for one in source.table(path).group(source.BIRD) if one.has(region)]
    return [*(float(np.quantile(shares, at)) for at in (0.0, 0.25, 0.5, 0.75, 1.0)), float(len(shares))]


def asked(room: Room, one: Flesh, part: str = SHANK) -> float:
    """How many times as much as its outline a part would hold if it were as deep for its length as the fossil's would be unsquashed."""
    up, more, _ = np.array([row for row in FOSSIL[part] if row[0] >= 0.0]).T
    low, high = bare(room) + 0.01, 8.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        short = np.mean(deep(room, flesh.filled(room, one, middle, first.HIDE)[0], up)) < np.mean(more) / SQUASHED * room.long
        low, high = (middle, high) if short else (low, middle)
    return 0.5 * (low + high)


def bare(room: Room) -> float:
    """How many times as much as its outline a part holds under nothing but the hide."""
    return flesh.holds(room, flesh.even_(first.HIDE / room.wide)) / flesh.holds(room)


def steps(room: Room, one: Flesh) -> list[float]:
    """How many times as much as its outline a part holds in each eighth of its length, from its top down."""
    full, bones = ((flesh.reaches(room, some) ** 2).sum(axis=1).reshape(EIGHTHS, -1).sum(axis=1) for some in (one, flesh.even_(0.0)))
    return [float(share) for share in full / bones]


def amounts(volumes: Path, rooms: Mapping[str, Room]) -> tuple[dict[str, list[float]], dict[str, dict[str, float]]]:
    """How much each part is to hold, with the lower legs as in animals that stand upright, and what else could have been taken. The least a lower leg could hold is its bones under the hide, and the most is what V1 gave it."""
    factor = first.factors(volumes)
    others = {part: {"birds": birds(volumes)[2], "crocodilians": factor[PARTS[part][2]][1], "mammals": mammal(part, flesh.holds(rooms[part]) / 1000.0), "hide": bare(rooms[part])} for part in LOWER}
    del others[FOREARM]["birds"]
    for part, which in ((SHANK, "birds"), (FOREARM, "mammals")):
        factor[PARTS[part][2]] = [others[part]["hide"], others[part][which], others[part]["crocodilians"]]
    return factor, others


# The two versions side by side.


Parts = dict[str, tuple[Array, Array]]
SHAPED = {SHANK: lambda one: tapered(one, SHANK)}


def prepared(args: argparse.Namespace, there: first.Fossil, base: Parts, parts: Sequence[str] = LOWER) -> tuple[Parts, dict[str, list[float]], dict[str, Any]]:
    """What the flesh of every part is told from, how much each is to hold, and what is said of it."""
    with np.load(args.rig, allow_pickle=False) as rig:
        whole, wide = opened({name: rig[name] for name in NEEDED}, {"knee": first.stood(there).knee, "elbow": first.ELBOW}, parts)
    rooms = {part: first.roomed(part, there.parts[PARTS[part][0][0]]) for part in LOWER}
    factor, others = amounts(args.volumes, rooms)
    told = {"cut": steps(*first.worn(SHANK, *base[SHANK])), "whole": steps(*first.worn(SHANK, *whole[SHANK]))}
    others[SHANK]["fossil"] = asked(rooms[SHANK], tapered(first.worn(SHANK, *whole[SHANK])[1], SHANK))
    return {**base, **whole}, factor, {"opened": wide, "alligator": told, "others": others, "birds": birds(args.volumes)}


def beside(now: Mapping[str, first.Dressed], before: Mapping[str, first.Dressed]) -> dict[str, dict[str, Any]]:
    """How deep the lower legs are in the two versions, and how deep the fossil's would be, at the heights it was read at."""
    out = {}
    for part in LOWER:
        room, rows = now[part].room, np.array(FOSSIL[part])
        up, more, bones = rows[rows[:, 0] >= 0.0].T
        more = more / SQUASHED
        out[part] = {"up": up.tolist(), "v1": deep(room, before[part].flesh, up), "v2": deep(room, now[part].flesh, up), "long": (more * room.long).tolist(), "bones": (more / bones * deep(room, None, up)).tolist()}
        out[part]["every"] = [deep(room, one, EVERY) for one in (before[part].flesh, now[part].flesh)]
    return out


def sliced(skin: Mapping[str, Any]) -> dict[str, list[float]]:
    """How deep the right legs of a joined skin are from front to back, at some heights above the ground."""
    points = skin["points"]
    up = points[:, 1] - points[:, 1].min()
    out = {}
    for leg, parts in LEGS.items():
        own = np.array([str(name).startswith("right.") and str(name).split(".", 1)[1].startswith(parts) for name in skin["names"]])[skin["of"]]
        out[leg] = [float(np.ptp(points[own & (np.abs(up - at) < SLICE), 0])) for at in HEIGHTS]
    return out


def compared(table: Mapping[str, Any]) -> dict[str, float]:
    """What V2 is held against of V1's table."""
    return {"litres": table["skin"]["litres"], "tonnes": table["balance"]["tonnes"], "hands": table["balance"]["told"][1], **{name: table["parts"][name] for name in ("thigh", "shank", "upper arm", "forearm")}}


def main(argv: Sequence[str] | None = None) -> None:
    args = first.arguments(argv, __doc__, PIECES, SKIN, OUT)
    there, head, base = first.read(args)
    told, factor, said = prepared(args, there, base)
    if args.lay:
        first.lay(args, first.parted(there, head, told, factor, SHAPED))
        return
    kept, skin = first.loaded(args)
    now, before = first.dressed(there, told, factor, SHAPED)[0], first.dressed(there, base, first.factors(args.volumes))[0]
    said["amount"] = {part: [flesh.holds(one[part].room, one[part].flesh) / flesh.holds(one[part].room) for one in (before, now)] for part in LOWER}
    earlier = json.loads(first.OUT.read_text(encoding="utf-8"))
    if not args.before.is_file():
        first.fail(f"{named(args.before, ROOT)} is missing. Make it with tools/triceratops_view.py --join")
    with np.load(args.before, allow_pickle=False) as opened_:
        old = sliced({name: opened_[name] for name in ("points", "names", "of")})
    deeper = {leg: [old[leg], some] for leg, some in sliced(skin).items()}
    result = {**first.found(there, kept, skin, factor), "legs": said, "fossil": beside(now, before), "slices": {"up": list(HEIGHTS), **deeper}, "v1": compared(earlier), "chosen": {**earlier["chosen"], "lower legs": "as full as the middle bird's, and as the rule for mammals has it"}}
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, first.WRITTEN)}
    first.written(args, table, f"triceratops: {result['skin']['litres']:.0f} litres, {100 * result['balance']['told'][1]:.0f}% of its weight on its hands · its lower hind legs hold {result['parts']['shank']:.0f} litres where V1's held {result['v1']['shank']:.0f}")


if __name__ == "__main__":
    main()
