"""Give the crocodile base one number for how lean an animal was, and try it on a caiman that was left out.

    build/env/.venv/bin/python -I tools/bones_lean.py --base Alligator.zip --other Caiman.zip --volumes scripts.zip

Bones V40 cut the alligator's skin to a caiman's bones. It found that bones do
not tell how lean an animal was, so that has to be chosen. This asks what there
is to choose. Macaulay and others (2023) list for 50 animals how much room the
skin and the bones' hulls take, part by part. If an animal that is lean in one
part is lean in the others, one number will do. That is asked of the
crocodilians, the birds and the lizards apart.

The number is then set by the six other crocodilians, and the caiman's skin is
made at the leanest of them, at their middle and at the fullest. The caiman's
own skin says whether it lies between.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as coated
import bones_tailor as cut
import numpy as np
from bodyvolume import source
from bodyvolume.estimate import Animal as Listed
from bones import coat, lean, tailor
from bones.lean import Flags
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.special import expit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
VERSION = "bones-v41"
OUT = ROOT / "docs" / "bones" / "v41" / "lean.json"
FILM = ROOT / "build" / "bones" / "v41" / "lean.npz"
AGREES, WRITTEN = 1e-2, 4

SOURCES: dict[str, Any] = {name: cut.SOURCES[name] for name in ("base", "other", "volumes")}
# What the table calls the parts that are asked for in every kind of animal. The birds have no thigh in it and no tail.
EVERYWHERE = ("Neck", "Torso", "Humeral", "Forearm", "Shank", "MT")
WING = ("Humeral", "Forearm", "Hand")
# How often a kind's values are dealt out again, how often as many birds as there are crocodilians are drawn, and the seed.
DEALS, DRAWS, SEED = 10_000, 100_000, 41

# The parts a skin is measured by, and what the table calls them.
PARTS = (*cut.BACK, *cut.LIMBS)
REGIONS = {**cut.LISTED, "tail": "Tail"}
LEFT_OUT, BASE = "Caiman_crocodilus", "Alligator_mississippiensis"
# The trunk does not follow the number. The table has one hull round the whole tail of an alligator and nine round a caiman's, so the caiman's number is not read from its tail.
STILL, UNREAD = "trunk", "tail"
# Over how many vertebrae one part of the body goes over into the next.
OVER = 0.7
# In Bones V40 the skin under the throat goes over from the skull to the neck within 16 mm, where the two are made larger by different amounts, and that left a step. Here it goes over from the first vertebra, along so many. The number was chosen for the smoothest throat, before the caiman's skin was looked at.
SKULL, SPINE, FIRST, EASE = 1, 0, 1.0, 3.5
# What else was tried: the leanest with the trunk following too, and the way from the bone evened out fewer and more times with each part told.
EVENED = (1, 5)
TRIED = ("lean, trunk too", *(f"evened {times}" for times in EVENED))
# In millimetres: how far to each side of the middle and how far ahead of the first vertebra the throat is looked at, and how long a slice of it is.
NARROW, AHEAD, LONG = 8.0, 35.0, 4.0
# The settings, leanest first. Then the caiman's own number, and each of its parts told by itself.
SETTINGS = ("lean", "middle", "full")
OWN, TOLD = "own number", "part by part"
ROW = [*SETTINGS, OWN, TOLD]
JOINED = "joined"

ABOUT = {
    "units": "millimetres, millilitres, shares, or logarithms where it says so; how full: how many times as much room skin takes as the hull of the bones in it, by the deposit's own table",
    "kinds": "each kind of animal in the table that has all the parts asked for. agreement: how alike the parts rank the animals, the mean of every two parts' rank correlation; without: the least and the most of it with any one animal left out; chance: how often as much is found with each part's values dealt out again; plain, told: how far off a part of an animal left out is guessed, [the middle one, what nine in ten are under], from the others' middle alone and with its number read from its other parts",
    "wing": "the agreement among the upper arm, the forearm and the hand alone, and among the other parts, in birds",
    "as_well": "how often as many birds, drawn at random, agree as well as the crocodilians do",
    "dial": "the number: the mean, in logarithms, of how much fuller than the middle of the six an animal is, over the parts that follow it. animals: each of the six's; own: the caiman's, not read from its trunk or tail; plain, told: as above, for the six in turn and for the caiman; trunk too: told, if the trunk follows the number as well; bigger: the rank correlation of the number with how much room the animal's skin takes",
    "skins": "the alligator's skin on the caiman's bones, as Bones V40 has it but for its throat (base), with the number of the leanest, the middle and the fullest of the six, with the caiman's own number, and with each part told to take the caiman's own room. number: in logarithms; room: against the caiman's own; off: how far a place of the caiman's skin is from it, [the middle one, what nine in ten are under]; out: the share of the bones' corners that are not inside it; steep: how many millimetres the throat drops in one along it, at its steepest; between: how many times as much there is between bone and skin as in Bones V40, the middle of the part taken as one",
    "squeezed": "each part told to take the caiman's own room, by drawing it in towards its middle and not towards the bone under it",
    "caiman": "the share of its bones' corners that are not inside the caiman's own skin",
    "throat": "steep, as above, of the alligator's own skin and of its skin as Bones V40 carried it",
    "tried": "the leanest setting if the trunk follows the number too, and each part told with the way from the bone evened out once or five times",
    "inside": "the parts whose own room lies between the leanest's and the fullest's",
    "drawn": "how many corners the two skins drawn have, and how far the leanest is from the fullest, by the mean",
    "supposed": "that the trunk does not follow the number and every other part does so alike; that the hand is as the forearm; that the head is as Bones V40 left it; that the throat goes over from the skull to the neck along so many vertebrae; that the six's tails were each given one hull, as the alligator's was",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones lean: {message}")


def full(animal: Listed, regions: Sequence[str]) -> list[float]:
    """How full an animal is, part by part in logarithms. A part it does not have is not a number."""
    return [float(np.log(animal.skin[one] / animal.hull[one])) if animal.has(one) else float("nan") for one in regions]


def kinds(found: Sequence[Listed]) -> dict[str, Any]:
    """Whether one number tells how full an animal's parts are, in each kind of animal."""
    every, tables = np.ones(len(EVERYWHERE), bool), {}
    out: dict[str, Any] = {"kinds": {}}
    for kind in source.GROUPS:
        rows = np.array([full(one, EVERYWHERE) for one in found if one.group == kind and all(one.has(part) for part in EVERYWHERE)])
        tables[kind] = rows
        plain, told = lean.left_out(rows, every)
        out["kinds"][kind] = {"animals": len(rows), "agreement": lean.agreement(rows), "without": list(lean.without_each(rows)), "chance": lean.chance(rows, DEALS, SEED), "plain": lean.typical(plain), "told": lean.typical(told)}
    birds = [one for one in found if one.group == source.BIRD]
    wing = np.array([full(one, WING) for one in birds])
    rest = np.array([full(one, [part for part in EVERYWHERE if part not in WING]) for one in birds])
    out["wing"] = {"wing": lean.agreement(wing), "rest": lean.agreement(rest)}
    out["as_well"] = lean.as_well(tables[source.BIRD], len(tables[source.CROCODILIAN]), out["kinds"][source.CROCODILIAN]["agreement"], DRAWS, SEED)
    return out


def set_by(found: Sequence[Listed], still: Sequence[str] = (STILL,)) -> tuple[lean.Dial, dict[str, float], Array, dict[str, Any]]:
    """The number, set by every crocodilian but the caiman: the dial, each one's number, how full the alligator is, and how well it tells. `still` are the parts that do not follow it."""
    regions, follows = [REGIONS[part] for part in PARTS], np.array([part not in still for part in PARTS])
    six = [one for one in found if one.group == source.CROCODILIAN and one.name != LEFT_OUT]
    rows, seventh = np.array([full(one, regions) for one in six]), np.array(full(next(one for one in found if one.name == LEFT_OUT), regions))
    if not np.isfinite(rows).all():
        fail("a crocodilian has a part that is not listed")
    kind = lean.dial(rows, follows)
    numbers = {one.name: kind.read(row) for one, row in zip(six, rows, strict=True)}
    seventh[PARTS.index(UNREAD)] = np.nan
    known, own = np.isfinite(seventh), kind.read(seventh)
    plain, told = lean.left_out(rows, follows)
    left = []
    for part in np.flatnonzero(known):
        rest = seventh.copy()
        rest[part] = np.nan
        left.append([seventh[part] - kind.middle[part], seventh[part] - kind.told(kind.read(rest))[part]])
    size = [sum(one.skin.values()) for one in six]
    said = {
        "animals": numbers, "own": own, "six": {"plain": lean.typical(plain), "told": lean.typical(told), "trunk too": lean.typical(lean.left_out(rows, np.ones(len(PARTS), bool))[1])}, "caiman": {name: lean.typical(np.array(left)[:, n]) for n, name in enumerate(("plain", "told"))},
        "bigger": float(spearmanr(size, list(numbers.values())).statistic),
    }  # fmt: skip
    return kind, numbers, rows[[one.name for one in six].index(BASE)], said


def by_part(points: Array, shares: Array, told: tailor.Backbone) -> Array:
    """How much of each place of a skin is of each part that is measured, and of the hand: the backbone's share split along the count, both sides' limbs in one. What is the head's is none's."""
    number, many = told.count(points[:, 2]), len(cut.PARTS)
    behind = [expit((number - at) / OVER) for at in (cut.NECK, cut.TRUNK)]
    body, limbs = shares[:, 0], shares[:, 2 : 2 + many] + shares[:, 2 + many :]
    return np.column_stack([body * (1.0 - behind[0]), body * behind[0] * (1.0 - behind[1]), body * behind[0] * behind[1], limbs])


def bones_in(here: cut.Laid) -> Array:
    """Every corner of the caiman's bones, its left limbs' again in the mirrors."""
    other, mirrors = here.other, here.fit.mirrors
    limbs = [one for part, bone in other.limbs.items() for one in (bone, tailor.moved(bone, mirrors["fore" if part in cut.FORE else "hind"]))]
    return np.concatenate([tailor.even(one, cut.GRAIN) for one in (other.back, other.skull, *limbs)])


def inwards(points: Array, shares: Array, here: cut.Laid) -> Array:
    """The way to each place of a skin from the middle of the part it is of: of the backbone, or of a limb's bone."""
    told, many, mirrors = here.other.told, len(cut.PARTS), here.fit.mirrors
    z = points[:, 2]
    line = np.column_stack([np.interp(-z, -told.line[:, 2], told.line[:, way]) for way in range(2)] + [z])
    out: Array = shares[:, :1] * (points - line)
    for n, part in enumerate(cut.PARTS):
        bone = here.other.limbs["forearm" if part == cut.HAND else part]
        for side, by in enumerate((np.eye(4), mirrors["fore" if part in cut.FORE else "hind"])):
            axis, off = by[:3, :3] @ cut.axis_of(bone), points - tailor.moved(bone.mean(axis=0)[None], by)[0]
            out += shares[:, [2 + n + side * many]] * (off - np.outer(off @ axis, axis))
    return out


def spread(grown: Array) -> Array:
    """How much each part is let out, and the hand as much as the forearm."""
    return np.append(grown, grown[PARTS.index("forearm")])


def beneath(points: Array, told: tailor.Backbone) -> Flags:
    """The places of a skin under the throat: below the backbone, near its middle, from the jaw to the seventh vertebra."""
    number, z = told.count(points[:, 2]), points[:, 2]
    side, high = (np.interp(-z, -told.line[:, 2], told.line[:, way]) for way in range(2))
    out: Flags = (points[:, 1] < high) & (np.abs(points[:, 0] - side) < NARROW) & (number < 7.0) & (z < told.place(FIRST) + AHEAD)
    return out


def steep(points: Array) -> float:
    """How far a throat drops or rises in one along it, at its steepest: between the means of slices so long."""
    rank = np.floor((points[:, 2] - points[:, 2].min()) / LONG).astype(np.int64)
    count = np.bincount(rank)
    high = np.bincount(rank, points[:, 1])[count > 0] / count[count > 0]
    along = np.bincount(rank, points[:, 2])[count > 0] / count[count > 0]
    return float(np.abs(np.diff(high) / np.diff(along)).max())


def apart(one: Array, two: Array) -> float:
    """How far the same places of two skins are from each other, by the mean."""
    return float(np.linalg.norm(one - two, axis=1).mean())


class Skin:
    """The alligator's skin on the caiman's bones, as Bones V40 has it, ready to be drawn in or let out."""

    def __init__(self, here: cut.Laid, worn: cut.Dressed) -> None:
        base = here.base.told

        def ease(points: Array, shares: Array) -> Array:
            return lean.eased(shares, base.count(points[:, 2]), SPINE, SKULL, FIRST, EASE)

        # The throat, for telling how steep it is.
        self.throat = beneath(here.whole[0], base)
        self.rough = {"alligator": steep(here.whole[0][self.throat]), "Bones V40": steep(cut.cut(here.base, here.fit, "own", 1.0).at(here.whole[0], worn.shares)[self.throat])}
        worn = dataclasses.replace(worn, shares=ease(here.whole[0], worn.shares), solid={name: (points, faces, ease(points, shares)) for name, (points, faces, shares) in worn.solid.items()})
        self.here, self.worn = here, worn
        flesh, told = cut.cut(here.base, here.fit, "own", 1.0), here.other.told
        self.points, self.faces = flesh.at(here.whole[0], worn.shares), here.whole[1]
        self.shares = by_part(self.points, worn.shares, told)
        self.bones = bones_in(here)
        self.solid = {name: (flesh.at(points, shares), faces, shares) for name, (points, faces, shares) in worn.solid.items()}
        self.parts = {name: by_part(points, shares, told) for name, (points, _, shares) in self.solid.items()}
        self.wanted = worn.rooms(worn.yours, told, 1)
        self.under = self.ways(lean.TIMES)
        # The bones behind the head, which the caiman's scan wraps in a smooth skin of its own.
        self.asked = self.bones[self.bones[:, 2] < told.place(cut.AHEAD)]

    def out(self, points: Array, faces: cut.Whole) -> float:
        """The share of the bones' corners that are not inside a skin."""
        return float((coat.lines(points, faces, coated.APART).within(self.asked) <= 0).mean())

    def ways(self, times: int) -> dict[str, Array]:
        """The way from the bone under it to each place of the pieces and of the joined skin, evened out so many times."""
        under = lean.under(self.points, self.bones, times)
        return {JOINED: under.at(self.points), **{name: under.at(points) for name, (points, _, _) in self.solid.items()}}

    def squeezed(self) -> dict[str, Array]:
        """The way to them from the middle of the part."""
        return {JOINED: inwards(self.points, self.worn.shares, self.here), **{name: inwards(points, shares, self.here) for name, (points, _, shares) in self.solid.items()}}

    def made(self, wanted: Mapping[str, float], ways: Mapping[str, Array] | None = None) -> tuple[Array, Array, dict[str, float]]:
        """The skin whose parts take the room asked for: how much each part was let out, in logarithms, the joined skin's places, and the room its parts take."""
        ways = self.under if ways is None else ways

        def rooms(grown: Array) -> Array:
            got = self.worn.rooms({name: (lean.drawn(points, ways[name], self.parts[name], spread(grown)), faces) for name, (points, faces, _) in self.solid.items()}, self.here.other.told, 0)
            return np.array([got[part] for part in PARTS])

        grown = lean.settled(rooms, np.array([wanted[part] for part in PARTS]))
        return grown, lean.drawn(self.points, ways[JOINED], self.shares, spread(grown)), dict(zip(PARTS, rooms(grown).tolist(), strict=True))

    def measured(self, points: Array, got: Mapping[str, float]) -> dict[str, Any]:
        """A skin held to the caiman's own."""
        near = cut.held(self.worn.some, (points, self.faces), self.worn.asked, self.worn.every)
        parts = {part: {"room": got[part] / self.wanted[part], "off": near[part]["off"]} for part in PARTS}
        return {"out": self.out(points, self.faces), "steep": steep(points[self.throat]), "all": {"room": sum(got.values()) / sum(self.wanted.values()), "off": near["all"]["off"]}, **parts}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--other", type=Path, required=True, help="Caiman.zip of the same deposit")
    parser.add_argument("--volumes", type=Path, required=True, help="scripts.zip of the same deposit, which lists how much skin and hulls hold")
    parser.add_argument("--coat", type=Path, default=coated.JOINED, help="the alligator's skin tools/bones_coat_join.py made")
    parser.add_argument("--joined", type=Path, default=cut.JOINED, help="the caiman's")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skins are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    texts = source.members(args.volumes)
    found = [*source.animals(texts[source.OTHERS]), *source.animals(texts[source.BIRDS], source.BIRD)]
    kind, numbers, alligator, said = set_by(found)
    here = cut.laid_on(args.base, args.other, args.coat)
    skin = Skin(here, cut.dressed(here, args.base, args.other, args.joined))
    room = skin.worn.rooms(skin.worn.mine, here.base.told, 0)
    # What the caiman's parts would hold if they were as full as the alligator's, and from there by how much fuller than it the number says.
    guess, _ = cut.by_hulls(here, skin.worn, room, skin.wanted)
    at = {"lean": min(numbers.values()), "middle": 0.0, "full": max(numbers.values()), OWN: said["own"]}

    def by_number(kind: lean.Dial, number: float) -> dict[str, float]:
        return {part: guess[part] * float(more) for part, more in zip(PARTS, np.exp(kind.told(number) - alligator), strict=True)}

    follows_all, others, _, _ = set_by(found, ())
    asked = {**{name: by_number(kind, number) for name, number in at.items()}, TOLD: skin.wanted}

    with ThreadPoolExecutor(coat.WORKERS) as pool:
        first = pool.submit(kinds, found)
        first_ways = [pool.submit(skin.ways, times) for times in EVENED]
        jobs = [*((asked[name], None) for name in ROW), (skin.wanted, skin.squeezed()), (by_number(follows_all, min(others.values())), None), *((skin.wanted, one.result()) for one in first_ways)]
        every = dict(zip([*ROW, "squeezed", *TRIED], pool.map(lambda one: skin.made(*one), jobs), strict=True))
        made = {name: every[name] for name in ROW}
        before = skin.worn.rooms({name: one[:2] for name, one in skin.solid.items()}, here.other.told, 0)
        shown = {**{name: (points, got) for name, (_, points, got) in every.items()}, "base": (skin.points, before)}
        held = dict(zip(shown, pool.map(lambda one: skin.measured(*one), shown.values()), strict=True))
        caiman = skin.worn.theirs["points"], coat.halved(skin.worn.theirs["faces"])
        result = {**first.result(), "dial": said, "caiman": skin.out(*caiman), "throat": skin.rough}
    skins = {"base": held["base"]} | {name: {**({"number": at[name]} if name in at else {}), "between": dict(zip(PARTS, np.exp(made[name][0]).tolist(), strict=True)), **held[name]} for name in ROW}
    inside = [part for part in PARTS if held["lean"][part]["room"] <= 1.0 <= held["full"][part]["room"]]
    result |= {"skins": skins, "squeezed": held["squeezed"], "tried": {name: {"out": held[name]["out"], **held[name]["all"]} for name in TRIED}, "inside": inside, "drawn": {"corners": [len(skin.points), len(caiman[0])], "apart": apart(made["lean"][1], made["full"][1])}, "chosen": {"still": STILL, "grid": lean.GRID, "near": lean.NEAR, "times": lean.TIMES, "over": OVER, "ease": EASE}}
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    line = "bones lean: against the caiman's own, the skin takes " + ", ".join(f"{100 * held[name]['all']['room']:.0f}% and is {held[name]['all']['off'][0]:.1f} mm off ({name})" for name in ("base", *ROW))
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    kept: dict[str, Any] = {"faces": here.made["faces"], "caiman.points": caiman[0], "caiman.faces": skin.worn.theirs["faces"], "other.line": here.other.told.line, "number": here.other.told.number, **{name: made[name][1] for name in SETTINGS}}
    kept |= dict(zip(("bones.points", "bones.faces"), cut.skeleton(args.other, here.fit), strict=True))
    for number in cut.SLICES:
        place = here.other.told.place(number)
        kept |= {f"slice.{number}.{name}": tailor.outline(points, faces, place) for name, (points, faces) in {"caiman": caiman, **{name: (made[name][1], skin.faces) for name in SETTINGS}}.items()}
    np.savez_compressed(args.film, **{name: one.astype(np.float32) if one.dtype == np.float64 else one for name, one in kept.items()})
    print(line)


if __name__ == "__main__":
    main()
