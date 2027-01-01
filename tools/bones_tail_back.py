"""Put the scanned alligator's tail bones, which its authors set straight, back where the scan had them, and see what that changes.

    build/env/.venv/bin/python -I tools/bones_tail_back.py --scan Alligator.zip --other Caiman.zip
    build/env/.venv/bin/python -I tools/bones_tail_back.py --scan Alligator.zip --other Caiman.zip --verify

The alligator lay with a bent tail when it was scanned. Its skin is published
so, and the bones of its tail straight and in another place. Bones V39 laid
them in the skin by hand, by the line of the tail and by supposing that they
lie as high in it to the tip as they seemed to behind the legs.

Nothing of that needs to be supposed. The authors cut the row of bones into
six lengths and turned each as one lump. `tools/bones/lattice.py` tells from
the scan's own voxels how each was turned, and from the corners that two
lengths share along the cut between them where each lay. The skin is not
asked, so it can judge. The same is first tried where the answer is known: on
the tail of a caiman whose bones were never moved, once each of its lengths
has been turned and moved some way by a throw of the dice.

Then the walk of Bones V39 is done again with the tail so, and the
alligator's bones are laid on a caiman's again as in Bones V40, and its skin
let out part by part as in Bones V41.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as hang
import bones_fore as arms
import bones_four as walk
import bones_lean as grown
import bones_tailor as cutter
import numpy as np
from bones import coat, lattice, mend, osim, skin
from bones.lattice import Lattice, Put
from bones.mend import Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_coat import Bone, Hung
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v44"
OUT = ROOT / "docs" / "bones" / "v44" / "tail.json"
FILM = ROOT / "build" / "bones" / "v44" / "tail.npz"
WALKED = ROOT / "build" / "bones" / "v44" / "coat.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {"scan": arms.SCAN, "other": cutter.SOURCES["other"]}
# The scans' voxels in millimetres: along a slice, along it the other way, and from slice to slice. The slices are 512 voxels wide, 300 and 219 millimetres.
VOXEL, OTHERS = (300.0 / 512.0, 300.0 / 512.0, 0.6), (219.0 / 512.0, 219.0 / 512.0, 1.25)
TRUNK = "Torso"
# Two lengths can only share corners near the cut between them. So much of each is asked, in millimetres, less than two vertebrae, and other places are named that are no further than so much from the one found.
ASKED, NEARBY = 26.0, 6.0
# How the caiman's lengths are thrown about before they are put back: by about so many degrees, and so many millimetres each way.
THROWN, AWAY = 8.0, 15.0
# What was only turned about a joint was not slid along the line it goes round. The files are written so finely that less than so much is none. Asked at every place within so far each way.
SLID, REACH = 0.002, (15.0, 15.0, 20.0)
# Where the tail's skin comes free of the hind legs, and how much of the trunk's bones is drawn with it, for the pictures.
FREE, HIND = -264.0, -185.0
# How far apart the tail is cut across to see how high the bones lie in it, and how much of the bones each cut is asked with.
ACROSS = 10.0
# Each length the authors cut is broken once more for the walk, between two vertebrae, as the tail is twisted more towards its tip.
HALVES = 2
WAS = "Bones V39"
CAIMAN = tuple(f"Tail{n}" for n in range(1, 10))

ABOUT = {
    "units": "millimetres, degrees, or shares unless a key says otherwise",
    "stood": "whether anything else was moved: how many files of skin and bone each scan has, not counting the alligator's tail bones, and the least and the most share of the corners of any that lie in the middle of an edge of the scan's voxels, just as published, to three thousandths of a millimetre. A file that was turned or moved would have next to none. straight: the same for the six lengths of the alligator's tail bones as published",
    "lengths": "the six lengths the authors cut the tail's bones into, from the trunk to the tip, by the names in their file. corners: how many; on: the share that lie in the middle of an edge once put back; turned: how far the authors had turned it; bent: how far of that against the length before it",
    "joints": "each length against the one before it, the first against the trunk. shared: how many corners of the two fall on each other, with those in the middle of an edge left out, [where it was put, at the best of the places next to it, at the best other place within 6 mm]; places: how many places have any; stands: how many more it has there than at the best place next to it, by the root of how many that has, [there, at the next best place anywhere]",
    "tried": "the same for the nine lengths of the caiman's tail, which were never moved, each turned and moved at random first and put back on the one before it. turned: how far it had been turned; off: how far its furthest corner then is from where it was published, which nothing was told of",
    "hinge": "asked of the turns alone, with no corner. slid: how far a length was slid along the line it was turned about, where it was put; off: how far that line passes from the middle of the length's front end; alike: how many of the places asked have it slid as little and turned as near the joint as there or nearer, itself with them, out of how many. The first length has none, as where the file puts the whole tail is not known",
    "was": "how far Bones V39 had each length from where it lay, on the whole, and by how much it was turned another way",
    "file": "how far the whole tail must be moved, as it is published, straight, to begin where the trunk ends, against where docs/alligator/README.md and every study since has put it",
    "out": "the share of the tail bones' corners that the skin does not go round. Nothing was fitted to the skin",
    "high": "how high in the tail the bones lie, of its height, and how far they are from its middle from side to side, by the middle one of the cuts, [the front half, the back half]. ends: the same height at the first cut, the least of it anywhere, and the least and the most in the last eighth of the cuts. caiman: another animal, whose bones were never moved",
    "walk": "the walk of docs/bones/v39 with the tail so, with the twists strung along the limbs, by the same measures, which its own table explains",
    "caiman": "the alligator's skin on the caiman's bones, as docs/bones/v40 has it, by `own`: how much room the tail takes against the caiman's own, how far off it is, [the middle place, nine in ten], and the same room behind the 46th vertebra; whole: for the whole animal; set: the same skin with each part let out to the caiman's own room, as the last row of docs/bones/v41 has it",
    "supposed": "that each length was moved as one lump, and that the tail is straight and upright in the walk",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones tail back: {message}")


def grouped(text: str) -> dict[str, Whole]:
    """Which corners of the tail's file each length uses, from the trunk to the tip."""
    now, high = "", []
    used: dict[str, set[int]] = {}
    for row in text.split("\n"):
        if row.startswith("v "):
            high.append(float(row.split()[3]))
        elif row.startswith("g "):
            found = re.search(r"Tail\d+", row)
            now = found.group() if found else ""
        elif row.startswith("f "):
            used.setdefault(now, set()).update(int(word.split("/")[0]) - 1 for word in row.split()[1:])
    if "" in used:
        fail("some of the tail's faces are of no length")
    out = {name: np.array(sorted(some), dtype=np.int64) for name, some in used.items()}
    return dict(sorted(out.items(), key=lambda one: -float(np.array(high)[one[1]].max())))


def stood(archive: zipfile.ZipFile, on: Lattice, but: str = "") -> dict[str, float]:
    """The share of every file's corners that lie in the middle of a voxel's edge just as published."""
    names = [name for name in archive.namelist() if name.endswith(".obj") and re.search(r"/(Bones|BodyVolumes)/[^/]+$", name) and "__MACOSX" not in name and Path(name).stem != but]
    return {f"{Path(name).parent.name}/{Path(name).stem}": on.share(osim.read_mesh(archive.read(name).decode("utf-8", "replace")).points) for name in names}


# Where each length lay.


def turned_back(points: Array, on: Lattice) -> Put:
    """A length on the scan's voxels, turned back as little as they allow, at some place on them."""
    once = np.unique(np.round(points, 5), axis=0)
    grid = mend.read_grid(once, on.voxel.tolist(), waves=lattice.HALVES)
    # The grid's three ways as the piece has them. Of the eight turns that lay such a grid on itself, the least is taken: no joint of a tail bends by a right angle.
    return lattice.laid(once, on, min((grid.turn @ one for one in mend.alike()), key=mend.angle).T)


def end_of(points: Array, back: bool) -> Array:
    """The corners of a length near its end: the back one or the front one."""
    z = points[:, 2]
    out: Array = points[z < z.min() + ASKED] if back else points[z > z.max() - ASKED]
    return out


def front_of(points: Array) -> Array:
    """The middle of a length's front end, on the straight bones."""
    front = points[points[:, 2] > points[:, 2].max() - 6.0]
    return np.array([0.0, float(np.median(front[:, 1])), float(points[:, 2].max())])


@dataclass(frozen=True)
class Joint:
    """Where a length was put on the one before it, and what was found."""

    put: Put
    said: dict[str, Any]


def joined(points: Array, put: Put, theirs: Array, on: Lattice) -> Joint:
    """A length, already on the voxels, at the one place where its corners fall on those of the length before it, which are `theirs`."""
    mine, theirs = put.of(end_of(points, False)), end_of(theirs, True)
    found = lattice.shared(mine, theirs, on)
    best = found.best()
    if len(best) < 2:
        fail("a length shares no corners with what is before it")
    here = int(best[0])
    near = np.linalg.norm((found.moves - found.moves[here]) * on.voxel, axis=1) <= NEARBY
    near[here] = False
    there = Put(put.turn, put.move + found.moves[here] * on.voxel, put.share)
    said = {"shared": [int(found.count[here]), int(found.beside[here]), int(found.count[near].max(initial=0))], "places": len(found.count), "stands": [float(found.stands[one]) for one in best[:2]]}
    return Joint(there, said)


def hinged(points: Array, put: Put, onto: Put, on: Lattice) -> dict[str, Any]:
    """Whether a length was only turned, about a line near the joint, where it was put, and how many other places would have it so."""
    turn = onto.turn.T @ put.turn
    many = [np.arange(-n, n + 1) for n in np.floor(np.array(REACH) / on.voxel).astype(int)]
    steps = np.stack(np.meshgrid(*many, indexing="ij"), axis=-1).reshape(-1, 3) * on.voxel
    asked = lattice.hinges(turn, (steps + put.move - onto.move) @ onto.turn, front_of(points))
    slid, off = np.abs(asked.slid), asked.off
    own = len(steps) // 2
    return {"slid": float(slid[own]), "off": float(off[own]), "alike": [int(((slid <= max(SLID, slid[own])) & (off <= off[own])).sum()), len(steps)]}


def put_back(points: Array, whose: Mapping[str, Whole], trunk: Array, on: Lattice) -> dict[str, Joint]:
    """Every length of the tail where it lay, from the trunk to the tip."""
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        turned = dict(zip(whose, pool.map(lambda some: turned_back(points[some], on), whose.values()), strict=True))
    out: dict[str, Joint] = {}
    before = trunk
    for name, some in whose.items():
        found = joined(points[some], turned[name], before, on)
        # The first has nothing before it in its own file, so how it was turned out of the trunk is not known.
        out[name] = found if not out else replace(found, said={**found.said, "hinge": hinged(points[some], found.put, next(reversed(out.values())).put, on)})
        before = found.put.of(points[some])
    return out


def thrown(points: Array, dealt: np.random.Generator) -> tuple[Array, float]:
    """A length turned and moved at random, written to a thousandth of a millimetre as the files are, and how far it was turned."""
    turn = Rotation.from_rotvec(dealt.normal(size=3) / np.sqrt(3.0) * THROWN, degrees=True).as_matrix()
    middle = points.mean(axis=0)
    return np.round((points - middle) @ turn.T + middle + dealt.uniform(-AWAY, AWAY, 3), 3), mend.angle(turn)


def tried_on(read: Mapping[str, tuple[Array, Whole]], on: Lattice) -> dict[str, dict[str, Any]]:
    """The caiman's lengths thrown about and put back, each on the one before it where that was published."""
    dealt = np.random.default_rng(0)
    given = {name: thrown(read[name][0], dealt) for name in CAIMAN}

    def told(pair: tuple[str, str]) -> dict[str, Any]:
        before, name = pair
        found = joined(given[name][0], turned_back(given[name][0], on), read[before][0], on)
        off = np.linalg.norm(found.put.of(given[name][0]) - read[name][0], axis=1).max()
        return {"corners": len(read[name][0]), "turned": given[name][1], **found.said, "off": float(off)}

    with ThreadPoolExecutor(coat.WORKERS) as pool:
        return dict(zip(CAIMAN, pool.map(told, pairwise((TRUNK, *CAIMAN))), strict=True))


# What it is held to.


def as_was(points: Array, faces: Whole, hide: tuple[Array, Whole]) -> Array:
    """Where Bones V39 had every corner of the tail's bones."""
    _, of = hang.lengths(points, faces)
    _, laid, _ = hang.laid_in(points, faces, hide, np.eye(4))
    # What it kept with the trunk stayed where it was.
    out = points.copy()
    for n in range(1, hang.LENGTHS + 1):
        out[of == n] = laid[f"tail.{n}"].points
    return out


def heights(hide: tuple[Array, Whole], bones: Array, at: Array) -> Array:
    """At each cut across a tail, how high in it its bones lie, of its height, and how far they are from its middle, both as the cut leans."""
    out, near = [], 0.0
    for z in at:
        edges = coat.outline(*hide, float(z))
        angle, tall = coat.lean(edges, near)
        # A tail about as wide as it is high does not lean any way.
        near = angle if tall > hang.TALL else near
        up = np.array([np.sin(np.radians(near)), np.cos(np.radians(near))])
        level, own = edges @ up, bones[np.abs(bones[:, 2] - z) < 0.5 * ACROSS][:, :2]
        high = (float(np.median(own @ up)) - level.min()) / (level.max() - level.min())
        out.append([high, float(np.median((own - coat.midway(edges, near, high)) @ [up[1], -up[0]]))])
    return np.array(out)


def by_halves(found: Array) -> dict[str, list[float]]:
    """How high in a tail its bones lie, by the middle one of the cuts in its front half and in its back half, where it begins, at the least, and in its last eighth, and how far to one side."""
    half, last = len(found) // 2, found[-max(len(found) // 8, 1) :, 0]
    return {"high": [float(np.median(one[:, 0])) for one in (found[:half], found[half:])], "ends": [float(found[0, 0]), float(found[:, 0].min()), float(last.min()), float(last.max())], "side": [float(np.median(np.abs(one[:, 1]))) for one in (found[:half], found[half:])]}


def cuts_of(bones: Array) -> Array:
    """Where a tail is cut across: all along its bones, but for the last little."""
    return np.arange(float(bones[:, 2].max()) - ACROSS, float(bones[:, 2].min()) + ACROSS, -ACROSS)


def caiman_tail(path: Path) -> tuple[dict[str, float], Array, dict[str, dict[str, Any]]]:
    """The other animal's files on its scan's voxels as published, how high its tail's bones lie, and the test on them. It lay on its back."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES["other"]["sha256"]:
        fail(f"{path.name} is not the scan this study read")
    with zipfile.ZipFile(path) as archive:
        read = cutter.surfaces(archive, "Caiman/Bones/{}.obj", [TRUNK, *CAIMAN])
        hide = cutter.surfaces(archive, "Caiman/BodyVolumes/{}.obj", ["Tail_Skin_C"])["Tail_Skin_C"]
        on = lattice.begun(read[TRUNK][0], OTHERS)
        files = stood(archive, on)
    over = np.array([-1.0, -1.0, 1.0])
    bones = np.concatenate([points for name, (points, _) in read.items() if name != TRUNK]) * over
    at = cuts_of(bones)
    return files, np.column_stack([at, heights((hide[0] * over, hide[1]), bones, at)]), tried_on(read, on)


# The walk.


@dataclass(frozen=True)
class Tail:
    """The tail put back, told as `bones_coat.bones_of` asks for one: nothing of it stays with the trunk, and every length the authors cut is two stiff ones."""

    joints: dict[str, Joint]
    whose: dict[str, Whole]
    begin: Array

    def __call__(self, points: Array, faces: Whole, hide: tuple[Array, Whole], trunk: Array) -> tuple[tuple[Array, Whole], dict[str, Bone], dict[str, Any]]:
        """In the walk the bones are straight, as published, begin where the trunk ends, and are rolled upright by as much as the skin leans."""
        # How the skin leans is asked of the skin alone.
        _, lean, _ = hang.tail_line(hide, points)
        breaks, of = self.broken(points, faces)
        out: dict[str, Bone] = {}
        for n, (name, near, far) in enumerate(breaks, 1):
            put = self.joints[name].put
            # How far the skin leans is only told from where the tail bends. Ahead of there it stands upright.
            middle = min(0.5 * float((put.of(near[None]) + put.of(far[None]))[0, 2]), hang.BENDS_AT)
            upright = coat.about(np.array([0.0, 0.0, 1.0]), float(lean(np.array(middle))))
            stands = near + self.begin
            rolled = hang.matrix(upright, stands - upright @ near)
            own, triangles = hang.cut(points, faces, of == n)
            back = hang.matrix(put.turn, put.move)
            out[f"tail.{n}"] = Bone(put.of(own), triangles, trunk @ rolled @ np.linalg.inv(back), "trunk", np.stack([put.of(near[None])[0], put.of(far[None])[0]]))
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)), out, {}

    def broken(self, points: Array, faces: Whole) -> tuple[list[tuple[str, Array, Array]], Whole]:
        """Where each stiff length begins and ends on the straight bones, by the length the authors cut it from, and which one each corner is of."""
        ends = [front_of(points[some]) for some in self.whose.values()]
        tip = float(points[:, 2].min())
        ends.append(np.array([0.0, float(np.median(points[points[:, 2] < tip + 2.0][:, 1])), tip]))
        breaks, of, count = [], np.zeros(len(points), dtype=np.int64), 0
        sheets = arms.pieces(points, faces)
        length = np.zeros(len(points), dtype=np.int64)
        for n, some in enumerate(self.whose.values()):
            length[some] = n
        for n, name in enumerate(self.whose):
            own = [one for one in sheets if length[one[0]] == n]
            middles = np.array([points[one][:, 2].mean() for one in own])
            stops = [ends[n]]
            for share in np.arange(1, HALVES) / HALVES:
                z = (1.0 - share) * ends[n][2] + share * ends[n + 1][2]
                stops.append(np.array([0.0, float(np.median(points[np.abs(points[:, 2] - z) < ACROSS][:, 1])), z]))
            stops.append(ends[n + 1])
            for near, far in pairwise(stops):
                count += 1
                breaks.append((name, near, far))
                # A piece is of the last stiff length that begins ahead of its middle.
                for one, z in zip(own, middles, strict=True):
                    if z <= near[2]:
                        of[one] = count
        return breaks, of


def free(points: Array, faces: Whole) -> tuple[Array, Whole]:
    """The skin of the tail by itself, from where it is free of the hind legs."""
    behind = hang.cut(points, faces, points[:, 2] < FREE)
    lowest = min(arms.pieces(*behind), key=lambda some: float(behind[0][some][:, 2].min()))
    within = np.zeros(len(behind[0]), dtype=bool)
    within[lowest] = True
    return hang.cut(*behind, within)


def walked(bones: Mapping[str, Bone], made: Mapping[str, Any], held: Mapping[str, Any], ends: Mapping[str, tuple[Array, Array]], wrung_by: Mapping[str, str] = hang.WRUNG) -> tuple[Hung, dict[str, Any]]:
    """The skin hung on these bones and carried through the walk, with the twists strung along the limbs, and what Bones V39 measured of it."""
    names, faces = hang.sided(bones), coat.halved(made["faces"])
    some = {name: hang.corners(bones, name)[:: max(1, len(hang.corners(bones, name)) // hang.CORNERS)] for name in names}
    hung = Hung(made["points"], faces, hang.shared(hang.fleshed(bones, made), made), np.concatenate(list(some.values())), np.repeat(np.arange(len(names)), [len(one) for one in some.values()]), names, hang.moves(bones, held))
    joints = hang.rings(hung)
    strung, _ = hang.helped(hung, ends, wrung_by)
    strung = replace(strung, shares=coat.fewest(strung.shares, hang.KEEP))
    still = coat.lines(hung.points, faces, hang.APART)
    missed = hang.outside(hung, still.within(hung.marks))
    told = {"still": float((still.within(hung.marks) < 1).mean()), "worst still": {names[int(n)]: float(missed[int(n)]) for n in np.argsort(-missed, kind="stable")[:3]}}
    return strung, told | hang.measured(strung, skin.skinned, range(0, hung.moves.shape[1], hang.EVERY), coat.volume(hung.points, faces), joints)


def on_the_caiman(scan: Path, other: Path, joined_: Path, caiman: Path, tail: Tail) -> dict[str, Any]:
    """The alligator's skin on the caiman's bones by `own`, as Bones V40 has it, with the tail so."""
    here = cutter.laid_on(scan, other, joined_, tail)
    worn = cutter.dressed(here, scan, other, caiman)
    told = cutter.cut(here.base, here.fit, "own", 1.0)
    wanted = worn.rooms(worn.yours, here.other.told, 1)
    got = worn.rooms({name: (told.at(points, one), faces) for name, (points, faces, one) in worn.solid.items()}, here.other.told, 0)
    near = cutter.held(worn.some, (told.at(here.whole[0], worn.shares), here.whole[1]), worn.asked, worn.every)
    mine = [(told.at(points, one), faces) for points, faces, one in (worn.solid[name] for name in cutter.BODY)]
    tip = cutter.tipped(mine, here.other.told, worn.last) / cutter.tipped([worn.yours[name] for name in cutter.BODY], here.other.told, worn.last)
    let_out = grown.Skin(here, worn)
    _, points_, rooms = let_out.made(let_out.wanted)
    fits = let_out.measured(points_, rooms)
    return {
        "tail": {"room": got["tail"] / wanted["tail"], "off": near["tail"]["off"], "tip": tip}, "whole": {"room": sum(got.values()) / sum(wanted.values()), "off": near["all"]["off"]},
        "set": {"tail": fits["tail"], "whole": fits["all"]},
    }  # fmt: skip


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--other", type=Path, required=True, help="Caiman.zip of the same deposit")
    parser.add_argument("--joined", type=Path, default=hang.JOINED, help="the alligator's skin tools/bones_coat_join.py made")
    parser.add_argument("--caiman", type=Path, default=cutter.JOINED, help="the caiman's")
    parser.add_argument("--walk", type=Path, default=hang.WALK, help="the walk tools/bones_four.py wrote")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the tail is written for the picture tool")
    parser.add_argument("--walked", type=Path, default=WALKED, help="where the skin, its shares and its bones are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    meshes = walk.opened(args.scan)
    with np.load(args.joined) as one, np.load(args.walk) as two:
        made, held = {name: one[name] for name in one.files}, {name: two[name] for name in two.files}
    if str(made["sha256"]) != arms.SCAN["sha256"]:
        fail("the skin was made of another scan")
    hide = made["points"], coat.halved(made["faces"])
    trunk, faces = meshes[TRUNK].points, arms.cornered(meshes["WholeTail"])
    points = meshes["WholeTail"].points * walk.TAIL + walk.TAIL_TO
    on = lattice.begun(trunk, VOXEL)
    with zipfile.ZipFile(args.scan) as archive:
        whose = grouped(archive.read(f"{arms.BONES}WholeTail.obj").decode("utf-8", "replace"))
        files = stood(archive, on, "WholeTail")
    others, theirs, tried = caiman_tail(args.other)
    joints = put_back(points, whose, trunk, on)
    fronts = np.array([front_of(points[some]) for some in whose.values()])
    begin = next(iter(joints.values())).put.of(fronts[:1])[0] - fronts[0]
    laid = points.copy()
    for name, some in whose.items():
        laid[some] = joints[name].put.of(points[some])
    was = as_was(points, faces, hide)
    lengths, before = {}, np.eye(3)
    for name, some in whose.items():
        put = joints[name].put
        old = mend.rigid(points[some], was[some])[0]
        lengths[name] = {
            "corners": len(some), "on": put.share, "turned": mend.angle(put.turn), "bent": mend.angle(before.T @ put.turn), **joints[name].said,
            "was": {"off": float(np.linalg.norm(was[some] - laid[some], axis=1).mean()), "turned": mend.angle(old @ put.turn.T)},
        }  # fmt: skip
        before = put.turn
    at = cuts_of(laid)
    along = {name: heights(hide, bones, at) for name, bones in (("was", was), ("back", laid))}
    still = coat.lines(*hide, hang.APART)
    tail = Tail(joints, whose, begin)
    (fore, _), back = arms.fitted(meshes), walk.hind_leg(meshes)
    bones, _ = hang.bones_of(meshes, fore, back, hide, tail)
    hang.as_walked(bones, held)
    strung, told = walked(bones, made, held, {"RHumerus": (fore.shoulder, fore.elbow), "RForearm": (fore.elbow, fore.wrist), "RFemur": (back.shoulder, back.elbow)})
    result: dict[str, Any] = {
        "stood": {
            "alligator": {"files": len(files), "on": [min(files.values()), max(files.values())]}, "caiman": {"files": len(others), "on": [min(others.values()), max(others.values())]},
            "straight": max(on.share(points[some]) for some in whose.values()),
        },
        "tried": tried, "lengths": lengths, "file": {"moved": begin.tolist(), "far": float(np.linalg.norm(begin))},
        "out": {name: float((still.within(bones_) < 1).mean()) for name, bones_ in (("published", points), ("was", was), ("back", laid))},
        "high": {"supposed": float(hang.tail_line(hide, points)[2]["high"]), **{name: by_halves(one) for name, one in along.items()}, "caiman": by_halves(theirs[:, 1:])},
        "walk": told, "caiman": on_the_caiman(args.scan, args.other, args.joined, args.caiman, tail),
        "chosen": {"asked": ASKED, "nearby": NEARBY, "thrown": [THROWN, AWAY], "halves": HALVES, "across": ACROSS, "slid": SLID, "reach": list(REACH)},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    line = f"bones tail back: the six lengths of the alligator's tail bones lie as they did in the scan, where {WAS} had them {min(one['was']['off'] for one in lengths.values()):.1f} to {max(one['was']['off'] for one in lengths.values()):.1f} mm off; {100 * result['out']['back']:.2f}% of their corners are outside the skin, where {100 * result['out']['was']:.2f}% were"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    length = np.zeros(len(points), dtype=np.int64)
    for n, some in enumerate(whose.values()):
        length[some] = n
    over, end = free(*hide), hang.cut(trunk, arms.cornered(meshes[TRUNK]), trunk[:, 2] < HIND)
    kept: dict[str, Any] = {"skin.points": over[0], "skin.faces": over[1], "trunk.points": end[0], "trunk.faces": end[1], "faces": faces, "length": length, "names": np.array(list(whose)), "published": points, "was": was, "back": laid, "fronts": fronts}
    kept |= {"at": at, **{f"high.{name}": one for name, one in along.items()}, "high.caiman": theirs, "turns": np.array([one.put.turn for one in joints.values()]), "moves": np.array([one.put.move for one in joints.values()])}
    np.savez_compressed(args.film, **{name: one.astype(np.float32) if one.dtype == np.float64 and name not in ("turns", "moves") else one for name, one in kept.items()})
    heads, tails, parents = hang.jointed(bones, strung.names)
    solid, triangles, of = hang.skeleton(bones)
    dotted: dict[str, Any] = {"bones.points": solid, "bones.faces": triangles, "bones.whose": of}
    np.savez_compressed(args.walked, **dotted, heads=heads, tails=tails, parents=parents, points=strung.points, faces=made["faces"], shares=strung.shares.astype(np.float32), names=np.array(strung.names), moves=strung.moves, stride=held["stride"], sole=np.array(0.0))
    print(line)


if __name__ == "__main__":
    main()
