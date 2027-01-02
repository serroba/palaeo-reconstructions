"""Lay the chicken's skin on a tinamou's bones, and hold it to the tinamou's own.

    python tools/bones_tinamou.py --scan Tinamou.zip --fit
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_coat_join.py -- --animal tinamou --scan Tinamou.zip \\
        --mirrors build/bones/v49/fit.npz --out build/bones/v49/own.npz
    python tools/bones_tinamou.py --scan Tinamou.zip --volumes scripts.zip

The first puts the tinamou's bones back where they lay in the scanner, and
finds the mirror its missing leg and wing are seen in. The second joins its
skin. The third carries the chicken's skin over, writes the table and what the
picture tool draws, or with `--verify` fails unless the saved table is what is
found. It needs the chicken as `tools/bones_wing.py` left it and as
`tools/bones_mend.py` put it together.

The scans' authors left the tinamou's skin as it lay and turned its bones into
a standing pose. `tools/bones/cuts.py` puts the bones back: the limbs and the
skull by their hulls, which were left with the skin, the trunk by the cut
between it and the thigh, and the neck's pieces one after another by the cuts
between them. The skin is not asked. That the neck, built up from the trunk,
ends at the skull, which was put back by itself, is the test of it.

Every bone of the chicken is then laid on the same bone of the tinamou and
stretched so that the room in its hull lies as the other's does, as Bones V40
did for a crocodile's limbs. A bird's trunk is stiff, so here it is one bone
too. The neck goes along the other neck. The skin follows its bones.

Bones do not tell how full the breast is, and this chicken is lean. So its
breast is filled first, by `tools/bones/breast.py`, until its trunk is as full
for its bones as the middle one of the other birds the authors list. The
tinamou is not among those. Its own skin is not looked at until all is done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as hang
import bones_coat_join as join
import bones_mend as mended
import bones_wing as folded
import numpy as np
from bodyvolume import source
from bones import breast, coat, cuts, laid, lattice, mend, osim, skin, tailor
from bones.lattice import Lattice
from bones.mend import Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v49"
OUT = ROOT / "docs" / "bones" / "v49" / "tinamou.json"
BUILD = ROOT / "build" / "bones" / "v49"
FITTED, JOINED, FILM = BUILD / "fit.npz", BUILD / "own.npz", BUILD / "tinamou.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "base": mended.SOURCES["scan"],
    "other": {"doi": mended.SOURCES["scan"]["doi"], "file": "Tinamou.zip", "sha256": join.ANIMALS["tinamou"].sha256, "animal": "Crypturellus tataupa"},
    "volumes": {"doi": mended.SOURCES["scan"]["doi"], "file": "scripts.zip", "sha256": source.SHA256},
}
# A voxel of the tinamou's scan, in millimetres, as the corners of its skin tell it.
VOXEL = (0.36132, 0.36132, 0.3)
# The skin whose corners lie on the voxels as they were traced. The other pieces were drawn again by the authors.
TRACED = join.TINAMOU["C"]
TRUNK, SKULL, NECK = "trunk", "head", "neck"
# The bones of a limb that were cut free, by what this study calls them: the scan's name of the bone, the name of its hull, and the chicken's bone it is held against.
LIMBS = {
    "thigh": ("Femur", "LFemur", "left.RFemur"), "shank": ("Shank", "LTibiotarsus", "left.RTibiotarsus"), "foot": ("MTs", "LTarsometatarsus", "left.RTarsometatarsus"),
    "upper arm": ("Humerus", "RHumerus", "right.RHumerus"), "forearm": ("Forearm", "RForearm", "right.RForearm"), "hand": ("Manus", "RHand", "right.RHand"),
}  # fmt: skip
WHOLE = {TRUNK: "trunk", SKULL: "head"}
# The neck is published in so many pieces, and in crumbs that have fewer corners than this.
PIECES, CRUMB = 7, 1000
# The pieces of skin of each part, the chicken's and the tinamou's.
SKINS = {
    "neck": (tuple(f"Neck{n}" for n in range(1, 5)), tuple(f"Neck{n}" for n in range(1, 8))), "trunk": (("Torso",), ("Torso",)), "tail": (("Tail",), ("Tail",)), "head": (("Skull",), ("Skull",)),
    "thigh": (("RFemur",), ("LFemur",)), "shank": (("RTibiotarsus",), ("LTibiotarsus",)), "foot": (("RTarsometatarsus",), ("LTarsometatarsus",)),
    "upper arm": (("RHumerus",),) * 2, "forearm": (("RForearm",),) * 2, "hand": (("RHand",),) * 2,
}  # fmt: skip
# What the authors' own table of volumes calls each part that it has a hull for.
LISTED = {"neck": "Neck", "trunk": "Torso", "head": "Head", "upper arm": "Humeral", "forearm": "Forearm", "hand": "Hand", "thigh": "Thigh", "shank": "Shank", "foot": "MT"}
BIRDS = ("Gallus_gallus_domesticus", "Crypturellus_tataupa")
# The chicken's skin by one size, by each bone's own stretch, and by that with its breast filled.
WAYS = ("size", "own", "full")
# In millimetres: the grid that evens out how finely a bone is drawn, and every place of the tinamou's skin that falls in a new cube of this side is asked after.
GRAIN, ASKED = 1.0, 2.0
# A bone that has come to rest is slid by so much along its length and let go again.
SLID = (-2.0, -1.0, 1.0, 2.0)
# The front of the breast is asked after by itself: the underside from so much of the way along the trunk's bones on.
FRONT = 2.0 / 3.0
# Where the trunk is cut for the picture: so much of the way from the tail's end of its bones to the front.
SLICES = {"hips": 0.38, "ribs": 0.62, "shoulders": 0.84}
# How many steps the film takes the chicken to the tinamou in.
STEPS = 12
# The second axis runs up the chicken's body, and down the tinamou's.
UP = np.array([0.0, 1.0, 0.0])

ABOUT = {
    "units": "millimetres, millilitres, degrees, or times as much as the chicken's or the tinamou's own",
    "put": "where the tinamou's bones lay. hull: how far the corners of a bone's hull, which was left with the skin, are from the bone's own once it is back, by the middle one; cut: how many corners a piece then shares with the one before it, how many at the best place next to that, how far that place stands out, and how far the best at another turn does; gap: how near the neck's last piece, put back from the skull, comes to the one before it, put back from the trunk, which was not asked for",
    "fit": "the chicken's bones laid on the tinamou's. off: how far they are from them and the other way about, by the middle corner; long, wide: how many times as long and as wide each was made. The neck's: how long the line through it is in each, and by how much the skull is rolled about its end beyond what the two lines carry to it",
    "copy": "how far each of the chicken's bones ends from where it should when it is laid on a smaller copy of itself in the tinamou's place, by the middle corner and by the furthest",
    "rooms": "how much the authors' pieces of skin hold: the chicken's, the tinamou's, and how much the chicken's holds on the tinamou's bones against the tinamou's own, by one size, by each bone's own stretch, and with its breast filled. all: both legs, both wings and the body",
    "over": "how many times as much room skin takes as the hull of its bones, by the authors' own table: the chicken, the tinamou, the least, the middle one and the most of all the birds in it, which places the two have from the least on, and of how many",
    "ways": "size: every bone's flesh made smaller by the one size that lays the trunk's bones on the tinamou's. own: by each bone's own stretch. full: the same, with the chicken's breast filled first. off: how far the tinamou's skin is from the carried one, by the middle one of the places asked after and by nine in ten; side: the middle one again, more than nothing where the carried skin is outside the tinamou's own. back, sides and underside are the trunk's, by how steep the way out from its middle line is: more than 45 degrees up, less than that, and more than 45 degrees down. front: the underside of the front third of the trunk",
    "out": "how many in a hundred of the corners of the tinamou's bones are outside the skin: the carried one, by size, by own and by full, and its own joined skin. The toes' bones are not among them",
    "fill": "how full the trunk is for its bones, as in over: the chicken, the middle one of all the birds but the tinamou, which is what the chicken's breast is filled to, a quarter and three quarters of the way through those, and the tinamou; times: how many times as much room the chicken's trunk was given; thick: how many times as thick its flesh is made where most is added",
    "tried": "the same for some of the places with one thing that was chosen changed. The neck's two are of own, and the breast's of full",
    "asked": "how many places of the tinamou's skin were asked after. Its toes were not",
    "supposed": "that flesh over a bone is as many times as thick as the bone is; that a place so far along one neck is the same place so far along the other; that the neck's roll is let in evenly; that a fuller bird has more flesh below and none on its back, which was settled on after it was seen where this tinamou is fuller; that the tinamou's trunk is alike on both sides, for the leg and the wing the scan does not have, which are drawn and not measured",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones tinamou: {message}")


Surface = tuple[Array, Whole]


def surface(archive: zipfile.ZipFile, name: str) -> Surface:
    """A mesh's corners and triangles, corners told twice made one."""
    mesh = osim.read_mesh(archive.read(f"Tinamou/{name}.obj").decode("utf-8", "replace"))
    faces = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
    first, faces = skin.welded(mesh.points, faces, 1e-4)
    return mesh.points[first], faces


def parted(points: Array, faces: Whole, pieces: int, crumb: int) -> Whole:
    """Which piece of a neck each corner is of, from the trunk on. A crumb goes with the piece nearest to it."""
    sides = np.concatenate([faces[:, :2], faces[:, 1:]])
    _, loose = connected_components(coo_matrix((np.ones(len(sides)), sides.T), shape=(len(points), len(points))), directed=False)
    many = np.bincount(loose)
    large = np.flatnonzero(many >= crumb)
    if len(large) != pieces:
        raise ValueError(f"the neck is in {len(large)} pieces and {len(many) - len(large)} crumbs, not in {pieces}")
    # The authors laid the neck straight along the third axis, its head end at the least.
    large = large[np.argsort([-points[loose == one][:, 2].mean() for one in large])]
    out = np.full(len(points), -1)
    for number, one in enumerate(large):
        out[loose == one] = number
    some = out < 0
    if some.any():
        out[some] = out[~some][cKDTree(points[~some]).query(points[some])[1]]
    return out


@dataclass(frozen=True)
class Lain:
    """The tinamou's bones as they lay: every bone's corners and triangles, which piece of the neck each corner of it is of, the maps that put them there, and what told where."""

    bones: dict[str, Surface]
    pieces: Whole
    maps: dict[str, Array]
    told: dict[str, Any]

    def neck(self, number: int) -> Array:
        return self.bones[NECK][0][self.pieces == number]


def lain(path: Path, fitted: Path | None = None) -> Lain:
    """Put every bone back where it lay, or where an earlier run found that it did."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES["other"]["sha256"]:
        fail(f"{path.name} is not the scan this study read")
    names = {**{part: own for part, (own, _, _) in LIMBS.items()}, TRUNK: "TorsoTail", SKULL: "Skull", NECK: "Neck"}
    with zipfile.ZipFile(path) as archive:
        raw = {part: surface(archive, f"Bones/{own}") for part, own in names.items()}
        if fitted is not None:
            with np.load(fitted) as one:
                return placed(raw, parted(*raw[NECK], PIECES, CRUMB), {name.removeprefix("at."): one[name] for name in one.files if name.startswith("at.")}, json.loads(str(one["told"])))
        hulls = {part: surface(archive, f"ConvexHulls/{own}_hull")[0] for part, (_, own, _) in LIMBS.items()}
        hulls[SKULL] = np.concatenate([surface(archive, f"ConvexHulls/Skull-{half}_hull")[0] for half in ("Cranium", "Jaw")])
        traced = np.concatenate([surface(archive, f"BodyVolumes/{piece}_Skin_C")[0] for piece in TRACED])
    return returned(raw, hulls, lattice.begun(traced, VOXEL))


def returned(raw: Mapping[str, Surface], hulls: Mapping[str, Array], on: Lattice, pieces: int = PIECES, crumb: int = CRUMB) -> Lain:
    """Every bone by its hull, and then the trunk and the neck by their cuts."""
    maps: dict[str, Array] = {}
    told: dict[str, Any] = {"hull": {}, "cut": {}}
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        for part, (by, off) in zip(hulls, pool.map(lambda part: cuts.on_hull(raw[part][0], hulls[part]), hulls), strict=True):
            maps[part], told["hull"][part] = cuts.settled(raw[part][0], by, on), off
        which = parted(*raw[NECK], pieces, crumb)
        own = {TRUNK: raw[TRUNK][0], **{f"{NECK}.{n + 1}": raw[NECK][0][which == n] for n in range(pieces)}}
        turned = dict(zip(own, pool.map(lambda name: cuts.ways(own[name], on), own), strict=True))
    # The trunk from the thigh, the neck from the trunk but for its last piece, and that from the skull.
    after = {TRUNK: "thigh", f"{NECK}.1": TRUNK, **{f"{NECK}.{n}": f"{NECK}.{n - 1}" for n in range(2, pieces)}, f"{NECK}.{pieces}": SKULL}

    def back(name: str) -> Array:
        out: Array = tailor.moved(own[name] if name in own else raw[name][0], maps[name])
        return out

    for name, before in after.items():
        found, other = cuts.by_cut(own[name], turned[name], back(before), on)
        maps[name], told["cut"][name] = found.by, [found.shared, found.beside, found.stands, other]
    return placed(raw, which, maps, told)


def placed(raw: Mapping[str, Surface], which: Whole, maps: dict[str, Array], told: dict[str, Any]) -> Lain:
    """Every bone by its map."""
    pieces = int(which.max()) + 1
    neck = raw[NECK][0].copy()
    for n in range(pieces):
        neck[which == n] = tailor.moved(neck[which == n], maps[f"{NECK}.{n + 1}"])
    told["gap"] = float(cKDTree(neck[which == pieces - 1]).query(neck[which == pieces - 2])[0].min())
    bones = {part: (tailor.moved(points, maps[part]), faces if np.linalg.det(maps[part][:3, :3]) > 0 else faces[:, ::-1]) for part, (points, faces) in raw.items() if part != NECK}
    return Lain({**bones, NECK: (neck, raw[NECK][1])}, which, maps, told)


def mirror(here: Lain) -> Array:
    """The mirror the tinamou's trunk is seen in, for the leg and the wing the scan does not have. It is sought as the authors set the trunk, upright and straight."""
    by = here.maps[TRUNK]
    trunk = tailor.moved(here.bones[TRUNK][0], np.linalg.inv(by))
    some = cuts.few(trunk)
    turn, move, _ = mend.mirrored(some, float(some[:, 0].min() + some[:, 0].max()) / 2.0)
    out: Array = by @ tailor.matrix(turn, move) @ np.linalg.inv(by)
    return out


# The chicken, and its bones on the tinamou's.


@dataclass(frozen=True)
class Base:
    """The chicken as it lay: its skin, whose shares are told by bone with the helpers' given back to the bones they help, each bone's corners, its two ends, how much each piece of its skin holds, the mirrors that take its right wing and its right leg to its left, and the bone each one hangs on."""

    points: Array
    faces: Whole
    shares: Array
    names: list[str]
    bones: dict[str, Array]
    ends: dict[str, tuple[Array, Array]]
    rooms: dict[str, float]
    mirrors: dict[str, Array]
    above: dict[str, str | None]


def owner(name: str) -> str:
    """The bone a helper helps, and a bone itself."""
    return name.removesuffix(".fold").split(".twist.")[0]


def based(walk: Path, pieces: Path) -> Base:
    """Read the chicken."""
    for path, made in ((walk, "bones_wing.py"), (pieces, "bones_mend.py")):
        if not path.is_file():
            fail(f"{named(path, ROOT)} is missing. Make it with tools/{made}")
    with np.load(walk) as one, np.load(pieces) as other:
        every = [str(name) for name in one["names"]]
        names = [name for name in every if owner(name) == name]
        shares = np.zeros((len(one["points"]), len(names)))
        for column, name in enumerate(every):
            shares[:, names.index(owner(name))] += one["shares"][:, column]
        whose = one["bones.whose"]
        bones = {name: one["bones.points"][whose == every.index(name)].astype(float) for name in names}
        ends = {name: (one["heads"][every.index(name)].astype(float), one["tails"][every.index(name)].astype(float)) for name in names}
        rooms = {part: sum(coat.volume(other[f"skin.{piece}.points"], other[f"skin.{piece}.faces"]) for piece in own) for part, (own, _) in SKINS.items()}
        above = {name: owner(every[int(at)]) if at >= 0 else None for name, at in zip(every, one["parents"], strict=True) if name in names}
        return Base(one["points"].astype(float), one["faces"], shares, names, bones, ends, rooms, {side: other[side] for side in ("fore", "hind")}, above)


def necked(base: Base) -> tuple[list[str], Array]:
    """The chicken's neck bones from the trunk on, and the line through their joints."""
    names = sorted((name for name in base.names if name.startswith(f"{NECK}.")), key=lambda name: int(name.split(".")[1]))
    return names, np.array([*(base.ends[name][0] for name in names), base.ends["head"][0]])


@dataclass(frozen=True)
class Fit:
    """The map of every part, the two necks' lines, how the skull is rolled about them, how many times as wide the neck is, and the one size the trunk's bones ask for."""

    parts: dict[str, Array]
    own: cuts.Line
    other: cuts.Line
    roll: float
    across: float
    size: float


def put_on(points: Array, onto: Array) -> tuple[laid.Laid, Array]:
    """A bone laid on another with one size, and the same turn with the size that makes the room in its hull lie as the other's does."""
    some, there = tailor.even(points, GRAIN), tailor.even(onto, GRAIN)
    tried = [tailor.rounded(one, two, way, 30) for one, two in [(some[:: max(1, len(some) // tailor.FEW)], there[:: max(1, len(there) // tailor.FEW)])] for way in tailor.ways(one, two)]
    first = laid.lay(some, there, min(tried, key=lambda one: one[0])[1], tailor.KEEP, True)
    # A bone's corners lie in layers, one for each slice of its scan, and a long bone can come to rest a layer off. It is set going again from a little further up and down its length, and the closest is kept.
    way = first.turn @ np.linalg.eigh(np.cov(some.T))[1][:, -1]
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        rests = [first, *pool.map(lambda by: laid.lay(some, there, replace(first, move=first.move + by * way), tailor.KEEP, True), SLID)]
    first = min(rests, key=lambda one: float(np.mean(tailor.apart(tailor.moved(some, tailor.matrix(one.size * one.turn, one.move)), there))))
    return first, tailor.sized(points, onto, tailor.matrix(first.size * first.turn, first.move))


def copied(base: Base, fit: Fit) -> dict[str, list[float]]:
    """How far each of the chicken's bones ends from where it should, by the middle corner and by the furthest, when it is laid on a smaller copy of itself that is turned as the tinamou's bone is."""
    jobs = {**WHOLE, **{part: own for part, (_, _, own) in LIMBS.items()}}

    def off(part: str) -> list[float]:
        points = base.bones[jobs[part]]
        by = tailor.matrix(fit.size * turn_of(fit.parts[part]), fit.parts[part][:3, 3])
        far = np.linalg.norm(tailor.moved(points, put_on(points, tailor.moved(points, by))[1]) - tailor.moved(points, by), axis=1)
        return [float(np.median(far)), float(far.max())]

    with ThreadPoolExecutor(coat.WORKERS) as pool:
        return dict(zip(jobs, pool.map(off, jobs), strict=True))


def turn_of(by: Array) -> Array:
    """How a map turns what it stretches."""
    left, _, right = np.linalg.svd(by[:3, :3])
    out: Array = left @ right
    return out


def fitted(base: Base, here: Lain) -> Fit:
    """Lay every bone of the chicken on the tinamou's."""
    jobs = {**WHOLE, **{part: own for part, (_, _, own) in LIMBS.items()}}
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        found = dict(zip(jobs, pool.map(lambda part: put_on(base.bones[jobs[part]], here.bones[part][0]), jobs), strict=True))
    parts = {part: by for part, (_, by) in found.items()}
    _, joints = necked(base)
    pieces = int(here.pieces.max()) + 1
    first, last = (cuts.common(here.neck(n), here.bones[part][0]) for n, part in ((0, TRUNK), (pieces - 1, SKULL)))
    straight = [tailor.moved(here.neck(n), np.linalg.inv(here.maps[f"{NECK}.{n + 1}"])) for n in range(pieces)]
    middles = np.concatenate([tailor.moved(cuts.slices(one), here.maps[f"{NECK}.{n + 1}"]) for n, one in enumerate(straight)])
    own = cuts.line(joints, UP)
    other = cuts.line([first, *middles, last], turn_of(parts[TRUNK]) @ own.ways[0][:, 1])
    bones = np.concatenate([one for name, one in base.bones.items() if name.startswith(f"{NECK}.")])
    return Fit(parts, own, other, cuts.roll(own, other, turn_of(parts[SKULL])), cuts.spread(here.bones[NECK][0], other) / cuts.spread(bones, own), found[TRUNK][0].size)


def told(base: Base, fit: Fit, way: str, mirrored: Array, rolled: bool = True) -> Array:
    """The map of every bone of the chicken, its flesh told one of the ways. What the tinamou's scan has no bone of is seen in its trunk's mirror, and the toes go with the foot."""

    def sized(part: str, points: Array) -> Array:
        by = fit.parts[part]
        if way == "own":
            return by
        return tailor.restretched(by, points.mean(axis=0), np.linalg.eigh(np.cov(points.T))[1][:, -1], fit.size, fit.size)

    maps = {name: sized(part, base.bones[name]) for part, name in WHOLE.items()} | {own: sized(part, base.bones[own]) for part, (_, _, own) in LIMBS.items()}
    names, _ = necked(base)
    other = fit.other.rolled(np.linspace(0.0, fit.roll, len(fit.other.at))) if rolled else fit.other
    wide, long = (fit.across, fit.other.long / fit.own.long) if way == "own" else (fit.size, fit.size)
    maps |= dict(zip(names, cuts.along(fit.own, other, np.array([0.5 * (base.ends[name][0] + base.ends[name][1]) for name in names]), wide, long), strict=True))
    foot = LIMBS["foot"][2]
    maps |= {name: maps[foot] for name in base.names if name.startswith("left.RHD")}
    for name in base.names:
        if name not in maps:
            side, own = hang.split(name)
            # The chicken's two sides lie a little unlike each other, and its middle is not the scan's.
            right = base.mirrors["fore" if own in join.WING else "hind"]
            maps[name] = mirrored @ maps[f"{'right' if side == 'left' else 'left'}.{own}"] @ (np.linalg.inv(right) if side == "left" else right)
    return np.array([maps[name] for name in base.names])


def between(base: Base, maps: Array, share: float) -> Array:
    """Every bone's map so much of the way from the chicken to the tinamou: each turned about its own joint against the bone it hangs on, and stretched as it goes, so that no joint comes apart."""
    at = {name: n for n, name in enumerate(base.names)}
    out = np.tile(np.eye(4), (len(maps), 1, 1))
    turns, sizes = {}, {}
    for name, n in at.items():
        left, size, right = np.linalg.svd(maps[n][:3, :3])
        turns[name], sizes[name] = Rotation.from_matrix(left @ right), (right.T * size**share) @ right
    gone: dict[str, tuple[Any, Array]] = {}

    def go(name: str) -> tuple[Any, Array]:
        if name not in gone:
            own, over = base.ends[name][0], base.above[name]
            there = tailor.moved(own[None], maps[at[name]])[0]
            if over is None:
                gone[name] = Rotation.from_rotvec(share * turns[name].as_rotvec()), (1.0 - share) * own + share * there
            else:
                turn, place = go(over)
                first = base.ends[over][0]
                last = turns[over].inv().apply(there - tailor.moved(first[None], maps[at[over]])[0])
                gone[name] = turn * Rotation.from_rotvec(share * (turns[over].inv() * turns[name]).as_rotvec()), place + turn.apply((1.0 - share) * (own - first) + share * last)
        return gone[name]

    for name, n in at.items():
        turn, place = go(name)
        linear = turn.as_matrix() @ sizes[name]
        out[n] = tailor.matrix(linear, place - linear @ base.ends[name][0])
    return out


def carried(base: Base, maps: Array) -> Array:
    """The chicken's skin where its bones are taken."""
    out: Array = np.einsum("nk,kij,nj->ni", base.shares, maps[:, :3], np.c_[base.points, np.ones(len(base.points))], optimize=True)
    return out


def fuller(base: Base, times: float, first: float | None = breast.BACK, last: float = breast.UNDER) -> tuple[Base, float]:
    """The chicken with so many times as much room in its trunk, all of it below or, with no `first`, all round, and how many times as thick its flesh is where most is added."""
    bones, shares = base.bones[TRUNK], base.shares[:, base.names.index(TRUNK)]
    if first is not None:
        shares = shares * breast.below(breast.steep(base.points, bones), first, last)
    points, thick = breast.filled(base.points, coat.halved(base.faces), bones, shares, (times - 1.0) * base.rooms[TRUNK])
    return replace(base, points=points), thick


# The tinamou's own skin.


@dataclass(frozen=True)
class Own:
    """The tinamou's skin joined, some places of it, which of them are of which part, and how much each part's pieces hold."""

    points: Array
    faces: Whole
    some: Array
    asked: dict[str, Any]
    rooms: dict[str, float]


def owned(path: Path, scan: Path, here: Lain) -> Own:
    """Read it. The leg and the wing that are mirrors are not asked after, nor the toes."""
    if not path.is_file():
        fail(f"{named(path, ROOT)} is missing. Make it with tools/bones_coat_join.py --animal tinamou")
    with np.load(path) as one:
        made = {name: one[name] for name in one.files}
    some = made["points"][skin.thinned(made["points"], ASKED)].astype(float)
    at = np.clip(np.rint((some - made["low"]) / float(made["cell"])).astype(int), 0, np.array(made["part"].shape) - 1)
    of = np.array([str(name) for name in made["names"]])[made["part"][tuple(at.T)]]
    sides = {name: f"{join.ANIMALS['tinamou'].side_of(name)[0]}.{name}" for name in join.ANIMALS["tinamou"].limbs}
    asked = {part: np.isin(of, [sides.get(name, name) for name in names]) for part, (_, names) in SKINS.items()}
    # The scan's second axis runs down. The underside is the breast and the belly.
    trunk = here.bones[TRUNK][0]
    steep = breast.steep(some, trunk, -1.0)
    asked |= {name: asked[TRUNK] & which for name, which in (("back", steep > breast.BACK), ("sides", (steep <= breast.BACK) & (steep >= breast.UNDER)), ("underside", steep < breast.UNDER))}
    asked["front"] = asked["underside"] & (some[:, 2] > trunk[:, 2].min() + FRONT * np.ptp(trunk[:, 2]))
    files = {name: f"BodyVolumes/{name}_Skin_{kind}" for kind, names in join.TINAMOU.items() for name in names}
    with zipfile.ZipFile(scan) as archive:
        rooms = {part: sum(coat.volume(*surface(archive, files[name])) for name in names) for part, (_, names) in SKINS.items()}
    return Own(made["points"].astype(float), made["faces"], some, asked, rooms)


def off(some: Array, points: Array, faces: Whole) -> Array:
    """How far some places are from a skin, more than nothing where the skin goes round them."""
    near = cKDTree(np.concatenate([points, points[faces].mean(axis=1)])).query(some)[0]
    out: Array = np.where(coat.lines(points, faces, hang.APART).within(some) > 0, near, -near)
    return out


def held(own: Own, points: Array, faces: Whole) -> dict[str, dict[str, Any]]:
    """How far the tinamou's skin is from the one carried to it, part by part."""
    signed = off(own.some, points, faces)
    near = np.abs(signed)
    every = np.any([own.asked[part] for part in SKINS], axis=0)
    return {part: {"off": [float(np.median(near[some])), float(np.quantile(near[some], 0.9))], "side": float(np.median(signed[some]))} for part, some in {"all": every, **own.asked}.items()}


def rooms(base: Base, own: Own, fit: Fit, full: float) -> dict[str, list[float]]:
    """How much each part's skin holds in each, and how much the chicken's would on the tinamou's bones against the tinamou's own, by one size, by each bone's own stretch, and with so many times as much in its trunk."""
    times = {part: float(np.linalg.det(by[:3, :3])) for part, by in fit.parts.items()} | {NECK: fit.across**2 * fit.other.long / fit.own.long}
    times["tail"] = times[TRUNK]
    out = {part: [base.rooms[part] / 1000.0, own.rooms[part] / 1000.0, base.rooms[part] * fit.size**3 / own.rooms[part], base.rooms[part] * times[part] / own.rooms[part]] for part in SKINS}
    for part, one in out.items():
        one.append(one[3] * (full if part == TRUNK else 1.0))
    twice = {part: 2.0 if part in LIMBS else 1.0 for part in SKINS}
    mine, yours = (sum(twice[part] * one.rooms[part] for part in SKINS) for one in (base, own))
    out["all"] = [mine / 1000.0, yours / 1000.0, mine * fit.size**3 / yours, *(sum(twice[part] * own.rooms[part] * out[part][n] for part in SKINS) / yours for n in (3, 4))]
    return out


def fullness(path: Path) -> dict[str, list[float]]:
    """How many times as much room skin takes as the hull of its bones, in both birds and over all that the authors list."""
    birds = source.animals(source.members(path)[source.BIRDS], source.BIRD)
    out = {}
    for part, region in LISTED.items():
        ratio = {one.name: one.skin[region] / one.hull[region] for one in birds if one.has(region)}
        every = sorted(ratio.values())
        out[part] = [*(ratio[name] for name in BIRDS), every[0], float(np.median(every)), every[-1], *(every.index(ratio[name]) + 1 for name in BIRDS), len(every)]
    return out


def filling(path: Path) -> dict[str, Any]:
    """How full the trunk is for its bones in the chicken, in the other birds but the tinamou, and in the tinamou."""
    region = LISTED[TRUNK]
    ratio = {one.name: one.skin[region] / one.hull[region] for one in source.animals(source.members(path)[source.BIRDS], source.BIRD) if one.has(region)}
    mine, yours = (ratio[name] for name in BIRDS)
    low, middle, high = (float(one) for one in np.quantile([one for name, one in ratio.items() if name != BIRDS[1]], (0.25, 0.5, 0.75)))
    return {"chicken": mine, "others": middle, "quarters": [low, high], "tinamou": yours, "times": middle / mine}


def lies(base: Base, here: Lain, fit: Fit) -> dict[str, Any]:
    """How well each bone lies, and how it was stretched."""
    out: dict[str, Any] = {}
    for part, name in {**WHOLE, **{part: own for part, (_, _, own) in LIMBS.items()}}.items():
        by, points = fit.parts[part], base.bones[name]
        out[part] = {"off": list(tailor.apart(tailor.moved(points, by), here.bones[part][0])), **dict(zip(("long", "wide"), tailor.stretches(by, np.linalg.eigh(np.cov(points.T))[1][:, -1]), strict=True))}
    return out | {NECK: {"lengths": [fit.own.long, fit.other.long], "long": fit.other.long / fit.own.long, "wide": fit.across, "roll": float(np.degrees(fit.roll))}}


def skeleton(here: Lain, mirrored: Array) -> Surface:
    """All the tinamou's bones as one surface, its leg's and its wing's again in the mirror."""
    points, faces, count = [], [], 0
    for part, (corners, triangles) in here.bones.items():
        for by in (np.eye(4), mirrored) if part in LIMBS else (np.eye(4),):
            points.append(tailor.moved(corners, by))
            faces.append((triangles if by is not mirrored else triangles[:, ::-1]) + count)
            count += len(corners)
    return np.concatenate(points), np.concatenate(faces)


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, required=True, help="Tinamou.zip of Macaulay and others (2023)")
    parser.add_argument("--volumes", type=Path, help="scripts.zip of the same deposit, which lists how much skin and hulls hold")
    parser.add_argument("--walk", type=Path, default=folded.FILM, help="the chicken tools/bones_wing.py made")
    parser.add_argument("--pieces", type=Path, default=mended.FILM, help="what tools/bones_mend.py made")
    parser.add_argument("--joined", type=Path, default=JOINED, help="the tinamou's skin tools/bones_coat_join.py made")
    parser.add_argument("--fitted", type=Path, default=FITTED)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where both birds are written for the picture tool")
    parser.add_argument("--fit", action="store_true", help="put the tinamou's bones back, write where they lay and its mirror, and stop; with --verify, hold them against the saved table")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    if not args.fit and not args.fitted.is_file():
        fail(f"{named(args.fitted, ROOT)} is missing. Make it with --fit")
    here = lain(args.scan, None if args.fit else args.fitted)
    across = mirror(here)
    if args.fit:
        if args.verify:
            gap = differing(json.loads(args.out.read_text(encoding="utf-8"))["put"], json.loads(dump(tidy(here.told, WRITTEN))), within=AGREES)
            if gap:
                fail(f"the saved table is not what was found: {gap}")
            print(f"bones tinamou: every bone is back where {named(args.out, ROOT)} has it")
            return
        args.fitted.parent.mkdir(parents=True, exist_ok=True)
        places: dict[str, Any] = {f"at.{name}": by for name, by in here.maps.items()}
        np.savez_compressed(args.fitted, fore=across, hind=across, told=np.array(json.dumps(here.told)), **places)
        print(f"bones tinamou: the trunk shares {here.told['cut'][TRUNK][0]} corners with the thigh, and the neck ends {here.told['gap']:.1f} mm from the skull's · wrote {named(args.fitted, ROOT)}")
        return
    if args.volumes is None:
        fail("--volumes is needed")
    base = based(args.walk, args.pieces)
    own, fit, faces = owned(args.joined, args.scan, here), fitted(base, here), coat.halved(base.faces)
    maps = {way: told(base, fit, way, across) for way in WAYS[:2]}
    fill = filling(args.volumes)
    full, fill["thick"] = fuller(base, fill["times"])
    necks = {"the neck's roll left out": told(base, fit, "own", across, rolled=False), "the neck as wide as it is long": told(base, replace(fit, across=fit.other.long / fit.own.long), "own", across)}
    breasts = {
        "filled as the tinamou is": fuller(base, fill["tinamou"] / fill["chicken"]), "filled all round": fuller(base, fill["times"], None),
        "all of it from the side line down": fuller(base, fill["times"], last=0.0), "none of it above the side line": fuller(base, fill["times"], 0.0),
    }  # fmt: skip
    worn = {way: carried(base, by) for way, by in {**maps, **necks}.items()} | {way: carried(one, maps["own"]) for way, one in {"full": full, **{name: one for name, (one, _) in breasts.items()}}.items()}
    bones, theirs = skeleton(here, across), (own.points, coat.halved(own.faces))
    corners = np.concatenate([one for one, _ in here.bones.values()])
    skins: dict[str, tuple[Array, Whole]] = {**{way: (worn[way], faces) for way in WAYS}, "other": theirs}
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        found = dict(zip(worn, pool.map(lambda points: held(own, points, faces), worn.values()), strict=True))
        out = dict(zip(skins, pool.map(lambda one: 100.0 * float((coat.lines(one[0], one[1], hang.APART).within(corners) <= 0).mean()), skins.values()), strict=True))
    result: dict[str, Any] = {
        "put": here.told, "fit": {"size": fit.size, **lies(base, here, fit)}, "copy": copied(base, fit), "rooms": rooms(base, own, fit, fill["times"]), "over": fullness(args.volumes), "fill": fill, "ways": {way: found[way] for way in WAYS}, "out": out,
        "tried": {name: {part: found[name][part] for part in parts} for some, parts in ((necks, ("all", NECK)), (breasts, ("all", "back", "sides", "underside", "front"))) for name in some}, "asked": int(np.any([own.asked[part] for part in SKINS], axis=0).sum()), "drawn": {"corners": [len(base.points), len(own.points)]},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    plain, lean, best = (found[way]["all"]["off"][0] for way in WAYS)
    line = f"bones tinamou: the chicken's skin on the tinamou's bones is {lean:.1f} mm from the tinamou's own, by the middle place, and {best:.1f} mm with its breast filled, when it holds {100 * result['rooms']['all'][4]:.0f}% of it; by one size it is {plain:.1f} mm off"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    trunk = here.bones[TRUNK][0][:, 2]
    hip = 0.5 * (base.ends["left.RFemur"][0] + base.ends["right.RFemur"][0])
    kept: dict[str, Any] = {"points": base.points, "faces": base.faces, "other.points": own.points, "other.faces": own.faces, "names": np.array(base.names), "shares": base.shares, "fill": full.points - base.points, **{f"maps.{way}": by for way, by in maps.items()}, **{way: worn[way] for way in WAYS}}
    kept |= {"steps": np.array([between(base, maps["own"], float(share)) for share in np.linspace(0.0, 1.0, STEPS + 1)]), "hip": hip, "size.one": np.array(fit.size), "other.hip": tailor.moved(hip[None], fit.parts[TRUNK])[0], "other.off": -off(own.points, worn["full"], faces)}
    kept |= dict(zip(("bones.points", "bones.faces"), bones, strict=True))
    for name, share in SLICES.items():
        at = float(trunk.min() + share * np.ptp(trunk))
        kept |= {f"slice.{name}.{which}": tailor.outline(points, triangles, at) for which, (points, triangles) in {**skins, "bones": bones}.items()}
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **{name: one.astype(np.float32) if one.dtype == np.float64 else one for name, one in kept.items()})
    print(line)


if __name__ == "__main__":
    main()
