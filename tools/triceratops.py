"""Stand a Triceratops up: published outlines of its bones and its scanned skull, with an alligator's flesh over them.

    python tools/triceratops.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/triceratops_view.py -- --join
    python tools/triceratops.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip --caiman Caiman.zip

The first poses the outlines and makes every part. The second joins them into one
skin. The third measures that, tries the flesh on a caiman, whose skin is known,
and writes the table, or with `--verify` fails unless the saved table is what is
found.

Dempsey and others published the convex hull of every part of a Triceratops,
standing with its back level and its limbs straight down. The Smithsonian gives a
scan of a skeleton that lies collapsed, of which only the skull and the lower jaw
are used. Macaulay and others cut the skin of their scanned alligator at its
joints, and `tools/triceratops_flesh.py` tells how thick its flesh is over each
part's outline. That goes over the outlines of the Triceratops, as much of it as
the middle one of seven crocodilians has.

The hands and the feet are the outlines themselves under an even skin. The pads
under them, the cheeks, the side of the nose and what fills the corners at the
shoulders and the hips, the joints and the roots of the neck and the tail are
guessed. Every corner of the skin is kept with which of the four it is. All
lengths here are in centimetres.

There is no living Triceratops to hold this to.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_join as join
import numpy as np
import triceratops_flesh as flesh
from bodyvolume import estimate, lengths, skeleton, source
from bones import coat, outlined, soft, tailor
from bones.mend import Whole
from bones.outlined import Room
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from triceratops_flesh import Flesh

ROOT = Path(__file__).resolve().parents[1]
VERSION = "triceratops-v1"
OUT = ROOT / "docs" / "triceratops" / "v1" / "triceratops.json"
BUILD = ROOT / "build" / "triceratops" / "v1"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
AGREES, WRITTEN = 6e-3, 4
ANIMAL = "Ornithischians/Triceratops.obj"
LARGEST = 50_000_000
SOURCES: dict[str, Any] = {
    "outlines": {"doi": "10.6084/m9.figshare.27283401.v2", "file": "Ornithischians.zip", "sha256": "5a85dce97799f01ba28658e4baa5bd5dc9d5ee4b5adef0a40558085e404576db", "animal": "Triceratops", "licence": "CC BY 4.0"},
    "skull": {"doi": "10.5281/zenodo.10350221", "file": "e9c507f179ed4455aac3b208c9e6c973.glb", "sha256": "1d22e44afe03a92e8a6e47dc62666ddc33fc612765cc9cb58aa1e687612aeb1b", "by": "Smithsonian Institution", "licence": "CC0 1.0"},
    "base": {"doi": "10.1038/s41467-023-37317-y", "file": "Alligator.zip", "sha256": join.SHA256, "licence": "CC BY 4.0"},
    "trial": {"doi": "10.1038/s41467-023-37317-y", "file": "Caiman.zip", "sha256": join.ANIMALS["caiman"].sha256, "licence": "CC BY 4.0"},
    "volumes": {"doi": "10.1038/s41467-023-37317-y", "file": "scripts.zip", "sha256": source.SHA256, "licence": "CC BY 4.0"},
}
# The head's horns and frill have hulls of their own, which the region names of the other animals leave out.
ORNAMENT = "Cranial_ornamentation"
TRUNK, NECK, TAIL = "trunk", "neck", "tail"
FORE, HIND = ("upper arm", "forearm", "hand"), ("thigh", "shank", "foot")
# Each part that gets the alligator's flesh: what its outlines are called, what the scans call it, and its name in the table of volumes.
PARTS: dict[str, tuple[tuple[str, ...], str, str]] = {
    TRUNK: (("Torso",), "Torso", "Torso"), NECK: (("Neck2", "Neck1"), "Neck", "Neck"), TAIL: (("Tail1", "Tail2", "Tail3", "Tail4"), "Tail", "Tail"),
    "upper arm": (("UpperArm",), "Humerus", "Humeral"), "forearm": (("Forearm",), "Forearm", "Forearm"), "thigh": (("Thigh",), "Femur", "Thigh"), "shank": (("Shank",), "TibFib", "Shank"),
}  # fmt: skip
LIMBS = ("upper arm", "forearm", "thigh", "shank")
TRIED = tuple(part for part in PARTS if part != TAIL)
# A part of the middle lies ahead, and a limb's part hangs: the axis along it, the two across and which way along it runs.
AHEAD: tuple[int, tuple[int, int], float] = (0, (1, 2), 1.0)
HANGS: tuple[int, tuple[int, int], float] = (1, (0, 2), -1.0)
# Whether a limb's next bone folds ahead of it or behind.
FOLDS = {"upper arm": ("forearm", 1.0), "forearm": ("upper arm", -1.0), "thigh": ("shank", -1.0), "shank": ("thigh", 1.0)}
# The alligator lies on its belly and the caiman on its back, and each has the limbs of one side.
LIES = {"Alligator": (1.0, "R"), "Caiman": (-1.0, "L")}

# Where the scanned skull goes on the outlines' one, to begin with: the turn from the outlines to the scan, found by trying 160 and keeping the nearest.
TURN = np.array([[-0.16, 0.95, -0.28], [-0.47, 0.18, 0.87], [0.87, 0.27, 0.41]])
SLIDE = np.array([0.68, 1.28, -0.71])
KEPT, ROUNDS = 0.9, 60

# What was chosen, in centimetres and degrees.
# The upper arm points so far below level, with its elbow so far out and open so wide. Each is the middle of what was published from the joints of horned dinosaurs.
LOW, OUTWARDS, ELBOW = 33.5, 28.0, 100.0
# How far the lower end of the foot's long bones and of the hand's leans ahead.
LEANS = {"foot": 15.0, "hand": 8.0}
# The shank leans back so many times as far as the thigh leans ahead. How far that is follows, as the feet have to be on the ground the hands are on.
BACK = 1.3
# The fingers and the toes are bent up from straight down by so much, and the toes spread by so much, from the inside out.
FINGERS, TOES, SPREAD = 50.0, 58.0, (-14.0, -4.0, 5.0, 15.0)
# How far the alligator's flesh is evened out, in steps of `tools/triceratops_flesh.py`, over the middle of the body and over a limb. On the caiman it is as near as with less, to a fifth of a millimetre.
EVEN = {"middle": (1.5, 1.5), "limbs": (3.0, 3.0)}
# In how many slices a bent neck is laid straight.
SLICES = 8
# No flesh is thinner than this hide.
HIDE = 1.5
# The even skin over the scanned skull, over a finger or a toe, and over the palm and the sole's long bones.
THIN, DIGIT, PALM = 1.0, 2.0, 3.0
# The mouth is closed by so much about the jaw's joint.
SHUT = 14.5
# The grid the skull is wrapped on, and the largest ball that does not go into a hollow of it.
CELL, CLOSE = 1.0, 2.0
# The places of the skull the nose's side and the cheeks are filled between: how far along and how high.
NOSE = ((345.0, 392.0), (-100.0, -45.0))
CHEEK = ((300.0, 370.0), (-116.0, -74.0))
# The pad behind and under the toes, and under the hand: how much of the long bones it takes in, and how far back it goes.
PAD = {"foot": (0.45, 7.0), "hand": (0.5, 2.0)}
# The corners that are filled at the shoulder and the hip: how much of the limb's part, and between which places of the trunk.
CORNERS = {"upper arm": (0.3, (112.0, 172.0), (-95.0, -25.0)), "thigh": (0.3, (-45.0, 48.0), (-50.0, 22.0))}
# Where one part runs into the next, a hull goes round so much of the one and so much of the other.
BRIDGES = {
    "tail root": ((TRUNK, (0.05, 0.14)), (TAIL, (0.62, 0.74))), "neck root": ((TRUNK, (0.84, 0.95)), (NECK, (0.3, 0.45))),
    "elbow": (("upper arm", (0.78, 0.96)), ("forearm", (0.04, 0.3))), "knee": (("thigh", (0.8, 0.96)), ("shank", (0.04, 0.28))),
    "ankle": (("shank", (0.5, 0.97)), ("foot", (0.0, 0.35))), "wrist": (("forearm", (0.82, 0.97)), ("hand", (0.0, 0.35))),
}  # fmt: skip
# Over how much of its length each end of a part is drawn in. The neck's front end goes in behind the frill.
BLUNT = {TRUNK: (0.12, 0.08), NECK: (0.02, 0.8), TAIL: (0.02, 0.02), **dict.fromkeys(LIMBS, (0.08, 0.08))}
# The kinds of skin.
KINDS = ("carried", "scan", "outline", "guessed")
# What the outlines' authors took a cubic centimetre to weigh, in grams.
WEIGHS = {TRUNK: 0.85, NECK: 0.8, "else": 1.0}
PAIRED = (*FORE, *HIND)
NOTHING: Mapping[str, Callable[[Flesh], Flesh]] = {}

ABOUT = {
    "units": "centimetres, litres, degrees, tonnes, or times as much",
    "flesh": "for each part: how many times as much as its outline the alligator's holds under its flesh; the least, the middle one and the most of the crocodilians listed; how many times as thick the alligator's flesh is made so that the Triceratops' part holds the middle one's amount; how far its outline is from its middle on the whole; and how thick it is then, by the one place in ten with the least, the middle one and the one in ten with the most",
    "trial": "the caiman told by its outlines, the alligator's flesh and the middle amount of the crocodilians other than the two. holds: how much it is told to hold against what its own skin does; off: how far the told skin is from its own, by the middle place and by nine in ten; wide: how far its bones' outline is from the middle on the whole. plain: the same holds and the middle place with as much flesh as the alligator has; level: the middle place with the middle amount laid on equally thick all over. bent: how many times as large the outline of the caiman's neck is, bent as it lay, as it would be with its middle laid straight in eight slices",
    "skull": "how far the corners of the outlines of the head are from the scanned skull laid on them, by the middle one and by nine in ten, and how many times as large the scan is",
    "pose": "what follows from what was chosen. lean: how far ahead the forearm's lower end leans; thigh: the same of the thigh; knee: how wide it is open; short: how far the hands would hang above the ground if the hind legs were straight; joints: where they are, ahead of the hip's, up from the ground and to the right",
    "skin": "the joined skin. kinds: how much of its surface is the alligator's flesh carried over, the scanned skull, the outlines themselves, and guessed; moved: how far taking the edges off moved it, by the middle corner and the furthest; let: how much of it was then let out over the outlines, and by how much at most",
    "parts": "how many litres of the joined skin are each part's, with both sides counted and what fills a corner or a joint counted to the part it runs into",
    "balance": "feet: how far ahead the middle of the hind foot and of the hand on the ground are; even: how far ahead the middle of the animal is if all of it weighs the same, and how much of its weight is then on its hands; told: the same with what the outlines' authors took each part to weigh; tonnes: what it then weighs; range: the litres, and the share on its hands, with every part as full as the least and as the most of the crocodilians",
    "out": "how many in a hundred of the corners of the outlines are outside the skin, and how far the furthest is",
    "chosen": "what nothing measured here gave",
}


def fail(message: str) -> None:
    raise SystemExit(f"triceratops: {message}")


def opened(path: Path, which: str) -> bytes:
    """A file's contents, if it is the one this study read."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCES[which]["sha256"]:
        fail(f"{path.name} is not the file this study read")
    return data


def corners(points: Array) -> Array:
    out: Array = points[ConvexHull(points).vertices]
    return out


# The Triceratops.


@dataclass(frozen=True)
class Fossil:
    """Its outlines by name, the separate ones of its fingers and toes from the inside out, its head's with the horns and the frill, its joints, and what each region's hulls hold in litres."""

    parts: dict[str, Array]
    fingers: list[Array]
    toes: list[Array]
    head: list[Array]
    joints: dict[str, Array]
    hulls: dict[str, float]


def fossil(path: Path) -> Fossil:
    opened(path, "outlines")
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(ANIMAL)
        if info.file_size > LARGEST:
            fail(f"{ANIMAL} claims {info.file_size} bytes")
        named_ = skeleton.read_obj(archive.read(info).decode("utf-8", "replace"))
    regions = skeleton.regions({name: part for name, part in named_.items() if name != ORNAMENT})
    joints = {name: 100.0 * np.array(at) for name, at in lengths.measured(regions)["joints"].items()}
    # The fingers go round the hand from the front of its inside to the back.
    fingers = sorted((100.0 * one for one in skeleton.pieces(named_["MD"])), key=lambda one: -float(one[:, 0].mean()))
    toes = sorted((100.0 * one for one in skeleton.pieces(named_["PD"])), key=lambda one: float(one[:, 2].mean()))
    if len(fingers) != 5 or len(toes) != len(SPREAD):
        fail(f"it has {len(fingers)} fingers and {len(toes)} toes")
    head = [100.0 * corners(named_["Head"].points), *(100.0 * corners(one) for one in skeleton.pieces(named_[ORNAMENT]))]
    return Fossil({name: 100.0 * corners(part.points) for name, part in named_.items() if name != ORNAMENT}, fingers, toes, head, joints, {name: 1000.0 * one.each_piece for name, one in regions.items()})


# The scanned skull.


def scanned(path: Path) -> tuple[Array, Whole]:
    """All of the scan's corners, in metres, and its triangles. Only its plain buffers are read."""
    data = opened(path, "skull")
    magic, _, size = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or size != len(data):
        fail("the scan is not a whole binary glTF")
    long, _ = struct.unpack_from("<II", data, 12)
    told, body = json.loads(data[20 : 20 + long]), data[28 + long :]

    def read(which: int) -> Array:
        one = told["accessors"][which]
        view = told["bufferViews"][one["bufferView"]]
        kind, wide = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[one["componentType"]], {"VEC3": 3, "SCALAR": 1}[one["type"]]
        if view.get("byteStride", 0) not in (0, wide * np.dtype(kind).itemsize):
            fail("the scan's corners are not packed side by side")
        out: Array = np.frombuffer(body, kind, one["count"] * wide, view.get("byteOffset", 0) + one.get("byteOffset", 0)).reshape(-1, wide)
        return out

    points, faces, count = [], [], 0
    for mesh in told["meshes"]:
        for some in mesh["primitives"]:
            points.append(read(some["attributes"]["POSITION"]).astype(float))
            faces.append(read(some["indices"]).astype(np.int64).reshape(-1, 3) + count)
            count += len(points[-1])
    return np.concatenate(points), np.concatenate(faces)


def loose(points: Array, faces: Whole) -> list[tuple[Array, Whole]]:
    """The pieces of a surface that do not touch, the one with the most corners first. Corners at the same place are one."""
    _, first, same = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
    points, faces = points[first], same.ravel()[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    _, label = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(points), len(points))), directed=False)
    out = []
    for one in np.argsort(-np.bincount(label), kind="stable"):
        used, own = np.unique(faces[label[faces[:, 0]] == one], return_inverse=True)
        out.append((points[used], own.reshape(-1, 3)))
    return out


def fitted(head: Sequence[Array], scan: Array) -> tuple[Array, list[float]]:
    """The map from the scan to the outlines, and how well the two agree. The nearest nine in ten of the outlines' corners are laid on the scan, over and over."""
    own, tree = np.concatenate(list(head)) / 100.0, cKDTree(scan)
    size, turn, slide = 1.0, tailor.matrix(TURN, SLIDE)[:3, :3], SLIDE
    for _ in range(ROUNDS):
        far, which = tree.query(size * own @ turn.T + slide)
        keep = far <= np.quantile(far, KEPT)
        a, b = own[keep], scan[which[keep]]
        u, s, v = np.linalg.svd((a - a.mean(axis=0)).T @ (b - b.mean(axis=0)))
        hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T))])
        turn = v.T @ hand @ u.T
        size = float((s * np.diag(hand)).sum() / ((a - a.mean(axis=0)) ** 2).sum())
        slide = b.mean(axis=0) - size * turn @ a.mean(axis=0)
    far = 100.0 * tree.query(size * own @ turn.T + slide)[0]
    back = 100.0 * turn.T / size
    return tailor.matrix(back, -back @ slide), [float(np.median(far)), float(np.quantile(far, 0.9)), size]


@dataclass(frozen=True)
class Head:
    """The scanned skull with its mouth shut and its right half on both sides: places all over it and over its jaw, the grid of an even skin over them, how well it lies on the outlines, and the scan itself so, for the pictures."""

    skull: Array
    jaw: Array
    field: Array
    low: Array
    lies: list[float]
    bare: tuple[Array, Whole]


def both(points: Array) -> Array:
    """The right half of some places, and the same in a mirror."""
    half = points[points[:, 2] >= 0.0]
    return np.concatenate([half, half * [1.0, 1.0, -1.0]])


def headed(path: Path, there: Fossil) -> Head:
    _, skull, jaw, *_ = loose(*scanned(path))
    by, lies = fitted(there.head, np.concatenate([skull[0], jaw[0]]))
    upper, lower = (tailor.moved(points, by) for points, _ in (skull, jaw))
    # The joint is at the back of the jaw, under the skull's hanging bone.
    back = lower[lower[:, 0] < lower[:, 0].min() + 8.0]
    joint = np.array([back[:, 0].mean(), back[:, 1].max(), 0.0])
    lower = (lower - joint) @ coat.about(np.array([0.0, 0.0, 1.0]), SHUT).T + joint
    above, below = (both(flesh.sown(points, faces, 0.7 * CELL)) for points, faces in ((upper, skull[1]), (lower, jaw[1])))
    field, low = flesh.wrapped([above, below], CELL, CLOSE, THIN)
    points, faces = np.concatenate([upper, lower]), np.concatenate([skull[1], jaw[1] + len(upper)])
    faces = faces[points[faces][:, :, 2].mean(axis=1) > 0.0]
    return Head(above, below, field, low, lies, (np.concatenate([points, points * [1.0, 1.0, -1.0]]), np.concatenate([faces, faces[:, ::-1] + len(points)])))


def among(points: Array, box: tuple[tuple[float, float], tuple[float, float]]) -> Array:
    """The places between two along and two up."""
    (a, b), (c, d) = box
    out: Array = points[(points[:, 0] > a) & (points[:, 0] < b) & (points[:, 1] > c) & (points[:, 1] < d)]
    return out


# The crocodilians.


def own_parts(path: Path, animal: str, which: str) -> dict[str, tuple[Array, Array]]:
    """A scanned crocodilian's bones and skin, part by part, each turned to lie as the outlines stand: a part of the middle ahead, and a limb's down with the way it folds ahead."""
    opened(path, which)
    up, side = LIES[animal]
    with zipfile.ZipFile(path) as archive:

        def read(job: tuple[str, str]) -> Array:
            inner = f"{animal}/{job[0]}/{side if job[1] in LIMBS else ''}{PARTS[job[1]][1]}{'' if job[0] == 'Bones' else '_Skin_C'}.obj"
            out: Array = np.array([line.split()[1:4] for line in archive.read(inner).split(b"\n") if line.startswith(b"v ")], dtype=float)
            return out

        read_ = {(kind, part): read((kind, part)) for kind in ("Bones", "BodyVolumes") for part in TRIED}
    long = np.array([[0.0, 0.0, 1.0], [0.0, up, 0.0]])
    turns = {part: np.vstack([long, np.cross(*long)]) for part in (TRUNK, NECK)}
    bones = {part: read_["Bones", part] for part in LIMBS}
    way = {}
    for upper, lower in (("upper arm", "forearm"), ("thigh", "shank")):
        way[upper] = flesh.longways(bones[upper], bones[lower].mean(axis=0))
        way[lower] = -flesh.longways(bones[lower], bones[upper].mean(axis=0))
    for part, (next_, folds) in FOLDS.items():
        turns[part] = flesh.upright(way[part], way[next_], folds, side == "R")
    return {part: (read_["Bones", part] @ by.T, read_["BodyVolumes", part] @ by.T) for part, by in turns.items()}


def tailed(path: Path) -> tuple[Array, Array]:
    """The alligator's tail as Bones V46 has it, laid straight, as it is rolled up in the scan: its bones and its skin. They lie as its trunk does."""
    with np.load(path, allow_pickle=False) as rig:
        names = [str(name) for name in rig["names"]]
        own = [n for n, name in enumerate(names) if name.startswith("tail.")]
        bones = rig["bones.points"][np.isin(rig["bones.whose"], own)]
        skin = rig["points"][rig["shares"][:, own].sum(axis=1) > 0.9]
    turn = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    return bones.astype(float) @ turn.T, skin.astype(float) @ turn.T


def roomed(part: str, points: Array) -> Room:
    return outlined.roomed(corners(points), *(HANGS if part in LIMBS else AHEAD), 0.02 if part == TAIL else outlined.END)


def worn(part: str, bones: Array, skin: Array) -> tuple[Room, Flesh]:
    """A part's outline and its flesh, evened out enough to be handed on. A part of the middle gets the same on both sides, as the alligator lay with its neck bent to one."""
    room = roomed(part, bones)
    one = flesh.told(room, skin, EVEN["limbs" if part in LIMBS else "middle"])
    return room, one if part in LIMBS else flesh.mirrored(one)


def bend(bones: Array) -> float:
    """How many times as large the hull of some bones that lie ahead is as it would be if their middle were laid straight."""
    ahead = bones[:, 0]
    cuts = np.linspace(ahead.min(), ahead.max(), SLICES + 1)
    told = [(0.5 * (a + b), one) for a, b in pairwise(cuts) if len(one := bones[(ahead >= a) & (ahead <= b)][:, 1:])]
    at, middles = np.array([here for here, _ in told]), np.array([0.5 * (one.min(axis=0) + one.max(axis=0)) for _, one in told])
    # The line goes on beyond the first and the last middle as it came.
    ends = [middles[n] + (cuts[n] - at[n]) * (middles[n] - middles[beside]) / (at[n] - at[beside]) for n, beside in ((0, 1), (-1, -2))]
    at, middles = np.concatenate([cuts[:1], at, cuts[-1:]]), np.concatenate([ends[:1], middles, ends[1:]])
    straight = bones.copy()
    for n in (0, 1):
        straight[:, n + 1] -= np.interp(ahead, at, middles[:, n])
    return float(ConvexHull(bones).volume / ConvexHull(straight).volume)


def round_(one: Flesh) -> Flesh:
    """A tail's flesh the same all round, so that the height of an alligator's is not handed on."""
    return Flesh(np.repeat(one.over.mean(axis=1, keepdims=True), flesh.ROUND, axis=1), one.known)


def factors(path: Path, without: Sequence[str] = ()) -> dict[str, list[float]]:
    """How many times the room of its hull the skin of each part takes in the crocodilians: the least, the middle one and the most."""
    text = source.members(path)
    crocodiles = [one for one in source.animals(text[source.OTHERS]) if one.group == source.CROCODILIAN and not any(name in one.name for name in without)]
    return {region: [float(np.quantile([one.skin[region] / one.hull[region] for one in crocodiles if one.has(region)], at)) for at in (0.0, 0.5, 1.0)] for region in estimate.REGIONS}


@dataclass(frozen=True)
class Dressed:
    """A part of the Triceratops: its outline told along it, the flesh it is given, and how many times as thick as the alligator's that is."""

    room: Room
    flesh: Flesh
    times: float


def dressed(there: Fossil, base: Mapping[str, tuple[Array, Array]], factor: Mapping[str, Sequence[float]], shaped: Mapping[str, Callable[[Flesh], Flesh]] = NOTHING) -> tuple[dict[str, Dressed], dict[str, list[float]]]:
    """The alligator's flesh over each outline, as much as the middle crocodilian's, and what is told of it. A part that is `shaped` has its flesh laid otherwise first."""
    out, said = {}, {}
    for part, (names, _, region) in PARTS.items():
        (mine, own), room = worn(part, *base[part]), roomed(part, np.concatenate([there.parts[name] for name in names]))
        own = round_(own) if part == TAIL else shaped[part](own) if part in shaped else own
        # The tail's pieces hold less than one hull round all of them.
        want = factor[region][1] * (1000.0 * there.hulls[region] / flesh.holds(room) if part == TAIL else 1.0)
        put, times = flesh.filled(room, own, want, HIDE)
        out[part] = Dressed(room, put, times)
        said[part] = [flesh.holds(mine, own) / flesh.holds(mine), *factor[region], times, room.wide, *(float(one) for one in np.quantile(np.maximum(put.over, 0.0) * room.wide, (0.1, 0.5, 0.9)))]
    return out, said


def tried(base: Mapping[str, tuple[Array, Array]], caiman: Mapping[str, tuple[Array, Array]], factor: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Tell the caiman's skin by its outlines alone, and hold it to its own."""
    out: dict[str, Any] = {}
    rooms = np.zeros(3)
    for part in TRIED:
        _, alligator = worn(part, *base[part])
        room = roomed(part, caiman[part][0])
        own, amount = flesh.told(room, caiman[part][1]), factor[PARTS[part][2]][1]
        put, level = (flesh.filled(room, one, amount)[0] for one in (alligator, flesh.even_(1.0)))
        true = flesh.holds(room, own)
        off, plain, same = (0.1 * np.abs(flesh.reaches(room, one) - flesh.reaches(room, own))[own.known] for one in (put, alligator, level))
        out[part] = {"holds": flesh.holds(room, put) / true, "off": [float(np.median(off)), float(np.quantile(off, 0.9))], "wide": 0.1 * room.wide, "plain": [flesh.holds(room, alligator) / true, float(np.median(plain))], "level": float(np.median(same))}
        rooms += (2.0 if part in LIMBS else 1.0) * np.array([true, flesh.holds(room, put), flesh.holds(room, alligator)])
    out[NECK]["bent"] = bend(caiman[NECK][0])
    return {**out, "all": {"holds": float(rooms[1] / rooms[0]), "plain": float(rooms[2] / rooms[0])}}


# How it stands.


@dataclass(frozen=True)
class Stood:
    """The map that takes each part's outline from straight down to the pose, its joints there, how far the forearm and the thigh lean ahead, how wide the knee is open, how high the hands would be if the hind legs were straight, and how high the ground is."""

    places: dict[str, Array]
    joints: dict[str, Array]
    lean: float
    thigh: float
    knee: float
    short: float
    ground: float


def hung(there: Fossil, parts: Sequence[str], joints: Sequence[str], ways: Sequence[Array]) -> tuple[dict[str, Array], dict[str, Array]]:
    """A limb hung from its first joint, each part turned the shortest way from straight down."""
    at = there.joints[joints[0]]
    places, out = {}, {joints[0]: at}
    for part, first, last, way in zip(parts, joints[:-1], joints[1:], ways, strict=True):
        turn = flesh.swung(way)
        places[part] = tailor.matrix(turn, at - turn @ there.joints[first])
        at = tailor.moved(there.joints[last][None], places[part])[0]
        out[last] = at
    return places, out


def knuckle(digit: Array) -> Array:
    """The top of a finger or a toe that hangs."""
    out: Array = digit[digit[:, 1] > digit[:, 1].max() - 4.0].mean(axis=0)
    return out


def outwards(there: Fossil) -> Array:
    """The way from the middle of the hand to the top of each finger."""
    tops = np.array([knuckle(one) for one in there.fingers])
    # The fingers stand round an arc. Its middle is as far behind the third as the first and the last are apart.
    span = tops[0] - tops[-1]
    inwards = np.cross(span / np.linalg.norm(span), [0.0, 1.0, 0.0])
    inwards = inwards if inwards @ (tops[2] - 0.5 * (tops[0] + tops[-1])) < 0.0 else -inwards
    middle = 0.5 * (tops[0] + tops[-1]) + 0.25 * np.linalg.norm(span) * inwards
    out: Array = tops - middle
    return out


def bent(there: Fossil, places: Mapping[str, Array]) -> dict[str, Array]:
    """The fingers and the toes as they stand: each bent up from straight down, a finger away from the middle of the hand and a toe ahead."""
    out = {}
    jobs = [("finger", "hand", FINGERS, there.fingers, outwards(there)), ("toe", "foot", TOES, there.toes, np.array([[np.cos(np.radians(one)), 0.0, np.sin(np.radians(one))] for one in SPREAD]))]
    for name, part, up, digits, ways in jobs:
        for n, (digit, way) in enumerate(zip(digits, ways, strict=True), 1):
            flat = np.array([way[0], 0.0, way[2]]) / np.hypot(way[0], way[2])
            turn = flesh.swung(np.sin(np.radians(up)) * flat + np.cos(np.radians(up)) * flesh.DOWN)
            top = knuckle(digit)
            out[f"{name}{n}"] = (digit - top) @ turn.T + tailor.moved(top[None], places[part])[0]
    return out


def stood(there: Fossil) -> Stood:
    """Stand it with its back level as the outlines have it and its arms as published, and bend its hind legs until its feet are on the ground its hands are on."""
    upper, lower = flesh.folded(LOW, OUTWARDS, ELBOW)
    fore, joints = hung(there, FORE, ("shoulder", "elbow", "wrist", "finger_tip"), [upper, lower, flesh.leaning(LEANS["hand"])])
    del joints["finger_tip"]

    def leg(lean: float) -> tuple[dict[str, Array], dict[str, Array]]:
        return hung(there, HIND, ("hip", "knee", "ankle", "toe_base"), [flesh.leaning(lean), flesh.leaning(-BACK * lean), flesh.leaning(LEANS["foot"])])

    def lowest(name: str, some: Mapping[str, Array]) -> float:
        return min(float(one[:, 1].min()) for key, one in bent(there, {"hand": np.eye(4), "foot": np.eye(4), **some}).items() if key.startswith(name)) - DIGIT

    ground = lowest("finger", fore)
    thigh = flesh.level(lambda lean: lowest("toe", leg(lean)[0]) - ground, 0.0, 50.0)
    hind, more = leg(thigh)
    return Stood({**fore, **hind}, {**joints, **more}, float(np.degrees(np.arctan2(lower[0], -lower[1]))), thigh, 180.0 - (1.0 + BACK) * thigh, ground - lowest("toe", leg(0.0)[0]), ground)


Part = tuple[Array, Whole, str]
# What makes the fingers, the toes and the pads under them, from the outlines, the pose, and the hand's and the foot's long bones as they stand: the outlines of the digits, and the parts of the right side.
Feet = Callable[[Fossil, Stood, Mapping[str, Array]], tuple[dict[str, Array], dict[str, Part]]]


def padded(there: Fossil, pose: Stood, bones: Mapping[str, Array]) -> tuple[dict[str, Array], dict[str, Part]]:
    """Every finger and toe bent alike under an even skin, and a pad under the hand and the foot."""
    digits = bent(there, pose.places)
    made: dict[str, Part] = {name: (*outlined.grown(one, DIGIT), "outline") for name, one in digits.items()}
    for part, (share, back) in PAD.items():
        bone, own = bones["Wrist" if part == "hand" else "MT"], [one for name, one in digits.items() if name.startswith("finger" if part == "hand" else "toe")]
        low, high = bone[:, 1].min(), bone[:, 1].max()
        under = bone[bone[:, 1] < low + share * (high - low)]
        flat = np.column_stack([under[:, 0] - back, np.full(len(under), pose.ground + DIGIT), under[:, 2]])
        near = [one[one[:, 0] < np.quantile(one[:, 0], 0.4)] for one in own[: 3 if part == "hand" else None]]
        made[f"{part} pad"] = (*outlined.grown(np.concatenate([under, flat, *near]), DIGIT), "guessed")
    return digits, made


def pieces_of(there: Fossil, put: Mapping[str, Dressed], pose: Stood, head: Head, feet: Feet = padded) -> tuple[dict[str, Part], dict[str, Array]]:
    """Every part but the head's wrapped skull as a closed surface and which kind of skin it is, and the outlines themselves as they stand."""
    made: dict[str, Part] = {}
    bare = {name: tailor.moved(there.parts[name], pose.places[part]) if part in pose.places else there.parts[name] for part, (names, _, _) in PARTS.items() for name in names}
    bare |= {"Wrist": tailor.moved(there.parts["Wrist"], pose.places["hand"]), "MT": tailor.moved(there.parts["MT"], pose.places["foot"])}
    digits, shod = feet(there, pose, bare)
    bare |= digits

    def add(name: str, points: Array, faces: Whole, kind: str, sides: bool) -> None:
        if sides:
            made[f"right.{name}"] = points, faces, kind
            made[f"left.{name}"] = points * [1.0, 1.0, -1.0], faces[:, ::-1], kind
        else:
            made[name] = points, faces, kind

    tubes = {part: flesh.tube(one.room, one.flesh, BLUNT[part]) for part, one in put.items()}
    for part, (points, faces) in tubes.items():
        add(part, tailor.moved(points, pose.places[part]) if part in LIMBS else points, faces, "carried", part in LIMBS)
    add("hand", *outlined.grown(bare["Wrist"], PALM), "outline", True)
    add("foot", *outlined.grown(bare["MT"], PALM), "outline", True)
    for name, part_ in shod.items():
        add(name, *part_, True)
    trunk = tubes[TRUNK][0]
    for part, (share, (behind, ahead), (least, most)) in CORNERS.items():
        limb, one = tailor.moved(tubes[part][0], pose.places[part]), put[part].room
        top = limb[one.along(tubes[part][0]) < share]
        side = trunk[(trunk[:, 0] > behind) & (trunk[:, 0] < ahead) & (trunk[:, 1] > least) & (trunk[:, 1] < most) & (trunk[:, 2] > 20.0)]
        add(f"{part} corner", *outlined.grown(np.concatenate([top, side]), 0.0), "guessed", True)
    for name, pair in BRIDGES.items():
        ends = []
        for part, (first, last) in pair:
            if part in tubes:
                far = put[part].room.along(tubes[part][0])
                own = tubes[part][0][(far >= first) & (far <= last)]
                ends.append(tailor.moved(own, pose.places[part]) if part in LIMBS else own)
            else:
                points = made[f"right.{part}"][0]
                far = (points[:, 1].max() - points[:, 1]) / np.ptp(points[:, 1])
                ends.append(points[(far >= first) & (far <= last)])
        add(name, *outlined.grown(np.concatenate(ends), 0.0), "guessed", pair[0][0] in LIMBS)
    add("nose", *outlined.grown(among(head.skull, NOSE), 0.0), "guessed", False)
    add("cheek", *outlined.grown(np.concatenate([among(head.skull, CHEEK), among(head.jaw, CHEEK)]), 0.0), "guessed", False)
    return made, bare


# The joined skin.


def balanced(parts: Mapping[str, tuple[float, Array]], pose: Stood, bare: Mapping[str, Array], factor: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """How the animal's middle lies between its feet and its hands, by how many litres each part has and where its middle is."""

    def over(names: Sequence[str]) -> float:
        points = np.concatenate([bare[name] for name in names])
        points = points[points[:, 1] < pose.ground + DIGIT + 12.0]
        return float(0.5 * (points[:, 0].min() + points[:, 0].max()))

    hind, fore = over([f"toe{n}" for n in range(1, 5)] + ["MT"]), over([f"finger{n}" for n in range(1, 4)] + ["Wrist"])

    def middle(weigh: Callable[[str], float]) -> tuple[float, float, float]:
        every = [(litres * weigh(part), at[0]) for part, (litres, at) in parts.items()]
        whole = sum(one for one, _ in every)
        ahead = sum(one * at for one, at in every) / whole
        return ahead, (ahead - hind) / (fore - hind), whole

    def full(n: int) -> list[float]:
        def weigh(part: str) -> float:
            region = PARTS[part][2] if part in PARTS else None
            return factor[region][n] / factor[region][1] if region else 1.0

        _, share, litres = middle(weigh)
        return [litres, share]

    even, told = middle(lambda _: 1.0), middle(lambda part: WEIGHS.get(part, WEIGHS["else"]))
    return {"feet": [hind, fore], "even": list(even[:2]), "told": list(told[:2]), "tonnes": told[2] / 1000.0, "range": {"least": full(0), "most": full(2)}}


def measured(joined: Mapping[str, Any], kept: Mapping[str, Any]) -> dict[str, Any]:
    """What the joined skin holds, what kinds it is of, and how well the outlines stay in it."""
    points, faces = joined["points"].astype(float), joined["faces"]
    triangles = coat.halved(faces)
    litres, centre = soft.held(points, faces)
    kinds = dict(zip([str(name) for name in kept["pieces"]], [str(kind) for kind in kept["kinds"]], strict=True))
    area = 0.5 * np.linalg.norm(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1)
    of = np.array([KINDS.index(kinds[str(name)]) for name in joined["names"]])[joined["of"]]
    # A triangle is of the kind most of its corners are of.
    which = np.sort(of[triangles], axis=1)[:, 1]
    near = cKDTree(np.concatenate([points, points[triangles].mean(axis=1)])).query(kept["bones.points"])[0]
    outside = np.where(coat.lines(points, triangles, 2.0).within(kept["bones.points"]) > 0, -near, near)
    return {
        "skin": {
            "litres": litres / 1000.0, "centre": centre.tolist(), "long": float(np.ptp(points[:, 0])), "high": float(np.ptp(points[:, 1])), "wide": float(np.ptp(points[:, 2])), "hip": float(kept["joints.hip"][1] - points[:, 1].min()),
            "kinds": {kind: float(area[which == n].sum() / area.sum()) for n, kind in enumerate(KINDS)}, "moved": [float(one) for one in joined["moved"]], "let": [float(one) for one in joined["let"]], "corners": len(points),
        },
        "out": [100.0 * float((outside > 0.0).mean()), float(max(outside.max(), 0.0))],
    }  # fmt: skip


# Which part the litres of each piece that is not one of its own are counted to.
ONTO = {"skull": "head", "nose": "head", "cheek": "head", "tail root": TAIL, "neck root": NECK, "elbow": "forearm", "knee": "shank", "ankle": "foot", "wrist": "hand"}


def counted(name: str) -> str:
    """Which part of the body a piece is counted to."""
    bare = name.split(".", 1)[-1].removesuffix(" pad").removesuffix(" corner")
    return "hand" if bare.startswith("finger") else "foot" if bare.startswith("toe") else ONTO.get(bare, bare)


def parts_of(joined: Mapping[str, Any]) -> dict[str, tuple[float, Array]]:
    """The litres of each part of the joined skin and where their middle is, with both sides."""
    out: dict[str, tuple[float, Array]] = {}
    for name, litres, at in zip(joined["names"], joined["litres"], joined["middles"], strict=True):
        have, where = out.get(counted(str(name)), (0.0, np.zeros(3)))
        whole = have + float(litres)
        out[counted(str(name))] = whole, (have * where + float(litres) * at) / max(whole, 1e-9)
    return out


def arguments(argv: Sequence[str] | None, about: str | None = __doc__, pieces: Path = PIECES, skin: Path = SKIN, out: Path = OUT, before: Path = SKIN) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(about or "").split("\n\n")[0])
    parser.add_argument("--outlines", type=Path, required=True, help="Ornithischians.zip of Dempsey and others")
    parser.add_argument("--skull", type=Path, required=True, help="the Smithsonian's scan, as deposited at Zenodo")
    parser.add_argument("--alligator", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--rig", type=Path, required=True, help="the coat.npz tools/bones_droop.py made, for the alligator's tail laid straight")
    parser.add_argument("--volumes", type=Path, required=True, help="scripts.zip of Macaulay and others, which lists how much skin and hulls hold")
    parser.add_argument("--caiman", type=Path, help="Caiman.zip of Macaulay and others, for the trial")
    parser.add_argument("--pieces", type=Path, default=pieces, help="where the parts are written before they are joined")
    parser.add_argument("--skin", type=Path, default=skin, help="the joined skin tools/triceratops_view.py made")
    parser.add_argument("--out", type=Path, default=out)
    parser.add_argument("--before", type=Path, default=before, help="for V2 and V3: the joined skin of the version before, to compare")
    parser.add_argument("--lay", action="store_true", help="pose the outlines, write the parts, and stop")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def read(args: argparse.Namespace) -> tuple[Fossil, Head, dict[str, tuple[Array, Array]]]:
    """The outlines, the head, and the alligator's bones and skin part by part."""
    there = fossil(args.outlines)
    with ThreadPoolExecutor(2) as pool:
        head, base = pool.submit(headed, args.skull, there), pool.submit(own_parts, args.alligator, "Alligator", "base")
        return there, head.result(), {**base.result(), TAIL: tailed(args.rig)}


def parted(there: Fossil, head: Head, base: Mapping[str, tuple[Array, Array]], factor: Mapping[str, Sequence[float]], shaped: Mapping[str, Callable[[Flesh], Flesh]] = NOTHING, feet: Feet = padded) -> dict[str, Any]:
    """Every part of the Triceratops, ready to be joined, with what is told of it."""
    put, said = dressed(there, base, factor, shaped)
    pose = stood(there)
    made, bare = pieces_of(there, put, pose, head, feet)
    under = np.array([0.0, pose.ground, 0.0])
    told = {"flesh": said, "skull": head.lies, "pose": {"lean": pose.lean, "thigh": pose.thigh, "knee": pose.knee, "short": pose.short, "joints": {name: (at - under).tolist() for name, at in pose.joints.items()}}}
    kept: dict[str, Any] = {"pieces": np.array([*made, "skull"]), "kinds": np.array([*(kind for _, _, kind in made.values()), "scan"]), "told": np.array(json.dumps(told)), "skull.field": head.field, "skull.low": head.low, "skull.cell": np.array(CELL)}
    kept |= {f"{name}.{what}": one for name, (corner, faces, _) in made.items() for what, one in (("points", corner), ("faces", faces))}
    for part, one in put.items():
        points, _ = flesh.tube(one.room, flesh.even_(0.0), BLUNT[part])
        points = tailor.moved(points, pose.places[part]) if part in LIMBS else points
        kept |= {f"right.{part}.bare": points, f"left.{part}.bare": points * [1.0, 1.0, -1.0]} if part in LIMBS else {f"{part}.bare": points}
    kept |= {"scan.points": head.bare[0], "scan.faces": head.bare[1]}
    kept |= {"bones.points": np.concatenate([corners(one) for one in bare.values()]), "bones.whose": np.repeat(np.array(list(bare)), [len(corners(one)) for one in bare.values()])}
    return kept | {f"joints.{name}": at for name, at in pose.joints.items()} | {"ground": np.array(pose.ground)}


def lay(args: argparse.Namespace, kept: Mapping[str, Any]) -> None:
    """Write the parts."""
    args.pieces.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.pieces, **kept)
    knee = json.loads(str(kept["told"]))["pose"]["knee"]
    print(f"triceratops: {len(kept['pieces'])} parts · the knee is open {knee:.0f} degrees · wrote {named(args.pieces, ROOT)}")


def loaded(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """The parts as they were laid and the skin as it was joined."""
    for path, how in ((args.pieces, "--lay"), (args.skin, "tools/triceratops_view.py --join")):
        if not path.is_file():
            fail(f"{named(path, ROOT)} is missing. Make it with {how}")
    with np.load(args.pieces, allow_pickle=False) as one, np.load(args.skin, allow_pickle=False) as other:
        kept, skin = ({name: some[name] for name in some.files} for some in (one, other))
    return kept, skin


def found(there: Fossil, kept: Mapping[str, Any], skin: Mapping[str, Any], factor: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """What is measured of the joined animal."""
    parts = parts_of(skin)
    bare = {str(name): kept["bones.points"][kept["bones.whose"] == name] for name in dict.fromkeys(kept["bones.whose"].tolist())}
    return {**json.loads(str(kept["told"])), **measured(skin, kept), "parts": {name: litres for name, (litres, _) in parts.items()}, "balance": balanced(parts, stood(there), bare, factor)}


def written(args: argparse.Namespace, table: Mapping[str, Any], line: str) -> None:
    """Save the table, or with `--verify` fail unless the saved one is the same."""
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    print(line)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    if args.lay:
        lay(args, parted(*read(args), factors(args.volumes)))
        return
    kept, skin = loaded(args)
    if args.caiman is None:
        fail("--caiman is needed")
    there, factor = fossil(args.outlines), factors(args.volumes)
    with ThreadPoolExecutor(2) as pool:
        base, caiman = pool.map(lambda job: own_parts(*job), ((args.alligator, "Alligator", "base"), (args.caiman, "Caiman", "trial")))
    chosen = {
        "arm": [LOW, OUTWARDS, ELBOW], "leans": {**LEANS, "shank": BACK}, "digits": [FINGERS, TOES, *SPREAD], "skin": [HIDE, THIN, DIGIT, PALM], "mouth": SHUT, "hollows": CLOSE,
        "neck and head": "as the outlines stand", "horns": "the bone under an even skin: the horn that covered it would have made it longer", "skull": "its right half on both sides, as the left horn is broken",
    }  # fmt: skip
    result = {**found(there, kept, skin, factor), "trial": tried(base, caiman, factors(args.volumes, ("Alligator", "Caiman"))), "chosen": chosen}
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    line = f"triceratops: {result['skin']['long'] / 100:.1f} m long, {result['skin']['litres']:.0f} litres, {100 * result['balance']['told'][1]:.0f}% of its weight on its hands · the caiman is told to hold {result['trial']['all']['holds']:.2f} times what it does"
    written(args, table, line)


if __name__ == "__main__":
    main()
