"""Put a scanned chicken, which its authors cut up and set straight, back together as it lay.

    python tools/bones_mend.py --scan Chicken.zip --fit
    python tools/bones_mend.py --scan Chicken.zip
    python tools/bones_mend.py --scan Chicken.zip --verify

The first writes where every piece lay, from which
`tools/bones_coat_join.py --animal chicken` makes one skin. The second holds
the bones and that skin to each other, and writes the table. The third fails
unless the saved table is what is found.

Macaulay and others (2023) weighed the parts of 50 animals. For that they cut
each scanned skin at its joints and turned the pieces, and the bones in them,
into one pose that is the same for all: the neck straight ahead, the arms
straight out and the legs straight down. No bird stands so, and the pieces do
not meet. `tools/bones/mend.py` tells how each lay in three steps: by the scan's own
voxels, which its corners still lie on, by the faces of the cuts, and by the
corners along a cut, which both pieces kept and which fall on each other at
one place only.

The authors gave the limbs of the right side only. The left ones are those in
a mirror, at the hips by the bones of the hips and at the shoulders by those
of the shoulders.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import coat, mend, osim, skin
from bones.mend import Face, Grid, Whole
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v42"
OUT = ROOT / "docs" / "bones" / "v42" / "mend.json"
FITTED = ROOT / "build" / "bones" / "v42" / "fit.npz"
JOINED = ROOT / "build" / "bones" / "v42" / "chicken.npz"
FILM = ROOT / "build" / "bones" / "v42" / "mend.npz"
AGREES, WRITTEN = 1e-2, 4
SOURCES: dict[str, Any] = {
    "scan": {"doi": "10.1038/s41467-023-37317-y", "file": "Chicken.zip", "sha256": "7dcfdb51a6688463a7e2cba1319639b253dee5b3fdf4040373580905e3c48a1a"},
    "cuts": {"doi": "10.1145/1141911.1141925"},
}
# The scan's voxels in millimetres: along a slice, along it the other way, and from slice to slice. The torso's corners beat the strongest at these, tried by steps of a ten-thousandth.
VOXEL = (0.904, 0.904, 0.3)

# Which piece each piece was cut from, from the trunk outwards. Nothing was turned that is not named here.
TRUNK = "Torso"
FOOT = "RTarsometatarsus"
CUTS = (
    ("Neck4", TRUNK), ("Neck3", "Neck4"), ("Neck2", "Neck3"), ("Neck1", "Neck2"), ("Skull", "Neck1"), ("Tail", TRUNK), ("RHumerus", TRUNK), ("RForearm", "RHumerus"), ("RHand", "RForearm"),
    ("RFemur", TRUNK), ("RTibiotarsus", "RFemur"), (FOOT, "RTibiotarsus"), ("RHDIIb", "RHDIIa"), ("RHDIIIb", "RHDIIIa"), ("RHDIIIc", "RHDIIIb"), ("RHDIVb", "RHDIVa"),
)  # fmt: skip
# The four toes were cut from the foot by one bent face, and from each other, and are found together. The next piece of three of them was cut from them in turn.
TOES = {"RHDIb": None, "RHDIIa": "RHDIIb", "RHDIIIa": "RHDIIIb", "RHDIVa": "RHDIVb"}
PIECES = (TRUNK, *dict.fromkeys(one for one, _ in CUTS), *TOES)
# Which pieces of skin the bones of each file lie in.
BONES = {
    "TorsoTail": (TRUNK,), "Skull": ("Skull",), "Neck": ("Neck1", "Neck2", "Neck3", "Neck4"), "Humerus": ("RHumerus",), "Forearm": ("RForearm",), "Manus": ("RHand",),
    "Femur": ("RFemur",), "Shank": ("RTibiotarsus",), "MTs": (FOOT,), "Pes": (FOOT, *TOES, "RHDIIb", "RHDIIIb", "RHDIIIc", "RHDIVb"),
}  # fmt: skip
FORE = ("RHumerus", "RForearm", "RHand")
MIDDLE = ("Skull", "Neck1", "Neck2", "Neck3", "Neck4", TRUNK, "Tail")
# A face of a cut is at least so large, in square millimetres, and two that were one are as large as each other to so much, and face each other to so many degrees.
LEAST, SIZED, FACING = 14.0, 0.2, 15.0
# How far a piece may be moved to fall in step, in millimetres, no more than to the next place its grid has, and how far from there the one place is looked for at which the corners along the cut fall on each other.
REACH, FURTHER = 0.8, 2.5
# How far from where a joint was put the bones are asked whether another place would match more of their corners. Further off, one is pushed into the other, and corners match by chance.
ASKED = 1.3
# How far from every corner of another bone a corner inside it is before it counts.
SUNK = 0.4
# The toes' own faces are smaller. A face within so many degrees of one of the scan's three ways is not a cut, but skin that runs along the voxels.
SMALL, ALONG = 20.0, 5.0
# From how many starts the toes are found, two answers that differ by less than how much are one, and from how many a toe is tried at another turn.
STARTS, SAME, AGAIN = 60, 0.6, 12
# A lump of bone with fewer corners than this is too small for its grid to be read. It is on the grid of a piece of skin if its waves agree with that so well.
READ, AGREED = 600, 0.9
# How far from a joint, along the body, the bones are that its mirror is read from.
BESIDE, SOME = 25.0, 40_000
WORKERS = 8

ABOUT = {
    "units": "millimetres, square millimetres, millilitres and degrees",
    "grids": "how strongly the waves of the scan's voxels beat over each piece's corners, [the weakest, the strongest] of seven: one if all keep time, and by chance about one over the root of how many there are",
    "carried": "read: how many lumps of bone are large enough to be asked for a grid, and small: the share of the bones' corners in those that are not. turned: how far the grid of one is turned from that of the skin it lies in, the furthest; agree: how well the waves of the two agree, the least; alone: the lumps that are on another grid, so were moved by themselves, [file, the skin it lies in, corners, how far turned], and are in neither number",
    "cuts": "each piece on the one it was cut from. faces: how large the two are; off: how far their places are from each other, [the middle one, nine in ten]; next: the same nine in ten for the best other turn the grid allows, before it was moved; matched: how many corners along the cut fall on each other's, where the piece was put and at the best other place within two and a half millimetres; moved: how far that is from where the faces alone put it; agree: how well the waves of the two grids agree; alone: how far the turn told by the edges alone, asking no grid, is from the grid's; edge: how far off the edges are at that turn, and at the best that is more than 15 degrees from it; turned: how far it was turned by the authors",
    "turned": "how far each piece was turned from how it lay against the trunk, which stays where it is",
    "blind": "how far the tail is put from where it is published, at its furthest corner. The authors did not move it: its bones and the trunk's are one lump. Nothing here was told so",
    "toes": "the four toes that one bent face cut from the foot. off: how far each one's faces are from the foot's and each other's, [the middle one, nine in ten], before the corners were matched; matched, moved, agree and turned: as above; all: the root of the mean square of all of them, for the best place, for the next best that is another one, and with each toe at the best other turn its grid allows; found: from how many of the starts the best was found; left: how far the foot's own face is from the nearest toe, [the middle one, nine in ten]",
    "bones": "for each cut with bones on both sides, which nothing was fitted to. matched: how many of their corners fall on each other's, where the piece was put and at the best other place within so far; sunk: how many corners of the one are inside the other by more than 0.4 mm at those two places; gap: how far apart they are at the nearest, [as published, put back]",
    "enter": "how many corners of one piece of skin are inside another that it shares no cut with, [as published, put back], for every two that do",
    "mirror": "off: how far the trunk's bones beside the hips and beside the shoulders are from their own mirror image, by the middle one of the nearest eight in ten; leans: how far the one mirror is turned from the other; cut: how far the faces of the left thigh and upper arm, which are the right ones' in the mirror, are from the faces the authors cut on the left of the trunk, which nothing was fitted to, [the middle one, nine in ten]",
    "skin": "how: the grid the skin was joined on, how far it was let out to close a cut, and the gap left between parts that only lean on each other; pieces: what the pieces hold together, both sides; whole: what the one skin holds; out: the share of the bones' corners outside the one skin, and by each file of bones; parted: which parts that gap was left between; specks: loose bits left out",
    "supposed": "that the authors moved each piece and its bones as one lump; that the left limbs are the right ones in a mirror",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones mend: {message}")


@dataclass(frozen=True)
class Piece:
    """A closed piece of skin or a file of bones, as published."""

    points: Array
    faces: Whole


@dataclass(frozen=True)
class Scan:
    skins: dict[str, Piece]
    bones: dict[str, Piece]
    # Which lump each corner of a file of bones is in, and which piece of skin each lump lies in.
    lumps: dict[str, Whole]
    inside: dict[str, list[str]]


def lumped(piece: Piece) -> Whole:
    edges = np.concatenate([piece.faces[:, :2], piece.faces[:, 1:]])
    label = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(piece.points),) * 2), directed=False)[1]
    return np.asarray(label, dtype=np.int64)


def read_grids(scan: Scan) -> dict[str, Grid]:
    """The grid of every piece of skin."""
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(PIECES, pool.map(lambda name: mend.read_grid(scan.skins[name].points, VOXEL), PIECES), strict=True))


def carried(scan: Scan, grids: Mapping[str, Grid]) -> dict[str, Any]:
    """Whether each lump of bone that is large enough was moved with the skin it lies in: it is then on the skin's own grid.

    One that is not was moved by itself. Where it lay is not known, and it is left in the skin it was put in.
    """
    inside = scan.inside
    asked = [(file, lump) for file in BONES for lump in range(len(inside[file])) if int((scan.lumps[file] == lump).sum()) >= READ]

    def told(which: tuple[str, int]) -> tuple[float, float]:
        file, lump = which
        points, name = scan.bones[file].points[scan.lumps[file] == lump], inside[file][lump]
        turned = min(mend.angle(turn) for turn in mend.laid(mend.read_grid(points, VOXEL), grids[name]))
        return turned, mend.keeps_step(points, scan.skins[name].points, grids[name], VOXEL)

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(told, asked))
    good = [one for one in answers if one[1] >= AGREED]
    alone = [[file, inside[file][lump], int((scan.lumps[file] == lump).sum()), turned] for (file, lump), (turned, agree) in zip(asked, answers, strict=True) if agree < AGREED]
    corners = {file: np.bincount(scan.lumps[file]) for file in BONES}
    small = sum(int(size[size < READ].sum()) for size in corners.values()) / sum(int(size.sum()) for size in corners.values())
    return {"read": len(asked), "small": small, "turned": max(one[0] for one in good), "agree": min(one[1] for one in good), "alone": alone}


def opened(path: Path) -> Scan:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES["scan"]["sha256"]:
        fail(f"{path.name} is not the scan this study read")
    with zipfile.ZipFile(path) as archive:

        def read(name: str) -> Piece:
            mesh = osim.read_mesh(archive.read(f"Chicken/{name}.obj").decode("utf-8", "replace"))
            faces = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
            first, faces = skin.welded(mesh.points, faces, 1e-4)
            return Piece(mesh.points[first], faces)

        skins = {name: read(f"BodyVolumes/{name}_Skin") for name in PIECES}
        bones = {name: read(f"Bones/{name}") for name in BONES}
    return sorted_out(skins, bones)


def sorted_out(skins: dict[str, Piece], bones: dict[str, Piece]) -> Scan:
    """Tell which piece of skin each lump of bone lies in."""
    lumps, inside = {}, {}
    for name, piece in bones.items():
        lumps[name] = lumped(piece)
        size = np.bincount(lumps[name])
        held = np.array([np.bincount(lumps[name], coat.lines(skins[one].points, skins[one].faces, 0.4).within(piece.points) > 0) / size for one in BONES[name]])
        inside[name] = [BONES[name][one] for one in held.argmax(axis=0)]
    return Scan(skins, bones, lumps, inside)


@dataclass(frozen=True)
class Cut:
    """How a piece was laid on the one it was cut from, the middle of the face it was cut by as published, and what tells that it lay so."""

    turn: Array
    move: Array
    pivot: Array
    said: dict[str, Any]


def struck(one: Piece, some: Sequence[Face], turn: Array, move: Array, other: Piece, there: Sequence[Face], grid: Grid) -> tuple[Array, dict[str, Any]]:
    """The move at which most corners along a cut fall on each other, from one at which the grids are in step, and what tells so."""
    step, agree = mend.in_step(one.points @ turn.T + move, other.points, grid, VOXEL, REACH)
    moves = mend.steps(VOXEL, FURTHER) @ grid.turn.T
    count = mend.matched(mend.beside(one.points, one.faces, some) @ turn.T + move + step, mend.beside(other.points, other.faces, there), moves)
    best = int(count.argmax())
    others = np.delete(count, best)
    return move + step + moves[best], {"matched": [int(count[best]), int(others.max())], "moved": float(np.linalg.norm(step + moves[best])), "agree": agree}


def at_cut(one: Piece, one_grid: Grid, other: Piece, other_grid: Grid) -> Cut:
    """Lay a piece on another by the two faces of the cut between them, turned as the grids allow."""
    many = [[face for face in mend.cut_faces(piece.points, piece.faces, LEAST)] for piece in (one, other)]
    tried: list[tuple[float, float, Array, Array, Face, Face]] = []
    for first, second in itertools.product(*many):
        if abs(np.log(first.area / second.area)) > SIZED:
            continue
        here, there = mend.corners(one.points, one.faces, first), mend.corners(other.points, other.faces, second)
        for turn in mend.laid(one_grid, other_grid):
            if (turn @ first.way) @ second.way > -np.cos(np.radians(FACING)):
                continue
            move, far = mend.moved_on(here, there, turn, there.mean(axis=0) - turn @ here.mean(axis=0))
            tried.append((float(np.quantile(far, 0.9)), float(np.median(far)), turn, move, first, second))
    if not tried:
        raise ValueError("no two faces are of one cut")
    tried.sort(key=lambda found: found[0])
    _, _, turn, move, first, second = tried[0]
    move, told = struck(one, [first], turn, move, other, [second], other_grid)
    here, there = mend.corners(one.points, one.faces, first) @ turn.T + move, mend.corners(other.points, other.faces, second)
    far = np.r_[cKDTree(there).query(here)[0], cKDTree(here).query(there)[0]]
    alone, edge, next_edge = mend.by_rim(mend.rim(one.points, one.faces, first), first.way, mend.rim(other.points, other.faces, second), second.way)
    said = {
        "faces": [first.area, second.area], "off": [float(np.median(far)), float(np.quantile(far, 0.9))], "next": next((found[0] for found in tried if mend.angle(found[2] @ turn.T) > 15.0), None),
        **told, "alone": mend.angle(alone @ turn.T), "edge": [edge, next_edge], "turned": mend.angle(turn),
    }  # fmt: skip
    return Cut(turn, move, first.middle, said)


def cut_faces(piece: Piece, grid: Grid) -> list[Face]:
    """The faces of a small piece that are cuts, and not skin that runs along the voxels."""
    return [face for face in mend.cut_faces(piece.points, piece.faces, SMALL, 8) if np.degrees(np.arccos(min(1.0, float(np.abs(face.way @ grid.turn).max())))) > ALONG]


def at_foot(scan: Scan, grids: Mapping[str, Grid], cuts: Mapping[str, Cut]) -> tuple[dict[str, Cut], dict[str, Any]]:
    """Lay the four toes on the foot, all at once: one bent face cut them from it."""
    foot, grid = scan.skins[FOOT], grids[FOOT]
    # The largest of the foot's faces that no other piece was laid on is the toes', and the one beside it.
    ankle = -(cuts[FOOT].turn.T @ np.array([0.0, -1.0, 0.0]))
    ends = [face for face in cut_faces(foot, grid) if np.degrees(np.arccos(np.clip(face.way @ ankle, -1.0, 1.0))) > 40.0]
    ends = [face for face in ends if face.middle[1] < foot.points[:, 1].mean()]
    on = mend.dotted(foot.points, foot.faces, ends)
    dots, turns, ways = {}, {}, {}
    for name, after in TOES.items():
        piece = scan.skins[name]
        faces = cut_faces(piece, grids[name])
        if after is not None:
            # The face that the toe's next piece was laid on is not one of these.
            next_ = scan.skins[after].points @ cuts[after].turn.T + cuts[after].move
            faces = [face for face in faces if np.median(cKDTree(next_).query(mend.corners(piece.points, piece.faces, face))[0]) > 1.0]
        ways[name] = faces
        dots[name] = mend.dotted(piece.points, piece.faces, faces)
        turns[name] = mend.laid(grids[name], grid)
    still = np.zeros(3)
    # The authors turned the toes least of all the ways the grid allows: every other is tried too, below.
    first = {name: min(some, key=mend.angle) for name, some in turns.items()}

    def tried(seed: int) -> mend.Together:
        dealt = np.random.default_rng(seed)
        pieces = {name: dots[name].moved(first[name], still) for name in TOES}
        start = {name: on.at[dealt.integers(len(on.at))] - one.at.mean(axis=0) for name, one in pieces.items()}
        return mend.together(on, pieces, start, list(TOES))

    with ThreadPoolExecutor(WORKERS) as pool:
        found = sorted(pool.map(tried, range(STARTS)), key=lambda one: one.off)
    best = found[0]

    def apart(one: mend.Together) -> float:
        return max(float(np.linalg.norm(one.moves[name] - best.moves[name])) for name in TOES)

    def otherwise(name: str) -> float:
        """The least they are off with one toe at another of its turns, and the others where they were found."""
        out = []
        for turn in turns[name]:
            if mend.angle(turn @ first[name].T) < 15.0:
                continue
            pieces = {key: dots[key].moved(turn if key == name else first[key], still) for key in TOES}
            for seed in range(AGAIN):
                start = dict(best.moves) | {name: on.at[np.random.default_rng(seed).integers(len(on.at))] - pieces[name].at.mean(axis=0)}
                out.append(mend.together(on, pieces, start, [name]).off)
        return min(out)

    with ThreadPoolExecutor(WORKERS) as pool:
        others = dict(zip(TOES, pool.map(otherwise, TOES), strict=True))
    laid, said = {}, {}
    for name in TOES:
        turn = first[name]
        move, told = struck(scan.skins[name], ways[name], turn, best.moves[name], foot, ends, grid)
        said[name] = {"off": [float(np.median(best.far[name])), float(np.quantile(best.far[name], 0.9))], **told, "turned": mend.angle(turn)}
        laid[name] = Cut(turn, move, dots[name].at.mean(axis=0), said[name])
    told_all = {
        "off": best.off, "next": next((one.off for one in found if apart(one) > SAME), None), **others, "found": sum(apart(one) <= SAME for one in found), "starts": STARTS,
        "left": [float(np.median(best.left)), float(np.quantile(best.left, 0.9))],
    }  # fmt: skip
    return laid, {**said, "all": told_all}


# The whole.


def matrix(turn: Array, move: Array) -> Array:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = turn, move
    return out


def moved(points: Array, by: Array) -> Array:
    out: Array = points @ by[:3, :3].T + by[:3, 3]
    return out


def chained(cuts: Mapping[str, Cut]) -> dict[str, Array]:
    """Where every piece lay, against the trunk, which stays where it is."""
    onto = dict(CUTS) | dict.fromkeys(TOES, FOOT)
    at = {TRUNK: np.eye(4)}

    def place(name: str) -> Array:
        if name not in at:
            at[name] = place(onto[name]) @ matrix(cuts[name].turn, cuts[name].move)
        return at[name]

    return {name: place(name) for name in PIECES}


def put(scan: Scan, file: str, at: Mapping[str, Array]) -> Array:
    """A file of bones with each lump moved as the skin it was moved with."""
    out, lumps = scan.bones[file].points.copy(), scan.lumps[file]
    for lump, name in enumerate(scan.inside[file]):
        out[lumps == lump] = moved(out[lumps == lump], at[name])
    return out


def beside(scan: Scan, cut: Cut) -> tuple[Array, float]:
    """The mirror in which the trunk's own bones beside a joint are the most alike, and how far off they are in it."""
    bones = scan.bones["TorsoTail"].points
    near = bones[np.abs(bones[:, 2] - (cut.turn @ cut.pivot + cut.move)[2]) < BESIDE]
    turn, move, off = mend.mirrored(near[:: max(1, len(near) // SOME)], float(near[:, 0].min() + near[:, 0].max()) / 2.0)
    return matrix(turn, move), off


def fitted(scan: Scan, grids: Mapping[str, Grid]) -> tuple[dict[str, Cut], dict[str, Any]]:
    """Lay every piece on the one it was cut from."""
    with ThreadPoolExecutor(WORKERS) as pool:
        cuts = dict(zip((one for one, _ in CUTS), pool.map(lambda pair: at_cut(scan.skins[pair[0]], grids[pair[0]], scan.skins[pair[1]], grids[pair[1]]), CUTS), strict=True))
    toes, said = at_foot(scan, grids, cuts)
    return cuts | toes, said


def on_the_left(scan: Scan, cut: Cut, piece: str, mirror: Array) -> list[float]:
    """How far the face of a limb seen in the mirror is from the nearest face the authors cut on the trunk, [the middle one, nine in ten]."""
    own = scan.skins[piece]
    face = min(mend.cut_faces(own.points, own.faces, LEAST), key=lambda one: float(np.linalg.norm(one.middle - cut.pivot)))
    seen = moved(moved(mend.corners(own.points, own.faces, face), matrix(cut.turn, cut.move)), mirror)
    trunk = scan.skins[TRUNK]
    tried = [cKDTree(mend.corners(trunk.points, trunk.faces, one)).query(seen)[0] for one in mend.cut_faces(trunk.points, trunk.faces, face.area / 2.0, 8)]
    best = min(tried, key=lambda far: float(np.median(far)))
    return [float(np.median(best)), float(np.quantile(best, 0.9))]


def bones_of(scan: Scan, piece: str, at: Mapping[str, Array] | None = None) -> Array:
    """The corners of the bones in a piece of skin, as published or where they lay."""
    some = [np.zeros((0, 3))]
    for file, inside in BONES.items():
        if piece in inside:
            points = scan.bones[file].points if at is None else put(scan, file, at)
            some.append(points[np.isin(scan.lumps[file], [lump for lump, name in enumerate(scan.inside[file]) if name == piece])])
    return np.concatenate(some)


def faces_of(scan: Scan, piece: str) -> Whole:
    """The faces of the bones in a piece of skin, by the order of `bones_of`."""
    some, count = [np.zeros((0, 3), dtype=np.int64)], 0
    for file, inside in BONES.items():
        if piece in inside:
            good = np.isin(scan.lumps[file], [lump for lump, name in enumerate(scan.inside[file]) if name == piece])
            some.append((np.cumsum(good) - 1)[scan.bones[file].faces[good[scan.bones[file].faces[:, 0]]]] + count)
            count += int(good.sum())
    return np.concatenate(some)


def sunk(one: Piece, move: Array, other: Piece) -> int:
    """How many corners of some bones, moved, are inside others and further than `SUNK` from every corner of those."""
    points = one.points + move
    points = points[((points > other.points.min(axis=0)) & (points < other.points.max(axis=0))).all(axis=1)]
    if not len(points):
        return 0
    points = points[cKDTree(other.points).query(points)[0] > SUNK]
    return int((coat.lines(other.points, other.faces, 0.25).within(points) > 0).sum())


def by_bones(scan: Scan, at: Mapping[str, Array], grid: Grid) -> dict[str, dict[str, Any]]:
    """Whether the bones on the two sides of each cut would have it where the skin has. They are asked only."""
    moves = mend.steps(VOXEL, ASKED) @ grid.turn.T

    def told(pair: tuple[str, str]) -> dict[str, Any] | None:
        first, second = (bones_of(scan, name) for name in pair)
        if not len(first) or not len(second):
            return None
        back = [moved(points, at[name]) for points, name in zip((first, second), pair, strict=True)]
        count = mend.matched(back[0], back[1], moves)
        solid = [Piece(points, faces_of(scan, name)) for points, name in zip(back, pair, strict=True)]
        inside = [sunk(solid[0], move, solid[1]) + sunk(solid[1], -move, solid[0]) for move in (moves[0], moves[1 + int(count[1:].argmax())])]
        return {"matched": [int(count[0]), int(count[1:].max())], "sunk": inside, "gap": [float(cKDTree(other).query(one)[0].min()) for one, other in ((first, second), back)]}

    pairs = [*CUTS, *((toe, FOOT) for toe in TOES)]
    with ThreadPoolExecutor(WORKERS) as pool:
        return {f"{one} on {other}": found for (one, other), found in zip(pairs, pool.map(told, pairs), strict=True) if found is not None}


def entering(scan: Scan, at: Mapping[str, Array]) -> dict[str, list[int]]:
    """How many corners of one piece are inside another that it shares no cut with, as published and put back."""
    cut = {frozenset(pair) for pair in CUTS} | {frozenset(pair) for pair in itertools.combinations((*TOES, FOOT), 2)}

    def count(one: Piece, by: Array, other: Piece, there: Array) -> int:
        points, solid = moved(one.points, by), moved(other.points, there)
        near = ((points > solid.min(axis=0)) & (points < solid.max(axis=0))).all(axis=1)
        return int((coat.lines(solid, other.faces, 0.25).within(points[near]) > 0).sum()) if near.any() else 0

    def told(pair: tuple[str, str]) -> list[int]:
        one, other = (scan.skins[name] for name in pair)
        return [count(one, a, other, b) + count(other, b, one, a) for a, b in ((np.eye(4), np.eye(4)), (at[pair[0]], at[pair[1]]))]

    pairs = [pair for pair in itertools.combinations(PIECES, 2) if frozenset(pair) not in cut]
    with ThreadPoolExecutor(WORKERS) as pool:
        return {" and ".join(pair): found for pair, found in zip(pairs, pool.map(told, pairs), strict=True) if any(found)}


def held(scan: Scan, at: Mapping[str, Array], mirrors: Mapping[str, Array], whole: tuple[Array, Whole]) -> dict[str, float]:
    """The share of the bones' corners that are outside the one skin, over both sides, and by each file of bones."""
    solid = coat.lines(*whole, 0.7)
    out: dict[str, Array] = {}
    for file, inside in BONES.items():
        points = put(scan, file, at)[::5]
        sides = [points] if inside[0] in MIDDLE else [points, moved(points, mirrors["fore" if inside[0] in FORE else "hind"])]
        out[file] = np.concatenate([solid.within(one) == 0 for one in sides])
    return {"all": float(np.concatenate(list(out.values())).mean()), **{file: float(one.mean()) for file, one in out.items()}}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, required=True, help="Chicken.zip of Macaulay and others (2023)")
    parser.add_argument("--fit", action="store_true", help="write where every piece lay, and stop")
    parser.add_argument("--fitted", type=Path, default=FITTED, help="where every piece lay")
    parser.add_argument("--joined", type=Path, default=JOINED, help="what tools/bones_coat_join.py --animal chicken wrote from it")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="what the pictures are drawn from")
    parser.add_argument("--verify", action="store_true", help="fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    scan = opened(args.scan)
    grids = read_grids(scan)
    cuts, toes = fitted(scan, grids)
    at = chained(cuts)
    shoulders, hips = beside(scan, cuts[FORE[0]]), beside(scan, cuts["RFemur"])
    mirrors = {"fore": shoulders[0], "hind": hips[0]}
    if args.fit:
        args.fitted.parent.mkdir(parents=True, exist_ok=True)
        lay: dict[str, Any] = {**mirrors, **{f"at.{name}": one for name, one in at.items()}}
        np.savez_compressed(args.fitted, **lay)
        print(f"bones mend: {len(at)} pieces were laid back; the worst of the cuts is off by {max(one.said['off'][0] for one in cuts.values()):.2f} mm by the middle place · wrote {named(args.fitted, ROOT)}")
        return
    if not args.joined.exists():
        fail(f"{named(args.joined, ROOT)} is needed: run tools/bones_coat_join.py --animal chicken")
    with np.load(args.joined) as told:
        made = {name: told[name] for name in ("points", "faces", "sizes", "names", "parted", "specks", "how", "cell")}
    whole = made["points"], coat.halved(made["faces"])
    # The one skin was made from where these pieces lay, to a hundredth of a millimetre.
    with np.load(args.fitted) as told:
        if max(float(np.abs(told[f"at.{name}"] - one).max()) for name, one in at.items()) > 1e-2:
            fail(f"{named(args.fitted, ROOT)} is not where the pieces are found to have lain: run --fit and join the skin again")
    turned = {name: mend.angle(one[:3, :3]) for name, one in at.items()}
    tail = scan.skins["Tail"].points
    blind = float(np.linalg.norm(moved(tail, at["Tail"]) - tail, axis=1).max())
    size = coat.volume(*whole) / 1000.0
    result = {
        "voxel": list(VOXEL), "grids": {name: [float(one.beats.min()), float(one.beats.max())] for name, one in grids.items()}, "carried": carried(scan, grids),
        "cuts": {f"{one} on {other}": cuts[one].said for one, other in CUTS}, "toes": toes, "turned": turned, "blind": blind, "bones": by_bones(scan, at, grids[TRUNK]), "enter": entering(scan, at),
        "mirror": {
            "hips": {"off": hips[1], "cut": on_the_left(scan, cuts["RFemur"], "RFemur", mirrors["hind"])},
            "shoulders": {"off": shoulders[1], "cut": on_the_left(scan, cuts[FORE[0]], FORE[0], mirrors["fore"])},
            "leans": mend.angle(mirrors["fore"][:3, :3] @ mirrors["hind"][:3, :3].T),
        },
        "skin": {
            "pieces": float(made["sizes"].sum()) / 1000.0, "whole": size, "faces": len(made["faces"]), "specks": int(made["specks"]), "how": [float(made["cell"]), *(float(one) for one in made["how"])],
            "parted": [str(one) for one in made["parted"]], "out": held(scan, at, mirrors, whole),
        },
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    off = max(one.said["off"][0] for one in cuts.values())
    line = f"bones mend: {len(at)} pieces lie as they did in the scan, with no cut more than {off:.2f} mm off by its middle place, and one skin round them holds {size:.0f} ml"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    kept: dict[str, Any] = {"points": made["points"], "faces": made["faces"], "fore": mirrors["fore"], "hind": mirrors["hind"], "pieces": np.array(list(at)), "onto": np.array([(dict(CUTS) | dict.fromkeys(TOES, FOOT)).get(name, "") for name in at])}
    kept["at"] = np.array(list(at.values()))
    kept["pivot"] = np.array([cuts[name].pivot if name in cuts else np.zeros(3) for name in at])
    kept |= {f"skin.{name}.{part}": one for name, piece in scan.skins.items() for part, one in (("points", piece.points), ("faces", piece.faces))}
    for file, piece in scan.bones.items():
        kept |= {f"bone.{file}.points": piece.points, f"bone.{file}.faces": piece.faces, f"bone.{file}.piece": np.array([list(at).index(name) for name in scan.inside[file]])[scan.lumps[file]]}
    np.savez_compressed(args.film, **{name: one.astype(np.float32) if one.dtype == np.float64 and name not in ("at", "fore", "hind") else one for name, one in kept.items()})
    print(line)


if __name__ == "__main__":
    main()
