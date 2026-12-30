"""Join a scanned alligator's skin, which its authors cut into thirteen closed pieces, into one closed skin.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_coat_join.py -- --scan Alligator.zip

Macaulay and others (2023) cut the skin of their scan at its joints, to
weigh each part of the body, and gave the limbs of the right side only. Here
each piece, and each limb's in a mirror, is told by how far every point of a
grid is from it, less than nothing inside. The least of those is the whole
body. OpenVDB, which comes with Blender, does that work.

A cut is closed by letting the body out a little and taking it in again.
Where two parts only lean on each other, a gap is left between them, or the
skin would grow across. In the scan the tail bends to the left, and the left
foot, which is the right one in a mirror, leans on it.

`--self-test` joins made-up boxes, with no scan.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import openvdb
from bones import osim, skin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "bones" / "v39" / "joined.npz"
SHA256 = "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"
PIECES = "Alligator/BodyVolumes/{}_Skin_C.obj"
MIDDLE = ("Skull", "Neck", "Torso", "Tail")
LIMBS = ("RHumerus", "RForearm", "RPalm", "RFDI-IV", "RFDV", "RFemur", "RTibFib", "RSole", "RToes")
# The parts the authors' cuts lie between.
JOINED = (
    ("Skull", "Neck"), ("Neck", "Torso"), ("Torso", "Tail"), ("Torso", "RHumerus"), ("RHumerus", "RForearm"), ("RForearm", "RPalm"), ("RForearm", "RFDV"), ("RPalm", "RFDI-IV"), ("RPalm", "RFDV"),
    ("RFDI-IV", "RFDV"), ("Torso", "RFemur"), ("Tail", "RFemur"), ("RFemur", "RTibFib"), ("RTibFib", "RSole"), ("RSole", "RToes"),
)  # fmt: skip
# In millimetres: the grid, how far the body is let out to close a cut, and the gap left between two parts that only lean on each other. A distance is known this many steps from the skin.
CELL, CLOSED, GAP, KNOWN = 1.5, 0.75, 3.0, 6
# A loose piece of skin with less room in it than this, in cubic millimetres, is a speck and is left out.
SPECK = 10.0
AROUND = 12.0

Array = Any


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--self-test", action="store_true", help="join made-up boxes, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def opened(path: Path) -> dict[str, tuple[Array, Array]]:
    """Every piece's corners and triangles, with the right limbs' again in a mirror as the left ones'."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"bones coat join: {path.name} is not the scan this study read")
    out: dict[str, tuple[Array, Array]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in (*MIDDLE, *LIMBS):
            mesh = osim.read_mesh(archive.read(PIECES.format(name)).decode("utf-8", "replace"))
            faces = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
            # Corners the file tells twice are one.
            first, faces = skin.welded(mesh.points, faces, 1e-4)
            points = mesh.points[first]
            if name in MIDDLE:
                out[name] = points, faces
            else:
                out[f"right.{name}"] = points, faces
                out[f"left.{name}"] = points * [-1.0, 1.0, 1.0], faces[:, ::-1]
    return out


def meeting(names: Sequence[str], joined: Sequence[tuple[str, str]]) -> Array:
    """Which parts are joined to which, each to itself. A limb's part is joined only to its own side's."""
    pairs = {frozenset(one) for one in joined}

    def meet(one: str, other: str) -> bool:
        (side, a), (across, b) = ((name.split(".", 1) if "." in name else ("", name)) for name in (one, other))
        return one == other or (frozenset((a, b)) in pairs and not (side and across and side != across))

    return np.array([[meet(one, other) for other in names] for one in names])


def joined(pieces: Mapping[str, tuple[Array, Array]], pairs: Sequence[tuple[str, str]], cell: float = CELL, closed: float = CLOSED, gap: float = GAP) -> dict[str, Any]:
    """One closed skin of all the pieces, in four-cornered faces that face outwards, and the grid it came from."""
    names = list(pieces)
    low = np.min([points.min(axis=0) for points, _ in pieces.values()], axis=0) - AROUND
    shape = np.ceil((np.max([points.max(axis=0) for points, _ in pieces.values()], axis=0) + AROUND - low) / cell).astype(int) + 1
    place = openvdb.createLinearTransform([[cell, 0, 0, 0], [0, cell, 0, 0], [0, 0, cell, 0], [*low.tolist(), 1]])

    def told(points: Array, faces: Array) -> Array:
        """How far each point of the grid is from a closed surface."""
        grid = openvdb.FloatGrid.createLevelSetFromPolygons(points.astype(np.float32), triangles=faces.astype(np.uint32), transform=place, halfWidth=float(KNOWN))
        out = np.zeros(shape, dtype=np.float32)
        grid.copyToArray(out)
        return out

    def surface(field: Array, at: float) -> tuple[Array, Array]:
        grid = openvdb.FloatGrid(KNOWN * cell)
        grid.copyFromArray(field.astype(np.float32), tolerance=1e-6)
        grid.transform, grid.gridClass = place, openvdb.GridClass.LEVEL_SET
        points, faces = grid.convertToQuads(isovalue=at)
        return points.astype(np.float64), faces.astype(np.int64)

    fields = np.array([told(*one) for one in pieces.values()])
    whole, part = fields.min(axis=0), fields.argmin(axis=0)
    part[whole >= KNOWN * cell * 0.999] = -1
    points, faces = surface(whole, closed)
    if turned(points, faces):
        faces = faces[:, ::-1]
    out = np.minimum(told(points, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])) + closed, whole)
    meets = meeting(names, pairs)
    parted = {}
    for one in range(len(names)):
        for other in range(one + 1, len(names)):
            if meets[one, other]:
                continue
            lean = np.maximum(fields[one], fields[other])
            if (lean < gap).any() and (np.minimum(fields[one], fields[other])[lean < gap] < 0).any():
                parted[f"{names[one]} {names[other]}"] = float(np.maximum(lean.min(), 0.0))
                out = np.maximum(out, gap - lean)
    points, faces = surface(out, 0.0)
    if turned(points, faces):
        faces = faces[:, ::-1]
    points, faces, specks = swept(points, faces)
    return {
        "specks": np.array(specks), "points": points, "faces": faces, "field": out.astype(np.float32), "part": part.astype(np.int64), "joined": meets, "names": np.array(names), "low": low, "cell": np.array(cell),
        "parted": np.array(sorted(parted)), "sizes": np.array([float((one < 0).sum()) * cell**3 for one in fields]), "how": np.array([closed, gap]),
    }  # fmt: skip


def swept(points: Array, faces: Array, least: float = SPECK) -> tuple[Array, Array, int]:
    """The skin without its specks, and how many there were."""
    label = pieces_of(faces, len(points))
    kept = [one for one in np.unique(label[faces[:, 0]]) if abs(size(points, faces[label[faces[:, 0]] == one])) >= least]
    good = np.isin(label, kept)
    new = np.cumsum(good) - 1
    return points[good], new[faces[good[faces[:, 0]]]], len(np.unique(label[faces[:, 0]])) - len(kept)


def turned(points: Array, faces: Array) -> bool:
    """Whether a closed surface faces inwards."""
    return bool(size(points, faces) < 0.0)


def size(points: Array, faces: Array) -> float:
    a, b, c, d = (points[faces[:, n]] for n in range(4))
    return float((np.einsum("ij,ij->i", a, np.cross(b, c)) + np.einsum("ij,ij->i", a, np.cross(c, d))).sum() / 6.0)


def tested() -> dict[str, float]:
    """Two boxes that share a wall become one, and a third that leans on them stays apart."""
    corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])

    def box(low: Sequence[float], high: Sequence[float]) -> tuple[Array, Array]:
        return np.array(low) + corners * (np.array(high) - np.array(low)), faces

    pieces = {"A": box((0, 0, 0), (40, 30, 30)), "B": box((40, 0, 0), (80, 30, 30)), "right.C": box((40, 31, 0), (60, 60, 30)), "left.C": box((0, 31, 0), (20, 60, 30))}
    made = joined(pieces, (("A", "B"), ("A", "C")))
    faults = []
    if made["parted"].tolist() != ["B right.C"]:
        faults.append(f"the parts held to lean on each other are {made['parted'].tolist()}")
    # Each side of a face is met by another that runs the other way.
    quads = made["faces"]
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    if skin.unmatched(triangles):
        faults.append("the skin is not closed")
    # The two boxes, the box that is joined to them with the slit of a millimetre before it closed, and the box that is not, with a gap before it.
    rooms = size(made["points"], quads) / 1000.0
    if not 72.0 + 2 * 20 * 29 * 30 / 1000.0 - 3.6 < rooms < 72.0 + 2 * 20 * 29 * 30 / 1000.0:
        faults.append(f"the skin holds {rooms:.2f} ml")
    count = loose(quads)
    if count != 2:
        faults.append(f"the skin is in {count} pieces")
    if joined(pieces, (("A", "B"), ("A", "C"), ("B", "C")))["parted"].size or loose(joined(pieces, (("A", "B"), ("A", "C"), ("B", "C")))["faces"]) != 1:
        faults.append("boxes that are all joined were parted")
    inside = joined({name: (points, box_faces[:, ::-1]) for name, (points, box_faces) in pieces.items()}, (("A", "B"), ("A", "C")))
    if size(inside["points"], inside["faces"]) < 0:
        faults.append("a skin faces inwards")
    speck = joined({**pieces, "D": box((100, 10, 10), (102, 12, 12))}, (("A", "B"), ("A", "C")))
    if int(speck["specks"]) != 1 or len(speck["points"]) != len(made["points"]) or int(made["specks"]) != 0:
        faults.append("a speck was not left out")
    if meeting(("right.A", "left.A", "right.B", "C"), (("A", "B"), ("A", "C"))).astype(int).tolist() != [[1, 0, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 0, 1]]:
        faults.append("the wrong parts are joined")
    if faults:
        raise SystemExit(f"bones coat join self-test: {faults[0]}")
    return {"ml": rooms, "faces": float(len(quads))}


def loose(faces: Array) -> int:
    """How many pieces that do not touch a surface is in."""
    return len(np.unique(pieces_of(faces, int(faces.max()) + 1)[faces[:, 0]]))


def pieces_of(faces: Array, count: int) -> Array:
    """The lowest corner of the piece each corner of a surface belongs to."""
    label = np.arange(count)
    while True:
        least = label[faces].min(axis=1)
        new = label.copy()
        for n in range(4):
            np.minimum.at(new, faces[:, n], least)
        new = new[new]
        if (new == label).all():
            return label
        label = new


def main() -> None:
    args = arguments()
    if args.self_test:
        found = tested()
        print(f"bones coat join self-test: four made-up boxes became a skin of {found['ml']:.1f} ml in two pieces, with a gap where one only leans")
        return
    if args.scan is None:
        raise SystemExit("bones coat join: --scan is needed")
    pieces = opened(args.scan)
    made = joined(pieces, JOINED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, sha256=np.array(SHA256), corners=np.concatenate([one for one, _ in pieces.values()]).astype(np.float32), **made)
    quads = made["faces"]
    print(
        f"bones coat join: {len(pieces)} pieces of {made['sizes'].sum() / 1000.0:.0f} ml became one skin of {size(made['points'], quads) / 1000.0:.0f} ml and {len(quads)} faces"
        f" in {loose(quads)} piece, {int(made['specks'])} specks left out, with a gap left between {', '.join(made['parted'].tolist()) or 'none'}"
    )


if __name__ == "__main__":
    main()
