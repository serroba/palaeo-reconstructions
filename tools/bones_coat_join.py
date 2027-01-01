"""Join a scanned animal's skin, which its authors cut into closed pieces, into one closed skin.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_coat_join.py -- --scan Alligator.zip
    ... -- --animal caiman --scan Caiman.zip --mirrors fit.npz --out caiman.npz
    ... -- --animal chicken --scan Chicken.zip --mirrors fit.npz --out chicken.npz
    ... -- --animal chicken-toes-apart --scan Chicken.zip --mirrors fit.npz --out apart.npz

Macaulay and others (2023) cut the skin of their scan at its joints, to
weigh each part of the body, and gave the limbs of one side only: the
alligator's right ones and the caiman's left ones. The alligator's trunk lies
straight, so its other limbs are the same in a mirror through its middle. The
caiman's lies bent, so the mirror at its shoulders and the one at its hips
are read from what `tools/bones_tailor.py` found of its backbone. The
chicken's pieces were turned as well as cut, so where each one lay is read,
with its two mirrors, from what `tools/bones_mend.py` found. Here
each piece, and each limb's in a mirror, is told by how far every point of a
grid is from it, less than nothing inside. The least of those is the whole
body. OpenVDB, which comes with Blender, does that work.

A cut is closed by letting the body out a little and taking it in again.
Where two parts only lean on each other, a gap is left between them, or the
skin would grow across. In the scan the tail lies a little to the left beside
the feet, before it bends to the right, and the left foot, which is the right
one in a mirror, leans on it.

The chicken lay with its toes curled against each other, and the skin made
of it grows from toe to toe. It cannot be walked in: as the toes spread, it
is drawn into threads. `chicken-toes-apart` is the same skin with a gap from
each toe to the next.

The caiman's head is one smooth wrap in the scan, most of it on its own hull,
and not a skin like the rest.

`--self-test` joins made-up boxes, with no scan.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import osim, skin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "bones" / "v39" / "joined.npz"
SHA256 = "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"
MIDDLE = ("Skull", "Neck", "Torso", "Tail")
LIMBS = ("RHumerus", "RForearm", "RPalm", "RFDI-IV", "RFDV", "RFemur", "RTibFib", "RSole", "RToes")
# The parts the authors' cuts lie between.
JOINED = (
    ("Skull", "Neck"), ("Neck", "Torso"), ("Torso", "Tail"), ("Torso", "RHumerus"), ("RHumerus", "RForearm"), ("RForearm", "RPalm"), ("RForearm", "RFDV"), ("RPalm", "RFDI-IV"), ("RPalm", "RFDV"),
    ("RFDI-IV", "RFDV"), ("Torso", "RFemur"), ("Tail", "RFemur"), ("RFemur", "RTibFib"), ("RTibFib", "RSole"), ("RSole", "RToes"),
)  # fmt: skip


@dataclass(frozen=True)
class Scanned:
    """One animal's scan: its archive's sum, where each piece of skin is in it, the pieces of the body's middle and of the limbs, the side the limbs are of, and which parts the cuts lie between.

    `fore` are the limbs seen in the mirror at the shoulders, and the others are seen in the one at the hips. `turned` says that the pieces do not lie as they did in the scan. The next three are in millimetres: the grid, how far the body is let out to close a cut, and the gap left between two parts that only lean on each other. `near` has a gap left also where two such parts do not touch but are nearer than the gap. `across` are limbs of the other side than `side`.
    """

    sha256: str
    files: Mapping[str, str]
    middle: tuple[str, ...]
    limbs: tuple[str, ...]
    side: str
    joined: tuple[tuple[str, str], ...]
    fore: tuple[str, ...] = ("Humerus", "Forearm")
    turned: bool = False
    cell: float = 1.5
    closed: float = 0.75
    gap: float = 3.0
    near: bool = False
    across: tuple[str, ...] = ()

    def side_of(self, limb: str) -> tuple[str, str]:
        """The side a limb's piece is of, and the other, where its mirror goes."""
        own = (self.side == "right") != (limb in self.across)
        return ("right", "left") if own else ("left", "right")


TOES = ("HDI", "HDII", "HDIII", "HDIV")
BIRD, WING, LEG = ("Skull", "Neck1", "Neck2", "Neck3", "Neck4", "Torso", "Tail"), ("RHumerus", "RForearm", "RHand"), ("RFemur", "RTibiotarsus", "RTarsometatarsus")
CLAWS = ("RHDIb", "RHDIIa", "RHDIIb", "RHDIIIa", "RHDIIIb", "RHDIIIc", "RHDIVa", "RHDIVb")
# The tinamou's pieces, by the letter that ends their files' names.
LEFT = ("LFemur", "LTibiotarsus", "LTarsometatarsus", "LHDII", "LHDIII", "LHDIV")
TRUNKED = ("Skull", *(f"Neck{n}" for n in range(1, 8)), "Torso", "Tail")
TINAMOU = {"A": ("Skull",), "C": ("Neck1", "Neck3", "Neck4", "Neck5", "Neck6", "Neck7", *LEFT[1:]), "W": ("Neck2", "Torso", "Tail", "LFemur", *WING)}
ANIMALS = {
    "alligator": Scanned(SHA256, {name: f"Alligator/BodyVolumes/{name}_Skin_C.obj" for name in (*MIDDLE, *LIMBS)}, MIDDLE, LIMBS, "right", JOINED),
    "caiman": Scanned(
        "97a091e149d4f0aa07812b41902d031ac01d09cf45202c89c67bd5f569747b8a",
        {"Skull": "Caiman/BodyVolumes/Skull_Skin_A.obj", **{name: f"Caiman/BodyVolumes/{name}_Skin_C.obj" for name in MIDDLE[1:]}, **{name: f"Caiman/BodyVolumes/L{name}_Skin_C.obj" for name in ("Humerus", "Forearm", "Femur", "TibFib", "Sole", *TOES)}},
        MIDDLE, ("Humerus", "Forearm", "Femur", "TibFib", "Sole", *TOES), "left",
        (("Skull", "Neck"), ("Neck", "Torso"), ("Torso", "Tail"), ("Torso", "Humerus"), ("Humerus", "Forearm"), ("Torso", "Femur"), ("Tail", "Femur"), ("Femur", "TibFib"), ("TibFib", "Sole"), *(("Sole", toe) for toe in TOES)),
    ),
    # Its toes are thinner than a crocodilian's, so its grid is finer. The three front toes were cut from each other too.
    "chicken": Scanned(
        "7dcfdb51a6688463a7e2cba1319639b253dee5b3fdf4040373580905e3c48a1a", {name: f"Chicken/BodyVolumes/{name}_Skin.obj" for name in (*BIRD, *WING, *LEG, *CLAWS)}, BIRD, (*WING, *LEG, *CLAWS), "right",
        (*pairwise(BIRD), ("Torso", "RHumerus"), *pairwise(WING), ("Torso", "RFemur"), *pairwise(LEG), *((LEG[-1], toe) for toe in ("RHDIb", "RHDIIa", "RHDIIIa", "RHDIVa")),
         ("RHDIIa", "RHDIIIa"), ("RHDIIIa", "RHDIVa"), ("RHDIIa", "RHDIVa"), ("RHDIIa", "RHDIIb"), ("RHDIIIa", "RHDIIIb"), ("RHDIIIb", "RHDIIIc"), ("RHDIVa", "RHDIVb")),
        WING, True, 1.0, 0.6, 1.5,
    ),
    # Its left leg and its right wing were cut free, and its pieces lie as they did.
    "tinamou": Scanned(
        "729abd0b078682133a19aa0210e0b25df535cc93ea960467bf194f1ae9be6677", {name: f"Tinamou/BodyVolumes/{name}_Skin_{kind}.obj" for kind, names in TINAMOU.items() for name in names}, TRUNKED, (*WING, *LEFT), "left",
        (*pairwise(TRUNKED), ("Torso", "RHumerus"), *pairwise(WING), ("Torso", "LFemur"), ("Tail", "LFemur"), *pairwise(LEFT[:3]), *((LEFT[2], toe) for toe in LEFT[3:])),
        WING, cell=1.0, closed=0.6, gap=1.5, across=WING,
    ),
}  # fmt: skip
# The same chicken with its toes joined to the foot and not to each other.
ANIMALS["chicken-toes-apart"] = replace(ANIMALS["chicken"], joined=tuple(pair for pair in ANIMALS["chicken"].joined if not (pair[0] in CLAWS and pair[0][:-1] != pair[1][:-1])), gap=1.5, near=True)
CELL, CLOSED, GAP = 1.5, 0.75, 3.0
# A distance is known this many steps from the skin.
KNOWN = 6
# A loose piece of skin with less room in it than this, in cubic millimetres, is a speck and is left out.
SPECK = 10.0
AROUND = 12.0

Array = Any


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", type=Path, help="Alligator.zip, Caiman.zip, Chicken.zip or Tinamou.zip of Macaulay and others (2023)")
    parser.add_argument("--animal", choices=sorted(ANIMALS), default="alligator")
    parser.add_argument("--mirrors", type=Path, help="what tools/bones_tailor.py --fit wrote, for an animal that lies bent, or tools/bones_mend.py --fit, for one that was set straight")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--self-test", action="store_true", help="join made-up boxes and read a made-up scan of every animal, with no real one")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def opened(path: Path, animal: Scanned, mirrors: Mapping[str, Array], at: Mapping[str, Array] | None = None) -> dict[str, tuple[Array, Array]]:
    """Every piece's corners and triangles, laid where it is told to have lain, with the limbs' again in a mirror as the other side's. A mirror is told by the name of the limb's piece."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != animal.sha256:
        raise SystemExit(f"bones coat join: {path.name} is not the scan this study read")
    out: dict[str, tuple[Array, Array]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in (*animal.middle, *animal.limbs):
            mesh = osim.read_mesh(archive.read(animal.files[name]).decode("utf-8", "replace"))
            faces = np.array([(face[0], face[n], face[n + 1]) for face in mesh.faces for n in range(1, len(face) - 1)], dtype=np.int64)
            # Corners the file tells twice are one.
            first, faces = skin.welded(mesh.points, faces, 1e-4)
            points = mesh.points[first]
            if at is not None:
                points = points @ at[name][:3, :3].T + at[name][:3, 3]
            if name in animal.middle:
                out[name] = points, faces
            else:
                own, other = animal.side_of(name)
                out[f"{own}.{name}"] = points, faces
                out[f"{other}.{name}"] = points @ mirrors[name][:3, :3].T + mirrors[name][:3, 3], faces[:, ::-1]
    return out


def mirrors_of(name: str, path: Path | None) -> dict[str, Array]:
    """The mirror each limb's piece is seen in to make the other side's: straight across for the alligator, and read from the fit for an animal that lies bent."""
    limbs = ANIMALS[name].limbs
    if name == "alligator":
        return dict.fromkeys(limbs, np.diag([-1.0, 1.0, 1.0, 1.0]))
    if path is None:
        raise SystemExit(f"bones coat join: the {name} lies bent, so --mirrors is needed")
    with np.load(path) as told:
        return {limb: told["fore" if limb in ANIMALS[name].fore else "hind"] for limb in limbs}


def lay_of(name: str, path: Path | None) -> dict[str, Array] | None:
    """Where each piece lay, for an animal whose pieces were turned, and nothing for one whose pieces lie as they did."""
    if not ANIMALS[name].turned:
        return None
    if path is None:
        raise SystemExit(f"bones coat join: the {name}'s pieces were turned, so --mirrors is needed")
    with np.load(path) as told:
        return {piece: told[f"at.{piece}"] for piece in (*ANIMALS[name].middle, *ANIMALS[name].limbs)}


def meeting(names: Sequence[str], joined: Sequence[tuple[str, str]]) -> Array:
    """Which parts are joined to which, each to itself. A limb's part is joined only to its own side's."""
    pairs = {frozenset(one) for one in joined}

    def meet(one: str, other: str) -> bool:
        (side, a), (across, b) = ((name.split(".", 1) if "." in name else ("", name)) for name in (one, other))
        return one == other or (frozenset((a, b)) in pairs and not (side and across and side != across))

    return np.array([[meet(one, other) for other in names] for one in names])


def joined(pieces: Mapping[str, tuple[Array, Array]], pairs: Sequence[tuple[str, str]], cell: float = CELL, closed: float = CLOSED, gap: float = GAP, near: bool = False) -> dict[str, Any]:
    """One closed skin of all the pieces, in four-cornered faces that face outwards, and the grid it came from."""
    # Only Blender's own Python has it, and the animals above are read without it too.
    import openvdb  # type: ignore[import-not-found]

    names = list(pieces)
    low = np.min([points.min(axis=0) for points, _ in pieces.values()], axis=0) - AROUND
    shape = np.ceil((np.max([points.max(axis=0) for points, _ in pieces.values()], axis=0) + AROUND - low) / cell).astype(int) + 1
    place = openvdb.createLinearTransform([[cell, 0, 0, 0], [0, cell, 0, 0], [0, 0, cell, 0], [*low.tolist(), 1]])

    def told(points: Array, faces: Array, box: tuple[slice, ...]) -> Array:
        """How far each point of the grid in a box is from a closed surface."""
        grid = openvdb.FloatGrid.createLevelSetFromPolygons(points.astype(np.float32), triangles=faces.astype(np.uint32), transform=place, halfWidth=float(KNOWN))
        out = np.zeros([one.stop - one.start for one in box], dtype=np.float32)
        grid.copyToArray(out, ijk=tuple(int(one.start) for one in box))
        return out

    def around(points: Array) -> tuple[slice, ...]:
        """The box of the grid outside which a surface is too far to be known."""
        first = np.maximum(np.floor((points.min(axis=0) - low) / cell).astype(int) - KNOWN - 1, 0)
        last = np.minimum(np.ceil((points.max(axis=0) - low) / cell).astype(int) + KNOWN + 2, shape)
        return tuple(slice(int(a), int(b)) for a, b in zip(first, last, strict=True))

    def surface(field: Array, at: float) -> tuple[Array, Array]:
        grid = openvdb.FloatGrid(KNOWN * cell)
        grid.copyFromArray(field.astype(np.float32), tolerance=1e-6)
        grid.transform, grid.gridClass = place, openvdb.GridClass.LEVEL_SET
        points, faces = grid.convertToQuads(isovalue=at)
        return points.astype(np.float64), faces.astype(np.int64)

    boxes = [around(points) for points, _ in pieces.values()]
    fields = [told(*one, box) for one, box in zip(pieces.values(), boxes, strict=True)]
    whole, part = np.full(shape, KNOWN * cell, dtype=np.float32), np.full(shape, -1, dtype=np.int64)
    for n, (field, box) in enumerate(zip(fields, boxes, strict=True)):
        nearer = field < whole[box]
        whole[box][nearer], part[box][nearer] = field[nearer], n
    part[whole >= KNOWN * cell * 0.999] = -1
    points, faces = surface(whole, closed)
    if turned(points, faces):
        faces = faces[:, ::-1]
    out = np.minimum(told(points, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]), tuple(slice(0, int(one)) for one in shape)) + closed, whole)
    meets = meeting(names, pairs)
    if near:
        # Closing the cuts also fills the hollow between parts that are not joined. What was filled stays only where the two nearest parts are.
        second, other_ = np.full(shape, KNOWN * cell, dtype=np.float32), np.full(shape, -1, dtype=np.int64)
        for n, (field, box) in enumerate(zip(fields, boxes, strict=True)):
            nearer = (part[box] != n) & (field < second[box])
            second[box][nearer], other_[box][nearer] = field[nearer], n
        hollow = (whole > 0.0) & (part >= 0) & (other_ >= 0) & ~meets[part, other_]
        out[hollow] = whole[hollow]
    parted = {}
    for one in range(len(names)):
        for other in range(one + 1, len(names)):
            if meets[one, other]:
                continue
            both = tuple(slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(boxes[one], boxes[other], strict=True))
            if any(side.start >= side.stop for side in both):
                continue
            first, second = (fields[n][tuple(slice(side.start - own.start, side.stop - own.start) for side, own in zip(both, boxes[n], strict=True))] for n in (one, other))
            lean = np.maximum(first, second)
            if (lean < gap).any() and (near or (np.minimum(first, second)[lean < gap] < 0).any()):
                parted[f"{names[one]} {names[other]}"] = float(np.maximum(lean.min(), 0.0))
                out[both] = np.maximum(out[both], gap - lean)
    if parted:
        # Away from both of two such parts the gap is as far off as is known.
        out = np.maximum(out, gap - KNOWN * cell)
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


def box(low: Sequence[float], high: Sequence[float]) -> tuple[Array, Array]:
    """A closed box in triangles that face outwards."""
    corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return np.array(low) + corners * (np.array(high) - np.array(low)), faces


def tested() -> dict[str, float]:
    """Two boxes that share a wall become one, and a third that leans on them stays apart."""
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
    # Two boxes 2.4 mm apart do not touch, and are parted only where that is asked for.
    beside = {"A": box((0, 0, 0), (20, 30, 30)), "B": box((0, 32.4, 0), (20, 60, 30))}
    slit = [joined(beside, (), 1.0, 0.6, 1.5, near)["parted"].tolist() for near in (False, True)]
    if slit != [[], ["A B"]]:
        faults.append(f"parts that are only near each other are parted as {slit}")
    # Three boxes round a hollow that is as narrow as the cuts that are closed.
    round_ = {"A": box((0, 0, 0), (20.4, 20.4, 40)), "B": box((21.4, 0, 0), (40, 20.4, 40)), "C": box((0, 21.4, 0), (40, 40, 40))}
    filled = [joined(round_, (), 1.0, 0.6, 0.2, near) for near in (False, True)]
    if [loose(one["faces"]) for one in filled] != [1, 3]:
        faults.append(f"the hollow between three boxes is filled so that they are {[loose(one['faces']) for one in filled]} pieces")
    inside = joined({name: (points, box_faces[:, ::-1]) for name, (points, box_faces) in pieces.items()}, (("A", "B"), ("A", "C")))
    if size(inside["points"], inside["faces"]) < 0:
        faults.append("a skin faces inwards")
    speck = joined({**pieces, "D": box((100, 10, 10), (102, 12, 12))}, (("A", "B"), ("A", "C")))
    if int(speck["specks"]) != 1 or len(speck["points"]) != len(made["points"]) or int(made["specks"]) != 0:
        faults.append("a speck was not left out")
    if meeting(("right.A", "left.A", "right.B", "C"), (("A", "B"), ("A", "C"))).astype(int).tolist() != [[1, 0, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 0, 1]]:
        faults.append("the wrong parts are joined")
    faults += misread()
    if faults:
        raise SystemExit(f"bones coat join self-test: {faults[0]}")
    return {"ml": rooms, "faces": float(len(quads))}


def misread() -> list[str]:
    """What goes wrong when made-up scans are read: one that lies straight, and one that lies bent with its limbs on the left."""
    faults = []
    middle, limb = box((-5, -5, 0), (5, 5, 30)), box((10, 0, 5), (14, 3, 9))
    with tempfile.TemporaryDirectory() as folder:
        scan, told = Path(folder) / "made.zip", Path(folder) / "fit.npz"
        # The front limbs' mirror stands at 100 across and the hind limbs' at 200.
        fore, hind = np.diag([-1.0, 1.0, 1.0, 1.0]), np.diag([-1.0, 1.0, 1.0, 1.0])
        fore[0, 3], hind[0, 3] = 200.0, 400.0
        # The chicken's pieces were all put ten too high.
        lower = np.eye(4)
        lower[1, 3] = -10.0
        places: dict[str, Any] = {f"at.{piece}": lower for piece in ANIMALS["chicken"].files}
        np.savez(told, fore=fore, hind=hind, **places)
        for name, animal in ANIMALS.items():
            with zipfile.ZipFile(scan, "w") as archive:
                for piece, file in animal.files.items():
                    points, faces = middle if piece in animal.middle else limb
                    archive.writestr(file, "".join(f"v {x} {y} {z}\n" for x, y, z in points) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))
            animal = replace(animal, sha256=hashlib.sha256(scan.read_bytes()).hexdigest())
            pieces = opened(scan, animal, mirrors_of(name, told), lay_of(name, told))
            down = np.array([0.0, -10.0 if animal.turned else 0.0, 0.0])
            if sorted(pieces) != sorted([*animal.middle, *(f"{side}.{one}" for side in ("left", "right") for one in animal.limbs)]):
                faults.append(f"the {name}'s pieces are {sorted(pieces)}")
                continue
            if any(size(points, faces[:, [0, 1, 2, 2]]) <= 0 for points, faces in pieces.values()):
                faults.append(f"a piece of the {name} faces inwards")
            for one in animal.limbs:
                side, other = animal.side_of(one)
                across = 0.0 if name == "alligator" else 100.0 if one in animal.fore else 200.0
                if np.abs(pieces[f"{side}.{one}"][0] - limb[0] - down).max() > 1e-9 or np.abs(pieces[f"{other}.{one}"][0] - (limb[0] * [-1.0, 1.0, 1.0] + [2.0 * across, 0.0, 0.0]) - down).max() > 1e-9:
                    faults.append(f"the {name}'s {one} is not in its place")
            unknown = {one for pair in animal.joined for one in pair} - {*animal.middle, *animal.limbs}
            if unknown:
                faults.append(f"the {name} is joined at {sorted(unknown)}, which it does not have")
        for wrong in (lambda: opened(scan, ANIMALS["caiman"], mirrors_of("caiman", told)), lambda: mirrors_of("caiman", None), lambda: lay_of("chicken", None)):
            try:
                wrong()
            except SystemExit:
                continue
            faults.append("another scan, or none of the mirrors, was taken")
    return faults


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
        print(f"bones coat join self-test: four made-up boxes became a skin of {found['ml']:.1f} ml in two pieces, with a gap where one only leans, and a made-up scan of every animal was read")
        return
    if args.scan is None:
        raise SystemExit("bones coat join: --scan is needed")
    animal = ANIMALS[args.animal]
    pieces = opened(args.scan, animal, mirrors_of(args.animal, args.mirrors), lay_of(args.animal, args.mirrors))
    made = joined(pieces, animal.joined, animal.cell, animal.closed, animal.gap, animal.near)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, sha256=np.array(animal.sha256), corners=np.concatenate([one for one, _ in pieces.values()]).astype(np.float32), **made)
    quads = made["faces"]
    print(
        f"bones coat join: {len(pieces)} pieces of {made['sizes'].sum() / 1000.0:.0f} ml became one skin of {size(made['points'], quads) / 1000.0:.0f} ml and {len(quads)} faces"
        f" in {loose(quads)} piece, {int(made['specks'])} specks left out, with a gap left between {', '.join(made['parted'].tolist()) or 'none'}"
    )


if __name__ == "__main__":
    main()
