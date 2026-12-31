"""Cut the scanned alligator's skin to a caiman's bones, and hold it to the caiman's own skin.

    build/env/.venv/bin/python -I tools/bones_tailor.py --base Alligator.zip --other Caiman.zip --fit
    build/env/.venv/bin/python -I tools/bones_tailor.py --base Alligator.zip --other Caiman.zip --volumes scripts.zip

The project means to make many animals from two bases. A new animal gives its
bones and the base gives the rest. Macaulay and others (2023) scanned a
spectacled caiman too, with its skin, so there the answer is known. Each of
the alligator's bones is laid on the caiman's same bone, and its skin follows
by the shares Bones V39 found. The caiman's skin is not looked at until the
two are held beside each other.

What the bones do not say is how thick the flesh should be. Four ways to tell
it are tried. All put the bones in the same places. Beside them the flesh is
told as others tell it, by how much more room skin takes than the hull of the
bones it is on. The authors list that for seven crocodilians, which says how
lean these two are among their kind.

`--fit` lays the bones and stops, so that `tools/bones_coat_join.py` can make
the caiman's skin whole.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat as coated
import bones_fore as arms
import bones_four as walk
import numpy as np
from bodyvolume import source
from bodyvolume.estimate import Animal as Listed
from bones import coat, osim, skin, tailor
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v40"
OUT = ROOT / "docs" / "bones" / "v40" / "tailor.json"
FITTED = ROOT / "build" / "bones" / "v40" / "fit.npz"
JOINED = ROOT / "build" / "bones" / "v40" / "caiman.npz"
FILM = ROOT / "build" / "bones" / "v40" / "tailor.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "base": arms.SCAN,
    "other": {"doi": arms.SCAN["doi"], "file": "Caiman.zip", "sha256": "97a091e149d4f0aa07812b41902d031ac01d09cf45202c89c67bd5f569747b8a"},
    "volumes": {"doi": arms.SCAN["doi"], "file": "scripts.zip", "sha256": source.SHA256},
    "nearest": {"doi": "10.1109/34.121791"},
    "shrinks": {"doi": "10.1016/j.patrec.2010.01.020"},
}
# The first number is that of the vertebra whose spine is found first. In the caiman the arch of the first one does not stand out.
FIRST = {"base": 1, "other": 2}
# The alligator lies on its belly in its scan and the caiman on its back.
UP = {"base": 1.0, "other": -1.0}
# The body is cut, for weighing, between these vertebrae: the ninth is a crocodilian neck's last, and the 27th the last that the hip bones lie beside.
NECK, TRUNK = 9.5, 27.5
# Behind this one the caiman's bones reach no more than a few millimetres from their middle in the scan, and the end of the tail is weighed by itself too.
TIP = 46.0
# It is weighed from the third on, as the two scans' heads were cut off along other lines.
AHEAD = 3.0
# Each part of a limb: the base's own bones and the other's, one after another.
LIMBS = {
    "upper arm": (("RHumerus",), ("LHumerus",)),
    "forearm": (("RForearm",), ("LForearm",)),
    "thigh": (("RFemur",), ("LFemur",)),
    "shank": (("RTibFib",), ("LTibFib",)),
    "foot": (("RTarsals", "RMT1", "RMT2", "RMT3", "RMT4"), ("LTarsals", "LMT1", "LMT2", "LMT3", "LMT4")),
}
# The scan has no bones of the caiman's hand. It goes with the forearm, and is not measured.
HAND = "hand"
PARTS = (*LIMBS, HAND)
FORE = ("upper arm", "forearm", HAND)
# What Bones V39 calls the bones of each part.
CALLED = {"RHumerus": "upper arm", "RForearm": "forearm", "hand": HAND, "RFemur": "thigh", "RTibFib": "shank", "foot": "foot"}
# The authors' pieces of skin that are weighed. The toes lie another way in the two scans, and the caiman's head is a smooth wrap, so both are left out.
BODY = ("Neck", "Torso", "Tail")
SKINS = {"upper arm": ("RHumerus", "LHumerus"), "forearm": ("RForearm", "LForearm"), "thigh": ("RFemur", "LFemur"), "shank": ("RTibFib", "LTibFib"), "foot": ("RSole", "LSole")}
BACK = ("neck", "trunk", "tail")
# What the deposit's own table of volumes calls each part. The tail is left out, as the hull it gives goes round the whole of the alligator's tail and round nine pieces of the caiman's.
LISTED = {"neck": "Neck", "trunk": "Torso", "upper arm": "Humeral", "forearm": "Forearm", "thigh": "Thigh", "shank": "Shank", "foot": "MT"}
WAYS = ("size", "long", "girth", "own")
# In millimetres: every place of the caiman's skin that falls in a new cube of this side is asked after, and the grid that evens out how finely a limb's bone and a skull are drawn.
ASKED, GRAIN, COARSE = 3.0, 1.0, 3.0
# How near a cut a corner is on it, in millimetres.
ON = 1e-6

# The vertebrae the body is cut through for a picture: in the middle of the neck, of the ribs and of the front half of the tail.
SLICES = (6, 18, 36)

Whole = NDArray[np.int64]
Flags = NDArray[np.bool_]
Surface = tuple[Array, Whole]
AHEADWAY = np.array([0.0, 0.0, 1.0])

ABOUT = {
    "units": "millimetres, millilitres, or times as much as the alligator's or the caiman's own",
    "count": "vertebrae that both animals have, counted from the head by the tips of their spines, and how many more the alligator has; joints: the number of the vertebra beside the shoulder and the hip in each, which were not used to count",
    "fit": "off: how far the alligator's bones, laid on the caiman's, are from them and the other way about, by the middle corner; holds: what the hull of a limb's bones, laid so, holds against the caiman's; long: how many times as long each was made; wide, or up, down and side: how many times as wide, or as far from the middle of the backbone; [least, most] over the vertebrae",
    "rooms": "how much skin holds: the alligator's own, the caiman's own, and the caiman's as told by how much fuller the alligator's skin is than the hulls of its bones: of each bone of a limb, and of each vertebra with the ribs beside it",
    "over": "how many times as much room skin takes as those hulls: the alligator's, the caiman's",
    "kin": "the same as the deposit's own table has it, with one hull for the neck and one for the trunk, for every crocodilian in it: the alligator's, the caiman's, the least, the middle one and the most, and which places the alligator and the caiman take, counted from the least",
    "ways": "how thick the flesh is made. size: the whole animal by one size, that of the length from the snout to the hip. long: each bone's flesh by how much longer the bone is, the same in every way. girth: by its length along and its width across. own: just as the bone is. room: the alligator's skin, carried so, against the caiman's own; off: how far a place of the caiman's skin is from the skin carried to it, [the middle place, nine in ten]; side: the middle place again, more than nothing where the carried skin is outside the caiman's own",
    "thinner": "how many times as wide the carried flesh would have to be, by `own`, to take up just the room the caiman's own does",
    "tip": "the end of the tail by itself, behind the vertebra named: the carried skin by `own` against the caiman's own, and how far the caiman's bones reach there, [least, most]",
    "tried": "the same for `own` with one thing that was chosen changed",
    "supposed": "that a vertebra is the same one in both if its number from the head is; that the hand is as the forearm; that the caiman's right limbs are its left ones in a mirror; that flesh over a bone is as many times as thick as the bone is wide",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones tailor: {message}")


def surfaces(archive: zipfile.ZipFile, inner: str, names: Sequence[str]) -> dict[str, Surface]:
    """Some meshes' corners and triangles, corners told twice made one."""
    out = {}
    for name in names:
        mesh = osim.read_mesh(archive.read(inner.format(name)).decode("utf-8", "replace"))
        first, faces = skin.welded(mesh.points, arms.cornered(mesh), 1e-4)
        out[name] = mesh.points[first], faces
    return out


@dataclass(frozen=True)
class Animal:
    """What the fit asks of an animal: its backbone's corners and what is read of them, its skull, its limbs' parts, and what the hulls of each part's bones hold."""

    back: Array
    told: tailor.Backbone
    skull: Array
    limbs: dict[str, Array]
    hulls: dict[str, float]

    @property
    def snout(self) -> float:
        return float(self.skull[:, 2].max())


def limbs_of(points: Mapping[str, Array], which: int) -> tuple[dict[str, Array], dict[str, float]]:
    """Each part of a limb in one, and what its bones' hulls hold: one hull for each bone, as the scans' authors have it."""
    named = {part: [points[name] for name in both[which]] for part, both in LIMBS.items()}
    return {part: np.concatenate(bones) for part, bones in named.items()}, {part: sum(float(ConvexHull(one).volume) for one in bones) for part, bones in named.items()}


def base_of(meshes: Mapping[str, Any], bones: Mapping[str, coated.Bone]) -> Animal:
    """The alligator, its right limbs in a mirror as left ones, and its tail laid along its bent skin."""
    skull = np.concatenate([meshes[f"Skull-{side}"].points for side in ("left", "right")])
    trunk = np.concatenate([bones["trunk"].points, *(one.points for name, one in bones.items() if name.startswith("tail."))])
    rows = {tuple(one) for one in skull.tolist()}
    back = trunk[[tuple(one) not in rows for one in trunk.tolist()]]
    limbs, hulls = limbs_of({name: one.points for name, one in meshes.items()}, 0)
    return Animal(back, tailor.backbone(back, UP["base"], FIRST["base"]), skull, {part: one * [-1.0, 1.0, 1.0] for part, one in limbs.items()}, hulls)


def other_of(path: Path) -> Animal:
    """The caiman, whose left limbs the scan has."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES["other"]["sha256"]:
        fail(f"{path.name} is not the scan this study read")
    row = ["Neck", "Torso", *(f"Tail{n}" for n in range(1, 10))]
    with zipfile.ZipFile(path) as archive:
        read = surfaces(archive, "Caiman/Bones/{}.obj", [*row, "LSkull", "RSkull", *(name for _, theirs in LIMBS.values() for name in theirs)])
    points = {name: one for name, (one, _) in read.items()}
    back = np.concatenate([points[name] for name in row])
    return Animal(back, tailor.backbone(back, UP["other"], FIRST["other"]), np.concatenate([points["LSkull"], points["RSkull"]]), *limbs_of(points, 1))


@dataclass(frozen=True)
class Fit:
    """Every bone of the base laid on the other animal's: the skull's map, how the backbones go, the limbs' parts' maps, and the mirrors at the shoulders and the hips."""

    skull: Array
    back: tailor.Along
    limbs: dict[str, Array]
    mirrors: dict[str, Array]


def fitted(base: Animal, other: Animal, shoulder: float, hip: float) -> Fit:
    """Lay every bone."""
    back = tailor.along(base.told, other.told)
    # The skull goes first where the neck's front end would take it.
    front = back.own.line[0]
    here = back.at(front + np.vstack([np.zeros(3), np.eye(3)]))
    linear = (here[1:] - here[0]).T
    skull = tailor.stretched(tailor.even(base.skull, COARSE), tailor.even(other.skull, COARSE), tailor.matrix(linear, here[0] - linear @ front))
    laid = tailor.together([(tailor.even(base.limbs[part], GRAIN), tailor.even(other.limbs[part], GRAIN)) for part in LIMBS])
    # Every corner is asked for the size, as a hull is told by the outermost ones.
    limbs = {part: tailor.sized(base.limbs[part], other.limbs[part], by) for part, (_, by) in zip(LIMBS, laid, strict=True)}
    return Fit(skull, back, limbs, {name: tailor.mirror(*back.frame(at)) for name, at in (("fore", shoulder), ("hind", hip))})


def axis_of(points: Array) -> Array:
    """The way a bone is longest."""
    out: Array = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    return out


def parted(points: Array, told: tailor.Backbone, last: float) -> Array:
    """Which part of the body places round a backbone are of: 0 for the neck, 1 for the trunk, 2 for the tail, or less than nothing past the last vertebra asked after."""
    z = points[:, 2]
    out: Array = np.where(z < told.place(last), -1, (z < told.place(NECK)).astype(int) + (z < told.place(TRUNK)))
    return out


def lies(base: Animal, other: Animal, fit: Fit) -> dict[str, Any]:
    """How well each bone lies, and how it was stretched."""

    def ends(values: Array) -> list[float]:
        return [float(values.min()), float(values.max())]

    here, last = fit.back.at(base.back), float(fit.back.other.number[-1])
    mine, theirs, number = parted(here, other.told, last), parted(other.back, other.told, last), fit.back.own.number
    out: dict[str, Any] = {"skull": {"off": list(tailor.apart(tailor.moved(base.skull, fit.skull), other.skull))}}
    out["skull"] |= dict(zip(("long", "wide"), tailor.stretches(fit.skull, AHEADWAY), strict=True))
    for n, part in enumerate(BACK):
        some = np.digitize(number, [NECK, TRUNK]) == n
        out[part] = {
            "off": [float(np.median(cKDTree(other.back).query(here[mine == n])[0])), float(np.median(cKDTree(here).query(other.back[theirs == n])[0]))],
            "long": ends(fit.back.lengths[some]), **{name: ends(fit.back.scale[some, way]) for way, name in enumerate(("up", "down", "side"))},
        }  # fmt: skip
    for part, by in fit.limbs.items():
        here = tailor.moved(base.limbs[part], by)
        out[part] = {"off": list(tailor.apart(here, other.limbs[part])), "holds": tailor.solid(here)[0] / tailor.solid(other.limbs[part])[0], **dict(zip(("long", "wide"), tailor.stretches(by, axis_of(base.limbs[part])), strict=True))}
    return out


@dataclass(frozen=True)
class Cut:
    """How the flesh round each bone goes, told one of the ways: round the backbone, and by one map each for the skull and the parts of the limbs on the left and on the right."""

    back: tailor.Along
    maps: Array

    def at(self, points: Array, shares: Array) -> Array:
        """Places of the skin, each by its shares of the backbone and of the maps."""
        out: Array = shares[:, :1] * self.back.at(points)
        for share, by in zip(shares[:, 1:].T, self.maps, strict=True):
            some = share > 0
            out[some] += share[some, None] * tailor.moved(points[some], by)
        return out


def cut(base: Animal, fit: Fit, way: str, size: float) -> Cut:
    """Tell every bone's flesh one of the ways."""

    def told(by: Array, middle: Array, axis: Array) -> Array:
        if way == "own":
            return by
        along, across = tailor.stretches(by, axis)
        if way == "size":
            along = across = size
        elif way == "long":
            across = along
        return tailor.restretched(by, middle, axis, along, across)

    back, reach = fit.back, fit.back.own.reach
    if way == "size":
        back = back.scaled(size, size, size)
    elif way == "long":
        back = back.scaled(back.lengths, back.lengths, back.lengths)
    elif way == "girth":
        deep = (back.scale[:, :2] * reach[:, :2]).sum(axis=1) / reach[:, :2].sum(axis=1)
        across = np.sqrt(deep * back.scale[:, tailor.SIDE])
        back = back.scaled(across, across, across)
    left = {part: told(by, base.limbs[part].mean(axis=0), axis_of(base.limbs[part])) for part, by in fit.limbs.items()}
    left[HAND] = left["forearm"]
    right = [fit.mirrors["fore" if part in FORE else "hind"] @ left[part] @ coated.MIRROR for part in PARTS]
    return Cut(back, np.array([told(fit.skull, fit.back.own.line[0], AHEADWAY), *(left[part] for part in PARTS), *right]))


def skeleton(path: Path, fit: Fit) -> Surface:
    """All the caiman's bones as one surface, its left limbs' again in the mirrors as right ones, for the pictures."""
    points, faces, count = [], [], 0
    with zipfile.ZipFile(path) as archive:
        inner = sorted(name for name in archive.namelist() if name.startswith("Caiman/Bones/") and name.endswith(".obj"))
        for name, (corners, triangles) in surfaces(archive, "{}", inner).items():
            own = Path(name).stem
            here = [walk.coarser(corners, triangles)]
            if own.startswith("L") and own != "LSkull":
                by = fit.mirrors["fore" if own in ("LHumerus", "LForearm") else "hind"]
                here.append((tailor.moved(here[0][0], by), here[0][1][:, ::-1]))
            for corner, triangle in here:
                points.append(corner)
                faces.append(triangle + count)
                count += len(corner)
    return np.concatenate(points), np.concatenate(faces)


def gathered(shares: Array, names: Sequence[str], at: Array, told: tailor.Backbone) -> Array:
    """The skin's shares, told by bone in Bones V39, by part of the body: the backbone's, the skull's, and each limb's parts' on the left and on the right."""
    out = np.zeros((len(shares), 2 + 2 * len(PARTS)))
    for n, name in enumerate(names):
        side, own = coated.split(name)
        part = CALLED.get(own.split(".")[0])
        out[:, 0 if part is None else 2 + PARTS.index(part) + (0 if side == "left" else len(PARTS))] += shares[:, n]
    # The skull takes over from the backbone along the first two vertebrae.
    front, behind = told.line[0, 2], told.line[1, 2]
    head = np.clip((at - behind) / (front - behind), 0.0, 1.0)
    out[:, 1] = out[:, 0] * head
    out[:, 0] -= out[:, 1]
    return out


def lengthwise(pieces: Sequence[Surface], told: tailor.Backbone, last: float) -> list[float]:
    """How much some closed pieces of a body hold between the cuts: of the neck, of the trunk and of the tail."""
    ahead = [sum(tailor.beyond(points, faces, told.place(at)) for points, faces in pieces) for at in (AHEAD, NECK, TRUNK, last)]
    return [behind - front for front, behind in pairwise(ahead)]


def tipped(pieces: Sequence[Surface], told: tailor.Backbone, last: float) -> float:
    """How much the thin end of the tail holds."""
    return sum(tailor.beyond(points, faces, told.place(last)) - tailor.beyond(points, faces, told.place(TIP)) for points, faces in pieces)


def slabbed(animal: Animal, pieces: Sequence[Surface], last: float) -> tuple[Array, Array, Whole]:
    """Vertebra by vertebra, how much the hull of the bones holds and how much the skin does, and which part of the body it is of."""
    count = np.arange(int(AHEAD), int(last) + 1)
    cuts = [animal.told.place(at) for at in np.clip(np.append(count - 0.5, last), AHEAD, last)]
    z = animal.back[:, 2]
    # A cut can go through the very tip of a spine. A corner on a cut is counted on both sides of it, and not on one by its last digit.
    hull = [float(ConvexHull(animal.back[(z < front + ON) & (z > behind - ON)]).volume) for front, behind in pairwise(cuts)]
    ahead = [sum(tailor.beyond(points, faces, at) for points, faces in pieces) for at in cuts]
    return np.array(hull), np.diff(ahead), np.digitize(count, [NECK, TRUNK])


def fullness(found: Sequence[Listed]) -> dict[str, Any]:
    """How many times as much room skin takes as the hull of the bones in it, over every crocodilian the authors list."""
    out: dict[str, Any] = {}
    for part, region in LISTED.items():
        ratios = {one.name: one.skin[region] / one.hull[region] for one in found if one.has(region)}
        two = [ratios[name] for name in ("Alligator_mississippiensis", "Caiman_crocodilus")]
        order = sorted(ratios.values())
        out[part] = {"two": two, "all": [order[0], float(np.median(order)), order[-1]], "places": [order.index(one) + 1 for one in two], "of": len(order)}
    return out


def thinner(room: float) -> float:
    """How many times as wide flesh would have to be to take up just the room it should, if it takes this many times as much."""
    return float(room**-0.5)


def held(points: Array, carried: Surface, asked: Mapping[str, Flags], every: Flags) -> dict[str, dict[str, Any]]:
    """How far the caiman's skin is from the one carried to it, part by part. `asked` tells which of its places are of which part."""
    corners, faces = carried
    near = cKDTree(np.concatenate([corners, corners[faces].mean(axis=1)])).query(points)[0]
    outside = coat.lines(corners, faces, coated.APART).within(points) > 0
    signed = np.where(outside, near, -near)

    def said(some: Flags) -> dict[str, Any]:
        return {"off": [float(np.median(near[some])), float(np.quantile(near[some], 0.9))], "side": float(np.median(signed[some]))}

    return {"all": said(every)} | {part: said(some) for part, some in asked.items()}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="Alligator.zip of Macaulay and others (2023)")
    parser.add_argument("--other", type=Path, required=True, help="Caiman.zip of the same deposit")
    parser.add_argument("--volumes", type=Path, help="scripts.zip of the same deposit, which lists how much skin and hulls hold")
    parser.add_argument("--coat", type=Path, default=coated.JOINED, help="the alligator's skin tools/bones_coat_join.py made")
    parser.add_argument("--joined", type=Path, default=JOINED, help="the caiman's")
    parser.add_argument("--fitted", type=Path, default=FITTED)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where both animals are written for the picture tool")
    parser.add_argument("--fit", action="store_true", help="lay the bones, write the caiman's mirrors and stop")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


@dataclass(frozen=True)
class Laid:
    """Both animals read, the base's bones laid on the other's, and the base's joined skin."""

    base: Animal
    other: Animal
    fit: Fit
    joints: dict[str, Array]
    bones: dict[str, coated.Bone]
    made: dict[str, Any]
    whole: Surface


def laid_on(scan: Path, onto: Path, skin_of: Path, laying: coated.Laying = coated.laid_in) -> Laid:
    """Read both scans and lay the bones. `laying` puts the alligator's tail in its skin."""
    meshes = walk.opened(scan)
    with np.load(skin_of) as one:
        made = {name: one[name] for name in one.files}
    if str(made["sha256"]) != arms.SCAN["sha256"]:
        fail("the base's skin was made of another scan")
    (front, _), back = arms.fitted(meshes), walk.hind_leg(meshes)
    whole = made["points"], coat.halved(made["faces"])
    bones, _ = coated.bones_of(meshes, front, back, whole, laying)
    base, other = base_of(meshes, bones), other_of(onto)
    joints = {"shoulder": front.shoulder, "hip": back.shoulder}
    return Laid(base, other, fitted(base, other, float(joints["shoulder"][2]), float(joints["hip"][2])), joints, bones, made, whole)


@dataclass(frozen=True)
class Dressed:
    """Both animals' skins. `mine` and `yours` are the authors' closed pieces of each, `solid` the base's with their shares, and `shares` those of its joined skin. `some` are the places of the other's joined skin that are asked after, and `asked` tells which are of which part."""

    mine: dict[str, Surface]
    yours: dict[str, Surface]
    solid: dict[str, tuple[Array, Whole, Array]]
    shares: Array
    theirs: dict[str, Any]
    some: Array
    asked: dict[str, Flags]
    last: float

    @property
    def every(self) -> Flags:
        out: Flags = np.any(list(self.asked.values()), axis=0)
        return out

    def rooms(self, pieces: Mapping[str, Surface], told: tailor.Backbone, column: int) -> dict[str, float]:
        """How much each part holds, by the names the base's pieces have, 0, or the other's, 1."""
        return dict(zip(BACK, lengthwise([pieces[name] for name in BODY], told, self.last), strict=True)) | {part: coat.volume(*pieces[own[column]]) for part, own in SKINS.items()}


def dressed(here: Laid, scan: Path, onto: Path, joined: Path) -> Dressed:
    """Read both animals' skins, and which bones each place of the base's hangs on."""
    if not joined.is_file():
        fail(f"{named(joined, ROOT)} is missing. Make it with tools/bones_coat_join.py --animal caiman")
    with np.load(joined) as one:
        theirs = {name: one[name] for name in one.files}
    base, other, fit, bones, made, whole = here.base, here.other, here.fit, here.bones, here.made, here.whole
    names, last = coated.sided(bones), float(fit.back.own.number[-1])
    flesh = coated.fleshed(bones, made)
    with zipfile.ZipFile(scan) as archive, zipfile.ZipFile(onto) as second:
        mine = surfaces(archive, "Alligator/BodyVolumes/{}_Skin_C.obj", [*BODY, *(own for own, _ in SKINS.values())])
        yours = surfaces(second, "Caiman/BodyVolumes/{}_Skin_C.obj", [*BODY, *(own for _, own in SKINS.values())])
    # The alligator's right limbs' pieces, in a mirror as left ones.
    mine |= {own: (mine[own][0] * [-1.0, 1.0, 1.0], mine[own][1][:, ::-1]) for own, _ in SKINS.values()}
    parts = [str(one) for one in made["names"]]
    solid = {}
    for name, (points, faces) in mine.items():
        of = np.full(len(points), parts.index(name if name in BODY else f"left.{name}"))
        solid[name] = points, faces, gathered(coat.taken(flesh, points, of), names, points[:, 2], base.told)
    shares = gathered(coated.shared(flesh, made), names, whole[0][:, 2], base.told)
    # The caiman's skin, by the piece each place of it was made of, and along the body by the same cuts.
    cell, called = float(theirs["cell"]), [str(one) for one in theirs["names"]]
    some = theirs["points"][skin.thinned(theirs["points"], ASKED)]
    of = np.array(called)[theirs["part"][tuple(np.clip(np.rint((some - theirs["low"]) / cell).astype(int), 0, np.array(theirs["part"].shape) - 1).T)]]
    trunk, where = np.isin(of, BODY), parted(some, other.told, last)
    asked = {part: trunk & (where == n) for n, part in enumerate(BACK)} | {part: of == f"left.{own[1:]}" for part, (_, own) in SKINS.items()}
    return Dressed(mine, yours, solid, shares, theirs, some, asked, last)


def by_hulls(here: Laid, worn: Dressed, room: Mapping[str, float], wanted: Mapping[str, float]) -> tuple[dict[str, float], dict[str, list[float]]]:
    """How much each part of the other would hold if it were as full for the hulls of its bones as the base is, and how full both are."""
    base, other, mine, yours, last = here.base, here.other, worn.mine, worn.yours, worn.last
    (hull, full, whose), (thin_hull, thin_full, _) = (slabbed(animal, [pieces[name] for name in BODY], last) for animal, pieces in ((base, mine), (other, yours)))
    limb = {part: [animal.hulls[part] for animal in (base, other)] for part in LIMBS}
    guess = {part: float((full / hull * thin_hull)[whose == n].sum()) for n, part in enumerate(BACK)} | {part: room[part] / one * two for part, (one, two) in limb.items()}
    over = {part: [float(one[whose == n].sum() / two[whose == n].sum()) for one, two in ((full, hull), (thin_full, thin_hull))] for n, part in enumerate(BACK)} | {part: [room[part] / one, wanted[part] / two] for part, (one, two) in limb.items()}
    return guess, over


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    here = laid_on(args.base, args.other, args.coat)
    base, other, fit, joints, whole = here.base, here.other, here.fit, here.joints, here.whole
    laid = lies(base, other, fit)
    if args.fit:
        args.fitted.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.fitted, fore=fit.mirrors["fore"], hind=fit.mirrors["hind"])
        print("bones tailor: the alligator's bones lie on the caiman's, by the middle corner, " + ", ".join(f"{part} {one['off'][0]:.1f} mm" for part, one in laid.items()) + f" off · wrote {named(args.fitted, ROOT)}")
        return
    if args.volumes is None:
        fail("--volumes is needed")
    listed = fullness([one for one in source.animals(source.members(args.volumes)[source.OTHERS]) if one.group == source.CROCODILIAN])
    worn = dressed(here, args.base, args.other, args.joined)
    mine, yours, solid, shares, theirs, some, asked, last, every = worn.mine, worn.yours, worn.solid, worn.shares, worn.theirs, worn.some, worn.asked, worn.last, worn.every
    room, wanted = worn.rooms(mine, base.told, 0), worn.rooms(yours, other.told, 1)
    guess, over = by_hulls(here, worn, room, wanted)
    size = (other.snout - other.told.place(TRUNK)) / (base.snout - base.told.place(TRUNK))

    def tried(way: str, using: Fit = fit) -> dict[str, Any]:
        told = cut(base, using, way, size)
        got = worn.rooms({name: (told.at(points, one), faces) for name, (points, faces, one) in solid.items()}, other.told, 0)
        near = held(some, (told.at(whole[0], shares), whole[1]), asked, every)
        return {"all": {"room": sum(got.values()) / sum(wanted.values()), **near["all"]}} | {part: {"room": got[part] / wanted[part], **near[part]} for part in wanted}

    def changed(own: tailor.Backbone = base.told, theirs: tailor.Backbone = other.told, over: int = tailor.EVEN) -> Fit:
        return replace(fit, back=tailor.along(own, theirs, over))

    others: dict[str, Callable[[], Fit]] = {
        "evened over 3": lambda: changed(over=3), "evened over 9": lambda: changed(over=9),
        "caiman counted one ahead": lambda: changed(theirs=tailor.backbone(other.back, UP["other"], FIRST["other"] - 1)), "alligator counted one ahead": lambda: changed(own=tailor.backbone(base.back, UP["base"], FIRST["base"] - 1)),
    }  # fmt: skip
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        ways = dict(zip(WAYS, pool.map(tried, WAYS), strict=True))
        again = dict(zip(others, pool.map(lambda one: tried("own", one())["all"], others.values()), strict=True))
    best_cut, tail = cut(base, fit, "own", size), [solid[name] for name in BODY]
    end = tipped([(best_cut.at(points, one), faces) for points, faces, one in tail], other.told, last) / tipped([yours[name] for name in BODY], other.told, last)
    thin = other.told.reach[(other.told.number > TIP) & (other.told.number <= last)]
    upper = {"shoulder": "upper arm", "hip": "thigh"}
    beside = {name: [float(base.told.count(at[2:3])[0]), float(other.told.count(tailor.moved((at * [-1.0, 1.0, 1.0])[None], fit.limbs[upper[name]])[:, 2])[0])] for name, at in joints.items()}
    result = {
        "count": {"both": int(last), "more": len(base.told) - len(other.told), "joints": beside}, "size": size, "fit": laid,
        "rooms": {part: [one / 1000.0 for one in (room[part], wanted[part], guess[part])] for part in room} | {"all": [sum(one.values()) / 1000.0 for one in (room, wanted, guess)]},
        "over": over, "kin": listed, "ways": ways, "thinner": {part: thinner(ways["own"][part]["room"]) for part in room}, "tip": {"behind": TIP, "room": end, "reach": [float(thin.min()), float(thin.max())]}, "tried": again, "asked": int(every.sum()), "drawn": {"alligator": len(whole[0]), "caiman": len(theirs["points"])}, "chosen": {"evened": tailor.EVEN, "keep": tailor.KEEP, "asked": ASKED},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    best, plain = ways["own"]["all"], ways["size"]["all"]
    line = f"bones tailor: the alligator's skin on the caiman's bones has {100 * best['room']:.0f}% of the caiman's own room and is {best['off'][0]:.1f} mm from its skin; by one size it has {100 * plain['room']:.0f}% and is {plain['off'][0]:.1f} mm off"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    carried = {way: cut(base, fit, way, size).at(whole[0], shares) for way in WAYS}
    caiman = theirs["points"], coat.halved(theirs["faces"])
    kept: dict[str, Any] = {"points": whole[0], "faces": here.made["faces"], "other.points": caiman[0], "other.faces": theirs["faces"], "number": fit.back.own.number, "line": fit.back.own.line, "other.line": fit.back.other.line, **carried}
    kept |= dict(zip(("bones.points", "bones.faces"), skeleton(args.other, fit), strict=True))
    for number in SLICES:
        at = other.told.place(number)
        kept |= {f"slice.{number}.{name}": tailor.outline(points, faces, at) for name, (points, faces) in {"other": caiman, **{way: (one, whole[1]) for way, one in carried.items()}}.items()}
    np.savez_compressed(args.film, **{name: one.astype(np.float32) if one.dtype == np.float64 else one for name, one in kept.items()})
    print(line)


if __name__ == "__main__":
    main()
