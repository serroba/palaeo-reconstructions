"""By direction, how far a skin stands off the hull of a body region's bones.

The published estimate of a body from its bones is one number for each
region: the volume of its skin over the volume of the hull round its
bones (Macaulay et al. 2023). That says how much a region holds. It does
not say where: above the bones, below them or beside them.

Here a region is cut into slabs across its length. In each slab the hull
and the skin are measured alike: how far each reaches to either side, up
and down. Two ratios need no knowledge of where the bones lie inside the
skin: the skin's width over the hull's, and the skin's height over the
hull's. Where bones and skin are placed together, the height is also
split into what stands above the hull's middle and what hangs below it.

A reach is what the body study's rings are made of: the farthest any
point of a cut goes one way (`envelope.reach`). So a skin's outline here
is the tightest outline round it with no hollows, as a hull's is.

The living animal is the American alligator of Macaulay et al. 2023,
whose archive holds the hull of each region's bones and that region's
skin from one scan. Its tail's bones are published straightened and
about another origin, so its tail is measured by width and height alone.
In the scan that tail also lies twisted along its length, so each of its
slabs is first stood upright by its own line of mirror symmetry, which
is followed slab by slab from the body end (`upright`).

The fossil's skins and hulls come as arrays that `tools/rex_skins.py`
writes from a Blender study. Its body is the skin its neck, trunk and
tail bones hold by weight. Where a limb's skin begins is a choice, so
the trunk is also measured at stricter shares of that weight (`SHARES`).

Nothing here needs Blender. A region's axes are: across to the animal's
right, along towards its head, and up.
"""

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from bodyvolume import envelope, source, surface
from bodyvolume.envelope import Solid
from bodyvolume.surface import Array

LARGEST = 80_000_000
# The scans are in millimetres.
SCAN_UNIT = 0.001


@dataclass(frozen=True)
class Part:
    """One region of a scanned animal, by the names of its surfaces in the archive.

    `hulls` are the hulls of its bones and `skins` the closed skins that
    together cover it. `hull_unit` is the hulls' unit in the scan's own.
    `placed` says whether the hulls lie where the scan has the bones.
    """

    name: str
    hulls: tuple[str, ...]
    skins: tuple[str, ...]
    hull_unit: float = 1.0
    placed: bool = True


@dataclass(frozen=True)
class Scan:
    """One animal of Macaulay et al. 2023, University of Liverpool DataCat 2164, CC BY 4.0.

    https://doi.org/10.17638/datacat.liverpool.ac.uk/2164. `table` is its
    name in the published table. `trunk` is the hull whose spread gives
    the body's axes. `head` lies at the head end and `side` are limbs of
    one side, the right if `side_is_right`: they tell the scan's head from
    its tail and its right from its left.
    """

    key: str
    label: str
    archive: str
    sha256: str
    table: str
    trunk: str
    head: tuple[str, ...]
    side: tuple[str, ...]
    side_is_right: bool
    parts: tuple[Part, ...]
    unit: float = SCAN_UNIT


def _hull(folder: str, *names: str) -> tuple[str, ...]:
    return tuple(f"{folder}/ConvexHulls/{name}_hull.obj" for name in names)


def _skin(folder: str, ending: str, *names: str) -> tuple[str, ...]:
    return tuple(f"{folder}/BodyVolumes/{name}{ending}.obj" for name in names)


ALLIGATOR_SHA256 = "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"
ALLIGATOR_NAME = "Alligator_mississippiensis"
# The alligator's tail hulls are in metres, round bones that were straightened.
ALLIGATOR = Scan(
    key="alligator",
    label="American alligator",
    archive="Alligator.zip",
    sha256=ALLIGATOR_SHA256,
    table=ALLIGATOR_NAME,
    trunk=_hull("Alligator", "Torso")[0],
    head=_hull("Alligator", "Skull-left", "Skull-right"),
    side=_hull("Alligator", "RFemur", "RHumerus"),
    side_is_right=True,
    parts=(
        Part("Neck", _hull("Alligator", "Neck"), _skin("Alligator", "_Skin_C", "Neck")),
        Part("Torso", _hull("Alligator", "Torso"), _skin("Alligator", "_Skin_C", "Torso")),
        Part("Tail", _hull("Alligator", "Tail1", "Tail2"), _skin("Alligator", "_Skin_C", "Tail"), 1000.0, False),
    ),
)
# The caiman's tail bones lie where the scan has them, in nine hulls. Its limbs are the left ones.
CAIMAN = Scan(
    key="caiman",
    label="Spectacled caiman",
    archive="Caiman.zip",
    sha256="97a091e149d4f0aa07812b41902d031ac01d09cf45202c89c67bd5f569747b8a",
    table="Caiman_crocodilus",
    trunk=_hull("Caiman", "Torso")[0],
    head=_hull("Caiman", "LSkull", "RSkull"),
    side=_hull("Caiman", "LFemur", "LHumerus"),
    side_is_right=False,
    parts=(
        Part("Neck", _hull("Caiman", "Neck"), _skin("Caiman", "_Skin_C", "Neck")),
        Part("Torso", _hull("Caiman", "Torso"), _skin("Caiman", "_Skin_C", "Torso")),
        Part("Tail", _hull("Caiman", *(f"Tail{number}" for number in range(1, 10))), _skin("Caiman", "_Skin_C", "Tail")),
    ),
)
# A bird's trunk is published with its tail: one hull, and a skin in two pieces.
# The chicken's other hulls are about another origin than its skins, so its
# head end and its right are told from skins, and only its trunk is measured.
CHICKEN = Scan(
    key="chicken",
    label="Chicken",
    archive="Chicken.zip",
    sha256="7dcfdb51a6688463a7e2cba1319639b253dee5b3fdf4040373580905e3c48a1a",
    table="Gallus_gallus_domesticus",
    trunk=_hull("Chicken", "TailTorso")[0],
    head=_skin("Chicken", "_Skin", "Skull"),
    side=_skin("Chicken", "_Skin", "RFemur", "RHumerus"),
    side_is_right=True,
    parts=(Part("Torso", _hull("Chicken", "TailTorso"), _skin("Chicken", "_Skin", "Torso", "Tail")),),
)
SCANS = {scan.key: scan for scan in (ALLIGATOR, CAIMAN, CHICKEN)}
# A second count of slabs, to say how much an answer hangs on the first.
FINER = 40
# The fossil's regions and the published hulls of each, as the study names them.
FOSSIL: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Neck", ("Neck 1", "Neck 2")),
    ("Torso", ("Torso 1",)),
    ("Tail", ("Tail 1", "Tail 2", "Tail 3", "Tail 4")),
)
# A point of a fossil's skin counts as the body's own, and not a limb's, if
# the bones of the spine, head and tail hold at least this share of it. The
# other shares are tried too, to say how much the answer hangs on this one.
OWN = 0.5
SHARES = (0.5, 0.75, 0.9, 0.98)

SLABS = 20
SIDES = envelope.CORNERS
RIGHT, UP, LEFT, DOWN = range(4)
WAYS: Array = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)])
THIRDS = ("tail_end", "middle", "head_end")
# The slab whose outlines are kept from each third, to be drawn.
STATIONS = (("tail_end", 3), ("middle", 10), ("head_end", 16))
# To stand an outline upright: how many lines through its middle are tried,
# how many degrees its upright may turn from one slab to the next, and how
# much better another line must be before the upright is moved to it.
LINES = 180
WINDOW = 15.0
STEADY = 0.005
# Saved numbers keep this many figures, so that a second machine agrees.
FIGURES = 6
AGREE = 1e-4
# Two saved numbers this close are one number, whatever their size: rounding noise about zero.
TINY = 1e-9
# A drawn outline keeps this many places of its hull's half-height.
OUTLINE_PLACES = 3


def mesh(points: Array, faces: NDArray[np.int64]) -> Solid:
    """A surface ready to be cut: the points its triangles use, and each edge of them once.

    A point that no triangle uses is left out. A cut takes every point
    between its two stations, so one left in would count as surface.
    """
    used, renumbered = np.unique(faces, return_inverse=True)
    faces = renumbered.reshape(faces.shape)
    pairs = np.vstack([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
    return Solid(points[used], np.unique(np.sort(pairs, axis=1), axis=0))


def leading(points: Array) -> Array:
    """The way some points are spread widest, as a unit vector. Its sign is not settled."""
    _, _, turns = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    found: Array = turns[0]
    return found


def frame(along: Array, up: Array) -> Array:
    """A region's axes as the columns of a matrix: across to the right, along, and up.

    `up` need not be square to `along`. What it has along the region is
    taken off it.
    """
    fore = along / np.linalg.norm(along)
    lift = up - fore * float(up @ fore)
    size = float(np.linalg.norm(lift))
    if size < 1e-9:
        raise ValueError("a region that runs straight up has no side called up")
    lift = lift / size
    return np.column_stack([np.cross(fore, lift), fore, lift])


def towards(way: Array, target: Array) -> Array:
    """`way`, turned round if it points away from `target`."""
    return way if float(way @ target) >= 0 else -way


def thick_end_first(points: Array, along: Array) -> Array:
    """`along`, turned so that the region is thicker at its far end than at its near one.

    A tail tapers to its tip, so this points a tail's axis at the body
    without knowing where the body is. The ends are the outer thirds of
    the region's length.
    """
    places = (points - points.mean(axis=0)) @ along
    low, high = float(places.min()), float(places.max())
    across = points - np.outer(places, along)
    near, far = across[places < low + (high - low) / 3], across[places > high - (high - low) / 3]
    if len(near) < 2 or len(far) < 2:
        raise ValueError("a region needs points at both ends of its length")
    return along if float(np.ptp(far, axis=0).max()) >= float(np.ptp(near, axis=0).max()) else -along


def area(flat: Array) -> float:
    """Area inside a flat outline given by its corners in order."""
    x, y = flat[:, 0], flat[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def between(piece: Solid, low: float, high: float) -> Array:
    """What a surface has between two stations along a region, seen flat from its end: across and up."""
    found: Array = envelope.swept(piece, 1, low, high)[:, (0, 2)]
    return found


@dataclass(frozen=True)
class Slab:
    """One slab across a region: the hull of its bones and its skin, each as it is measured.

    `along` is the slab's middle as a share of the hull's length, 0 at
    the tail end and 1 at the head end. `bone` and `ring` are the hull's
    points and their outline about the middle of that outline. `flesh`
    and `cover` are the skin's, about the same point where the two are
    placed together and otherwise about the middle of the skin's own
    outline, so that only its width and height mean anything. A lean is
    how far, in degrees, an outline was turned to stand it upright.
    `middle` is where the middle of the hull's outline lay, across and
    up in the region's axes, before either was turned.
    """

    along: float
    length: float
    bone: Array
    flesh: Array
    ring: Array
    cover: Array
    hull_lean: float = 0.0
    skin_lean: float = 0.0
    middle: tuple[float, float] = (0.0, 0.0)

    @property
    def hull(self) -> Array:
        """How far the hull reaches right, up, left and down."""
        return envelope.reach(self.bone, WAYS)

    @property
    def skin(self) -> Array:
        """How far the skin reaches right, up, left and down."""
        return envelope.reach(self.flesh, WAYS)

    @property
    def wide(self) -> float:
        """The skin's width over the hull's."""
        return float((self.skin[RIGHT] + self.skin[LEFT]) / (self.hull[RIGHT] + self.hull[LEFT]))

    @property
    def tall(self) -> float:
        """The skin's height over the hull's."""
        return float((self.skin[UP] + self.skin[DOWN]) / (self.hull[UP] + self.hull[DOWN]))

    @property
    def above(self) -> float:
        """How far the skin reaches above the hull's middle, over how far the hull does."""
        return float(self.skin[UP] / self.hull[UP])

    @property
    def below(self) -> float:
        """How far the skin reaches below the hull's middle, over how far the hull does."""
        return float(self.skin[DOWN] / self.hull[DOWN])

    @property
    def sides_apart(self) -> float:
        """How unlike the skin's two sides are: the difference of their reaches over their sum."""
        return float(abs(self.skin[RIGHT] - self.skin[LEFT]) / (self.skin[RIGHT] + self.skin[LEFT]))


def _span(pieces: Sequence[Solid]) -> tuple[float, float]:
    return (
        min(float(piece.corners[:, 1].min()) for piece in pieces),
        max(float(piece.corners[:, 1].max()) for piece in pieces),
    )


def centred(flat: Array, outward: Array) -> tuple[Array, Array]:
    """Some flat points and the outline round them, both about the middle of that outline."""
    ring = envelope.around(flat, outward)
    middle = envelope.middle(ring)
    return flat - middle, ring - middle


def cut(hulls: Sequence[Solid], skin: Solid, placed: bool, at: int, count: int = SLABS, sides: int = SIDES) -> Slab | None:
    """Slab `at` of `count` across a region's hulls and its skin, or nothing where either has no outline.

    The hulls are in the region's axes. Where `placed`, so is the skin,
    and a slab is one stretch of the region for both: the skin is taken
    about the middle of the hull's outline. Otherwise the skin is in
    axes of its own, its slab is the same share of its own length, and
    it is taken about the middle of its own outline. A slab takes all
    the skin it is given between its two stations, so a skin of the
    whole body must not pass through a region's slabs twice.
    """
    outward = envelope.even(sides)
    low, high = _span(hulls)
    bounds = np.linspace(low, high, count + 1)
    theirs = bounds if placed else np.linspace(*_span([skin]), count + 1)
    bone = np.vstack([between(piece, float(bounds[at]), float(bounds[at + 1])) for piece in hulls])
    flesh = between(skin, float(theirs[at]), float(theirs[at + 1]))
    if len(bone) < 3 or len(flesh) < 3:
        return None
    ring = envelope.around(bone, outward)
    middle = envelope.middle(ring)
    bone, ring = bone - middle, ring - middle
    if placed:
        flesh = flesh - middle
        cover = envelope.around(flesh, outward)
    else:
        flesh, cover = centred(flesh, outward)
    if area(ring) <= 0 or area(cover) <= 0:
        return None
    return Slab(
        (at + 0.5) / count,
        float(bounds[at + 1] - bounds[at]),
        bone,
        flesh,
        ring,
        cover,
        middle=(float(middle[0]), float(middle[1])),
    )


def unlike(flat: Array, lines: int = LINES) -> Array:
    """How unlike its two sides a flat outline is, about each of `lines` lines through its middle.

    Line number m stands m half-turns over `lines` round from across
    towards up. The outline's reach is felt in `lines` directions that
    divide a full turn evenly, and a line pairs each direction with the
    one it mirrors. The answer for a line is the root of the mean
    squared difference between the reaches of a pair, over the mean
    reach. It is 0 for an outline that is the same on both sides of
    that line.
    """
    felt = envelope.reach(flat, envelope.even(lines))
    each = np.arange(lines)
    mirrored = (each[:, None] - 1 - each[None, :]) % lines
    found: Array = np.sqrt(((felt[None, :] - felt[mirrored]) ** 2).mean(axis=1)) / felt.mean()
    return found


def leaning(flat: Array, before: float, lines: int = LINES, window: float = WINDOW, steady: float = STEADY) -> float:
    """The line an outline is most nearly the same on both sides of, near the line `before`.

    Both are in degrees round from across towards up, so 90 stands
    upright. Only lines within `window` degrees of `before` are tried,
    and the answer stays at `before` unless another line is better by
    more than `steady`. A round outline is the same about every line
    and so says nothing, and an oval one is the same about two.
    """
    scores = unlike(flat, lines)
    angles = np.arange(lines) * 180.0 / lines
    apart = np.abs((angles - before + 90.0) % 180.0 - 90.0)
    tried = np.flatnonzero(apart <= window)
    best = int(tried[np.argmin(scores[tried])])
    stay = int(np.argmin(apart))
    return before if scores[stay] - scores[best] <= steady else float(angles[best])


def turned(flat: Array, degrees: float) -> Array:
    """Some flat points turned about the origin, from across towards up."""
    angle = math.radians(degrees)
    spin = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    found: Array = flat @ spin
    return found


def upright(found: Sequence[Slab | None], sides: int = SIDES) -> list[Slab | None]:
    """Stand each slab's two outlines upright, following their lean from the body's end.

    A dead animal's tail lies over on the scanner's bed, more towards
    its tip, and bones that were straightened afterwards need not lean
    as their skin does. An animal is the same on both sides of the plane
    down its middle, so the line a slab's outline is most nearly the
    same on both sides of is taken as its upright. That line is
    followed slab by slab from the body's end, where the tail is held
    upright, so that it is never mistaken for the line across.
    """
    outward = envelope.even(sides)
    out: list[Slab | None] = [None] * len(found)
    hull_line = skin_line = 90.0
    for at in reversed(range(len(found))):
        slab = found[at]
        if slab is None:
            continue
        hull_line = leaning(slab.ring, hull_line)
        skin_line = leaning(slab.cover, skin_line)
        bone, ring = centred(turned(slab.bone, 90.0 - hull_line), outward)
        flesh, cover = centred(turned(slab.flesh, 90.0 - skin_line), outward)
        out[at] = Slab(slab.along, slab.length, bone, flesh, ring, cover, hull_line - 90.0, skin_line - 90.0)
    return out


def cuts(hulls: Sequence[Solid], skin: Solid, placed: bool = True, count: int = SLABS, sides: int = SIDES) -> list[Slab | None]:
    """Every slab of a region, tail end first, with nothing where the hulls or the skin have no outline.

    Where the bones are not placed in the skin, each outline is stood
    upright first. See `cut` and `upright`.
    """
    found = [cut(hulls, skin, placed, at, count, sides) for at in range(count)]
    return found if placed else upright(found, sides)


def slabs(hulls: Sequence[Solid], skin: Solid, placed: bool = True, count: int = SLABS, sides: int = SIDES) -> list[Slab]:
    """The slabs of a region that could be measured, tail end first. See `cuts`."""
    return [slab for slab in cuts(hulls, skin, placed, count, sides) if slab is not None]


def outlines(slab: Slab | None) -> dict[str, Any] | None:
    """The hull's outline and the skin's in one slab, with the hull's half-height as the unit.

    Both are about the hull's middle where the two are placed together.
    Otherwise each is about its own middle, and how one sits on the
    other says nothing.
    """
    if slab is None:
        return None
    unit = 0.5 * float(np.ptp(slab.ring[:, 1]))
    return {
        "along": slab.along,
        "hull": np.round(slab.ring / unit, OUTLINE_PLACES).tolist(),
        "skin": np.round(slab.cover / unit, OUTLINE_PLACES).tolist(),
    }


def spread(values: Sequence[float]) -> dict[str, float]:
    """The middle value of some numbers, the middle half of them and their ends."""
    if not len(values):
        raise ValueError("no slab was measured")
    lower, median, upper = (float(q) for q in np.quantile(np.asarray(values, dtype=float), (0.25, 0.5, 0.75)))
    return {
        "median": median,
        "lower_quartile": lower,
        "upper_quartile": upper,
        "least": float(min(values)),
        "most": float(max(values)),
    }


def third_of(along: float) -> str:
    """Which third of a region a slab lies in."""
    return THIRDS[min(int(along * 3), 2)]


def summed(found: Sequence[Slab], placed: bool, unit: float = 1.0) -> dict[str, Any]:
    """What a region's slabs say: each ratio's middle value and spread, whole and by thirds.

    `unit` is metres for one of the surfaces' own units. `outline_volume`
    is the space inside the skin's outlines over the space inside the
    hull's. A skin's outline has no hollows, so it is a little more than
    the published ratio of the two volumes.
    """
    kinds = ("wide", "tall", "above", "below") if placed else ("wide", "tall")
    out: dict[str, Any] = {"slabs": len(found), "bones_placed_in_skin": placed}
    for kind in kinds:
        out[kind] = spread([getattr(slab, kind) for slab in found])
    out["outline_volume"] = sum(area(slab.cover) * slab.length for slab in found) / sum(
        area(slab.ring) * slab.length for slab in found
    )
    if placed:
        out["sides_apart"] = float(np.median([slab.sides_apart for slab in found]))
    else:
        out["most_lean_deg"] = {
            "hull": max(abs(slab.hull_lean) for slab in found),
            "skin": max(abs(slab.skin_lean) for slab in found),
        }
    out["thirds"] = {
        third: {
            kind: float(np.median([getattr(slab, kind) for slab in found if third_of(slab.along) == third]))
            for kind in kinds
        }
        for third in THIRDS
        if any(third_of(slab.along) == third for slab in found)
    }
    out["by_slab"] = [
        {
            "along": slab.along,
            "hull_width_m": float(slab.hull[RIGHT] + slab.hull[LEFT]) * unit,
            "hull_height_m": float(slab.hull[UP] + slab.hull[DOWN]) * unit,
            **{kind: getattr(slab, kind) for kind in kinds},
            **({} if placed else {"hull_lean_deg": slab.hull_lean, "skin_lean_deg": slab.skin_lean}),
        }
        for slab in found
    ]
    return out


def stood(found: Sequence[Slab | None], sides: int = SIDES) -> list[Slab | None]:
    """Stand each slab upright where the bones lie in the skin: both are turned together, about the hull's middle.

    The line is the skin's, found about the middle of the skin's own
    outline and followed from the body's end as in `upright`. The hull of
    the few bones in one slab is too uneven to give a line of its own.
    """
    outward = envelope.even(sides)
    out: list[Slab | None] = [None] * len(found)
    line = 90.0
    for at in reversed(range(len(found))):
        slab = found[at]
        if slab is None:
            continue
        line = leaning(slab.cover - envelope.middle(slab.cover), line)
        bone, flesh = turned(slab.bone, 90.0 - line), turned(slab.flesh, 90.0 - line)
        ring = envelope.around(bone, outward)
        middle = envelope.middle(ring)
        flesh = flesh - middle
        out[at] = Slab(slab.along, slab.length, bone - middle, flesh, ring - middle, envelope.around(flesh, outward), line - 90.0, line - 90.0)
    return out


def middles(found: Sequence[Slab | None], placed: bool) -> dict[str, float]:
    """The middle value of each ratio over the slabs that could be measured."""
    kinds = ("wide", "tall", "above", "below") if placed else ("wide", "tall")
    kept = [slab for slab in found if slab is not None]
    return {kind: float(np.median([getattr(slab, kind) for slab in kept])) for kind in kinds}


def laid(
    hulls: Sequence[Array], skin: Solid, axes: Array, placed: bool = True, skin_axes: Array | None = None
) -> tuple[list[Solid], Solid]:
    """A region's hulls and its skin in the region's axes, ready to be cut: about the middle of the hulls' points.

    A skin whose bones are not placed in it is laid in axes of its own,
    about the middle of its own points.
    """
    about = np.vstack(hulls).mean(axis=0)
    pieces = [envelope.solid((points - about) @ axes) for points in hulls]
    if placed:
        return pieces, Solid((skin.corners - about) @ axes, skin.edges)
    if skin_axes is None:
        raise ValueError("a skin measured by itself needs axes of its own")
    return pieces, Solid((skin.corners - skin.corners.mean(axis=0)) @ skin_axes, skin.edges)


def region(
    hulls: Sequence[Array],
    skin: Solid,
    axes: Array,
    placed: bool,
    unit: float,
    skin_axes: Array | None = None,
    tried: bool = False,
) -> dict[str, Any]:
    """Measure one region: its hulls' points and its skin, in a common frame or each in its own.

    With `tried`, the region is also measured in `FINER` slabs and, where
    the bones are placed, with every slab stood upright by `stood`, and
    the middle values of both are kept beside the answer.
    """
    pieces, own = laid(hulls, skin, axes, placed, skin_axes)
    every = cuts(pieces, own, placed)
    out = summed([slab for slab in every if slab is not None], placed, unit)
    low, high = _span(pieces)
    out["hull_length_m"] = (high - low) * unit
    out["outlines"] = {name: outlines(every[at]) for name, at in STATIONS}
    if tried:
        out["in_finer_slabs"] = {"slabs": FINER, **middles(cuts(pieces, own, placed, FINER), placed)}
        if placed:
            upright_ = stood(every)
            out["stood_upright"] = {
                **middles(upright_, placed),
                "most_lean_deg": max(abs(slab.skin_lean) for slab in upright_ if slab is not None),
            }
    return out


# --- the living animal -------------------------------------------------------


def read_surface(text: str) -> tuple[Array, NDArray[np.int64]]:
    """The points and triangles of an OBJ file that holds one surface.

    Only `v` and `f` lines are read. A face of more than three corners is
    fanned from its first. A face may count its points from the start of
    the file or, with a negative number, back from those read so far.
    """
    points: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        if line.startswith("v "):
            x, y, z = line.split()[1:4]
            points.append((float(x), float(y), float(z)))
        elif line.startswith("f "):
            corners = []
            for cell in line.split()[1:]:
                number = int(cell.split("/")[0])
                number = number - 1 if number > 0 else len(points) + number
                if not 0 <= number < len(points):
                    raise ValueError("a face names a point that is not there")
                corners.append(number)
            faces.extend((corners[0], corners[at], corners[at + 1]) for at in range(1, len(corners) - 1))
    return np.asarray(points, dtype=float).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def _held(work: Path | None, name: str, archive: zipfile.ZipFile) -> tuple[Array, NDArray[np.int64]]:
    """One surface of the archive, kept as arrays in `work` so that a second run need not read it again."""
    kept = None if work is None else work / (name.replace("/", "_") + ".npz")
    if kept is not None and kept.exists():
        with np.load(kept) as saved:
            return saved["points"], saved["faces"]
    info = archive.getinfo(name)
    if info.file_size > LARGEST:
        raise ValueError(f"{name} claims {info.file_size} bytes")
    points, faces = read_surface(archive.read(info).decode("utf-8", "replace"))
    if kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        np.savez(kept, points=points, faces=faces)
    return points, faces


def gathered(pieces: Sequence[tuple[Array, NDArray[np.int64]]]) -> tuple[Array, NDArray[np.int64]]:
    """Several surfaces as one: their points one after another, and their triangles renumbered to match."""
    points, faces, before = [], [], 0
    for own, triangles in pieces:
        points.append(own)
        faces.append(triangles + before)
        before += len(own)
    return np.vstack(points), np.vstack(faces)


def body_axes(trunk: Array, head: Array, side: Array, side_is_right: bool) -> tuple[Array, Array, Array]:
    """A scanned animal's own axes: along towards its head, across to its right, and up.

    The scan's axes are not taken on trust. Along is the way the trunk's
    bones are spread widest, turned to point at `head`. Across is
    whichever of the two other ways they are spread points more nearly
    at the limbs of one side, turned to the animal's right. A deep body
    is spread wider from back to belly than from side to side, so the
    second widest way cannot be taken for across. Up is square to both.
    """
    middle = trunk.mean(axis=0)
    _, _, turns = np.linalg.svd(trunk - middle, full_matrices=False)
    out = side - middle
    fore = towards(turns[0], head - middle)
    minor = turns[1] if abs(float(turns[1] @ out)) >= abs(float(turns[2] @ out)) else turns[2]
    across = towards(minor, out if side_is_right else -out)
    return fore, across, np.cross(across, fore)


def _axes_of(archive: zipfile.ZipFile, scan: Scan, work: Path | None) -> tuple[Array, Array, Array]:
    def points_of(names: Sequence[str]) -> Array:
        return np.vstack([_held(work, name, archive)[0] for name in names])

    return body_axes(
        points_of([scan.trunk]),
        points_of(scan.head).mean(axis=0),
        points_of(scan.side).mean(axis=0),
        scan.side_is_right,
    )


def _part_of(
    archive: zipfile.ZipFile, part: Part, work: Path | None, fore: Array, up: Array
) -> tuple[list[Array], list[tuple[Array, NDArray[np.int64]]], Solid, Array, Array | None]:
    """One region as the archive has it: its hulls, its skin's pieces, its skin as one, its axes and its skin's own."""
    hulls = [_held(work, name, archive)[0] * part.hull_unit for name in part.hulls]
    pieces = [_held(work, name, archive) for name in part.skins]
    points, faces = gathered(pieces)
    every = np.vstack(hulls)
    if part.placed:
        return hulls, pieces, mesh(points, faces), frame(towards(leading(every), fore), up), None
    axes = frame(thick_end_first(every, leading(every)), up)
    return hulls, pieces, mesh(points, faces), axes, frame(thick_end_first(points, leading(points)), up)


def scan_slabs(path: Path, scan: Scan, name: str, work: Path | None = None, count: int = SLABS) -> list[Slab | None]:
    """Every slab of one region of a scanned animal, tail end first, in the scan's own unit. See `cuts`."""
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != scan.sha256:
        raise ValueError(f"{path.name} has SHA-256 {found}, expected {scan.sha256}")
    part = next((part for part in scan.parts if part.name == name), None)
    if part is None:
        raise ValueError(f"{scan.label} has no region {name}")
    with zipfile.ZipFile(path) as archive:
        fore, _, up = _axes_of(archive, scan, work)
        hulls, _, skin, axes, own = _part_of(archive, part, work, fore, up)
    return cuts(*laid(hulls, skin, axes, part.placed, own), part.placed, count)


def scanned(
    path: Path,
    scan: Scan,
    table: source.Table | None = None,
    work: Path | None = None,
    tried: bool = False,
) -> dict[str, Any]:
    """Measure one scanned animal's regions, and check the reading against the published table.

    A region's skin may come in several closed pieces, which are cut as
    one. See `body_axes` for the animal's axes and `region` for `tried`.
    """
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != scan.sha256:
        raise ValueError(f"{path.name} has SHA-256 {found}, expected {scan.sha256}")
    published = None
    if table is not None:
        published = next((animal for animal in table.animals if animal.name == scan.table), None)
        if published is None:
            raise ValueError(f"the table has no {scan.table}")
    out: dict[str, Any] = {"archive_sha256": found, "regions": {}, "checks": {}}
    with zipfile.ZipFile(path) as archive:
        fore, across, up = _axes_of(archive, scan, work)
        out["axes_in_the_scan"] = {"along": fore.tolist(), "across": across.tolist(), "up": up.tolist()}
        for part in scan.parts:
            hulls, pieces, skin, axes, own = _part_of(archive, part, work, fore, up)
            every = np.vstack(hulls)
            out["regions"][part.name] = region(hulls, skin, axes, part.placed, scan.unit, own, tried)
            cubic = scan.unit**3
            check = {
                "hull_m3": sum(float(ConvexHull(piece).volume) for piece in hulls) * cubic,
                "one_hull_m3": float(ConvexHull(every).volume) * cubic,
                "skin_m3": sum(abs(surface.enclosed(own_points, triangles.tolist())) for own_points, triangles in pieces) * cubic,
            }
            if published is not None:
                check["published_hull_m3"] = published.hull[part.name]
                check["published_skin_m3"] = published.skin[part.name]
                check["published_ratio"] = published.skin[part.name] / published.hull[part.name]
            out["checks"][part.name] = check
    return out


def alligator(
    path: Path,
    table: source.Table | None = None,
    work: Path | None = None,
    expected: str = ALLIGATOR_SHA256,
) -> dict[str, Any]:
    """Measure the scanned alligator's neck, trunk and tail, as the first study did. See `scanned`."""
    return scanned(path, replace(ALLIGATOR, sha256=expected), table, work)


# --- the fossil's skins ------------------------------------------------------


def fossil(path: Path) -> dict[str, Any]:
    """Measure one animal of the Blender study from the arrays `tools/rex_skins.py` wrote for it.

    The skin and the hulls are in metres and stand as the study has them,
    with Z up. A triangle of the skin is the body's own if each of its
    corners is.
    """
    with np.load(path) as held:
        points, faces, share, head = held["skin"], held["faces"], held["share"], held["head"]
        hulls = {name[5:]: held[name] for name in held.files if name.startswith("hull ")}
    skins = {least: mesh(points, faces[(share >= least)[faces].all(axis=1)]) for least in SHARES}
    out: dict[str, Any] = {
        "skin_points": len(points),
        "points_of_the_body": int((share >= OWN).sum()),
        "regions": {},
    }
    for name, parts in FOSSIL:
        pieces = [hulls[part] for part in parts]
        every = np.vstack(pieces)
        axes = frame(towards(leading(every), head - every.mean(axis=0)), np.array([0.0, 0.0, 1.0]))
        found = region(pieces, skins[OWN], axes, True, 1.0)
        about = every.mean(axis=0)
        solids = [envelope.solid((piece - about) @ axes) for piece in pieces]
        found["by_share"] = {}
        for least, skin in skins.items():
            cutting = slabs(solids, Solid((skin.corners - about) @ axes, skin.edges))
            found["by_share"][f"{least:g}"] = {
                kind: float(np.median([getattr(slab, kind) for slab in cutting])) for kind in ("wide", "tall", "above", "below")
            }
        out["regions"][name] = found
    return out


def fossil_slabs(path: Path, name: str, least: float = OWN, count: int = SLABS) -> list[Slab | None]:
    """Every slab of one region of an animal of the Blender study, tail end first, in metres.

    The skin is the body's own by `least` of its weight, as in `fossil`.
    """
    with np.load(path) as held:
        points, faces, share, head = held["skin"], held["faces"], held["share"], held["head"]
        hulls = {key[5:]: held[key] for key in held.files if key.startswith("hull ")}
    parts = dict(FOSSIL).get(name)
    if parts is None:
        raise ValueError(f"the study has no region {name}")
    pieces = [hulls[part] for part in parts]
    every = np.vstack(pieces)
    axes = frame(towards(leading(every), head - every.mean(axis=0)), np.array([0.0, 0.0, 1.0]))
    skin = mesh(points, faces[(share >= least)[faces].all(axis=1)])
    return cuts(*laid(pieces, skin, axes), True, count)


# --- the study ---------------------------------------------------------------


def rounded(value: Any) -> Any:
    """Every number of a nested record kept to `FIGURES` figures."""
    if isinstance(value, dict):
        return {key: rounded(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [rounded(inner) for inner in value]
    if isinstance(value, float):
        return float(f"{value:.{FIGURES}g}")
    return value


def differences(saved: Any, made: Any, where: str = "") -> list[str]:
    """Where two nested records disagree by more than `AGREE` of a number's size, and by more than `TINY`."""
    if isinstance(saved, dict) and isinstance(made, dict):
        out = [f"{where}/{key}: only in one" for key in saved.keys() ^ made.keys()]
        for key in saved.keys() & made.keys():
            out.extend(differences(saved[key], made[key], f"{where}/{key}"))
        return out
    if isinstance(saved, list) and isinstance(made, list):
        if len(saved) != len(made):
            return [f"{where}: {len(saved)} against {len(made)}"]
        return [line for at, pair in enumerate(zip(saved, made, strict=True)) for line in differences(*pair, f"{where}/{at}")]
    if isinstance(saved, bool) or isinstance(made, bool) or not isinstance(saved, int | float) or not isinstance(made, int | float):
        return [] if saved == made else [f"{where}: {saved!r} against {made!r}"]
    return [] if abs(saved - made) <= max(AGREE * max(abs(saved), abs(made)), TINY) else [f"{where}: {saved} against {made}"]


def build(archive: Path, tables: Path | None, skins: Path | None, work: Path | None) -> dict[str, Any]:
    """Everything the study measures: the alligator, then each animal of the Blender study."""
    table = None if tables is None else source.table(tables)
    results: dict[str, Any] = {
        "about": {
            "wide": "the skin's width in a slab over the width of the hull of its bones there",
            "tall": "the skin's height in a slab over the hull's",
            "above": "how far the skin reaches above the middle of the hull's outline over how far the hull does. Only where the bones are placed in the skin",
            "below": "the same, below",
            "outline_volume": "the space inside the skin's outlines over the space inside the hull's. An outline has no hollows",
            "along": "a slab's middle as a share of the hull's length, 0 at the tail end and 1 at the head end",
            "thirds": "the middle value of each ratio in the third of the region nearest the tail, the middle third and the third nearest the head",
            "outlines": "the hull's outline and the skin's in one slab of each third, across then up, with the hull's half-height there as the unit",
            "sides_apart": "the middle slab's difference between the skin's reach to the right and to the left, over their sum",
            "by_share": f"the middle value of each ratio if a point of the skin is the body's own at this share of its weight on the bones of the spine, head and tail. Every other number is at {OWN:g}",
            "lean": "where the bones are not placed in the skin, how many degrees a slab's outline was turned to stand it upright, counted from across towards up",
            "slabs_a_region": SLABS,
            "sides_of_an_outline": SIDES,
        },
        "alligator": alligator(archive, table, work),
    }
    if table is not None:
        results["tables_sha256"] = source.SHA256
    if skins is not None:
        listed = json.loads((skins / "skins.json").read_text(encoding="utf-8"))
        results["study"] = {key: listed[key] for key in ("study", "study_sha256", "blender") if key in listed}
        results["animals"] = {}
        for animal in listed["animals"]:
            results["animals"][animal["key"]] = {"label": animal["label"], **fossil(skins / animal["file"])}
    made: dict[str, Any] = rounded(results)
    return made


def dump(value: Any, depth: int = 0) -> str:
    """JSON with one line for each innermost record, so that a slab reads as a row."""
    if isinstance(value, dict) and any(isinstance(inner, dict | list) for inner in value.values()):
        pad = " " * (depth + 1)
        rows = (f"{pad}{json.dumps(key)}: {dump(inner, depth + 1)}" for key, inner in value.items())
        return "{\n" + ",\n".join(rows) + "\n" + " " * depth + "}"
    if isinstance(value, list) and value and all(isinstance(inner, dict) for inner in value):
        pad = " " * (depth + 1)
        return "[\n" + ",\n".join(pad + json.dumps(inner, ensure_ascii=False) for inner in value) + "\n" + " " * depth + "]"
    return json.dumps(value, ensure_ascii=False)


def main() -> None:
    from bodyvolume import direction_chart

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="Alligator.zip of Macaulay et al.")
    parser.add_argument("--tables", type=Path, help="Macaulay et al. code ZIP, to check the reading against")
    parser.add_argument("--skins", type=Path, help="folder that tools/rex_skins.py wrote")
    parser.add_argument("--work", type=Path, help="folder to keep the archive's surfaces in as arrays")
    parser.add_argument("--out", type=Path, help="folder for results.json and the two pictures")
    parser.add_argument("--verify", action="store_true", help="measure again and compare with the saved numbers")
    args = parser.parse_args()
    results = build(args.archive, args.tables, args.skins, args.work)
    for name, found in results["alligator"]["regions"].items():
        print(f"alligator {name}: wide {found['wide']['median']:.2f}, tall {found['tall']['median']:.2f}")
    for key, animal in results.get("animals", {}).items():
        for name, found in animal["regions"].items():
            print(f"{key} {name}: wide {found['wide']['median']:.2f}, tall {found['tall']['median']:.2f}")
    if args.out is None:
        return
    saved = args.out / "results.json"
    if args.verify:
        apart = differences(json.loads(saved.read_text(encoding="utf-8")), results)
        if apart:
            raise SystemExit("the numbers differ from results.json:\n  " + "\n  ".join(apart[:20]))
        print(f"the numbers agree with {saved}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    saved.write_text(dump(results) + "\n", encoding="utf-8")
    for name, drawn in direction_chart.figures(results).items():
        (args.out / name).write_text(drawn, encoding="utf-8")
    print(f"wrote {saved}")


if __name__ == "__main__":
    main()
