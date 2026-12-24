"""Body-region hulls of a published skeleton, and a body estimated from them.

A fossil skeleton is published as named convex hulls, sometimes several to a
body region. This module reads them, forms the hull of each region of the
factor table, applies rules from `estimate` and builds the expanded shape
that MuSkeMo draws for a factor.

Only `member` touches a file. It reads one archive in memory after checking
its SHA-256 and unpacks nothing. The hulls are treated as untrusted text.
"""

import hashlib
import io
import itertools
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from bodyvolume.estimate import COPIES, REGIONS, Array

# Theropods.zip of Dempsey et al., "Dinosaur Convex Hull Volumes", Figshare
# 27283401 version 2, CC BY 4.0. https://doi.org/10.6084/m9.figshare.27283401
THEROPODS_SHA256 = "6f9b606b7fa0a29cf510748528067bafe5aef5e8ddce9e7b832651502e46302a"
LARGEST = 50_000_000

# How that dataset names its hulls, lower case with any number removed, and
# the region of Macaulay et al. 2023 whose factor applies. The spellings are
# the dataset's own.
DEMPSEY_PARTS = {
    "head": "Head",
    "neck": "Neck",
    "torso": "Torso",
    "tail": "Tail",
    "upperarm": "Humeral",
    "forearm": "Forearm",
    "forearn": "Forearm",
    "lowerarm": "Forearm",
    "wrist": "Hand",
    "md": "Hand",
    "manus": "Hand",
    "thigh": "Thigh",
    "shank": "Shank",
    "mt": "MT",
    "pd": "Pes",
}


@dataclass(frozen=True)
class Part:
    """One named object of an OBJ file: the points its faces use, and the faces."""

    name: str
    points: Array
    faces: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Region:
    """The published hulls of one body region and three ways to total them.

    `one_hull` wraps every point of the region in a single hull. `each_piece`
    sums one hull per separate published surface, of which a named part can
    hold several. `as_given` is the volume those surfaces enclose, which is
    the same number when every one of them is convex.
    """

    name: str
    parts: tuple[str, ...]
    pieces: tuple[Array, ...]
    points: Array
    one_hull: float
    each_piece: float
    as_given: float


def member(path: Path, name: str) -> str:
    """Text of one file in an archive that has the expected checksum."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != THEROPODS_SHA256:
        raise ValueError(
            f"{path.name} has SHA-256 {found}, expected {THEROPODS_SHA256}"
        )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.getinfo(name)
        if info.file_size > LARGEST:
            raise ValueError(f"{name} claims {info.file_size} bytes")
        return archive.read(info).decode("utf-8")


def read_obj(text: str) -> dict[str, Part]:
    """The named objects of an OBJ file. Only `v`, `o`, `g` and `f` lines are read.

    A face may count its vertices from the start of the file or, with a
    negative number, back from the vertices read so far.
    """
    vertices: list[tuple[float, float, float]] = []
    faces: dict[str, list[tuple[int, ...]]] = {}
    current: str | None = None
    for line in text.splitlines():
        kind, _, rest = line.strip().partition(" ")
        if kind == "v":
            x, y, z = (float(cell) for cell in rest.split()[:3])
            vertices.append((x, y, z))
        elif kind in ("o", "g"):
            current = rest.strip()
            if current in faces:
                raise ValueError(f"two objects are named {current!r}")
            faces[current] = []
        elif kind == "f":
            if current is None:
                raise ValueError("a face comes before any object name")
            corners = []
            for cell in rest.split():
                index = int(cell.split("/")[0])
                index = index - 1 if index > 0 else len(vertices) + index
                if not 0 <= index < len(vertices):
                    raise ValueError(f"a face of {current!r} names a missing vertex")
                corners.append(index)
            faces[current].append(tuple(corners))
    everything = np.asarray(vertices, dtype=float).reshape(-1, 3)
    parts = {}
    for name, listed in faces.items():
        if not listed:
            continue
        used = sorted({index for face in listed for index in face})
        place = {index: i for i, index in enumerate(used)}
        parts[name] = Part(
            name,
            everything[used],
            tuple(tuple(place[index] for index in face) for face in listed),
        )
    return parts


def hull_volume(points: Array) -> float:
    """Volume of the convex hull of some points. Flat or too few points give 0."""
    if len(points) < 4:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def enclosed_volume(part: Part) -> float:
    """Volume the part's own faces enclose, each face fanned into triangles."""
    total = 0.0
    for face in part.faces:
        first = part.points[face[0]]
        for a, b in itertools.pairwise(face[1:]):
            total += float(np.dot(first, np.cross(part.points[a], part.points[b])))
    return abs(total) / 6.0


def centre_of_volume(points: Array) -> Array:
    """Centre of volume of the convex hull of some points."""
    hull = ConvexHull(points)
    inside = points[hull.vertices].mean(axis=0)
    centre, volume = np.zeros(3), 0.0
    for a, b, c in points[hull.simplices]:
        piece = abs(float(np.dot(a - inside, np.cross(b - inside, c - inside)))) / 6.0
        centre += piece * (a + b + c + inside) / 4.0
        volume += piece
    return centre / volume


def region_of(name: str, naming: Mapping[str, str] = DEMPSEY_PARTS) -> str:
    """The factor-table region a published part belongs to."""
    stem = re.sub(r"[\d_.]+$", "", name.strip()).lower()
    if stem not in naming:
        raise ValueError(f"no region is known for the part {name!r}")
    return naming[stem]


def pieces(part: Part) -> list[Array]:
    """The separate surfaces of one part, as the points of each with a volume.

    Points at the same place count as one, so a surface written without
    shared vertices still holds together.
    """
    _, same = np.unique(np.round(part.points, 7), axis=0, return_inverse=True)
    same = same.ravel()
    parent = list(range(int(same.max()) + 1))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for face in part.faces:
        first = root(int(same[face[0]]))
        for index in face[1:]:
            parent[root(int(same[index]))] = first
    roots = np.array([root(int(index)) for index in same])
    found = [part.points[roots == r] for r in dict.fromkeys(roots.tolist())]
    return [points for points in found if hull_volume(points) > 0]


def regions(
    parts: Mapping[str, Part], naming: Mapping[str, str] = DEMPSEY_PARTS
) -> dict[str, Region]:
    """Group the published parts by region, in the factor table's order."""
    grouped: dict[str, list[Part]] = {}
    for name in sorted(parts):
        grouped.setdefault(region_of(name, naming), []).append(parts[name])
    out = {}
    for name in REGIONS:
        if name not in grouped:
            continue
        found = grouped[name]
        points = np.vstack([part.points for part in found])
        apart = tuple(piece for part in found for piece in pieces(part))
        out[name] = Region(
            name,
            tuple(part.name for part in found),
            apart,
            points,
            hull_volume(points),
            sum(hull_volume(piece) for piece in apart),
            sum(enclosed_volume(part) for part in found),
        )
    return out


def points_of(parts: Mapping[str, Part]) -> Array:
    """Every point of every part, to measure the skeleton's extent."""
    return np.vstack([part.points for part in parts.values()])


def whole(volumes: Mapping[str, float], leave_out: Sequence[str] = ()) -> float:
    """Whole body from one side's regions, with the paired limbs counted twice."""
    return sum(
        COPIES[region] * volume
        for region, volume in volumes.items()
        if region not in leave_out
    )


def long_axis(points: Array) -> int:
    """0 if the hull is longer fore and aft than it is tall, else 1.

    The skeletons stand with X fore and aft, Y up and Z across the body.
    """
    spread = points.max(axis=0) - points.min(axis=0)
    return 0 if spread[0] >= spread[1] else 1


def expand(points: Array, factor: float, keep: int) -> Array:
    """Grow a hull's volume by `factor` without changing its length along `keep`.

    This is the rule MuSkeMo's "Expand convex hulls" uses: scale the other two
    directions by the square root of the factor about the centre of volume.
    """
    if factor <= 0:
        raise ValueError("a volume factor must be positive")
    scale = np.full(3, math.sqrt(factor))
    scale[keep] = 1.0
    centre = centre_of_volume(points)
    grown: Array = centre + (points - centre) * scale
    return grown


def mirrored(points: Array) -> Array:
    """The other side's copy of a limb: the same points with Z reversed."""
    return points * np.array([1.0, 1.0, -1.0])


def greatest_length(points: Array) -> float:
    """The largest distance between two of some points, however they are posed."""
    corners = points[ConvexHull(points).vertices]
    return float(pdist(corners).max())


def hull_mesh(points: Array) -> tuple[Array, list[tuple[int, ...]]]:
    """The convex hull of some points as corners and triangles that face outward."""
    hull = ConvexHull(points)
    place = {int(index): i for i, index in enumerate(hull.vertices)}
    faces = []
    for simplex, equation in zip(hull.simplices, hull.equations, strict=True):
        a, b, c = (points[index] for index in simplex)
        order = [place[int(index)] for index in simplex]
        if float(np.dot(np.cross(b - a, c - a), equation[:3])) < 0:
            order.reverse()
        faces.append(tuple(order))
    return points[hull.vertices], faces


def obj_text(shapes: Mapping[str, Array]) -> str:
    """An OBJ file with the convex hull of each named set of points, faces outward."""
    lines, offset = ["# Convex hulls written by Palaeo Reconstructions"], 1
    for name, points in shapes.items():
        corners, faces = hull_mesh(points)
        lines.append(f"o {name}")
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in corners]
        lines += ["f " + " ".join(str(i + offset) for i in face) for face in faces]
        offset += len(corners)
    return "\n".join(lines) + "\n"


def triangles(faces: Sequence[Sequence[int]]) -> NDArray[np.int64]:
    """Every face fanned into triangles, keeping its winding."""
    return np.array(
        [(face[0], a, b) for face in faces for a, b in itertools.pairwise(face[1:])],
        dtype=np.int64,
    ).reshape(-1, 3)


def section_areas(
    points: Array, faces: Sequence[Sequence[int]], axis: int, stations: Array
) -> Array:
    """Area of the cut through a closed surface at each station along one axis.

    Each cut triangle gives one edge of the cut's outline. Summed round the
    outline, the edges give the enclosed area. The surface must be closed and
    wound one way; holes inside it are subtracted. A station that passes
    exactly through a vertex is nudged off it.
    """
    corners = points[triangles(faces)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    u, v = (a for a in range(3) if a != axis)
    along = np.zeros(3)
    along[axis] = 1.0
    span = float(np.ptp(points[:, axis])) or 1.0
    out = np.zeros(len(stations))
    for row, station in enumerate(stations):
        side = corners[:, :, axis] - station
        if np.any(side == 0):
            side = side - span * 1e-9
        cut = (side.min(axis=1) < 0) & (side.max(axis=1) > 0)
        ends = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            crosses = side[cut, i] * side[cut, j] < 0
            share = side[cut, i] / np.where(crosses, side[cut, i] - side[cut, j], 1.0)
            where = corners[cut, i] + share[:, None] * (
                corners[cut, j] - corners[cut, i]
            )
            ends.append(np.where(crosses[:, None], where, np.nan))
        met = np.stack(ends, axis=1)
        order = np.argsort(np.isnan(met[:, :, 0]), axis=1, kind="stable")
        met = np.take_along_axis(met, order[:, :, None], axis=1)
        start, end = met[:, 0], met[:, 1]
        # Walk each edge with the solid on its left.
        backward = np.einsum("ij,ij->i", end - start, np.cross(along, normal[cut])) < 0
        start, end = (
            np.where(backward[:, None], end, start),
            np.where(backward[:, None], start, end),
        )
        out[row] = abs(
            0.5 * float(np.sum(start[:, u] * end[:, v] - end[:, u] * start[:, v]))
        )
    return out
