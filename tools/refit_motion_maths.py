"""The arithmetic of checking a refitted skin in motion.

The refits fit a skin to its bones with the rig at rest.
`tools/rex_motion.py` plays the clips and asks Blender, frame by frame,
which triangles of the skin pass through which. This is what is worked out
from those answers. No Blender in it.

`region_of` names the part of the body a bone belongs to, and `owners` the
part that holds each triangle most. `ordered` is a list of crossing pairs
with each pair once. `touched` is how many triangles are in some pair,
`fresh` how many pairs another skin does not have, and `kinds` how many
pairs lie within each part of the body and between each two, with a limb
through its fellow told from a limb through itself. `over` sums
up a number followed through a clip: its least, its most, its mean and the
frame of its most. `opened` is how far points that lie in one place at
rest have come apart.

A skin that passes through itself holds some space more than once, and the
sum that says what a closed skin holds counts that space once for each
time. `layered` says how much: it sends straight lines through the skin a
step apart and follows along each how many times the skin has been entered
and not yet left, which is the winding number of the skin about each point
of the line (Jacobson, Kavan and Sorkine-Hornung 2013).
"""

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]
Pairs = npt.NDArray[np.int64]


def region_of(bone: str, table: Mapping[str, Sequence[str]], paired: Sequence[str] = (), sides: Sequence[str] = ("L", "R")) -> str:
    """The part of the body a bone belongs to: `other` where the table has none.

    A part that comes in a left and a right has its side after its name,
    where the bone's name ends in one.
    """
    found = next((region for region, starts in table.items() if bone.startswith(tuple(starts))), "other")
    end = bone.rsplit(".", 1)[-1]
    return f"{found} {end}" if found in paired and "." in bone and end in sides else found


def owners(shares: Array, faces: Faces, regions: Sequence[str]) -> tuple[list[str], Faces]:
    """The parts of the body in order, and for each triangle the part that holds its three corners most.

    `shares` has a row for each point and a column for each bone, and
    `regions` names each column's part.
    """
    names = sorted(set(regions))
    if shares.shape[1] != len(regions):
        raise ValueError("there must be a part of the body for every column of shares")
    column = np.array([names.index(region) for region in regions], dtype=np.int64)
    by_part = np.zeros((len(shares), len(names)))
    np.add.at(by_part.T, column, shares.T)
    most: Faces = np.asarray(by_part[faces].sum(axis=1).argmax(axis=1), dtype=np.int64)
    return names, most


def ordered(pairs: Sequence[tuple[int, int]] | Pairs) -> Pairs:
    """Each pair of different triangles once, the lower first, in order."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    found = np.sort(found[found[:, 0] != found[:, 1]], axis=1)
    out: Pairs = np.unique(found, axis=0) if len(found) else found
    return out


def touched(pairs: Pairs) -> int:
    """How many triangles are in some pair."""
    return len(np.unique(pairs))


def fresh(pairs: Pairs, others: Pairs) -> int:
    """How many of some pairs are not among some others. Both must be `ordered`."""
    had = {(int(a), int(b)) for a, b in others}
    return sum((int(a), int(b)) not in had for a, b in pairs)


def kinds(pairs: Pairs, owner: Faces, names: Sequence[str], sides: Sequence[str] = ("L", "R")) -> dict[str, int]:
    """How many pairs lie within each part of the body and between each two, the most first.

    A part's side is left out of the name, so a left thigh with the trunk
    and a right thigh with the trunk are one kind. A pair with a triangle
    on each side of the body is a kind of its own, `left with right`: a
    limb through its fellow and not through itself.
    """

    def sided(name: str) -> tuple[str, str]:
        part, _, side = name.rpartition(" ")
        return (part, side) if part and side in sides else (name, "")

    counted: dict[str, int] = {}
    for a, b in pairs:
        (first, one), (second, other) = sorted((sided(names[int(owner[a])]), sided(names[int(owner[b])])))
        kind = first if first == second else f"{first} × {second}"
        if one and other and one != other:
            kind += " · left with right"
        counted[kind] = counted.get(kind, 0) + 1
    return dict(sorted(counted.items(), key=lambda item: (-item[1], item[0])))


def over(series: Sequence[float]) -> dict[str, float | int]:
    """A number followed through a clip: its least, its most, its mean and the first frame of its most."""
    if not len(series):
        raise ValueError("a clip must have a frame")
    values = np.asarray(series, dtype=np.float64)
    return {"least": float(values.min()), "most": float(values.max()), "mean": float(values.mean()), "at_most": int(values.argmax())}


def opened(points: Array, place: Faces) -> float:
    """The farthest that points which lie in one place at rest have come from each other's middle."""
    count = int(place.max()) + 1
    together = np.bincount(place, minlength=count).astype(np.float64)
    middle = np.zeros((count, 3))
    np.add.at(middle, place, points)
    middle /= together[:, None]
    return float(np.linalg.norm(points - middle[place], axis=1).max())


def layered(points: Array, faces: Faces, step: float, along: int = 0, shift: tuple[float, float] = (0.37, 0.61)) -> dict[str, float | int]:
    """How much space a closed skin covers, and how much of it more than once.

    Straight lines a step apart are sent through the skin along one axis.
    Each crossing of a triangle takes a line into the skin or out of it,
    and between two crossings the line is inside the skin as many times
    as it has gone in and not come out. The lengths are summed and each
    line stands for a step by a step of space.

    `covered` is the space inside the skin at all. `again` is the space
    inside it more than once, counted once for each further time, and
    `inside_out` the space the skin is turned inside out round. `whole`
    is `covered` and `again` less `inside_out`, which is what `enclosed`
    says of a closed skin. `lines` is how many lines met the skin and
    `open` how many of them went in more often than they came out, or
    the other way: none where the skin is closed. Those are left out of
    the sums. The lines are shifted by part of a step so that none runs
    along the edges of a shape with round numbers for corners.
    """
    if step <= 0:
        raise ValueError("the lines must be some way apart")
    nothing: dict[str, float | int] = {"whole": 0.0, "covered": 0.0, "again": 0.0, "inside_out": 0.0, "lines": 0, "open": 0}
    across = [axis for axis in range(3) if axis != along]
    corners = points[faces]
    flat, deep = corners[:, :, across], corners[:, :, along]
    first, second = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    doubled = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    # A triangle edge on to the lines is crossed by none of them.
    seen = doubled != 0
    if not seen.any():
        return nothing
    flat, deep, first, second, doubled = flat[seen], deep[seen], first[seen], second[seen], doubled[seen]
    start = flat.min(axis=(0, 1))
    moved = np.asarray(shift, dtype=np.float64)
    place = (flat - start) / step - moved
    low = np.ceil(place.min(axis=1)).astype(np.int64)
    wide = np.floor(place.max(axis=1)).astype(np.int64) - low + 1
    rows = int((low[:, 1] + wide[:, 1]).max()) + 1
    cells, depths, ways = [], [], []
    for right in range(int(wide[:, 0].max())):
        some = np.flatnonzero(wide[:, 0] > right)
        for up in range(int(wide[some, 1].max())):
            mine = some[wide[some, 1] > up]
            column, row = low[mine, 0] + right, low[mine, 1] + up
            at = start + (np.stack([column, row], axis=1) + moved) * step - flat[mine, 0]
            b = (at[:, 0] * second[mine, 1] - at[:, 1] * second[mine, 0]) / doubled[mine]
            c = (first[mine, 0] * at[:, 1] - first[mine, 1] * at[:, 0]) / doubled[mine]
            inside = (b >= 0) & (c >= 0) & (b + c <= 1)
            mine, b, c = mine[inside], b[inside], c[inside]
            cells.append(column[inside] * rows + row[inside])
            depths.append(deep[mine, 0] + b * (deep[mine, 1] - deep[mine, 0]) + c * (deep[mine, 2] - deep[mine, 0]))
            ways.append(np.sign(doubled[mine]))
    cell, depth, way = np.concatenate(cells), np.concatenate(depths), np.concatenate(ways)
    if not len(cell):
        return nothing
    order = np.lexsort((depth, cell))
    cell, depth, way = cell[order], depth[order], way[order]
    begins = np.flatnonzero(np.concatenate([[True], cell[1:] != cell[:-1]]))
    ends = np.concatenate([begins[1:], [len(cell)]]) - 1
    counts = ends - begins + 1
    running = np.cumsum(way)
    # How many times a line is inside the skin after each of its crossings.
    layers = running - np.repeat(running[begins] - way[begins], counts)
    left = layers[ends]
    shut = np.repeat(left == 0, counts)
    length = np.concatenate([np.where(cell[1:] == cell[:-1], depth[1:] - depth[:-1], 0.0), [0.0]])
    layers, length = layers[shut], length[shut]
    # Whichever way the faces are wound, the skin as a whole is the right way out.
    if float((layers * length).sum()) < 0:
        layers = -layers
    each = step * step
    return {
        "whole": float((layers * length).sum()) * each,
        "covered": float(length[layers >= 1].sum()) * each,
        "again": float((np.maximum(layers - 1, 0) * length).sum()) * each,
        "inside_out": float((np.maximum(-layers, 0) * length).sum()) * each,
        "lines": len(begins),
        "open": int((left != 0).sum()),
    }
