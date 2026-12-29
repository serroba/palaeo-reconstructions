"""Round a coarse skin by cutting its triangles smaller and drawing its points together, as Loop's subdivision does.

A skin made of large triangles shows them along its outline, however softly
it is shaded: the outline is a row of straight lines. Loop's scheme cuts
every triangle into four and moves the points towards their neighbours, so
that round after round the net nears a smooth surface. A new point on a side
lies three parts at the side's middle and one part between the two corners
across from it. An old point is drawn to its neighbours by a weight that
depends on how many it has. The numbers are those of `subdivide_loop` in
trimesh, and the tests hold this module to that one.

Three things are added for a skin that should not be rounded all over.

**What is held.** A side is cut only if both of its ends may be rounded. So a
triangle has all of its sides cut, or one, or none, and one with a single side
cut falls in two, which leaves no gap. A point moves only if every side that
meets in it is cut, so the net stays whole and what is held stays as it was.

**Tips.** Loop's scheme shortens whatever ends in a point. The corners of the
triangles that meet in a point of a flat net add up to a full turn, and those
at the tip of a claw to far less, so a point with less than some angle about
it stays where it is.

**What the points know.** Whatever is written for each point, such as which
bones hold it, is mixed by the same weights as its place. The weights are
never below nothing and add up to one, so shares stay shares.

The module knows of no animal and reads no file. It needs NumPy alone, so
Blender can use it too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Faces = NDArray[np.int64]
Flags = NDArray[np.bool_]

# Where a triangle's three corners and the middles of its three sides lie, by how near each is to the corners. Side k lies across from corner k.
PLACES: Array = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)


@dataclass(frozen=True)
class Net:
    """A skin of triangles, and how it comes from the one it was cut from."""

    points: Array
    # What is written for each point, a row for each.
    values: Array
    faces: Faces
    # Which points may be rounded, and which of them are tips and stay.
    free: Flags
    tips: Flags
    # The triangle of the first net each one is cut from, and where its corners lie in that one.
    parent: Faces
    within: Array


def sides(faces: Faces) -> tuple[Faces, Faces, Faces]:
    """The sides of a net, each once: their two ends, the three of each triangle, and how many triangles meet in each."""
    faces = np.asarray(faces, dtype=np.int64)
    every = np.sort(np.vstack([faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [0, 1]]]), axis=1)
    ends, by, count = np.unique(every, axis=0, return_inverse=True, return_counts=True)
    return ends, by.reshape(3, -1).T.astype(np.int64), count.astype(np.int64)


def turn(points: Array, faces: Faces) -> Array:
    """The corners of the triangles that meet in each point added up, in degrees: 360 where the net is flat, and little at a tip."""
    out = np.zeros(len(points))
    for k in range(3):
        one, two = (points[faces[:, (k + step) % 3]] - points[faces[:, k]] for step in (1, 2))
        np.add.at(out, faces[:, k], np.degrees(np.arctan2(np.linalg.norm(np.cross(one, two), axis=1), (one * two).sum(axis=1))))
    return out


def drawn_by(neighbours: NDArray[np.int64]) -> Array:
    """How much of each neighbour an old point takes in one round, by how many it has."""
    many = np.asarray(neighbours, dtype=np.float64)
    return np.asarray((40.0 - (2.0 * np.cos(2.0 * np.pi / many) + 3.0) ** 2) / (64.0 * many))


def whole(points: Array, faces: Faces, values: Array, free: Flags, tip: float) -> Net:
    """A net that has not been cut yet, its tips the free points with less than such an angle about them."""
    points, faces = np.asarray(points, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64).reshape(len(points), -1)
    free = np.asarray(free, dtype=bool)
    return Net(points, values, faces, free, free & (turn(points, faces) < tip), np.arange(len(faces)), np.tile(np.eye(3), (len(faces), 1, 1)))


def pieces(cut: tuple[bool, bool, bool]) -> list[tuple[int, int, int]]:
    """The triangles that one with these sides cut falls into, by the numbers of its corners and of its sides' middles, all facing its way."""
    if all(cut):
        return [(0, 5, 4), (5, 1, 3), (4, 3, 2), (3, 4, 5)]
    if not any(cut):
        return [(0, 1, 2)]
    k = cut.index(True)
    return [(k, (k + 1) % 3, 3 + k), (k, 3 + k, (k + 2) % 3)]


def rounded(net: Net) -> Net:
    """The net after one round."""
    ends, by, count = sides(net.faces)
    known = np.hstack([net.points, net.values])
    there = len(known)
    cut = net.free[ends].all(axis=1)
    # A side that more or fewer than two triangles share has no two corners across from it, and is cut at its middle.
    paired = count == 2
    middle = known[ends].mean(axis=1)
    across = np.zeros_like(middle)
    for k in range(3):
        np.add.at(across, by[:, k], known[net.faces[:, k]])
    new = np.where(paired[:, None], 0.75 * middle + 0.125 * across, middle)
    many = np.bincount(ends.ravel(), minlength=there)
    kept = np.bincount(ends[~(cut & paired)].ravel(), minlength=there)
    moves = (many > 2) & (kept == 0) & ~net.tips
    total = np.zeros_like(known)
    for one, other in ((0, 1), (1, 0)):
        np.add.at(total, ends[:, one], known[ends[:, other]])
    by_each = drawn_by(np.maximum(many, 3))[:, None]
    old = np.where(moves[:, None], (1.0 - many[:, None] * by_each) * known + by_each * total, known)
    # Each triangle's corners and its sides' middles by their numbers in the new net.
    number = np.full(len(ends), -1, dtype=np.int64)
    number[cut] = there + np.arange(int(cut.sum()))
    nodes = np.hstack([net.faces, number[by]])
    faces, parent, within = [], [], []
    for pattern in np.unique(cut[by], axis=0):
        mine = np.flatnonzero((cut[by] == pattern).all(axis=1))
        for piece in pieces((bool(pattern[0]), bool(pattern[1]), bool(pattern[2]))):
            faces.append(nodes[mine][:, piece])
            parent.append(mine)
            within.append(PLACES[list(piece)] @ net.within[mine])
    of = np.concatenate(parent)
    # What was cut from one triangle lies together, in the order the triangles had.
    order = np.argsort(of, kind="stable")
    out = np.vstack([old, new[cut]])
    added = int(cut.sum())
    return Net(
        out[:, :3],
        out[:, 3:],
        np.vstack(faces)[order],
        np.concatenate([net.free, np.ones(added, dtype=bool)]),
        np.concatenate([net.tips, np.zeros(added, dtype=bool)]),
        net.parent[of][order],
        np.concatenate(within)[order],
    )


def after(net: Net, rounds: int) -> Net:
    """The net after so many rounds."""
    for _ in range(rounds):
        net = rounded(net)
    return net


def laid(net: Net, corners: Array) -> Array:
    """What was written for each corner of each of the first net's triangles, such as its place on a picture, for the corners of this one's."""
    return np.asarray(np.einsum("tcp,tpd->tcd", net.within, np.asarray(corners, dtype=np.float64)[net.parent]))


def bends(points: Array, faces: Faces) -> tuple[Array, Array]:
    """How far some triangles bend at each side that two of them share, in degrees, and how long the side is."""
    ends, by, count = sides(faces)
    corners = np.asarray(points, dtype=np.float64)[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normal, axis=1)
    # The two triangles of each side that has two, neither of them come to nothing.
    order = np.argsort(by.ravel(), kind="stable")
    owner = np.repeat(np.arange(len(faces)), 3)[order]
    start = (np.cumsum(count) - count)[count == 2]
    one, two = owner[start], owner[start + 1]
    use = (size[one] > 0) & (size[two] > 0)
    one, two, ends = one[use], two[use], ends[count == 2][use]
    turned = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal[one], normal[two]), axis=1), (normal[one] * normal[two]).sum(axis=1)))
    return np.asarray(turned), np.asarray(np.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1))
