"""Put the pieces of a scan that was cut up and set straight back as they lay.

A surface taken from a scan has its corners on the edges of the scan's
voxels. A piece that is moved as one lump takes them along, so that they
still lie on a grid, turned and moved with it. Waves as long as the grid's
steps beat together over all of its corners and over no others. That tells
how the piece was turned, up to the eight turns that lay such a grid on
itself, and where it was, up to a step.

Which of those it is, the cuts tell. Two pieces that were cut apart share
the face of the cut, seen from its two sides, as the pieces of a broken pot
do (Huang and others 2006). That lays a piece to within a step or a few. If
the surface was traced before it was cut, both pieces also kept its corners
along the cut. At the one step where the piece lay they fall on each other,
and at the others next to none do.

Lengths are in millimetres. A piece's corners are rows, and a turn acts from
the left: `points @ turn.T + move`.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .simm import Array

Whole = NDArray[np.int64]
Flags = NDArray[np.bool_]

# The waves that beat over the middles of a voxel's edges, in steps of the grid: two to a voxel along the slice, one across the slices, and the four askew.
WAVES = np.array([[2, 0, 0], [0, 2, 0], [1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1], [0, 0, 1]], dtype=float)
# How many ways are asked, over how many lumps of what radius and at most how many corners, how many of the best ways are kept, and how far apart they must be, in degrees.
WAYS, LUMPS, LUMP, SOME, KEPT, APART = 20_000, 12, 5.0, 800, 14, 6.0
# Over what radii a grid is made sharper, with at most how many corners.
SIZES, MANY = (5.0, 8.0, 14.0, 25.0, 45.0, 80.0, np.inf), 6000
# A grid is only read when every wave beats at least so strongly, and is looked for so many times. A wrong one may lie along one of the scan's ways and beat well in that alone.
FAINT, TRIES = 0.2, 6
# Two triangles that bend less than this, in degrees, are of one face of a cut.
BEND = 10.0
# Two corners so near each other are one, and how wide the band along a cut is whose corners are matched, in millimetres.
ON, BAND = 0.03, 0.5


# The grid.


def beat(points: Array, waves: Array) -> NDArray[np.complex128]:
    """How the places keep time with each wave: one long if they all do."""
    return np.asarray(np.exp(2j * np.pi * (points @ waves.T)).mean(axis=0), dtype=np.complex128)


def ways(count: int) -> Array:
    """Ways spread evenly over half a ball."""
    n = np.arange(count) + 0.5
    high, round_ = 1.0 - n / count, np.pi * (1.0 + 5.0**0.5) * n
    flat = np.sqrt(1.0 - high**2)
    return np.column_stack([flat * np.cos(round_), flat * np.sin(round_), high])


@dataclass(frozen=True)
class Grid:
    """The scan's voxels on a piece: `turn` takes the scan's three ways to the piece's own, and `beats` is how strongly each wave beats."""

    turn: Array
    beats: Array


def sharpened(points: Array, turn: Array, waves: Array) -> tuple[Array, Array]:
    """The turn near one at which the waves beat the strongest over some places, by steps up the slope."""
    points = points - points.mean(axis=0)
    for _ in range(12):
        along = waves @ turn.T
        each = np.exp(2j * np.pi * (points @ along.T))
        whole = each.mean(axis=0)
        # How each wave's beat changes with a small turn about the three ways: a turn w moves a wave k by w x k.
        lean = np.array([(2j * np.pi * (points @ np.cross(np.eye(3)[way], along).T) * each).mean(axis=0) for way in range(3)])
        phase = whole / np.maximum(np.abs(whole), 1e-12)
        slope = (np.conj(phase) * lean).real
        across = (np.conj(phase) * lean).imag
        # The beat falls off as the square of how far the places' phases are pulled apart.
        apart = np.array([[((2 * np.pi) ** 2 * (points @ np.cross(np.eye(3)[a], along).T) * (points @ np.cross(np.eye(3)[b], along).T)).mean(axis=0) for b in range(3)] for a in range(3)])
        bow = (apart * np.abs(whole)).sum(axis=2) - (across[:, None] * across[None] / np.maximum(np.abs(whole), 1e-12)).sum(axis=2)
        step = np.linalg.solve(bow + 1e-9 * np.eye(3) * np.trace(bow), slope.sum(axis=1))
        turn = Rotation.from_rotvec(step).as_matrix() @ turn
        if np.linalg.norm(step) < 1e-9:
            break
    return turn, np.abs(beat(points, waves @ turn.T))


def read_grid(points: Array, voxel: Sequence[float], seed: int = 0, waves: Array = WAVES) -> Grid:
    """The grid a piece's corners lie on: the one whose weakest wave beats the strongest. The first of the waves is the one the ways are looked for by."""
    best: Grid | None = None
    for again in range(TRIES):
        found = looked_for(points, voxel, seed + again, waves)
        if found is not None and (best is None or found.beats.min() > best.beats.min()):
            best = found
        if best is not None and best.beats.min() > FAINT:
            return best
    raise ValueError("the corners lie on no such grid")


def picked(asked: Array, strong: Array) -> list[Array]:
    """The strongest of some ways, none next to another. A way and the one back are one."""
    kept: list[Array] = []
    for one in np.argsort(-strong):
        if all(abs(asked[one] @ other) < np.cos(np.radians(APART)) for other in kept):
            kept.append(asked[one])
        if len(kept) == KEPT:
            break
    return kept


def looked_for(points: Array, voxel: Sequence[float], seed: int, waves: Array = WAVES) -> Grid | None:
    """The best grid found from one deal of lumps, or none."""
    dealt, waves = np.random.default_rng(seed), waves / np.asarray(voxel, dtype=float)
    asked, near = ways(WAYS), cKDTree(points)
    lumps = [points[near.query_ball_point(points[dealt.integers(len(points))], LUMP)] for _ in range(LUMPS)]
    lumps = [one[dealt.permutation(len(one))[:SOME]] for one in lumps]
    strong = sum(np.concatenate([np.abs(beat(one, some * waves[0, 0])) ** 2 for some in np.array_split(asked, 10)]) for one in lumps)
    kept = picked(asked, np.asarray(strong))
    middle = points[dealt.integers(len(points))]
    far = np.linalg.norm(points - middle, axis=1)
    within = [points[far <= size] for size in SIZES]
    within = [one[dealt.permutation(len(one))[:MANY]] for one in within]
    tried = []
    for one, other in itertools.combinations(kept, 2):
        # The two ways along a slice are square to each other.
        if abs(one @ other) < np.sin(np.radians(2.0 * APART)):
            side = other - one * (one @ other)
            side /= np.linalg.norm(side)
            turn, beats = sharpened(within[0], np.column_stack([one, side, np.cross(one, side)]), waves)
            tried.append((float((beats**2).sum()), turn))
    best: Grid | None = None
    for _, turn in sorted(tried, key=lambda found: -found[0])[:8]:
        beats = np.zeros(len(waves))
        for some in within:
            turn, beats = sharpened(some, turn, waves)
        if best is None or beats.min() > best.beats.min():
            best = Grid(turn, beats)
    return best


def alike() -> list[Array]:
    """The eight turns that lay a grid with one odd step on itself."""
    out = []
    for signs in itertools.product((1.0, -1.0), repeat=3):
        for order in ([0, 1, 2], [1, 0, 2]):
            turn = np.diag(signs)[order]
            if np.linalg.det(turn) > 0:
                out.append(turn)
    return out


def laid(one: Grid, other: Grid) -> list[Array]:
    """The eight turns of a piece that lay its grid on another's."""
    return [other.turn @ turn @ one.turn.T for turn in alike()]


def angle(turn: Array) -> float:
    """How far a turn turns, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))


def keeps_step(one: Array, other: Array, grid: Grid, voxel: Sequence[float]) -> float:
    """How well the waves of a piece agree with another's where both are: one if they lie on one grid, and nothing or less if not."""
    waves = WAVES / np.asarray(voxel, dtype=float) @ grid.turn.T
    middle = one.mean(axis=0)
    first, second = beat(one - middle, waves), beat(other - middle, waves)
    return float((first * np.conj(second)).real.sum() / (np.abs(first) * np.abs(second)).sum())


def in_step(one: Array, other: Array, grid: Grid, voxel: Sequence[float], reach: float) -> tuple[Array, float]:
    """The least move of a piece at which its grid falls in step with another's, both turned alike, and how well the waves then agree: one if they all do."""
    waves = WAVES / np.asarray(voxel, dtype=float) @ grid.turn.T
    middle = one.mean(axis=0)
    first, second = beat(one - middle, waves), beat(other - middle, waves)
    weigh = np.abs(first) * np.abs(second)
    behind = np.angle(second) - np.angle(first)
    # Every move that the grid has a place for near by, from the two ways along a slice and the one across.
    step = np.array([0.5 * voxel[0], 0.5 * voxel[1], 0.5 * voxel[2]])
    start = np.array([behind[0], behind[1], behind[6]]) / (2.0 * np.pi) * [step[0], step[1], 2.0 * step[2]]
    many = [np.arange(-np.ceil(reach / one_) - 1, np.ceil(reach / one_) + 2) for one_ in step]
    moves = start + np.stack(np.meshgrid(*many, indexing="ij"), axis=-1).reshape(-1, 3) * step
    agree = np.cos(behind - 2.0 * np.pi * (moves @ (waves @ grid.turn).T)) @ weigh / weigh.sum()
    good = agree > agree.max() - 0.05
    best = int(np.argmin(np.where(good, np.linalg.norm(moves, axis=1), np.inf)))
    out: Array = grid.turn @ moves[best]
    return out, float(agree[best])


def steps(voxel: Sequence[float], reach: float) -> Array:
    """The moves that lay a grid on itself, no further than so far, in the grid's own ways, the least first."""
    half = np.asarray(voxel, dtype=float) / 2.0
    many = [np.arange(-n, n + 1) for n in np.ceil(reach / half).astype(int)]
    moves = np.stack(np.meshgrid(*many, indexing="ij"), axis=-1).reshape(-1, 3) * half
    keeps = np.cos(2.0 * np.pi * (moves @ (WAVES / np.asarray(voxel, dtype=float)).T)).min(axis=1) > 0.99
    size = np.linalg.norm(moves, axis=1)
    moves, size = moves[keeps & (size <= reach)], size[keeps & (size <= reach)]
    out: Array = moves[np.argsort(size, kind="stable")]
    return out


def matched(one: Array, other: Array, moves: Array) -> Whole:
    """How many corners of a piece fall on another's at each of some moves."""
    far = float(np.linalg.norm(moves, axis=1).max()) + ON
    # Corners too far from the other piece for any of the moves are not asked.
    near = cKDTree(other)
    one = one[np.isfinite(near.query(one, distance_upper_bound=far)[0])]
    return np.array([int(np.isfinite(near.query(one + move, distance_upper_bound=ON)[0]).sum()) for move in moves], dtype=np.int64)


# The cuts.


@dataclass(frozen=True)
class Face:
    """A smooth face of a piece: which of its triangles, how large, the way it faces and its middle."""

    of: Flags
    area: float
    way: Array
    middle: Array


def cut_faces(points: Array, faces: Whole, least: float, many: int = 6, bend: float = BEND) -> list[Face]:
    """The largest smooth faces of a piece. The scan's own surface is rough with the steps of its voxels, and a cut is not."""
    a, b, c = (points[faces[:, n]] for n in range(3))
    out = np.cross(b - a, c - a)
    area = np.linalg.norm(out, axis=1) / 2.0
    way = out / np.maximum(2.0 * area, 1e-12)[:, None]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    whose = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, whose = edges[order], whose[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    one, other = whose[:-1][same], whose[1:][same]
    flat = np.einsum("ij,ij->i", way[one], way[other]) > np.cos(np.radians(bend))
    label = connected_components(coo_matrix((np.ones(int(flat.sum())), (one[flat], other[flat])), shape=(len(faces),) * 2), directed=False)[1]
    size = np.bincount(label, area)
    found = []
    for number in np.argsort(-size)[:many]:
        if size[number] < least:
            break
        of = label == number
        facing = (way[of] * area[of, None]).sum(axis=0)
        found.append(Face(of, float(size[number]), facing / np.linalg.norm(facing), np.average((a + b + c)[of] / 3.0, axis=0, weights=area[of])))
    return found


def corners(points: Array, faces: Whole, face: Face) -> Array:
    """A face's places."""
    out: Array = points[np.unique(faces[face.of])]
    return out


def beside(points: Array, faces: Whole, some: Sequence[Face], wide: float = BAND) -> Array:
    """The corners of some faces and of the narrow band of the surface along them."""
    on = np.unique(faces[np.any([face.of for face in some], axis=0)])
    out: Array = points[np.isfinite(cKDTree(points[on]).query(points, distance_upper_bound=wide)[0])]
    return out


def rim(points: Array, faces: Whole, face: Face, step: float = 0.15) -> Array:
    """The longest edge of a face, as places so far apart."""
    some = faces[face.of]
    edges = np.concatenate([some[:, [0, 1]], some[:, [1, 2]], some[:, [2, 0]]])
    _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    after: dict[int, list[int]] = {}
    for one, other in edges[first[count == 1]].tolist():
        after.setdefault(one, []).append(other)
    loops = []
    while after:
        at = next(iter(after))
        loop = [at]
        while at in after:
            to = after[at].pop()
            if not after[at]:
                del after[at]
            loop.append(to)
            at = to
        loops.append(points[loop])
    if not loops:
        raise ValueError("the face has no edge")
    longest = max(loops, key=lambda loop: float(np.linalg.norm(np.diff(loop, axis=0), axis=1).sum()))
    gone = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(longest, axis=0), axis=1))]
    at_ = np.arange(0.0, gone[-1], step)
    return np.column_stack([np.interp(at_, gone, longest[:, way]) for way in range(3)])


def moved_on(one: Array, other: Array, turn: Array, start: Array, keep: float = 0.9, both: bool = True) -> tuple[Array, Array]:
    """The move that lays a face on another, already turned, and how far their places are then from each other. With `both` each must lie on the other, and without it the first on some of the second. The furthest are left out of the moving."""
    here, there, move, far = cKDTree(one), cKDTree(other), np.array(start, dtype=float), np.zeros(0)
    for _ in range(80):
        at = one @ turn.T + move
        far, which = there.query(at)
        gap = other[which] - at
        if both:
            back, whose = here.query((other - move) @ turn)
            far, gap = np.r_[far, back], np.concatenate([gap, other - at[whose]])
        step = gap[far <= np.quantile(far, keep)].mean(axis=0)
        move = move + step
        if np.linalg.norm(step) < 1e-5:
            break
    return move, far


@dataclass(frozen=True)
class Dots:
    """Places spread over the faces of a cut, and the way the face faces at each."""

    at: Array
    way: Array

    def moved(self, turn: Array, move: Array) -> Dots:
        return Dots(self.at @ turn.T + move, self.way @ turn.T)


def dotted(points: Array, faces: Whole, some: Sequence[Face], many: int = 900, seed: int = 0) -> Dots:
    """So many places spread over some of a piece's faces, as thick everywhere."""
    of = faces[np.any([face.of for face in some], axis=0)]
    a, b, c = (points[of[:, n]] for n in range(3))
    out = np.cross(b - a, c - a)
    size = np.linalg.norm(out, axis=1)
    kept = np.random.default_rng(seed).choice(len(of), size=many, p=size / size.sum())
    return Dots(((a + b + c) / 3.0)[kept], out[kept] / size[kept, None])


@dataclass(frozen=True)
class Together:
    """Where several pieces lay that one face was cut into: each one's move, how far their places are from the nearest that face them, and the same for the places of the face itself. `off` is the root of the mean square of them all, none counted for more than `most`."""

    moves: dict[str, Array]
    far: dict[str, Array]
    left: Array
    off: float


# How far, in millimetres, a place that faces the wrong way is held to be from one it would face, and the most one place counts for.
FACED, MOST = 4.0, 3.0


def nearest_facing(one: Dots, other: Dots) -> tuple[Array, Whole]:
    """For each place the nearest that faces it, with a wrong way counted as so far off, and how far that is in all."""
    far, which = cKDTree(np.column_stack([other.at, -FACED * other.way])).query(np.column_stack([one.at, FACED * one.way]))
    return far, np.asarray(which, dtype=np.int64)


def off_by(on: Dots, laid_: dict[str, Dots]) -> tuple[dict[str, Array], Array, float]:
    """How far each piece's places are from the nearest of the face's or another's, the face's from the nearest piece's, and all of them in one number."""
    far = {}
    for name, dots in laid_.items():
        others = np.concatenate([on.at, *(one.at for key, one in laid_.items() if key != name)])
        far[name] = cKDTree(others).query(dots.at)[0]
    left = cKDTree(np.concatenate([one.at for one in laid_.values()])).query(on.at)[0]
    every = np.minimum(np.concatenate([*far.values(), left]), MOST)
    return far, left, float(np.sqrt((every**2).mean()))


def together(on: Dots, pieces: dict[str, Dots], start: dict[str, Array], free: Sequence[str], keep: float = 0.9, rounds: int = 150) -> Together:
    """Move the free ones of some pieces, already turned, until their faces lie on the face they were cut from and on each other's, from a first guess of each one's move."""
    move = {name: np.array(one, dtype=float) for name, one in start.items()}
    still = np.eye(3)
    for _ in range(rounds):
        most = 0.0
        for name in free:
            mine = pieces[name].moved(still, move[name])
            others = [on, *(one.moved(still, move[key]) for key, one in pieces.items() if key != name)]
            there = Dots(np.concatenate([one.at for one in others]), np.concatenate([one.way for one in others]))
            far, which = nearest_facing(mine, there)
            gap = (there.at[which] - mine.at)[far <= np.quantile(far, keep)]
            back, whose = nearest_facing(on, mine)
            gap = np.concatenate([gap, (on.at - mine.at[whose])[back < MOST]])
            step = gap.mean(axis=0)
            move[name] = move[name] + step
            most = max(most, float(np.linalg.norm(step)))
        if most < 1e-3:
            break
    far_, left, off = off_by(on, {name: one.moved(still, move[name]) for name, one in pieces.items()})
    return Together(move, far_, left, off)


def rigid(one: Array, other: Array) -> tuple[Array, Array]:
    """The turn and the move that take places nearest to as many others."""
    middle, there = one.mean(axis=0), other.mean(axis=0)
    left, _, right = np.linalg.svd((one - middle).T @ (other - there))
    turn = right.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(right.T @ left.T))]) @ left.T
    return turn, there - turn @ middle


def by_rim(one: Array, way: Array, other: Array, facing: Array, rolls: int = 72, thin: int = 4) -> tuple[Array, float, float]:
    """How a piece is turned by the edge of its cut alone, asking no grid: the turn at which two edges lie the nearest, how far apart they are then, and at the best turn that is more than 15 degrees from it.

    `way` and `facing` are the ways the two faces face, which must be opposite. The edge is rolled round from so many starts.
    """
    here, there = cKDTree(one), cKDTree(other)
    few, less = one[::thin], other[::thin]
    base = Rotation.align_vectors([-facing], [way])[0].as_matrix()
    tried = []
    for roll in np.arange(rolls) * 2.0 * np.pi / rolls:
        turn = Rotation.from_rotvec(roll * facing).as_matrix() @ base
        move = other.mean(axis=0) - turn @ one.mean(axis=0)
        for _ in range(60):
            which = there.query(few @ turn.T + move)[1]
            whose = here.query((less - move) @ turn)[1]
            new, move = rigid(np.concatenate([few, one[whose]]), np.concatenate([other[which], less]))
            settled = np.abs(new - turn).max() < 1e-6
            turn = new
            if settled:
                break
        far = np.r_[there.query(one @ turn.T + move)[0], here.query((other - move) @ turn)[0]]
        tried.append((float(np.sqrt((far**2).mean())), turn))
    tried.sort(key=lambda found: found[0])
    least, turn = tried[0]
    return turn, least, next((far for far, found in tried if angle(found @ turn.T) > 15.0), float("inf"))


def mirrored(points: Array, about: float, rounds: int = 60, keep: float = 0.8) -> tuple[Array, Array, float]:
    """The turn (with a mirror in it) and the move that take a body to its own mirror image, from a first guess that it is alike to both sides of `about` along the first way, and how far the kept places are off by the middle one."""
    turn = np.diag([-1.0, 1.0, 1.0])
    move, near = np.array([2.0 * about, 0.0, 0.0]), cKDTree(points)
    far = np.zeros(len(points))
    for _ in range(rounds):
        at = points @ turn.T + move
        far, which = near.query(at)
        good = far <= np.quantile(far, keep)
        new, shift = rigid(at[good], points[which[good]])
        turn, move = new @ turn, new @ move + shift
        if np.abs(new - np.eye(3)).max() < 1e-7 and np.abs(shift).max() < 1e-6:
            break
    return turn, move, float(np.median(far[far <= np.quantile(far, keep)]))
