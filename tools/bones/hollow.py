"""Draw a body's sides in where a limb passes, by as little as the limb needs.

Where a part moves beside a body, the room it takes is all the places it is in
at any moment, and a body that keeps out of those is never touched. Here the
body is seen from the side as a grid of squares. In each square the limb has an
inner side, how near it comes to the body's middle plane. How far a point of the
body is out past that, at the moment it is most, is how far it has to give.

A body that gave exactly that would have a step round the edge of the place.
So the hollow is made of round-topped bumps, one over every square that needs
room, each as high as the point in it that needs most and all equally wide, and in every
square the highest of them counts. That is never less than what is needed, and
it runs out smoothly to nothing.

A point of the body is moved straight toward the middle plane: all the way the
hollow asks if it is on the side, half of it if it is half way in, and not at
all if it is on the plane. So nothing is pushed through the middle, and what
hangs lowest stays where it is.

Everything is in the body's own frame: first how far ahead, then how high, then
how far out from the middle plane. The module knows of no animal and reads no
file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simm import Array

# How much closer than a square's side the points are that a triangle is told by.
CLOSER = 0.7
# A body thinner than this is taken to be this thick when it is asked how far in a point is, in metres.
THIN = 0.02


@dataclass(frozen=True)
class Grid:
    """Squares over a body seen from the side: the middle of the first one, how far ahead and how high, the side of each, and how many there are each way."""

    ahead: float
    up: float
    fine: float
    shape: tuple[int, int]

    def places(self, points: Array) -> tuple[Array, Array]:
        """Where points are, counted in squares from the middle of the first."""
        return (points[:, 0] - self.ahead) / self.fine, (points[:, 1] - self.up) / self.fine


def over(grid: Grid, triangles: Array) -> Array:
    """How far out some triangles reach over each square of the grid, and less than anything where none of them is."""
    out = np.full(grid.shape, -np.inf)
    if not len(triangles):
        return out
    sides = triangles - np.roll(triangles, 1, axis=1)
    # Every triangle is told by a lattice of points, as many as its longest side needs.
    many = np.ceil(np.linalg.norm(sides, axis=2).max(axis=1) / (CLOSER * grid.fine)).astype(np.int64) + 1
    for count in np.unique(many):
        some = triangles[many == count]
        first, second = (item.ravel() for item in np.meshgrid(np.arange(count + 1), np.arange(count + 1)))
        keep = first + second <= count
        weights = np.column_stack([count - first - second, first, second])[keep] / count
        points = np.einsum("pk,tkj->tpj", weights, some).reshape(-1, 3)
        row, column = (np.round(place).astype(np.int64) for place in grid.places(points))
        on = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
        np.maximum.at(out, (row[on], column[on]), points[on, 2])
    return out


def past(grid: Grid, points: Array, limb: Array) -> Array:
    """How far out each point of a body is past the limb's inner side, seen from the side, and less than anything where the limb is not beside it."""
    row, column = (np.round(place).astype(np.int64) for place in grid.places(points))
    on = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
    out = np.full(len(points), -np.inf)
    out[on] = points[on, 2] + over(grid, limb * [1.0, 1.0, -1.0])[row[on], column[on]]
    return out


def highest(grid: Grid, points: Array, values: Array) -> Array:
    """The highest of the points' values in each square of the grid, and nothing where no point is or none is more than nothing."""
    row, column = (np.round(place).astype(np.int64) for place in grid.places(points))
    on = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
    out = np.zeros(grid.shape)
    np.maximum.at(out, (row[on], column[on]), values[on])
    return out


def spread(grid: Grid, need: Array, reach: float) -> Array:
    """The hollow that gives every square what it needs and runs out to nothing within `reach` of it."""
    wide = int(reach / grid.fine)
    along = np.arange(-wide, wide + 1) * grid.fine
    away = np.hypot(along[:, None], along[None, :]) / reach
    bump = np.where(away < 1, np.cos(np.pi / 2 * np.minimum(away, 1)) ** 2, 0.0)
    out = np.zeros(grid.shape)
    for row, column in np.argwhere(need > 0):
        top, left = max(0, row - wide), max(0, column - wide)
        window = out[top : row + wide + 1, left : column + wide + 1]
        part = bump[top - row + wide :, left - column + wide :][: window.shape[0], : window.shape[1]]
        np.maximum(window, need[row, column] * part, out=window)
    return out


def at(grid: Grid, field: Array, points: Array) -> Array:
    """What a field of the grid is at some points, evenly between the middles of the squares round each, and as at its edge outside it."""
    row, column = (np.clip(place, 0, size - 1) for place, size in zip(grid.places(points), grid.shape, strict=True))
    top, left = row.astype(np.int64), column.astype(np.int64)
    down, right = row - top, column - left
    under, beside = np.minimum(top + 1, grid.shape[0] - 1), np.minimum(left + 1, grid.shape[1] - 1)
    out: Array = (1 - down) * ((1 - right) * field[top, left] + right * field[top, beside]) + down * ((1 - right) * field[under, left] + right * field[under, beside])
    return out


def widest(half: Array, by: int = 2) -> Array:
    """A body's half width over each square, taken as that of the widest square so near it, and nothing where the body is nowhere near."""
    held = np.pad(np.where(np.isfinite(half), half, 0.0), by)
    out: Array = np.stack([held[row : row + half.shape[0], column : column + half.shape[1]] for row in range(2 * by + 1) for column in range(2 * by + 1)]).max(axis=0)
    return out


def drawn_in(grid: Grid, points: Array, half: Array, hollow: Array, held: Array) -> Array:
    """How far each point of one side of a body moves toward the middle plane. `held` is how much of each is the body's to move."""
    out = points[:, 2]
    share = np.clip(out / np.maximum(at(grid, widest(half), points), THIN), 0.0, 1.0)
    moved: Array = np.minimum(at(grid, hollow, points) * share * held, np.maximum(out, 0.0))
    return moved
