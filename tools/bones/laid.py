"""One animal's bone laid on the same bone of another: turned, moved and made larger or smaller until their surfaces lie together.

This is the usual way of closest points (Besl and McKay 1992), with one size
for the whole bone (Umeyama 1991). At each round every point is paired with
the nearest one of the other surface, the pairs farthest apart are left out,
and the size, turn and move that bring the rest together are found at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .simm import Array

ROUNDS = 1000
STILL = 1e-7


@dataclass(frozen=True)
class Laid:
    """How a bone is laid on another: made so many times as large, then turned, then moved."""

    size: float
    turn: Array
    move: Array

    def at(self, points: Array) -> Array:
        out: Array = self.size * points @ self.turn.T + self.move
        return out


def matched(points: Array, onto: Array) -> Laid:
    """The one size, turn and move that bring paired points nearest. A mirror is never one."""
    one, two = points.mean(axis=0), onto.mean(axis=0)
    left, by, right = np.linalg.svd((onto - two).T @ (points - one))
    way = np.array([1.0, 1.0, np.sign(np.linalg.det(left @ right))])
    turn = left @ np.diag(way) @ right
    size = float((by * way).sum() / ((points - one) ** 2).sum())
    return Laid(size, turn, two - size * turn @ one)


def lay(points: Array, onto: Array, start: Laid, keep: float, both: bool) -> Laid:
    """A bone laid on a surface, from a first guess. `keep` is the share of the pairs that count. `both`: the surface holds nothing but the same bone, so its points look for the bone's too."""
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"{keep} is no share of the pairs")
    there, now = cKDTree(onto), start
    for _ in range(ROUNDS):
        here = now.at(points)
        far, which = there.query(here)
        near = far <= np.quantile(far, keep)
        mine, theirs = [points[near]], [onto[which[near]]]
        if both:
            far, which = cKDTree(here).query(onto)
            near = far <= np.quantile(far, keep)
            mine.append(points[which[near]])
            theirs.append(onto[near])
        new = matched(np.vstack(mine), np.vstack(theirs))
        done = float(np.abs(new.turn - now.turn).max()) < STILL
        now = new
        if done:
            return now
    raise ValueError(f"the bone was still moving after {ROUNDS} rounds")


def apart(one: Array, two: Array) -> Array:
    """The angle between two turns, in degrees."""
    out: Array = np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", one, two) - 1.0) / 2.0, -1.0, 1.0)))
    return out


def toward(way: Array, other: Array) -> Array:
    """The turn that takes one way to another by the shortest road."""
    a, b = way / np.linalg.norm(way), other / np.linalg.norm(other)
    cross, cosine = np.cross(a, b), float(a @ b)
    if cosine < -1.0 + 1e-9:
        raise ValueError("two ways that are opposite have no shortest road between them")
    skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
    out: Array = np.eye(3) + skew + skew @ skew / (1.0 + cosine)
    return out
