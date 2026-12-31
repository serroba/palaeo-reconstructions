"""How lean an animal is, told as one number, and a skin drawn in or let out over its bones by it.

**The number.** How full a part of an animal is, is how many times as much room
its skin takes as the hull of the bones in it. Animals of one kind differ in
that. If an animal that is lean in one part is lean in the others too, one
number tells most of it. It is read as the mean, over the parts that follow it,
of how far the animal is from the middle of its kind, in logarithms. A half and
a double are then equally far away.

Whether one number is enough can be asked of a table of animals. Each is left
out in turn. How full each of its parts is, is guessed from the other animals
alone, and again with its number read from its other parts.

**The skin.** A leaner animal has less between its bones and its skin, and the
same bones. So a place of the skin is moved along the way from the nearest bone
to it, and not towards the middle of the part. That way jumps from one bone to
the next, so it is evened out over the skin near by. How far each part has to
be drawn in is found by trying, until it takes the room it should.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .simm import Array
from .skin import thinned

Flags = NDArray[np.bool_]

# In millimetres, how far apart the places are where the way from the bone is told, how many of the nearest it is evened out over, how many times, and how many of them tell a place between.
GRID, NEAR, TIMES, FEW = 2.0, 24, 3, 6
# How near the room each part takes must come to what is asked, as a share of it, after how many steps it is given up, and how much of a part's growth its room is taken to follow, at first, at least and at most.
CLOSE, STEPS = 0.003, 25
FIRST, LEAST, MOST = 1.4, 0.15, 2.5


# The number.


def standing(fullness: Array) -> Array:
    """How each part ranks the animals, about nought and one long. A row is an animal and a column a part, in as many tables as are given."""
    ranks: Array = rankdata(fullness, axis=-2)
    ranks = ranks - ranks.mean(axis=-2, keepdims=True)
    out: Array = ranks / np.linalg.norm(ranks, axis=-2, keepdims=True)
    return out


def alike(stood: Array) -> Array:
    """The mean of every two parts' correlation, told by the length of their sum."""
    parts = stood.shape[-1]
    out: Array = ((stood.sum(axis=-1) ** 2).sum(axis=-1) - parts) / (parts * (parts - 1))
    return out


def agreement(fullness: Array) -> float:
    """How alike the parts rank the animals: the mean of every two parts' rank correlation."""
    return float(alike(standing(fullness)))


def chance(fullness: Array, tries: int, seed: int) -> float:
    """How often animals whose parts have nothing to do with each other agree as well: each part's values dealt out again among the animals."""
    stood = standing(fullness)
    dealt = np.random.default_rng(seed).permuted(np.repeat(stood[None], tries, axis=0), axis=1)
    return float(1 + (alike(dealt) >= alike(stood) - 1e-12).sum()) / (1 + tries)


def as_well(fullness: Array, many: int, wanted: float, draws: int, seed: int) -> float:
    """How often so many of the animals, drawn at random, agree as well as is wanted."""
    drawn = np.random.default_rng(seed).permuted(np.repeat(np.arange(len(fullness))[None], draws, axis=0), axis=1)[:, :many]
    return float((alike(standing(fullness[drawn])) >= wanted - 1e-12).mean())


@dataclass(frozen=True)
class Dial:
    """The middle of a kind, part by part in logarithms, and which parts follow the number."""

    middle: Array
    follows: Flags

    def read(self, fullness: Array) -> float:
        """An animal's number, from the parts that are known and follow it."""
        some = self.follows & np.isfinite(fullness)
        if not some.any():
            raise ValueError("no part to read the number from")
        return float((fullness - self.middle)[some].mean())

    def told(self, number: float) -> Array:
        """How full each part is at a number."""
        out: Array = self.middle + number * self.follows
        return out


def without_each(fullness: Array) -> tuple[float, float]:
    """The least and the most the parts agree with any one animal left out."""
    found = [agreement(np.delete(fullness, row, axis=0)) for row in range(len(fullness))]
    return min(found), max(found)


def dial(fullness: Array, follows: Flags) -> Dial:
    return Dial(fullness.mean(axis=0), follows)


def left_out(fullness: Array, follows: Flags) -> tuple[Array, Array]:
    """How far off each part of each animal is guessed, with the animal left out: from the others' middle alone, and with its number read from its other parts."""
    plain, told = np.empty_like(fullness), np.empty_like(fullness)
    for row, one in enumerate(fullness):
        kind = dial(np.delete(fullness, row, axis=0), follows)
        for part in range(len(one)):
            rest = one.copy()
            rest[part] = np.nan
            plain[row, part] = one[part] - kind.middle[part]
            told[row, part] = one[part] - kind.told(kind.read(rest))[part]
    return plain, told


def typical(off: Array) -> list[float]:
    """The middle one of some errors in logarithms, and what nine in ten are under, as shares: 0.25 is a quarter too much, or as many times too little."""
    return [float(np.exp(np.quantile(np.abs(off), one)) - 1.0) for one in (0.5, 0.9)]


# The skin.


@dataclass(frozen=True)
class Under:
    """The way from the bone under a skin to it, told at some places."""

    near: cKDTree
    way: Array

    def at(self, points: Array) -> Array:
        """The way at other places, from the nearest told ones."""
        far, which = self.near.query(points, k=min(FEW, len(self.way)))
        weigh = np.exp(-((far / GRID) ** 2)) + 1e-9
        out: Array = np.einsum("nk,nkj->nj", weigh, self.way[which]) / weigh.sum(axis=1, keepdims=True)
        return out


def under(points: Array, bones: Array, times: int = TIMES) -> Under:
    """Tell the way from the nearest bone to a skin, evened out along the skin."""
    some = points[thinned(points, GRID)]
    near = cKDTree(some)
    way = some - bones[cKDTree(bones).query(some)[1]]
    beside = near.query(some, k=min(NEAR, len(some)))[1]
    for _ in range(times):
        way = way[beside].mean(axis=1)
    return Under(near, way)


def eased(shares: Array, number: Array, one: int, other: int, first: float, over: float) -> Array:
    """Shares handed over gradually from the bone `other` to the bone `one` along a count, so many past the first. Up to there `other` has all that `one` had."""
    gone = np.clip((number - first) / over, 0.0, 1.0)
    moved = shares[:, one] * (1.0 - gone * gone * (3.0 - 2.0 * gone))
    out: Array = shares.copy()
    out[:, one] -= moved
    out[:, other] += moved
    return out


def drawn(points: Array, way: Array, shares: Array, grown: Array) -> Array:
    """A skin with what is between it and the bone made thicker or thinner. `grown` is by how much, in logarithms, for each part, and `shares` how much of a place is of each."""
    out: Array = points + np.expm1(shares @ grown)[:, None] * way
    return out


def settled(rooms: Callable[[Array], Array], wanted: Array) -> Array:
    """How much each part must be drawn in or let out for each to take the room it should.

    How fast a part's room follows is read from the last step. A thin part
    whose bones fill most of it follows slowly.
    """
    grown, follows = np.zeros(len(wanted)), np.full(len(wanted), FIRST)
    gap = np.log(wanted / rooms(grown))
    for _ in range(STEPS):
        if np.abs(gap).max() < CLOSE:
            return grown
        step = gap / follows
        grown = grown + step
        left = np.log(wanted / rooms(grown))
        moved = np.abs(step) > CLOSE
        follows[moved] = np.clip((gap - left)[moved] / step[moved], LEAST, MOST)
        gap = left
    raise ValueError(f"the skin did not come to the room asked for in {STEPS} steps")
