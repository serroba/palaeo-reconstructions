"""A body that swings from side to side as it goes: one even wave to the stride, a row of joints bent by it, and where a tail would go that only trails.

A place is told ahead, up and to the right. An angle is in degrees and grows
as what it tells turns its front end to the right. A share is a time told in
strides, nought where the right back foot comes down.

A left step is a right one in a mirror half a stride later. So a body that
walks evenly swings by a wave that is its own opposite half a stride on, and
of such waves the plainest is one swing to the stride.

A row of joints whose first piece is turned can be brought back to the line it
goes along by turning every joint by the same. No other way back bends any
joint as little.

A tail that does nothing itself is taken for a row of trailers: each stiff
length turns to follow where its front end goes, and its back end never slips
sideways. That is the curve known as a tractrix, link by link.

It knows of no animal.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .simm import Array

# How many steps a stride is towed by, by how much of a stride a place may still differ from the stride before once the tail has settled, and how many strides that may take.
FINE, SETTLED, MOST = 960, 1e-6, 200


@dataclass(frozen=True)
class Wave:
    """One swing to the stride: how far it goes each way, and the share of the stride at which it is furthest to the right."""

    size: float
    peak: float

    def at(self, share: Array | float) -> Array:
        out: Array = self.size * np.cos(2.0 * np.pi * (np.asarray(share, dtype=float) - self.peak))
        return out

    def later(self, by: float, size: float | None = None) -> Wave:
        """The same wave so much of a stride later, or one of another size."""
        return replace(self, peak=(self.peak + by) % 1.0, size=self.size if size is None else size)

    @property
    def parts(self) -> Array:
        """The wave as two that add up to it, one furthest to the right at nought and one a quarter of a stride later. Waves can be added and halved so."""
        return self.size * np.array([np.cos(2.0 * np.pi * self.peak), np.sin(2.0 * np.pi * self.peak)])


def wave(parts: Array) -> Wave:
    """The wave that two such parts add up to."""
    return Wave(float(np.hypot(*parts)), float(np.arctan2(parts[1], parts[0]) / (2.0 * np.pi)) % 1.0)


def middle(waves: Sequence[Wave]) -> Wave:
    """The middle one of several waves, part by part."""
    return wave(np.median([one.parts for one in waves], axis=0))


def fitted(share: Array, angle: Array) -> tuple[Wave, float]:
    """The wave nearest to some angles, and the angle it swings about."""
    if np.ptp(share) < 0.5:
        raise ValueError("less than half a stride does not tell a wave from what it swings about")
    turn = 2.0 * np.pi * share
    about, *parts = np.linalg.lstsq(np.column_stack([np.ones(len(share)), np.cos(turn), np.sin(turn)]), angle, rcond=None)[0]
    return wave(np.array(parts)), float(about)


def missed(share: Array, angle: Array, by: Wave | None) -> float:
    """How far some angles are from a wave, or from none, each about its own middle: the root of the mean square."""
    left = angle if by is None else angle - by.at(share)
    return float(np.std(left))


def opposite(share: Array, angle: Array) -> tuple[float, float]:
    """An angle at every moment that was also seen half a stride later: how far the two are apart from their middle, and how far that middle strays, both as the root of the mean square. An even walk has all of it in the first."""
    first = share[share <= share[-1] - 0.5]
    if len(first) < 2:
        raise ValueError("less than half a stride was seen twice")
    one, other = np.interp(first, share, angle), np.interp(first + 0.5, share, angle)
    return float(np.sqrt(np.mean((0.5 * (one - other)) ** 2))), float(np.std(0.5 * (one + other)))


# A row of joints.


def about(at: Array, turn: float) -> Array:
    """A turn to the right about an upright line through a place."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    out = np.eye(4)
    out[:3, :3] = [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]
    out[:3, 3] = at - out[:3, :3] @ at
    return out


def bent(joints: Array, turns: Sequence[float]) -> Array:
    """How each piece of a straight row moves when the first is turned about the first joint and every other one by so much more than the one before it, about the joint between."""
    out = []
    now = np.eye(4)
    for at, turn in zip(joints, turns, strict=True):
        now = now @ about(at, turn)
        out.append(now)
    return np.array(out)


def spread(first: float, last: float, many: int) -> Array:
    """The turns of a row of so many joints that carry it evenly from one heading to another."""
    return np.full(many, (last - first) / many)


def reached(steps: Array, first: float, each: float) -> Array:
    """Where the end of a row is from the middle of its first piece, ahead and to the right, with that piece turned so and every joint after it by so much more. `steps` are the pieces of the straight row, the first from its middle to the first joint."""
    by = np.radians(first + each * np.arange(len(steps)))
    out: Array = np.array([(steps[:, 0] * np.cos(by) - steps[:, 1] * np.sin(by)).sum(), (steps[:, 0] * np.sin(by) + steps[:, 1] * np.cos(by)).sum()])
    return out


def back_to_line(steps: Array, first: float) -> float:
    """The turn that every joint of a row must make to bring its end back to where it was from side to side, when its first piece is turned so."""
    # Here, as Blender has none and only draws the waves.
    from scipy.optimize import brentq

    if first == 0.0:
        return 0.0
    aside = steps[:, 1].sum()
    # An even bend that brings the end back turns the last piece about as far the other way as the first was turned.
    most = 4.0 * abs(first) / (len(steps) - 1)
    return float(brentq(lambda each: reached(steps, first, each)[1] - aside, -most, most, xtol=1e-10))


# A tail in tow.


def towed(lead: Callable[[Array], Array], stride: float, long: Sequence[float], moments: int) -> Array:
    """Where the ends of a row of trailers are over a stride, from the one that is led, ahead and to the right. `lead` tells where that is at some shares of a stride, and it goes a whole stride ahead in each.

    They begin straight behind it and are towed until one stride is like the one before.
    """
    fine = FINE // moments * moments
    way = lead(np.arange(fine + 1) / fine)
    if np.abs(way[-1] - way[0] - [stride, 0.0]).max() > 1e-6 * stride:
        raise ValueError("what is led does not go a stride ahead in a stride")
    ends = way[0] - np.column_stack([np.r_[0.0, np.cumsum(long)], np.zeros(len(long) + 1)])
    for _ in range(MOST):
        rows = [ends.copy()]
        for place in way[1:]:
            ends[0] = place
            for n, reach in enumerate(long):
                off = ends[n + 1] - ends[n]
                ends[n + 1] = ends[n] + off * (reach / np.hypot(*off))
            rows.append(ends.copy())
        ends = ends - [stride, 0.0]
        if np.abs(ends - rows[0]).max() <= SETTLED * stride:
            return np.array(rows[:-1])[:: fine // moments]
    raise ValueError("the tail does not settle")


def headings(ends: Array) -> Array:
    """Which way each length of such a row points, from its back end to its front one."""
    off = ends[..., :-1, :] - ends[..., 1:, :]
    out: Array = np.degrees(np.arctan2(off[..., 1], off[..., 0]))
    return out

