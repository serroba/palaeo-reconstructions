"""A row of weighted lengths let down from one end until the ground takes some of it, and trailed along.

Seen from the side, a place is told ahead and up, and the row goes back from
its first joint. A turn is in radians and grows as what it turns points its
back end further down. What a row is hung from stays level.

Every joint has a spring that wants it straight. The row comes to rest where
its springs and its height add up to the least, with no part of its underside
below the ground. Weights are shares of a whole animal's, so a spring is told
in that weight times a length. It stands for all that holds a tail up:
ligament, skin, bone against bone, and muscle at work. Nothing here can tell
those apart.

Seen from above, the part that is held up bends evenly, and the part that lies
on the ground follows where its front end goes and never slips sideways.
`tools/bones/wave.py` has the sums of that.

It knows of no animal.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from . import wave
from .simm import Array

Whole = NDArray[np.int64]

# How finely the resting place is sought, in how many rounds at most, and how often the drag is asked again once it is known where the row rests.
FINE, ROUNDS, AGAIN = 1e-13, 800, 12
# A place is on the ground if it is no further from it than this share of the row.
LAID = 1e-4
# In how many rounds the trail and the part ahead of it are found together at most, and how near they must be, in radians.
AGREE, NEAR = 50, 1e-10


@dataclass(frozen=True)
class Row:
    """A row as it is when straight, seen from the side: its joints and its far end; the weight of each length and where it acts; some places along the underside and which length each is of; and how stiff each joint is beside the others."""

    joints: Array
    weight: Array
    middle: Array
    under: Array
    whose: Whole
    stiff: Array

    @property
    def links(self) -> Array:
        out: Array = np.diff(self.joints, axis=0)
        return out

    def higher(self, by: float) -> Row:
        """The same row hung so much higher."""
        up = np.array([0.0, by])
        return replace(self, joints=self.joints + up, middle=self.middle + up, under=self.under + up)


def tipped(places: Array, turn: Array) -> Array:
    """Some arrows seen from the side, each turned so that one that points back points down."""
    c, s = np.cos(turn), np.sin(turn)
    return np.column_stack([places[:, 0] * c - places[:, 1] * s, places[:, 0] * s + places[:, 1] * c])


@dataclass(frozen=True)
class Posed:
    """Where the joints, the weights and the underside of a row are, with each length turned so."""

    joints: Array
    middle: Array
    under: Array


def posed(row: Row, turns: Array) -> Posed:
    joints = np.vstack([row.joints[:1], row.joints[0] + np.cumsum(tipped(row.links, turns), axis=0)])
    each = np.arange(len(turns))
    at = [joints[own] + tipped(places - row.joints[own], turns[own]) for places, own in ((row.middle, each), (row.under, row.whose))]
    return Posed(joints, at[0], at[1])


def rising(joints: Array, places: Array, whose: Whole, along: int) -> Array:
    """How fast some places go up as each length is turned, or, for `along` of 1, how fast they go ahead."""
    # A turn carries an arrow (a, u) by (-u, a).
    out = np.zeros((len(places), len(joints) - 1))
    sign = 1.0 if along == 0 else -1.0
    links = np.diff(joints[:, along])
    for n, own in enumerate(whose):
        out[n, :own] = links[:own]
        out[n, own] = places[n, along] - joints[own, along]
    return sign * out


@dataclass(frozen=True)
class Rest:
    """A row at rest: the turn of each length, where all is, what share of the weight the ground takes, how far behind the first joint that acts as one, and how hard the ground pulls it back."""

    turns: Array
    at: Posed
    load: float
    centre: float
    drag: float

    @property
    def bends(self) -> Array:
        """How much further each length is turned than the one ahead of it, or than what the row hangs from."""
        out: Array = np.diff(np.r_[0.0, self.turns])
        return out


def let_down(row: Row, stiff: float, rubbing: float = 0.0) -> Rest:
    """Where the row comes to rest. `stiff` is how stiff a joint of 1 is, and `rubbing` how hard the ground pulls back on it beside what it bears."""
    # Here, as Blender has none and only draws what was found.
    from scipy.optimize import minimize

    if row.under[:, 1].min() < 0.0:
        raise ValueError("the straight row is in the ground already")
    hard = stiff * row.stiff
    each: Whole = np.arange(len(row.weight), dtype=np.int64)
    size = float(row.weight.sum() * np.abs(row.links[:, 0]).sum())
    turns, drag, first = np.zeros(len(each)), 0.0, 0
    at, load, centre = posed(row, turns), 0.0, float("nan")

    def least(turns: Array) -> tuple[float, Array]:
        at, bends = posed(row, turns), np.diff(np.r_[0.0, turns])
        pull = hard * bends
        slope = pull - np.r_[pull[1:], 0.0] + row.weight @ rising(at.joints, at.middle, each, 0) + drag * rising(at.joints, at.under[[first]], row.whose[[first]], 1)[0]
        return float(0.5 * pull @ bends + row.weight @ at.middle[:, 1] + drag * at.under[first, 0]) / size, slope / size

    above = {"type": "ineq", "fun": lambda turns: posed(row, turns).under[:, 1] / 100.0, "jac": lambda turns: rising((at := posed(row, turns)).joints, at.under, row.whose, 0) / 100.0}
    for _ in range(AGAIN if rubbing else 1):
        found = minimize(least, turns, jac=True, constraints=above, method="SLSQP", options={"maxiter": ROUNDS, "ftol": FINE})
        if not found.success or np.abs(found.x).max() > 0.5 * np.pi:
            raise ValueError(f"the row does not come to rest: {found.message}")
        turns = found.x
        at = posed(row, turns)
        on = np.flatnonzero(at.under[:, 1] < LAID * np.abs(row.links[:, 0]).sum())
        if not len(on):
            return Rest(turns, at, 0.0, float("nan"), 0.0)
        if row.whose[on].min() == 0 and len(each) > 1:
            raise ValueError("the first length lies on the ground, and what it bears cannot be told from what the hips do")
        load, centre = borne(row, hard, turns, at, drag)
        first, before = int(on[at.under[on, 0].argmax()]), drag
        drag = rubbing * load
        if abs(drag - before) < 1e-7:
            break
    return Rest(turns, at, load, centre, drag)


def borne(row: Row, hard: Array, turns: Array, at: Posed, drag: float) -> tuple[float, float]:
    """The share of the weight that the ground takes, and how far behind the first joint it acts as one.

    Something of it must be there, and not of the first length, so what its two joints bend with says what
    is left for the ground. What bends the first joint says where.
    """
    bends = np.diff(np.r_[0.0, turns])
    pull = hard * bends
    (ahead, up), weight = at.joints[1] - at.joints[0], row.weight
    # The first length is turned by its own weight, by what hangs behind it, by the ground's pull, and by its two springs.
    lever = -ahead
    own = weight[0] * (at.joints[0, 0] - at.middle[0, 0])
    after = pull[1] if len(pull) > 1 else 0.0
    load = float(weight[1:].sum() - (pull[0] - after - own + drag * -up) / lever)
    whole = float(weight @ (at.joints[0, 0] - at.middle[:, 0]))
    return load, float((whole - pull[0] - drag * at.joints[0, 1]) / load)


def touches(at: Posed, within: float) -> float:
    """How far behind the first joint the underside first comes so near the ground."""
    near = np.flatnonzero(at.under[:, 1] <= within)
    if not len(near):
        return float("nan")
    n, back = int(near[0]), at.joints[0, 0] - at.under[:, 0]
    if n == 0:
        return float(back[0])
    return float(np.interp(-within, -at.under[[n - 1, n], 1], back[[n - 1, n]]))


def outline(at: Posed, back: Array) -> Array:
    """How high the underside is so far behind the first joint."""
    order = np.argsort(-at.under[:, 0], kind="stable")
    out: Array = np.interp(back, (at.joints[0, 0] - at.under[:, 0])[order], at.under[order, 1])
    return out


# From above.


def eased(hips: Array, trail: Array, held: int) -> Array:
    """The headings of so many lengths that carry it evenly from the hips to the first that trails."""
    out: Array = hips[..., None] + (trail - hips)[..., None] * (np.arange(1, held + 1) / (held + 1))
    return out


def back_along(root: Array, headings: Array, long: Sequence[float]) -> Array:
    """Where the ends of some lengths are, ahead and to the right, going back from the first."""
    by = np.radians(headings)
    steps = np.stack([np.cos(by), np.sin(by)], axis=-1) * np.asarray(long)[:, None]
    return np.concatenate([root[..., None, :], root[..., None, :] - np.cumsum(steps, axis=-2)], axis=-2)


def trailed(root: Callable[[Array], Array], hips: Callable[[Array], Array], long: Sequence[float], held: int, stride: float, moments: int) -> Array:
    """The heading of each length at every moment, when the first so many are held up and the others lie on the ground and trail.

    Where the trail begins hangs on how the part ahead of it bends, and that on
    which way the trail points. So at every small step both are found together:
    the heading with which the first trailing length, its far end left where it
    was, reaches the end of the part that is held up.
    """
    if not 0 < held < len(long):
        raise ValueError("a trail needs some lengths held up and some on the ground")
    fine = wave.FINE // moments * moments
    share = np.arange(fine + 1) / fine
    roots, turns = root(share), np.radians(hips(share))
    if np.abs(roots[-1] - roots[0] - [stride, 0.0]).max() > 1e-6 * stride:
        raise ValueError("what is led does not go a stride ahead in a stride")
    ahead, part = np.asarray(long[:held], dtype=float), np.arange(1, held + 1) / (held + 1)

    def led(n: int, trail: float) -> tuple[Array, Array]:
        """Where the part that is held up ends, if the trail points so, and how that moves as the trail turns."""
        by = turns[n] + (trail - turns[n]) * part
        c, s = ahead * np.cos(by), ahead * np.sin(by)
        return roots[n] - [c.sum(), s.sum()], np.array([(s * part).sum(), -(c * part).sum()])

    begins, _ = led(0, 0.0)
    ends = begins - np.column_stack([np.r_[0.0, np.cumsum(long[held:])], np.zeros(len(long) - held + 1)])
    trail = 0.0
    for _ in range(wave.MOST):
        rows = []
        for n in range(fine + 1):
            for _ in range(AGREE):
                at, slope = led(n, trail)
                off = at - ends[1]
                wrong = trail - float(np.arctan2(off[1], off[0]))
                trail -= wrong / (1.0 - float(off[0] * slope[1] - off[1] * slope[0]) / float(off @ off))
                if abs(wrong) < NEAR:
                    break
            else:
                raise ValueError("the trail and what is ahead of it do not agree")
            ends[0] = led(n, trail)[0]
            for one, reach in enumerate(long[held:]):
                off = ends[one + 1] - ends[one]
                ends[one + 1] = ends[one] + off * (reach / np.hypot(*off))
            rows.append(ends.copy())
        ends = ends - [stride, 0.0]
        if np.abs(ends - rows[0]).max() <= wave.SETTLED * stride:
            shown = wave.headings(np.array(rows[:-1]))[:: fine // moments]
            return np.column_stack([eased(hips(np.arange(moments) / moments), shown[:, 0], held), shown])
    raise ValueError("the tail does not settle")


def placed(joints: Array, turns: Array, headings: Array, root: Array) -> Array:
    """How each length of a straight row moves, ahead, up and to the right, when it is turned down and then aside about its own front joint, and its front joint goes where the length ahead of it ends. `joints` are those of the straight row and its far end."""
    out, here = [], np.asarray(root, dtype=float)
    for n, (down, aside) in enumerate(zip(turns, np.radians(headings), strict=True)):
        c, s, a, b = np.cos(aside), np.sin(aside), np.cos(down), np.sin(down)
        turn = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ np.array([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]])
        by = np.eye(4)
        by[:3, :3], by[:3, 3] = turn, here - turn @ joints[n]
        out.append(by)
        here = turn @ joints[n + 1] + by[:3, 3]
    return np.array(out)
