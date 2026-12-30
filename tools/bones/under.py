"""Where an animal on two legs sets its feet, from where its weight is.

An animal that keeps walking on two legs without tipping over has the ground
press, over a whole stride and weighed by how hard it presses, straight under
its weight. The rule is not new, and `docs/bones/v30/README.md` says who used
it. So how far ahead of the hip a foot is set need not be guessed: it is how
far ahead of the hip the weight is, less how far ahead of the foot's own point
the foot presses.

The legs weigh something too, and hang from the hip one way or another by
where the foot is set. So the place is found by going round: set the foot,
pose the legs, weigh the animal, and set the foot again.

An animal that also stands on its front legs is not held by this.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from . import balance, simm
from .few import Few
from .simm import Array

# How near two rounds have to agree, in hip heights, and how many are gone at most.
WITHIN, ROUNDS = 1e-4, 12


@dataclass(frozen=True)
class Set:
    """A walk whose feet are set under its weight."""

    few: Few
    # How far ahead of the hip the weight then is, through a stride, and how many rounds it took.
    weight: float
    rounds: int


def feet(numbers: Few, weight: Callable[[Few], float], press: float, within: float = WITHIN, rounds: int = ROUNDS) -> Set:
    """The same walk with each foot set where the weight says, whatever `numbers` had for that.

    `weight` tells how far ahead of the hip the weight is through a stride
    of a walk by such numbers, and `press` is how far ahead of the foot's
    point the foot presses.
    """
    now = replace(numbers, ahead=0.0)
    for went in range(1, rounds + 1):
        there = weight(now)
        then = replace(now, ahead=there - press)
        if abs(then.ahead - now.ahead) <= within * numbers.hip:
            return Set(then, there, went)
        now = then
    raise ValueError(f"the weight and the feet do not settle in {rounds} rounds")


def apart(weight: Array, press: Array, force: Array) -> float:
    """How far the ground presses ahead of the weight over a stride, weighed by how hard it presses. `weight` is told at each moment, and the other two for each foot at each moment."""
    if force.min() < 0.0 or force.sum() <= 0.0:
        raise ValueError("a foot presses down or not at all, and one of them has to")
    # Where no force is, there is no place it is at.
    return float((np.where(force > 0.0, np.nan_to_num(press) - weight, 0.0) * force).sum() / force.sum())


def ahead_of(model: simm.Model, world: Mapping[str, Array], hip: str, way: Array) -> float:
    """How far the weight of a posed model lies from the start of a segment, along a way."""
    return float((balance.weighed(model, world)[1] - world[hip][:3, 3]) @ way)


def carried(model: simm.Model, part: str, turn: Array, by: Array) -> simm.Model:
    """The same model with the whole weight moved, by moving where one part of it is heaviest. `turn` is how that part is turned in the axes `by` is told in."""
    total, own = sum(one.mass for one in model.segments.values()), model.segments[part]
    if own.mass <= 0.0:
        raise ValueError(f"{part} weighs nothing, so nothing is moved by moving its weight")
    x, y, z = (np.asarray(own.centre, dtype=np.float64) + turn.T @ np.asarray(by, dtype=np.float64) * total / own.mass).tolist()
    return replace(model, segments={**model.segments, part: replace(own, centre=(x, y, z))})
