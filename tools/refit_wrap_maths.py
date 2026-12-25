"""The arithmetic of bringing a skin towards its bones by one amount for each region.

`tools/rex_wrap.py` asks Blender's Shrinkwrap where each point of a skin
would lie on a solid drawn round a region's bones, and keeps that move as a
shape key. A key's value is how far along the move the skin is taken: at
nothing the skin is as it was, at one it lies on the solid. This is what is
worked out from those moves. No Blender in it.

`blended` is the skin at some amounts and `enclosed` what a closed skin
holds. `reached` finds the amount at which a measure that falls as the skin
goes in comes down to the value wanted. It stops at the solid: a skin is
never taken past its bones. `settled` does that for several regions that
share skin where they meet, each in turn until none of them changes.
"""

from collections.abc import Callable, Mapping

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Faces = npt.NDArray[np.int64]

# How many times the search for an amount is halved.
HALVINGS = 40


def blended(rest: Array, moves: Mapping[str, Array], amounts: Mapping[str, float]) -> Array:
    """Every point of a skin after each region's move is taken by its amount."""
    points: Array = rest.copy()
    for name, amount in amounts.items():
        if amount:
            points += amount * moves[name]
    return points


def enclosed(points: Array, faces: Faces) -> float:
    """What a closed skin of triangles holds, whichever way its faces are wound."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return abs(float((a * np.cross(b, c)).sum())) / 6


def reached(measure: Callable[[float], float], wanted: float, halvings: int = HALVINGS) -> float:
    """The amount between nothing and one at which a falling measure comes down to `wanted`.

    Nothing where the measure is no more than that before anything is
    moved. One where it is still more with the skin on the solid: the
    bones are reached first.
    """
    if measure(0.0) <= wanted:
        return 0.0
    if measure(1.0) >= wanted:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(halvings):
        middle = (low + high) / 2
        if measure(middle) > wanted:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def settled(
    measures: Mapping[str, Callable[[Mapping[str, float]], float]],
    wanted: Mapping[str, float],
    rounds: int = 8,
    near: float = 1e-6,
) -> tuple[dict[str, float], int]:
    """An amount for each region at which its own measure comes down to what is wanted.

    A region's measure takes every region's amount, because regions share
    skin where they meet. Each is fitted in the order given with the others
    as they stand, again and again until no amount changes by more than
    `near`. Returns the amounts and how many rounds that took.
    """
    amounts = dict.fromkeys(measures, 0.0)
    for count in range(1, rounds + 1):
        most = 0.0
        for name, measure in measures.items():

            def alone(amount: float, name: str = name, measure: Callable[[Mapping[str, float]], float] = measure) -> float:
                return measure({**amounts, name: amount})

            found = reached(alone, wanted[name])
            most = max(most, abs(found - amounts[name]))
            amounts[name] = found
        if most <= near:
            return amounts, count
    raise ValueError(f"the amounts had not settled after {rounds} rounds")


def missed(found: float, wanted: float, amount: float) -> float:
    """By what share a measure misses what was wanted, where its amount was free to bring it there.

    A region left as it was because it already held less, and one taken
    all the way to its bones, were never free: they miss by nothing here.
    """
    if amount <= 0.0 and found <= wanted:
        return 0.0
    if amount >= 1.0 and found >= wanted:
        return 0.0
    return abs(found / wanted - 1)
