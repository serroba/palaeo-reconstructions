"""What three footprints in a row say of how far apart the two feet's lines were.

A trackway is measured print by print. A pace is the distance from one
footprint to the next, which is of the other foot, and a stride the
distance from one footprint to the next of the same foot. Two paces in a
row and the stride between their ends are the three sides of a triangle
whose corners are three footprints.

How far the middle footprint lies from the line through the other two is
that triangle's height over the stride. In a trackway that runs straight
it is how far apart the left foot's line and the right foot's line are.
The angle between the two paces at the middle footprint is what a
trackway's table calls its pace angulation. Both follow from the three
lengths alone, in whatever unit they are given.
"""

from __future__ import annotations

import math


def sides(first: float, second: float, stride: float) -> tuple[float, float, float]:
    """Two paces and the stride between their ends, refused unless they are the sides of a triangle."""
    if min(first, second, stride) <= 0:
        raise ValueError("a pace and a stride are each more than nought")
    if first + second < stride or abs(first - second) > stride:
        raise ValueError(f"paces of {first:g} and {second:g} and a stride of {stride:g} are the sides of no triangle")
    return float(first), float(second), float(stride)


def beside(first: float, second: float, stride: float) -> float:
    """How far the middle of three footprints lies from the line through the other two, by Heron's rule."""
    first, second, stride = sides(first, second, stride)
    half = (first + second + stride) / 2
    return 2 * math.sqrt(max(half * (half - first) * (half - second) * (half - stride), 0.0)) / stride


def angulation(first: float, second: float, stride: float) -> float:
    """The angle between two paces in a row at the footprint they share, in degrees."""
    first, second, stride = sides(first, second, stride)
    return math.degrees(math.acos(max(-1.0, min(1.0, (first**2 + second**2 - stride**2) / (2 * first * second)))))
