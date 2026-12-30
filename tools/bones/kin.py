"""A walk guessed for an animal from its relatives' walks and its own bones.

A base model stands for a line of animals. A new animal of the line has its
own bones, which give its joints and how long its leg is, and no recorded
walk. Here its walk is told as the eight numbers of `few.py`, each the middle
one of its relatives', as shares of the length of the leg. The hip's height
is the exception, since in a line whose large animals stand straighter it
goes by size: a straight line through the relatives, over the length of the
leg in steps of ten.

Every relative counts once, however many of its walks were recorded. Nothing
here knows of any animal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass, replace

import numpy as np

from .few import Few
from .simm import Array


@dataclass(frozen=True)
class Relative:
    """An animal whose walks were recorded: how long its leg is in metres, and its walks' numbers with every length a share of that."""

    name: str
    reach: float
    walks: tuple[Few, ...]


def reach(joints: Array) -> float:
    """How long a leg is from the hip by way of its joints to the foot's point, over every moment of a record: the middle one of each piece, added up."""
    return float(sum(np.median(np.linalg.norm(joints[:, n + 1] - joints[:, n], axis=1)) for n in range(joints.shape[1] - 1)))


def middle(walks: Sequence[Few]) -> Few:
    """Each number's middle one, over the walks that have it."""

    def of(row: Sequence[float]) -> float:
        there = [one for one in row if math.isfinite(one)]
        return float(np.median(there)) if there else math.nan

    return Few(*(of(row) for row in zip(*(astuple(one) for one in walks), strict=True)))


def rises(relatives: Sequence[Relative]) -> tuple[float, float]:
    """How the hip's height goes with size: how much higher it is, as a share of the leg, for a leg ten times as long, and how high for a leg of a metre."""
    longs = np.log10([one.reach for one in relatives])
    if np.ptp(longs) < 1e-9:
        raise ValueError("relatives all of one size do not say how the hip's height goes with size")
    slope, at_one = np.polyfit(longs, [middle(one.walks).hip for one in relatives], 1)
    return float(slope), float(at_one)


def guessed(relatives: Sequence[Relative], long: float, sized: bool = True) -> Few:
    """The numbers of an animal with a leg so many metres long, in metres. Unless `sized`, the hip's height is the relatives' middle one like the others."""
    share = middle([middle(one.walks) for one in relatives])
    if sized:
        slope, at_one = rises(relatives)
        share = replace(share, hip=at_one + slope * math.log10(long))
    return share.times(long)
