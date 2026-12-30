"""How far a skin is pulled and squeezed, triangle by triangle, between two ways it lies.

A flat triangle that becomes another one is longer in one direction than it
was and shorter in the one across it. Those two amounts are the square roots
of the eigenvalues of the change of its metric, which needs no choice of axes
and does not notice a turn. One is a length kept, two is twice as long.
"""

from __future__ import annotations

import numpy as np

from .simm import Array
from .skin import Faces


def pulled(rest: Array, now: Array, faces: Faces) -> tuple[Array, Array, Array]:
    """For each triangle how many times as long it is now where it is shortened most and where it is lengthened most, and how large it was. One that had no size is told as unchanged."""
    first, second = (points[faces[:, 1:]] - points[faces[:, :1]] for points in (rest, now))
    was, being = (np.einsum("nik,njk->nij", sides, sides) for sides in (first, second))
    size = was[:, 0, 0] * was[:, 1, 1] - was[:, 0, 1] ** 2
    flat = size <= 1e-18
    under = np.where(flat, 1.0, size)
    # Of the metric now measured by the metric then: half its trace, and its determinant.
    half = (was[:, 1, 1] * being[:, 0, 0] - 2 * was[:, 0, 1] * being[:, 0, 1] + was[:, 0, 0] * being[:, 1, 1]) / under / 2
    whole = (being[:, 0, 0] * being[:, 1, 1] - being[:, 0, 1] ** 2) / under
    away = np.sqrt(np.maximum(half**2 - whole, 0.0))
    least, most = (np.where(flat, 1.0, np.sqrt(np.maximum(half + sign * away, 0.0))) for sign in (-1.0, 1.0))
    return least, most, np.sqrt(np.maximum(size, 0.0)) / 2


def shares(rest: Array, now: Array, faces: Faces, far: float) -> tuple[float, float]:
    """What share of a skin, by its size at rest, is pulled to more than `far` times its length, and what share is squeezed to less than one over that."""
    least, most, size = pulled(rest, now, faces)
    return float(size[most > far].sum() / size.sum()), float(size[least < 1 / far].sum() / size.sum())
