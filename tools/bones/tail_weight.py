"""Share a tail's weight among its bones, and say where that puts the weight of the animal it hangs from.

A body's mass centre is the mean of its parts' mass centres, each counted
by its mass. So when one part of a body moves and the rest stays, the
body's centre goes the same way as the part's, by the part's share of the
whole: a tail that is a tenth of an animal and whose own centre goes a
metre to the side takes the animal's centre a tenth of a metre with it.
That is all the mechanics here. It is statics: it says where the weight of
a pose falls and nothing of a body that is moving.

What a bone carries is not known from the bone. `hull` gives the smallest
skin with no hollows round each vertebra, whose volumes `shares` turns
into shares of the tail, so where the bones stand widest the tail is taken
to be heaviest. `leaning` finds how much more steeply the weight has to fall away
along the tail for a chosen share of it to lie behind a chosen vertebra.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import simm, sweep
from .simm import Array

# Halvings of the stretch a power is looked for in: enough that it stops at the last bit.
HALVINGS = 80


def hull(points: Array) -> tuple[float, Array]:
    """The volume of the smallest skin with no hollows round some points, and the centre of what it holds."""
    # Blender's own Python has no SciPy and never asks for a hull: the table it draws from holds what was found.
    from scipy.spatial import ConvexHull

    points = np.asarray(points, dtype=np.float64)
    skin = ConvexHull(points)
    inside = points[skin.vertices].mean(axis=0)
    faces = points[skin.simplices]
    # Each face and the place inside make a pyramid of three sides.
    volumes = np.abs(np.einsum("ij,ij->i", faces[:, 0] - inside, np.cross(faces[:, 1] - inside, faces[:, 2] - inside))) / 6.0
    centres = (faces.sum(axis=1) + inside) / 4.0
    total = float(volumes.sum())
    centre: Array = (volumes[:, None] * centres).sum(axis=0) / total
    return total, centre


def shares(volumes: Array, power: float = 1.0) -> Array:
    """What share of the tail each bone carries: by its volume, or by a power of it."""
    volumes = np.asarray(volumes, dtype=np.float64)
    if volumes.ndim != 1 or not len(volumes) or bool(np.any(volumes <= 0.0)):
        raise ValueError("a volume for every bone, and each more than nothing")
    raised = (volumes / volumes.max()) ** power
    out: Array = raised / raised.sum()
    return out


def behind(held: Array, bone: int) -> float:
    """The share of the tail that lies behind a bone, counted from one at the hip."""
    if not 0 <= bone <= len(held):
        raise ValueError(f"the tail has bones 1 to {len(held)}")
    return float(np.asarray(held)[bone:].sum())


def leaning(volumes: Array, bone: int, share: float, most: float = 8.0) -> float:
    """The power of the bones' volumes by which a share of the tail lies behind a bone."""
    low, high = 0.0, most
    if not behind(shares(volumes, high), bone) <= share <= behind(shares(volumes, low), bone):
        raise ValueError(f"no power from nothing to {most:g} puts {share:g} of the tail behind bone {bone}")
    for _ in range(HALVINGS):
        middle = (low + high) / 2.0
        # The higher the power, the less lies far back.
        if behind(shares(volumes, middle), bone) > share:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def places(tail: sweep.Chain, centres: Array, turns: Mapping[str, float]) -> Array:
    """Where a pose puts the mass centre of each bone behind the root, one row a bone."""
    placed = tail.placed(turns)
    return np.array([simm.moved(np.asarray(centre)[None, :], placed[part])[0] for part, centre in zip(tail.parts[1:], centres, strict=True)])


def centre(tail: sweep.Chain, held: Array, centres: Array, turns: Mapping[str, float]) -> Array:
    """Where a pose puts the mass centre of the whole tail."""
    out: Array = np.asarray(held) @ places(tail, centres, turns)
    return out


def together(masses: Sequence[float] | Array, at: Array) -> tuple[float, Array]:
    """The mass of several things and where their one mass centre lies."""
    masses = np.asarray(masses, dtype=np.float64)
    total = float(masses.sum())
    if not total > 0.0:
        raise ValueError("things with no mass between them have no mass centre")
    out: Array = masses @ np.asarray(at, dtype=np.float64) / total
    return total, out


def without(total: float, at: Array, part: float, part_at: Array) -> Array:
    """Where the mass centre of a body lies once one of its parts is taken off."""
    if not 0.0 <= part < total:
        raise ValueError("a part weighs less than the whole it is taken from")
    out: Array = (total * np.asarray(at, dtype=np.float64) - part * np.asarray(part_at, dtype=np.float64)) / (total - part)
    return out
