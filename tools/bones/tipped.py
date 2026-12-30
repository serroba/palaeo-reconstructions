"""A limb's upper bone told by three angles: how it was read here before, and how far its axes tip from level and from straight across.

Everything is along three ways: out to the animal's side, back, and down.
A bone has three axes of its own. The first runs along it toward the next
joint. The third is square to the first and points to where the lower bone
folds. The second is square to both. With the limb straight out to the side
and the lower bone folding down, the three are out, back and down.

Two readings of three angles named retraction, abduction and rotation:

- turned: the bone is turned by the first about the way down, then by the
  second about its own second axis, then by the third about itself.
- tipped: the first is how far the bone points back of straight across, the
  second how far it points above level, and the third how far its second axis
  points below level. Each is the angle between one axis and one plane.

They are the same for a bone near level that points out. For one that hangs
down they are not. Tipped angles leave one thing open: whether the third axis
points down or up, which is `over`.

It knows of no animal.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from .simm import Array

DOWN = np.array([0.0, 0.0, 1.0])


def turned(angles: Array) -> Array:
    """The axes of a bone, as columns, turned by the three angles one after another."""
    back, up, about = np.radians(np.asarray(angles, dtype=np.float64)).T
    (cb, sb), (cu, su), (ca, sa) = ((np.cos(one), np.sin(one)) for one in (back, up, about))
    along = np.stack([cb * cu, sb * cu, -su], axis=-1)
    second = np.stack([cb * su * sa - sb * ca, sb * su * sa + cb * ca, cu * sa], axis=-1)
    return np.stack([along, second, np.cross(along, second)], axis=-1)


def tipped(angles: Array, over: NDArray[np.bool_]) -> Array:
    """The axes of a bone, as columns, whose first and second tip by the three angles. `over` is where the third points up. The bone points out and not in."""
    back, up, about = np.sin(np.radians(np.asarray(angles, dtype=np.float64))).T
    along = np.stack([np.sqrt(np.maximum(1.0 - back**2 - up**2, 0.0)), back, -up], axis=-1)
    along /= np.linalg.norm(along, axis=-1, keepdims=True)
    flat = np.sqrt(np.maximum(1.0 - along[..., 2] ** 2, 1e-18))[..., None]
    level = along * [1.0, 1.0, 0.0] / flat
    # The two ways square to the bone: the steepest, and the level one.
    steep, across = DOWN * flat - level * along[..., 2:], np.cross(DOWN, level)
    share = np.clip(about[..., None] / flat, -1.0, 1.0)
    second = share * steep + np.where(over, -1.0, 1.0)[..., None] * np.sqrt(1.0 - share**2) * across
    return np.stack([along, second, np.cross(along, second)], axis=-1)


def told(axes: Array) -> Array:
    """The three angles by which a bone's axes tip."""
    out: Array = np.degrees(np.arcsin(np.clip(np.stack([axes[..., 1, 0], -axes[..., 2, 0], axes[..., 2, 1]], axis=-1), -1.0, 1.0)))
    return out


def of(upper: Array, lower: Array) -> Array:
    """The axes of an upper bone, from the way it runs and the way the lower one does."""
    along = upper / np.linalg.norm(upper, axis=-1, keepdims=True)
    third = lower - along * (along * lower).sum(axis=-1, keepdims=True)
    third /= np.linalg.norm(third, axis=-1, keepdims=True)
    return np.stack([along, np.cross(third, along), third], axis=-1)


def limb(axes: Array, bend: Array, upper: float, lower: float) -> tuple[Array, Array]:
    """Where the middle and the far joint are from the near one. `bend` is how far the lower bone is folded from straight, in degrees."""
    fold = np.radians(np.asarray(bend, dtype=np.float64))[..., None]
    middle = upper * axes[..., 0]
    return middle, middle + lower * (np.cos(fold) * axes[..., 0] + np.sin(fold) * axes[..., 2])


def smoothest(angles: Array, bend: Array, upper: float, lower: float, times: int = 2) -> NDArray[np.bool_]:
    """At which moments of a step the third axis points up: of every way in which it passes level so many times or fewer, the one that carries the far joint most evenly.

    Moments at which an angle is not known are passed over.
    """
    count = len(angles)
    best, least = np.zeros(count, dtype=bool), np.inf
    for passes in range(times + 1):
        for at in combinations(range(1, count), passes):
            over = np.zeros(count, dtype=bool)
            for first in at:
                over[first:] = ~over[first:]
            far = limb(tipped(angles, over), bend, upper, lower)[1]
            far = far[np.isfinite(far).all(axis=1)]
            jerks = float((np.diff(far, n=2, axis=0) ** 2).sum())
            if jerks < least:
                best, least = over, jerks
    return best
