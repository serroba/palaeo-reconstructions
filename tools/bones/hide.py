"""What a hide is coloured by and how large its painted scales are, worked out on the skin itself.

The adult's skin comes with pictures that are laid on it in some hundreds of
pieces. Anything averaged in the picture mixes pieces that are nowhere near
each other on the animal, so colours are averaged here round the skin's own
points instead.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Faces = NDArray[np.int64]
# Anything darker than this in every colour is the empty part of a picture and no skin.
EMPTY = 0.05
# How many texels wide the squares are in which the painted pattern is measured, and how much of one has to be painted.
SQUARE, PAINTED = 128, 0.98
# What is wider than this many texels is the animal's colouring and not its scales.
BROAD = 24


def linear(colours: Array) -> Array:
    """Colours as light, from how a picture keeps them."""
    kept = np.asarray(colours, dtype=np.float64)
    return np.where(kept <= 0.04045, kept / 12.92, ((kept + 0.055) / 1.055) ** 2.4)


def areas(corners: Array) -> Array:
    """How large each triangle is, in two dimensions or three."""
    one, two = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    if corners.shape[2] == 2:
        return np.asarray(np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) / 2)
    return np.asarray(np.linalg.norm(np.cross(one, two), axis=1) / 2)


def texel(skin: Array, laid: Array, size: int) -> Array:
    """How wide one texel of a picture so many texels wide is on each triangle of the skin, in the skin's own unit; nought where a triangle has no picture."""
    flat = areas(laid)
    return np.where(flat > 0, np.sqrt(areas(skin) / np.where(flat > 0, flat, 1.0)) / size, 0.0)


def at_share(values: Array, by: Array, share: float) -> float:
    """The value which such a share of the whole, weighed so, lies at or below."""
    order = np.argsort(values, kind="stable")
    run = np.cumsum(by[order])
    return float(values[order][np.searchsorted(run, share * run[-1])])


def looked_up(picture: Array, where: Array) -> Array:
    """A picture's colours at places from nought to one, its first row the lowest."""
    tall, wide = picture.shape[:2]
    across = np.clip((where[:, 0] * wide).astype(np.int64), 0, wide - 1)
    up = np.clip((where[:, 1] * tall).astype(np.int64), 0, tall - 1)
    return np.asarray(picture[up, across], dtype=np.float64)


def round_points(count: int, faces: Faces, skin: Array, laid: Array, colours: Array, each: int = 24, seed: int = 0) -> tuple[Array, Array]:
    """The colour of the skin round each point, in light, as a sum and what it was weighed by: every triangle looked at in so many places, each counted for its corners by how near it is to them."""
    total, weight = np.zeros((count, 3)), np.zeros(count)
    size = areas(skin)
    for near in np.random.default_rng(seed).dirichlet((1.0, 1.0, 1.0), each):
        seen = linear(looked_up(colours, np.einsum("c,tcd->td", near, laid)))
        for k in range(3):
            np.add.at(total, faces[:, k], seen * (near[k] * size)[:, None])
            np.add.at(weight, faces[:, k], near[k] * size)
    return total, weight


def spread(values: Array, faces: Faces, times: int) -> Array:
    """Each point's value made the mean of its own and its neighbours', so many times over."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    pairs = np.unique(np.sort(edges, axis=1), axis=0)
    out = np.array(values, dtype=np.float64)
    for _ in range(times):
        total, count = out.copy(), np.ones(len(out))
        for one, other in ((0, 1), (1, 0)):
            np.add.at(total, pairs[:, one], out[pairs[:, other]])
            np.add.at(count, pairs[:, one], 1.0)
        out = total / count.reshape(-1, *([1] * (out.ndim - 1)))
    return out


def bared(along: Array, kept: Array, start: float, wide: float) -> Array:
    """How far the painted scales are taken off each point: wholly behind a place along the animal, not at all so far ahead of it, and by less wherever a part that keeps its own holds the skin."""
    if wide <= 0:
        raise ValueError("the change from one to the other has to have a width")
    run = np.clip((start + wide - np.asarray(along)) / wide, 0.0, 1.0)
    return np.asarray(run * run * (3 - 2 * run) * (1.0 - np.clip(kept, 0.0, 1.0)))


def boxed(values: Array, by: int) -> Array:
    """A picture's running mean over squares reaching so many texels each way, taking only what is in the picture."""
    out = np.asarray(values, dtype=np.float64)
    for axis in (0, 1):
        there = out.shape[axis]
        run = np.concatenate([np.zeros_like(np.take(out, [0], axis)), np.cumsum(out, axis=axis)], axis)
        high, low = np.minimum(np.arange(there) + by + 1, there), np.maximum(np.arange(there) - by, 0)
        shape = [1, 1]
        shape[axis] = there
        out = (np.take(run, high, axis) - np.take(run, low, axis)) / (high - low).reshape(shape)
    return out


def pattern(grey: Array, painted: NDArray[np.bool_], middles: Array, square: int = SQUARE) -> tuple[Array, NDArray[np.int64]]:
    """How many texels apart the marks of a picture lie about each of some places, and which places could be asked.

    A square of the picture is taken about each place, what is broader than
    the scales is taken out of it, and the mean of its waves' frequencies is
    found, each counted by its strength. A place whose square is not painted
    almost to its edges is left out.
    """
    there = painted.astype(np.float64)
    fine = np.where(painted, grey - boxed(boxed(grey * there, BROAD), BROAD) / np.maximum(boxed(boxed(there, BROAD), BROAD), 1e-6), 0.0)
    window = np.outer(np.hanning(square), np.hanning(square))
    one = np.fft.fftfreq(square)
    waves = np.hypot(one[:, None], one[None, :])
    asked = (waves >= 3 / square) & (waves < 50 / square)
    found, which = [], []
    for k, (across, up) in enumerate(np.asarray(middles)):
        low, left = int(up) - square // 2, int(across) - square // 2
        if min(low, left) < 0 or low + square > grey.shape[0] or left + square > grey.shape[1]:
            continue
        cut = (slice(low, low + square), slice(left, left + square))
        if painted[cut].mean() < PAINTED:
            continue
        strength = np.abs(np.fft.fft2(fine[cut] * window)) ** 2
        whole = strength[asked].sum()
        if whole > 0:
            found.append(whole / (strength[asked] * waves[asked]).sum())
            which.append(k)
    return np.array(found), np.array(which, dtype=np.int64)
