"""Take the edges off a skin that was joined from parts.

Every corner is drawn towards the middle of its neighbours, over and over, by as
much as it is told to give. A toe is told to give next to nothing and keeps its
shape; a trunk gives freely, and the edge of an outline in it goes.

Only numpy is used, as Blender's own Python has no scipy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# How much of the way a corner that gives freely goes at once.
STEP = 0.5


def edges(faces: Any) -> Any:
    """The two corners of every side of every face. One that two faces share is told twice, for every corner alike on a closed skin."""
    return np.concatenate([np.stack([faces[:, n], faces[:, (n + 1) % faces.shape[1]]], axis=1) for n in range(faces.shape[1])])


def around(values: Any, sides: Any) -> Any:
    """The mean of each corner's neighbours."""
    flat = values.reshape(len(values), -1)
    count = np.maximum(np.bincount(sides.ravel(), minlength=len(flat)), 1)
    out = [np.bincount(sides[:, 0], column[sides[:, 1]], len(flat)) + np.bincount(sides[:, 1], column[sides[:, 0]], len(flat)) for column in flat.T]
    return (np.stack(out, axis=1) / count[:, None]).reshape(values.shape)


def spread(values: Any, sides: Any, times: int) -> Any:
    """One number at each corner evened out with its neighbours' so many times."""
    for _ in range(times):
        values = around(values, sides)
    return values


def smoothed(points: Any, faces: Any, give: Any, times: int) -> Any:
    """The skin with every corner drawn so many times towards the middle of its neighbours, by as much as it gives, from nought to one."""
    sides = edges(faces)
    for _ in range(times):
        points = points + STEP * give[:, None] * (around(points, sides) - points)
    return points


def held(points: Any, faces: Any) -> tuple[float, Any]:
    """How much a closed skin holds, and the middle of that."""
    triangles = np.concatenate([faces[:, [0, n, n + 1]] for n in range(1, faces.shape[1] - 1)])
    one, two, three = (points[triangles[:, n]] for n in range(3))
    each = np.einsum("ij,ij->i", one, np.cross(two, three)) / 6.0
    return float(each.sum()), ((one + two + three) / 4.0 * each[:, None]).sum(axis=0) / each.sum()
