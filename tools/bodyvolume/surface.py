"""The volume inside a closed surface, with NumPy alone.

Blender's own Python has NumPy and no SciPy, so the study that is built
there and the plan that is written outside it both measure with this file.
A face is wound to face outward, and is fanned into triangles from its
first corner.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def fan(faces: Sequence[Sequence[int]]) -> NDArray[np.int64]:
    """Every face as triangles fanned from its first corner."""
    return np.array(
        [
            (face[0], face[at], face[at + 1])
            for face in faces
            for at in range(1, len(face) - 1)
        ],
        dtype=np.int64,
    ).reshape(-1, 3)


def enclosed(points: Array, faces: Sequence[Sequence[int]]) -> float:
    """Volume inside a closed surface whose faces are wound to face outward.

    Each triangle adds the pyramid it makes with the origin, counted as
    negative where the triangle faces the origin. On a closed surface the
    total does not depend on where the origin is.
    """
    corners = fan(faces)
    a, b, c = (points[corners[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def closed(faces: Sequence[Sequence[int]]) -> bool:
    """True if every edge is used once in each direction, as a closed surface's is."""
    seen: set[tuple[int, int]] = set()
    for face in faces:
        for at, start in enumerate(face):
            edge = (int(start), int(face[(at + 1) % len(face)]))
            if edge in seen:
                return False
            seen.add(edge)
    return all((end, start) in seen for start, end in seen)
