"""Anatomical frames taken from the bones themselves, for any bilateral animal.

Nothing here knows about alligators. A study supplies bone vertices in its own
units and gets back a sagittal plane, right-handed anatomical frames and the
six joint coordinates between two of them.
"""

from typing import Any

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Every array here holds 64-bit floats. The annotations do not record shapes.
Array = NDArray[np.float64]


def reflection(normal: ArrayLike, offset: float) -> Array:
    """4×4 mirror across the plane normal·x = offset."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    m = np.eye(4)
    m[:3, :3] -= 2 * np.outer(n, n)
    m[:3, 3] = 2 * offset * n
    return m


def sagittal_plane(
    points: ArrayLike, normal: ArrayLike = (0, 1, 0), offset: float = 0.0
) -> dict[str, Any]:
    """Plane that best maps a bilateral bone onto itself.

    Mirror the points across a first guess, register the copy back onto the
    original with trimesh's rigid ICP, and read the plane from the combined
    transform. `slip` is how far that transform is from a pure mirror. It
    stays near zero only when the bone really is bilaterally symmetric.
    """
    p = np.asarray(points, float)
    first = reflection(normal, offset)
    mirrored = p @ first[:3, :3].T + first[:3, 3]
    fit, moved, _ = trimesh.registration.icp(
        mirrored, p, threshold=1e-9, max_iterations=400, reflection=False, scale=False
    )
    both = fit @ first
    vectors = np.linalg.eigh((both[:3, :3] + both[:3, :3].T) / 2)[1]
    n = vectors[:, 0]
    guess = np.asarray(normal, float)
    n = n * np.sign(n @ guess)
    d = both[:3, 3] @ n / 2
    tree = cKDTree(p)
    rms = [float(np.sqrt((tree.query(q)[0] ** 2).mean())) for q in (mirrored, moved)]
    return {
        "normal": n,
        "offset": float(d),
        "reflection": reflection(n, d),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(n @ guess, -1, 1)))),
        "rms_before": rms[0],
        "rms_after": rms[1],
        "slip": float(np.linalg.norm(both - reflection(n, d))),
        "points": len(p),
    }


def frame(
    origin: ArrayLike, primary: ArrayLike, secondary: ArrayLike, order: str = "xyz"
) -> Array:
    """Right-handed 4×4 frame, columns are the frame's axes in study coordinates.

    `primary` is kept exactly. `secondary` is made perpendicular to it. `order`
    names which axes they are, then the one completed by the cross product,
    for example "zxy" when the primary direction is the frame's Z axis.
    """
    a = np.asarray(primary, float)
    a = a / np.linalg.norm(a)
    b = np.asarray(secondary, float)
    b = b - (b @ a) * a
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    i, j, k = ("xyz".index(s) for s in order)
    if (j - i) % 3 != 1:
        c = -c
    m = np.eye(4)
    m[:3, i], m[:3, j], m[:3, k] = a, b, c
    m[:3, 3] = origin
    assert np.isclose(np.linalg.det(m[:3, :3]), 1)
    return m


def joint_coordinates(
    proximal: Array, distal: Array, sequence: str = "ZYX"
) -> tuple[Array, Array]:
    """Six joint coordinates of the distal frame relative to the proximal one.

    Angles are intrinsic Euler angles in degrees in the order given, so "ZYX"
    is a first rotation about the proximal Z, a floating Y and the distal X.
    Translations are the distal origin expressed along the proximal axes.
    """
    rel = np.linalg.inv(proximal) @ distal
    angles = Rotation.from_matrix(rel[:3, :3]).as_euler(sequence, degrees=True)
    return angles, rel[:3, 3].copy()


def from_joint_coordinates(
    proximal: Array, angles: ArrayLike, translation: ArrayLike, sequence: str = "ZYX"
) -> Array:
    """Distal frame for the given joint coordinates. Inverse of the above."""
    rel = np.eye(4)
    rel[:3, :3] = Rotation.from_euler(sequence, angles, degrees=True).as_matrix()
    rel[:3, 3] = translation
    return proximal @ rel


def rigid(a: Array, b: Array) -> Array:
    """Rigid transform carrying frame `a` onto frame `b`."""
    return b @ np.linalg.inv(a)
