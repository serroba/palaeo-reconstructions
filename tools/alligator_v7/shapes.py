"""Least-squares spheres and cylinders for joint landmarks. No species or bone named.

Gatesy et al. 2022 (doi:10.1111/joa.13635) build joint frames from spheres
and cylinders fitted to articular surfaces. The sphere fit is trimesh's. The
cylinder fit is SciPy's robust least squares on distance from an axis.
"""

import numpy as np
import trimesh
from scipy.optimize import least_squares


def fit_sphere(points):
    """Centre, radius and RMS distance of `points` from the fitted sphere."""
    points = np.asarray(points, float)
    centre, radius, _ = trimesh.nsphere.fit_nsphere(points)
    miss = np.linalg.norm(points - centre, axis=1) - radius
    return {
        "centre": np.asarray(centre, float),
        "radius": float(radius),
        "rms": float(np.sqrt((miss**2).mean())),
        "count": len(points),
    }


def fit_cylinder(points, axis, scale=0.5):
    """Axis, a point on it, radius and misfit of a cylinder through `points`.

    `axis` is a first guess and fixes the sign of the result. The returned
    centre is the middle of the points' extent along the axis. A soft L1 loss
    with `scale` in the points' units keeps stray surface from steering it.
    """
    points = np.asarray(points, float)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    start = points.mean(0)
    e1 = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)

    def unpack(p):
        d = axis + p[0] * e1 + p[1] * e2
        return d / np.linalg.norm(d), start + p[2] * e1 + p[3] * e2, p[4]

    def miss(p):
        d, o, r = unpack(p)
        q = points - o
        return np.linalg.norm(q - np.outer(q @ d, d), axis=1) - r

    q = points - start
    guess = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1).mean()
    p = least_squares(miss, [0, 0, 0, 0, guess], loss="soft_l1", f_scale=scale).x
    d, o, r = unpack(p)
    along = (points - o) @ d
    residual = miss(p)
    return {
        "axis": d,
        "centre": o + (along.min() + along.max()) / 2 * d,
        "radius": float(r),
        "rms": float(np.sqrt((residual**2).mean())),
        "median_miss": float(np.median(abs(residual))),
        "count": len(points),
    }


def facing_patch(vertices, normals, centre, reach, facing):
    """Mask of surface within `reach` of `centre` whose normals look at it."""
    to = centre - vertices
    distance = np.linalg.norm(to, axis=1)
    cosine = (to * normals).sum(1) / np.maximum(distance, 1e-9)
    return (distance < reach) & (cosine > facing)


def fit_socket(vertices, normals, start, reach, facing, rounds=1):
    """Sphere through the concave surface around `start`.

    More `rounds` reselect the surface around each new centre. On an open,
    shallow socket that can creep toward neighbouring surface, so one round
    from a good start is the default.
    """
    centre = np.asarray(start, float)
    for _ in range(rounds):
        mask = facing_patch(vertices, normals, centre, reach, facing)
        fit = fit_sphere(vertices[mask])
        centre = fit["centre"]
    return fit | {"mask": mask}
