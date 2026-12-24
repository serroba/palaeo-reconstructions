"""Lay a thin link from a muscle to its bone, clear of the bone between (mm).

V4's planner and tube, from its `wrap.py`, unchanged.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator


def plan(p, q, tree):
    # Shortest smooth sampled path with a soft obstacle barrier. The bone
    # attachment is allowed contact. Keep a taper on the last few samples.
    from scipy.optimize import minimize

    n = max(10, int(np.ceil(np.linalg.norm(q - p) / 0.65)))
    t = np.linspace(0, 1, n + 1)
    initial = p + (q - p) * t[:, None]
    # Search a small set of bowed paths before relaxing the samples.
    # A straight starting guess can get trapped inside a thin process.
    t3 = t[None, :, None]
    axis = np.linspace(-1, 1, 5)
    variations = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    offset = variations * min(10, 0.85 * np.linalg.norm(p - q))
    pilots = initial + np.sin(np.pi * t3) * offset[:, None, :]
    obstacles = tree.query(pilots)[0]
    arc = np.linalg.norm(np.diff(pilots, axis=1), axis=2)
    # Use actual distance from the endpoint when tapering the constraint.
    taper = np.minimum(1, np.linalg.norm(pilots - q, axis=2) / 2)
    penalty = np.maximum(1.32 * taper - obstacles, 0)
    pilot = pilots[np.argmin(arc.sum(1) + 200 * (penalty**2).sum(1))]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pilot, axis=0), axis=1))]
    initial = PchipInterpolator(arc, pilot)(t * arc[-1])
    ramp = np.clip((1 - t) * arc[-1] / 2, 0, 1)

    def energy(z):
        curve = initial.copy()
        curve[1:-1] = z.reshape(-1, 3)
        diff = np.diff(curve, axis=0)
        bend = np.diff(diff, axis=0)
        value = (diff**2).sum() + 3 * (bend**2).sum()
        grad = np.zeros_like(curve)
        # Guard against steps jumping over an obstacle.
        lengths = np.linalg.norm(diff, axis=1)
        excess = np.maximum(0, lengths - arc[-1] / n * 1.15)
        value += 350 * excess @ excess
        spacing = 700 * diff * (excess / np.maximum(1e-9, lengths))[:, None]
        grad[1:] += spacing
        grad[:-1] -= spacing
        grad[1:] += 2 * diff
        grad[:-1] -= 2 * diff
        grad[:-2] += 6 * bend
        grad[1:-1] -= 12 * bend
        grad[2:] += 6 * bend
        dist, idx = tree.query(curve, k=5)
        delta = curve[:, None] - tree.data[idx]
        gap = np.minimum(dist - 1.38 * ramp[:, None], 0)
        value += 18 * (gap**2).sum()
        grad += 36 * (gap[:, :, None] * delta / np.maximum(dist[:, :, None], 1e-8)).sum(
            1
        )
        return value, grad[1:-1].ravel()

    sol = minimize(
        energy,
        initial[1:-1].ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200},
    )
    path = initial.copy()
    path[1:-1] = sol.x.reshape(-1, 3)
    return path


def tube(path):
    # Parallel transport a thin span. Endpoints coincide with the two hosts.
    unit = lambda v: v / np.linalg.norm(v)
    tangents = np.gradient(path, axis=0)
    b = unit(np.cross(tangents[0], np.eye(3)[np.argmin(abs(tangents[0]))]))
    a = 2 * np.pi * np.arange(12) / 12
    rings = []
    for i, d in enumerate(tangents[1:-1], 1):
        d = unit(d)
        b = unit(b - np.dot(b, d) * d)
        radius = min(
            0.50,
            0.22 * np.linalg.norm(path[i] - path[-1]),
            0.38 * np.linalg.norm(path[i] - path[0]),
        )
        rings.append(
            path[i]
            + radius * (np.outer(np.cos(a), b) + np.outer(np.sin(a), np.cross(d, b)))
        )
    verts = np.vstack([path[0], *rings, path[-1]])
    i = np.arange(12) + 1
    j = i % 12 + 1
    end = 12 * (len(rings) - 1)
    u = np.arange(end) + 1
    v = u + 1 - 12 * (u % 12 == 0)
    f = np.vstack(
        [
            np.c_[0 * i, j, i],
            np.c_[u, v, u + 12],
            np.c_[u + 12, v, v + 12],
            np.c_[i + end, j + end, 0 * i + len(verts) - 1],
        ]
    )
    return verts, f
