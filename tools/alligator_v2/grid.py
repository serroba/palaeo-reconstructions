"""Shared 1 mm sampling frame in V1 world coordinates."""

import os
from pathlib import Path

import numpy as np
import trimesh as tm

BASE = Path(os.getenv("BASELINE", "../alligator"))
OUT = Path("assets")
LO = np.array([-540.123, -140.456, -80.237])
SHAPE = (1080, 280, 160)


def read(k, p):
    d = np.load(
        (OUT if k in ("new", "red", "rose", "wine", "peach") else BASE / "assets")
        / f"{k}-{p}.npz"
    )
    return tm.Trimesh(d["v"], d["f"], process=False)


def raster(m):
    """Intersect vertical rays with triangles, integrating oriented crossings."""
    v = np.asarray(m.vertices) - LO
    assert (v > 0).all() and (v < np.array(SHAPE) - 1).all(), m.bounds
    low = np.floor(v.min(0)).astype(int)
    shape = np.ceil(v.max(0)).astype(int) + 1 - low
    hits = np.zeros(shape, np.int16)
    for i in range(0, len(m.faces), 5000):
        p = v[m.faces[i : i + 5000]] - low
        starts = np.ceil(p[:, :, :2].min(1)).astype(int)
        span = np.floor(p[:, :, :2].max(1)).astype(int) - starts + 1
        a, b, c = p.transpose(1, 0, 2)
        b = b - a
        c = c - a
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        count = span.prod(1) * (abs(det) > 1e-12)
        idx = np.repeat(np.arange(len(count)), count)
        k = np.arange(len(idx)) - np.repeat(np.cumsum(count) - count, count)
        x = starts[idx, 0] + k // span[idx, 1]
        y = starts[idx, 1] + k % span[idx, 1]
        dx = x - a[idx, 0]
        dy = y - a[idx, 1]
        u = (dx * c[idx, 1] - dy * c[idx, 0]) / det[idx]
        w = (dy * b[idx, 0] - dx * b[idx, 1]) / det[idx]
        valid = (u >= 0) & (w >= 0) & (u + w <= 1)
        j = idx[valid]
        z = np.ceil(a[j, 2] + b[j, 2] * u[valid] + c[j, 2] * w[valid]).astype(int)
        np.add.at(hits, (x[valid], y[valid], z), np.sign(det[j]).astype(np.int16))
    np.cumsum(hits, axis=2, out=hits)
    bad = hits[:, :, -1] != 0
    hits[bad] = 0
    mask = hits != 0
    return tuple(slice(i, i + n) for i, n in zip(low, shape)), mask, int(bad.sum())


def union(meshes):
    grid = np.zeros(SHAPE, bool)
    for m in meshes:
        sl, inside, bad = raster(m)
        grid[sl] |= inside
        if bad:
            print("Discarded unclosed rays:", bad)
    return grid
