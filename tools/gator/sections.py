"""Muscle bellies as rings of vertices: sample, measure and reshape them (mm).

A belly is stored as sections of `N` vertices each, femur end first. The
first three names are V4's, from its `wrap.py`. The rest are V5's, from its
`hip.py`. Both are unchanged, so V6 and V7 rebuild to the same numbers.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

N = 32


def volume(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return (a * np.cross(b, c)).sum() / 6


def samples(v, f):
    # Subdivide long triangles to keep the maximum edge under 1 mm.
    tri = v[f]
    tri = tri[(tri[:, :, 0].max(1) > -56) & (tri[:, :, 0].min(1) < 250)]
    out = []
    while len(tri):
        big = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1) > 1
        out.append(tri[~big].reshape(-1, 3))
        a, b, c = tri[big].transpose(1, 0, 2)
        ab = (a + b) / 2
        bc = (b + c) / 2
        ca = (c + a) / 2
        tri = np.concatenate(
            [
                np.stack(s, axis=1)
                for s in [(a, ab, ca), (b, ab, bc), (c, ca, bc), (ab, bc, ca)]
            ]
        )
    return np.unique(np.vstack(out), axis=0)


def frame(d, t):
    rows = d["frames"]
    if len(rows) == 1:
        return rows[0].astype(float)
    i = (len(rows) - 1) * t
    return rows[int(i)].astype(float) * (1 - i % 1) + rows[int(np.ceil(i))].astype(
        float
    ) * (i % 1)


def limit_radii(origin, rays, tree, margin):
    # Maximum radius before a ring ray encounters a sphere around the
    # sampled skeleton or an adjacent muscle. Only proximal rings change.
    n = len(origin)
    limit = np.full((n, N), 60.0)
    near = tree.query_ball_point(origin, 20.0)
    for i, indices in enumerate(near):
        delta = tree.data[indices] - origin[i]
        delta = delta[abs(delta[:, 0]) < margin]
        if not len(delta):
            continue
        proj = delta @ rays[i].T
        disc = margin**2 - (delta * delta).sum(1, keepdims=True) + proj**2
        hit = np.where((proj > 0) & (disc > 0), proj - np.sqrt(disc.clip(0)), 60)
        limit[i] = hit.min(0, initial=60.0)
    return limit


def reshape(v, f, sign, short, delta, tree, target):
    # Change the proximal sections in the longitudinal direction and
    # compensate each section's radius for longitudinal strain.
    ring = v.reshape(-1, N, 3)
    rest = ring.mean(1)
    x = rest[:, 0]
    start = x[0]
    reach = 1 if short else 21
    blend = np.clip((reach - x) / (reach - start), 0, 1)
    center = rest.copy()
    center[:, 0] += delta[0] * blend * 0.88
    center[:, 1] += delta[1] * blend**1.6 * 0.80
    center[:, 2] += delta[2] * blend**1.6 * 0.86
    diff = ring - rest[:, None, :]
    radius = np.linalg.norm(diff, axis=2)
    rays = diff / radius[:, :, None]
    length = np.gradient(center[:, 0]) / np.gradient(x)
    assert length.min() > 0.4
    correction = 1 / np.sqrt(gaussian_filter1d(length, 1.3))
    desired = radius * correction[:, None]
    cap = np.full_like(radius, 60.0)
    active = x < reach + 3
    cap[active] = limit_radii(center[active], rays[active], tree, 1.22)
    if cap.min() <= 0:
        raise ValueError((sign, short, cap.min(), center[cap.min(1).argmin()]))
    # Keep the V4 solution unchanged outside the hip. Redistribute volume
    # in free directions near the femur rather than thickening the tail.
    weight = np.clip((reach + 4 - x) / 8, 0, 1)[:, None]
    scale = 1.0
    for _ in range(12):
        wanted = desired * (1 + (scale - 1) * weight)
        frac = np.minimum(1.0, cap / wanted)
        for width in (1.25, 0.9):
            frac = np.minimum(
                frac, gaussian_filter(frac, (width, 1.0), mode=("nearest", "wrap"))
            )
        frac = np.minimum(
            frac + 0.014, gaussian_filter(frac, (0.62, 0.6), mode=("nearest", "wrap"))
        )
        out = (center[:, None, :] + rays * (wanted * frac)[:, :, None]).reshape(-1, 3)
        error = target / volume(out, f) - 1
        if abs(error) < 0.0000008:
            break
        scale *= 1 + error * (0.65 if short else 2.25)
    return out


def measure(v):
    rings = v.reshape(-1, N, 3)
    c = rings.mean(1)
    offsets = rings - c[:, None, :]
    areas = (
        np.linalg.norm(np.cross(offsets, np.roll(offsets, -1, 1)).sum(1), axis=1) / 2
    )
    return np.linalg.norm(np.diff(c, axis=0), axis=1).sum(), areas
