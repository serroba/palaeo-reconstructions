"""Paired caudofemoral surface constraints in the V3 skeletal frame (mm)."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
)
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alligator_v3"))
from pose import apply, matrices, skin_weights

PREV = Path("../alligator-v3")
OUT = Path("assets")
stats = json.loads((PREV / "metrics.json").read_text())
joints, angles = map(np.array, (stats["joints"], stats["angles"]))
anchors = json.loads((PREV / "attachments.json").read_text())[:14]
N = 32


def source(k):
    return dict(np.load(PREV / "assets" / f"{k}.npz"))


def deform(d, mats):
    return apply(d["v"], (d["index"], d["weight"]), mats)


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


def getbones():
    fixed = []
    for k in ("Torso", "RFemur"):
        d = np.load("../alligator/assets/bones-" + k + ".npz")
        fixed.append(samples(d["v"], d["f"]))
    d = source("bones-WholeTail")
    clouds = []
    for i in range(14):
        mask = d["index"][d["f"][:, 0]] == i
        if mask.any():
            clouds.append((i, samples(d["v"], d["f"][mask])))
    return np.vstack(fixed), clouds


def obstacles(bones, mats):
    fixed, clouds = bones
    return np.vstack(
        [fixed] + [c @ mats[i, :3, :3].T + mats[i, :3, 3] for i, c in clouds]
    )


def setup(k):
    d = source(k)
    sign = -1 if "-R " in k else 1
    short = k.endswith("brevis")
    v = d["v"].reshape(-1, N, 3)
    c = v.mean(1)
    uv = (v - c[:, None, :])[:, :, 1:] * [sign, 1]
    x = c[:, 0]
    # Retract the embedded proximal ends. Route brevis lateral to the
    # ilium and longus ventral to it, behind the femur.
    if short:
        x = np.interp(x, [-43, -30, 1], [-35, -26, 1])
        profile = [
            (-35, 38, -4.8),
            (-28, 34, -2),
            (-21, 29, 1),
            (-12, 24, 1),
            (1, 19, 0),
        ]
        uv *= np.array([1.2, 0.86])
    else:
        x = np.interp(x, [-42, -16, 227], [-36, -16, 227])
        profile = [
            (-36, 43, -9),
            (-29, 35, -13),
            (-16, 24, -14),
            (10, 18, -13),
            (55, 16, -14),
            (110, 13, -14),
            (170, 9, -13),
            (227, 7, -10),
        ]
        uv *= np.array([1.12, 0.88])
    lat, z = PchipInterpolator(*[np.array(profile)[:, s] for s in (0, slice(1, None))])(
        x
    ).T
    c = np.c_[x, sign * lat, z]
    return {
        "x": x,
        "sign": sign,
        "short": short,
        "uv": uv,
        "c": c,
        "vol": volume(d["v"], d["f"]),
        "f": d["f"],
    }


def shell_sdf():
    # Skin stays at V3's rest dimensions. Positive values are inside the
    # control surface. The cropped field extends beyond both groups.
    import trimesh as tm
    from grid import union

    d = source("v3-Envelope")
    mask = union([tm.Trimesh(d["v"], d["f"], process=False)])[460:820, 65:216]
    return distance_transform_edt(mask) - distance_transform_edt(~mask)


def capacity(d, sdf, bones):
    # Cast 32 rays from each section into the open space between the bone
    # and the V3 envelope. Use the tightest clearance over the sampled arc.
    from grid import LO

    c = d["c"]
    sign = d["sign"]
    uv = d["uv"]
    r = np.linalg.norm(uv, axis=2)
    unit = uv / r[:, :, None]
    dirs = np.zeros((len(c), N, 3))
    dirs[:, :, 1:] = unit * [sign, 1]
    field = (
        c[:, None, None, :]
        + dirs[:, :, None, :] * np.arange(0.5, 24.5, 0.5)[None, None, :, None]
    )
    ijk = field - LO - [460, 65, 0]
    dist = map_coordinates(sdf, ijk.reshape(-1, 3).T, order=1).reshape(field.shape[:-1])
    cap = np.where(dist < 1.25, np.arange(0.5, 24.5, 0.5) - 0.5, 30).min(2)
    idx, w = skin_weights(c, joints)
    # A spherical neighbourhood around each sample covers discretisation
    # gaps on the open, reduced skeletal surfaces.
    margin = 1.8
    for t in np.linspace(0, 1, 7) if not d["short"] else [0]:
        mats = matrices(joints, angles, t)
        origin = apply(c, (idx, w), mats)
        M = mats[idx] * (1 - w[:, None, None]) + mats[idx + 1] * w[:, None, None]
        rays = np.einsum("ijk,ilk->ilj", M[:, :3, :3], dirs)
        pts = obstacles(bones, mats)
        tree = cKDTree(pts)
        for i, p in enumerate(origin):
            delta = pts[tree.query_ball_point(p, r[i].max() * 1.65 + 3)] - p
            if not len(delta):
                continue
            delta = delta[abs(delta @ M[i, :3, 0]) <= margin]
            projection = delta @ rays[i].T
            sq = margin**2 - (delta * delta).sum(1, keepdims=True) + projection**2
            limit = np.where(
                (projection >= 0) & (sq > 0), projection - np.sqrt(sq.clip(0)), 30.0
            )
            cap[i] = np.minimum(cap[i], limit.min(0, initial=30.0))
    print("tightest", cap.min(), c[cap.min(1).argmin()])
    assert cap.min() > 0.1
    return cap


def solve(data, mats, cap):
    c = data["c"]
    uv = data["uv"]
    sign = data["sign"]
    f = data["f"]
    idx, w = skin_weights(c, joints)
    M = mats[idx] * (1 - w[:, None, None]) + mats[idx + 1] * w[:, None, None]
    pos = apply(c, (idx, w), mats)
    # Local compensation for changing axial length, then equate the actual
    # closed triangle volume to the individual V3 resting target.
    stretch = np.linalg.norm(np.gradient(pos, axis=0), axis=1) / np.linalg.norm(
        np.gradient(c, axis=0), axis=1
    )
    stretch = gaussian_filter1d(stretch, 1.8)
    radii = np.linalg.norm(uv, axis=2)
    unit = uv / radii[:, :, None]
    directions = np.einsum("ijk,ilk->ilj", M[:, :3, 1:3], unit * [sign, 1])

    def mesh(scale):
        desired = radii * scale / np.sqrt(stretch[:, None])
        frac = np.minimum(1, cap / desired)
        # Smooth the fractional indentation along and around the belly.
        for width in (1.7, 1.3, 0.85):
            frac = np.minimum(
                frac, gaussian_filter(frac, (width, width), mode=("nearest", "wrap"))
            )
        frac = np.minimum(
            frac + 0.034, gaussian_filter(frac, (0.8, 0.85), mode=("nearest", "wrap"))
        )
        return (pos[:, None, :] + (desired * frac)[:, :, None] * directions).reshape(
            -1, 3
        )

    scale = 1.0
    for _ in range(7):
        out = mesh(scale)
        scale *= np.sqrt(data["vol"] / volume(out, f))
    return out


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


def main():
    OUT.mkdir(exist_ok=True)
    bones = getbones()
    keys = [
        f"{k}-{s} Caudofemoralis {n}"
        for k, n in [("rose", "brevis"), ("wine", "longus")]
        for s in "RL"
    ]
    data = {k: setup(k) for k in keys}
    sdf = shell_sdf()
    levels = np.linspace(0, 1, 21)
    poses = [matrices(joints, angles, t) for t in levels]
    parts = {}
    short_points = []
    for k, d in data.items():
        # Brevis occupies the dorsal corridor first. Include those surfaces
        # with the fixed obstacles when solving the adjacent longus.
        obs = bones if d["short"] else (np.vstack([bones[0], *short_points]), bones[1])
        cap = capacity(d, sdf, obs)
        frames = np.array([solve(d, m, cap) for m in poses])
        parts[k[5:]] = frames
        if d["short"]:
            short_points.append(samples(frames[0], d["f"]))
        delta = max(abs(volume(v, d["f"]) / d["vol"] - 1) for v in frames)
        print(k, "peak volume drift", delta)
        assert delta < 0.0001
        np.savez(
            OUT / (k + ".npz"), v=frames[0], posed=frames[-1], frames=frames, f=d["f"]
        )
    tree = cKDTree(obstacles(bones, poses[0]))
    register = []
    for a in anchors:
        q = np.array(a["anchor_mm"])
        m = parts[a["muscle"]]
        # Stay in the same transverse neighbourhood as the V3 attachment.
        ring = a["muscle_vertex"] // N
        pool = np.arange(ring * N, (ring + 1) * N)
        mi = int(pool[np.argmin(np.linalg.norm(m[0, pool] - q, axis=1))])
        path = plan(m[0, mi], q, tree)
        frames = []
        for frame, mat in enumerate(poses):
            p = m[frame, mi]
            b = mat[a["bone_group"]]
            end = b[:3, :3] @ q + b[:3, 3]
            curved = path @ b[:3, :3].T + b[:3, 3]
            curved += np.linspace(1, 0, len(curved))[:, None] * (p - curved[0])
            curved[0] = p
            curved[-1] = end
            v, f = tube(curved)
            frames.append(v)
        register.append({**a, "v4_vertex": mi, "path_mm": path.tolist()})
        np.savez(
            OUT / ("link-" + a["id"] + ".npz"),
            v=frames[0],
            f=f,
            frames=frames,
            posed=frames[-1],
        )
    Path("anchors.json").write_text(json.dumps(register, indent=2) + "\n")


if __name__ == "__main__":
    main()
