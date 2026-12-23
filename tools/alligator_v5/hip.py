"""Matched V4 and V5 motion, in the previous study's mm coordinates."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alligator_v4"))
from wrap import N, samples, volume

BASE = Path("../alligator-v4")
OUT = Path("assets")
ANCHORS = json.loads((BASE / "anchors.json").read_text())
STEPS = 41
U = np.linspace(0, 1, STEPS)
T = U**2 * (3 - 2 * U)
SWEEP = 22


def load(k, n):
    return dict(np.load(BASE / "assets" / f"{k}-{n}.npz"))


def frame(d, t):
    rows = d["frames"]
    if len(rows) == 1:
        return rows[0].astype(float)
    i = (len(rows) - 1) * t
    return rows[int(i)].astype(float) * (1 - i % 1) + rows[int(np.ceil(i))].astype(
        float
    ) * (i % 1)


def hip(sign, t):
    # X increases toward the tail. Negative Y is the anatomical right.
    sweep = SWEEP * (1 - 2 * t) * sign
    adduction = 5 + 3 * sweep / SWEEP
    center = np.array([-44.0, sign * 29.0, -2.0])
    offset = np.array([1.0 * sweep / SWEEP, 3.6 if sign > 0 else 0, 0])
    rot = Rotation.from_euler(
        "xz", [-sign * adduction, -sign * sweep], degrees=True
    ).as_matrix()
    return rot, center + offset - rot @ center


def move(v, sign, t):
    r, d = hip(sign, t)
    return v @ r.T + d


def femora(v, t):
    return np.where((v[:, 1] < 0)[:, None], move(v, -1, t), move(v, 1, t))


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


def save_motion():
    table = {}
    for sign in [-1, 1]:
        table[str(sign)] = []
        for t in T:
            r, d = hip(sign, t)
            table[str(sign)].append({"rotation": r.tolist(), "translation": d.tolist()})
    Path("hip.json").write_text(json.dumps(table, indent=2) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    save_motion()
    manifest = []

    def emit(k, n, frames, f):
        np.savez(
            OUT / f"{k}-{n}.npz",
            frames=np.asarray(frames, "<f4"),
            f=np.asarray(f, "<i4"),
        )
        manifest.append([k, n])

    bones = {}
    previous = {}
    for k, n in json.loads((BASE / "manifest.json").read_text()):
        if k == "v3":
            continue
        d = load(k, n)
        if k == "bone":
            bones[n] = d
        else:
            previous[n] = d
        emit("v4" if n == "RFemur" else k, n, d["frames"], d["f"])
    fem = bones["RFemur"]
    f0 = frame(fem, 0)
    poses = [femora(f0, t) for t in T]
    emit("v5", "RFemur", poses, fem["f"])
    fixed = []
    for n in ["Torso", "Caudal"]:
        d = bones[n]
        v = frame(d, 0)
        fixed.append(samples(v, d["f"][v[d["f"], 0].min(1) < 40]))
    probes = samples(f0, fem["f"])
    insert = {a["muscle"]: a for a in ANCHORS if a["role"] == "Insertion"}
    results = {n: [] for n in previous}
    metrics = {}
    for i, t in enumerate(T):
        rigid = np.vstack([*fixed, femora(probes, t)])
        for sign in (-1, 1):
            side = "R" if sign < 0 else "L"
            points = rigid
            for group in ("brevis", "longus"):
                n = f"{side} Caudofemoralis {group}"
                d = previous[n]
                v = frame(d, t)
                f = d["f"]
                anchor = insert[n]["bone_vertex"]
                delta = poses[i][anchor] - f0[anchor]
                target = volume(frame(d, 0), f)
                m = reshape(
                    v, f, sign, group == "brevis", delta, cKDTree(points), target
                )
                results[n].append(m)
                if group == "brevis":
                    points = np.vstack([rigid, samples(m, f)])
                orig = frame(d, 0)
                _l0, area0 = measure(orig)
                idx = 12 if group == "brevis" else 11
                for k, obj in [("v4", v), ("v5", m)]:
                    length, area = measure(obj)
                    metrics.setdefault(n, {}).setdefault(k, []).append(
                        {
                            "length_mm": length,
                            "area_mm2": area[idx],
                            "area_change_pct": 100 * (area[idx] / area0[idx] - 1),
                            "drift_pct": 100 * (volume(obj, f) / target - 1),
                        }
                    )
        for a in ANCHORS:
            n = a["id"]
            host = a["muscle"]
            p = results[host][-1][a["v4_vertex"]]
            baseline = frame(previous[n], t)
            if a["bone"] == "RFemur":
                sign = -1 if host.startswith("R") else 1
                old = move(baseline, sign, t)
            else:
                old = baseline
            # Keep span cross-sections and both endpoints. Translate the first
            # ring with its designated muscle vertex and taper toward the bone.
            w = np.r_[
                1, np.repeat(np.linspace(1, 0, (len(old) - 2) // 12 + 2)[1:-1], 12), 0
            ]
            results[n].append(old + w[:, None] * (p - old[0]))
    for n, frames in results.items():
        emit("v5", n, frames, previous[n]["f"])
    for n, m in metrics.items():
        print(
            n,
            "volume drift",
            max(abs(r["drift_pct"]) for r in m["v5"]),
            [
                (
                    round(m["v5"][i]["length_mm"], 1),
                    round(m["v5"][i]["area_change_pct"], 1),
                )
                for i in (0, 20, 40)
            ],
        )
    for name, obj in [
        ("manifest", manifest),
        ("anchors", ANCHORS),
        ("deformation", metrics),
    ]:
        Path(name + ".json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
