"""V5's deformation of the caudofemoral muscles, for any hip motion (mm).

From V6's `motion.py`, unchanged. It reads V4's caches and attachments from
the build folder beside the working one.
"""

import json

import numpy as np
from scipy.spatial import cKDTree

from . import caches, sections, swing


def deform(hip, sides=(-1, 1), steps=None):
    """V5's deformation for any hip transform. Returns surfaces and measures."""
    v4 = caches.BASE
    bones, previous = {}, {}
    for k, n in json.loads((v4 / "manifest.json").read_text()):
        if k == "v3":
            continue
        (bones if k == "bone" else previous)[n] = caches.load(k, n)
    fem = bones["RFemur"]
    f0 = sections.frame(fem, 0)
    side = np.where(f0[:, 1] < 0, -1, 1)

    def move(v, sign, t):
        r, d = hip(sign, t)
        return v @ r.T + d

    def femora(v, t, which=side):
        return np.where((which < 0)[:, None], move(v, -1, t), move(v, 1, t))

    fixed = []
    for n in ["Torso", "Caudal"]:
        d = bones[n]
        v = sections.frame(d, 0)
        fixed.append(sections.samples(v, d["f"][v[d["f"], 0].min(1) < 40]))
    probes = sections.samples(f0, fem["f"])
    probe_side = np.where(probes[:, 1] < 0, -1, 1)
    insert = {a["muscle"]: a for a in caches.anchors() if a["role"] == "Insertion"}
    results = {n: [] for n in previous}
    metrics = {}
    poses = []
    times = swing.T if steps is None else swing.T[list(steps)]
    for t in times:
        pose = femora(f0, t)
        poses.append(pose)
        rigid = np.vstack([*fixed, femora(probes, t, probe_side)])
        for sign in sides:
            letter = "R" if sign < 0 else "L"
            points = rigid
            for group in ("brevis", "longus"):
                n = f"{letter} Caudofemoralis {group}"
                d = previous[n]
                v = sections.frame(d, t)
                f = d["f"]
                anchor = insert[n]["bone_vertex"]
                target = sections.volume(sections.frame(d, 0), f)
                m = sections.reshape(
                    v,
                    f,
                    sign,
                    group == "brevis",
                    pose[anchor] - f0[anchor],
                    cKDTree(points),
                    target,
                )
                results[n].append(m)
                if group == "brevis":
                    points = np.vstack([rigid, sections.samples(m, f)])
                _, area0 = sections.measure(sections.frame(d, 0))
                idx = 12 if group == "brevis" else 11
                length, area = sections.measure(m)
                metrics.setdefault(n, []).append(
                    {
                        "length_mm": length,
                        "area_mm2": area[idx],
                        "area_change_pct": 100 * (area[idx] / area0[idx] - 1),
                        "drift_pct": 100 * (sections.volume(m, f) / target - 1),
                    }
                )
        for a in caches.anchors():
            host = a["muscle"]
            if not results[host] or len(results[host]) != len(poses):
                continue
            p = results[host][-1][a["v4_vertex"]]
            old = sections.frame(previous[a["id"]], t)
            if a["bone"] == "RFemur":
                old = move(old, -1 if host.startswith("R") else 1, t)
            w = np.r_[
                1, np.repeat(np.linspace(1, 0, (len(old) - 2) // 12 + 2)[1:-1], 12), 0
            ]
            results[a["id"]].append(old + w[:, None] * (p - old[0]))
    return {
        "femur": poses,
        "surfaces": {n: r for n, r in results.items() if r},
        "faces": {n: previous[n]["f"] for n in previous} | {"RFemur": fem["f"]},
        "measures": metrics,
    }
