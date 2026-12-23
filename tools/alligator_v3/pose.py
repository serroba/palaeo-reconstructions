"""Fit a short set of CT guides using rotations alone in V2's millimetre frame."""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alligator_v2"))
from grid import LO, read, union
from scipy.spatial import cKDTree
from score import centered_tail, reference, regions, surface

V2 = Path("../alligator-v2")
OUT = Path("assets")


def original(k, n):
    d = np.load(V2 / "assets" / f"{k}-{n}.npz")
    return tm.Trimesh(d["v"], d["f"], process=False)


def segments(tail):
    # Keep connected parts rigid even where the neural spines overlap.
    parts = tail.split(only_watertight=False)
    tail = tm.util.concatenate(parts)
    groups = []
    start = 0
    centers = []
    for p in parts:
        groups.append(np.arange(start, start + len(p.vertices)))
        start += len(p.vertices)
        x, _y, z = p.centroid
        if x > 60 and abs(z) < 5 and (p.area > 95 or (x > 480 and p.area > 10)):
            centers.append(x)
    centers = np.sort(centers)
    print("Major segments", centers.round(1))
    assert np.all(np.diff(centers) > 3) and len(centers) > 28
    # Group the last few small fragments as a single control.
    joints = np.r_[61.0, (centers[1:] + centers[:-1]) / 2]
    joints = joints[joints < 500]
    rigid = np.zeros(len(tail.vertices), int)
    for g in groups:
        rigid[g] = np.searchsorted(joints, tail.vertices[g, 0].mean())
    return tail, joints, rigid


def matrices(joints, angles, t=1):
    mats = [np.eye(4)]
    for x, r in zip(joints, Rotation.from_rotvec(angles * t).as_matrix()):
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = np.array([x, 0, 0]) - r[:, 0] * x
        mats.append(mats[-1] @ m)
    return np.array(mats)


def skin_weights(v, joints):
    x = v[:, 0].copy()
    # Exclude the folded feet. No tail vertices occupy this lateral range here.
    x[(x < 88) & (abs(v[:, 1]) > 55)] = 0
    centers = np.r_[joints[0] - 8, (joints[1:] + joints[:-1]) / 2, 513]
    f = np.interp(x, centers, np.arange(len(centers)))
    return np.floor(f).astype(int), f % 1


def apply(v, w, mats):
    i, a = w
    m = (
        mats[i] * (1 - a[:, None, None])
        + mats[np.minimum(i + 1, len(mats) - 1)] * a[:, None, None]
    )
    return np.einsum("nij,nj->ni", m[:, :3, :3], v) + m[:, :3, 3]


def fit(joints, body, ct):
    xs = np.array([145.0, 295.0, 485.0])

    def guides(grid):
        rows = []
        for x in xs:
            i = round(x - LO[0])
            yz = np.argwhere(grid[i - 4 : i + 5])[:, 1:].mean(0) + LO[1:]
            rows.append([x, *yz])
        return np.array(rows)

    rest, target = guides(body), guides(ct)
    w = skin_weights(rest, joints)

    def vectors(a):
        return np.column_stack([np.zeros(len(joints)), a.reshape(-1, 2)])

    def residual(a):
        ang = vectors(a)
        pos = apply(rest, w, matrices(joints, ang))
        return np.r_[
            (pos[:, 1:] - target[:, 1:]).ravel(),
            8 * a,
            35 * np.diff(ang, axis=0).ravel(),
        ]

    sol = least_squares(
        residual, np.zeros(2 * len(joints)), bounds=(-0.05, 0.05), ftol=1e-7
    )
    assert sol.success
    angles = vectors(sol.x)
    return angles, {
        "rest": rest.tolist(),
        "target": target.tolist(),
        "fit": apply(rest, w, matrices(joints, angles)).tolist(),
    }


def compare(body, ct, posed):
    x, y = np.ogrid[: body.shape[0], : body.shape[1]]
    masks = regions(x + LO[0], y + LO[1])

    def labels(p):
        return regions(p[:, 0] + LO[0], p[:, 1] + LO[1])

    def volume(g, mask):
        return int(g.sum(2)[np.broadcast_to(mask, g.shape[:2])].sum())

    ref = surface(ct)
    tree = cKDTree(ref)
    truth = labels(ref)
    stats = {r: {"ct": volume(ct, mask)} for r, mask in masks.items()}
    baseline = json.loads((V2 / "metrics.json").read_text())["regions"]
    for version, g in [("v2", body), ("v3", posed)]:
        p = surface(g)
        forward = tree.query(p)[0]
        back = cKDTree(p).query(ref)[0]
        near = labels(p)
        for r, mask in masks.items():
            pred = volume(g, mask)
            dst = stats[r]["ct"]
            hit = volume(g & ct, mask)
            dist = (forward[near[r]].mean() + back[truth[r]].mean()) / 2
            stats[r][version] = {
                "mm3": pred,
                "delta_pct": round(100 * (pred / dst - 1), 2),
                "dice_pct": round(200 * hit / (pred + dst), 2),
                "mean_mm": round(dist, 3),
            }
            if r == "Tail":
                stats[r][version]["centered_dice_pct"] = centered_tail(g, ct)
            if version == "v2":
                assert (
                    stats[r][version] == baseline[r][version]
                    and dst == baseline[r]["ct"]
                )
            else:
                print(r, stats[r][version])
    return stats


def save(k, n, m, w, mats):
    v = apply(m.vertices, w, mats)
    np.savez(
        OUT / f"{k}-{n}.npz", v=m.vertices, f=m.faces, posed=v, index=w[0], weight=w[1]
    )
    return tm.Trimesh(v, m.faces, process=False)


def main():
    OUT.mkdir(exist_ok=True)
    m = original("new", "Envelope")
    tail = read("bones", "WholeTail")
    tail, joints, rigid = segments(tail)
    ct, audit = reference()
    body = union([m])
    angles, guides = fit(joints, body, ct)
    print(guides)
    mats = matrices(joints, angles)
    skin = skin_weights(m.vertices, joints)
    for a in np.linspace(0, 1, 11):
        posed = apply(m.vertices, skin, matrices(joints, angles, a))
        q = tm.Trimesh(posed, m.faces, process=False)
        assert q.is_volume and abs(q.volume / m.volume - 1) < 0.002
        assert np.min((q.face_normals * m.face_normals).sum(1)) > 0.85
    save("bones", "WholeTail", tail, (rigid, rigid * 0.0), mats)
    q = save("v3", "Envelope", m, skin, mats)
    stats = compare(body, ct, union([q]))
    Path("metrics.json").write_text(
        json.dumps(
            {
                "regions": stats,
                "guides": guides,
                "joints": joints.tolist(),
                "angles": angles.tolist(),
                "volume_change_pct": 100 * (q.volume / m.volume - 1),
                "reference": audit,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
