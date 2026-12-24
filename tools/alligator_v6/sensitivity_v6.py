"""How much does each assumed hip parameter matter? Synthetic, right hip only.

Every row is an invented motion. None is a measurement. The right femur is the
only CT limb, so the test stays on that side. Run from build/alligator-v6.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gator import caches, deform, joints, sections, swing

BASE = {
    "sweep": 22.0,
    "adduction": 5.0,
    "adduction_range": 3.0,
    "glide": 1.0,
    "twist": 0.0,
    "centre": (0.0, 0.0, 0.0),
    "pelvic_axes": False,
}
# One change at a time from V5's values. Labels are what a reader sees.
CASES = [
    ("V5 values", {}),
    ("Half the swing, ±11°", {"sweep": 11.0}),
    ("Half again as much swing, ±33°", {"sweep": 33.0}),
    ("No drop toward the midline", {"adduction": 0.0, "adduction_range": 0.0}),
    ("Twice the drop, 4 to 16°", {"adduction": 10.0, "adduction_range": 6.0}),
    ("No fore and aft glide", {"glide": 0.0}),
    ("Twice the glide, ±2 mm", {"glide": 2.0}),
    ("Swing about the pelvis's own axes", {"pelvic_axes": True}),
    ("Femur twists 10° forward with the swing", {"twist": 10.0}),
    ("Femur twists 10° back with the swing", {"twist": -10.0}),
    ("Hip centre 2 mm toward the head", {"centre": (-2.0, 0, 0)}),
    ("Hip centre 2 mm toward the tail", {"centre": (2.0, 0, 0)}),
    ("Hip centre 2 mm toward the midline", {"centre": (0, 2.0, 0)}),
    ("Hip centre 2 mm away from the midline", {"centre": (0, -2.0, 0)}),
    ("Hip centre 2 mm lower", {"centre": (0, 0, -2.0)}),
    ("Hip centre 2 mm higher", {"centre": (0, 0, 2.0)}),
    # The scanned femur points above horizontal. Walking alligators hold it
    # 51 to 60 degrees below (Reilly et al. 2005). These rows only lower it.
    ("Femur 20° lower throughout", {"adduction": 25.0}),
    ("Femur 40° lower throughout", {"adduction": 45.0}),
    ("Femur 60° lower throughout", {"adduction": 65.0}),
    ("Femur 69° lower, at walking height", {"adduction": 74.0}),
]


def right_hip(p, axes, shaft):
    """V5's right hip with its numbers exposed. `p` holds the parameters."""

    def hip(sign, t):
        if sign > 0:
            return swing.hip(1, t)
        u = 1 - 2 * t
        rot = Rotation.from_euler(
            "xz",
            [p["adduction"] - p["adduction_range"] * u, -p["sweep"] * u],
            degrees=True,
        ).as_matrix()
        if p["pelvic_axes"]:
            rot = axes @ rot @ axes.T
        rot = (
            rot @ Rotation.from_rotvec(np.radians(-p["twist"] * u) * shaft).as_matrix()
        )
        centre = swing.HIP_R + p["centre"]
        return rot, centre + [-p["glide"] * u, 0, 0] - rot @ centre

    return hip


def main():
    torso = sections.frame(caches.load("bone", "Torso"), 0)
    plane = swing.pelvic_plane(torso)
    n = plane["normal"]
    x = np.array([1.0, 0, 0])
    x -= (x @ n) * n
    x /= np.linalg.norm(x)
    axes = np.array([x, n, np.cross(x, n)]).T
    assert np.isclose(np.linalg.det(axes), 1)
    f0 = sections.frame(caches.load("bone", "RFemur"), 0)
    marks = joints.right_landmarks(f0)
    shaft = marks["knee"] - swing.HIP_R
    shaft /= np.linalg.norm(shaft)
    right = f0[f0[:, 1] < 0]
    tree = cKDTree(torso)
    rows = []
    for label, change in CASES:
        p = BASE | change
        hip = right_hip(p, axes, shaft)
        row = {"label": label, "kind": "synthetic", "parameters": p}
        gap = []
        for t in swing.T:
            r, d = hip(-1, t)
            gap.append(float(tree.query(right @ r.T + d)[0].min()))
        row["femur_to_torso_clearance_mm"] = [min(gap), max(gap)]
        try:
            out = deform.deform(hip, sides=(-1,), steps=(0, 40))["measures"]
        except (AssertionError, ValueError) as e:
            row["failed"] = type(e).__name__ + " in V5's deformation"
            rows.append(row)
            continue
        for group in ("brevis", "longus"):
            a, b = out[f"R Caudofemoralis {group}"]
            row[group] = {
                "length_mm": [a["length_mm"], b["length_mm"]],
                "area_mm2": [a["area_mm2"], b["area_mm2"]],
                "shortening_mm": a["length_mm"] - b["length_mm"],
                "area_increase_pct": 100 * (b["area_mm2"] / a["area_mm2"] - 1),
                "worst_volume_drift_pct": max(abs(a["drift_pct"]), abs(b["drift_pct"])),
            }
        rows.append(row)
    base = rows[0]
    old = json.loads(Path("../alligator-v5/deformation.json").read_text())
    for group in ("brevis", "longus"):
        ref = old[f"R Caudofemoralis {group}"]["v5"]
        assert np.isclose(base[group]["length_mm"][0], ref[0]["length_mm"], atol=1e-9)
        assert np.isclose(base[group]["area_mm2"][1], ref[40]["area_mm2"], atol=1e-9)
    Path("sensitivity.json").write_text(
        json.dumps(
            {
                "note": "Invented one-at-a-time changes to V5's right hip. Not measured.",
                "compares": "frame 1, right femur forward, with frame 41, right femur back",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    for r in rows:
        if "failed" in r:
            print(f"{r['label']:44s} {r['failed']}")
            continue
        print(
            f"{r['label']:44s}"
            f" brevis {r['brevis']['shortening_mm']:5.1f} mm {r['brevis']['area_increase_pct']:5.1f}%"
            f"  longus {r['longus']['shortening_mm']:5.1f} mm {r['longus']['area_increase_pct']:5.1f}%"
            f"  gap {r['femur_to_torso_clearance_mm'][0]:.2f}"
        )


if __name__ == "__main__":
    main()
