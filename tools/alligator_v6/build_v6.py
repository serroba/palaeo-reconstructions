"""V5 as control and V6 with the left hip seated by the pelvis's own symmetry (mm).

Run from build/alligator-v6 with ../alligator-v4 and ../alligator-v5 present.
The deformation is V5's. This study only changes where the femurs are.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gator import caches, deform, frames, joints, sections, swing

CONTROL = Path("../alligator-v5")
OUT = Path("assets")


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    emit = caches.emitter(OUT, manifest)

    control = {}
    for k, n in json.loads((CONTROL / "manifest.json").read_text()):
        if k == "v4":
            continue
        d = dict(np.load(CONTROL / "assets" / f"{k}-{n}.npz"))
        if k == "v5":
            control[n] = d
        emit(k, n, d["frames"], d["f"])

    rest = caches.load("bone", "RFemur")
    np.savez(OUT / "rest-RFemur.npz", frames=rest["frames"], f=rest["f"])
    torso = sections.frame(caches.load("bone", "Torso"), 0)
    plane = swing.pelvic_plane(torso)
    hip6 = swing.seated(plane)
    new = deform.deform(hip6)
    emit("v6", "RFemur", new["femur"], new["faces"]["RFemur"])
    for n, rows in new["surfaces"].items():
        emit("v6", n, rows, new["faces"][n])

    # The right side has the real CT femur and must not change.
    worst = 0.0
    for n, d in control.items():
        got = np.load(OUT / f"v6-{n}.npz")["frames"]
        if n == "RFemur":
            right = d["frames"][0][:, 1] < 0
            worst = max(worst, float(abs(got[:, right] - d["frames"][:, right]).max()))
        elif n.startswith("R ") or n[:2] in ("01", "02", "03", "04", "09", "10", "11"):
            worst = max(worst, float(abs(got - d["frames"]).max()))
    assert worst == 0, worst

    tree = cKDTree(torso)
    f0 = sections.frame(caches.load("bone", "RFemur"), 0)
    left = f0[:, 1] > 0
    clearance = {}
    for name, fn in [("v5", swing.hip), ("v6", hip6)]:
        rows = {"R": [], "L": []}
        for t in swing.T:
            for letter, sign, mask in [("R", -1, ~left), ("L", 1, left)]:
                r, d = fn(sign, t)
                rows[letter].append(float(tree.query(f0[mask] @ r.T + d)[0].min()))
        clearance[name] = rows

    marks = joints.right_landmarks(f0)
    fr = joints.hip_frames(plane, marks)
    coords = {
        "v5": {
            "R": joints.trajectory(swing.hip, -1, fr, None),
            # Mirrored back across the pelvis's plane, V5's left femur shows
            # how far it sat from where the right one sits in its socket.
            "L": joints.trajectory(swing.hip, 1, fr, plane["reflection"]),
        },
        "v6": {
            "R": joints.trajectory(hip6, -1, fr, None),
            "L": joints.trajectory(hip6, 1, fr, plane["reflection"]),
        },
    }
    posed = frames.joint_coordinates(fr["pelvis"], fr["femur"])
    shift = [
        float(
            np.linalg.norm(
                (
                    swing.matrix(*hip6(1, t)) @ [*p, 1]
                    - swing.matrix(*swing.hip(1, t)) @ [*p, 1]
                )[:3]
            )
        )
        for t in swing.T
        for p in [swing.HIP_R * [1, -1, 1]]
    ]
    report = {
        "units": "mm and degrees",
        "pelvic_plane": {
            "normal": plane["normal"].tolist(),
            "offset_mm": plane["offset"],
            "tilt_from_file_y_deg": plane["tilt_deg"],
            "rms_mirror_distance_before_mm": plane["rms_before"],
            "rms_mirror_distance_after_mm": plane["rms_after"],
            "slip": plane["slip"],
            "points": plane["points"],
            "region": f"torso vertices with x > {swing.PELVIS_FROM_X} mm",
        },
        "hip_centre_right_mm": swing.HIP_R.tolist(),
        "hip_centre_left_mm": {
            "v5_rest_plus_3.6": (swing.HIP_R * [1, -1, 1] + [0, 3.6, 0]).tolist(),
            "v6": fr["hip_l"].tolist(),
        },
        "left_hip_centre_moved_mm": [min(shift), max(shift)],
        "femur": {
            "length_mm": marks["length"],
            "knee_centre_mm": marks["knee"].tolist(),
            "condylar_axis": marks["condyles"].tolist(),
            "condyle_width_ratio": marks["condyle_ratio"],
        },
        "roll_along_body": joints.roll_along_body(
            torso, sections.frame(caches.load("bone", "Caudal"), 0)
        ),
        "scan_pose": joints.scan_pose(fr, marks, plane),
        "femoral_head_sphere": joints.head_sphere(f0),
        "study_is_mirror_image_of_file": True,
        "frames": {k: fr[k].tolist() for k in ("pelvis", "femur")},
        "display": joints.display(plane, fr["hip_l"]).tolist(),
        "convention": "Gatesy et al. 2022, doi:10.1111/joa.13635, with estimated "
        "landmarks in place of fitted spheres and cylinders",
        "sequence": "ZYX: extension about the pelvis's Z, abduction about a "
        "floating Y, external rotation about the femur's X. Near 90 degrees "
        "of abduction the first and third angles trade off freely.",
        "rest_pose": {
            "angles_deg": posed[0].tolist(),
            "translation_mm": posed[1].tolist(),
        },
        "columns": [
            "extension_deg",
            "abduction_deg",
            "external_rotation_deg",
            "cranial_mm",
            "ventral_mm",
            "medial_mm",
        ],
        "right_femur_direction": {
            "columns": ["below_horizontal_deg", "behind_sideways_deg"],
            "rows": joints.posture(swing.hip, marks, plane, fr["hip_l"]).tolist(),
            "walking_reference": "Reilly et al. 2005, doi:10.1242/jeb.01473: "
            "51 to 60 degrees below horizontal at mid-stance in a high walk, "
            "five alligators of 247 to 333 g on a treadmill",
        },
        "trajectory": {
            k: {s: a.tolist() for s, a in v.items()} for k, v in coords.items()
        },
        "femur_to_torso_clearance_mm": clearance,
        "right_side_max_difference_from_v5_mm": worst,
    }
    hips = {
        str(sign): [
            {"rotation": r.tolist(), "translation": d.tolist()}
            for r, d in (hip6(sign, t) for t in swing.T)
        ]
        for sign in (-1, 1)
    }
    old = json.loads((CONTROL / "deformation.json").read_text())
    measures = {n: {"v5": old[n]["v5"], "v6": new["measures"][n]} for n in old}
    for name, obj in [
        ("manifest", manifest),
        ("anchors", caches.anchors()),
        ("frames", report),
        ("hip", hips),
        ("deformation", measures),
    ]:
        Path(name + ".json").write_text(json.dumps(obj, indent=2) + "\n")
    for n, m in measures.items():
        print(
            n,
            *(
                [
                    (round(m[k][i]["length_mm"], 1), round(m[k][i]["area_mm2"], 1))
                    for i in (0, 20, 40)
                ]
                for k in ("v5", "v6")
            ),
        )
    print(
        "plane tilt",
        round(plane["tilt_deg"], 2),
        "left hip moved",
        [round(x, 2) for x in report["left_hip_centre_moved_mm"]],
    )
    print(
        "clearance",
        {
            k: {s: [round(min(r), 2), round(max(r), 2)] for s, r in v.items()}
            for k, v in clearance.items()
        },
    )


if __name__ == "__main__":
    main()
