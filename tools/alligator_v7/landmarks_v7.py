"""Report the fitted hip landmarks and how far they moved from V6's stand-ins (mm).

Run from build/alligator-v7 with ../alligator-v4 beside it. The fits are in
`tools/gator/landmarks.py`. Writes landmarks.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gator import caches, frames, joints, landmarks, sections, swing


def main():
    t = caches.load("bone", "Torso")
    torso = sections.frame(t, 0)
    f0 = sections.frame(caches.load("bone", "RFemur"), 0)
    fit = landmarks.fitted(torso, t["f"], f0)
    plane = fit["plane"]
    s = plane["reflection"]
    x, n, up = landmarks.pelvic_axes(plane)
    marks = joints.right_landmarks(f0)
    old = joints.hip_frames(plane, marks)
    new = fit["frames"]
    v6_left = s[:3, :3] @ swing.HIP_R + s[:3, 3]
    mirrored = s[:3, :3] @ fit["socket_r"]["centre"] + s[:3, 3]
    rows = {"v6_stand_ins": [], "fitted": []}
    for name, fr in (("v6_stand_ins", old), ("fitted", new)):
        for time in swing.T:
            m = swing.matrix(*swing.hip(-1, time))
            angles, shift = frames.joint_coordinates(
                fr["pelvis"], swing.UNMIRROR @ m @ swing.UNMIRROR @ fr["femur"]
            )
            rows[name].append([*angles, *shift])
    a, b = (np.array(rows[k]) for k in ("v6_stand_ins", "fitted"))
    pitch = np.degrees(np.arcsin(fit["sacrum"]["axis"] @ up))
    report = {
        "units": "study millimetres unless a key says otherwise",
        "convention": "Gatesy et al. 2022, doi:10.1111/joa.13635",
        "rules": {
            "sacrum": landmarks.SACRUM,
            "socket": landmarks.SOCKET,
            "head_mm": landmarks.HEAD_MM,
            "knee_mm": landmarks.KNEE_MM,
        },
        "socket_right": landmarks.plain(fit["socket_r"]),
        "socket_left": landmarks.plain(fit["socket_l"]),
        "femoral_head": landmarks.plain(fit["head"]),
        "sacral_cylinder": landmarks.plain(fit["sacrum"]),
        "condylar_cylinder": landmarks.plain(fit["knee"]),
        "spread_when_rules_change": landmarks.spread(torso, fit["normals"], f0, fit),
        "moved_from_v6_stand_ins": {
            "socket_centre_from_v5_hip_centre_mm": float(
                np.linalg.norm(fit["socket_r"]["centre"] - swing.HIP_R)
            ),
            "head_centre_from_v5_hip_centre_mm": float(
                np.linalg.norm(fit["head"]["centre"] - swing.HIP_R)
            ),
            "head_centre_from_socket_centre_mm": float(
                np.linalg.norm(fit["head"]["centre"] - fit["socket_r"]["centre"])
            ),
            "knee_centre_mm": float(
                np.linalg.norm(fit["knee"]["centre"] - marks["knee"])
            ),
            "knee_axis_deg": float(
                np.degrees(
                    np.arccos(min(1, abs(fit["knee"]["axis"] @ marks["condyles"])))
                )
            ),
            "sacral_axis_from_body_axis_deg": float(
                np.degrees(np.arccos(min(1, abs(fit["sacrum"]["axis"] @ x))))
            ),
            "sacral_axis_pitch_deg_nose_up_positive": float(pitch),
            "sacral_axis_out_of_pelvic_plane_deg": float(
                np.degrees(np.arcsin(abs(fit["sacrum"]["axis"] @ n)))
            ),
        },
        "left_socket_check": {
            "fitted_left_from_mirrored_right_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - mirrored)
            ),
            "fitted_left_from_v6_left_hip_centre_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - v6_left)
            ),
            "fitted_left_from_v5_left_hip_centre_mm": float(
                np.linalg.norm(fit["socket_l"]["centre"] - [-44.0, 32.6, -2.0])
            ),
        },
        "frames": {k: v.tolist() for k, v in new.items()},
        "columns": [
            "extension_deg",
            "abduction_deg",
            "external_rotation_deg",
            "cranial_mm",
            "ventral_mm",
            "medial_mm",
        ],
        "v5_swing_right_hip": rows,
        "abduction_change_deg": [
            float(abs(a[:, 1] - b[:, 1]).min()),
            float(abs(a[:, 1] - b[:, 1]).max()),
        ],
    }
    Path("landmarks.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in (
        "socket_right",
        "socket_left",
        "femoral_head",
        "sacral_cylinder",
        "condylar_cylinder",
    ):
        f = report[k]
        print(
            f"{k:18s} centre {np.round(f['centre'], 2)} r {f['radius']:.2f} rms {f['rms']:.2f} n {f['count']}"
        )
    for k in (
        "spread_when_rules_change",
        "moved_from_v6_stand_ins",
        "left_socket_check",
    ):
        print(k, {a: round(b, 2) for a, b in report[k].items()})
    for i in (0, 20, 40):
        print("frame", i + 1, "stand-ins", a[i].round(1), "fitted", b[i].round(1))


if __name__ == "__main__":
    main()
