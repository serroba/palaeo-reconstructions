"""Shared motion samples for the phone, Blender and geometry tests."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.spatial import cKDTree
from wrap import OUT, N, angles, deform, joints, matrices, source, volume


def main():
    from grid import LO, union

    poses = [matrices(joints, angles, t) for t in np.linspace(0, 1, 21)]
    items = []

    def emit(k, n, frames, f):
        frames = np.array(frames, dtype="<f4")
        np.savez(OUT / f"{k}-{n}.npz", frames=frames, f=f.astype("<i4"))
        items.append([k, n])

    for bone in ["Torso", "RFemur"]:
        d = np.load("../alligator/assets/bones-" + bone + ".npz")
        emit("bone", bone, [d["v"]], d["f"])
    d = source("bones-WholeTail")
    emit("bone", "Caudal", [deform(d, m) for m in poses], d["f"])
    report = {}
    for path in sorted(OUT.glob("*.npz")):
        if not path.stem.startswith(("link-", "wine-", "rose-")):
            continue
        n = path.stem.split("-", 1)[1]
        before = source(path.stem)
        after = np.load(path)
        v3 = np.array([deform(before, m) for m in poses])
        v4 = after["frames"]
        emit("v3", n, v3, before["f"])
        emit("v4", n, v4, after["f"])
        if n[0] in "LR":
            base = volume(v3[0], before["f"])
            report[n] = {"rest_mm3": base}
            for version, frames in [("v3", v3), ("v4", v4)]:
                centers = frames.reshape(21, -1, N, 3).mean(2)
                lengths = np.linalg.norm(np.diff(centers, axis=1), axis=2).sum(1)
                ring = frames.reshape(21, -1, N, 3)
                offsets = ring - centers[:, :, None, :]
                areas = 0.5 * np.linalg.norm(
                    np.cross(offsets, np.roll(offsets, -1, axis=2)).sum(2), axis=2
                )
                change = 100 * (areas / areas[0] - 1)
                report[n][version] = {
                    "min_area_change_pct": change.min(),
                    "max_area_change_pct": change.max(),
                    "center_length_mm": lengths.tolist(),
                    "volume_delta_pct": [
                        100 * (volume(f, before["f"]) / base - 1) for f in frames
                    ],
                }
                for f in frames:
                    obj = tm.Trimesh(f, before["f"], process=False)
                    assert obj.is_volume and obj.body_count == 1
            # Isolate how much of the V4 deformation is additional to the V3 weights.
            rigid = deform({**before, "v": v4[0]}, poses[-1])
            report[n]["max_additional_motion_mm"] = np.linalg.norm(
                v4[-1] - rigid, axis=1
            ).max()
            print(n, report[n]["max_additional_motion_mm"])
    skin = source("v3-Envelope")
    for pose, idx in [("v", 0), ("posed", -1)]:
        mask = union([tm.Trimesh(skin[pose], skin["f"], process=False)])
        tree = cKDTree(np.argwhere(mask[460:820]) + LO + [460, 0, 0])
        for n, entry in report.items():
            p = np.load(OUT / f"v4-{n}.npz")["frames"][idx]
            dist = tree.query(p)[0].max()
            entry[pose + "_max_distance_to_occupied_mm"] = dist
            assert dist < 1.25, dist
    Path("manifest.json").write_text(json.dumps(items, indent=2))
    Path("deformation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
