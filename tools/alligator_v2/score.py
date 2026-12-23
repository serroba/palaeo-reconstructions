"""Score fixed-pose body unions only after the reconstruction is saved."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import trimesh as tm
from grid import BASE, LO, SHAPE, raster, read, union
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def reference():
    path = BASE / "Alligator.zip"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"
    )
    result = np.zeros(SHAPE, bool)
    diagnostics = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.startswith("Alligator/BodyVolumes/") or not name.endswith(
                "_Skin_C.obj"
            ):
                continue
            m = tm.load(
                io.BytesIO(z.read(name)), file_type="obj", force="mesh", process=False
            )
            m.vertices = m.vertices[:, [2, 0, 1]] * [-1, 1, 1] + [-275, 0, 60]
            key = Path(name).stem[:-7]
            for side in range(2 if key.startswith("R") else 1):
                if side:
                    m.apply_scale([1, -1, 1])
                sl, inside, bad = raster(m)
                ratio = inside.sum() / abs(m.volume)
                print(key, side, bad, round(ratio, 5), flush=True)
                assert abs(1 - ratio) < 0.035
                diagnostics[key + str(side)] = {
                    "open_rays": bad,
                    "grid_to_mesh_volume": round(ratio, 6),
                }
                result[sl] |= inside
    assert len(diagnostics) == 22
    return result, diagnostics


def regions(x, y):
    return {
        "Sum": x < 550,
        "Hind": x >= -80,
        "Pelvis": (x >= -80) & (x < -20) & (abs(y) < 36),
        "Thigh": (x >= -80) & (x < -12) & (abs(y) >= 36),
        "Root": (x >= -20) & (x < 175) & (abs(y) < 50),
        "Tail": x >= 175,
    }


def surface(grid):
    return np.argwhere(grid & ~binary_erosion(grid))


def centered_tail(g, ct):
    # Diagnostic only. Pure translation per 1 mm slice, no resizing,
    # rotation, exclusion of missing slices or changes to the model.
    hit = total = 0
    for i in np.flatnonzero(np.arange(len(g)) + LO[0] >= 175):
        a, b = g[i], ct[i]
        total += a.sum() + b.sum()
        if not a.any() or not b.any():
            continue
        shift = np.rint(np.argwhere(b).mean(0) - np.argwhere(a).mean(0)).astype(int)
        ij = np.argwhere(a) + shift
        assert (ij >= 0).all() and (ij < np.array(a.shape)).all()
        hit += b[tuple(ij.T)].sum()
    return round(200 * hit / total, 2)


def main():
    ct, audit = reference()
    ref = surface(ct)
    tree = cKDTree(ref)
    x, y = np.ogrid[: SHAPE[0], : SHAPE[1]]
    masks = regions(x + LO[0], y + LO[1])

    def labels(p):
        return regions(p[:, 0] + LO[0], p[:, 1] + LO[1])

    truth = labels(ref)

    def volume(g, mask):
        return int(g.sum(2)[np.broadcast_to(mask, SHAPE[:2])].sum())

    stats = {r: {"ct": volume(ct, mask)} for r, mask in masks.items()}
    for version, k in [("v1", "shell"), ("v2", "new")]:
        g = union([read(k, "Envelope")])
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
            print(r, version, stats[r][version])
    Path("metrics.json").write_text(
        json.dumps({"regions": stats, "reference": audit}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
