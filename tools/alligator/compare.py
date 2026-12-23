"""Build mesh data for Blender, a lightweight viewer and a segment audit."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from skimage.draw import polygon
from skimage.measure import marching_cubes

a = zipfile.ZipFile("Alligator.zip")
data = json.loads(Path("prediction.json").read_text())
out = Path("assets")
out.mkdir(exist_ok=True)
manifest = []
report = {r: {"hull": 0.0, "estimate": 0.0, "ct": 0.0} for r in data["factors"]}


# World coordinates in millimetres, snout left and right limb nearest.
def world(v):
    return v[:, [2, 0, 1]] * [-1, 1, 1] + [-275, 0, 60]


def save(kind, name, m, side=False, limit=0):
    # Some OBJ exporters repeat all three positions for every triangle.
    # Restore shared vertices before reducing the display mesh.
    if kind == "bones":
        m.merge_vertices(merge_tex=True, merge_norm=True)
    if limit and len(m.faces) > limit:
        area = m.area
        m = m.simplify_quadric_decimation(face_count=limit)
        assert m.area > 0.70 * area, (kind, name, m.area, area)
    v = world(m.vertices)
    f = m.faces[:, ::-1] if m.volume >= 0 else m.faces
    if side:
        f = np.vstack([f, f[:, ::-1] + len(v)])
        v = np.vstack([v, v * [1, -1, 1]])
    np.savez(out / f"{kind}-{name}.npz", v=np.asarray(v, "<f4"), f=np.asarray(f, "<i4"))
    manifest.append([kind, name])


def load(fn):
    return tm.load(io.BytesIO(a.read(fn)), file_type="obj", force="mesh", process=False)


# Union for presentation. Slice the convex models along the animal's long axis.
# Raw estimates are retained and measured separately.
lo = np.array([-160, -150, -840])
grid = np.zeros((320, 190, 1120), np.uint8)


def fill(m):
    v = np.asarray(m.vertices) - lo
    edges = v[m.edges_unique]
    z = edges[:, :, 2]
    for i in range(int(np.ceil(z.min())), int(np.ceil(z.max()))):
        p = edges[(z[:, 0] > i) != (z[:, 1] > i)]
        if len(p) < 3:
            continue
        d = p[:, 1] - p[:, 0]
        xy = (p[:, 0] + d * ((i - p[:, 0, 2]) / d[:, 2])[:, None])[:, :2]
        xy = np.unique(xy.round(5), axis=0)
        if len(xy) < 3:
            continue
        q = xy[ConvexHull(xy).vertices]
        # Eliminate redundant edge intersections before scan conversion.
        r, c = polygon(q[:, 0], q[:, 1], grid.shape[:2])
        grid[r, c, i] = 1


for item in data["parts"].values():
    part, reg = item["part"], item["region"]
    m = tm.Trimesh(item["v"], item["f"], process=False)
    np.testing.assert_allclose(m.volume, item["estimate_mm3"], rtol=0.0002)
    save("raw", part, m, part.startswith("R"))
    fill(m)
    if part.startswith("R"):
        m.apply_scale([-1, 1, 1])
        fill(m)
    report[reg]["hull"] += item["hull_mm3"]
    report[reg]["estimate"] += item["estimate_mm3"]


# Connect the small wrist gap to the nearest palm bones in the
# display shell. All numerical estimates retain the original segments.
def points(prefix):
    return np.vstack(
        [a["v"] for a in data["parts"].values() if a["part"].startswith(prefix)]
    )


for child in ["RMC2", "RForearm", "RFDV"]:
    wrist = points("RMC5" if child == "RFDV" else "RCarpals")
    nearby = points(child)
    idx = np.linalg.norm(nearby - wrist.mean(axis=0), axis=1).argsort()
    cuff = tm.convex.convex_hull(np.vstack([wrist, nearby[idx[: len(idx) // 2]]]))
    fill(cuff)
    cuff.apply_scale([-1, 1, 1])
    fill(cuff)
print("building envelope", flush=True)
# Preserve narrow extremities, smooth the broad regions more.
f = gaussian_filter(grid.astype(np.float32), 1.05)
g = gaussian_filter(grid.astype(np.float32), 3.15)
near = np.clip((np.abs(np.arange(320) - 160) - 61) / 23, 0, 1).astype("f4")[
    :, None, None
]
distal = np.clip((np.arange(1120)[::-1] - 865) / 120, 0, 1).astype("f4")[None, None, :]
blend = np.maximum(near, distal)
field = g + (f - g) * blend
v, t, _, _ = marching_cubes(field, 0.42)
shell = tm.Trimesh(v + lo, t, process=False)
if shell.volume < 0:
    shell.invert()
shell = shell.simplify_quadric_decimation(face_count=115000)
tm.smoothing.filter_taubin(shell, iterations=10)
print("Display envelope", shell.volume, shell.bounds, shell.body_count, flush=True)
save("shell", "Envelope", shell)
for fn in sorted(a.namelist()):
    if fn.startswith("Alligator/Bones/") and fn.endswith(".obj"):
        n = Path(fn).stem
        m = load(fn)
        if n == "WholeTail":
            m.vertices = m.vertices * 1000 + [0, 500, 2273]
        save("bones", n, m, n.startswith("R"), max(600, round(0.16 * len(m.faces))))
# Only now read the reference surfaces.
names = {
    "Skull": "Head",
    "Neck": "Neck",
    "Torso": "Torso",
    "Tail": "Tail",
    "RFemur": "Thigh",
    "RTibFib": "Shank",
    "RHumerus": "Humeral",
    "RForearm": "Forearm",
    "RPalm": "Hand",
    "RFDI-IV": "Hand",
    "RFDV": "Hand",
    "RSole": "MT",
    "RToes": "Pes",
}
for key, r in names.items():
    m = load("Alligator/BodyVolumes/" + key + "_Skin_C.obj")
    report[r]["ct"] += abs(m.volume)
    save("ct", key, m, key.startswith("R"), max(1900, round(0.083 * len(m.faces))))


def total(key):
    return sum(
        x[key] * (1 if n in ("Head", "Neck", "Torso", "Tail") else 2)
        for n, x in report.items()
    )


report["Tail"]["hull"] = data["factors"]["Tail"]["whole_mm3"]
report["Sum"] = {k: total(k) for k in ("hull", "estimate", "ct")}
for r, x in report.items():
    x["error_pct"] = 100 * (x["estimate"] / x["ct"] - 1)
    print(r, *(round(y, 2) for y in x.values()))
Path("metrics.json").write_text(
    json.dumps(
        {
            "donors": data["donors"],
            "factors": data["factors"],
            "regions": report,
            "prediction_sha256": hashlib.sha256(
                Path("prediction.json").read_bytes()
            ).hexdigest(),
        },
        indent=2,
    )
    + "\n"
)
Path("objects.json").write_text(json.dumps(manifest))
