"""Estimate from skeletal hulls alone. Run with Blender and MuSkeMo enabled."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from MuSkeMo import bl_info

root = Path.cwd()


def checked(name, key):
    f = root / name
    assert hashlib.sha256(f.read_bytes()).hexdigest() == key, name
    return zipfile.ZipFile(f)


archive = checked(
    "Alligator.zip", "7539a51e2bbba2cb118098af0a67307429292ac846a8a617438b80e0f298fe5e"
)
study = checked(
    "scripts.zip", "1dbeddb75c0af886e9a319e186148f6a67f06886e0e164d025d76af73e4b4a26"
)
donors = {
    "Melanosuchus_niger",
    "Caiman_crocodilus",
    "Crocodylus_niloticus",
    "Osteolaemus_tetraspis",
    "Crocodylus_moreletii",
    "Crocodylus_johnsoni",
}
raw = study.read("SupplementaryCode3/CoM_part2crocslizards.csv").decode("utf-8-sig")
rows = [r for r in csv.DictReader(io.StringIO(raw)) if r["TreeNames"] in donors]
assert len(rows) == len(donors) == 6
regions = [
    "Head",
    "Neck",
    "Torso",
    "Tail",
    "Humeral",
    "Forearm",
    "Hand",
    "Thigh",
    "Shank",
    "MT",
    "Pes",
]
factors = {}
for name in regions:
    sk, cv = name + "_SkinVol", name + "_CVHVol"
    ratios = [float(r[sk]) / float(r[cv]) for r in rows if r[sk] and r[cv]]
    factors[name] = {
        "n": len(ratios),
        "median": float(np.median(ratios)),
        "factor": max(1.0, float(np.median(ratios))),
    }
print("factors", factors)


# The donor table uses ONE hull per whole tail. Keep two display sections
# for curvature, but base the target on the full skeletal convex hull.
def tail_volume():
    verts = [
        tuple(float(z) * 1000 for z in line.split()[1:4])
        for line in archive.read("Alligator/Bones/WholeTail.obj").splitlines()
        if line.startswith(b"v ")
    ]
    b = bmesh.new()
    for v in verts:
        b.verts.new(v)
    bmesh.ops.convex_hull(b, input=list(b.verts), use_existing_faces=False)
    vol = b.calc_volume()
    b.free()
    return vol


def region(part):
    for prefix, name in zip(
        [
            "Skull",
            "Neck",
            "Torso",
            "Tail",
            "RHumerus",
            "RForearm",
            "RFD",
            "RFemur",
            "RTibFib",
            "RMT",
            "RHD",
        ],
        regions,
    ):
        if part.startswith(prefix):
            return name
    return {"RCarpals": "Hand", "RTarsals": "MT"}.get(
        part, "Hand" if part.startswith("RMC") else None
    )


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
s = bpy.context.scene
ms = s.muskemo
ms.convex_hull_collection = "Skeletal hulls"
ms.expanded_hull_collection = "Volume estimates"
col = bpy.data.collections.new(ms.convex_hull_collection)
s.collection.children.link(col)
ms.segment_parameter_list_arithmetic.clear()
for n, k in enumerate(regions):
    item = ms.segment_parameter_list_arithmetic.add()
    item.body_segment = f"G{n:02}_"
    item.scale_factor = factors[k]["factor"]
parts = {}
for fn in sorted(archive.namelist()):
    if not (fn.startswith("Alligator/ConvexHulls/") and fn.endswith(".obj")):
        continue
    part = Path(fn).stem.split("_")[0]
    lines = archive.read(fn).splitlines()
    v = np.array([l.split()[1:4] for l in lines if l.startswith(b"v ")], float)
    faces = np.array([l.split()[1:4] for l in lines if l.startswith(b"f ")], int)
    faces = np.where(faces < 0, faces + len(v), faces - 1)
    if part.startswith("Tail"):
        v = v * 1000 + [0, 500, 2273]
    # All transforms are derived from the skeleton. Work about the long axis
    # in local metres, keeping the original CT-frame mapping for reassembly.
    c = v.mean(axis=0)
    A = np.linalg.svd(v - c, full_matrices=False)[2][[1, 0, 2]]
    if np.linalg.det(A) < 0:
        A[0] *= -1
    name = region(part)
    label = f"G{regions.index(name):02}_" + part
    me = bpy.data.meshes.new(label)
    me.from_pydata(((v - c) @ A.T / 1000).tolist(), [], faces.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    vol = bm.calc_volume() * 1e9
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(label, me)
    col.objects.link(ob)
    parts[label] = {
        "part": part, "region": name, "frame": A.tolist(), "offset": c.tolist(), "hull_mm3": vol
    }
assert len(parts) == 44
tv = tail_volume()
print("Whole tail volume", tv)
assert 228000 < tv < 231000
split = sum(p["hull_mm3"] for p in parts.values() if p["region"] == "Tail")
factors["Tail"].update(whole_mm3=tv, split_mm3=split)
factors["Tail"]["factor"] *= tv / split
ms.segment_parameter_list_arithmetic[regions.index("Tail")].scale_factor = factors[
    "Tail"
]["factor"]
assert bpy.ops.inprop.expand_convex_hull_collection(
    arithmetic_or_logarithmic="arithmetic"
) == {"FINISHED"}
bpy.context.view_layer.update()
for label, info in parts.items():
    ob = bpy.data.objects[label + "_expanded"]
    v = np.array([list(ob.matrix_world @ p.co) for p in ob.data.vertices])
    A, c = np.array(info["frame"]), np.array(info["offset"])
    info["v"] = (v * 1000 @ A + c).round(6).tolist()
    info["f"] = [list(p.vertices) for p in ob.data.polygons]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.transform(ob.matrix_world)
    vol = bm.calc_volume() * 1e9
    bm.free()
    info["estimate_mm3"] = vol
    assert abs(vol / info["hull_mm3"] - factors[info["region"]]["factor"]) < 0.0005, (
        label,
        vol,
    )
data = {
    "donors": sorted(donors), "version": bl_info["version"], "factors": factors, "parts": parts
}
Path("prediction.json").write_text(json.dumps(data, sort_keys=True))
print("MuSkeMo verified", len(parts), "segments")
