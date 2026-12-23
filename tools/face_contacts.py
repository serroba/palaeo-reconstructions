"""Report candidate crossings for the integrated mesh. Use triangles as inspection hints."""

from pathlib import Path
import sys
import json
import bpy
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_studio import STUDY, SURFACE, OUT


def measure(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(deps).data
    mesh.calc_loop_triangles()
    locations = [v.co.copy() for v in mesh.vertices]
    lower = obj.vertex_groups["Mouth | Lower"].index
    upper = obj.vertex_groups["Mouth | Upper"].index
    roles = {
        v.index: ("lower" if g.group == lower else "upper")
        for v in obj.data.vertices
        for g in v.groups
        if g.group in (lower, upper)
    }
    triangles = []
    tags = []
    parents = []
    for tri in mesh.loop_triangles:
        if tri.material_index not in (1, 2):
            continue
        triangles.append(tuple(tri.vertices))
        parents.append(tri.polygon_index)
        tags.append(next((roles[k] for k in tri.vertices if k in roles), "head"))
    # Separate trees let us ignore any contacts internal to the imported head.
    groups = {
        label: [i for i, t in enumerate(tags) if t == label] for label in set(tags)
    }
    trees = {
        label: BVHTree.FromPolygons(
            locations, [triangles[k] for k in rows], all_triangles=True
        )
        for label, rows in groups.items()
    }
    report = {}
    for a, b in [
        ("upper", "head"),
        ("lower", "head"),
        ("upper", "lower"),
        ("upper", "upper"),
        ("lower", "lower"),
    ]:
        pairs = set()
        for m, n in trees[a].overlap(trees[b]):
            i, j = groups[a][m], groups[b][n]
            if not set(triangles[i]).isdisjoint(triangles[j]):
                continue
            # Report each original polygon pair once, excluding shared edges and vertices.
            x, y = parents[i], parents[j]
            if not set(mesh.polygons[x].vertices).isdisjoint(mesh.polygons[y].vertices):
                continue
            pairs.add((x, y) if a != b or x < y else (y, x))
        report[a + " / " + b] = sorted(pairs)
    return report


def main():
    bpy.ops.wm.open_mainfile(filepath=str(STUDY), use_scripts=False)
    obj = bpy.data.objects[SURFACE]
    records = {}
    for frame in [0, 51, 67, 78, 92, 110, 126, 151, 180]:
        bpy.context.scene.frame_set(frame)
        records[frame] = measure(obj)
        print(
            "Contacts",
            frame,
            {label: len(pairs) for label, pairs in records[frame].items()},
        )
    (OUT / "face-contacts.json").write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
