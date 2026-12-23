"""Report candidate crossings for the integrated mesh. Use triangles as inspection hints."""

import json
import sys
from pathlib import Path

import bpy
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_studio import OUT, STUDY, SURFACE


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


INSPECTION = OUT / "face-contacts.blend"
PALETTE = {
    "upper / head": (1.0, 0.34, 0.025, 1.0),
    "lower / head": (1.0, 0.34, 0.025, 1.0),
    "upper / lower": (0.0, 0.7, 1.0, 1.0),
    "upper / upper": (1.0, 0.025, 0.21, 1.0),
    "lower / lower": (1.0, 0.025, 0.21, 1.0),
}


def inspection_copy(obj, records):
    """Keep static face maps on a separate copy, leaving the studio materials intact."""
    scene = bpy.context.scene
    mesh = obj.data
    scene.frame_set(92)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    attrs = mesh.color_attributes
    for frame in (67, 92, 151):
        # Draw self-crossings last, even if a fold also contacts the original mesh.
        paint = {}
        for label, color in PALETTE.items():
            for pair in records[frame][label]:
                for index in pair:
                    paint[index] = color
        attr = attrs.new(name=f"Contacts {frame}", type="BYTE_COLOR", domain="CORNER")
        for poly in mesh.polygons:
            color = paint.get(poly.index, (0.27, 0.32, 0.36, 1))
            for loop in poly.loop_indices:
                attr.data[loop].color = color
    attrs.active_color = attrs["Contacts 92"]
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            shading = area.spaces.active.shading
            shading.type = "SOLID"
            shading.light = "STUDIO"
            shading.color_type = "VERTEX"
            shading.show_cavity = True
        if area.type == "PROPERTIES":
            area.spaces.active.context = "DATA"
    note = bpy.data.texts.new("CONTACTS | Pose maps")
    note.write("""Contact candidates on 02 | Integrated face
Orange = new tissue with existing head, blue = upper with lower, red = self-crossing.
These are static maps for specific poses. Scrubbing does not update a map.
Set the frame and choose the matching Contacts layer in Mesh Data > Color Attributes.
Use Solid shading with Color set to Attribute. Orbit below and inside the jaw.
F12 uses the standard skin. The maps only apply to this build, before manual changes.
""")
    bpy.ops.wm.save_as_mainfile(filepath=str(INSPECTION), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(INSPECTION), use_scripts=False)
    obj = bpy.context.active_object
    attrs = obj.data.color_attributes
    if obj.name != SURFACE or attrs.active_color.name != "Contacts 92":
        raise ValueError("Missing contact view")
    for frame in (67, 92, 151):
        data = attrs[f"Contacts {frame}"].data
        marked = {
            p.index
            for p in obj.data.polygons
            if max(data[p.loop_start].color[:3]) > 0.8
        }
        expected = {
            index
            for pairs in records[frame].values()
            for pair in pairs
            for index in pair
        }
        if not marked or marked != expected:
            raise ValueError(f"Invalid contact map at frame {frame}")
        print("Verified contact map", frame, len(marked), "polygons")


def fold_map(obj, counts, total):
    """Give artists a static selection of upper folds across the entire opening."""
    scene = bpy.context.scene
    scene.frame_set(92)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mesh = obj.data
    frames = mesh.attributes.new("Upper fold frames", "INT", "FACE")
    frames.data.foreach_set("value", counts)
    colors = mesh.color_attributes.new("Upper folds", "BYTE_COLOR", "CORNER")
    groups = {
        "Fold | Persistent": {i for i, n in enumerate(counts) if n == total},
        "Fold | Intermittent": {i for i, n in enumerate(counts) if 0 < n < total},
    }
    expected = {}
    for name, indices in groups.items():
        vertices = {v for i in indices for v in mesh.polygons[i].vertices}
        expected[name] = vertices
        group = obj.vertex_groups.new(name=name)
        if vertices:
            group.add(sorted(vertices), 1.0, "REPLACE")
        print(name, len(indices), "faces", len(vertices), "vertices")
    obj.vertex_groups.active_index = obj.vertex_groups["Fold | Persistent"].index
    for poly in mesh.polygons:
        n = counts[poly.index]
        color = (0.27, 0.32, 0.36, 1)
        if n:
            color = (1, 0.02, 0.12, 1) if n == total else (1, 0.55, 0.02, 1)
        for loop in poly.loop_indices:
            colors.data[loop].color = color
    mesh.color_attributes.active_color = colors
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            shading = area.spaces.active.shading
            shading.type = "SOLID"
            shading.light = "STUDIO"
            shading.color_type = "VERTEX"
            shading.show_cavity = True
        if area.type == "PROPERTIES":
            area.spaces.active.context = "DATA"
    bpy.data.texts.new("FOLDS | Start here").write(f"""Upper lip self-crossings over {total} frames
Red faces cross on every sample. Amber faces cross on some samples. Grey means no
upper self-crossing was detected. This is a static summary, including inside faces.
In Edit Mode deselect all, then use a Fold group and Select. Frame Selected to zoom.
The groups can share boundary vertices. Exact counts are on faces in Upper fold frames.
Use Contacts for individual poses and head contacts. Rebuild after changing geometry.
""")
    output = OUT / "face-folds.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(output), use_scripts=False)
    obj = bpy.context.active_object
    mesh = obj.data
    if obj.name != SURFACE or mesh.color_attributes.active_color.name != "Upper folds":
        raise ValueError("Upper fold map is not active")
    if [f.value for f in mesh.attributes["Upper fold frames"].data] != counts:
        raise ValueError("Upper fold frame counts changed")
    for name, vertices in expected.items():
        group = obj.vertex_groups[name].index
        actual = {v.index for v in mesh.vertices if any(g.group == group for g in v.groups)}
        if actual != vertices:
            raise ValueError(f"Missing fold selection in {name}")
    print("Verified upper fold map and vertex selections")


def sweep(obj, *, folds=False):
    """Separate visible margin crossings from inner returns over the opening loop."""
    scene = bpy.context.scene
    rows = obj.data.attributes["Mouth row"].data
    if {r.value for r in rows} != set(range(17)):
        raise ValueError("Incomplete mouth row map")
    counts_by_face = [0] * len(obj.data.polygons)
    results = {}
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        hits = measure(obj)
        if folds:
            # A face may intersect several neighbours during the same frame.
            for face in {i for pair in hits["upper / upper"] for i in pair}:
                counts_by_face[face] += 1
        stats = {key: len(pairs) for key, pairs in hits.items()}
        for side in ("upper", "lower"):
            pairs = hits[side + " / head"]
            stats[side + " outer / head"] = sum(
                1 <= rows[i].value <= 9 for i, _ in pairs
            )
        results[frame] = stats
    for key in stats:
        counts = [row[key] for row in results.values()]
        print(
            "Loop",
            key,
            "frames with hits",
            sum(v > 0 for v in counts),
            "range",
            min(counts),
            max(counts),
        )
    if folds:
        fold_map(obj, counts_by_face, len(results))
    (OUT / "face-sweep.json").write_text(json.dumps(results, indent=1) + "\n")


def main():
    bpy.ops.wm.open_mainfile(filepath=str(STUDY), use_scripts=False)
    obj = bpy.data.objects[SURFACE]
    if "--sweep" in sys.argv or "--folds" in sys.argv:
        sweep(obj, folds="--folds" in sys.argv)
        return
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
    inspection_copy(obj, records)


if __name__ == "__main__":
    main()
