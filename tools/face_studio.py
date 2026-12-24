"""Integrated mouth experiment for the adult Blender rig."""

import itertools
import sys
from heapq import heappop, heappush
from math import atan2, cos, degrees, hypot, pi, radians, sin
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_rex import OUT, load, require
from lip_motion import opening
from rex_lips import CLOSURE, curve, triwave
from rex_v2 import smooth
from rex_v3 import margin

NAME = "Tirannosaurus_Rex_v3"
# Station, upper attachment radius and height, lower attachment radius and height
GUIDES = [
    (8, 55, 40, 56, 21),
    (17, 56, 44, 57, 22),
    (28, 56, 46, 54, 22),
    (42, 58, 45, 48, 21),
    (55, 55, 42, 37, 16),
    (67, 48, 42, 31, 9),
    (80, 38, 43, 28, 4),
    (94, 39, 40, 26, 1),
    (112, 41, 38, 25, 0),
    (125, 41, 37, 22, -2),
    (140, 41, 39, 20, -3),
    (154, 40, 42, 19, -4),
    (170, 42, 45, 19, -4),
    (187, 44, 48, 19, -4),
    (200, 45, 49, 19, -4),
    (210, 44, 51, 19, -4),
]


def section(v):
    x, y, z = v
    cx = min(4, max(0, (y - 60) / 15))
    d = -1 if x < cx else 1
    u = y if y <= 120 else 120 + degrees(atan2(y - 120, abs(x - 4)))
    return d * (210 - u), hypot(x - cx, max(0, y - 120)), z


def trace(points, upper):
    scores = {}
    for v, p in points.items():
        u, r, z = section(p)
        station = 210 - abs(u)
        if station < 3 or r < 10:
            continue
        a, b, c, e = curve(station, GUIDES)
        rad, height = (a, b) if upper else (c, e)
        if not upper:
            rad -= (
                (2.9 if u > 0 else -2.9)
                * smooth((station - 50) / 40)
                * (1 - smooth((station - 120) / 90))
            )
        err = hypot((r - rad) * 1.2, z - height)
        if err < 11:
            scores[v] = (err, u)
    # End the lower cut where the gum turns up into the cheek fold.
    dest = 210 - (10 if upper else 17)
    start, end = (
        min(scores, key=lambda v: hypot(scores[v][1] - goal, scores[v][0]))
        for goal in (-dest, dest)
    )
    parents = {start: None}
    dist = {start: 0.0}
    todo = [(0, start.index, start)]
    while todo:
        cost, _, v = heappop(todo)
        if v == end:
            break
        if cost > dist[v]:
            continue
        for edge in v.link_edges:
            w = edge.other_vert(v)
            if w not in scores or not edge.is_manifold:
                continue
            err, u = scores[w]
            step = (points[w] - points[v]).length
            new = cost + step * (1 + 0.1 * err**2) + max(0, scores[v][1] - u) * 12
            if new < dist.get(w, float("inf")):
                parents[w] = v
                dist[w] = new
                heappush(todo, (new, w.index, w))
    line = []
    while end is not None:
        line.append(end)
        end = parents[end]
    return line[::-1]


def extend_skin(outside, inside, goals, allowed):
    """Diffuse the rim movement back through the outer skin along native edges."""
    # Ignore inward routes through the two ends of the incision.
    blocked = set(inside)
    frontier = [(0.0, i, v.index, v) for i, v in enumerate(outside) if v not in blocked]
    seen = {}
    radius = 0.029
    while frontier:
        dist, i, _, v = heappop(frontier)
        if v in seen or v in blocked or dist >= radius:
            continue
        seen[v] = (i, dist)
        for e in v.link_edges:
            w = e.other_vert(v)
            if w not in seen and w not in blocked and (allowed is None or w in allowed):
                length = (v.co - w.co).length
                heappush(frontier, (dist + length, i, w.index, w))
    deltas = {v: [p - v.co for p in targets] for v, targets in goals.items()}
    offsets = {
        v: [d * (1 - dist / radius) ** 1.4 for d in deltas[outside[i]]]
        for v, (i, dist) in seen.items()
    }
    for _ in range(12):
        field = offsets.copy()
        for v, ds in offsets.items():
            if v in deltas:
                continue
            ns = [e.other_vert(v) for e in v.link_edges]
            field[v] = [
                d.lerp(
                    sum((offsets[w][k] for w in ns if w in offsets), Vector())
                    / len(ns),
                    0.68,
                )
                for k, d in enumerate(ds)
            ]
        offsets = field
    # Reject excessive stretch or reversed native triangles in any corrective.
    faces = {f for v in offsets for f in v.link_faces}
    for face in faces:
        require(len(face.verts) == 3, "Unexpected source topology near snout")
        a, b, c = face.verts
        n = (b.co - a.co).cross(c.co - a.co)
        for k in range(3):
            x, y, z = (
                v.co + offsets[v][k] if v in offsets else v.co for v in (a, b, c)
            )
            moved = (y - x).cross(z - x)
            require(
                moved.dot(n) > 0 and 0.4 * n.length < moved.length < 3 * n.length,
                "Facial triangle flipped or stretched",
            )
    result = []
    for v, ds in offsets.items():
        coords = [v.co + d for d in ds]
        v.co = coords[0]
        result.append((v, coords))
    print("Snout" if allowed is None else "Chin", len(result))
    return result


ROWS = 16


def insert(bm, path, points, space, upper, material):
    # Split a single chain of existing edges. Keep the outer and oral
    # surfaces linked through the new faces, including both end caps.
    row_id = bm.faces.layers.int["Mouth row"]
    tone = bm.loops.layers.float_color["Mouth tone"]
    uv = bm.loops.layers.uv.active
    deform = bm.verts.layers.deform.active
    tag = bm.verts.layers.int.get("rail") or bm.verts.layers.int.new("rail")
    for v in bm.verts:
        v[tag] = 0
    for i, v in enumerate(path, 1):
        v[tag] = i
    edges = [bm.edges.get((v, w)) for v, w in itertools.pairwise(path)]
    orig = [points[v] for v in path]
    bmesh.ops.split_edges(bm, edges=edges)
    lines = [[None] * len(path) for _ in range(2)]
    for e in bm.edges:
        if len(e.link_loops) != 1:
            continue
        loop = e.link_loops[0]
        a, b = loop.vert, loop.link_loop_next.vert
        if not a[tag] or not b[tag] or abs(a[tag] - b[tag]) != 1:
            continue
        inside = (a[tag] < b[tag]) == upper
        for v in (a, b):
            row = lines[int(inside)]
            require(row[v[tag] - 1] in (None, v), "Overlapping seam")
            row[v[tag] - 1] = v
    outside, inside = lines
    require(all(outside) and all(inside), "Incomplete incision")
    require(
        inside[0] == outside[0] and inside[-1] == outside[-1], "Disconnected endpoints"
    )
    guides = [margin(upper, shape)["points"] for shape in ("rest", "flex", "wide")]

    def rim(guide, u):
        f = (u / 220 + 1) * 184
        c = int(f)
        return Vector(guide[29 * c + 24]).lerp(Vector(guide[29 * (c + 1) + 24]), f - c)

    def blur(vals):
        return (
            [vals[0]]
            + [(a + b * 2 + c) * 0.25 for a, b, c in zip(vals, vals[1:], vals[2:])]
            + [vals[-1]]
        )

    stations = blur(blur([section(p)[0] for p in orig]))
    roots = blur(blur(orig))
    lengths = [0.0]
    for a, b in itertools.pairwise(roots):
        lengths.append(lengths[-1] + (b - a).length)

    # Pick a turning vertex at each repeat, never in the middle of a face.
    def tile(lengths, span):
        breaks = [0]
        while lengths[-1] - lengths[breaks[-1]] > span * 1.4:
            breaks.append(
                min(
                    range(breaks[-1] + 1, len(lengths)),
                    key=lambda i: abs(lengths[i] - lengths[breaks[-1]] - span),
                )
            )
        breaks.append(len(lengths) - 1)
        values = [0.0]
        for segment, (a, b) in enumerate(itertools.pairwise(breaks)):
            for k in range(a + 1, b + 1):
                values.append(
                    triwave(
                        segment + (lengths[k] - lengths[a]) / (lengths[b] - lengths[a])
                    )
                )
        return values

    phase = tile(lengths, 29 if upper else 47)
    goals = {}
    grid = []
    keys = []

    def to_mesh(p):
        return space @ (p * 0.001)

    sign = -1 if upper else 1
    for i, (base, rail, station) in enumerate(zip(orig, roots, stations)):
        a, b = outside[i], inside[i]
        if a == b:
            grid.append([a] * (ROWS + 1))
            continue
        u = 210 - abs(station)
        theta = radians(max(u - 120, 0))
        radial = Vector(((-1 if station < 0 else 1) * cos(theta), sin(theta), 0))
        vertical = Vector((0, 0, sign))
        fade = smooth(min(i, len(orig) - 1 - i) / 4)
        anchor = base.lerp(rail, 0.48 * fade)
        if not upper:
            anchor += radial * (
                1.3 * smooth((u - 69) / 21) * (1 - smooth((u - 117) / 25))
            )
            anchor += radial * (smooth((u - 95) / 75) * 2.5)
        a.co = to_mesh(anchor)
        inner = (
            anchor + (-radial * 1.3 + vertical * 0.52) * fade
            if upper
            else base + (radial * (-0.1) + vertical * 0.1) * fade
        )
        b.co = to_mesh(inner)
        targets = [rim(g, station) + vertical * 2.65 for g in guides]
        nose = smooth((u - 114) / 45)
        for index, tip in enumerate(targets):
            if not upper:
                tip += radial * (nose * 2.2 + 0.85 * smooth((u - 80) / 30))
            else:
                tip += radial * (nose * 1.65)
            if u < 48:
                tip -= radial * (3.3 if upper else 1.35) * (1 - smooth((u - 20) / 28))
            if u < 49:
                corner = 1 - smooth((u - 13) / 36)
                tip -= radial * 1.5 * corner
                tip -= vertical * (3.0 if upper else 1.5) * corner
            if not upper and index != 2:
                tip += vertical * (0.8 * (1 - smooth((u - 31) / 34)))
            if index != 2:
                tip += vertical * (2.4 * (1 - smooth((u - 36) / 31)))
        # Limit retraction to retain a rounded outer edge at full gape.
        offset = targets[2] - rail
        targets[2] = (
            rail
            + vertical * max(3.4 if upper else 3, offset.dot(vertical))
            + radial * max(-0.8 if upper else 2.2, offset.dot(radial))
        )
        column = [a]
        for k in range(ROWS):
            coords = []
            for shape_index, tip in enumerate(targets):
                t = k / 9 if k <= 9 else (ROWS - k) / 7
                if upper and k <= 9:
                    # Move the native textured edge partway down the outer arc.
                    # Leave the two corners in place so the incision can taper.
                    reach = (0.65 - 0.06 * nose) * smooth((u - 14) / 24)
                    t = reach + (1 - reach) * t
                if not upper and k <= 9:
                    # The front of the chin has little clearance behind the skin.
                    # Use most of the native surface movement at the rear.
                    reach = (
                        0.44
                        - 0.21 * smooth((u - 47) / 29)
                        - 0.12 * nose
                        - 0.095 * smooth((u - 140) / 45)
                    ) * smooth((u - 19) / 23)
                    t = reach + (1 - reach) * t
                source = anchor if k <= 9 else inner
                delta = tip - rail
                out = delta.dot(radial)
                thickness = 1.5 if upper else 1.35
                # Two arcs reach a common lip crest. The inner wall turns back to the gum.
                p = source.lerp(rail, smooth(t) if upper else smooth(t) * fade)
                p += vertical * (
                    max(1.3, delta.dot(vertical)) * (1 - (1 - t) ** 1.42) * fade
                )
                p += radial * (
                    out * (smooth(t) if upper else (t * 1.18 - 0.18 * t * t)) * fade
                )
                if k <= 9:
                    p += radial * (
                        sin(pi * t) * fade * (nose * 0.35 if not upper else 0.16)
                    )
                    p += radial * (thickness * sin(pi * t) * fade)
                else:
                    if upper:
                        p -= radial * ((2.1 + max(0, out) * 0.12) * sin(pi * t) * fade)
                    else:
                        p -= radial * (
                            (1.9 - 0.5 * smooth((u - 45) / 35)) * t * sin(pi * t) * fade
                        )
                if not upper:
                    p += (
                        radial
                        * (1 - smooth((u - 123) / 21))
                        * smooth((u - 61) / 20)
                        * fade
                        * (3.1 * sin(t * pi) * (1 - t) ** 0.4)
                    )
                    p += (
                        radial
                        * smooth((u - 31) / 19)
                        * (1 - smooth((u - 56) / 26))
                        * sin(t * pi)
                        * 2.0
                        * fade
                    )
                if upper:
                    p -= radial * 1.05 * smooth((u - 139) / 34) * t * fade
                # Roll the lip into the oral wall and let the terminal quads taper.
                if k <= 9:
                    p -= radial * (t**5) * (0.68 if upper else 0.98) * fade
                    if not upper:
                        p += radial * 1.4 * nose * fade * sin(pi * t)
                if upper and k <= 9:
                    # The two sides of the cheek sit at different depths.
                    correction = (
                        5.4 * smooth((u - 57) / 18) * (1 - smooth((u - 109) / 21))
                    )
                    p += (
                        radial
                        * correction
                        * smooth((1 - t) / 0.35)
                        * (1.0 if station > 0 else 0.55)
                    )
                if upper:
                    p += radial * 1.44 * nose * smooth(t) * fade
                if not upper:
                    p -= (
                        vertical
                        * 0.65
                        * smooth((u - 59) / 10)
                        * (1 - smooth((u - 75) / 9))
                        * t
                        * fade
                    )
                    # Bow the return outward until it clears the original gum.
                    if k > 9:
                        p += (
                            radial
                            * (1.9 + 3.25 * smooth((u - 49) / 42))
                            * (1 - t) ** 2
                            * sin(t * pi)
                            * fade
                        )
                    p -= radial * 0.4 * nose * smooth(t) * fade
                    if shape_index != 2:
                        p.y -= 4.5 * (1 - smooth((u - 32) / 21)) * fade * smooth(t)
                    p += radial * 1.45 * (1 - smooth((u - 28) / 19)) * fade * t
                if not upper and k <= 9:
                    p += radial * 2.1 * nose * (1 - t) ** 2
                    p += (
                        radial
                        * (1.7 + 1.1 * smooth((u - 53) / 15))
                        * (1 - smooth((u - 103) / 24))
                        * fade
                        * (1 - t**2)
                    )
                coords.append(to_mesh(p))
            if k == 0:
                goals[a] = coords
                continue
            v = bm.verts.new(coords[0])
            for g, w in a[deform].items():
                v[deform][g] = w
            keys.append((v, coords))
            column.append(v)
        column.append(b)
        grid.append(column)
    extra = extend_skin(outside, inside, goals, None if upper else points)
    for i in range(len(grid) - 1):
        for row in range(ROWS):
            corners = [(i, row), (i + 1, row), (i + 1, row + 1), (i, row + 1)]
            if not upper:
                corners.reverse()
            corners = list({grid[col][k]: (col, k) for col, k in corners}.items())
            face = bm.faces.new([v for v, _ in corners])
            face.material_index = material
            face[row_id] = row + 1
            face.smooth = True
            for loop, (v, (col, k)) in zip(face.loops, corners):
                length = stations[col] * 0.84
                if k <= 9:
                    if upper:
                        x = 131 + 11 * k / 9 + 1.4 * sin(length / 6)
                        y = 862 + 57 * phase[col]
                    else:
                        x = 108 + 39 * triwave(k / 5) + 1.5 * sin(length / 8)
                        y = 749 + 84 * phase[col]
                else:
                    x = 259 + 54 * phase[col]
                    y = 833 + 56 * (k - 10) / 6
                loop[uv].uv = (x / 1024, 1 - y / 1024)
                shade = curve(
                    k,
                    [
                        (0, 0.9),
                        (3, 0.82),
                        (6, 0.72),
                        (8, 0.48),
                        (9, 0.24),
                        (10, 0.50),
                        (16, 0.78),
                    ],
                )[0]
                if upper:
                    loop[tone] = (shade * 0.68, shade * 0.68, shade * 0.72, 1.0)
                else:
                    scale = 0.65 + 0.29 * smooth(((210 - abs(stations[col])) - 60) / 55)
                    loop[tone] = (
                        shade * 1.05 * scale,
                        shade * 1.04 * scale,
                        shade * 1.05 * scale,
                        1.0,
                    )
    bm.verts.index_update()
    bm.normal_update()
    print("rails", upper, len(grid), "new points", len(keys))
    return keys, extra


KEPT_NORMAL = "Original normal"
KEPT_PLACE = "Original place"


def restore_normals(mesh):
    """Give back the artist's normals wherever the skin was left as it was.

    A corner keeps Blender's own smooth normal if its vertex moved, or if a
    new face touches that vertex, so the lips still blend into the skin.
    """
    kept = mesh.attributes[KEPT_NORMAL].data
    home = mesh.attributes[KEPT_PLACE].data
    changed = {
        v.index for v in mesh.vertices if (v.co - home[v.index].vector).length > 1e-6
    }
    # A corner of a new face was never given a normal to carry.
    changed.update(
        loop.vertex_index for loop in mesh.loops if kept[loop.index].vector.length < 0.5
    )
    custom = [
        (0.0, 0.0, 0.0)
        if loop.vertex_index in changed
        else tuple(kept[loop.index].vector)
        for loop in mesh.loops
    ]
    mesh.normals_split_custom_set(custom)
    for name in (KEPT_NORMAL, KEPT_PLACE):
        mesh.attributes.remove(mesh.attributes[name])
    mesh.update()
    # Read the normals back. Blender stores them in its own form and may
    # average neighbours, so check what it will draw against what was asked.
    turned = [
        degrees(corner.vector.angle(Vector(normal)))
        for corner, normal in zip(mesh.corner_normals, custom)
        if any(normal)
    ]
    require(turned and max(turned) < 1.0, "Restored normals differ from the original")
    print("largest restored normal error", round(max(turned), 4), "degrees")
    return len(turned), len(custom)


def build():
    rig = load(False)
    opening(rig)
    bpy.context.scene.frame_set(149)
    obj = bpy.data.objects[NAME]
    reference = obj.copy()
    reference.data = obj.data.copy()
    reference.name = SOURCE
    bpy.context.scene.collection.objects.link(reference)
    obj.name = SURFACE
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.loops.layers.float_color.new("Mouth tone")
    bm.faces.layers.int.new("Mouth row")
    bm.verts.layers.int.new("rail")
    # The merge below joins vertices the artist kept apart. Blender stores each
    # custom normal against its neighbours, so after the merge the stored
    # values read as different directions over most of the head. Carry every
    # corner's own normal and every vertex's place across the edit, and put
    # the normals back afterwards where the skin was left as it was.
    kept = bm.loops.layers.float_vector.new(KEPT_NORMAL)
    home = bm.verts.layers.float_vector.new(KEPT_PLACE)
    normals = [n.vector.copy() for n in obj.data.corner_normals]
    for face, polygon in zip(bm.faces, obj.data.polygons):
        for loop, index in zip(face.loops, polygon.loop_indices):
            require(
                loop.vert.index == obj.data.loops[index].vertex_index,
                "Corner order changed",
            )
            loop[kept] = normals[index]
    for v in bm.verts:
        v[home] = v.co
    headverts = [
        v for v in bm.verts if any(f.material_index == 1 for f in v.link_faces)
    ]
    bmesh.ops.remove_doubles(bm, verts=headverts, dist=5e-8)
    bm.verts.index_update()
    head, jaw = (rig.data.bones[n] for n in ("DEF-head", "DEF-jaw"))
    deform = bm.verts.layers.deform.active
    before = sum(not e.is_manifold for e in bm.edges)
    obj.data.materials.append(obj.data.materials[1].copy())
    newkeys = []
    bands = []
    patches = []
    for upper, bone in ((True, head), (False, jaw)):
        space = (
            Matrix.Translation(jaw.head_local)
            @ head.matrix_local.to_quaternion().to_matrix().to_4x4()
            if upper
            else jaw.matrix_local @ Matrix.Rotation(-radians(CLOSURE), 4, "X")
        )
        inv = space.inverted()
        group = obj.vertex_groups[bone.name].index
        points = {
            v: (inv @ v.co) * 1000 for v in bm.verts if v[deform].get(group, 0) > 0.49
        }
        path = trace(points, upper)
        band, extra = insert(
            bm, path, points, space, upper, len(obj.data.materials) - 1
        )
        bands.append(band)
        patches.append(extra)
        newkeys += band + extra
    bm.verts.index_update()
    require(
        sum(not e.is_manifold for e in bm.edges) == before, "Changed open edge count"
    )
    masks = [
        (label, [v.index for v, _ in band])
        for label, band in zip(("Mouth | Upper", "Mouth | Lower"), bands)
    ]
    require(
        len({v for v, _ in newkeys}) == len(newkeys), "Overlapping corrective regions"
    )
    masks[:0] = [
        (label, [v.index for v, _ in patch])
        for label, patch in zip(("Mouth | Snout", "Mouth | Chin"), patches)
    ]
    newkeys = [(v.index, coords) for v, coords in newkeys]
    bm.verts.layers.int.remove(bm.verts.layers.int["rail"])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    restored, corners = restore_normals(obj.data)
    print("original normals restored on", restored, "of", corners, "corners")
    for label, indices in masks:
        obj.vertex_groups.new(name=label).add(indices, 1.0, "REPLACE")
    for vi, coords in newkeys:
        require(
            (obj.data.vertices[vi].co - coords[0]).length < 1e-7,
            "Corrective indexing changed",
        )
    obj.shape_key_add(name="Rest")
    basis = (head.matrix_local.inverted() @ jaw.matrix_local).to_euler("XYZ").x
    gap = f"(({radians(CLOSURE) - basis:.9f}-opening)/{radians(1):.12f})"
    for idx, name, expression in (
        (
            1,
            "Small movement",
            f"max(0,min(1,{gap}/3.36))*max(0,min(1,(10-{gap})/6.64))",
        ),
        (2, "Open jaw", f"max(0,min(1,({gap}-5)/21))"),
    ):
        key = obj.shape_key_add(name=name)
        for vi, coords in newkeys:
            key.data[vi].co = coords[idx]
        d = key.driver_add("value").driver
        var = d.variables.new()
        var.type = "TRANSFORMS"
        var.name = "opening"
        t = var.targets[0]
        t.id = rig
        t.bone_target = jaw.name
        t.transform_type = "ROT_X"
        t.transform_space = "LOCAL_SPACE"
        t.rotation_mode = "XYZ"
        d.expression = expression
    mat = obj.data.materials[-1]
    mat.name = "04 | Scale transition"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"]
    mix = nodes.new("ShaderNodeMixRGB")
    mix.location = (bsdf.location.x - 245, bsdf.location.y + 75)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    colors = nodes.new("ShaderNodeVertexColor")
    colors.layer_name = "Mouth tone"
    colors.location = (mix.location.x - 240, mix.location.y + 200)
    links.new(base.links[0].from_socket, mix.inputs[1])
    links.new(colors.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], base)
    cornea = next(
        n
        for n in bpy.data.materials["Eye_Cornea_FBX"].node_tree.nodes
        if n.type == "BSDF_PRINCIPLED"
    )
    for name, value in [
        ("Alpha", 0.095),
        ("Roughness", 0.125),
        ("Metallic", 0.0),
        ("Base Color", (0.05, 0.036, 0.025, 1.0)),
        ("IOR", 1.37),
        ("Coat Weight", 0.45),
    ]:
        cornea.inputs[name].default_value = value
    studio(obj, rig, reference)


CONTROL = "01 | Face controls"
SURFACE = "02 | Integrated face"
SOURCE = "03 | Original skin"
STUDY = OUT / "face-studio.blend"
CHECKS = ((67, 152), (92, 145), (151, 178), (151, 90), (92, 34), (0, 150))


def property_driver(owner, attr, ctrl, key, expression="value", index=None):
    fc = owner.driver_add(attr) if index is None else owner.driver_add(attr, index)
    d = fc.driver
    var = d.variables.new()
    var.type = "SINGLE_PROP"
    var.name = "value"
    var.targets[0].id = ctrl
    var.targets[0].data_path = f'["{key}"]'
    d.expression = expression


def update_control(ctrl, key, value):
    ctrl[key] = value
    ctrl.update_tag()
    bpy.context.view_layer.update()


def studio(obj, rig, reference):
    scene = bpy.context.scene
    scene.name = "T. rex | Facial reconstruction"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 960
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//renders/face-"
    scene.world = bpy.data.worlds.new("Blue grey studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.12, 0.17, 0.20, 1)
    bg.inputs[1].default_value = 0.45
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.frame_set(92)
    rig.animation_data.action.name = "05 | Opening study"
    scene.timeline_markers.clear()
    for frame, label in [(0, "Idle"), (67, "Parting"), (92, "Open jaw"), (151, "Rest")]:
        scene.timeline_markers.new(label, frame=frame)
    stage = bpy.data.collections.new("Studio | Head tracking")
    scene.collection.children.link(stage)
    ctrl = bpy.data.objects.new(CONTROL, None)
    scene.collection.objects.link(ctrl)
    ctrl.empty_display_size = 0.01
    ctrl["Original"] = False
    ctrl.id_properties_ui("Original").update(
        description="Compare exposed teeth with the integrated mouth at this frame",
        default=False,
    )
    ctrl["View angle"] = 145.0
    ctrl.id_properties_ui("View angle").update(
        min=0.0,
        max=180.0,
        default=145.0,
        description="0 and 180 are profiles, 90 is front",
    )
    ctrl["Frame width"] = 0.33
    ctrl.id_properties_ui("Frame width").update(
        min=0.1,
        max=0.6,
        default=0.33,
        precision=3,
        description="Decrease for a closer view",
    )
    # Adjust jaw articulation directly, without destroying the active action.
    ctrl["Manual jaw"] = False
    ctrl.id_properties_ui("Manual jaw").update(
        description="Override only the jaw while retaining the animated body",
        default=False,
    )
    ctrl["Jaw opening"] = 0.0
    ctrl.id_properties_ui("Jaw opening").update(
        description="Degrees from the study rest. Enable Manual jaw to use this control.",
        min=0.0,
        max=24.0,
        default=0.0,
    )
    target = bpy.data.objects.new("Manual opening", None)
    stage.objects.link(target)
    target.empty_display_size = 0.005
    jawbone = rig.pose.bones["DEF-jaw"]
    basis = (
        (jawbone.parent.bone.matrix_local.inverted() @ jawbone.bone.matrix_local)
        .to_euler("XYZ")
        .x
    )
    property_driver(
        target,
        "rotation_euler",
        ctrl,
        "Jaw opening",
        f"{radians(CLOSURE) - basis:.10f}-value*0.0174532925199433",
        0,
    )
    override = jawbone.constraints.new("COPY_ROTATION")
    override.name = "Manual opening"
    override.owner_space = "LOCAL"
    override.target_space = "WORLD"
    override.target = target
    property_driver(override, "influence", ctrl, "Manual jaw")
    for variant, expression in [(obj, "value"), (reference, "1-value")]:
        for prop in ("hide_render", "hide_viewport"):
            property_driver(variant, prop, ctrl, "Original", expression)
    reference.hide_select = True
    head = rig.pose.bones["DEF-head"]
    jaw = rig.pose.bones["DEF-jaw"]
    axes = head.matrix.to_quaternion()
    center = jaw.head + axes @ Vector((0, 0.080, 0.035))
    pivot = bpy.data.objects.new("Head frame", None)
    stage.objects.link(pivot)
    pivot.empty_display_size = 0.008
    pivot.parent = rig
    pivot.parent_type = "BONE"
    pivot.parent_bone = head.name
    bpy.context.view_layer.update()
    pivot.matrix_world = Matrix.Translation(center) @ axes.to_matrix().to_4x4()
    orbit = bpy.data.objects.new("Azimuth", None)
    stage.objects.link(orbit)
    orbit.empty_display_size = 0.005
    orbit.parent = pivot
    property_driver(
        orbit, "rotation_euler", ctrl, "View angle", "value*0.0174532925199433", 2
    )
    c = bpy.data.cameras.new("Face detail")
    cam = bpy.data.objects.new("Face detail", c)
    stage.objects.link(cam)
    scene.camera = cam
    cam.parent = orbit
    cam.location = (0.5, 0, 0.022)
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    c.type = "ORTHO"
    c.clip_start = 0.001
    c.passepartout_alpha = 1
    property_driver(c, "ortho_scale", ctrl, "Frame width")
    for name, x, y, z, energy, color in [
        ("Key", -0.34, 0.21, 0.38, 4.5, (1, 0.87, 0.72)),
        ("Fill", -0.26, 0.36, -0.12, 1.6, (0.7, 0.83, 1)),
        ("Rim", 0.19, -0.14, 0.27, 5.2, (1, 0.88, 0.70)),
        ("Bounce", 0.36, 0.30, 0.21, 1.6, (0.89, 0.92, 1)),
    ]:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.size = 0.28
        data.color = color
        light = bpy.data.objects.new(name, data)
        stage.objects.link(light)
        light.parent = pivot
        light.location = (x, y, z)
        light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
    for item in stage.objects:
        item.hide_select = True
    for item in bpy.context.selected_objects:
        item.select_set(False)
    ctrl.select_set(True)
    bpy.context.view_layer.objects.active = ctrl
    bpy.context.view_layer.update()
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.overlay.show_overlays = False
            view.shading.type = "MATERIAL"
            view.shading.use_scene_lights = True
            view.shading.use_scene_world = True
            view.region_3d.view_location = center
            view.region_3d.view_distance = 0.36
            view.region_3d.view_rotation = cam.matrix_world.to_quaternion()
            view.region_3d.view_perspective = "CAMERA"
            view.region_3d.view_camera_zoom = 15
            view.show_region_ui = True
        if area.type == "PROPERTIES":
            area.spaces.active.context = "OBJECT"
    note = bpy.data.texts.new("START HERE | Face studio")
    note.write("""TYRANNOSAURUS REX   /   Facial study 06

Space plays the eight-second loop. Use the timeline markers at 67, 92 and 151.
Select 01 | Face controls. In Object Properties expand Custom Properties.
Original switches the skin at the same camera angle and jaw pose.
View angle goes from one profile through 90 degrees at the nose to the other.
Manual jaw lets you set Jaw opening from 0 to 24 degrees at any frame.
Turn it off to return to the animated jaw. Frame width controls the close-up. Numpad 0 leaves or returns to this camera.
F12 renders the current view. Use Save As before editing a generated file.

02 | Integrated face has editable connected geometry, mouth selection groups,
a Mouth tone attribute and driven shape keys. Mouth | Snout selects the
original skin carried toward the upper edge. Mouth | Chin selects the native
lower skin. Mouth row labels the outer faces 1-9 and inner return 10-16. Original clips remain on TRex_Rig.
The new geometry and motion are interpretations. Inspect the back corner and
tooth clearance. This study is separate from the HistEclipse release.

Adapted from AnimalAnimator.com under CC BY 4.0.
https://animalanimator.com/free-3d-animated-t-rex-reference/
https://creativecommons.org/licenses/by/4.0/
Changes include connected mouth geometry, UVs, materials, lighting and controls.
See species/tyrannosaurus-rex/reviews/face-v7 in the reconstruction repository.
""")
    OUT.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(STUDY), compress=True)


def check():
    bpy.ops.wm.open_mainfile(filepath=str(STUDY), use_scripts=False)
    scene = bpy.context.scene
    ctrl = bpy.data.objects[CONTROL]
    obj = bpy.data.objects[SURFACE]
    source = bpy.data.objects[SOURCE]
    require(
        scene.camera and scene.frame_current == 92 and not ctrl["Original"],
        "Opening view changed",
    )
    require(
        obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) == 3,
        "Missing mouth controls",
    )
    require(
        len(source.data.vertices) == 28633 and len(source.data.polygons) == 29356,
        "Original changed",
    )
    for original in (True, False):
        update_control(ctrl, "Original", original)
        for prop in ("hide_render", "hide_viewport"):
            require(
                getattr(source, prop) != original and getattr(obj, prop) == original,
                "Comparison failed",
            )
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    faces = [p for p in bm.faces if p.material_index == 2]
    require(
        len(faces) > 2000 and all(e.is_contiguous for f in faces for e in f.edges),
        "Broken new face edge",
    )
    require(all(f.calc_area() > 1e-14 for f in faces), "Collapsed mouth polygon")
    print("Integrated mouth faces", len(faces))
    bm.free()
    rig = bpy.data.objects["TRex_Rig"]

    def measure():
        jaw = rig.pose.bones["DEF-jaw"]
        return degrees((jaw.parent.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x)

    normal = measure()
    update_control(ctrl, "Manual jaw", True)
    for opening_value in (0.0, 3.0, 15.0, 24.0):
        update_control(ctrl, "Jaw opening", opening_value)
        gap = CLOSURE - measure()
        keys = obj.data.shape_keys.key_blocks
        print("Dial", opening_value, "measured", gap, "key", keys["Open jaw"].value)
        require(abs(gap - opening_value) < 0.01, "Jaw dial changed")
        require(
            abs(keys["Open jaw"].value - max(0, (opening_value - 5) / 21)) < 0.001,
            "Retraction driver changed",
        )
    update_control(ctrl, "Manual jaw", False)
    require(abs(normal - measure()) < 0.01, "Could not restore animated jaw")
    check_loop(scene, obj, rig)
    for frame, angle in CHECKS:
        scene.frame_set(frame)
        update_control(ctrl, "View angle", float(angle))
        head = bpy.data.objects["TRex_Rig"].pose.bones["DEF-head"]
        jaw = bpy.data.objects["TRex_Rig"].pose.bones["DEF-jaw"]
        local = head.matrix.to_quaternion().inverted() @ (
            scene.camera.matrix_world.translation - jaw.head
        )
        target = Vector(
            (0.5 * cos(radians(angle)), 0.080 + 0.5 * sin(radians(angle)), 0.057)
        )
        require((local - target).length < 0.0001, "Head tracking error")
        if "--review" in sys.argv:
            render_view(scene, ctrl, frame, angle)
    print(
        "Verified camera tracking, joined mouth and original switch with scripts disabled"
    )


def mouth_triangles(obj):
    # The generated margins use a fixed vertex order. Keep the head vertices
    # out of this test except where a new face shares the original edge.
    groups = [obj.vertex_groups["Mouth | " + name].index for name in ("Upper", "Lower")]
    tags = {
        v.index: g.group
        for v in obj.data.vertices
        for g in v.groups
        if g.group in groups
    }
    for group in groups:
        triangles = [
            tuple(t.vertices)
            for t in obj.data.loop_triangles
            if t.material_index == 2 and any(tags.get(v) == group for v in t.vertices)
        ]
        require(triangles, "Empty lip surface")
        ids = sorted({v for t in triangles for v in t})
        lookup = {v: i for i, v in enumerate(ids)}
        yield ids, [tuple(lookup[v] for v in t) for t in triangles]


def check_loop(scene, obj, rig):
    """Evaluate the whole loop so a bad driver or vertex remap fails the build."""
    deps = bpy.context.evaluated_depsgraph_get()
    samples = [
        v.index
        for v in obj.data.vertices
        if any(g.group >= len(obj.vertex_groups) - 2 for g in v.groups)
    ]
    require(len(samples) == 2940, "Unexpected mouth selection groups")
    surfaces = list(mouth_triangles(obj))
    first = None
    for f in range(193):
        scene.frame_set(f)
        jaw = rig.pose.bones["DEF-jaw"]
        gap = CLOSURE - degrees(
            (jaw.parent.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x
        )
        flex = min(1, max(0, gap / 3.36)) * min(1, max(0, (10 - gap) / 6.64))
        keys = obj.data.shape_keys.key_blocks
        require(abs(keys["Small movement"].value - flex) < 0.002, f"Bad flex at {f}")
        require(
            abs(keys["Open jaw"].value - min(1, max(0, (gap - 5) / 21))) < 0.002,
            f"Bad opening at {f}",
        )
        posed = obj.evaluated_get(deps).data.vertices
        upper, lower = (
            BVHTree.FromPolygons([posed[v].co for v in ids], tris, all_triangles=True)
            for ids, tris in surfaces
        )
        require(not upper.overlap(lower), f"Opposing lips cross at frame {f}")
        sample = [posed[i].co.copy() for i in samples[::19]]
        require(all(v.length < 2 for v in sample), f"Invalid coordinates at {f}")
        if f == 0:
            first = sample
        elif f == 192:
            error = max((a - b).length for a, b in zip(first, sample))
            print("Loop error", error)
            require(error < 0.00005, "Opening loop mismatch")


def render_motion(scene, ctrl):
    """Render an eight-second matched loop in Blender and encode it locally."""
    from subprocess import run

    scene.cycles.samples = 4
    scene.cycles.max_bounces = 3
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 50
    directory = OUT / "face-motion"
    directory.mkdir(exist_ok=True)
    for original, name in ((True, "original"), (False, "integrated")):
        update_control(ctrl, "Original", original)
        for frame in range(192):
            scene.frame_set(frame)
            angle = 160 + 15 * cos(2 * pi * frame / 192)
            update_control(ctrl, "View angle", angle)
            scene.render.filepath = str(directory / f"{name}-{frame:03d}.png")
            bpy.ops.render.render(write_still=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    for name in ("original", "integrated"):
        cmd += ["-framerate", "24", "-i", str(directory / f"{name}-%03d.png")]
    cmd += [
        "-filter_complex",
        "hstack=inputs=2",
        "-frames:v",
        "192",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-g",
        "24",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Adapted from AnimalAnimator.com https://animalanimator.com/free-3d-animated-t-rex-reference/ under CC BY 4.0 | Original geometry left, integrated lips right. Shared lighting, eye material and jaw motion.",
        str(directory / "comparison.mp4"),
    ]
    run(cmd, check=True)


def render_view(scene, ctrl, frame, angle):
    scene.cycles.samples = 8
    scene.render.resolution_percentage = 70
    for original in (True, False):
        update_control(ctrl, "Original", original)
        name = "reference" if original else "integrated"
        scene.render.filepath = str(OUT / "face-study" / f"{frame}-{angle}-{name}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    build()
    check()
    if "--motion" in sys.argv:
        render_motion(bpy.context.scene, bpy.data.objects[CONTROL])
