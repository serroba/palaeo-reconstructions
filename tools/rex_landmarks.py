"""REX-08. Measure the adult head for a later skull fit. Opens a copy and saves no .blend.

Run in Blender after `--`. With nothing more it writes landmarks.json under
build/tyrannosaurus-rex/rex-08/. Add --views to render the annotated plates,
--publish to place both in the review folder and --verify to compare the new
table with the committed one.
"""

import hashlib
import json
import shutil
import sys
from array import array
from itertools import pairwise
from math import asin, atan2, cos, degrees, pi, radians, sin
from pathlib import Path
from types import SimpleNamespace

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rex_landmark_maths as rm
from blender_rex import META, OUT, REFERENCE, ROOT, SPECIES, require
from lip_motion import opening
from rex_lips import CLOSURE

MASTER = SPECIES / META["source"]
WORK = OUT / "rex-08"
REVIEW = SPECIES / "reviews" / "rex-08"
SKIN = "Tirannosaurus_Rex_v3"
HEAD_MATERIAL = "TRex_Head_v3"
# The face loop comes from lip_motion.opening. face_studio.CHECKS and its
# timeline markers name these three frames: parting, open jaw and rest.
FRAMES = (67, 92, 151)
# The three crowns of each row that the landmark table and the plates name.
NAMED = ("first", "middle", "last")
# A tip counts when it stands this far clear of the dip to the next tip.
PEAK = 0.001
# lips-v1 compared skin that follows the head with skin that follows the jaw.
UPPER_WEIGHT = 0.1
LOWER_WEIGHT = 0.9
RIGID = 0.999
# The head's symmetry is also fitted apart in front of and behind this y.
SPLIT = 0.08
# The width of the snout and chin is taken this far behind their foremost point.
BLUNT = 0.002
# face_studio lets the manual jaw dial run from the study rest to this opening.
DIAL = 24.0
# The three poses of the jaw study in blender_rex.py, by its own names.
HELD = (
    ("rest_reference", "01_Idle", 0, "Jaw study frame 1, Rest reference."),
    ("bite_sample", "04_Attack", 48, "Jaw study frame 2, Bite sample."),
    ("wide_gape", "04_Attack", 34, "Jaw study frame 3, Wide gape."),
)
SIZE = (1400, 1000)
VIEWS = {
    # Name, direction from the head to the camera, picture centre and width.
    "left": ((-1, 0, 0), (0, 0.075, 0.03), 0.36),
    "right": ((1, 0, 0), (0, 0.075, 0.03), 0.36),
    "front": ((0, 1, 0), (0, 0.075, 0.03), 0.26),
}
COLOURS = {
    "rig": (1.0, 0.1, 0.75),
    "mark": (1.0, 0.85, 0.1),
    "upper": (1.0, 0.45, 0.05),
    "lower": (0.1, 0.8, 1.0),
    "line": (1.0, 1.0, 1.0),
    "ink": (0.0, 0.0, 0.0),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tup(vector):
    return tuple(float(c) for c in vector)


def open_copy():
    """Open a copy under build/, so nothing here can write to the master."""
    WORK.mkdir(parents=True, exist_ok=True)
    copy = WORK / "adult-copy.blend"
    digest = sha256(MASTER)
    shutil.copyfile(MASTER, copy)
    require(sha256(copy) == digest, "The copy differs from the master")
    bpy.ops.wm.open_mainfile(filepath=str(copy), use_scripts=False)
    rig = bpy.data.objects["TRex_Rig"]
    require(len(rig.data.bones) == REFERENCE["joints"], "Unexpected rig")
    for name in REFERENCE["clips_seconds"]:
        require(name in bpy.data.actions, f"Missing clip {name}")
    skin = bpy.data.objects[SKIN]
    for obj in (rig, skin):
        flat = [obj.matrix_world[r][c] - (r == c) for r in range(4) for c in range(4)]
        require(max(map(abs, flat)) < 1e-9, f"{obj.name} is not at the file origin")
    return rig, skin, digest


def bones(rig):
    return tuple(rig.data.bones[REFERENCE["roles"][k]] for k in ("head", "jaw"))


def rest_frames(rig):
    """Head frame and jaw frame in the stored pose, as the lip tools define them.

    Both start at the head of the jaw bone. The head frame takes its axes from
    the head bone. The jaw frame is the one that lies on the head frame when
    the jaw is at the study rest.
    """
    head, jaw = bones(rig)
    head_frame = (
        Matrix.Translation(jaw.head_local)
        @ head.matrix_local.to_quaternion().to_matrix().to_4x4()
    )
    jaw_frame = jaw.matrix_local @ Matrix.Rotation(-radians(CLOSURE), 4, "X")
    return head_frame, jaw_frame


def posed_frame(rig):
    """The head frame at the current frame of the animation."""
    head, jaw = (rig.pose.bones[b.name] for b in bones(rig))
    return (
        Matrix.Translation(jaw.head) @ head.matrix.to_quaternion().to_matrix().to_4x4()
    )


def jaw_angle(rig):
    """The lip tools' jaw angle in degrees. It grows as the jaw closes."""
    head, jaw = (rig.pose.bones[b.name] for b in bones(rig))
    return degrees((head.matrix.inverted() @ jaw.matrix).to_euler("XYZ").x)


def base_colour(material):
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    return shader.inputs["Base Color"].links[0].from_node.image


def read_skin(obj, head_frame, jaw_frame):
    """Weld the head material, and gather weights, colours and both sets of coordinates."""
    mesh = obj.data
    groups = {g.name: g.index for g in obj.vertex_groups}

    def weights(name):
        index = groups[name]
        return [
            sum((g.weight for g in v.groups if g.group == index), 0.0)
            for v in mesh.vertices
        ]

    raw = {"jaw": weights("DEF-jaw"), "head": weights("DEF-head")}
    ids, first = rm.weld([tup(v.co) for v in mesh.vertices])
    for v, shared in enumerate(ids):
        require(
            abs(raw["jaw"][v] - raw["jaw"][first[shared]]) < 1e-4,
            "A texture seam separates two differently weighted copies of a vertex",
        )
    slot = mesh.materials.find(HEAD_MATERIAL)
    require(slot >= 0, "Missing head material")
    image = base_colour(mesh.materials[slot])
    width, height = image.size
    pixels = array("f", bytes(16 * width * height))
    image.pixels.foreach_get(pixels)

    def pixel(u, v):
        column = min(width - 1, max(0, int((u % 1.0) * width)))
        row = min(height - 1, max(0, int((v % 1.0) * height)))
        at = 4 * (row * width + column)
        return pixels[at], pixels[at + 1], pixels[at + 2]

    uv = mesh.uv_layers.active.data
    faces = {}
    colour = {}
    body = []
    for poly in mesh.polygons:
        corners = tuple(ids[v] for v in poly.vertices)
        require(len(corners) == 3, "Expected a triangulated skin")
        if poly.material_index != slot:
            body.append(corners)
            continue
        faces[poly.index] = corners
        # Sample the centre and halfway to each corner, clear of the seams.
        points = [Vector(uv[loop].uv) for loop in poly.loop_indices]
        centre = sum(points, Vector((0, 0))) / 3
        samples = [pixel(*centre)] + [pixel(*centre.lerp(p, 0.5)) for p in points]
        colour[poly.index] = tuple(sum(s[k] for s in samples) / 4 for k in range(3))
    count = len(first)
    around = [[] for _ in range(count)]
    for face, corners in faces.items():
        for v in corners:
            around[v].append(face)
    rest = [mesh.vertices[v].co for v in first]
    to_head, to_jaw = head_frame.inverted(), jaw_frame.inverted()
    return SimpleNamespace(
        obj=obj,
        first=first,
        faces=faces,
        body=body,
        colour=colour,
        around=around,
        links=rm.neighbours(faces.values(), count),
        used=[v for v in range(count) if around[v]],
        jaw=[raw["jaw"][v] for v in first],
        head=[raw["head"][v] for v in first],
        in_head=[tup(to_head @ p) for p in rest],
        in_jaw=[tup(to_jaw @ p) for p in rest],
        texture={"image": image.name, "pixels": [width, height]},
        counts={
            "vertices": len(mesh.vertices),
            "welded_vertices": count,
            "triangles": len(mesh.polygons),
            "head_material_triangles": len(faces),
        },
    )


def tree(points, triangles):
    return BVHTree.FromPolygons(points, list(triangles), all_triangles=True)


def fit_mirror(points, surface):
    """Find the plane that best folds a surface onto itself. Start from x = 0."""
    normal, offset = (1.0, 0.0, 0.0), 0.0
    first = None
    for _ in range(80):
        pairs, miss = [], []
        for p in points:
            hit = surface.find_nearest(rm.reflect(p, normal, offset))[0]
            pairs.append((p, tup(hit)))
            miss.append(rm.distance(rm.reflect(p, normal, offset), tup(hit)))
        if first is None:
            first = rm.spread(miss)
        # Ignore the worst matches while fitting. Report all of them afterwards.
        limit = 3 * sorted(miss)[len(miss) // 2]
        kept = [pair for pair, m in zip(pairs, miss, strict=True) if m <= limit]
        new_normal, new_offset = rm.mirror_plane(kept, normal)
        moved = rm.angle_between(normal, new_normal) + abs(offset - new_offset)
        normal, offset = new_normal, new_offset
        if moved < 1e-9:
            break
    miss = [
        rm.distance(q, tup(surface.find_nearest(q)[0]))
        for q in (rm.reflect(p, normal, offset) for p in points)
    ]
    return {
        "normal": normal,
        "offset": offset,
        "yaw_to_right_deg": degrees(atan2(-normal[1], normal[0])),
        "roll_deg": degrees(asin(normal[2])),
        "midline_x_by_y": {
            f"{y:.3f}": (offset - y * normal[1]) / normal[0] for y in (0.0, 0.075, 0.15)
        },
        "vertices": len(points),
        "mismatch_about_frame_x": first,
        "mismatch": rm.spread(miss),
    }


def symmetry(skin):
    """Mirror planes of the skin that moves only with the head, and only with the jaw."""
    planes = {}
    for name, weight, coords, parts in (
        ("head", skin.head, skin.in_head, ("snout", "rear")),
        ("jaw", skin.jaw, skin.in_jaw, ()),
    ):
        rigid = sorted(v for v in skin.used if weight[v] >= RIGID)
        inside = set(rigid)
        surface = tree(coords, [t for t in skin.faces.values() if inside.issuperset(t)])
        planes[name] = fit_mirror([coords[v] for v in rigid], surface)
        planes[name]["frame"] = name
        # Fit the front and the back of the head apart, to see whether they agree.
        for part in parts:
            front = part == "snout"
            chosen = [coords[v] for v in rigid if (coords[v][1] > SPLIT) == front]
            planes[f"{name}_{part}"] = fit_mirror(chosen, surface)
            planes[f"{name}_{part}"]["frame"] = name
            planes[f"{name}_{part}"]["part"] = (
                f"y {'above' if front else 'up to'} {SPLIT}"
            )
    return planes


def find_teeth(skin, planes):
    """Find crowns as ivory peaks. The skin is one surface, so nothing else separates them."""
    teeth = {}
    rejected = []
    stats = {}
    for jaw, coords, member, sign, plane in (
        (
            "upper",
            skin.in_head,
            lambda v: skin.jaw[v] <= UPPER_WEIGHT and skin.head[v] >= 0.5,
            1,
            planes["head"],
        ),
        (
            "lower",
            skin.in_jaw,
            lambda v: skin.jaw[v] >= LOWER_WEIGHT,
            -1,
            planes["jaw"],
        ),
    ):
        members = {v for v in skin.used if member(v)}
        region = {f for f, t in skin.faces.items() if members.issuperset(t)}
        height = {v: sign * coords[v][2] for v in members}

        def ivory(face, region=region):
            return face in region and rm.is_tooth_colour(skin.colour[face])

        # Grow the ivory patch under each tip. Touching crowns share one patch.
        patches = []
        claimed = {}
        for v, prominence in rm.peaks(skin.links, height, members):
            if prominence < PEAK:
                continue
            near = [skin.colour[f] for f in skin.around[v]]
            shade = tuple(sum(c[k] for c in near) / len(near) for k in range(3))
            start = [f for f in skin.around[v] if ivory(f)]
            tip = (v, prominence, shade, len(start), len(near))
            if not start:
                rejected.append((jaw, tip, "No ivory at the tip."))
            elif start[0] in claimed:
                patches[claimed[start[0]]][1].append(tip)
            else:
                patch = rm.grow(start, skin.faces, skin.around, ivory)
                corners = {c for f in patch for c in skin.faces[f]}
                ring = {f for c in corners for f in skin.around[c]} - patch
                gum = sum(rm.is_gum_colour(skin.colour[f]) for f in ring)
                if 2 * gum < len(ring):
                    rejected.append(
                        (jaw, tip, "Its ivory patch is ringed by skin, not gum.")
                    )
                    continue
                for f in patch:
                    claimed[f] = len(patches)
                patches.append((patch, [tip]))
        stats[jaw] = {"region_vertices": len(members), "crown_triangles": len(claimed)}
        for patch, tips in patches:
            # Give each face of a shared patch to its nearest tip.
            places = [coords[t[0]] for t in tips]
            owner = {
                f: rm.nearest(rm.mean(coords[c] for c in skin.faces[f]), places)
                for f in patch
            }
            for index, (v, prominence, shade, bright, around) in enumerate(tips):
                crown = [f for f in sorted(patch) if owner[f] == index]
                corners = {c for f in crown for c in skin.faces[f]} | {v}
                # The gum line: crown vertices that also touch a face that is not ivory.
                edge = sorted(
                    c for c in corners if any(not ivory(f) for f in skin.around[c])
                )
                require(edge, "A crown has no gum line")
                base = rm.mean(coords[c] for c in edge)
                place = coords[v]
                require(rm.zone(place[1]), "A crown lies behind the rear station")
                side = rm.dot(plane["normal"], place) - plane["offset"]
                teeth[v] = {
                    "jaw": jaw,
                    "side": "right" if side > 0 else "left",
                    "station": rm.zone(place[1]),
                    "tip": place,
                    "gum_line": base,
                    "crown_height": rm.distance(place, base),
                    "edge": edge,
                    "from_midline": side,
                    "prominence": prominence,
                    "tip_colour": shade,
                    "ivory_faces_at_tip": [bright, around],
                    "crown_triangles": len(crown),
                    "crowns_sharing_its_ivory_patch": len(tips),
                    "least_jaw_weight": min(skin.jaw[c] for c in corners),
                    "most_jaw_weight": max(skin.jaw[c] for c in corners),
                    "vertex": skin.first[v],
                }
    rows = {}
    for jaw in ("upper", "lower"):
        for side in ("right", "left"):
            row = {
                v: t["tip"]
                for v, t in teeth.items()
                if (t["jaw"], t["side"]) == (jaw, side)
            }
            summary = rm.row_summary(row)
            label = jaw[0].upper() + side[0].upper()
            names = {v: f"{label}{n}" for n, v in enumerate(summary["order"], 1)}
            for v, name in names.items():
                teeth[v]["name"] = name
                teeth[v]["rank"] = len(rows), summary["order"].index(v)
            for key in ("order", "first", "middle", "last"):
                value = summary[key]
                summary[key] = (
                    [names[v] for v in value] if key == "order" else names[value]
                )
            bases = [teeth[v]["gum_line"] for v in names]
            summary["length_along_gum_line"] = rm.chain_length(bases)
            rows[f"{jaw}_{side}"] = summary
    # Tooth-shaped peaks inside the rows that are not painted as teeth.
    spans = {}
    for t in teeth.values():
        low, high = spans.setdefault(t["jaw"], ([9.0] * 3, [-9.0] * 3))
        for k in range(3):
            low[k] = min(low[k], t["tip"][k])
            high[k] = max(high[k], t["tip"][k])
    excluded = [
        {
            "jaw": jaw,
            "frame": "head" if jaw == "upper" else "jaw",
            "position": (skin.in_head if jaw == "upper" else skin.in_jaw)[tip[0]],
            "prominence": tip[1],
            "colour": tip[2],
            "ivory_faces_at_tip": [tip[3], tip[4]],
            "why": why,
            "vertex": skin.first[tip[0]],
        }
        for jaw, tip, why in rejected
        if all(
            spans[jaw][0][k] - 0.005
            <= (skin.in_head if jaw == "upper" else skin.in_jaw)[tip[0]][k]
            <= spans[jaw][1][k] + 0.005
            for k in range(3)
        )
    ]
    return teeth, rows, excluded, stats


def mirror_partners(teeth, planes):
    """Pair each tooth with the nearest mirrored tooth of the opposite row."""
    for t in teeth.values():
        plane = planes["head" if t["jaw"] == "upper" else "jaw"]
        image = rm.reflect(t["tip"], plane["normal"], plane["offset"])
        others = [
            o for o in teeth.values() if o["jaw"] == t["jaw"] and o["side"] != t["side"]
        ]
        if not others:
            continue
        best = min(others, key=lambda o: rm.distance(image, o["tip"]))
        t["mirror_partner"] = best["name"]
        t["mirror_distance"] = rm.distance(image, best["tip"])


def eyeballs(rig, head_frame):
    """Centre and radius of each eyeball mesh in the stored pose."""
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    to_head = head_frame.inverted()
    found = {}
    for side, name in (("left", "Eye.L"), ("right", "Eye.R")):
        obj = bpy.data.objects[name]
        points = [tup(to_head @ (obj.matrix_world @ v.co)) for v in obj.data.vertices]
        low = [min(p[k] for p in points) for k in range(3)]
        high = [max(p[k] for p in points) for k in range(3)]
        centre = tuple((a + b) / 2 for a, b in zip(low, high, strict=True))
        reach = [rm.distance(p, centre) for p in points]
        bone = rig.data.bones[obj.parent_bone]
        found[side] = {
            "centre": centre,
            "radius": sum(reach) / len(reach),
            "radius_range": [min(reach), max(reach)],
            "eye_bone": bone.name,
            "eye_bone_head": tup(to_head @ bone.head_local),
            "mesh": name,
        }
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return found


def static_landmarks(rig, skin, teeth, planes, head_frame, jaw_frame):
    """Landmarks that do not depend on the animation frame."""
    head, jaw = bones(rig)
    to_head = head_frame.inverted()
    rigid_head = [v for v in skin.used if skin.head[v] >= RIGID]
    rigid_jaw = [v for v in skin.used if skin.jaw[v] >= RIGID]
    ivory = {
        c
        for f, t in skin.faces.items()
        if rm.is_tooth_colour(skin.colour[f])
        for c in t
    }
    found = {}
    for name, rigid, coords in (
        ("snout", rigid_head, skin.in_head),
        ("chin", rigid_jaw, skin.in_jaw),
    ):
        skin_only = [v for v in rigid if v not in ivory]
        front = max(skin_only, key=lambda v: (coords[v][1], v))
        # How wide the skin is just behind that point. A blunt front has no one tip.
        near = [
            coords[v][0] for v in skin_only if coords[v][1] > coords[front][1] - BLUNT
        ]
        found[name] = coords[front]
        found[name + "_width_behind"] = max(near) - min(near)
    axis = tup((to_head @ jaw.matrix_local).to_3x3().col[0])
    # Where the hinge line leaves the skin on each side, in the stored pose.
    everything = tree(skin.in_head, list(skin.faces.values()) + skin.body)
    exits = {}
    for side, sign in (("right", 1), ("left", -1)):
        start = Vector(axis) * (0.5 * sign)
        hit, _, index, _ = everything.ray_cast(start, -Vector(axis) * sign)
        require(hit is not None, "The hinge line misses the skin")
        triangles = list(skin.faces.values()) + skin.body
        corners = triangles[index]
        exits[side] = {
            "point": tup(hit),
            "from_pivot": rm.length(tup(hit)),
            "jaw_weight_here": sum(skin.jaw[c] for c in corners) / 3,
            "head_weight_here": sum(skin.head[c] for c in corners) / 3,
        }
    low = [min(skin.in_head[v][k] for v in rigid_head) for k in range(3)]
    high = [max(skin.in_head[v][k] for v in rigid_head) for k in range(3)]
    return {
        **found,
        "snout_from_midline": rm.dot(planes["head"]["normal"], found["snout"])
        - planes["head"]["offset"],
        "chin_from_midline": rm.dot(planes["jaw"]["normal"], found["chin"])
        - planes["jaw"]["offset"],
        "neck_joint": tup(to_head @ head.head_local),
        "axis": axis,
        "exits": exits,
        "eyes": eyeballs(rig, head_frame),
        "head_box": [low, high],
    }


def clip_ranges(rig, scene):
    """Jaw angle through every source clip, and whether the hinge ever moves or tilts."""
    head, jaw = (rig.pose.bones[b.name] for b in bones(rig))
    require(jaw.rotation_mode == "QUATERNION", "Expected quaternion rotations")
    place = None
    drift = tilt = 0.0
    clips = {}
    for name in sorted(REFERENCE["clips_seconds"]):
        action = bpy.data.actions[name]
        rig.animation_data.action = action
        angles = []
        # 03_Run ends between two frames. Stop at the last whole frame inside it.
        last = int(action.frame_range[1])
        for frame in range(last + 1):
            scene.frame_set(frame)
            angles.append(jaw_angle(rig))
            here = head.matrix.inverted() @ jaw.head
            place = place or here.copy()
            drift = max(drift, (here - place).length)
            tilt = max(tilt, rm.off_axis(tup(jaw.rotation_quaternion)))
            for bone in (head, jaw):
                require(
                    max(abs(s - 1) for s in bone.matrix.to_scale()) < 1e-4,
                    "A head bone is scaled",
                )
        most_open = min(range(len(angles)), key=lambda f: (angles[f], f))
        most_closed = max(range(len(angles)), key=lambda f: (angles[f], -f))
        clips[name] = {
            "frames": [0, last],
            "most_open": {"frame": most_open, "angle_deg": angles[most_open]},
            "most_closed": {"frame": most_closed, "angle_deg": angles[most_closed]},
            "samples": angles,
        }
    return clips, drift, tilt


def surfaces(skin, coords):
    """The two surfaces lips-v1 compared, as search trees in the given coordinates."""
    top = [t for t in skin.faces.values() if max(skin.jaw[c] for c in t) < UPPER_WEIGHT]
    bottom = [
        t for t in skin.faces.values() if min(skin.jaw[c] for c in t) > LOWER_WEIGHT
    ]
    return top, bottom, tree(coords, top), tree(coords, bottom)


def crossings(skin, coords):
    """Count crossing triangle pairs by station, exactly as the lips-v1 table did."""
    limit = rm.ZONES[0][1]
    top = [
        t
        for t in skin.faces.values()
        if max(skin.jaw[c] for c in t) < UPPER_WEIGHT
        and min(coords[c][1] for c in t) > limit
    ]
    bottom = [
        t
        for t in skin.faces.values()
        if min(skin.jaw[c] for c in t) > LOWER_WEIGHT
        and min(coords[c][1] for c in t) > limit
    ]
    counts = {name: 0 for name, _ in rm.ZONES}
    for i, _ in tree(coords, top).overlap(tree(coords, bottom)):
        counts[rm.zone(sum(coords[c][1] for c in top[i]) / 3)] += 1
    return counts


def posed_points(rig, skin):
    """Every welded vertex at the current frame, in the head frame of that frame."""
    deps = bpy.context.evaluated_depsgraph_get()
    vertices = skin.obj.evaluated_get(deps).data.vertices
    to_head = posed_frame(rig).inverted()
    return [tup(to_head @ vertices[v].co) for v in skin.first]


def clearances(skin, teeth, planes, coords, angle):
    """Tip positions, gaps and overlaps of the tooth rows in one pose."""
    _, _, upper_skin, lower_skin = surfaces(skin, coords)
    opening_deg = CLOSURE - angle
    tips = {}
    worst = (0.0, "")
    for v, t in sorted(teeth.items(), key=lambda item: item[1]["rank"]):
        here = coords[v]
        base = rm.mean(coords[c] for c in t["edge"])
        facing = upper_skin if t["jaw"] == "lower" else lower_skin
        reach = Vector(here) - Vector(base)
        other = [coords[o] for o, u in teeth.items() if u["jaw"] != t["jaw"]]
        entry = {
            "tip": here,
            "gum_line": base,
            "to_opposing_skin": facing.find_nearest(here)[3],
            # A crown passes through when the line from its gum to its tip is cut.
            "passes_through_opposing_skin": facing.ray_cast(base, reach, reach.length)[
                0
            ]
            is not None,
            "to_nearest_opposing_tip": min(rm.distance(here, o) for o in other),
        }
        if t["jaw"] == "lower":
            # A rigid hinge would put the tip here. The difference is skin blending.
            hinge = rm.rotate_x(t["tip"], -opening_deg)
            entry["off_rigid_hinge"] = rm.distance(here, hinge)
            worst = max(worst, (entry["off_rigid_hinge"], t["name"]))
        tips[t["name"]] = entry
    midline = planes["head"]

    def out(entries):
        reach = [
            abs(rm.dot(midline["normal"], e["tip"]) - midline["offset"])
            for e in entries
        ]
        return sum(reach) / len(reach)

    stations = {}
    for name, _ in rm.ZONES:
        for side in ("right", "left"):
            found = {"upper": [], "lower": []}
            for t in teeth.values():
                if (t["station"], t["side"]) == (name, side):
                    found[t["jaw"]].append(tips[t["name"]])
            both = found["upper"] + found["lower"]
            record = {}
            if found["upper"] and found["lower"]:
                record["tip_gap_vertical"] = min(
                    e["tip"][2] for e in found["upper"]
                ) - max(e["tip"][2] for e in found["lower"])
                record["lower_row_inside_upper_by"] = out(found["upper"]) - out(
                    found["lower"]
                )
            if both:
                record["least_tip_to_opposing_skin"] = min(
                    e["to_opposing_skin"] for e in both
                )
                record["crowns_through_opposing_skin"] = sum(
                    e["passes_through_opposing_skin"] for e in both
                )
            stations[f"{name}_{side}"] = record
    return {
        "jaw_angle_deg": angle,
        "opening_from_study_rest_deg": opening_deg,
        "crossing_triangle_pairs": crossings(skin, coords),
        "crowns_through_opposing_skin": [
            name for name, e in tips.items() if e["passes_through_opposing_skin"]
        ],
        "closest_crown_to_opposing_skin": min(
            (e["to_opposing_skin"], name) for name, e in tips.items()
        )[1],
        "stations": stations,
        "tips": tips,
        "largest_departure_from_rigid_hinge": {"distance": worst[0], "crown": worst[1]},
    }


def loop_frames(rig, scene, skin, teeth, planes, landmarks, head_frame):
    """Measure the three review frames of the face loop."""
    samples = opening(rig)
    most_open = min(range(len(samples)), key=lambda f: (samples[f], f))
    record = {
        "source": "lip_motion.opening on 01_Idle, as face_studio builds it",
        "frames_in_loop": [scene.frame_start, scene.frame_end],
        "most_open": {"frame": most_open, "angle_deg": degrees(samples[most_open])},
        "most_closed_angle_deg": degrees(max(samples)),
        "frames": {},
    }
    for frame in (0, *FRAMES):
        scene.frame_set(frame)
        angle = jaw_angle(rig)
        require(abs(angle - degrees(samples[frame])) < 1e-3, "Jaw curve changed")
        coords = posed_points(rig, skin)
        entry = clearances(skin, teeth, planes, coords, angle)
        entry["chin"] = rm.rotate_x(landmarks["chin"], angle - CLOSURE)
        here = posed_frame(rig)
        entry["head_frame_in_file_axes"] = [tup(row) for row in here]
        entry["eyes"] = {}
        for side, eye in landmarks["eyes"].items():
            obj = bpy.data.objects[eye["mesh"]]
            points = [
                here.inverted() @ (obj.matrix_world @ v.co) for v in obj.data.vertices
            ]
            low = [min(p[k] for p in points) for k in range(3)]
            high = [max(p[k] for p in points) for k in range(3)]
            entry["eyes"][side] = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
        record["frames"][str(frame)] = entry
    require(
        abs(record["frames"]["151"]["jaw_angle_deg"] - CLOSURE) < 1e-3,
        "Frame 151 is no longer the study rest",
    )
    return record


def held_poses(rig, scene, skin, teeth, planes):
    """Hold the animal at idle frame 0 and turn only the jaw, as the three-pose study does."""
    jaw = rig.pose.bones[bones(rig)[1].name]
    basis = (
        (jaw.bone.parent.matrix_local.inverted() @ jaw.bone.matrix_local)
        .to_euler("XYZ")
        .x
    )
    turns = {}
    for label, clip, frame, used in HELD:
        rig.animation_data.action = bpy.data.actions[clip]
        scene.frame_set(frame)
        turns[label] = jaw_angle(rig), used
    rig.animation_data.action = bpy.data.actions["01_Idle"]
    scene.frame_set(0)
    still = {bone.name: bone.matrix_basis.copy() for bone in rig.pose.bones}
    rig.animation_data_clear()
    for bone in rig.pose.bones:
        bone.matrix_basis = still[bone.name]

    def hold(angle):
        jaw.rotation_quaternion = Quaternion((1, 0, 0), radians(angle) - basis)
        bpy.context.view_layer.update()
        require(abs(jaw_angle(rig) - angle) < 1e-3, "The jaw did not take the angle")
        return posed_points(rig, skin)

    turns["proposed_rest"] = CLOSURE, "Lip study, Proposed rest. Face loop frame 151."
    turns["parted"] = 0.0, "Lip study, Parted."
    turns["dial_fully_open"] = (
        CLOSURE - DIAL,
        "The face studio's jaw dial at its limit.",
    )
    poses = {}
    for label, (angle, used) in turns.items():
        entry = clearances(skin, teeth, planes, hold(angle), angle)
        del entry["tips"]
        poses[label] = {"used_by": used, **entry}
    # Close the jaw in tenths of a degree until the two skins first cross.
    first = {}
    tenths = 0
    while tenths <= 160 and len(first) < len(rm.ZONES):
        counts = crossings(skin, hold(tenths / 10))
        for name, count in counts.items():
            if count and name not in first:
                first[name] = tenths / 10
        tenths += 1
    return {
        "body": "Held at 01_Idle frame 0. Only the jaw turns.",
        "poses": poses,
        "first_crossing_while_closing": {
            "step_deg": 0.1,
            "searched_deg": [0.0, 16.0],
            "angle_deg_by_station": {name: first.get(name) for name, _ in rm.ZONES},
        },
    }


def build(rig, skin, digest):
    """Assemble the whole record."""
    scene = bpy.context.scene
    head, jaw = bones(rig)
    head_frame, jaw_frame = rest_frames(rig)
    forward = tup(head_frame.col[1])
    planes = symmetry(skin)
    teeth, rows, excluded, stats = find_teeth(skin, planes)
    mirror_partners(teeth, planes)
    marks = static_landmarks(rig, skin, teeth, planes, head_frame, jaw_frame)
    clips, drift, tilt = clip_ranges(rig, scene)
    loop = loop_frames(rig, scene, skin, teeth, planes, marks, head_frame)
    held = held_poses(rig, scene, skin, teeth, planes)
    basis = degrees((head.matrix_local.inverted() @ jaw.matrix_local).to_euler("XYZ").x)
    blend = [v for v in skin.used if 0 < skin.jaw[v] < RIGID]
    eyes = marks["eyes"]
    mirrored_eye = rm.reflect(
        eyes["left"]["centre"], planes["head"]["normal"], planes["head"]["offset"]
    )
    by_name = {t["name"]: t for t in teeth.values()}

    def mark(found, proxy_for, how, **places):
        return {"found": found, "proxy_for": proxy_for, "how": how, **places}

    landmarks = {
        "jaw_pivot": mark(
            "rig",
            "The pair of jaw joints. The rig has one point on the midline, not two joints.",
            "Head of DEF-jaw. It is the origin of both frames.",
            head=(0.0, 0.0, 0.0),
            file_stored_pose=tup(jaw.head_local),
        ),
        "hinge_exit_right": mark(
            "rig and mesh",
            "Where a right jaw joint would sit if the rig's hinge line were kept.",
            "First skin crossed by the hinge line, coming from outside.",
            head=marks["exits"]["right"]["point"],
        ),
        "hinge_exit_left": mark(
            "rig and mesh",
            "Where a left jaw joint would sit if the rig's hinge line were kept.",
            "First skin crossed by the hinge line, coming from outside.",
            head=marks["exits"]["left"]["point"],
        ),
        "head_neck_joint": mark(
            "rig",
            "The back of the skull where it meets the neck.",
            "Head of DEF-head, where it turns on DEF-neck.04.",
            head=marks["neck_joint"],
        ),
        "snout_tip": mark(
            "mesh",
            "The front of the upper jaw bone. This is skin.",
            "Foremost vertex of the skin that moves only with the head, teeth excluded. The snout is blunt, so only its fore and aft position is meaningful.",
            head=marks["snout"],
        ),
        "lower_jaw_front": mark(
            "mesh",
            "The front of the joint between the two halves of the lower jaw. This is skin.",
            "Foremost vertex of the skin that moves only with the jaw, teeth excluded. The chin is blunt, so only its fore and aft position is meaningful.",
            jaw=marks["chin"],
        ),
        "eye_left": mark(
            "mesh",
            "The left eye socket. Its rim is not modelled.",
            "Centre of the bounding box of the eyeball mesh Eye.L.",
            head=eyes["left"]["centre"],
            radius=eyes["left"]["radius"],
        ),
        "eye_right": mark(
            "mesh",
            "The right eye socket. Its rim is not modelled.",
            "Centre of the bounding box of the eyeball mesh Eye.R.",
            head=eyes["right"]["centre"],
            radius=eyes["right"]["radius"],
        ),
    }
    for key, row in rows.items():
        for place in NAMED:
            tooth = by_name[row[place]]
            frame = "head" if tooth["jaw"] == "upper" else "jaw"
            landmarks[f"{key}_{place}_tooth"] = mark(
                "mesh and texture",
                "A tooth position in the jaw bone. Only the painted crown is modelled.",
                f"Tip of crown {tooth['name']}, the {place} of {row['count']} from the front.",
                **{frame: tooth["tip"]},
            )
    unknown = [
        {
            "landmark": "Jaw joints, left and right",
            "reason": "No bone is modelled. The rig turns the jaw about one line through a point on the midline.",
        },
        {
            "landmark": "Back of the skull",
            "reason": "The skin runs unbroken into the neck. Only the rig's head and neck joint and the rear edge of head-only skin can be given.",
        },
        {
            "landmark": "Rims of the eye sockets",
            "reason": "The skin shows eyelids around an eyeball. No bony rim can be told from them.",
        },
        {
            "landmark": "Joint between the two halves of the lower jaw",
            "reason": "The chin is one continuous skin. Only its foremost point is given.",
        },
        {
            "landmark": "Tooth sockets and the bone edge that holds them",
            "reason": "Crowns rise from painted gum. Where gum ends and bone begins is not modelled.",
        },
        {
            "landmark": "Tooth positions hidden by gum or missing crowns",
            "reason": "Only crowns that stand clear and are painted ivory can be counted.",
        },
        {
            "landmark": "Corner of the mouth",
            "reason": "The cheek is a band of blended weights with no marked corner. It was not measured.",
        },
        {
            "landmark": "Scale",
            "reason": "File units only. The animal is about one unit long. No cited measurement has calibrated it.",
        },
    ]
    return {
        "issue": "REX-08",
        "status": "Measured on a licensed artistic model. No bone. Specialist review pending.",
        "units": "File units of adult.blend. Angles in degrees. Not calibrated to a real length.",
        "source": {
            "file": MASTER.relative_to(ROOT).as_posix(),
            "sha256": digest,
            "opened": "A copy under build/. The script saves no .blend.",
            "blender": bpy.app.version_string,
            "skin_mesh": SKIN,
            "rig": rig.name,
            "tools": ["tools/rex_landmarks.py", "tools/rex_landmark_maths.py"],
        },
        "axes": {
            "file": "+Z up. The body faces -Y. The animal's left is +X.",
            "head": "Origin at the jaw pivot. +x to the animal's right, +y forward along DEF-head, +z up. It moves with the head.",
            "jaw": "The same axes fixed to DEF-jaw. It lies on the head frame when the jaw is at the study rest.",
            "head_frame_in_file_axes_stored_pose": [tup(row) for row in head_frame],
            "stored_pose_head_turn_to_right_deg": degrees(
                atan2(-forward[0], -forward[1])
            ),
            "stored_pose_head_pitch_up_deg": degrees(asin(forward[2])),
        },
        "found_vocabulary": {
            "rig": "Read from the armature.",
            "mesh": "Measured on the skin or eyeball mesh.",
            "mesh and texture": "Measured on the skin, using the artist's base colour to tell tooth from gum.",
            "rig and mesh": "A rig line or pose applied to the skin.",
            "proxy_for": "What a visible point stands in for. It is not that structure.",
        },
        "jaw": {
            "found": "rig",
            "bones": {
                "moves_the_lower_jaw": jaw.name,
                "parent": jaw.parent.name,
                "children": sorted(b.name for b in jaw.children_recursive),
                "children_note": "The tongue bones deform TRex_Tongue only. No skin vertex is weighted to them.",
            },
            "pivot": {
                "head": (0.0, 0.0, 0.0),
                "file_stored_pose": tup(jaw.head_local),
                "in_head_bone_axes": tup(head.matrix_local.inverted() @ jaw.head_local),
                "largest_drift_in_any_clip": drift,
            },
            "axis": {
                "head": marks["axis"],
                "file_stored_pose": tup(jaw.matrix_local.to_3x3().col[0]),
                "sense": "A positive turn about this axis lifts the front of the jaw. Angles grow as the jaw closes.",
                "largest_turn_off_this_axis_in_any_clip_deg": tilt,
                "angle_to_head_mirror_normal_deg": rm.angle_between(
                    marks["axis"], planes["head"]["normal"]
                ),
                "exits": marks["exits"],
                "width_between_exits": rm.distance(
                    marks["exits"]["right"]["point"], marks["exits"]["left"]["point"]
                ),
            },
            "angle_convention": "X rotation of DEF-jaw relative to DEF-head, as the lip tools measure it. Opening is the study rest minus this angle.",
            "study_rest_deg": CLOSURE,
            "stored_pose_deg": basis,
            "skin_weights": {
                "welded_vertices_fully_on_jaw": sum(
                    skin.jaw[v] >= RIGID for v in skin.used
                ),
                "welded_vertices_shared_with_other_bones": len(blend),
                "note": "Shared vertices lie between the two jaws at the cheek and throat. They stretch as the jaw turns.",
            },
            "source_clips": clips,
            "face_loop": {k: v for k, v in loop.items() if k != "frames"},
            "manual_dial": {
                "opening_deg": [0.0, DIAL],
                "angle_deg": [CLOSURE, CLOSURE - DIAL],
            },
            "held_poses": held,
        },
        "landmarks": landmarks,
        "unknown": unknown,
        "head_extent": {
            "found": "mesh",
            "how": "Bounding box of skin that moves only with the head, in the head frame.",
            "low": marks["head_box"][0],
            "high": marks["head_box"][1],
            "rear_edge_proxy_for": "Nothing anatomical. It is where the artist's head weights begin to share with the neck.",
        },
        "spans": {
            "found": "Straight distances between the landmarks above, for choosing a scale.",
            "snout_tip_to_head_neck_joint": {
                "length": rm.distance(marks["snout"], marks["neck_joint"]),
                "proxy_for": "Skull length from the front of the upper jaw to the joint with the neck.",
            },
            "snout_tip_to_jaw_pivot": {
                "length": rm.length(marks["snout"]),
                "proxy_for": "Front of the upper jaw to the jaw joints.",
            },
            "lower_jaw_front_to_jaw_pivot": {
                "length": rm.length(marks["chin"]),
                "proxy_for": "Lower jaw length from its front to its joint.",
            },
            "hinge_exit_to_hinge_exit": {
                "length": rm.distance(
                    marks["exits"]["right"]["point"], marks["exits"]["left"]["point"]
                ),
                "proxy_for": "Width across the jaw joints, with the cheeks included.",
            },
            "eye_to_eye": {
                "length": rm.distance(eyes["left"]["centre"], eyes["right"]["centre"]),
                "proxy_for": "Distance between the centres of the eye sockets.",
            },
        },
        "teeth": {
            "found": "mesh and texture",
            "how": (
                "The skin is one welded surface with no separate tooth objects. A crown is a tip that "
                f"stands at least {PEAK} clear of the dip to its neighbour and is ivory in "
                f"{skin.texture['image']}. Upper tips are low points of skin with jaw weight up to "
                f"{UPPER_WEIGHT}. Lower tips are high points of skin with jaw weight from {LOWER_WEIGHT}."
            ),
            "colour_rule": {
                "brightest_channel_at_least": rm.TOOTH_VALUE,
                "green_over_red_at_least": rm.TOOTH_GREEN_TO_RED,
            },
            "texture": skin.texture,
            "counted": stats,
            "rows": rows,
            "stations": {
                "found": "The fore and aft bands of the lips-v1 contact table.",
                "starts_at_y": dict(rm.ZONES),
                "membership": "By where a crown sits in its own frame, so it holds in every pose.",
                # Negative when the first lower crown is inside the front station.
                "first_lower_crown_behind_front_station_by": {
                    side: dict(rm.ZONES)["front"]
                    - by_name[rows[f"lower_{side}"]["first"]]["tip"][1]
                    for side in ("right", "left")
                },
                "crowns": {
                    f"{name}_{side}": [
                        t["name"]
                        for row in (f"upper_{side}", f"lower_{side}")
                        for t in (by_name[n] for n in rows[row]["order"])
                        if t["station"] == name
                    ]
                    for name, _ in rm.ZONES
                    for side in ("right", "left")
                },
            },
            "crowns": {
                name: {
                    k: v
                    for k, v in by_name[name].items()
                    if k not in ("name", "edge", "rank")
                }
                for row in rows.values()
                for name in row["order"]
            },
            "frame_note": "Upper crowns are in the head frame. Lower crowns are in the jaw frame, which is where they sit at the study rest.",
            "peaks_not_counted": excluded,
        },
        "frames": loop["frames"],
        "symmetry": {
            "found": "mesh",
            "how": "Mirror each vertex across a plane and measure to the nearest skin. Move the plane until the fit stops improving.",
            "planes": planes,
            "jaw_plane_to_head_plane_deg": rm.angle_between(
                planes["jaw"]["normal"], planes["head"]["normal"]
            ),
            "eyes": {
                "left_mirrored_to_right_distance": rm.distance(
                    mirrored_eye, eyes["right"]["centre"]
                ),
                "left_mirrored": mirrored_eye,
                "left_mirrored_about_frame_x_to_right_distance": rm.distance(
                    rm.reflect(eyes["left"]["centre"], (1.0, 0.0, 0.0), 0.0),
                    eyes["right"]["centre"],
                ),
                "apart": rm.distance(eyes["left"]["centre"], eyes["right"]["centre"]),
                "eye_bones": {s: e["eye_bone_head"] for s, e in eyes.items()},
                "radius_range": {s: e["radius_range"] for s, e in eyes.items()},
            },
            "snout_tip_from_midline": marks["snout_from_midline"],
            "lower_jaw_front_from_midline": marks["chin_from_midline"],
            "blunt_fronts": {
                "how": f"Width of the skin within {BLUNT} behind its foremost point.",
                "snout": marks["snout_width_behind"],
                "lower_jaw": marks["chin_width_behind"],
            },
            "hinge_exits_from_midline": {
                side: rm.dot(planes["head"]["normal"], e["point"])
                - planes["head"]["offset"]
                for side, e in marks["exits"].items()
            },
            "tooth_counts": {key: row["count"] for key, row in rows.items()},
        },
        "skin": skin.counts,
        "views": views_record(),
    }


def view_axes(name):
    """Camera axes of a view in the head frame: right, up and toward the camera."""
    toward, centre, width = VIEWS[name]
    toward = Vector(toward).normalized()
    right = Vector((0, 0, 1)).cross(toward).normalized()
    up = toward.cross(right)
    return right, up, toward, Vector(centre), width


def views_record():
    found = {}
    for name in VIEWS:
        right, up, toward, centre, width = view_axes(name)
        found[name] = {
            "camera": "Orthographic, fixed to the head frame.",
            "centre": tup(centre),
            "right": tup(right),
            "up": tup(up),
            "toward_camera": tup(toward),
            "width": width,
            "pixels": list(SIZE),
            "pixels_per_file_unit": SIZE[0] / width,
            "pivot_pixel": rm.project(
                (0, 0, 0), tup(centre), tup(right), tup(up), width, SIZE
            ),
            "files": [f"views/{frame}-{name}.webp" for frame in FRAMES],
        }
    return found


class Plate:
    """Flat marks on a sheet just in front of the camera, so skin never hides them."""

    def __init__(self, scene, frame, name):
        right, up, toward, centre, width = view_axes(name)
        self.scene, self.frame, self.width = scene, frame, width
        self.to_view = Matrix((right, up, toward))
        self.centre = centre
        self.sheet = (
            frame @ Matrix.Translation(centre) @ self.to_view.transposed().to_4x4()
        )
        self.shapes = {}
        self.made = []

    def at(self, point):
        """Sheet position of a point given in the head frame."""
        local = self.to_view @ (Vector(point) - self.centre)
        return local.x, local.y

    def disc(self, colour, point, radius, inner=0.0, steps=28):
        x, y = self.at(point)
        ring = [
            (cos(2 * pi * k / steps), sin(2 * pi * k / steps)) for k in range(steps)
        ]
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1], strict=True):
            self.shapes.setdefault(colour, []).append(
                [
                    (x + ax * inner, y + ay * inner),
                    (x + ax * radius, y + ay * radius),
                    (x + bx * radius, y + by * radius),
                    (x + bx * inner, y + by * inner),
                ]
            )

    def line(self, colour, start, end, thickness, dash=0.0):
        (ax, ay), (bx, by) = self.at(start), self.at(end)
        span = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        if span < 1e-9:
            return
        ux, uy = (bx - ax) / span, (by - ay) / span
        nx, ny = -uy * thickness / 2, ux * thickness / 2
        pieces = [(0.0, span)]
        if dash:
            pieces = [
                (d, min(span, d + dash))
                for d in (2 * dash * k for k in range(int(span / (2 * dash)) + 1))
            ]
        for a, b in pieces:
            self.shapes.setdefault(colour, []).append(
                [
                    (ax + ux * a + nx, ay + uy * a + ny),
                    (ax + ux * b + nx, ay + uy * b + ny),
                    (ax + ux * b - nx, ay + uy * b - ny),
                    (ax + ux * a - nx, ay + uy * a - ny),
                ]
            )

    def cross(self, colour, point, reach, thickness):
        x, y = self.at(point)
        for dx, dy in ((reach, 0), (0, reach)):
            self.shapes.setdefault(colour, []).append(
                [
                    (
                        x - dx - dy * thickness / reach / 2,
                        y - dy - dx * thickness / reach / 2,
                    ),
                    (
                        x + dx - dy * thickness / reach / 2,
                        y + dy - dx * thickness / reach / 2,
                    ),
                    (
                        x + dx + dy * thickness / reach / 2,
                        y + dy + dx * thickness / reach / 2,
                    ),
                    (
                        x - dx + dy * thickness / reach / 2,
                        y - dy + dx * thickness / reach / 2,
                    ),
                ]
            )

    def text(self, colour, where, words, sheet=False, align="LEFT", lift=0.0):
        """Write beside a point. `lift` moves the words up by that many lines."""
        size = self.width * 0.0155
        x, y = where if sheet else self.at(where)
        y += (lift - 0.35) * size
        for tint, depth, outline in (("ink", 0.0, size * 0.13), (colour, 0.0002, 0.0)):
            curve = bpy.data.curves.new("REX-08 label", "FONT")
            curve.body = words
            curve.size = size
            curve.align_x = align
            curve.offset = outline
            obj = bpy.data.objects.new("REX-08 label", curve)
            obj.matrix_world = self.sheet @ Matrix.Translation((x, y, 0.5 + depth))
            self.finish(obj, tint)

    def finish(self, obj, colour):
        obj.data.materials.append(emission(colour))
        self.scene.collection.objects.link(obj)
        for ray in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(obj, "visible_" + ray, False)
        self.made.append(obj)

    def commit(self):
        for colour, quads in self.shapes.items():
            mesh = bpy.data.meshes.new("REX-08 marks")
            points = [(x, y, 0.5) for quad in quads for x, y in quad]
            mesh.from_pydata(
                points, [], [tuple(range(4 * k, 4 * k + 4)) for k in range(len(quads))]
            )
            obj = bpy.data.objects.new("REX-08 marks", mesh)
            obj.matrix_world = self.sheet
            self.finish(obj, colour)

    def clear(self):
        for obj in self.made:
            data = obj.data
            bpy.data.objects.remove(obj)
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            else:
                bpy.data.curves.remove(data)


def emission(colour):
    name = "REX-08 | " + colour
    found = bpy.data.materials.get(name)
    if found:
        return found
    material = bpy.data.materials.new(name)
    nodes = material.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    glow = nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*COLOURS[colour], 1)
    material.node_tree.links.new(glow.outputs[0], out.inputs["Surface"])
    return material


def stage(scene):
    """One camera and one light for every plate. Both follow the head."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.seed = 8
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "WEBP"
    scene.render.image_settings.quality = 80
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.world = bpy.data.worlds.new("REX-08 grey")
    back = scene.world.node_tree.nodes["Background"]
    back.inputs[0].default_value = (0.2, 0.22, 0.24, 1)
    back.inputs[1].default_value = 1.0
    data = bpy.data.cameras.new("REX-08 plate")
    data.type = "ORTHO"
    data.clip_start = 0.01
    camera = bpy.data.objects.new("REX-08 plate", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun = bpy.data.lights.new("REX-08 sun", "SUN")
    sun.energy = 3.0
    sun.angle = radians(20)
    lamp = bpy.data.objects.new("REX-08 sun", sun)
    scene.collection.objects.link(lamp)
    helper = bpy.data.objects.get("Icosphere")
    if helper:
        helper.hide_render = True
    return camera, lamp


def render_views(rig, record, folder):
    """Render left, right and front plates of the three frames with the marks drawn on."""
    scene = bpy.context.scene
    opening(rig)
    camera, lamp = stage(scene)
    folder.mkdir(parents=True, exist_ok=True)
    marks = record["landmarks"]
    exits = record["jaw"]["axis"]["exits"]
    plane = record["symmetry"]["planes"]["head"]
    written = []
    for frame in FRAMES:
        scene.frame_set(frame)
        measured = record["frames"][str(frame)]
        here = posed_frame(rig)
        for name in VIEWS:
            right, up, toward, centre, width = view_axes(name)
            camera.data.ortho_scale = width
            turn = Matrix((right, up, toward)).transposed().to_4x4()
            camera.matrix_world = (
                here @ Matrix.Translation(centre + toward * 0.6) @ turn
            )
            # Light from the camera's side, a little above it.
            lamp.matrix_world = here @ (
                Matrix.Translation(centre)
                @ turn
                @ Matrix.Rotation(radians(-25), 4, "X")
            )
            plate = Plate(scene, here, name)
            sides = ("left", "right") if name == "front" else (name,)
            fine = width / 520
            for jaw in ("upper", "lower"):
                for side in sides:
                    row = record["teeth"]["rows"][f"{jaw}_{side}"]
                    tips = [measured["tips"][t]["tip"] for t in row["order"]]
                    for a, b in pairwise(tips):
                        plate.line(jaw, a, b, fine)
                    for tip in tips:
                        plate.disc(jaw, tip, fine * 2.2)
                    # From the front the rows fold onto themselves. Name their ends only.
                    places = ("first", "last") if name == "front" else NAMED
                    outward = name == "front" and side == "right"
                    for place in places:
                        tooth = row[place]
                        plate.text(
                            jaw,
                            measured["tips"][tooth]["tip"],
                            tooth + "  " if outward else "  " + tooth,
                            align="RIGHT" if outward else "LEFT",
                        )
            for side in sides:
                eye = marks[f"eye_{side}"]
                plate.disc(
                    "mark", measured["eyes"][side], eye["radius"], eye["radius"] - fine
                )
                plate.text("mark", measured["eyes"][side], f"  eye {side}")
            plate.disc("mark", marks["snout_tip"]["head"], fine * 3)
            plate.text("mark", marks["snout_tip"]["head"], "  snout tip")
            plate.disc("mark", measured["chin"], fine * 3)
            plate.text("mark", measured["chin"], "  lower jaw front", lift=-0.9)
            plate.disc("rig", marks["head_neck_joint"]["head"], fine * 3)
            plate.text(
                "rig",
                marks["head_neck_joint"]["head"],
                "  head and neck joint",
                lift=1.0 if name == "front" else 0.0,
            )
            plate.disc("rig", (0, 0, 0), fine * 7, fine * 5.5)
            plate.cross("rig", (0, 0, 0), fine * 11, fine)
            plate.text("rig", (0, 0, 0), "     jaw pivot", lift=-0.9)
            if name == "front":
                plate.line("rig", exits["left"]["point"], exits["right"]["point"], fine)
                for side in ("left", "right"):
                    plate.disc("rig", exits[side]["point"], fine * 3)
                normal, offset = Vector(plane["normal"]), plane["offset"]
                foot = normal * offset
                rise = Vector((0, 0, 1)) - normal * normal.z
                plate.line(
                    "line", foot - rise * 0.07, foot + rise * 0.14, fine, dash=fine * 6
                )
            else:
                plate.line("rig", (0, 0, 0), measured["chin"], fine, dash=fine * 6)
            # The key, top left. Then the caption and scale bar along the bottom.
            edge = -width * SIZE[1] / SIZE[0] / 2
            key = [
                ("rig", "read from the rig"),
                ("mark", "measured on the skin, a stand-in for bone"),
                ("upper", "tips of the upper crowns"),
                ("lower", "tips of the lower crowns"),
            ]
            if name == "front":
                key.append(("line", "mirror plane fitted to the head skin"))
            for line, (colour, words) in enumerate(key):
                plate.text(
                    colour,
                    (-width / 2 + fine * 8, -edge - fine * 14),
                    words,
                    sheet=True,
                    lift=-1.25 * line,
                )
            caption = (
                f"REX-08   frame {frame}   {name} view   jaw open "
                f"{measured['opening_from_study_rest_deg']:.2f} deg from the study rest"
            )
            plate.text(
                "line", (-width / 2 + fine * 8, edge + fine * 9), caption, sheet=True
            )
            bar = (width / 2 - fine * 8 - 0.05, edge + fine * 11)
            plate.shapes.setdefault("line", []).append(
                [
                    (bar[0], bar[1]),
                    (bar[0] + 0.05, bar[1]),
                    (bar[0] + 0.05, bar[1] + fine * 1.5),
                    (bar[0], bar[1] + fine * 1.5),
                ]
            )
            plate.text(
                "line",
                (bar[0] + 0.05, bar[1] + fine * 4),
                "0.05 file units",
                sheet=True,
                align="RIGHT",
                lift=0.5,
            )
            plate.commit()
            target = folder / f"{frame}-{name}.webp"
            scene.render.filepath = str(target)
            bpy.ops.render.render(write_still=True)
            plate.clear()
            written.append(target)
            print("Rendered", target.relative_to(ROOT))
    return written


def main():
    flags = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    require(
        set(flags) <= {"--views", "--publish", "--verify"},
        "Expected --views, --publish or --verify",
    )
    rig, skin_object, digest = open_copy()
    skin = read_skin(skin_object, *rest_frames(rig))
    record = rm.rounded(build(rig, skin, digest))
    text = rm.as_json(record) + "\n"
    table = WORK / "landmarks.json"
    table.write_text(text)
    print("Wrote", table.relative_to(ROOT))
    views = []
    if "--views" in flags:
        # The held poses removed the animation. Reopen the copy for the loop.
        rig, _, _ = open_copy()
        views = render_views(rig, record, WORK / "views")
    require(sha256(MASTER) == digest, "The master changed while measuring")
    if "--verify" in flags:
        kept = json.loads((REVIEW / "landmarks.json").read_text())
        gaps = rm.differences(kept, record, 2e-6)
        for line in gaps[:20]:
            print("Differs", line)
        require(not gaps, f"{len(gaps)} values differ from the committed table")
        same = (REVIEW / "landmarks.json").read_text() == text
        print("Matches the committed table" + ("" if same else " within 0.000002"))
    if "--publish" in flags:
        REVIEW.mkdir(parents=True, exist_ok=True)
        (REVIEW / "landmarks.json").write_text(text)
        for path in views:
            (REVIEW / "views").mkdir(exist_ok=True)
            shutil.copyfile(path, REVIEW / "views" / path.name)
        print("Published to", REVIEW.relative_to(ROOT))


if __name__ == "__main__":
    main()
