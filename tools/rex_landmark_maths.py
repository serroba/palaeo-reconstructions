"""REX-08. The arithmetic behind the head measurements, with no Blender in it.

Points are (x, y, z) tuples in file units. tools/rex_landmarks.py supplies the
mesh, the rig and the texture, and writes what these functions return.
"""

import json
from itertools import pairwise
from math import acos, atan2, cos, degrees, hypot, radians, sin, sqrt

# A crown is ivory in the artist's base colour: bright, and far less red than gum.
TOOTH_VALUE = 0.6
TOOTH_GREEN_TO_RED = 0.78
GUM_GREEN_TO_RED = 0.75
# The stations of the lips-v1 contact table, forward of the jaw pivot.
ZONES = (("rear", 0.055), ("middle", 0.080), ("front", 0.130))


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a):
    return sqrt(dot(a, a))


def distance(a, b):
    return length(sub(a, b))


def unit(a):
    size = length(a)
    if not size:
        raise ValueError("A direction needs a length")
    return (a[0] / size, a[1] / size, a[2] / size)


def mean(points):
    points = list(points)
    return tuple(sum(p[k] for p in points) / len(points) for k in range(3))


def angle_between(a, b):
    """Degrees between two directions."""
    return degrees(acos(max(-1.0, min(1.0, dot(unit(a), unit(b))))))


def rotate_x(point, angle):
    """Turn a point about +x by `angle` degrees, right-handed: +y moves toward +z."""
    c, s = cos(radians(angle)), sin(radians(angle))
    x, y, z = point
    return (x, y * c - z * s, y * s + z * c)


def off_axis(quaternion):
    """Degrees by which a rotation (w, x, y, z) leaves a pure turn about x."""
    return degrees(
        2
        * atan2(
            hypot(quaternion[2], quaternion[3]), hypot(quaternion[0], quaternion[1])
        )
    )


def weld(points, step=1e-6):
    """Give points at the same place one shared number.

    The imported skin repeats a vertex wherever its texture has a seam, so the
    raw mesh falls into two thousand pieces. Returns the shared number of each
    point and, for each shared number, the first point that has it.
    """
    seen = {}
    ids = []
    first = []
    for index, p in enumerate(points):
        key = (round(p[0] / step), round(p[1] / step), round(p[2] / step))
        if key not in seen:
            seen[key] = len(first)
            first.append(index)
        ids.append(seen[key])
    return ids, first


def neighbours(triangles, count):
    """For each of `count` welded vertices, the vertices it shares an edge with."""
    found = [set() for _ in range(count)]
    for a, b, c in triangles:
        found[a].update((b, c))
        found[b].update((a, c))
        found[c].update((a, b))
    return [sorted(n) for n in found]


def peaks(links, height, members):
    """Local low points of `height` among `members`, each with how far it stands out.

    Flood the surface from the bottom. A low point starts its own pool. When two
    pools meet, the shallower one ends there, and the rise from its low point to
    that meeting place is its prominence. The deepest pool of a connected patch
    never meets a deeper one, so it gets the full rise to the top of the patch.
    Pass the negated height to find high points.
    Returns (vertex, prominence) sorted by vertex.
    """
    order = sorted(members, key=lambda v: (height[v], v))
    parent = {}
    low = {}
    top = {}
    found = []

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for v in order:
        pools = sorted(
            {root(n) for n in links[v] if n in parent},
            key=lambda r: (height[low[r]], low[r]),
        )
        parent[v] = v
        low[v] = v
        top[v] = height[v]
        if not pools:
            continue
        keep = pools[0]
        parent[v] = keep
        top[keep] = height[v]
        for pool in pools[1:]:
            found.append((low[pool], height[v] - height[low[pool]]))
            parent[pool] = keep
    found.extend((low[v], top[v] - height[low[v]]) for v in order if parent[v] == v)
    return sorted(found)


def is_tooth_colour(rgb):
    """True for the ivory of a crown, false for gum, skin and shadow."""
    red, green, _ = rgb
    return max(rgb) >= TOOTH_VALUE and red > 0 and green / red >= TOOTH_GREEN_TO_RED


def is_gum_colour(rgb):
    """True where red clearly leads green, as it does on the painted gum."""
    red, green, _ = rgb
    return red > 0 and green / red < GUM_GREEN_TO_RED


def grow(start, face_vertices, vertex_faces, accept):
    """Faces reached from `start` across shared edges, through accepted faces only."""
    seen = {f for f in start if accept(f)}
    todo = sorted(seen)
    while todo:
        face = todo.pop()
        corners = set(face_vertices[face])
        for v in face_vertices[face]:
            for other in vertex_faces[v]:
                if other in seen or not accept(other):
                    continue
                if len(corners.intersection(face_vertices[other])) >= 2:
                    seen.add(other)
                    todo.append(other)
    return seen


def nearest(point, candidates):
    """Index of the candidate closest to `point`, measured in the x-y plan only."""
    return min(
        range(len(candidates)),
        key=lambda i: (
            hypot(point[0] - candidates[i][0], point[1] - candidates[i][1]),
            i,
        ),
    )


def chain_length(points):
    """Length of the line through the points in the order given."""
    return sum(distance(a, b) for a, b in pairwise(points))


def row_summary(tips):
    """Order a row from the front and pick its first, middle and last tooth.

    `tips` maps a tooth to its tip. Returns the order from the front (largest y
    first), the three named positions and the row's length three ways.
    """
    if not tips:
        return {"order": [], "count": 0}
    order = sorted(tips, key=lambda k: (-tips[k][1], k))
    points = [tips[k] for k in order]
    return {
        "order": order,
        "count": len(order),
        "first": order[0],
        "middle": order[(len(order) - 1) // 2],
        "last": order[-1],
        "length_along_tips": chain_length(points),
        "length_straight": distance(points[0], points[-1]),
        "length_fore_aft": points[0][1] - points[-1][1],
    }


def zone(y):
    """Front, middle or rear by distance forward of the pivot. None behind the rear."""
    name = None
    for label, start in ZONES:
        if y >= start:
            name = label
    return name


def reflect(point, normal, offset):
    """Mirror a point across the plane normal·p = offset. `normal` has length one."""
    reach = 2 * (dot(point, normal) - offset)
    return (
        point[0] - reach * normal[0],
        point[1] - reach * normal[1],
        point[2] - reach * normal[2],
    )


def eigen(matrix, sweeps=60):
    """Eigenvalues and unit eigenvectors of a symmetric 3x3 matrix, smallest first.

    Jacobi's method: turn the axes to remove one off-diagonal term at a time.
    """
    a = [list(row) for row in matrix]
    v = [[float(i == j) for j in range(3)] for i in range(3)]
    for _ in range(sweeps):
        if abs(a[0][1]) + abs(a[0][2]) + abs(a[1][2]) < 1e-30:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if abs(a[p][q]) < 1e-300:
                continue
            theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
            t = (1 if theta >= 0 else -1) / (abs(theta) + sqrt(theta * theta + 1))
            c = 1 / sqrt(t * t + 1)
            s = t * c
            for k in range(3):
                a[k][p], a[k][q] = c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]
            for k in range(3):
                a[p][k], a[q][k] = c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]
            for k in range(3):
                v[k][p], v[k][q] = c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]
    order = sorted(range(3), key=lambda k: a[k][k])
    return [(a[k][k], unit((v[0][k], v[1][k], v[2][k]))) for k in order]


def mirror_plane(pairs, guess):
    """Plane that best mirrors the first point of each pair onto the second.

    Least squares. With m the midpoint of a pair and h half the line between
    its points, the miss splits into how far m lies off the plane and how much
    of h runs along the plane. The normal that makes both smallest is the
    eigenvector, with the smallest eigenvalue, of the scatter of the midpoints
    minus the scatter of the half lines. `guess` only fixes which way it points.
    Returns (normal, offset).
    """
    mids = [tuple((a[k] + b[k]) / 2 for k in range(3)) for a, b in pairs]
    halves = [tuple((a[k] - b[k]) / 2 for k in range(3)) for a, b in pairs]
    centre = mean(mids)
    scatter = [[0.0] * 3 for _ in range(3)]
    for m, h in zip(mids, halves, strict=True):
        d = sub(m, centre)
        for i in range(3):
            for j in range(3):
                scatter[i][j] += d[i] * d[j] - h[i] * h[j]
    normal = eigen(scatter)[0][1]
    if dot(normal, guess) < 0:
        normal = (-normal[0], -normal[1], -normal[2])
    return normal, dot(normal, centre)


def spread(values):
    """Root mean square, median, 95th percentile and largest of some distances."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    count = len(ordered)
    return {
        "count": count,
        "rms": sqrt(sum(v * v for v in ordered) / count),
        "median": ordered[count // 2],
        "p95": ordered[min(count - 1, int(0.95 * count))],
        "max": ordered[-1],
    }


def project(point, centre, right, up, width, size):
    """Pixel position of a point in an orthographic view, origin at the top left.

    `width` is the file-unit width of the picture and `size` its (columns, rows).
    """
    scale = size[0] / width
    offset = sub(point, centre)
    return (
        size[0] / 2 + dot(offset, right) * scale,
        size[1] / 2 - dot(offset, up) * scale,
    )


def rounded(value, digits=6):
    """Round every number in nested lists and dicts, so a rerun writes the same text."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return round(value, digits) + 0.0
    if isinstance(value, dict):
        return {str(k): rounded(v, digits) for k, v in value.items()}
    return [rounded(v, digits) for v in value]


def as_json(value, indent=""):
    """JSON text with one key to a line and each list of plain values on one line.

    A point or a row of a matrix then reads across, as it would in a table.
    """
    inner = indent + " "
    if isinstance(value, dict):
        if not value:
            return "{}"
        rows = [
            f"{inner}{json.dumps(k)}: {as_json(v, inner)}" for k, v in value.items()
        ]
        return "{\n" + ",\n".join(rows) + "\n" + indent + "}"
    if isinstance(value, list):
        if not any(isinstance(v, (dict, list)) for v in value):
            return "[" + ", ".join(json.dumps(v) for v in value) + "]"
        rows = [inner + as_json(v, inner) for v in value]
        return "[\n" + ",\n".join(rows) + "\n" + indent + "]"
    return json.dumps(value)


def differences(a, b, tolerance=0.0, path=""):
    """Where two nested records disagree by more than `tolerance`. Empty if they match."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(set(a) | set(b)):
            where = f"{path}/{key}"
            if key not in a or key not in b:
                found.append(where + " is missing on one side")
            else:
                found += differences(a[key], b[key], tolerance, where)
        return found
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} has {len(a)} and {len(b)} items"]
        found = []
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            found += differences(x, y, tolerance, f"{path}/{index}")
        return found
    if isinstance(a, bool) != isinstance(b, bool):
        return [f"{path}: {a!r} against {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if abs(a - b) <= tolerance else [f"{path}: {a} against {b}"]
    return [] if a == b else [f"{path}: {a!r} against {b!r}"]
