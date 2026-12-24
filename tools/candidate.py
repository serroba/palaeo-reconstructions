"""Read, stamp and describe a web candidate. Plain Python, so it runs with or without Blender.

`export_candidate.py` uses this inside Blender. The unit tests use it alone.
"""

import json
import math
import struct

if __package__:
    from . import catalogue
else:
    import catalogue

require = catalogue.require

# Who changed the model. CREDITS.md asks for this beside the original artist's credit.
PROJECT = "Palaeo Reconstructions"
PROJECT_LICENCE = "https://creativecommons.org/licenses/by/4.0/"
COMPONENTS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
SLOTS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture",
         "occlusionTexture", "emissiveTexture")
TRANSFORMS = ("translation", "rotation", "scale", "matrix")


def split_glb(data):
    """Return the JSON document and the binary chunk of a self-contained GLB."""
    doc = catalogue.read_glb(data)
    length = struct.unpack_from("<I", data, 12)[0]
    return doc, data[20 + length + 8:]


def join_glb(doc, binary):
    """Write a GLB from a document and its one binary chunk."""
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    require(doc["buffers"][0]["byteLength"] <= len(binary), "Binary chunk shorter than its buffer")
    size = 28 + len(text) + len(binary)
    return b"".join([struct.pack("<4sII", b"glTF", 2, size), struct.pack("<I4s", len(text), b"JSON"),
                     text, struct.pack("<I4s", len(binary), b"BIN\0"), binary])


def view(doc, binary, index):
    """Bytes of one buffer view and its stride, if it declares one."""
    entry = doc["bufferViews"][index]
    start = entry.get("byteOffset", 0)
    return binary[start:start + entry["byteLength"]], entry.get("byteStride")


def accessor(doc, binary, index):
    """Rows of one accessor as tuples. Follows strides and sparse replacements."""
    entry = doc["accessors"][index]
    width = WIDTHS[entry["type"]]
    layout = struct.Struct("<" + COMPONENTS[entry["componentType"]] * width)
    count = entry["count"]
    if "bufferView" in entry:
        data, stride = view(doc, binary, entry["bufferView"])
        start = entry.get("byteOffset", 0)
        step = stride or layout.size
        rows = [layout.unpack_from(data, start + i * step) for i in range(count)]
    else:
        rows = [(0,) * width] * count
    if "sparse" in entry:
        sparse = entry["sparse"]
        data, _ = view(doc, binary, sparse["indices"]["bufferView"])
        places = struct.unpack_from("<" + COMPONENTS[sparse["indices"]["componentType"]] * sparse["count"],
                                    data, sparse["indices"].get("byteOffset", 0))
        data, _ = view(doc, binary, sparse["values"]["bufferView"])
        start = sparse["values"].get("byteOffset", 0)
        for i, place in enumerate(places):
            rows[place] = layout.unpack_from(data, start + i * layout.size)
    return rows


def webp_size(data):
    """Width and height of a WebP image, for the three ways the format stores them."""
    require(data[:4] == b"RIFF" and data[8:12] == b"WEBP", "Expected a WebP image")
    kind = data[12:16]
    if kind == b"VP8 ":
        width, height = struct.unpack_from("<HH", data, 26)
        return width & 0x3FFF, height & 0x3FFF
    if kind == b"VP8L":
        bits = struct.unpack_from("<I", data, 21)[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    require(kind == b"VP8X", "Unknown WebP layout")
    return (int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1)


def images(doc, binary):
    """One record per embedded image: name, type, pixel size and bytes."""
    result = []
    for entry in doc["images"]:
        data, _ = view(doc, binary, entry["bufferView"])
        size = webp_size(data) if entry["mimeType"] == "image/webp" else None
        result.append({"name": entry.get("name"), "mime": entry["mimeType"], "size": size,
                       "bytes": len(data)})
    return result


def texture_slots(doc, binary):
    """Which image each material uses for each purpose, as {material: {slot: image record}}."""
    pictures = images(doc, binary)
    result = {}
    for material in doc["materials"]:
        slots = {**material, **material.get("pbrMetallicRoughness", {})}
        used = {}
        for slot in SLOTS:
            if slot in slots:
                texture = doc["textures"][slots[slot]["index"]]
                source = texture.get("extensions", {}).get("EXT_texture_webp", texture).get("source")
                used[slot] = pictures[source]
        result[material["name"]] = used
    return result


def triangles(doc):
    total = 0
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            require(part.get("mode", 4) == 4, "Expected triangles")
            total += doc["accessors"][part["indices"]]["count"] // 3
    return total


def joints(doc):
    """Joint names in skin order, and each joint's parent joint or None at the root."""
    names = [doc["nodes"][j]["name"] for skin in doc["skins"] for j in skin["joints"]]
    members = set(names)
    parents = dict.fromkeys(names)
    for node in doc["nodes"]:
        for child in node.get("children", []):
            name = doc["nodes"][child].get("name")
            if name in members and node.get("name") in members:
                parents[name] = node["name"]
    return names, parents


def clips(doc):
    """Length, key count and morph channels of every animation, by name."""
    result = {}
    for clip in doc["animations"]:
        inputs = [doc["accessors"][s["input"]] for s in clip["samplers"]]
        paths = [c["target"]["path"] for c in clip["channels"]]
        result[clip["name"]] = {
            "seconds": max(a["max"][0] for a in inputs) - min(a["min"][0] for a in inputs),
            "keys": max(a["count"] for a in inputs),
            "joint_channels": sum(p != "weights" for p in paths),
            "weight_channels": paths.count("weights"),
        }
    return result


def morph_targets(doc):
    """Names and target counts of meshes that carry morph targets."""
    result = {}
    for mesh in doc["meshes"]:
        counts = {len(part.get("targets", [])) for part in mesh["primitives"]}
        require(len(counts) == 1, f'Uneven morph targets in {mesh.get("name")}')
        if counts != {0}:
            result[mesh.get("name")] = {
                "targets": counts.pop(),
                "names": mesh.get("extras", {}).get("targetNames"),
                "weights": mesh.get("weights"),
                "primitives": len(mesh["primitives"]),
            }
    return result


def turn(a, b):
    """Angle in degrees between two unit quaternions. Stays exact where they almost agree."""
    if sum(p * q for p, q in zip(a, b, strict=True)) < 0:
        b = [-q for q in b]
    apart = math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b, strict=True)))
    together = math.sqrt(sum((p + q) ** 2 for p, q in zip(a, b, strict=True)))
    return math.degrees(4 * math.atan2(apart, together))


def angle(a, b):
    """Angle in degrees between two directions. Stays exact where they almost agree."""
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    return math.degrees(math.atan2(math.sqrt(sum(c * c for c in cross)), sum(p * q for p, q in zip(a, b, strict=True))))


def track(doc, binary, clip, node, path):
    """Key times and values of one animated property, or None if the clip leaves it alone."""
    for channel in clip["channels"]:
        target = channel["target"]
        if target.get("node") == node and target["path"] == path:
            sampler = clip["samplers"][channel["sampler"]]
            times = [row[0] for row in accessor(doc, binary, sampler["input"])]
            return times, accessor(doc, binary, sampler["output"]), sampler.get("interpolation", "LINEAR")
    return None


def weights_at(doc, binary, name, seconds):
    """Morph weights a viewer holds at a time in a clip, with linear blending between keys."""
    clip = next(c for c in doc["animations"] if c["name"] == name)
    node = next(c["target"]["node"] for c in clip["channels"] if c["target"]["path"] == "weights")
    times, flat, _ = track(doc, binary, clip, node, "weights")
    count = len(flat) // len(times)
    rows = [[v[0] for v in flat[i * count:(i + 1) * count]] for i in range(len(times))]
    if seconds <= times[0]:
        return rows[0]
    for i in range(1, len(times)):
        if seconds <= times[i]:
            f = (seconds - times[i - 1]) / (times[i] - times[i - 1])
            return [a + (b - a) * f for a, b in zip(rows[i - 1], rows[i], strict=True)]
    return rows[-1]


def compare_clips(doc, binary, other, other_binary):
    """Largest difference between the joint animation of two models, joint by joint and key by key.

    Translation and scale differences are in model units. Rotation differences are in degrees.
    """
    names = {i: n.get("name") for i, n in enumerate(doc["nodes"])}
    lookup = {n.get("name"): i for i, n in enumerate(other["nodes"])}
    theirs = {c["name"]: c for c in other["animations"]}
    result = {}
    for clip in doc["animations"]:
        worst = {"translation": 0.0, "rotation": 0.0, "scale": 0.0, "time": 0.0}
        for channel in clip["channels"]:
            path = channel["target"]["path"]
            if path == "weights":
                continue
            node = channel["target"]["node"]
            mine = track(doc, binary, clip, node, path)
            match = track(other, other_binary, theirs[clip["name"]], lookup[names[node]], path)
            require(match is not None, f'{clip["name"]}: {names[node]} {path} missing')
            require(len(mine[0]) == len(match[0]) and mine[2] == match[2],
                    f'{clip["name"]}: {names[node]} {path} keyed differently')
            worst["time"] = max(worst["time"], *(abs(a - b) for a, b in zip(mine[0], match[0], strict=True)))
            for a, b in zip(mine[1], match[1], strict=True):
                if path == "rotation":
                    worst[path] = max(worst[path], turn(a, b))
                else:
                    worst[path] = max(worst[path], *(abs(p - q) for p, q in zip(a, b, strict=True)))
        result[clip["name"]] = worst
    return result


def bytes_by_use(doc):
    """Split the binary chunk into textures, geometry, morph targets and animation."""
    total = {"textures": 0, "geometry": 0, "morph_targets": 0, "animation": 0}
    seen = set()

    def add(kind, index):
        if index not in seen:
            seen.add(index)
            total[kind] += doc["bufferViews"][index]["byteLength"]

    for image in doc["images"]:
        add("textures", image["bufferView"])
    moving = {i for clip in doc["animations"] for s in clip["samplers"] for i in (s["input"], s["output"])}
    morph = {i for mesh in doc["meshes"] for part in mesh["primitives"]
             for target in part.get("targets", []) for i in target.values()}
    for index, entry in enumerate(doc["accessors"]):
        kind = "animation" if index in moving else "morph_targets" if index in morph else "geometry"
        if "bufferView" in entry:
            add(kind, entry["bufferView"])
        if "sparse" in entry:
            add(kind, entry["sparse"]["indices"]["bufferView"])
            add(kind, entry["sparse"]["values"]["bufferView"])
    return total


def shading(doc, binary, material):
    """Normals of one material's vertices, grouped by position and texture coordinate."""
    index = next(i for i, m in enumerate(doc["materials"]) if m["name"] == material)
    found = {}
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            if part.get("material") != index:
                continue
            names = part["attributes"]
            rows = zip(accessor(doc, binary, names["POSITION"]), accessor(doc, binary, names["TEXCOORD_0"]),
                       accessor(doc, binary, names["NORMAL"]), strict=True)
            for place, uv, normal in rows:
                key = tuple(round(v, 5) for v in place + uv)
                found.setdefault(key, []).append(normal)
    return found


def normal_change(doc, binary, other, other_binary, material):
    """Angle in degrees between the normals of two models, where a vertex kept its place and UV."""
    theirs = shading(other, other_binary, material)
    angles = []
    for key, normals in shading(doc, binary, material).items():
        if key in theirs:
            angles += [min(angle(normal, other_normal) for other_normal in theirs[key]) for normal in normals]
    return angles


def share_over(values, limit):
    """Fraction of a list of deviations that is larger than a limit."""
    values = list(values)
    require(values, "Nothing was measured")
    return sum(value > limit for value in values) / len(values)


def normals_carried(doc, binary, material, corners):
    """Angles in degrees between a source's corner normals and the stored ones.

    Each corner is a place, a texture coordinate and a normal in the file's own axes.
    Also returns how many corners have no stored vertex at their place.
    """
    stored = shading(doc, binary, material)
    angles, missing = [], 0
    for place, uv, normal in corners:
        found = stored.get(tuple(round(v, 5) for v in (*place, *uv)))
        if found is None:
            missing += 1
        else:
            angles.append(min(angle(normal, other) for other in found))
    return angles, missing


def drop_white_colours(doc, binary):
    """Remove vertex colours that are white everywhere, and return the materials they were on.

    When one material of a mesh uses a colour, the exporter writes white on the others so
    they stay untinted. White changes nothing, so those copies are only weight.
    """
    dropped = []
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            index = part["attributes"].get("COLOR_0")
            if index is None:
                continue
            entry = doc["accessors"][index]
            kind = COMPONENTS[entry["componentType"]]
            white = 1 if kind == "f" else 256 ** struct.calcsize(kind) - 1
            if all(value == white for row in accessor(doc, binary, index) for value in row):
                del part["attributes"]["COLOR_0"]
                dropped.append(doc["materials"][part["material"]]["name"])
    return dropped


def compact(doc, binary):
    """Drop accessors and buffer views that nothing uses, and return the shorter binary chunk."""
    require(len(doc["buffers"]) == 1, "Expected one buffer")
    used = set()
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            used.update(part["attributes"].values())
            used.update(i for target in part.get("targets", []) for i in target.values())
            if "indices" in part:
                used.add(part["indices"])
    used.update(skin["inverseBindMatrices"] for skin in doc.get("skins", []) if "inverseBindMatrices" in skin)
    used.update(i for clip in doc.get("animations", []) for s in clip["samplers"] for i in (s["input"], s["output"]))
    order = {old: new for new, old in enumerate(sorted(used))}
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            part["attributes"] = {name: order[i] for name, i in part["attributes"].items()}
            if "targets" in part:
                part["targets"] = [{name: order[i] for name, i in target.items()} for target in part["targets"]]
            if "indices" in part:
                part["indices"] = order[part["indices"]]
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = order[skin["inverseBindMatrices"]]
    for clip in doc.get("animations", []):
        for sampler in clip["samplers"]:
            sampler["input"], sampler["output"] = order[sampler["input"]], order[sampler["output"]]
    doc["accessors"] = [doc["accessors"][old] for old in sorted(used)]
    holders = [entry for entry in doc["accessors"] if "bufferView" in entry]
    holders += [entry["sparse"][key] for entry in doc["accessors"] if "sparse" in entry for key in ("indices", "values")]
    holders += [image for image in doc.get("images", []) if "bufferView" in image]
    kept = sorted({holder["bufferView"] for holder in holders})
    place = {old: new for new, old in enumerate(kept)}
    packed = bytearray()
    views = []
    for old in kept:
        data, _ = view(doc, binary, old)
        packed += b"\0" * (-len(packed) % 4)
        views.append({**doc["bufferViews"][old], "byteOffset": len(packed)})
        packed += data
    for holder in holders:
        holder["bufferView"] = place[holder["bufferView"]]
    doc["bufferViews"] = views
    doc["buffers"][0]["byteLength"] = len(packed)
    return bytes(packed)


def lift_skinned_meshes(doc):
    """Move skinned meshes to the top of the scene, where the reference has them.

    A viewer ignores the transforms above a skinned mesh, so the move is only safe when
    there are none. Returns the names moved.
    """
    parent = {c: i for i, node in enumerate(doc["nodes"]) for c in node.get("children", [])}
    joint = {j for skin in doc["skins"] for j in skin["joints"]}
    moved = []
    for scene in doc["scenes"]:
        for index, node in enumerate(doc["nodes"]):
            if "skin" not in node or index not in parent:
                continue
            step = index
            while step in parent:
                step = parent[step]
                require(step not in joint and not any(k in doc["nodes"][step] for k in TRANSFORMS),
                        f'Cannot lift {node.get("name")}: its parent is transformed')
            if step not in scene["nodes"]:
                continue
            doc["nodes"][parent.pop(index)]["children"].remove(index)
            scene["nodes"].append(index)
            moved.append(node.get("name"))
    for node in doc["nodes"]:
        if node.get("children") == []:
            del node["children"]
    return moved


def stamp(doc, provenance, changes, version):
    """Embed the original credit exactly as the reference does, then say what this project changed."""
    asset = doc["asset"]
    asset["copyright"] = provenance["credit"]
    asset["extras"] = {
        "source": provenance["page"],
        "license": provenance["licence"],
        "changes": changes,
        "modified_by": PROJECT,
        "modification_license": PROJECT_LICENCE,
        "candidate": version,
    }
    return doc


def credits(meta, changes):
    """Text credit for the bundle: the original artist first, then this project's changes."""
    origin, ref = meta["provenance"], meta["reference"]
    return "\n".join([
        origin["credit"], origin["page"], origin["licence"],
        f"Modified by {PROJECT}. The changes are licensed under {PROJECT_LICENCE}",
        changes, meta["scope"], ref["scale"],
        "Local candidate for review. Not published. No specialist has reviewed the anatomy.", "",
    ])


def expectations(reference, triangle_count):
    """What `catalogue.check_model` must find in a candidate.

    Everything the reference promises still holds: credit, licence, twelve textures, the
    joints, their roles and the four clips with their lengths. Only the triangle count is
    the candidate's own, because new geometry is the point of the change.
    """
    require(triangle_count > 0, "Missing candidate triangle count")
    return {**reference, "triangles": triangle_count}


def whole_frame(frame, tolerance=1e-3):
    """Round a frame number that should already be whole. Refuse one that is not."""
    whole = round(frame)
    require(abs(frame - whole) <= tolerance, f"Frame {frame} is between two keys")
    return whole


def summarise(values):
    """Largest, mean and 99th percentile of a list of deviations."""
    ordered = sorted(values)
    require(ordered, "Nothing was measured")
    return {"max": ordered[-1], "mean": sum(ordered) / len(ordered),
            "p99": ordered[min(len(ordered) - 1, math.ceil(0.99 * len(ordered)) - 1)],
            "count": len(ordered)}


def bundle(meta, version, files, model, poster, extra):
    """Inventory of a candidate folder, shaped like the one `just package` writes for the reference."""
    ref = meta["reference"]
    require(set(ref["viewer_clips"]) <= set(extra["clips_seconds"]), "Viewer requests missing clip")
    return {
        "species": meta["id"], "stage": meta["stage"], "status": "local-candidate",
        "version": version, "model": model, "poster": poster,
        "viewer_clips": ref["viewer_clips"],
        "sha256": {name: catalogue.digest(data) for name, data in files.items()},
        "bytes": {name: len(data) for name, data in files.items()},
        "budget_bytes": ref["budget_bytes"],
        "baseline": {"version": ref["version"], "sha256": ref["sha256"]},
        **extra,
    }
