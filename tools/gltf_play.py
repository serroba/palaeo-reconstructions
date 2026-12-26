"""Play a glTF file as its specification says a viewer must, with NumPy alone.

`tools/export_refit.py` uses this to ask what a file draws without asking
the program that wrote it. The rules are those of glTF 2.0, version 2.0.1,
and each is named by its section there.

- A node's own transform is its translation, then its rotation, then its
  scale, and a child's is taken after its parent's (3.5.2, 3.5.3).
- A clip's keys are in seconds. Between two keys a value is blended
  linearly, and a rotation along the arc between them. `STEP` holds the
  earlier key (5.8). Before the first key and after the last, the nearest
  key is held.
- A skinned point is moved by the weighted sum of its joints' transforms,
  each taken after that joint's inverse bind matrix. The transform of the
  node that holds the skin is ignored (3.7.3).
- Morph targets are added to a point before anything moves it (3.7.2.2).

Nothing here knows of Blender. A file's own axes are kept: Y is up. A
rotation is a quaternion written x, y, z, w, as the file writes one.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Whole = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]
Doc = Mapping[str, Any]

KINDS: dict[int, str] = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS: dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# What a number stored as a whole one stands for when the file says it is normalised (3.6.2.2).
FULL: dict[int, float] = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
PATHS = ("translation", "rotation", "scale")
# Below this angle between two rotations an arc and a straight line are the same to the last digit.
STRAIGHT = 1e-9


def column(doc: Doc, binary: bytes, index: int, raw: bool = False) -> npt.NDArray[Any]:
    """The rows of one accessor. Whole numbers the file calls normalised come back as fractions unless `raw`."""
    entry = doc["accessors"][index]
    kind, width, count = np.dtype(KINDS[entry["componentType"]]), WIDTHS[entry["type"]], int(entry["count"])
    if "sparse" in entry:
        raise ValueError("a sparse accessor is not read here")
    view = doc["bufferViews"][entry["bufferView"]]
    start = int(view.get("byteOffset", 0)) + int(entry.get("byteOffset", 0))
    size = kind.itemsize * width
    step = int(view.get("byteStride") or size)
    if step == size:
        rows = np.frombuffer(binary, dtype=kind, count=count * width, offset=start).reshape(count, width)
    else:
        held = np.frombuffer(binary, dtype=np.uint8, count=(count - 1) * step + size, offset=start)
        cut = np.lib.stride_tricks.as_strided(held, shape=(count, size), strides=(step, 1))
        rows = np.ascontiguousarray(cut).view(kind).reshape(count, width)
    if raw or kind.kind == "f":
        return rows
    if entry.get("normalized"):
        return np.maximum(rows.astype(np.float64) / FULL[entry["componentType"]], -1.0)
    return rows.astype(np.int64)


def turned(rotation: Array) -> Array:
    """The 3 by 3 turns of quaternions written x, y, z, w."""
    held = np.asarray(rotation, dtype=np.float64)
    held = held / np.linalg.norm(held, axis=-1, keepdims=True)
    x, y, z, w = (held[..., at] for at in range(4))
    out: Array = np.empty((*held.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    return out


def composed(translation: Array, rotation: Array, scale: Array) -> Array:
    """Each node's own 4 by 4 transform: its scale first, then its rotation, then its translation (3.5.3)."""
    turn = turned(rotation)
    out: Array = np.zeros((*turn.shape[:-2], 4, 4))
    out[..., :3, :3] = turn * np.asarray(scale, dtype=np.float64)[..., None, :]
    out[..., :3, 3] = translation
    out[..., 3, 3] = 1.0
    return out


def arc(first: Array, second: Array, part: Array) -> Array:
    """Rotations between two, `part` of the way along the shorter arc from the first to the second.

    This is the spherical blend the specification asks a viewer to use
    for a rotation (5.8.2), taken the short way round as viewers take it.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    share = np.asarray(part, dtype=np.float64)[..., None]
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    close = angle < STRAIGHT
    sine = np.where(close, 1.0, np.sin(angle))
    left = np.where(close, 1 - share, np.sin((1 - share) * angle) / sine)
    right = np.where(close, share, np.sin(share * angle) / sine)
    out: Array = left * a + right * b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def apart(first: Array, second: Array) -> Array:
    """The angle in radians between rotations, one row for each. Exact where they almost agree."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    b = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -b, b)
    out: Array = 4 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    return out


def blended(times: Array, values: Array, seconds: float, how: str = "LINEAR", round_: bool = False) -> Array:
    """What one keyed value is at a moment: held at the nearest key outside the keys, blended between two."""
    if how not in ("LINEAR", "STEP"):
        raise ValueError(f"keys blended as {how} are not played here")
    if len(times) != len(values) or not len(times):
        raise ValueError("a keyed value needs as many values as moments, and at least one")
    if seconds <= times[0]:
        return np.array(values[0], dtype=np.float64)
    if seconds >= times[-1]:
        return np.array(values[-1], dtype=np.float64)
    after = int(np.searchsorted(times, seconds, side="right"))
    before = after - 1
    if how == "STEP":
        return np.array(values[before], dtype=np.float64)
    part = np.array((seconds - times[before]) / (times[after] - times[before]))
    if round_:
        return arc(values[before], values[after], part)
    out: Array = values[before] + (values[after] - values[before]) * float(part)
    return out


class Model:
    """One glTF file read once: its nodes, its skins, its clips and the meshes they move."""

    def __init__(self, doc: Doc, binary: bytes) -> None:
        self.doc, self.binary = doc, binary
        nodes = doc["nodes"]
        self.names: list[str] = [str(node.get("name", "")) for node in nodes]
        self.parent: Whole = np.full(len(nodes), -1, dtype=np.int64)
        for at, node in enumerate(nodes):
            if "matrix" in node:
                raise ValueError(f"node {self.names[at]} is placed by a matrix, which is not played here")
            for child in node.get("children", []):
                self.parent[child] = at
        self.rest: dict[str, Array] = {
            "translation": np.array([node.get("translation", (0.0, 0.0, 0.0)) for node in nodes], dtype=np.float64).reshape(-1, 3),
            "rotation": np.array([node.get("rotation", (0.0, 0.0, 0.0, 1.0)) for node in nodes], dtype=np.float64).reshape(-1, 4),
            "scale": np.array([node.get("scale", (1.0, 1.0, 1.0)) for node in nodes], dtype=np.float64).reshape(-1, 3),
        }
        # Parents before children, so one pass along the list places every node.
        self.order: list[int] = []
        waiting = [at for at in range(len(nodes)) if self.parent[at] < 0]
        while waiting:
            at = waiting.pop()
            self.order.append(at)
            waiting.extend(nodes[at].get("children", []))
        if len(self.order) != len(nodes):
            raise ValueError("the nodes are not a set of trees")
        self.clips: dict[str, list[tuple[int, str, Array, Array, str]]] = {}
        for clip in doc.get("animations", []):
            tracks = []
            for channel in clip["channels"]:
                target, sampler = channel["target"], clip["samplers"][channel["sampler"]]
                if target["path"] not in PATHS:
                    continue
                moments = column(doc, binary, sampler["input"]).astype(np.float64).ravel()
                tracks.append((int(target["node"]), str(target["path"]), moments, column(doc, binary, sampler["output"]).astype(np.float64), str(sampler.get("interpolation", "LINEAR"))))
            self.clips[str(clip["name"])] = tracks

    def seconds(self, clip: str) -> float:
        """How long a clip is: from nothing to its last key."""
        return max(float(moments[-1]) for _, _, moments, _, _ in self.clips[clip])

    def keys(self, clip: str) -> Array:
        """Every moment at which a clip has a key on some node."""
        return np.unique(np.concatenate([moments for _, _, moments, _, _ in self.clips[clip]]))

    def placed(self, clip: str | None = None, seconds: float = 0.0) -> Array:
        """Where every node stands in the file's space, at a moment of a clip or as the file leaves it."""
        own = {path: values.copy() for path, values in self.rest.items()}
        for node, path, moments, values, how in self.clips[clip] if clip is not None else ():
            own[path][node] = blended(moments, values, seconds, how, round_=path == "rotation")
        local = composed(own["translation"], own["rotation"], own["scale"])
        out: Array = np.empty_like(local)
        for at in self.order:
            above = int(self.parent[at])
            out[at] = local[at] if above < 0 else out[above] @ local[at]
        return out

    def joints(self, skin: int) -> list[str]:
        """The names of a skin's joints, in its own order."""
        return [self.names[at] for at in self.doc["skins"][skin]["joints"]]

    def meshes(self) -> dict[str, int]:
        """Each node that holds a mesh, by name."""
        return {self.names[at]: at for at, node in enumerate(self.doc["nodes"]) if "mesh" in node}

    def parts(self, node: int) -> list[dict[str, Any]]:
        """What a node's mesh is made of, one entry for each of its primitives, read once."""
        mesh = self.doc["meshes"][self.doc["nodes"][node]["mesh"]]
        default = mesh.get("weights", [])
        out = []
        for part in mesh["primitives"]:
            held: dict[str, Any] = {"material": part.get("material"), "points": column(self.doc, self.binary, part["attributes"]["POSITION"]).astype(np.float64)}
            if "indices" in part:
                held["corners"] = column(self.doc, self.binary, part["indices"]).reshape(-1, 3)
            for name in ("NORMAL", "TEXCOORD_0"):
                if name in part["attributes"]:
                    held[name] = column(self.doc, self.binary, part["attributes"][name]).astype(np.float64)
            if "JOINTS_0" in part["attributes"]:
                if "JOINTS_1" in part["attributes"]:
                    raise ValueError("more than four joints a point are not played here")
                held["joints"] = column(self.doc, self.binary, part["attributes"]["JOINTS_0"]).astype(np.int64)
                held["weights"] = column(self.doc, self.binary, part["attributes"]["WEIGHTS_0"]).astype(np.float64)
            moves = [column(self.doc, self.binary, target["POSITION"]).astype(np.float64) for target in part.get("targets", [])]
            if moves:
                held["targets"], held["default"] = moves, np.array(default, dtype=np.float64)
            out.append(held)
        return out

    def drawn(self, node: int, where: Array, parts: Sequence[dict[str, Any]] | None = None, morph: Array | None = None) -> list[Array]:
        """The points of a node's mesh where the file's rules put them, one array for each primitive."""
        entry = self.doc["nodes"][node]
        out = []
        for part in parts if parts is not None else self.parts(node):
            points = part["points"]
            if "targets" in part:
                # Morph targets are added before anything moves a point (3.7.2.2).
                share = part["default"] if morph is None else np.asarray(morph, dtype=np.float64)
                points = points + sum((amount * move for amount, move in zip(share, part["targets"], strict=True)), np.zeros_like(points))
            if "joints" in part:
                # The node that holds a skin is ignored: only the joints move it (3.7.3).
                skin = self.doc["skins"][entry["skin"]]
                bind = column(self.doc, self.binary, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
                each = where[np.array(skin["joints"], dtype=np.int64)] @ bind
                moved = np.einsum("vk,vkij,vj->vi", part["weights"], each[part["joints"]][..., :3, :3], points)
                moved += np.einsum("vk,vki->vi", part["weights"], each[part["joints"]][..., :3, 3])
            else:
                moved = points @ where[node][:3, :3].T + where[node][:3, 3]
            out.append(moved)
        return out


def welded(points: Array, places: int = 5) -> Whole:
    """For each point, which place it is at: points that agree to `places` decimals share one."""
    _, place = np.unique(np.round(np.asarray(points, dtype=np.float64), places), axis=0, return_inverse=True)
    out: Whole = np.asarray(place, dtype=np.int64).ravel()
    return out


def smooth(points: Array, corners: Whole, place: Whole) -> Array:
    """The way the surface faces at each place: its triangles' own normals, each counted by its area."""
    held = np.asarray(points, dtype=np.float64)
    first, second, third = (held[corners[:, at]] for at in range(3))
    face = np.cross(second - first, third - first)
    total: Array = np.zeros((int(place.max()) + 1, 3))
    for at in range(3):
        np.add.at(total, place[corners[:, at]], face)
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.divide(total, length, out=np.zeros_like(total), where=length > 0)


def leaning(first: Array, second: Array) -> Array:
    """The angle in degrees between directions, one row for each. Exact where they almost agree."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    out: Array = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))
    return out


def dropped(shares: Array, most: int = 4) -> Array:
    """What share of each point's weight is lost when only its `most` largest joints are kept."""
    held = np.sort(np.asarray(shares, dtype=np.float64), axis=1)
    out: Array = held[:, : max(held.shape[1] - most, 0)].sum(axis=1)
    return out
