"""Measure a finished model so it can stand beside a body estimated from bones.

The model is a glTF file with one closed skin and a rig. Its size is unknown,
so it is scaled until a length of its own matches the same length on the
skeleton. Volume goes with the cube of that scale, so each anchor is reported
on its own. The rig's joints are the artist's pivots and not bone ends.
"""

import hashlib
import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray

from bodyvolume import skeleton
from bodyvolume.estimate import Array
from bodyvolume.skeleton import Region

# A limb anchor: a chain of rig joints, and the skeleton regions whose hulls
# hold the same bones. A hull's greatest length is a little more than its
# bone's, and a pivot sits inside the bone's end, so these scales err on the
# large side.
ANCHORS = {
    "thigh": (("DEF-thigh.L", "DEF-shin.L"), ("Thigh",)),
    "shank": (("DEF-shin.L", "DEF-metatarsus.L"), ("Shank",)),
    "thigh and shank": (
        ("DEF-thigh.L", "DEF-shin.L", "DEF-metatarsus.L"),
        ("Thigh", "Shank"),
    ),
    "metatarsus": (("DEF-metatarsus.L", "DEF-toe.III.01.L"), ("MT",)),
}
# Hip to shoulder: the two pivots, and the limb hulls whose tops mark the joints.
TRUNK = (("DEF-thigh.L", "DEF-upperarm.L"), ("Thigh", "Humeral"))
# Head: the pivot between head and neck, and the region whose hull holds the skull.
HEAD = ("DEF-head", "Head")
WHOLE = "whole length"
# The anchor the model is drawn at.
DRAWN_AT = WHOLE
# The model's own axes: Y up and Z fore and aft. The skeletons have X fore and aft.
FORE_AFT = 2


@dataclass(frozen=True)
class Model:
    """The largest closed piece of a model, and where its rig joints rest."""

    sha256: str
    points: Array
    faces: NDArray[np.int64]
    joints: Mapping[str, Array]

    @property
    def volume(self) -> float:
        a, b, c = (self.points[self.faces[:, i]] for i in range(3))
        return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6.0

    @property
    def length(self) -> float:
        return float(np.ptp(self.points[:, FORE_AFT]))


def read(path: Path) -> Model:
    """The model's skin: its largest piece by extent, welded. It must be closed."""
    data = path.read_bytes()
    scene: Any = trimesh.load(path, process=False)
    whole = scene.to_geometry()
    whole.merge_vertices(merge_tex=True, merge_norm=True)
    # Without repair, or the library would quietly patch a hole in the skin.
    pieces = whole.split(only_watertight=False, repair=False)
    skin = max(pieces, key=lambda piece: float(np.prod(piece.extents)))
    if not skin.is_watertight:
        raise ValueError(f"the largest piece of {path.name} is not a closed surface")
    joints = {
        name: np.asarray(scene.graph.get(name)[0], dtype=float)[:3, 3]
        for name in scene.graph.nodes
        if name.startswith("DEF-")
    }
    return Model(
        hashlib.sha256(data).hexdigest(),
        np.asarray(skin.vertices, dtype=float),
        np.asarray(skin.faces, dtype=np.int64),
        joints,
    )


def chain(joints: Mapping[str, Array], names: tuple[str, ...]) -> float:
    """Length of the path through some joints, in the model's own units."""
    return sum(
        float(np.linalg.norm(joints[b] - joints[a]))
        for a, b in itertools.pairwise(names)
    )


def span(found: Mapping[str, Region], names: tuple[str, ...]) -> float:
    """Summed greatest length of some skeleton hulls, which a pose does not change."""
    return sum(skeleton.greatest_length(found[name].points) for name in names)


def above(points: Array) -> Array:
    """Where a hanging limb bone meets the body: over its hull's centre, at its top."""
    centre = skeleton.centre_of_volume(points)
    return np.array([centre[0], float(points[:, 1].max()), centre[2]])


def reach(model: Model) -> float:
    """From the pivot between head and neck to the farthest skin ahead of it."""
    pivot = model.joints[HEAD[0]]
    ahead = model.points[model.points[:, FORE_AFT] > pivot[FORE_AFT]]
    return float(np.linalg.norm(ahead - pivot, axis=1).max())


def compare(
    model: Model, found: Mapping[str, Region], length_m: float
) -> dict[str, Any]:
    """The model's volume at each scale that makes one of its lengths the skeleton's."""

    def have(joints: tuple[str, ...], regions: tuple[str, ...]) -> bool:
        return all(j in model.joints for j in joints) and all(
            r in found for r in regions
        )

    pairs = {WHOLE: (model.length, length_m)}
    if have(*TRUNK):
        hip, shoulder = (above(found[name].points) for name in TRUNK[1])
        pairs["hip to shoulder"] = (
            chain(model.joints, TRUNK[0]),
            float(np.linalg.norm(shoulder - hip)),
        )
    for name, (joints, regions) in ANCHORS.items():
        if have(joints, regions):
            pairs[name] = (chain(model.joints, joints), span(found, regions))
    if have(HEAD[:1], HEAD[1:]):
        pairs["head"] = (reach(model), span(found, HEAD[1:]))
    return {
        "sha256": model.sha256,
        "skin_volume_units3": model.volume,
        "length_units": model.length,
        "anchors": {
            name: {
                "model_units": units,
                "skeleton_m": metres,
                "scale": metres / units,
                "length_m": model.length * metres / units,
                "volume_m3": model.volume * (metres / units) ** 3,
            }
            for name, (units, metres) in pairs.items()
        },
    }


def profile(model: Model, scale: float, stations: int = 240) -> tuple[Array, Array]:
    """Cross-sectional area along the model, tail tip first, in metres and square metres."""
    low = float(model.points[:, FORE_AFT].min())
    edges = np.linspace(low, low + model.length, stations + 1)
    middle = (edges[:-1] + edges[1:]) / 2
    area = skeleton.section_areas(model.points, model.faces.tolist(), FORE_AFT, middle)
    return (middle - low) * scale, area * scale * scale


def contours(model: Model, along: int) -> Array:
    """Edges where the skin turns away from a viewer looking along one axis.

    Returned as pairs of points in the model's own units. They are the outline
    of the model and the folds inside it, such as a leg in front of the belly.
    """
    corners = model.points[model.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facing = normal[:, along] > 0
    edges = np.sort(
        np.vstack(
            [model.faces[:, (0, 1)], model.faces[:, (1, 2)], model.faces[:, (2, 0)]]
        ),
        axis=1,
    )
    found, which = np.unique(edges, axis=0, return_inverse=True)
    toward = np.bincount(
        which.ravel(), weights=np.tile(facing, 3), minlength=len(found)
    )
    used = np.bincount(which.ravel(), minlength=len(found))
    turns: Array = model.points[found[(toward == 1) & (used == 2)]]
    return turns


def hips(model: Model) -> Array:
    """Midpoint of the two hip pivots, in the model's own units."""
    middle: Array = (model.joints["DEF-thigh.L"] + model.joints["DEF-thigh.R"]) / 2
    return middle


def placed(points: Array, scale: float, hip: Array, onto: Array) -> Array:
    """Model points in the skeleton's axes and metres, with the hip put at a point.

    The model has X across, Y up and Z fore and aft. The skeletons have X fore
    and aft, Y up and Z across.
    """
    moved = (points - hip) * scale
    return np.stack([moved[..., 2], moved[..., 1], moved[..., 0]], axis=-1) + onto
