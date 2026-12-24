"""A small made-up plan, so the Blender body study can be checked with no download.

Nothing here is an animal or comes from a dataset. The plan has the same
layout as the one `study.py` writes: a ring solid along the body, a paired
one down a leg, and a paired region that stays as separate boxes. It needs
NumPy alone, so Blender's own Python can make it.
"""

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bodyvolume import surface
from bodyvolume.surface import Array

SHAPES = ("bones", "wide")
TITLES = {"bones": "Bones only", "wide": "Made-up factors"}
# How far the made-up second shape scales each region across its length.
WIDER = {"Torso": 1.5, "Thigh": 1.3, "Pes": 1.2}
# The eight corners of a box and its faces as triangles that face outward.
CORNERS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
TRIANGLES = [
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
]  # fmt: skip


def box(low: tuple[float, float, float], size: tuple[float, float, float]) -> Array:
    """The corners of a box, in the order `TRIANGLES` uses."""
    return np.array(low) + np.array(CORNERS, dtype=float) * np.array(size)


def tube(
    axis: int, stations: Array, radii: Array, centre: tuple[float, float], sides: int
) -> tuple[Array, NDArray[np.int64], NDArray[np.int64]]:
    """Rings along one axis, and the faces between them and at the two ends.

    The corners and faces are laid out as `envelope.Loft` lays them out.
    """
    angles = 2 * math.pi * np.arange(sides) / sides
    first, second = (axis + 1) % 3, (axis + 2) % 3
    points = np.empty((len(stations), sides, 3))
    points[:, :, axis] = stations[:, None]
    points[:, :, first] = centre[0] + radii[:, None] * np.cos(angles)
    points[:, :, second] = centre[1] + radii[:, None] * np.sin(angles)
    quads = np.array(
        [
            (
                low + k,
                low + (k + 1) % sides,
                low + sides + (k + 1) % sides,
                low + sides + k,
            )
            for low in range(0, (len(stations) - 1) * sides, sides)
            for k in range(sides)
        ],
        dtype=np.int64,
    )
    last = (len(stations) - 1) * sides
    caps = np.array(
        [range(sides - 1, -1, -1), range(last, last + sides)], dtype=np.int64
    )
    return points.reshape(-1, 3), quads, caps


def widened(points: Array, axis: int, scale: float, centre: Array) -> Array:
    """Points scaled across one axis about a centre."""
    grow = np.full(3, scale)
    grow[axis] = 1.0
    moved: Array = centre + (points - centre) * grow
    return moved


def plan() -> tuple[dict[str, Any], dict[str, Array]]:
    """Every number of the made-up plan, and every array of it by name."""
    arrays: dict[str, Any] = {}
    regions: dict[str, Any] = {}
    lofted = {
        "Torso": (0, np.linspace(0.0, 2.0, 6), [0.3, 0.5, 0.55, 0.5, 0.4, 0.2], (1.0, 0.0), 1),
        "Thigh": (1, np.linspace(0.0, 1.0, 4), [0.1, 0.15, 0.2, 0.2], (0.35, 1.0), 2),
    }  # fmt: skip
    bones = {
        "Torso": [box((0.0, 0.85, -0.15), (2.0, 0.3, 0.3))],
        "Thigh": [box((0.95, 0.0, 0.3), (0.1, 1.0, 0.1))],
        "Pes": [box((0.9, -0.1, 0.25), (0.3, 0.1, 0.08)), box((0.9, -0.1, 0.37), (0.3, 0.1, 0.08))],
    }  # fmt: skip
    for name, pieces in bones.items():
        along = lofted[name][0] if name in lofted else 0
        for count, piece in enumerate(pieces, start=1):
            arrays[f"bone.{name}.{count}.faces"] = np.array(TRIANGLES, dtype=np.int64)
            arrays[f"bone.{name}.{count}.bones"] = piece
            arrays[f"bone.{name}.{count}.wide"] = widened(
                piece, along, WIDER[name], piece.mean(axis=0)
            )
        if name in lofted:
            axis, stations, radii, centre, copies = lofted[name]
            points, quads, caps = tube(axis, stations, np.array(radii), centre, 12)
            middle = np.zeros(3)
            middle[[(axis + 1) % 3, (axis + 2) % 3]] = centre
            arrays[f"skin.{name}.sides"], arrays[f"skin.{name}.caps"] = quads, caps
            arrays[f"skin.{name}.bones"] = points
            arrays[f"skin.{name}.wide"] = widened(points, axis, WIDER[name], middle)
            faces = quads.tolist() + caps.tolist()
        else:
            copies = 2
            arrays[f"skin.{name}.triangles"] = np.vstack(
                [
                    np.array(TRIANGLES, dtype=np.int64) + 8 * at
                    for at in range(len(pieces))
                ]
            )
            for shape in SHAPES:
                arrays[f"skin.{name}.{shape}"] = np.vstack(
                    [
                        arrays[f"bone.{name}.{c}.{shape}"]
                        for c in range(1, len(pieces) + 1)
                    ]
                )
            faces = arrays[f"skin.{name}.triangles"].tolist()
        regions[name] = {
            "lofted_along": "xyz"[along] if name in lofted else None,
            "copies": copies,
            "pieces": len(pieces),
            "hull": sum(surface.enclosed(piece, TRIANGLES) for piece in pieces),
            "volume": {
                shape: surface.enclosed(arrays[f"skin.{name}.{shape}"], faces)
                for shape in SHAPES
            },
        }
    numbers = {
        "animal": "Made-up sample",
        "version": "sample",
        "shapes": list(SHAPES),
        "titles": dict(TITLES),
        "regions": regions,
        "whole_body": {
            shape: sum(r["copies"] * r["volume"][shape] for r in regions.values())
            for shape in SHAPES
        },
        "hull_whole_body": sum(r["copies"] * r["hull"] for r in regions.values()),
    }
    return numbers, arrays
