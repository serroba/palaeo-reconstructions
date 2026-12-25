"""Lengths of a published skeleton, for fitting a rigged model's lengths to.

    python -I tools/bodyvolume/lengths.py Theropods.zip --animal Tyrannosaurus

The skeletons of Dempsey (2025) stand with the back level and every limb
hanging straight down. So a length along the body is read fore and aft, and
the length of a limb bone from the top of its hull to the bottom. A joint
between two bones of a limb is put half way between the end of one hull and
the start of the next. A hull is a little larger than its bone, so these
lengths err on the long side by a few per cent.

The hip and the shoulder are the tops of the thigh and upper arm hulls, as
in `artistic`. The head is the box round the skull's hull.

The numbers go beside the review page. With `--build` the hulls themselves
are written for the Blender step, under `build/`, which is not tracked.
"""

import argparse
import json
import sys
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bodyvolume import skeleton
from bodyvolume.estimate import Array
from bodyvolume.holdout import dump, tidy
from bodyvolume.skeleton import Region

ROOT = Path(__file__).resolve().parents[2]
VERSION = "refit-v1"
# The skeletons' axes: X fore and aft, Y up, Z across. With X forward and Y
# up, +Z is the animal's right, which is the side the limbs are given on.
FORE, UP, ACROSS = 0, 1, 2
LEG = ("Thigh", "Shank", "MT", "Pes")
ARM = ("Humeral", "Forearm", "Hand")
# The region is several hulls side by side, and its length is its longest one's.
LONGEST = ("Pes",)
LENGTH = {
    "Thigh": "thigh",
    "Shank": "shank",
    "MT": "metatarsus",
    "Pes": "toe",
    "Humeral": "upper_arm",
    "Forearm": "forearm",
    "Hand": "hand",
}
# The joint at the top of each region, and at the very end of each limb.
TOP = {
    "Thigh": "hip",
    "Shank": "knee",
    "MT": "ankle",
    "Pes": "toe_base",
    "Humeral": "shoulder",
    "Forearm": "elbow",
    "Hand": "wrist",
}
END = {"Pes": "toe_tip", "Hand": "finger_tip"}

ABOUT = {
    "units": "metres, in the skeleton's own axes: X fore and aft, Y up, Z across"
    " with the limbs on +Z",
    "trunk": "straight line from the hip to the shoulder",
    "neck": "fore and aft from the shoulder to the back of the head's hull",
    "tail": "fore and aft from the hip to the tip of the tail",
    "head": "the box round the head's hull: its length, width and height",
    "limb": "top to bottom between two joints of a limb that hangs straight",
    "joint": "half way between the end of one hull and the start of the next;"
    " the hip and shoulder are the tops of their hulls",
    "whole": "fore and aft from the snout to the tip of the tail",
    "widths": "across the body: between the two hips and the two shoulders, taking"
    " the given limb as one of a mirrored pair, and the box round the trunk's hull",
    "long_side": "a hull is a little larger than its bone, so every length errs"
    " long by a few per cent",
}


def taken(region: Region) -> Array:
    """The points a region's length is read from: its tallest hull where it has several."""
    if region.name in LONGEST:
        return max(region.pieces, key=lambda piece: float(np.ptp(piece[:, UP])))
    return region.points


def limb(
    found: Mapping[str, Region], chain: tuple[str, ...]
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """The joints down a limb that hangs straight, and the length between each pair."""
    hulls = [taken(found[name]) for name in chain]
    for name, points in zip(chain, hulls, strict=True):
        if skeleton.long_axis(points) != UP:
            raise ValueError(f"the {name} hull does not hang straight down")
    levels = [float(hulls[0][:, UP].max())]
    levels += [
        (float(above[:, UP].min()) + float(below[:, UP].max())) / 2
        for above, below in pairwise(hulls)
    ]
    levels.append(float(hulls[-1][:, UP].min()))
    joints: dict[str, list[float]] = {}
    lengths: dict[str, float] = {}
    for name, points, top, bottom in zip(
        chain, hulls, levels[:-1], levels[1:], strict=True
    ):
        if top <= bottom:
            raise ValueError(f"the {name} hull has no length between its joints")
        centre = skeleton.centre_of_volume(points)
        joints[TOP[name]] = [float(centre[FORE]), top, float(centre[ACROSS])]
        lengths[LENGTH[name]] = top - bottom
    centre = skeleton.centre_of_volume(hulls[-1])
    joints[END[chain[-1]]] = [float(centre[FORE]), levels[-1], float(centre[ACROSS])]
    return joints, lengths


def measured(found: Mapping[str, Region]) -> dict[str, Any]:
    """Every length a rig is fitted to, and where each joint sits."""
    joints: dict[str, list[float]] = {}
    lengths: dict[str, float] = {}
    for chain in (LEG, ARM):
        if all(name in found for name in chain):
            there, long = limb(found, chain)
            joints.update(there)
            lengths.update(long)
    for needed in ("hip", "shoulder"):
        if needed not in joints:
            raise ValueError(f"the skeleton has no {needed}")
    head, tail = found["Head"].points, found["Tail"].points
    centre = skeleton.centre_of_volume(head)
    # Which way the animal faces along X.
    ahead = 1.0 if centre[FORE] > float(tail[:, FORE].mean()) else -1.0
    snout = ahead * float((ahead * head[:, FORE]).max())
    back = ahead * float((ahead * head[:, FORE]).min())
    tip = ahead * float((ahead * tail[:, FORE]).min())
    hip, shoulder = np.array(joints["hip"]), np.array(joints["shoulder"])
    lengths.update(
        {
            "trunk": float(np.linalg.norm(shoulder - hip)),
            "neck": ahead * (back - float(shoulder[FORE])),
            "tail": ahead * (float(hip[FORE]) - tip),
            "head_length": ahead * (snout - back),
            "head_width": float(np.ptp(head[:, ACROSS])),
            "head_height": float(np.ptp(head[:, UP])),
            "whole": ahead * (snout - tip),
        }
    )
    for name in ("neck", "tail", "head_length"):
        if lengths[name] <= 0:
            raise ValueError(f"the skeleton's {name} has no length")
    joints.update(
        {
            "head_back": [back, float(centre[UP]), 0.0],
            "snout": [snout, float(centre[UP]), 0.0],
            "tail_tip": [tip, float(tail[np.argmin(ahead * tail[:, FORE]), UP]), 0.0],
        }
    )
    trunk = found["Torso"].points
    widths = {
        "hip_apart": 2 * abs(float(hip[ACROSS])),
        "shoulder_apart": 2 * abs(float(shoulder[ACROSS])),
        "trunk_width": float(np.ptp(trunk[:, ACROSS])),
        "trunk_depth": float(np.ptp(trunk[:, UP])),
    }
    return {
        "faces": "+x" if ahead > 0 else "-x",
        "lengths": lengths,
        "widths": widths,
        "joints": joints,
    }


def hulls(found: Mapping[str, Region]) -> dict[str, Any]:
    """Every published hull as corners and outward triangles, named `Region.count`."""
    arrays: dict[str, Any] = {}
    for name, region in found.items():
        for count, piece in enumerate(region.pieces, start=1):
            corners, faces = skeleton.hull_mesh(piece)
            arrays[f"{name}.{count}.points"] = corners
            arrays[f"{name}.{count}.faces"] = np.array(faces, dtype=np.int64)
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("hulls", type=Path, help="Theropods.zip of Dempsey et al.")
    parser.add_argument("--animal", default="Tyrannosaurus")
    parser.add_argument("--out", type=Path, help="where the numbers are written")
    parser.add_argument("--build", type=Path, help="folder for the hulls themselves")
    args = parser.parse_args()
    lower = args.animal.lower()
    made = args.build or ROOT / "build" / "refit" / lower / VERSION
    out = args.out or made / "skeleton.json"
    found = skeleton.regions(
        skeleton.read_obj(skeleton.member(args.hulls, f"{args.animal}.obj"))
    )
    numbers = {
        "about": ABOUT,
        "animal": args.animal,
        "version": VERSION,
        "source": {
            "archive_sha256": skeleton.THEROPODS_SHA256,
            "file": f"{args.animal}.obj",
            "doi": "10.6084/m9.figshare.27283401.v2",
            "licence": "CC-BY-4.0",
        },
        **measured(found),
    }
    made.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(made / "hulls.npz", **hulls(found))
    out.write_text(dump(tidy(numbers)) + "\n", encoding="utf-8")
    print(f"{args.animal}: {numbers['lengths']['whole']:.2f} m from snout to tail tip")
    for name, value in sorted(numbers["lengths"].items()):
        print(f"  {name}: {value:.3f} m")
    print(json.dumps({"numbers": str(out), "hulls": str(made / 'hulls.npz')}))


if __name__ == "__main__":
    main()
