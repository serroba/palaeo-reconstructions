"""Plan a body study: a solid lofted round each region of a fossil's bone hulls.

    python -I tools/bodyvolume/study.py Theropods.zip scripts.zip

The archives are the ones `fossil.py` reads, with the same checksum tests.
The plan holds one closed solid for each body region and three shapes of
it. "Bones only" is the tightest solid of rings round the region's hulls.
The other two scale every ring of the region about its own centre until the
solid holds the volume that the median ratio of living birds, or of living
crocodilians, gives the region. Hands and feet stay as their separate hulls,
widened as the published rule widens them.

`plan.json` and `plan.npz` go under `build/` for `tools/body_study.py` to
build in Blender. `envelope.json` holds the numbers alone.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bodyvolume import envelope, fossil, skeleton, source, surface
from bodyvolume.estimate import COPIES, MEDIAN
from bodyvolume.holdout import dump, tidy
from bodyvolume.skeleton import Region

ROOT = Path(__file__).resolve().parents[2]
VERSION = "envelope-v1"
# The first shape is the one the others are scaled from.
BONES = "bones"
TITLES = {
    BONES: "Bones only",
    "bird": "Bird factors",
    "crocodilian": "Crocodilian factors",
}
AXES = "xyz"

ABOUT = {
    "units": "cubic metres; one side only for the paired limbs unless a row says"
    " whole body",
    "bones": "the tightest solid of rings round the region's published hulls",
    "bird": "each region scaled to the volume the median ratio of living birds"
    " gives it, the tail from the non-avian sauropsids",
    "crocodilian": "each region scaled to the volume the median ratio of living"
    " crocodilians gives it",
    "lofted_along": "the axis the region's rings are set along, or null where the"
    " region stays as its separate published hulls",
    "hull": "the published hulls of the region, each separate surface on its own",
    "target": "the volume the shape was scaled to hold",
    "volume": "the volume the solid holds, measured on its triangles",
    "scale": "how far every ring is scaled about its own centre; for hands and"
    " feet, how far each hull is widened about its centre of volume",
    "bones_outside_mm": "the farthest a corner of a bone hull lies outside the"
    " solid, in millimetres; null where it was not measured",
    "whole_body": "every region summed, paired limbs twice, with solids that pass"
    " through one another counted in full",
}


def targets(
    found: Mapping[str, Region], table: source.Table
) -> dict[str, dict[str, float]]:
    """The volume each bracket group's median ratio gives every region, one side."""
    spare = table.group(*fossil.POOLS[fossil.BORROW_FROM])
    given = fossil.volumes_in(found, fossil.PRIMARY)
    out = {}
    for pool in fossil.BRACKET:
        predict, _ = fossil.learned(table.group(*fossil.POOLS[pool]), spare, MEDIAN)
        out[pool] = fossil.estimate(given, predict)
    return out


def build(
    found: Mapping[str, Region],
    wanted: Mapping[str, Mapping[str, float]],
    rings: int = envelope.RINGS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every number of the plan, and every array of it by name."""
    shapes = (BONES, *wanted)
    numbers: dict[str, Any] = {"shapes": list(shapes), "regions": {}}
    arrays: dict[str, Any] = {}
    for region, published in found.items():
        keep = skeleton.long_axis(published.points)
        factor = {
            BONES: 1.0,
            **{s: wanted[s][region] / published.each_piece for s in wanted},
        }
        hulls = [skeleton.hull_mesh(piece) for piece in published.pieces]
        # The published hulls, and each widened as the published rule widens it.
        for count, (corners, faces) in enumerate(hulls, start=1):
            arrays[f"bone.{region}.{count}.faces"] = np.array(faces, dtype=np.int64)
            for shape in shapes:
                arrays[f"bone.{region}.{count}.{shape}"] = (
                    corners
                    if shape == BONES
                    else skeleton.expand(corners, factor[shape], keep)
                )
        about: dict[str, Any] = {
            "lofted_along": None,
            "copies": COPIES[region],
            "pieces": len(published.pieces),
            "rings": None,
            "hull": published.each_piece,
            "target": {shape: wanted[shape][region] for shape in wanted},
            "bones_outside_mm": None,
        }
        if region in envelope.LOOSE:
            # The solid is the published rule itself: every hull on its own.
            starts = np.cumsum([0] + [len(corners) for corners, _ in hulls[:-1]])
            triangles = np.vstack(
                [
                    np.array(each, dtype=np.int64) + start
                    for (_, each), start in zip(hulls, starts, strict=True)
                ]
            )
            arrays[f"skin.{region}.triangles"] = triangles
            for shape in shapes:
                arrays[f"skin.{region}.{shape}"] = np.vstack(
                    [
                        arrays[f"bone.{region}.{count}.{shape}"]
                        for count in range(1, len(hulls) + 1)
                    ]
                )
            scale = {shape: math.sqrt(factor[shape]) for shape in shapes}
            drawn = triangles.tolist()
        else:
            body = envelope.loft(published.pieces, keep, rings)
            bones = np.vstack([corners for corners, _ in hulls])
            scale = {
                BONES: 1.0,
                **{s: envelope.fitted(body, wanted[s][region]) for s in wanted},
            }
            for shape in shapes:
                arrays[f"skin.{region}.{shape}"] = envelope.shaped(body, scale[shape])
            arrays[f"skin.{region}.sides"] = np.array(body.sides, dtype=np.int64)
            arrays[f"skin.{region}.caps"] = np.array(body.caps, dtype=np.int64)
            drawn = body.faces
            about["lofted_along"] = AXES[body.axis]
            about["rings"] = len(body.stations)
            about["bones_outside_mm"] = {
                shape: float(
                    envelope.outside(
                        body, arrays[f"skin.{region}.{shape}"], bones
                    ).max()
                )
                * 1e3
                for shape in shapes
            }
        about["scale"] = scale
        about["volume"] = {
            shape: surface.enclosed(arrays[f"skin.{region}.{shape}"], drawn)
            for shape in shapes
        }
        numbers["regions"][region] = about
    numbers["whole_body"] = {
        shape: skeleton.whole(
            {name: about["volume"][shape] for name, about in numbers["regions"].items()}
        )
        for shape in shapes
    }
    numbers["hull_whole_body"] = skeleton.whole(
        {region: published.each_piece for region, published in found.items()}
    )
    numbers["target_whole_body"] = {
        shape: skeleton.whole(wanted[shape]) for shape in wanted
    }
    return numbers, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("hulls", type=Path, help="Theropods.zip of Dempsey et al.")
    parser.add_argument("archive", type=Path, help="Macaulay et al. code ZIP")
    parser.add_argument("--animal", default="Tyrannosaurus")
    parser.add_argument("--out", type=Path, help="folder for the numbers and views")
    parser.add_argument("--build", type=Path, help="folder for the plan and the study")
    args = parser.parse_args()
    lower = args.animal.lower()
    out = args.out or ROOT / "docs" / "body-volume" / lower / VERSION
    made = args.build or ROOT / "build" / "body-volume" / lower / VERSION
    found = skeleton.regions(
        skeleton.read_obj(skeleton.member(args.hulls, f"{args.animal}.obj"))
    )
    numbers, arrays = build(found, targets(found, source.table(args.archive)))
    plan = {
        "about": ABOUT,
        "animal": args.animal,
        "version": VERSION,
        "source": {
            "hulls": {
                "archive_sha256": skeleton.THEROPODS_SHA256,
                "file": f"{args.animal}.obj",
                "doi": "10.6084/m9.figshare.27283401.v2",
                "licence": "CC-BY-4.0",
            },
            "rules": {
                "archive_sha256": source.SHA256,
                "doi": "10.1038/s41467-023-37317-y",
                "licence": "CC-BY-4.0",
            },
        },
        "settings": {
            "rule": MEDIAN,
            "cut": fossil.PRIMARY,
            "rings_to_start": envelope.RINGS,
            "sides": envelope.CORNERS,
            "near": envelope.NEAR,
            "thin": envelope.THIN,
            "follow": envelope.FOLLOW,
        },
        "titles": {shape: TITLES[shape] for shape in numbers["shapes"]},
        **numbers,
    }
    made.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (made / "plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(made / "plan.npz", **arrays)
    (out / "envelope.json").write_text(dump(tidy(plan)) + "\n", encoding="utf-8")
    print(f"{args.animal}: published hulls {plan['hull_whole_body']:.3f} m3")
    for shape in plan["shapes"]:
        aimed = plan["target_whole_body"].get(shape)
        print(
            f"  {TITLES[shape]}: {plan['whole_body'][shape]:.3f} m3"
            + (f", published estimate {aimed:.3f} m3" if aimed else "")
        )
    for region, about in plan["regions"].items():
        if about["rings"]:
            print(
                f"  {region}: {about['rings']} rings, {about['volume'][BONES]:.4f} m3"
                f" round {about['hull']:.4f} m3 of hull, bones at most"
                f" {about['bones_outside_mm'][BONES]:.2f} mm outside"
            )


if __name__ == "__main__":
    main()
