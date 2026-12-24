"""Estimate a fossil animal's body volume from the published hulls of its bones.

    python -I tools/bodyvolume/fossil.py Theropods.zip scripts.zip

The first archive holds the hulls of Dempsey et al., "Dinosaur Convex Hull
Volumes" (Figshare 27283401 version 2, CC BY 4.0). The second is the
supplementary code of Macaulay et al. 2023, whose table of living birds and
reptiles supplies the rules. Both are read in memory after a checksum test.

Each rule is learned from one group of living animals and applied to the
fossil's hulls. The errors that the same rule made on living animals outside
that group come from the held-out study's results file and are carried
beside each estimate. No animal in the table is near a dinosaur's size.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bodyvolume import artistic, outline, skeleton, source
from bodyvolume.estimate import (
    BODY_NO_TAIL,
    COPIES,
    LOG_FIT,
    MEAN,
    MEDIAN,
    PLAIN_HULL,
    REGIONS,
    Animal,
    Predictor,
    learn,
)
from bodyvolume.holdout import dump, tidy
from bodyvolume.skeleton import Region
from bodyvolume.source import BIRD, CROCODILIAN, LEPIDOSAUR

ROOT = Path(__file__).resolve().parents[2]
HELDOUT = ROOT / "docs" / "body-volume" / "results.json"

# The living groups a rule is learned from. A dinosaur sits between birds and
# crocodilians on the tree, so those two are the bracket.
POOLS = {
    "bird": (BIRD,),
    "crocodilian": (CROCODILIAN,),
    "non_avian": (CROCODILIAN, LEPIDOSAUR),
}
BRACKET = ("bird", "crocodilian")
RULES = (PLAIN_HULL, MEDIAN, MEAN, LOG_FIT)
# Where a group has no such region, the rule comes from this group instead.
# Birds have no tail hull in the table. Dempsey et al. 2025 give every
# dinosaur but one the tail of the non-avian sauropsids, and so does this.
BORROW_FROM = "non_avian"
# The held-out designs that applied a group's rules to animals outside it.
OUTSIDE = {
    "bird": ("crocodilian_from_bird", "lepidosaur_from_bird"),
    "crocodilian": ("bird_from_crocodilian", "lepidosaur_from_crocodilian"),
    "non_avian": ("bird_from_non_avian",),
}
# Ways to turn a region's published parts into the hull volumes a rule takes.
ONE_HULL, EACH_PIECE, AS_GIVEN = "one_hull", "each_piece", "as_given"
WAYS = (EACH_PIECE, ONE_HULL, AS_GIVEN)
# The way the dataset's authors use, and the one drawn and carried forward.
PRIMARY = EACH_PIECE
# Densities in kilograms per cubic metre, from Macaulay et al. 2023 and used
# again by Dempsey et al. 2025. Neck and torso are lighter for the airways.
DENSITY = {"Neck": 800.0, "Torso": 850.0}
SOLID = 1000.0
# Regions Dempsey et al. 2025 do not let fall below their hulls, because the
# hull already lies close to the body there.
FLOORED = ("Neck", "MT")

ABOUT = {
    "units": "cubic metres; one side only for the paired limbs unless a row says"
    " whole body",
    "primary": "the way of cutting that the drawings and the implied volumes use",
    "each_piece": "the rule applied to the hull of each separate published surface,"
    " then summed",
    "one_hull": "one convex hull round every published part of the region",
    "as_given": "the rule applied to the volume the published surfaces enclose",
    "mass_kg": "whole body, with the neck at 800, the torso at 850 and every other"
    " region at 1000 kilograms per cubic metre",
    "mass_kg_floored": "the same, with the neck and the metatarsus never smaller"
    " than their hulls, as Dempsey et al. 2025 do",
    "borrowed": "regions the group lacks in the table, taken from the non-avian rule",
    "implied": "the estimate divided by 1 + error, for the median error of the same"
    " rule on living animals outside the donor group and then for the errors that"
    " give the lowest and the highest volume, whole body without tail",
    "reach": "the fossil's hull divided by the largest hull of that region among"
    " the donors",
}


def learned(
    pool: Sequence[Animal], spare: Sequence[Animal], rule: str
) -> tuple[dict[str, Predictor], list[str]]:
    """One rule for every region, and the regions that had to be borrowed."""
    predict: dict[str, Predictor] = {}
    borrowed = []
    for region in REGIONS:
        found = learn(rule, pool, region)
        if found is None:
            found = learn(rule, spare, region)
            if found is not None:
                borrowed.append(region)
        if found is not None:
            predict[region] = found[0]
    return predict, borrowed


def volumes_in(found: Mapping[str, Region], way: str) -> dict[str, list[float]]:
    """The hull volumes a rule is applied to in each region, for one way of cutting."""
    out = {}
    for name, region in found.items():
        if way == ONE_HULL:
            out[name] = [region.one_hull]
        elif way == AS_GIVEN:
            out[name] = [region.as_given]
        else:
            out[name] = [skeleton.hull_volume(piece) for piece in region.pieces]
    return out


def floored(
    volumes: Mapping[str, float], hulls: Mapping[str, Sequence[float]]
) -> dict[str, float]:
    """The estimates with some regions held at their hull volume or more."""
    return {
        region: max(volume, sum(hulls[region])) if region in FLOORED else volume
        for region, volume in volumes.items()
    }


def mass(volumes: Mapping[str, float]) -> float:
    """Whole-body mass in kilograms from one-sided region volumes."""
    return sum(
        volume * COPIES[region] * DENSITY.get(region, SOLID)
        for region, volume in volumes.items()
    )


def estimate(
    hulls: Mapping[str, Sequence[float]], predict: Mapping[str, Predictor]
) -> dict[str, float]:
    """Each region's estimate, one side, summed over the hulls it was cut into."""
    missing = [region for region in hulls if region not in predict]
    if missing:
        raise ValueError(f"no rule for {', '.join(missing)}")
    return {
        region: sum(predict[region](volume) for volume in volumes if volume > 0)
        for region, volumes in hulls.items()
    }


def implied(volume: float, signed: Sequence[float]) -> list[float]:
    """Volume if the estimate is off by the median, largest and smallest error."""
    median, low, high = signed
    return [volume / (1 + error / 100) for error in (median, high, low)]


def reach(found: Mapping[str, Region], pool: Sequence[Animal]) -> dict[str, Any]:
    out = {}
    for name, region in found.items():
        have = [(animal.hull[name], animal.name) for animal in pool if animal.has(name)]
        if have:
            largest, who = max(have)
            out[name] = {
                "largest_donor_hull": largest,
                "donor": who,
                "times_larger": region.one_hull / largest,
            }
    return out


def build(hulls: Path, animal: str, archive: Path, heldout: Path) -> dict[str, Any]:
    """Every number of the estimate, rounded for the file."""
    parts = skeleton.read_obj(skeleton.member(hulls, f"{animal}.obj"))
    found = skeleton.regions(parts)
    table = source.table(archive)
    tested = json.loads(heldout.read_text(encoding="utf-8"))
    if tested["source"]["archive_sha256"] != source.SHA256:
        raise ValueError("the held-out results were made from a different table")
    everything = skeleton.points_of(parts)
    spare = table.group(*POOLS[BORROW_FROM])
    results: dict[str, Any] = {
        "about": ABOUT,
        "animal": animal,
        "primary": PRIMARY,
        "source": {
            "hulls": {
                "archive_sha256": skeleton.THEROPODS_SHA256,
                "file": f"{animal}.obj",
                "doi": "10.6084/m9.figshare.27283401.v2",
                "licence": "CC-BY-4.0",
            },
            "rules": {
                "archive_sha256": source.SHA256,
                "doi": "10.1038/s41467-023-37317-y",
                "licence": "CC-BY-4.0",
            },
            "heldout_sha256": hashlib.sha256(heldout.read_bytes()).hexdigest(),
        },
        "extent_m": (everything.max(axis=0) - everything.min(axis=0)).tolist(),
        "regions": {
            name: {
                "parts": list(region.parts),
                "copies": COPIES[name],
                "pieces": len(region.pieces),
                EACH_PIECE: region.each_piece,
                ONE_HULL: region.one_hull,
                AS_GIVEN: region.as_given,
            }
            for name, region in found.items()
        },
        "hull_whole_body": {
            way: skeleton.whole(
                {name: sum(v) for name, v in volumes_in(found, way).items()}
            )
            for way in WAYS
        },
        "hull_mass_kg": {
            way: mass({name: sum(v) for name, v in volumes_in(found, way).items()})
            for way in WAYS
        },
        "estimates": {},
        "reach": {},
    }
    for pool, groups in POOLS.items():
        donors = table.group(*groups)
        results["reach"][pool] = reach(found, donors)
        results["estimates"][pool] = {}
        for rule in RULES:
            predict, borrowed = learned(donors, spare, rule)
            row: dict[str, Any] = {"borrowed": [] if rule == PLAIN_HULL else borrowed}
            for way in WAYS:
                given = volumes_in(found, way)
                volumes = estimate(given, predict)
                row[way] = {
                    "regions": volumes,
                    "body": skeleton.whole(volumes),
                    "body_without_tail": skeleton.whole(volumes, ("Tail",)),
                    "mass_kg": mass(volumes),
                    "mass_kg_floored": mass(floored(volumes, given)),
                }
            if rule != PLAIN_HULL:
                row["implied_body_without_tail"] = {
                    design: {
                        "n": cell["n"],
                        "signed_error": cell["signed"],
                        "volume": implied(
                            row[PRIMARY]["body_without_tail"], cell["signed"]
                        ),
                    }
                    for design in OUTSIDE[pool]
                    if (cell := tested["holdouts"][design]["cells"][BODY_NO_TAIL][rule])
                }
            results["estimates"][pool][rule] = row
    tidied: dict[str, Any] = tidy(results)
    return tidied


def shapes(hulls: Path, animal: str, results: Mapping[str, Any]) -> dict[str, Any]:
    """The bone hulls and the expanded shape of each bracket group, median rule.

    Every region is a list of pieces. Each piece is widened by its region's
    ratio of estimate to hull, about its own centre, keeping the region's
    long axis.
    """
    found = skeleton.regions(skeleton.read_obj(skeleton.member(hulls, f"{animal}.obj")))
    out: dict[str, Any] = {"bones": {name: list(r.pieces) for name, r in found.items()}}
    for pool in BRACKET:
        volumes = results["estimates"][pool][MEDIAN][PRIMARY]["regions"]
        out[pool] = {
            name: [
                skeleton.expand(
                    piece,
                    volumes[name] / region.each_piece,
                    skeleton.long_axis(region.points),
                )
                for piece in region.pieces
            ]
            for name, region in found.items()
        }
    return out


def curves(drawn: Mapping[str, Any], stations: int = 240) -> dict[str, Any]:
    """Cross-sectional area along the body for each set of shapes, tail tip first.

    Both limbs are counted. Hulls that overlap are counted twice, as they are
    in the volumes.
    """
    bones = np.vstack([piece for parts in drawn["bones"].values() for piece in parts])
    low, high = float(bones[:, 0].min()), float(bones[:, 0].max())
    edges = np.linspace(low, high, stations + 1)
    middle = (edges[:-1] + edges[1:]) / 2
    out: dict[str, Any] = {}
    for name, regions in drawn.items():
        area = np.zeros(stations)
        for region, parts in regions.items():
            for points in parts:
                corners, faces = skeleton.hull_mesh(points)
                area += COPIES[region] * skeleton.section_areas(
                    corners, faces, 0, middle
                )
        out[name] = (middle - low, area)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("hulls", type=Path, help="Theropods.zip of Dempsey et al.")
    parser.add_argument("archive", type=Path, help="Macaulay et al. code ZIP")
    parser.add_argument("--animal", default="Tyrannosaurus")
    parser.add_argument("--heldout", type=Path, default=HELDOUT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shapes", type=Path, help="folder for the 3D hulls as OBJ")
    parser.add_argument("--model", type=Path, help="a finished glTF model to compare")
    args = parser.parse_args()
    out = args.out or ROOT / "docs" / "body-volume" / args.animal.lower()
    results = build(args.hulls, args.animal, args.archive, args.heldout)
    drawn = shapes(args.hulls, args.animal, results)
    along = curves(drawn)
    seen: dict[str, Any] = {}
    if args.model:
        model = artistic.read(args.model)
        found = skeleton.regions(
            skeleton.read_obj(skeleton.member(args.hulls, f"{args.animal}.obj"))
        )
        results["model"] = tidy(
            {
                "file": args.model.name,
                "drawn_at": artistic.DRAWN_AT,
                **artistic.compare(model, found, results["extent_m"][0]),
            }
        )
        scale = results["model"]["anchors"][artistic.DRAWN_AT]["scale"]
        along["model"] = artistic.profile(model, scale)
        # The hip is taken as the top of the thigh hull, on the midline.
        hip = artistic.above(found["Thigh"].points) * np.array([1.0, 1.0, 0.0])
        seen = {
            title: artistic.placed(
                artistic.contours(model, axis), scale, artistic.hips(model), hip
            )
            for title, axis in (("Side", 0), ("From above", 1))
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(dump(results) + "\n", encoding="utf-8")
    (out / "outline.svg").write_text(
        outline.figure(results, drawn, seen), encoding="utf-8"
    )
    (out / "along-the-body.svg").write_text(
        outline.profile(results, along), encoding="utf-8"
    )
    if args.shapes:
        args.shapes.mkdir(parents=True, exist_ok=True)
        for name, regions in drawn.items():
            both = {}
            for region, parts in regions.items():
                for count, points in enumerate(parts, start=1):
                    both[f"{region}.{count}"] = points
                    if COPIES[region] == 2:
                        both[f"{region}.{count}.other"] = skeleton.mirrored(points)
            (args.shapes / f"{args.animal.lower()}-{name}.obj").write_text(
                skeleton.obj_text(both), encoding="utf-8"
            )
    print(f"{args.animal}: hull {results['hull_whole_body'][PRIMARY]:.2f} m3")
    for pool in POOLS:
        row = results["estimates"][pool][MEDIAN][PRIMARY]
        print(
            f"  {pool} factors: {row['body']:.2f} m3,"
            f" without tail {row['body_without_tail']:.2f} m3,"
            f" {row['mass_kg']:.0f} kg"
        )


if __name__ == "__main__":
    main()
