"""Test hull-times-factor body volume estimates on animals held out of the fit.

Run from the repository root with the supplementary code archive of
Macaulay et al. (2023) and, for the preset comparison, an installed MuSkeMo:

    python -I tools/bodyvolume/holdout.py ARCHIVE --muskemo ADDON_FOLDER

Writes `results.json` and `error-by-region.svg` under `docs/body-volume/`.
`--tables` also prints the review's tables as Markdown. Neither the archive
nor the add-on is unpacked, imported or run.
"""

import argparse
import dataclasses
import json
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# Python runs isolated (-I), so the script's own folder is not on the path.
sys.path.insert(0, str(ROOT / "tools"))
from bodyvolume import chart, estimate, report, source
from bodyvolume.estimate import (
    BODY,
    BODY_NO_TAIL,
    MEDIAN,
    MEDIAN_FLOORED,
    Animal,
    Outcome,
    Tree,
)
from bodyvolume.source import BIRD, CROCODILIAN, LEPIDOSAUR, Presets, Table

NON_AVIAN = (CROCODILIAN, LEPIDOSAUR)
# Test group, then the groups its rules are learned from.
DESIGNS = (
    (BIRD, (BIRD,)),
    (CROCODILIAN, (CROCODILIAN,)),
    (LEPIDOSAUR, (LEPIDOSAUR,)),
    (CROCODILIAN, NON_AVIAN),
    (LEPIDOSAUR, NON_AVIAN),
    (CROCODILIAN, (BIRD,)),
    (BIRD, (CROCODILIAN,)),
    (BIRD, NON_AVIAN),
    (CROCODILIAN, (LEPIDOSAUR,)),
    (LEPIDOSAUR, (CROCODILIAN,)),
    (LEPIDOSAUR, (BIRD,)),
    (BIRD, (LEPIDOSAUR,)),
)
FIRST_STUDY = ROOT / "docs" / "alligator" / "metrics.json"
TEST_ANIMAL = "Alligator_mississippiensis"
# Whole bodies to place against the table's size range, in cubic metres.
# At the density of water they weigh 1, 5 and 10 tonnes.
NOMINAL_BODIES = (1.0, 5.0, 10.0)

ABOUT = {
    "errors": "signed and absolute are [median, least, greatest] in percent of the"
    " measured skin volume; negative is too small",
    "donors": "fewest and most animals a rule was learned from",
    "worst": "the animal with the greatest absolute error",
    "rules": {
        estimate.PLAIN_HULL: "the hull's own volume, factor 1",
        estimate.MEDIAN: "hull times the donors' median skin-to-hull ratio",
        estimate.MEDIAN_FLOORED: "the same, with the factor never under 1; listed"
        " only where the floor changed an estimate",
        estimate.MEAN: "hull times the donors' mean ratio, the recipe of MuSkeMo's"
        " arithmetic presets",
        estimate.LOG_FIT: "line of log10 skin on log10 hull volume by ordinary"
        " least squares, the paper's OLS model and the recipe of MuSkeMo's"
        " logarithmic presets",
        estimate.LOG_FIT_TREE: "the same line fitted along the paper's tree with"
        " Pagel's lambda, written for this study and not checked against the"
        " paper's R output",
    },
    "bodies": "a whole body is the sum of its regions with each limb region counted"
    " twice; it is listed without the tail too, because birds have no tail region",
    "volumes": "cubic metres",
    "intervals": "95 % by ordinary least squares, which treats related animals as"
    " independent and so is too narrow",
    "nominal_bodies": "placed against the largest animal of each group that has"
    " every region listed; the multiplier is what the group's own trend, anywhere"
    " in its interval, would do to the whole-body ratio over that gap, and is not"
    " an estimate for any animal",
}


def pool_name(groups: Sequence[str]) -> str:
    return "non_avian" if tuple(groups) == NON_AVIAN else "+".join(groups)


def tidy(value: Any) -> Any:
    """Round every float to four significant figures, for a stable file."""
    if isinstance(value, float):
        return float(f"{value:.4g}")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tidy(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(item) for item in value]
    return value


def dump(value: Any, depth: int = 0) -> str:
    """JSON with one line per innermost record, so a cell reads as a row."""
    if isinstance(value, dict) and any(isinstance(v, dict) for v in value.values()):
        pad = " " * (depth + 1)
        rows = (f"{pad}{json.dumps(k)}: {dump(v, depth + 1)}" for k, v in value.items())
        return "{\n" + ",\n".join(rows) + "\n" + " " * depth + "}"
    return json.dumps(value, ensure_ascii=False)


def cells(
    scored: dict[str, dict[str, list[Outcome]]] | dict[str, list[Outcome]],
) -> dict[str, Any]:
    """Summaries by region, with nothing listed twice.

    A group without a tail region has one whole body, not two. The floored
    rule is listed only where the floor changed an estimate. A fixed preset
    has no donors to count.
    """
    out: dict[str, Any] = {}
    for label, found in scored.items():
        if label == BODY and "Tail" not in scored:
            continue
        if isinstance(found, dict):
            rules = {rule: estimate.summarise(o) for rule, o in found.items()}
            if rules.get(MEDIAN_FLOORED) == rules.get(MEDIAN):
                rules.pop(MEDIAN_FLOORED, None)
            out[label] = rules
        else:
            out[label] = estimate.summarise(found)
            out[label].pop("donors", None)
    return out


def factors(found: Table) -> dict[str, Any]:
    """Skin ÷ hull by region in each donor pool: what a rule has to work with."""
    pools = {**{group: (group,) for group in source.GROUPS}, "non_avian": NON_AVIAN}
    out: dict[str, Any] = {}
    for name, groups in pools.items():
        animals = found.group(*groups)
        out[name] = {}
        for region in estimate.parts_of(animals):
            ratios = [a.skin[region] / a.hull[region] for a in animals if a.has(region)]
            out[name][region] = {
                "n": len(ratios),
                "median": statistics.median(ratios),
                "mean": statistics.fmean(ratios),
                "range": [min(ratios), max(ratios)],
            }
    return out


def relatives(found: Table, tree: Tree) -> dict[str, Any]:
    """How long ago each animal parted from its nearest relative in its group.

    Leaving one animal out is an easier test the nearer the relatives that
    stay in. Times are the tree's branch lengths.
    """
    out: dict[str, Any] = {
        "unit": "the published tree's branch lengths, which fit million years:"
        " its root is 280 above the tips"
    }
    first = {}
    for group in source.GROUPS:
        names = [a.name for a in found.group(group) if a.name in tree]
        nearest = [
            min(tree.apart(name, other) for other in names if other != name)
            for name in names
        ]
        out[group] = {
            "n": len(names),
            "nearest_in_group": [
                statistics.median(nearest),
                min(nearest),
                max(nearest),
            ],
        }
        first[group] = names[0]
    out["bird_from_crocodilian"] = tree.apart(first[BIRD], first[CROCODILIAN])
    out["archosaur_from_lepidosaur"] = tree.apart(first[BIRD], first[LEPIDOSAUR])
    return out


def holdouts(found: Table, tree: Tree) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for test, donors in DESIGNS:
        scored = estimate.holdout(found.group(test), found.group(*donors), tree)
        bodies = [label for label in (BODY, BODY_NO_TAIL) if label in cells(scored)]
        out[f"{test}_from_{pool_name(donors)}"] = {
            "test": test,
            "donors": list(donors),
            "left_out": "one species" if test in donors else "the whole group",
            "cells": cells(scored),
            "median_ratio_by_animal": {
                label: {o.species: o.error for o in scored[label][MEDIAN]}
                for label in bodies
            },
        }
    return out


def reproduction(found: Table) -> dict[str, Any]:
    """Recompute the first alligator study's factors and total from the table.

    The same study measured the alligator's hull and skin meshes in cubic
    millimetres. Table volume ÷ mesh volume near 1e-9 for every region says
    the table is in cubic metres and lists one limb of each pair.
    """
    earlier = json.loads(FIRST_STUDY.read_text(encoding="utf-8"))
    donors = [a for a in found.animals if a.name in earlier["donors"]]
    alligator = next(a for a in found.animals if a.name == TEST_ANIMAL)
    factors: dict[str, Any] = {}
    gap = 0.0
    counts_match = len(donors) == len(earlier["donors"])
    predict = {}
    for region, then in sorted(earlier["factors"].items()):
        use = [d for d in donors if d.has(region)]
        median = statistics.median(d.skin[region] / d.hull[region] for d in use)
        gap = max(gap, abs(median - then["median"]))
        counts_match = counts_match and len(use) == then["n"]
        factors[region] = {"n": len(use), "median": median, "then": then["median"]}
        predict[region] = estimate.factor(max(1.0, median))
    total = estimate.score(alligator, predict, estimate.parts_of([alligator]))[BODY]
    meshes = {
        kind: [
            1e9 * volumes[region] / earlier["regions"][region][key]
            for region in sorted(volumes)
        ]
        for kind, key, volumes in (
            ("skin", "ct", alligator.skin),
            ("hull", "hull", alligator.hull),
        )
    }
    return {
        "donors": sorted(d.name for d in donors),
        "donor_counts_match": counts_match,
        "largest_difference_in_median": gap,
        "factors": factors,
        "total_error_percent": {
            "from_the_table": total,
            "first_study_from_meshes": earlier["regions"]["Sum"]["error_pct"],
        },
        "table_m3_over_mesh_mm3_times_1e9": {
            kind: [min(ratios), max(ratios)] for kind, ratios in meshes.items()
        },
    }


def table_notes(found: Table) -> dict[str, Any]:
    """What the table holds and where its own totals disagree with its parts."""
    missing = {
        a.name: [r for r in estimate.parts_of(found.group(a.group)) if not a.has(r)]
        for a in found.animals
    }
    density = [
        mass / found.listed[name]["skin"]
        for name, mass in found.mass_kg.items()
        if "skin" in found.listed[name]
    ]
    torso = {}
    for group in source.GROUPS:
        parts = estimate.parts_of(found.group(group))
        bodies = [(a, estimate.body_volume(a, parts)) for a in found.group(group)]
        shares = [a.skin["Torso"] / body for a, body in bodies if body is not None]
        torso[group] = [statistics.median(shares), min(shares), max(shares)]
    return {
        "species": {g: len(found.group(g)) for g in source.GROUPS},
        "regions": {g: list(estimate.parts_of(found.group(g))) for g in source.GROUPS},
        "missing_regions": {name: gone for name, gone in missing.items() if gone},
        # Why a whole body can look right while its limbs are far off.
        "torso_share_of_whole_body_skin_volume": torso,
        "combined_table_repeats_group_tables": found.agrees_with_combined_table,
        "listed_totals_against_parts": source.total_checks(found),
        # The table gives no units. A density near water's says kg and m3.
        "bird_mass_over_listed_skin_volume": [
            statistics.median(density),
            min(density),
            max(density),
        ],
    }


def extremes(sized: Sequence[tuple[float | None, str]]) -> dict[str, Any]:
    """The smallest and largest of the animals that have a size."""
    known = sorted((v, name) for v, name in sized if v is not None)
    return {"n": len(known), "smallest": list(known[0]), "largest": list(known[-1])}


def size(found: Table) -> dict[str, Any]:
    """Size trends within each group, and how far outside a large body lies."""
    groups: dict[str, Any] = {}
    for group in source.GROUPS:
        animals = found.group(group)
        parts = estimate.parts_of(animals)
        bodies = extremes([(estimate.body_volume(a, parts), a.name) for a in animals])
        trends = estimate.size_trends(animals)
        if "Tail" not in parts:
            del trends[BODY]
        whole = trends[BODY_NO_TAIL]
        assert whole is not None
        beyond = []
        for volume in NOMINAL_BODIES:
            far = math.log10(volume / bodies["largest"][0])
            beyond.append(
                {
                    "volume_m3": volume,
                    "times_the_largest_body": volume / bodies["largest"][0],
                    "powers_of_ten_beyond": far,
                    # Not a forecast. It is how much the group's own trend,
                    # anywhere in its interval, would change the ratio if the
                    # body kept its proportions.
                    "ratio_multiplier_if_trend_held": [
                        10 ** (edge * far) for edge in whole.interval
                    ],
                }
            )
        groups[group] = {
            "n": len(animals),
            "body_volume_m3": bodies,
            "axial_volume_m3": extremes(
                [(estimate.axial_volume(a), a.name) for a in animals]
            ),
            "ratio_against_body_size": trends,
            "skin_against_hull": estimate.exponents(animals),
            "nominal_bodies": beyond,
        }
    sizes = [
        group["body_volume_m3"][end][0]
        for group in groups.values()
        for end in ("smallest", "largest")
    ]
    return {
        "body_size": "head + neck + torso skin volume, which every animal has;"
        " slopes are of log10 ratio on log10 size",
        "table_spans_powers_of_ten": math.log10(max(sizes) / min(sizes)),
        "groups": groups,
    }


def _mean_factors(animals: Sequence[Animal]) -> dict[str, float]:
    out = {}
    for region in estimate.parts_of(animals):
        use = [a for a in animals if a.has(region)]
        out[region] = statistics.fmean(a.skin[region] / a.hull[region] for a in use)
    return out


def _lines(animals: Sequence[Animal]) -> dict[str, tuple[float, float]]:
    return {
        region: (fitted.intercept, fitted.slope)
        for region, fitted in estimate.exponents(animals).items()
        if fitted is not None
    }


def rederive(found: Table, tree: Tree, shipped: Presets) -> dict[str, Any]:
    """Find the recipe on the table that gives each shipped preset.

    Each region of a preset is matched to the nearest candidate. Factors are
    compared as they are and lines by the larger gap of intercept and slope.
    """
    birds, others = found.group(BIRD), found.group(*NON_AVIAN)
    in_tree = [a for a in birds if a.name in tree]
    bird_mean, other_mean = _mean_factors(birds), _mean_factors(others)
    factors = {
        f"mean ratio of the {len(birds)} birds": bird_mean,
        f"mean ratio of the {len(others)} non-avian sauropsids": other_mean,
        "mean of those two means": {
            r: (bird_mean[r] + k) / 2 for r, k in other_mean.items() if r in bird_mean
        },
    }
    lines = {
        f"log fit to the {len(in_tree)} birds in the authors' tree": _lines(in_tree),
        f"log fit to all {len(birds)} birds": _lines(birds),
        f"log fit to the {len(others)} non-avian sauropsids": _lines(others),
    }
    out: dict[str, Any] = {}
    for name, preset in shipped.factors.items():
        out[name] = {}
        for region, value in preset.items():
            gaps = {
                recipe: abs(mine[region] - value)
                for recipe, mine in factors.items()
                if region in mine
            }
            recipe = min(gaps, key=lambda r: gaps[r])
            out[name][region] = {
                "shipped": value,
                "recipe": recipe,
                "gap": gaps[recipe],
            }
    for name, line in shipped.lines.items():
        out[name] = {}
        for region, (a, b) in line.items():
            gaps = {
                recipe: max(abs(mine[region][0] - a), abs(mine[region][1] - b))
                for recipe, mine in lines.items()
                if region in mine
            }
            recipe = min(gaps, key=lambda r: gaps[r])
            out[name][region] = {
                "shipped": [a, b],
                "recipe": recipe,
                "gap": gaps[recipe],
            }
    return out


def muskemo(found: Table, tree: Tree, addon: Path) -> dict[str, Any]:
    """Compare the shipped presets with the table, then score them on it.

    A preset has seen a group when that group's animals were in its fit.
    Those scores are reproduction, not prediction.
    """
    shipped = source.presets(addon)
    applied: dict[str, Any] = {}
    for name in (*shipped.factors, *shipped.lines):
        predict = shipped.predictors(name)
        seen = {BIRD: "Bird" in name, **dict.fromkeys(NON_AVIAN, "Non-Avian" in name)}
        applied[name] = {
            group: {
                "preset_has_seen_this_group": seen[group],
                "cells": cells(estimate.apply(found.group(group), predict)),
            }
            for group in source.GROUPS
        }
    return {
        "version": shipped.version,
        "presets_sha256": shipped.sha256,
        "rederived": rederive(found, tree, shipped),
        "applied": applied,
    }


def build(archive: Path, addon: Path | None = None) -> dict[str, Any]:
    """Every number of the study, rounded for the file."""
    found = source.table(archive)
    tree = estimate.read_newick(found.newick)
    results: dict[str, Any] = {
        "about": ABOUT,
        "source": {
            "archive_sha256": source.SHA256,
            "tables": [source.FOLDER + source.BIRDS, source.FOLDER + source.OTHERS],
            "tree": source.FOLDER + source.TREE,
            "doi": "10.1038/s41467-023-37317-y",
            "data_doi": "10.17638/datacat.liverpool.ac.uk/2164",
            "licence": "CC-BY-4.0",
        },
        "table": table_notes(found),
        "reproduction": reproduction(found),
        "factors": factors(found),
        "relatives": relatives(found, tree),
        "holdouts": holdouts(found, tree),
        "size": size(found),
    }
    if addon is not None:
        results["muskemo"] = muskemo(found, tree, addon)
    tidied: dict[str, Any] = tidy(results)
    return tidied


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="supplementary code ZIP")
    parser.add_argument("--muskemo", type=Path, help="installed MuSkeMo folder")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "body-volume")
    parser.add_argument("--tables", action="store_true", help="print Markdown tables")
    args = parser.parse_args()
    results = build(args.archive, args.muskemo)
    then = results["reproduction"]
    if then["largest_difference_in_median"] > 1e-9 or not then["donor_counts_match"]:
        raise SystemExit("the first study's six-donor factors were not reproduced")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(dump(results) + "\n", encoding="utf-8")
    (args.out / "error-by-region.svg").write_text(
        chart.figure(results), encoding="utf-8"
    )
    if args.tables:
        print(report.tables(results))
        return
    print(
        "Six-donor medians differ from the first study by at most"
        f" {then['largest_difference_in_median']:g}"
    )
    for name, design in results["holdouts"].items():
        cell = design["cells"][BODY_NO_TAIL][MEDIAN]
        print(
            f"{name}: body without tail, median ratio, n {cell['n']},"
            f" median absolute error {cell['absolute'][0]:.1f} %"
        )


if __name__ == "__main__":
    main()
