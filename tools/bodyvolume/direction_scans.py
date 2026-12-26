"""By direction, skin against bone hull in several scanned animals, with a fossil's refit beside them.

The first study measured one alligator (`direction.py`). This one reads
any of the animals `direction.SCANS` describes from the same published
record, each from its own archive, and sets them side by side: what
every one of them shows is worth more than what one does.

Each region is also measured a second time in finer slabs, and where the
bones lie in the skin a third time with every slab stood upright, so
that a reader can see how much an answer hangs on those choices.

The fossil's animals are not measured again. Their numbers are copied
from the first study's saved results, with that file's checksum, so this
study needs neither Blender nor the Blender study.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bodyvolume import direction, source

# The animals of the first study that are set beside the scans, and what is kept of each region.
BESIDE = ("original", "knees")
KEPT = ("slabs", "bones_placed_in_skin", "wide", "tall", "above", "below", "outline_volume", "thirds", "hull_length_m", "outlines", "by_share")
KINDS = ("wide", "tall", "above", "below")


def together(scans: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """For each region and ratio, the least and the most of the scanned animals' middle values, and whose they are."""
    out: dict[str, Any] = {}
    for key, scan in scans.items():
        for name, found in scan["regions"].items():
            for kind in KINDS:
                if kind in found:
                    out.setdefault(name, {}).setdefault(kind, []).append((float(found[kind]["median"]), key))
    return {
        name: {
            kind: {"least": min(held)[0], "most": max(held)[0], "animals": [key for _, key in sorted(held)]}
            for kind, held in kinds.items()
        }
        for name, kinds in out.items()
    }


def beside(first: Path, keys: Sequence[str] = BESIDE) -> tuple[dict[str, Any], dict[str, Any]]:
    """Some animals of the first study's saved results, and where they were read from."""
    data = first.read_bytes()
    saved = json.loads(data.decode("utf-8"))
    animals = {
        key: {
            "label": saved["animals"][key]["label"],
            "regions": {
                name: {kept: found[kept] for kept in KEPT if kept in found}
                for name, found in saved["animals"][key]["regions"].items()
            },
        }
        for key in keys
    }
    return animals, {"file": first.name, "sha256": hashlib.sha256(data).hexdigest(), "study": saved.get("study", {})}


def build(scans: Mapping[str, Path], tables: Path | None, first: Path | None, work: Path | None) -> dict[str, Any]:
    """Everything the second study holds: each scanned animal, what they show together, and the fossil beside them."""
    table = None if tables is None else source.table(tables)
    results: dict[str, Any] = {
        "about": {
            "wide": "the skin's width in a slab over the width of the hull of its bones there",
            "tall": "the skin's height in a slab over the hull's",
            "above": "how far the skin reaches above the middle of the hull's outline over how far the hull does. Only where the bones are placed in the skin",
            "below": "the same, below",
            "outline_volume": "the space inside the skin's outlines over the space inside the hull's. An outline has no hollows",
            "along": "a slab's middle as a share of the hull's length, 0 at the tail end and 1 at the head end",
            "thirds": "the middle value of each ratio in the third of the region nearest the tail, the middle third and the third nearest the head",
            "outlines": "the hull's outline and the skin's in one slab of each third, across then up, with the hull's half-height there as the unit",
            "sides_apart": "the middle slab's difference between the skin's reach to the right and to the left, over their sum",
            "in_finer_slabs": f"the middle value of each ratio with the region cut into {direction.FINER} slabs",
            "stood_upright": "the middle value of each ratio with every slab turned to stand its skin's mirror line upright, and the most any slab was turned. Only where the bones are placed in the skin",
            "together": "for each region and ratio, the least and the most of the scanned animals' middle values, and the animals from least to most",
            "animals": "animals of the first study, copied from its saved results and not measured again",
            "slabs_a_region": direction.SLABS,
            "sides_of_an_outline": direction.SIDES,
        },
        "scans": {},
    }
    for key, path in scans.items():
        scan = direction.SCANS[key]
        found = direction.scanned(path, scan, table, work, tried=True)
        group = None if table is None else next(animal.group for animal in table.animals if animal.name == scan.table)
        results["scans"][key] = {"label": scan.label, "archive": scan.archive, "name_in_the_table": scan.table, "group": group, **found}
    results["together"] = together(results["scans"])
    if table is not None:
        results["tables_sha256"] = source.SHA256
    if first is not None:
        results["animals"], results["animals_from"] = beside(first)
    made: dict[str, Any] = direction.rounded(results)
    return made


def main() -> None:
    from bodyvolume import direction_chart

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--scan", action="append", default=[], metavar="KEY=ARCHIVE", help=f"one of {', '.join(direction.SCANS)} and its archive")
    parser.add_argument("--tables", type=Path, help="Macaulay et al. code ZIP, to check each reading against")
    parser.add_argument("--first", type=Path, help="the first study's results.json, for the fossil's animals")
    parser.add_argument("--work", type=Path, help="folder to keep the archives' surfaces in as arrays")
    parser.add_argument("--out", type=Path, help="folder for results.json and the two pictures")
    parser.add_argument("--verify", action="store_true", help="measure again and compare with the saved numbers")
    args = parser.parse_args()
    scans: dict[str, Path] = {}
    for given in args.scan:
        key, _, path = given.partition("=")
        if key not in direction.SCANS or not path:
            parser.error(f"--scan takes one of {', '.join(direction.SCANS)}, an equals sign and an archive: {given!r}")
        scans[key] = Path(path)
    if not scans:
        parser.error("give at least one --scan")
    results = build(scans, args.tables, args.first, args.work)
    for key, scan in results["scans"].items():
        for name, found in scan["regions"].items():
            print(f"{key} {name}: " + ", ".join(f"{kind} {found[kind]['median']:.2f}" for kind in KINDS if kind in found))
    if args.out is None:
        return
    saved = args.out / "results.json"
    if args.verify:
        apart = direction.differences(json.loads(saved.read_text(encoding="utf-8")), results)
        if apart:
            raise SystemExit("the numbers differ from results.json:\n  " + "\n  ".join(apart[:20]))
        print(f"the numbers agree with {saved}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    saved.write_text(direction.dump(results) + "\n", encoding="utf-8")
    for name, drawn in direction_chart.figures_of_scans(results).items():
        (args.out / name).write_text(drawn, encoding="utf-8")
    print(f"wrote {saved}")


if __name__ == "__main__":
    main()
