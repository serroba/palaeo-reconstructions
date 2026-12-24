"""Print the review's tables as Markdown.

They are read from the dictionary that `holdout.build` returns, so a table
cannot drift from `results.json`. Percentages are whole numbers: these errors
run to tens of percent and the file keeps the decimals.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from bodyvolume.chart import GROUPS, NAMES, POOLS
from bodyvolume.estimate import (
    BODY,
    BODY_NO_TAIL,
    LOG_FIT,
    LOG_FIT_TREE,
    MEAN,
    MEDIAN,
    PLAIN_HULL,
    REGIONS,
)

Results = Mapping[str, Any]
Cell = Mapping[str, Any]

# The hold-outs the review prints region by region. The rest are in the file.
MAIN = (
    "bird_from_bird",
    "crocodilian_from_crocodilian",
    "lepidosaur_from_lepidosaur",
    "crocodilian_from_bird",
    "bird_from_crocodilian",
)
# For each group: its own rule held out, the preset's recipe refitted without
# the test animal, and the shipped preset, which was fitted with it.
RIVALS = {
    "crocodilian": (
        ("crocodilian_from_crocodilian", MEDIAN),
        ("crocodilian_from_non_avian", MEAN),
        "Macaulay 2023 Non-Avian Sauropsid",
    ),
    "bird": (
        ("bird_from_bird", MEDIAN),
        ("bird_from_bird", MEAN),
        "Macaulay 2023 Bird",
    ),
}
NOTHING = {"n": 0}


def whole(value: float) -> str:
    """A whole percentage with a typographic minus, and no sign on zero."""
    text = f"{value:+.0f}".replace("-", "−")
    return "0" if text in ("+0", "−0") else text


def signed(cell: Cell) -> str:
    """Median signed error, then least to greatest, as whole percentages."""
    if not cell["n"]:
        return "–"
    median, least, greatest = (whole(v) for v in cell["signed"])
    return f"{median} ({least} to {greatest})"


def absolute(cell: Cell) -> str:
    """Median absolute error, then least to greatest, as whole percentages."""
    if not cell["n"]:
        return "–"
    median, least, greatest = (f"{v:.0f}" for v in cell["absolute"])
    return f"{median} ({least} to {greatest})"


def table(head: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> str:
    """A Markdown table. Columns after the first `left` are right-aligned."""
    rule = ["---"] * left + ["---:"] * (len(head) - left)
    lines = [head, rule, *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def title(name: str, design: Mapping[str, Any]) -> str:
    """A hold-out in words: who is estimated, from whom, and what is left out."""
    test, pool = name.split("_from_")
    how = "each left out in turn" if design["left_out"] == "one species" else "unseen"
    return f"{GROUPS[test]} from {POOLS[pool]}, {how}"


def rows_of(cells: Mapping[str, Any]) -> list[str]:
    """The whole bodies first, then the regions in body order."""
    return [label for label in (BODY, BODY_NO_TAIL, *REGIONS) if label in cells]


def region_table(design: Mapping[str, Any]) -> str:
    """One hold-out: each region and whole body under two rules and the hull."""
    rows = []
    for label in rows_of(design["cells"]):
        cell = design["cells"][label]
        if not cell[MEDIAN]["n"]:
            continue
        rows.append(
            [
                NAMES[label],
                str(cell[MEDIAN]["n"]),
                signed(cell[PLAIN_HULL]),
                absolute(cell[PLAIN_HULL]),
                signed(cell[MEDIAN]),
                absolute(cell[MEDIAN]),
                signed(cell[LOG_FIT]),
                absolute(cell[LOG_FIT]),
            ]
        )
    head = [
        "Region",
        "n",
        "Plain hull, signed",
        "Plain hull, absolute",
        "Median ratio, signed",
        "Median ratio, absolute",
        "Log fit, signed",
        "Log fit, absolute",
    ]
    return table(head, rows)


def body_table(results: Results, label: str) -> str:
    """Every hold-out's whole-body error under each rule."""
    rows = []
    for name, design in results["holdouts"].items():
        cell = design["cells"].get(label)
        if cell is None or not cell[MEDIAN]["n"]:
            continue
        few, many = cell[MEDIAN]["donors"]
        rows.append(
            [
                title(name, design),
                str(cell[MEDIAN]["n"]),
                str(few) if few == many else f"{few} to {many}",
                signed(cell[PLAIN_HULL]),
                signed(cell[MEDIAN]),
                absolute(cell[MEDIAN]),
                absolute(cell[MEAN]),
                absolute(cell[LOG_FIT]),
                absolute(cell[LOG_FIT_TREE]),
            ]
        )
    head = [
        "Test animals and donors",
        "n",
        "Donors",
        "Plain hull, signed",
        "Median ratio, signed",
        "Median ratio, absolute",
        "Mean ratio, absolute",
        "Log fit, absolute",
        "Tree log fit, absolute",
    ]
    return table(head, rows)


def headline_table(results: Results) -> str:
    """The main hold-outs' whole-body error, without the tail so all compare."""
    rows = []
    for name in MAIN:
        design = results["holdouts"][name]
        cell = design["cells"][BODY_NO_TAIL]
        rows.append(
            [
                title(name, design),
                str(cell[MEDIAN]["n"]),
                signed(cell[PLAIN_HULL]),
                signed(cell[MEDIAN]),
                absolute(cell[MEDIAN]),
            ]
        )
    head = [
        "Whole body without the tail",
        "n",
        "Plain hull, signed",
        "Median ratio, signed",
        "Median ratio, absolute",
    ]
    return table(head, rows)


def animal_table(results: Results, group: str, other: str) -> str:
    """Each animal's whole-body error from its own group and from another."""
    own = results["holdouts"][f"{group}_from_{group}"]["median_ratio_by_animal"]
    far = results["holdouts"][f"{group}_from_{other}"]["median_ratio_by_animal"]
    rows = [
        [
            f"*{animal.replace('_', ' ')}*",
            whole(own[BODY][animal]) if animal in own.get(BODY, {}) else "–",
            whole(own[BODY_NO_TAIL][animal]),
            whole(far[BODY_NO_TAIL][animal]),
        ]
        for animal in sorted(own[BODY_NO_TAIL])
    ]
    head = [
        "Animal",
        f"Whole body, from other {POOLS[group]}",
        f"No tail, from other {POOLS[group]}",
        f"No tail, from {POOLS[other]}",
    ]
    return table(head, rows)


def factor_table(results: Results) -> str:
    """Skin ÷ hull by region: this study's medians beside the shipped presets."""
    pools = results["factors"]
    shipped = {
        name.removeprefix("Macaulay 2023 "): {
            region: found["shipped"] for region, found in regions.items()
        }
        for name, regions in results["muskemo"]["rederived"].items()
        if "Logarithmic" not in name
    }
    rows = []
    for region in REGIONS:
        medians = (
            pools[pool].get(region) for pool in ("crocodilian", "non_avian", "bird")
        )
        row = [NAMES[region]]
        row += [f"{found['median']:.2f}" if found else "–" for found in medians]
        row += [
            f"{preset[region]:.2f}" if region in preset else "–"
            for preset in shipped.values()
        ]
        rows.append(row)
    head = [
        "Region",
        f"Median of {pools['crocodilian']['Torso']['n']} crocodilians",
        f"Median of {pools['non_avian']['Torso']['n']} non-avian sauropsids",
        f"Median of {pools['bird']['Torso']['n']} birds",
        *(f"Preset: {name}" for name in shipped),
    ]
    return table(head, rows)


def recipe_table(results: Results) -> str:
    """The recipe on the paper's table that gives each shipped preset."""
    rows = []
    for name, regions in results["muskemo"]["rederived"].items():
        recipes: dict[str, list[str]] = {}
        for region, found in regions.items():
            recipes.setdefault(found["recipe"], []).append(NAMES[region].lower())
        gap = max(found["gap"] for found in regions.values())
        text = "; ".join(f"{recipe}: {', '.join(r)}" for recipe, r in recipes.items())
        rows.append([name.removeprefix("Macaulay 2023 "), text, f"{gap:.4f}"])
    return table(["Preset", "Recipe that gives it", "Largest gap"], rows, left=2)


def preset_table(results: Results) -> str:
    """Each shipped preset's whole-body error on each group."""
    rows = []
    for name, groups in results["muskemo"]["applied"].items():
        for group, found in groups.items():
            cells = found["cells"]
            label = BODY if cells.get(BODY, NOTHING)["n"] else BODY_NO_TAIL
            rows.append(
                [
                    name.removeprefix("Macaulay 2023 "),
                    GROUPS[group],
                    "yes" if found["preset_has_seen_this_group"] else "no",
                    NAMES[label].lower(),
                    str(cells[label]["n"]),
                    signed(cells[label]),
                    absolute(cells[label]),
                ]
            )
    head = ["Preset", "Applied to", "Fitted to them", "Scored on", "n"]
    return table([*head, "Signed", "Absolute"], rows, left=4)


def rival_table(results: Results, group: str) -> str:
    """This study's rule, the preset's recipe refitted, and the shipped preset."""
    (own, own_rule), (refit, refit_rule), preset = RIVALS[group]
    designs = results["holdouts"]
    shipped = results["muskemo"]["applied"][preset][group]["cells"]
    rows = []
    for label in rows_of(designs[own]["cells"]):
        cells = (
            designs[own]["cells"][label][own_rule],
            designs[refit]["cells"][label][refit_rule],
            shipped.get(label, NOTHING),
        )
        row = [NAMES[label], str(cells[0]["n"])]
        for cell in cells:
            row += [whole(cell["signed"][0]) if cell["n"] else "–", absolute(cell)]
        rows.append(row)
    head = ["Region", "n"]
    for name in (
        f"Median of the other {POOLS[group]}",
        "Preset's recipe without the test animal",
        "Shipped preset, fitted with it",
    ):
        head += [f"{name}, signed", f"{name}, absolute"]
    return table(head, rows)


def percent_per_tenfold(slope: float) -> str:
    """A slope of log10 ratio on log10 size as % change per tenfold size."""
    return whole(100 * (10**slope - 1))


def size_table(results: Results) -> str:
    """How the whole-body ratio changes with size, and which regions stand out."""
    rows = []
    for group, found in results["size"]["groups"].items():
        trends = found["ratio_against_body_size"]
        body = trends[BODY_NO_TAIL]
        apart = [
            f"{NAMES[region].lower()} {percent_per_tenfold(t['slope'])}"
            for region, t in trends.items()
            if t and region in REGIONS and t["interval"][0] * t["interval"][1] > 0
        ]
        sizes = found["axial_volume_m3"]
        low, high = (percent_per_tenfold(edge) for edge in body["interval"])
        rows.append(
            [
                GROUPS[group],
                str(body["n"]),
                f"{1000 * sizes['smallest'][0]:.2g} to {1000 * sizes['largest'][0]:.2g}",
                f"{body['x'][1] - body['x'][0]:.1f}",
                f"{percent_per_tenfold(body['slope'])} ({low} to {high})",
                ", ".join(apart) or "none",
            ]
        )
    head = [
        "Group",
        "n",
        "Head, neck and torso, litres",
        "Powers of ten spanned",
        "Whole-body ratio per tenfold size, %",
        "Regions whose interval excludes no change, %",
    ]
    return table(head, rows)


def reach_table(results: Results) -> str:
    """How far outside the living archosaurs' sizes a large body lies.

    Lepidosaurs are left out: the largest has no tail volume listed, so the
    largest whole lepidosaur is a small one.
    """
    rows = []
    for group in ("bird", "crocodilian"):
        found = results["size"]["groups"][group]
        largest = found["body_volume_m3"]["largest"]
        for body in found["nominal_bodies"]:
            low, high = body["ratio_multiplier_if_trend_held"]
            rows.append(
                [
                    GROUPS[group],
                    f"{1000 * largest[0]:.3g}",
                    f"{body['volume_m3']:g}",
                    f"{body['times_the_largest_body']:.0f}",
                    f"{body['powers_of_ten_beyond']:.1f}",
                    f"{low:.2f} to {high:.2f}",
                ]
            )
    head = [
        "Group",
        "Largest whole body, litres",
        "Body, m³",
        "Times larger",
        "Powers of ten beyond",
        "Ratio multiplier across the gap, if the group's trend held",
    ]
    return table(head, rows)


def tables(results: Results) -> str:
    """Every table of the review, as Markdown under headings."""
    designs = results["holdouts"]
    out = ["### Headline", headline_table(results)]
    out += ["### Whole body without the tail", body_table(results, BODY_NO_TAIL)]
    out += ["### Whole body with the tail", body_table(results, BODY)]
    for name in MAIN:
        out += [f"### {title(name, designs[name])}", region_table(designs[name])]
    out += [
        "### Crocodilians one by one",
        animal_table(results, "crocodilian", "bird"),
    ]
    if "muskemo" in results:
        out += ["### Factors beside the presets", factor_table(results)]
        out += ["### Where the presets come from", recipe_table(results)]
        out += ["### The presets on whole bodies", preset_table(results)]
        for group in RIVALS:
            heading = f"### {GROUPS[group]}: this study's rule beside the preset"
            out += [heading, rival_table(results, group)]
    out += ["### Size within each group", size_table(results)]
    out += ["### A large body against the table", reach_table(results)]
    return "\n\n".join(out)
