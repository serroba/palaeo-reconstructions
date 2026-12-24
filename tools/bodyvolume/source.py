"""Read the published volumes, tree and presets without running anything.

The table is the supplementary code archive of Macaulay et al. (2023),
https://doi.org/10.1038/s41467-023-37317-y, CC BY 4.0. It is treated as
untrusted: checked against a known SHA-256, read in memory with `zipfile`,
never unpacked, and nothing in it is executed. MuSkeMo's presets are a
Python file. It is parsed as text and never imported.
"""

import ast
import csv
import hashlib
import io
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from bodyvolume.estimate import COPIES, REGIONS, Animal, Predictor, factor, power

SHA256 = "1dbeddb75c0af886e9a319e186148f6a67f06886e0e164d025d76af73e4b4a26"
FOLDER = "SupplementaryCode3/"
BIRDS = "CoM_part2birds.csv"
OTHERS = "CoM_part2crocslizards.csv"
EVERYONE = "CoM_part2all.csv"
TREE = "alltrees.nex"
# No member read here is over 20 kB. Refuse one that claims to be far larger.
LARGEST = 1_000_000

BIRD, CROCODILIAN, LEPIDOSAUR = "bird", "crocodilian", "lepidosaur"
GROUPS = (BIRD, CROCODILIAN, LEPIDOSAUR)
# The second table mixes two groups and has no column that tells them apart.
GENERA = {
    CROCODILIAN: {"Alligator", "Caiman", "Melanosuchus", "Crocodylus", "Osteolaemus"},
    # Nine squamates and the tuatara, which is not a lizard.
    LEPIDOSAUR: {
        "Agama",
        "Basiliscus",
        "Chamaeleo",
        "Heloderma",
        "Hydrosaurus",
        "Iguana",
        "Pogona",
        "Sphenodon",
        "Varanus",
    },
}
# The column that holds each table's own whole-body totals. The second
# table spells them differently from the first.
TOTALS = {
    "skin": ("ModelSkinVol", "ModeSkinVol"),
    "hull": ("WholeBody", "Whole body CVHVol"),
}


@dataclass(frozen=True)
class Table:
    """The animals, the tree's Newick text and what the table itself totals."""

    animals: tuple[Animal, ...]
    newick: str
    listed: Mapping[str, Mapping[str, float]]
    mass_kg: Mapping[str, float]
    agrees_with_combined_table: bool

    def group(self, *names: str) -> list[Animal]:
        return [animal for animal in self.animals if animal.group in names]


def members(path: Path) -> dict[str, str]:
    """Text of the four files used, from an archive with the expected checksum."""
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != SHA256:
        raise ValueError(f"{path.name} has SHA-256 {found}, expected {SHA256}")
    out = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in (BIRDS, OTHERS, EVERYONE, TREE):
            info = archive.getinfo(FOLDER + name)
            if info.file_size > LARGEST:
                raise ValueError(f"{name} claims {info.file_size} bytes")
            out[name] = archive.read(info).decode("utf-8-sig")
    return out


def _number(cell: str | None) -> float | None:
    """A positive volume, or None for an empty or NA cell."""
    if cell is None or cell.strip() in ("", "NA"):
        return None
    value = float(cell)
    if not value > 0:
        raise ValueError(f"volume {cell!r} is not positive")
    return value


def _group(name: str) -> str:
    genus = name.split("_")[0]
    for group, genera in GENERA.items():
        if genus in genera:
            return group
    raise ValueError(f"{name} is in neither list of genera")


def rows(text: str) -> list[dict[str, str]]:
    """The table's rows that name a species. The second table ends in blank rows."""
    return [row for row in csv.DictReader(io.StringIO(text)) if row.get("TreeNames")]


def animals(text: str, group: str | None = None) -> list[Animal]:
    """One `Animal` per row, with the regions that have a number.

    Without a group, each animal is placed by its genus.
    """
    out = []
    for row in rows(text):
        volumes: dict[str, dict[str, float]] = {"CVHVol": {}, "SkinVol": {}}
        for region in REGIONS:
            for kind, into in volumes.items():
                value = _number(row.get(f"{region}_{kind}"))
                if value is not None:
                    into[region] = value
        name = row["TreeNames"]
        out.append(
            Animal(name, group or _group(name), volumes["CVHVol"], volumes["SkinVol"])
        )
    return out


def _listed(text: str) -> dict[str, dict[str, float]]:
    """Each animal's whole-body skin and hull totals as the table gives them."""
    out: dict[str, dict[str, float]] = {}
    for row in rows(text):
        out[row["TreeNames"]] = {}
        for kind, columns in TOTALS.items():
            for column in columns:
                value = _number(row.get(column))
                if value is not None:
                    out[row["TreeNames"]][kind] = value
    return out


def _same(text: str, found: Sequence[Animal]) -> bool:
    """Whether the combined table repeats the two group tables exactly.

    The combined table has no tail columns, so tails are not compared.
    """
    by_name = {animal.name: animal for animal in found}
    combined = animals(text, "any")
    if {animal.name for animal in combined} != set(by_name):
        return False
    for animal in combined:
        mine = by_name[animal.name]
        for region in REGIONS:
            if region == "Tail":
                continue
            if animal.hull.get(region) != mine.hull.get(region):
                return False
            if animal.skin.get(region) != mine.skin.get(region):
                return False
    return True


def newick(nexus: str) -> str:
    """The first tree of a NEXUS trees block, as Newick text."""
    for line in nexus.splitlines():
        head, _, tail = line.partition("=")
        if tail and head.split()[:1] in (["TREE"], ["tree"]):
            return tail.strip()
    raise ValueError("no tree in the NEXUS text")


def table(path: Path) -> Table:
    """Everything this study reads from the archive at `path`."""
    text = members(path)
    found = animals(text[BIRDS], BIRD) + animals(text[OTHERS])
    mass = {
        row["TreeNames"]: float(row["Body mass"])
        for row in rows(text[BIRDS])
        if row.get("Body mass")
    }
    return Table(
        tuple(found),
        newick(text[TREE]),
        {**_listed(text[BIRDS]), **_listed(text[OTHERS])},
        mass,
        _same(text[EVERYONE], found),
    )


def total_checks(found: Table, tolerance: float = 0.005) -> dict[str, object]:
    """Compare each listed whole-body total with the sum of the listed parts.

    Tries the parts with limbs counted once and twice. Names the animals
    whose total matches neither within the tolerance, with total ÷ parts.
    """
    out: dict[str, object] = {}
    for kind in ("skin", "hull"):
        once = twice = 0
        odd = {}
        for animal in found.animals:
            total = found.listed[animal.name].get(kind)
            if total is None:
                continue
            parts = animal.skin if kind == "skin" else animal.hull
            single = sum(parts.values())
            double = sum(COPIES[region] * value for region, value in parts.items())
            if abs(total / double - 1) <= tolerance:
                twice += 1
            elif abs(total / single - 1) <= tolerance:
                once += 1
            else:
                odd[animal.name] = total / double
        out[kind] = {"limbs_twice": twice, "limbs_once": once, "neither": odd}
    return out


# MuSkeMo's segment names for the table's regions.
MUSKEMO_NAMES = {
    "head": "Head",
    "neck": "Neck",
    "torso": "Torso",
    "tail": "Tail",
    "humerus": "Humeral",
    "forearm": "Forearm",
    "hand": "Hand",
    "thigh": "Thigh",
    "shank": "Shank",
    "metatarsus": "MT",
    "pes": "Pes",
}
PRESET_FILE = "scripts/inertial_properties_presets.py"
PRESET_KINDS = ("Arithmetic scale factor", "Logarithmic scale factor")


@dataclass(frozen=True)
class Presets:
    """MuSkeMo's whole-body presets attributed to one paper, keyed by region.

    `factors` multiply a hull volume. `lines` are (intercept, slope) of log10
    volume on log10 hull volume in cubic metres.
    """

    version: str
    sha256: str
    factors: Mapping[str, Mapping[str, float]]
    lines: Mapping[str, Mapping[str, tuple[float, float]]]

    def predictors(self, name: str) -> dict[str, Predictor]:
        if name in self.factors:
            return {r: factor(k) for r, k in self.factors[name].items()}
        return {r: power(a, b) for r, (a, b) in self.lines[name].items()}


def _assigned(text: str, name: str) -> object:
    """The literal assigned to a module-level name, read without running the file."""
    for statement in ast.parse(text).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError(f"no assignment to {name}")


def presets(addon: Path, author: str = "Macaulay 2023") -> Presets:
    """Read the presets credited to `author` from an installed MuSkeMo folder."""
    data = (addon / PRESET_FILE).read_bytes()
    listed = _assigned(data.decode("utf-8"), "InertialPropertiesPresets")
    info = _assigned((addon / "__init__.py").read_text("utf-8"), "bl_info")
    if not isinstance(listed, dict) or not isinstance(info, dict):
        raise TypeError("the add-on's presets are not the dictionaries expected")
    factors: dict[str, dict[str, float]] = {}
    lines: dict[str, dict[str, tuple[float, float]]] = {}
    for name, (segments, *columns) in listed[PRESET_KINDS[0]].items():
        if name.startswith(author):
            regions = [MUSKEMO_NAMES[segment] for segment in segments]
            factors[name] = dict(zip(regions, map(float, columns[0]), strict=True))
    for name, (segments, *columns) in listed[PRESET_KINDS[1]].items():
        if name.startswith(author):
            regions = [MUSKEMO_NAMES[segment] for segment in segments]
            pairs = zip(map(float, columns[0]), map(float, columns[1]), strict=True)
            lines[name] = dict(zip(regions, pairs, strict=True))
    version = ".".join(str(part) for part in info["version"])
    return Presets(version, hashlib.sha256(data).hexdigest(), factors, lines)
