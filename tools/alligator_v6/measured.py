"""Summarise the measured femur angles of Iijima et al. 2021. Standard library only.

Source: doi:10.6084/m9.figshare.16669747, CC BY 4.0, file
`Tables A3-12_limb joint angles.xlsx`. Paper: doi:10.1242/jeb.242990.
Skin markers, walking over ground, stance phase only, 21 points per trial
from touchdown to toe-off. The zero pose has the limb pointing sideways.

The workbook is downloaded data. Keep it outside the repository's tracked
files and run this with isolation:

    python3 -I tools/alligator_v6/measured.py "path/to/Tables A3-12_limb joint angles.xlsx"
"""

import hashlib
import re
import statistics
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

MD5 = "892d12fe3a817a72dbe74d699c6f01a7"  # as published by Figshare
MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
SHEETS = {
    "femur ret-pro (°)": "retraction",
    "femur abd-add (°)": "abduction",
    "femur lar (°)": "long_axis_rotation",
}


def column(ref):
    n = 0
    for c in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(c) - 64
    return n - 1


def workbook(path):
    """Every sheet as {row number: {column index: value}}. Values only."""
    z = zipfile.ZipFile(path)
    assert sum(i.file_size for i in z.infolist()) < 50_000_000
    strings = [
        "".join(t.text or "" for t in si.iter(MAIN + "t"))
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(MAIN + "si")
    ]
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    book = {}
    for sheet in ET.fromstring(z.read("xl/workbook.xml")).find(MAIN + "sheets"):
        rows = {}
        for c in ET.fromstring(z.read("xl/" + target[sheet.get(REL)])).iter(MAIN + "c"):
            v = c.find(MAIN + "v")
            if v is None:
                continue
            if c.get("t") == "s":
                value = strings[int(v.text)]
            else:
                value = float(v.text)
            ref = c.get("r")
            rows.setdefault(int(re.search(r"\d+", ref).group()), {})[column(ref)] = (
                value
            )
        book[sheet.get("name")] = rows
    return book


def trials(rows):
    """(size class, animal, trial, 21 angles with None where the table says NA)."""
    assert [rows[2][k] for k in (0, 1, 2)] == ["Size class", "Animal", "Trial"]
    assert [round(rows[2][3 + j], 2) for j in range(21)] == [j / 20 for j in range(21)]
    out = []
    for i in sorted(rows):
        if i < 3:
            continue
        r = rows[i]
        angles = [
            r[3 + j] if isinstance(r.get(3 + j), float) else None for j in range(21)
        ]
        out.append((r[0], r[1], r[2], angles))
    return out


def summary(book):
    result = {}
    for name, key in SHEETS.items():
        by_class = {}
        for size in ("Small", "Medium", "Large"):
            rows = [t for t in trials(book[name]) if t[0] == size]
            mean = [
                statistics.mean(t[3][j] for t in rows if t[3][j] is not None)
                for j in range(21)
            ]
            spans = [
                max(a for a in t[3] if a is not None)
                - min(a for a in t[3] if a is not None)
                for t in rows
            ]
            by_class[size] = {
                "trials": len(rows),
                "animals": sorted({t[1] for t in rows}),
                "missing_points": sum(a is None for t in rows for a in t[3]),
                "mean_at_touchdown": mean[0],
                "mean_at_mid_stance": mean[10],
                "mean_curve_min": min(mean),
                "mean_curve_max": max(mean),
                "mean_excursion_within_a_trial": statistics.mean(spans),
            }
        result[key] = by_class
    return result


def main():
    path = Path(sys.argv[1])
    digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    assert digest == MD5, f"not the published file: {digest}"
    for key, by_class in summary(workbook(path)).items():
        print(key)
        for size, s in by_class.items():
            print(
                f"  {size:6s} {s['trials']:2d} trials {len(s['animals'])} animals"
                f"  touchdown {s['mean_at_touchdown']:6.1f}"
                f"  mid-stance {s['mean_at_mid_stance']:6.1f}"
                f"  mean curve {s['mean_curve_min']:6.1f} to {s['mean_curve_max']:5.1f}"
                f"  excursion per trial {s['mean_excursion_within_a_trial']:5.1f}"
                f"  missing {s['missing_points']}"
            )


if __name__ == "__main__":
    main()
