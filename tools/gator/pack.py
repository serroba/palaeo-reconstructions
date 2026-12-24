"""One indexed motion cache for Wi-Fi and offline inspection.

Run from a build folder and name the study's folder, for example
`pack.py ../../tools/alligator_v7`. That folder holds what differs between
studies: `page.html`, the page's text and controls, and `page.json`, which
names the two `versions` shown, control first, and may set the viewer's
`start`, `sideYaw`, `still`, `cut` and `hint`. The viewer and the stylesheet
in `web/` beside this file are the same for every study.

`web/page.css` is written into the page's `<style>`, around the few rules
the page keeps there because they name its own ids. They go where the
stylesheet says `/* PAGE_RULES */`. The offline file stays one file.

A surface whose samples and faces equal an earlier one's is written once and
listed with that one's index, so two versions that share a side ship it once.
`--repeat` writes every surface in full, for the size before.
"""

import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
args = argparse.ArgumentParser()
args.add_argument("page", type=Path, help="folder with page.html and page.json")
args.add_argument("--out", type=Path, default=Path("."))
args.add_argument("--repeat", action="store_true")
args = args.parse_args()
page = json.loads((args.page / "page.json").read_text())
versions = page["versions"]
assert len(versions) == 2
kinds = ("bone", *versions)
# The page's own rules sit in its <style>, indented as the rest will be.
head, opened, rest = (args.page / "page.html").read_text().partition("  <style>\n")
own, closed, tail = rest.partition("  </style>\n")
css = textwrap.indent((here / "web/page.css").read_text(), "    ")
mark = "    /* PAGE_RULES */\n"
assert opened and closed and "<style>" not in tail and css.count(mark) == 1
source = head + opened + css.replace(mark, own) + closed + tail
args.out.mkdir(parents=True, exist_ok=True)
site = args.out / "phone"
site.mkdir(exist_ok=True)
items, seen, saved = [], {}, 0
with open(site / "shapes.bin", "wb") as h:
    for kind, name in json.loads(Path("manifest.json").read_text()):
        if kind not in kinds:
            continue
        d = np.load("assets/" + kind + "-" + name + ".npz")
        v = d["frames"]
        f = d["f"]
        assert np.max(abs(v)) * 60 < 32767
        # Quantise first, then difference so reconstruction loses no extra precision.
        q = np.rint(v * 60).astype("<i2")
        q[1:] = np.diff(q, axis=0)
        body = q.tobytes(), f.astype("<u4").tobytes()
        key = hashlib.sha256(body[0] + body[1]).hexdigest(), v.shape, len(f)
        item = [kind, name, len(v), v.shape[1], len(f)]
        if key in seen and not args.repeat:
            saved += len(body[0]) + len(body[1])
            items.append([*item, seen[key]])
            continue
        seen[key] = len(items)
        items.append(item)
        h.write(body[0])
        h.write(bytes(-h.tell() % 4))
        h.write(body[1])
report = json.loads(Path("frames.json").read_text())
stats = {
    **page,
    "items": items,
    "measures": json.loads(Path("deformation.json").read_text()),
    "gaps": report["femur_to_torso_clearance_mm"],
    "display": report["display"],
}
if "right_femur_below_horizontal_deg" in report:
    stats["below"] = report["right_femur_below_horizontal_deg"]
stats["movies"] = {
    p: "data:video/mp4;base64," + base64.b64encode(Path(p).read_bytes()).decode()
    for p in ("front.mp4", "side-by-side.mp4")
}
(site / "index.html").write_text(
    source.replace("STATS_HERE", json.dumps(stats, separators=(",", ":")))
)
three = Path(os.environ["THREE_DIR"]).resolve()
# Import the same library as the parent, with no external requests from the phone.
(args.out / "entry.mjs").write_text(
    (here / "web/viewer.js")
    .read_text()
    .replace("'three'", repr(str(three / "build/three.module.js")))
    .replace('"three"', repr(str(three / "build/three.module.js")))
)
subprocess.run(
    [
        "node",
        os.environ["ROLLDOWN"],
        str(args.out / "entry.mjs"),
        "--format",
        "iife",
        "--minify",
        "--file",
        str(site / "viewer.js"),
    ],
    check=True,
)
with open(site / "viewer.js", "a") as h:
    h.write("\n/* " + (three / "LICENSE").read_text() + " */\n")
shutil.copy("comparison.png", site)
for fn in ("index.html", "viewer.js", "shapes.bin"):
    (site / (fn + ".gz")).write_bytes(
        gzip.compress((site / fn).read_bytes(), compresslevel=6, mtime=0)
    )

# Also keep an offline copy that can be opened directly after Wi-Fi review ends.
html = (site / "index.html").read_text()
js = (site / "viewer.js").read_text().replace("</script", "<\\/script")
data = base64.b64encode((site / "shapes.bin").read_bytes()).decode()
html = html.replace(
    '<script src="viewer.js"></script>',
    '<script>window.embeddedShapes="data:application/octet-stream;base64,'
    + data
    + '";</script><script>'
    + js
    + "</script>",
)
assert "window.embeddedShapes=" in html
html = html.replace(
    'href="comparison.png"',
    'href="data:image/png;base64,'
    + base64.b64encode(Path("comparison.png").read_bytes()).decode()
    + '" download="comparison.png"',
)
(args.out / "alligator.html").write_text(html)
print(
    json.dumps(
        {
            "surfaces": len(items),
            "stored_once": sum(len(i) == 6 for i in items),
            "bytes_not_repeated": saved,
            "shapes_bin_bytes": (site / "shapes.bin").stat().st_size,
            "offline_html_bytes": (args.out / "alligator.html").stat().st_size,
        }
    )
)
