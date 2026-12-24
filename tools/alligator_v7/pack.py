"""One indexed motion cache for Wi-Fi and offline inspection.

Run from a build folder. A surface whose samples and faces equal an earlier
one's is written once and listed with that one's index, so two versions that
share a side ship it once. `--versions`, `--web` and `--out` let the same
packer repack an earlier pair, which is how the saving on V5 and V6 was
measured. `--repeat` writes every surface in full, for the size before.
"""

import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
args = argparse.ArgumentParser()
args.add_argument("--versions", nargs=2, default=["v6", "v7"])
args.add_argument("--web", type=Path, default=here / "web")
args.add_argument("--out", type=Path, default=Path("."))
args.add_argument("--repeat", action="store_true")
args = args.parse_args()
kinds = ("bone", *args.versions)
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
page = args.web / "page.json"
stats = {
    **(json.loads(page.read_text()) if page.exists() else {}),
    "versions": args.versions,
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
    (args.web / "index.html")
    .read_text()
    .replace("STATS_HERE", json.dumps(stats, separators=(",", ":")))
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
