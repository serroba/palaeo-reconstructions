"""One shared indexed motion cache for Wi-Fi and offline inspection."""

import base64
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
site = Path("phone")
site.mkdir(exist_ok=True)
items = []
with open(site / "shapes.bin", "wb") as h:
    for kind, name in json.loads(Path("manifest.json").read_text()):
        d = np.load("assets/" + kind + "-" + name + ".npz")
        v = d["frames"]
        f = d["f"]
        assert np.max(abs(v)) * 60 < 32767
        # Quantise first, then difference so reconstruction loses no extra precision.
        q = np.rint(v * 60).astype("<i2")
        q[1:] = np.diff(q, axis=0)
        h.write(q.tobytes())
        h.write(bytes(-h.tell() % 4))
        h.write(f.astype("<u4").tobytes())
        items.append([kind, name, len(v), v.shape[1], len(f)])
report = json.loads(Path("frames.json").read_text())
stats = {
    "items": items,
    "measures": json.loads(Path("deformation.json").read_text()),
    "gaps": report["femur_to_torso_clearance_mm"],
    "display": report["display"],
}
stats["movies"] = {
    p: "data:video/mp4;base64," + base64.b64encode(Path(p).read_bytes()).decode()
    for p in ("front.mp4", "side-by-side.mp4")
}
(site / "index.html").write_text(
    (here / "web/index.html")
    .read_text()
    .replace("STATS_HERE", json.dumps(stats, separators=(",", ":")))
)
three = Path(os.environ["THREE_DIR"]).resolve()
# Import the same library as the parent, with no external requests from the phone.
Path("entry.mjs").write_text(
    (here / "web/viewer.js")
    .read_text()
    .replace("'three'", repr(str(three / "build/three.module.js")))
    .replace('"three"', repr(str(three / "build/three.module.js")))
)
subprocess.run(
    [
        "node",
        os.environ["ROLLDOWN"],
        "entry.mjs",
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
Path("alligator.html").write_text(html)
