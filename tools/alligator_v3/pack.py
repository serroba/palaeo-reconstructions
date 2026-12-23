import base64
import gzip
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import trimesh as tm
from pose import OUT, skin_weights

BASE = Path(os.getenv("BASELINE", "../alligator"))

here = Path(__file__).resolve().parent
site = Path("phone")
site.mkdir(exist_ok=True)
paths = json.loads(Path("objects.json").read_text())
stats = json.loads(Path("metrics.json").read_text())
anchors = json.loads(Path("attachments.json").read_text())
joints = np.array(stats["joints"])
items = []


def emit(kind, name, m, w=None):
    h.write(struct.pack("<II", len(m.vertices), len(m.faces)))
    assert np.max(abs(m.vertices)) < 546
    h.write(np.rint(m.vertices * 60).astype("<i2").tobytes())
    if w is not None:
        h.write(w[0].astype("u1").tobytes())
        h.write(np.rint(w[1] * 255).astype("u1").tobytes())
    h.write(bytes(-h.tell() % 4))
    h.write(m.faces.astype("<u4").tobytes())
    items.append([kind, name, w is not None])


with open(site / "shapes.bin", "wb") as h:
    for kind, limit in [("ct", 134000), ("bones", 90000)]:
        meshes = []
        for k, p in paths:
            if k == kind and p != "WholeTail":
                d = np.load(BASE / "assets" / f"{k}-{p}.npz")
                m = tm.Trimesh(d["v"], d["f"], process=False)
                if kind == "bones" and p in ("Torso", "RFemur", "RTibFib"):
                    emit(k, p, m)
                else:
                    meshes.append(m)
        m = tm.util.concatenate(meshes)
        if len(m.faces) > limit:
            m = m.simplify_quadric_decimation(face_count=limit)
        emit(kind, "Rest", m)
    for k, p in paths:
        if k in ("ct", "v2") or (k == "bones" and p != "WholeTail"):
            continue
        d = np.load(OUT / f"{k}-{p}.npz")
        m = tm.Trimesh(d["v"], d["f"], process=False)
        if k == "v3":
            m = m.simplify_quadric_decimation(face_count=91000)
            emit(k, p, m, skin_weights(m.vertices, joints))
        else:
            emit(k, p, m, (d["index"], d["weight"]))
stats.update(items=items, anchors=anchors)
(site / "index.html").write_text(
    (here / "web/index.html").read_text().replace("STATS_HERE", json.dumps(stats))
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
