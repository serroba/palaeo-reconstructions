"""Read V4's mesh caches and attachments, and write a study's own (mm).

Paths are relative to the working folder, which is a study's build folder
with the earlier builds beside it. Nothing is read when this module loads.
"""

import functools
import json
from pathlib import Path

import numpy as np

BASE = Path("../alligator-v4")


def load(k, n):
    return dict(np.load(BASE / "assets" / f"{k}-{n}.npz"))


@functools.cache
def anchors():
    """V4's attachment register. Read once in a run, at its first use."""
    return json.loads((BASE / "anchors.json").read_text())


def emitter(out, manifest):
    """A function that writes one cache into `out` and lists it in `manifest`."""

    def emit(k, n, v, f):
        np.savez(
            out / f"{k}-{n}.npz", frames=np.asarray(v, "<f4"), f=np.asarray(f, "<i4")
        )
        manifest.append([k, n])

    return emit
