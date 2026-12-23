"""Exercise the voxel sampler and catch errors that the CT overlap hides."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from grid import LO, raster, read, union
from scipy.ndimage import label
from scipy.spatial import cKDTree
from score import centered_tail


def main():
    # Exact, integer-sized boxes exercise both winding directions,
    # coincident occupancy, and the final X range used for centering.
    box = tm.creation.box(extents=(12, 8, 10))
    box.apply_translation([200, 0, 0])
    _sl, mask, bad = raster(box)
    assert not bad and mask.sum() == 960
    other = box.copy().apply_translation([0, 4, 0])
    other.invert()
    assert union([box, other]).sum() == 1440
    assert centered_tail(union([box]), union([other])) == 100
    mesh = read("new", "Envelope")
    assert mesh.is_volume and mesh.body_count == 1
    body = union([mesh])
    assert abs(body.sum() / mesh.volume - 1) < 0.002
    for x in range(6, 36):
        # Both flexed ankles must be separate from the central tail.
        cross = body[round(x - LO[0])]
        labels, _ = label(cross)
        mid = labels[round(-LO[1]), round(-LO[2])]
        assert (
            mid and not (labels[abs(np.arange(len(labels)) + LO[1]) > 50] == mid).any()
        ), x
    # Nearest occupied voxel at the sampled vertices. A coarse diagnostic,
    # not proof of complete mesh containment or collision-free anatomy.
    tree = cKDTree(np.argwhere(body[440:]) + LO + [440, 0, 0])
    count = 0
    for k, n in json.loads(Path("objects.json").read_text()):
        if k in ("ct", "shell", "new"):
            continue
        if k == "bones" and n not in ("RFemur", "WholeTail", "Torso", "RTibFib"):
            continue
        v = read(k, n).vertices
        distances = tree.query(v[v[:, 0] > -85])[0]
        if k != "bones":
            count += 1
        assert distances.max() < 2.5, (n, distances.max())
    assert count == 20
    print("Passed raster, recentering, shell, ankle and sampled containment checks")


if __name__ == "__main__":
    main()
