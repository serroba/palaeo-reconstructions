"""Test the reading of the paper's angle signs against the foot's path.

The paper gives axes and a right-hand rule but no positive directions
(see stance.py). A stance foot rests on the ground while the hip passes
over it, so seen from the hip the ankle should travel backward along a
level, straight line at a steady speed, well below the hip. This script
places the ankle from the mean femur and knee angles under each possible
reading, fits that line, and scores each reading by its departure from the
line per unit of backward travel. A reading that leaves the foot less than
half a femur length below the hip is ruled out. Lengths are in femur
lengths. The shin's length is assumed. Height alone cannot tell the two
rotation signs apart, because it does not depend on that sign. The pelvis
also yaws during a stride, so no reading gives a perfectly straight path.

Run: python -I signs.py <Tables A3-12_limb joint angles.xlsx> [out.json]
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "alligator_v6")]
import measured
import stance

KNEE = "knee flex-ext (°)"
# Shin length over femur length. Not measured here. The result is repeated
# for a shorter and a longer shin to show that it does not depend on it.
SHINS = (0.8, 0.9, 1.0)


def mean(book, sheet, size):
    rows = [t[3] for t in measured.trials(book[sheet]) if t[0] == size]
    return np.array(
        [np.mean([r[j] for r in rows if r[j] is not None]) for j in range(21)]
    )


def ankle(femur, knee, abduction=1, rotation=1, interior=False, shin=0.9):
    """Ankle from the hip: toward the head, down, outward. One row per point."""
    out = []
    for (a, b, c), k in zip(femur, knee, strict=True):
        turn = stance.standard_rotation(a, abduction * b, rotation * c)
        bend = np.radians(180 - k if interior else k)
        lower = np.cos(bend) * turn[:, 0] + np.sin(bend) * turn[:, 1]
        p = turn[:, 0] + shin * lower
        out.append([p[0], p[1], -p[2]])
    return np.array(out)


def steady(path):
    """Departure from straight travel at a steady speed, and its direction."""
    t = np.linspace(-1, 1, len(path))[:, None]
    speed = (t * (path - path.mean(0))).sum(0) / (t * t).sum()
    miss = path - path.mean(0) - t * speed
    return {
        "departure_rms": float(np.sqrt((miss**2).sum(1).mean())),
        "travel": float(2 * np.linalg.norm(speed)),
        "share_of_travel_backward": float(-speed[0] / np.linalg.norm(speed)),
        "height": float(path[:, 1].mean()),
    }


def score(row):
    """Departure per unit of backward travel. Infinite if the foot is too high."""
    worst = 0.0
    for miss, travel, share, height in zip(
        row["departure_rms"],
        row["travel"],
        row["share_of_travel_backward"],
        row["height"],
        strict=True,
    ):
        if height < 0.5 or travel * share <= 0:
            return float("inf")
        worst = max(worst, miss / (travel * share))
    return worst


def main():
    book = measured.workbook(sys.argv[1])
    report = {
        "units": "femur lengths",
        "columns": ["toward_head", "down", "outward"],
        "shin_over_femur_assumed": list(SHINS),
        "classes": {},
    }
    for size in ("Small", "Medium", "Large"):
        femur = np.array([mean(book, s, size) for s in measured.SHEETS]).T
        knee = mean(book, KNEE, size)
        rows = []
        for a, r, interior in itertools.product((1, -1), (1, -1), (False, True)):
            # Judge the middle of stance. The foot rolls on and off at the ends.
            fits = [steady(ankle(femur, knee, a, r, interior, s)[2:19]) for s in SHINS]
            rows.append(
                {
                    "abduction_sign": a,
                    "rotation_sign": r,
                    "knee_angle_is": "interior" if interior else "flexion",
                    **{k: [f[k] for f in fits] for k in fits[0]},
                }
            )
        for row in rows:
            row["departure_per_backward_travel"] = score(row)
        rows.sort(key=score)
        for row in rows:
            if row["departure_per_backward_travel"] == float("inf"):
                row["departure_per_backward_travel"] = None
        report["classes"][size] = {
            "readings_steadiest_first": rows,
            "ankle_as_read": ankle(femur, knee).tolist(),
        }
        best = rows[0]
        for row in rows[:3]:
            print(
                size,
                row["abduction_sign"],
                row["rotation_sign"],
                row["knee_angle_is"],
                "score",
                round(row["departure_per_backward_travel"], 3),
                "departure",
                [round(x, 3) for x in row["departure_rms"]],
                "backward share",
                [round(x, 2) for x in row["share_of_travel_backward"]],
                "travel",
                [round(x, 2) for x in row["travel"]],
                "height",
                [round(x, 2) for x in row["height"]],
            )
        assert (best["abduction_sign"], best["rotation_sign"]) == (1, 1), best
        assert best["knee_angle_is"] == "flexion"
        assert min(best["share_of_travel_backward"]) > 0.8
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
