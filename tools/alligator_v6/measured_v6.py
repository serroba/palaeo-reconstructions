"""Print a summary of Iijima et al.'s measured femur angles. Standard library only.

The workbook is downloaded data. Keep it outside the repository's tracked
files and run this with isolation:

    python3 -I tools/alligator_v6/measured_v6.py "path/to/Tables A3-12_limb joint angles.xlsx"
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gator import measured


def main():
    path = Path(sys.argv[1])
    digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    assert digest == measured.MD5, f"not the published file: {digest}"
    for key, by_class in measured.summary(measured.workbook(path)).items():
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
