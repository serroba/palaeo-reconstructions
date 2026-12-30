"""Run every test file in a process of its own, as many side by side as the machine has cores.

    python tools/run_tests.py
    python tools/run_tests.py --jobs 2

It runs what `python -m unittest discover -s tests -v` runs, and prints the same
lines, a file's together once it has finished. It fails if any file does, or if
a file has no test in it. NumPy is held to one thread in each process, since the
files already share the cores out.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONE_THREAD = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


def ran(folder: Path, name: str) -> tuple[bool, int, str]:
    """Whether one file's tests all passed, how many there were and what they said."""
    asked = [sys.executable, "-m", "unittest", "discover", "-s", str(folder), "-p", name, "-v"]
    done = subprocess.run(asked, cwd=folder.parent, env={**os.environ, **ONE_THREAD}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", check=False)
    count = RAN.search(done.stdout)
    tests = int(count[1]) if count else 0
    return done.returncode == 0 and tests > 0, tests, done.stdout


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--tests", type=Path, default=ROOT / "tests", help="the folder of test files")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    folder = args.tests.resolve()
    # The largest first: they tend to take longest, and one begun last would be waited for alone.
    names = [path.name for path in sorted(folder.glob("test*.py"), key=lambda path: (-path.stat().st_size, path.name))]
    if not names:
        raise SystemExit(f"no test files in {folder}")
    began, total, failed = time.monotonic(), 0, []
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        asked = {pool.submit(ran, folder, name): name for name in names}
        for one in as_completed(asked):
            passed, tests, said = one.result()
            total += tests
            print(f"{said.rstrip()}\n{asked[one]}: {'passed' if passed else 'FAILED'}\n", flush=True)
            if not passed:
                failed.append(asked[one])
    print(f"{total} tests in {len(names)} files, {time.monotonic() - began:.0f} s")
    if failed:
        raise SystemExit(f"failed: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()
