"""Write a study's table so that it reads in rows, and say where two tables differ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def tidy(value: Any, figures: int = 4) -> Any:
    """Round every float to so many significant figures, for a stable file."""
    if isinstance(value, float):
        return float(f"{value:.{figures}g}") + 0.0
    if isinstance(value, dict):
        return {key: tidy(item, figures) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(item, figures) for item in value]
    return value


def dump(value: Any, depth: int = 0) -> str:
    """JSON with one line per innermost record, so that a record reads as a row."""
    if isinstance(value, dict) and any(isinstance(v, dict) for v in value.values()):
        pad = " " * (depth + 1)
        rows = (f"{pad}{json.dumps(k)}: {dump(v, depth + 1)}" for k, v in value.items())
        return "{\n" + ",\n".join(rows) + "\n" + " " * depth + "}"
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value) and sum(len(v) for v in value) > 100:
        pad = " " * (depth + 1)
        return "[\n" + ",\n".join(f"{pad}{json.dumps(v, ensure_ascii=False)}" for v in value) + "\n" + " " * depth + "]"
    return json.dumps(value, ensure_ascii=False)


def differing(mine: Any, theirs: Any, at: str = "", within: float = 0.0) -> str | None:
    """Where two tables first differ, or None. Numbers may differ by `within`, as a share of the larger or of one."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        for key in sorted(set(mine) | set(theirs)):
            if key not in mine or key not in theirs:
                return f"{at}{key}: only in one"
            gap = differing(mine[key], theirs[key], f"{at}{key}.", within)
            if gap:
                return gap
        return None
    if isinstance(mine, list) and isinstance(theirs, list) and len(mine) == len(theirs):
        return next((gap for k, pair in enumerate(zip(mine, theirs, strict=True)) if (gap := differing(*pair, f"{at}{k}.", within))), None)
    if within and all(isinstance(one, int | float) and not isinstance(one, bool) for one in (mine, theirs)) and abs(mine - theirs) <= within * max(1.0, abs(mine), abs(theirs)):
        return None
    return None if mine == theirs else f"{at[:-1]}: {mine!r} for {theirs!r}"


def named(path: Path, root: Path) -> str:
    """How a file is told of in a table: its path from a root with strokes between its parts, or its name alone when it lies outside."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name
