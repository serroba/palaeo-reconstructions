"""Draw a skeleton's bone hulls and the expanded body in side and top view.

The picture is made from the same points and factors as the results file. It
shows volume laid out along the body. It is not a likeness of the animal: each
region is a convex solid, and MuSkeMo's rule widens it about its own centre.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from bodyvolume.estimate import COPIES, MEDIAN, Array

SURFACE, INK, QUIET, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BONE = "#8a8a8a"
# The same two series colours as the held-out chart, with their own line styles.
SERIES = (
    ("bird", "Body with bird factors", "#257de0", ""),
    ("crocodilian", "Body with crocodilian factors", "#f47230", "6 3"),
)
WIDTH, MARGIN, GAP, TOP, FOOT, LINE = 860, 24, 26, 86, 40, 20
MODEL = "#191919"
# Side view looks along Z with Y up. Top view looks down Y with Z across.
VIEWS = (("Side", 0, 1), ("From above", 0, 2))


def ring(points: Array, across: int, up: int) -> Array:
    """Corners of the outline of some points seen along the third axis."""
    flat = points[:, (across, up)]
    corners: Array = flat[ConvexHull(flat).vertices]
    return corners


def same(results: Mapping[str, Any]) -> str:
    """The length a finished model was scaled by, as the legends word it."""
    name: str = results["model"]["drawn_at"]
    return name if name.endswith("length") else f"{name} length"


def figure(
    results: Mapping[str, Any],
    shapes: Mapping[str, Any],
    contours: Mapping[str, Array] | None = None,
) -> str:
    """One SVG: two views, bone hulls filled, the two expanded bodies as outlines.

    `contours` holds, for each view, the edges of a finished model as pairs of
    points in the skeleton's axes. They are drawn as thin lines over the rest.
    """
    contours = contours or {}
    everything = np.vstack(
        [
            np.vstack([points, points * np.array([1.0, 1.0, -1.0])])
            for group in shapes.values()
            for parts in group.values()
            for points in parts
        ]
        + [edges.reshape(-1, 3) for edges in contours.values()]
    )
    low, high = everything.min(axis=0), everything.max(axis=0)
    scale = (WIDTH - 2 * MARGIN) / (high[0] - low[0])
    heights = [float(high[up] - low[up]) * scale for _, _, up in VIEWS]
    head = TOP + (LINE if contours else 0)
    total = head + sum(heights) + GAP * (len(VIEWS) - 1) + FOOT
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH}'
            f' {total:.0f}" font-family="system-ui, sans-serif" font-size="12"'
            f' fill="{INK}">'
        ),
        f'<rect width="{WIDTH}" height="{total:.0f}" fill="{SURFACE}"/>',
        (
            f'<text x="{MARGIN}" y="26" font-size="15" font-weight="600">'
            f"{results['animal']}: bone hulls and the body two groups of living"
            " animals predict</text>"
        ),
    ]
    x = float(MARGIN)
    out.append(
        f'<rect x="{x:.0f}" y="42" width="18" height="10" fill="{BONE}"'
        ' fill-opacity="0.55"/>'
        f'<text x="{x + 24:.0f}" y="51">Convex hulls of the bones</text>'
    )
    x += 196
    for pool, label, colour, dash in SERIES:
        body = results["estimates"][pool][MEDIAN][results["primary"]]["body"]
        style = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<line x1="{x:.0f}" y1="47" x2="{x + 22:.0f}" y2="47" stroke="{colour}"'
            f' stroke-width="2"{style}/>'
            f'<text x="{x + 28:.0f}" y="51">{label}, {body:.1f} m³</text>'
        )
        x += 276
    out.append(
        f'<text x="{MARGIN}" y="70" fill="{QUIET}">Each region is widened about its'
        " own centre until its volume matches the estimate. A volume does not fix"
        " an outline.</text>"
    )
    if contours:
        anchor = results["model"]["anchors"][results["model"]["drawn_at"]]
        out.append(
            f'<line x1="{MARGIN}" y1="{TOP - 1}" x2="{MARGIN + 22}" y2="{TOP - 1}"'
            f' stroke="{MODEL}" stroke-width="1"/>'
            f'<text x="{MARGIN + 28}" y="{TOP + 3}">Finished model with the same'
            f" {same(results)}, {anchor['volume_m3']:.1f} m³."
            " Hips placed together. The poses differ.</text>"
        )
    top = float(head)
    for (title, across, up), height in zip(VIEWS, heights, strict=True):

        def place(corners: Array, top: float = top, up: int = up) -> str:
            return " ".join(
                f"{MARGIN + (a - low[0]) * scale:.1f},"
                f"{top + (high[up] - b) * scale:.1f}"
                for a, b in corners
            )

        def sides(name: str, points: Array, up: int = up) -> list[Array]:
            if up == 2 and COPIES[name] == 2:
                return [points, points * np.array([1.0, 1.0, -1.0])]
            return [points]

        out.append(
            f'<text x="{MARGIN}" y="{top + 12:.0f}" fill="{QUIET}">{title}</text>'
        )
        for name, parts in shapes["bones"].items():
            out += [
                f'<polygon points="{place(ring(side, across, up))}" fill="{BONE}"'
                f' fill-opacity="0.55" stroke="{BONE}" stroke-width="0.6"/>'
                for points in parts
                for side in sides(name, points)
            ]
        for pool, _, colour, dash in SERIES:
            style = f' stroke-dasharray="{dash}"' if dash else ""
            for name, parts in shapes[pool].items():
                out += [
                    f'<polygon points="{place(ring(side, across, up))}" fill="none"'
                    f' stroke="{colour}" stroke-width="1.6"{style}/>'
                    for points in parts
                    for side in sides(name, points)
                ]
        if title in contours:
            ends = contours[title][:, :, (across, up)]
            path = " ".join(
                f"M{MARGIN + (a[0] - low[0]) * scale:.1f} {top + (high[up] - a[1]) * scale:.1f}"
                f"L{MARGIN + (b[0] - low[0]) * scale:.1f} {top + (high[up] - b[1]) * scale:.1f}"
                for a, b in ends
            )
            out.append(
                f'<path d="{path}" fill="none" stroke="{MODEL}" stroke-width="0.7"'
                ' stroke-linecap="round" stroke-opacity="0.85"/>'
            )
        top += height + GAP
    bar = top - GAP + 18
    out.append(
        f'<line x1="{MARGIN}" y1="{bar:.0f}" x2="{MARGIN + scale:.1f}" y2="{bar:.0f}"'
        f' stroke="{INK}" stroke-width="2"/>'
        f'<text x="{MARGIN + scale + 8:.1f}" y="{bar + 4:.0f}">1 m</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def profile(results: Mapping[str, Any], curves: Mapping[str, Any]) -> str:
    """One SVG: cross-sectional area along the body, tail tip on the left.

    The area under each line is that body's volume. A finished model, if one
    was measured, is drawn at the scale named in the results.
    """
    width, left, right, top, height, foot = 860, 56, 20, 104, 300, 46
    longest = max(float(x[-1]) for x, _ in curves.values())
    tallest = max(float(area.max()) for _, area in curves.values())
    step = next(s for s in (0.5, 1.0, 2.0, 5.0) if tallest / s <= 8)
    ceiling = step * math.ceil(tallest / step)
    sx, sy = (width - left - right) / longest, height / ceiling
    total = top + height + foot

    def path(x: Array, area: Array) -> str:
        return " ".join(
            f"{left + a * sx:.1f},{top + height - b * sy:.1f}"
            for a, b in zip(x, area, strict=True)
        )

    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total}"'
            f' font-family="system-ui, sans-serif" font-size="12" fill="{INK}">'
        ),
        f'<rect width="{width}" height="{total}" fill="{SURFACE}"/>',
        (
            f'<text x="{MARGIN}" y="26" font-size="15" font-weight="600">'
            f"{results['animal']}: where each body holds its volume</text>"
        ),
        (
            f'<text x="{MARGIN}" y="88" fill="{QUIET}">Area of a slice across the'
            " body, in square metres. The area under a line is the volume. Legs are"
            " posed differently in each.</text>"
        ),
    ]
    x = float(MARGIN)
    out.append(
        f'<rect x="{x:.0f}" y="42" width="18" height="10" fill="{BONE}"'
        ' fill-opacity="0.55"/>'
        f'<text x="{x + 24:.0f}" y="51">Bone hulls,'
        f" {results['hull_whole_body'][results['primary']]:.1f} m³</text>"
    )
    x += 168
    for pool, label, colour, dash in SERIES:
        body = results["estimates"][pool][MEDIAN][results["primary"]]["body"]
        style = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<line x1="{x:.0f}" y1="47" x2="{x + 22:.0f}" y2="47" stroke="{colour}"'
            f' stroke-width="2"{style}/>'
            f'<text x="{x + 28:.0f}" y="51">{label.removeprefix("Body with ").capitalize()},'
            f" {body:.1f} m³</text>"
        )
        x += 196
    if "model" in curves:
        anchor = results["model"]["anchors"][results["model"]["drawn_at"]]
        out.append(
            f'<line x1="{MARGIN}" y1="66" x2="{MARGIN + 22}" y2="66" stroke="{MODEL}"'
            ' stroke-width="2" stroke-dasharray="2 3"/>'
            f'<text x="{MARGIN + 28}" y="70">Finished model with the same'
            f" {same(results)}, {anchor['volume_m3']:.1f} m³</text>"
        )
    tick = 0.0
    while tick <= ceiling + 1e-9:
        y = top + height - tick * sy
        out.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}"'
            f' stroke="{GRID}"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end"'
            f' fill="{QUIET}">{tick:g}</text>'
        )
        tick += step
    out += [
        f'<text x="{left + metre * sx:.1f}" y="{top + height + 18}"'
        f' text-anchor="middle" fill="{QUIET}">{metre}</text>'
        for metre in range(math.floor(longest) + 1)
    ]
    out.append(
        f'<text x="{left}" y="{top + height + 38}" fill="{QUIET}">Metres from the'
        " tail tip. The snout is on the right.</text>"
    )
    x_bones, bones = curves["bones"]
    base = top + height
    out.append(
        f'<polygon points="{left + float(x_bones[0]) * sx:.1f},{base}'
        f' {path(x_bones, bones)} {left + float(x_bones[-1]) * sx:.1f},{base}"'
        f' fill="{BONE}" fill-opacity="0.55"/>'
    )
    for pool, _, colour, dash in SERIES:
        style = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<polyline points="{path(*curves[pool])}" fill="none" stroke="{colour}"'
            f' stroke-width="1.8"{style}/>'
        )
    if "model" in curves:
        out.append(
            f'<polyline points="{path(*curves["model"])}" fill="none" stroke="{MODEL}"'
            ' stroke-width="1.8" stroke-dasharray="2 3"/>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"
