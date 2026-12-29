"""Draw where a standing Tyrannosaurus's weight falls, and how far swinging its tail carries it.

    blender --background --python tools/bones_tail_weight_view.py -- --publish docs/bones/v15 --film

Reads the table `tools/bones_tail_weight.py` wrote, the limits and shapes
it read, and the standing pose. Three pictures:

- from the right side, the hip, tail and legs as they stand, with the mass
  centre of the tail, of the rest of the body and of the whole, and where
  the weight would fall with no tail;
- from above, the tail where its own weight is farthest out to each side,
  and the way that weight goes;
- from above and close, the ground the feet touch and the way the whole
  animal's weight goes over it, for each of the three tails.

The scene is saved, opened again and held against the table before
anything is drawn: every part of every tail, every bone of the legs, every
dot, path and line. What was looked at is written beside the pictures.
With `--film` the tail is filmed swinging to each side and back, with the
ground under the feet beside it four times as large. The film's own things
are made when it is drawn and are not part of what is held up.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_tail_sweep as swept
import bones_tail_weight as tool
import bones_view as view
import bpy
import numpy as np
from bones import bend, chain, clear, simm, sweep, tail_weight
from bones.made_up import block
from bones_tail_range_view import SPECIMEN, emptied, framed
from bones_tail_sweep_view import (
    NEARER,
    Copy,
    bone,
    corner,
    found,
    frame,
    headed,
    marks,
    origin,
    pale,
    placed,
    spread,
    stands,
)
from bones_view import BLUE, BONE, FPS, INK, LEG_CREDIT, PALE, SOFT, TAIL_CREDIT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v15" / "weight.json"
DRAWN = "drawn.json"
MASS_CREDIT = "Tail masses: Hutchinson et al. 2011, PLoS ONE 6(10):e26037, CC BY"
OWN = "Weighed and swung here by a rule · standing still, nothing that moves · not reviewed by a specialist"
CREDITS = (f"{SPECIMEN} · {TAIL_CREDIT}", f"{LEG_CREDIT} · {MASS_CREDIT}", OWN)
# One hue for the three tails, the heavier the darker.
TONE = {"light": (0.45, 0.66, 0.90, 1.0), "middle": BLUE, "heavy": (0.04, 0.12, 0.32, 1.0)}
SIDES = ("right", "left")
FORWARD, UP, RIGHT = tool.FORWARD, tool.UP, tool.RIGHT
# How close a thing must stand to where the table has it, in metres.
EXACT = 1e-5
# How many times larger the film shows the ground under the feet.
CLOSER = 4.0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--joints", type=Path, default=swept.JOINTS)
    parser.add_argument("--shapes", type=Path, default=swept.SHAPES)
    parser.add_argument("--sides", type=Path, default=swept.SIDES)
    parser.add_argument("--ups", type=Path, default=swept.UPS)
    parser.add_argument("--weighed", type=Path, default=tool.WEIGHED)
    parser.add_argument("--walked", type=Path, default=tool.WALKED)
    parser.add_argument("--poses", type=Path, default=tool.FILM)
    parser.add_argument("--legs", type=Path, default=tool.LEGS)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v15" / "views")
    parser.add_argument("--scene", type=Path, default=ROOT / "build" / "bones" / "v15" / "weight.blend", help="where the scene is saved before it is checked")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP, and what was checked")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=4.0, help="how long the film gives each of the two swings")
    parser.add_argument("--self-test", action="store_true", help="stage a made-up animal, and spoil the saved scene, with no deposit")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def percent(share: float) -> str:
    """A share as its table has it: two of the three have three figures and the middle one, which lies between two, has four."""
    return f"{100 * share:.4g}%"


def turned(own: Mapping[str, Mapping[str, Any]], way: str, share: float) -> dict[str, float]:
    return sweep.values(sweep.shared(own[way][tool.MAIN], share), tool.way_of(way))


def over(points: Any, seen: str, nearer: float = 0.0) -> np.ndarray:
    """Places of the ground's frame in a picture, towards the camera from the bones by so much."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = frame(seen, depth=-NEARER - nearer)
    seen_at: np.ndarray = points @ out[:3, :3].T + out[:3, 3]
    return seen_at


def dot(name: str, at: Any, seen: str, radius: float, colour: Any, into: Any, nearer: float = 2.0) -> None:
    view.ball(name, over(at, seen, nearer)[0].tolist(), radius, colour, into)


def told_at(at: Any, seen: str) -> tuple[float, float]:
    """Where in a picture words about a place go from."""
    across, _, up = over(at, seen)[0]
    return float(across), float(up)


def legs(name: str, animal: tool.Animal, seen: str, colour: Any, into: Any, only: tuple[str, ...] | None = None) -> None:
    for part, shape in animal.legs.items():
        if only is not None and part not in only:
            continue
        mesh = bpy.data.meshes.new(f"{name}.{part}")
        mesh.from_pydata(shape.corners.tolist(), [], np.asarray(shape.faces).astype(int).tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        thing = bpy.data.objects.new(f"{name}.{part}", mesh)
        thing.rotation_mode = "QUATERNION"
        thing.matrix_world = Matrix(frame(seen).tolist())
        thing.color = colour
        into.objects.link(thing)


def fenced(name: str, table: Mapping[str, Any], thick: float, colour: Any, into: Any) -> None:
    """The outline round what the feet touch, seen from above, one strip a side."""
    corners = over([[x, 0.0, z] for x, z in table["animal"]["outline"]], "above")
    for k, (one, other) in enumerate(zip(corners, np.roll(corners, -1, axis=0), strict=True)):
        low, high = np.minimum(one, other), np.maximum(one, other)
        view.bar(f"{name}.{k}", low[0] - thick, high[0] + thick, low[2] - thick, high[2] + thick, float(one[1]), colour, into)


def credited(left: float, top: float, unit: float, into: Any) -> None:
    for k, line in enumerate(CREDITS):
        view.words(line, left, top - 1.15 * unit * k, 0.75 * unit, into, SOFT)


def from_the_side(table: Mapping[str, Any], tail: sweep.Chain, animal: tool.Animal, meshes: dict[str, Any]) -> tuple[float, float, float, float]:
    """The animal as it stands, its parts' mass centres and where the weight would fall with no tail."""
    into = view.group("Side")
    origin("Side.Origin", 0.0, 0.0, into)
    placing = frame("side") @ animal.seat
    Copy("Side.Tail", tail, meshes, into, placing, bone)
    legs("Side.Leg", animal, "side", BONE, into)
    low, high = spread(tail, placing, [{}])
    rest, weight = table["rest_of_body"], table["animal"]["weight"]
    ahead = max(float(one["centre"][FORWARD]) for one in rest.values())
    left, right, top = float(low[0]) - 0.3, ahead + 1.4, max(float(high[2]), *(float(one["centre"][UP]) for one in rest.values())) + 0.55
    unit = (right - left) / 60
    feet = [float(x) for x, _ in table["animal"]["outline"]]
    view.bar("Side.Ground", left, right, -0.012, 0.012, 4.0, SOFT, into)
    view.bar("Side.Feet", min(feet), max(feet), -0.10, -0.03, -NEARER, INK, into)
    view.bar("Side.Plumb", weight[FORWARD] - 0.008, weight[FORWARD] + 0.008, 0.0, weight[UP], -NEARER, INK, into)
    dot("Side.Weight", weight, "side", 1.0 * unit, INK, into)
    dot("Side.TailWeight", table["tail"]["centre"], "side", 0.8 * unit, BLUE, into)
    across, up = told_at(weight, "side")
    view.words(f"the whole animal's, {table['animal']['total_kg']:.0f} kg", across + 1.0 * unit, up - 6.0 * unit, 0.95 * unit, into, INK, y=-2 * NEARER)
    across, up = told_at(table["tail"]["centre"], "side")
    view.words(f"the tail's, {table['tail']['behind_hips_m']:.2f} m behind the hips", across, up + 3.4 * unit, 0.95 * unit, into, BLUE, align="CENTER", y=-2 * NEARER)
    for k, name in enumerate(tool.TAILS):
        dot(f"Side.Rest.{name}", rest[name]["centre"], "side", 0.8 * unit, TONE[name], into)
        across, up = told_at(rest[name]["centre"], "side")
        view.words(f"{rest[name]['kg']:.0f} kg", across - (0.4 * unit if k == 0 else 0.0), up + (1.5 if k != 1 else -2.4) * unit, 0.85 * unit, into, TONE[name], align="LEFT" if k == 0 else "CENTER", y=-2 * NEARER)
        gone = table["no_tail"][name]["weight"]
        dot(f"Side.NoTail.{name}", [gone[FORWARD], 0.0, 0.0], "side", 0.55 * unit, TONE[name], into)
    for k, said in enumerate(("the rest of the body's,", "by how heavy the tail is")):
        view.words(said, float(rest["middle"]["centre"][FORWARD]) + 0.6 * unit, max(float(one["centre"][UP]) for one in rest.values()) + (4.4 - 1.3 * k) * unit, 0.85 * unit, into, SOFT, y=-2 * NEARER)
    view.words("what the feet touch", min(feet) - 3.0 * unit, 0.4 * unit, 0.85 * unit, into, INK, align="RIGHT", y=-2 * NEARER)
    last = max(float(one["weight"][FORWARD]) for one in table["no_tail"].values())
    view.words("where it would fall with no tail", last + 1.0 * unit, 0.6 * unit, 0.85 * unit, into, SOFT, y=-2 * NEARER)
    gone = table["no_tail"]
    tails = table["tail"]["tails"]
    head = headed(
        "Where a standing Tyrannosaurus's weight falls",
        [
            (
                f"Dots: mass centres. The tail is taken as {percent(tails['light']['share'])}, {percent(tails['middle']['share'])} or {percent(tails['heavy']['share'])} of the animal, pale to dark, the least, the middle"
                f" and the greatest of eight published models. Taken off with nothing in its place, it would leave the weight {gone['light']['ahead_of_feet_m']:.2f} m, {gone['middle']['ahead_of_feet_m']:.2f} m"
                f" or {gone['heavy']['ahead_of_feet_m']:.2f} m ahead of the front of the feet."
            ),
            "From the right side · bone alone · no neck, head or trunk is in the scans, so the rest of the body is one lump with nothing drawn round it",
        ],
        left, top, unit, into,
    )
    foot = -2.2 * unit
    credited(left, foot, unit, into)
    return left - unit, right + unit, foot - 3.6 * unit, top + head


def from_above(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], animal: tool.Animal, meshes: dict[str, Any]) -> tuple[float, float, float, float]:
    """The tail where its own weight is farthest out to each side, and the way that weight goes."""
    into = view.group("Above")
    origin("Above.Origin", 0.0, 0.0, into)
    placing = frame("above") @ animal.seat
    Copy("Above.Rest", tail, meshes, into, frame("above", depth=2.0) @ animal.seat, pale)
    legs("Above.Leg", animal, "above", PALE, into)
    centre = np.asarray(table["tail"]["centre"])
    poses: list[Mapping[str, float]] = [{}]
    far = {way: table["ways"][way][tool.MAIN]["farthest"] for way in SIDES}
    for depth, way in zip((0.0, -2.0), SIDES, strict=True):
        poses.append(turned(own, way, far[way]["share"]))
        Copy(f"Above.Far.{way}", tail, meshes, into, frame("above", depth=depth) @ animal.seat, bone).pose(poses[-1])
    low, high = spread(tail, placing, poses)
    left, right, foot, top = float(low[0]) - 0.3, max(float(high[0]), 0.0) + 0.9, float(low[2]) - 0.2, float(high[2]) + 0.2
    unit = (right - left) / 60
    fenced("Above.Feet", table, 0.012, INK, into)
    for way in SIDES:
        path = np.asarray(table["ways"][way]["tail_path"])
        path = path[path[:, 0] <= far[way]["share"]]
        marks(f"Above.Path.{way}", over(centre + path[:, 1:], "above"), 0.28 * unit, BLUE, into)
        dot(f"Above.TailWeight.{way}", centre + np.asarray(far[way]["tail_moved_m"]), "above", 0.8 * unit, BLUE, into)
        across, up = told_at(centre + np.asarray(far[way]["tail_moved_m"]), "above")
        view.words(f"{abs(far[way]['tail_moved_m'][RIGHT]):.2f} m", across + 1.4 * unit, up - 0.35 * unit, 0.95 * unit, into, BLUE, y=-2 * NEARER)
        dot(f"Above.Weight.{way}", np.asarray(table["animal"]["weight"]) + far[way]["weight_moved_m"][tool.TAIL], "above", 0.5 * unit, INK, into)
    dot("Above.TailWeight", centre, "above", 0.8 * unit, BLUE, into)
    dot("Above.Weight", table["animal"]["weight"], "above", 0.5 * unit, INK, into)
    head = headed(
        "The tail swung to each side, and where its own weight goes",
        [
            (
                f"Every joint is turned by the same share of its own limit. Drawn: the tail where its own mass centre, in blue, is farthest to the side, {abs(far['right']['tail_moved_m'][RIGHT]):.2f} m to the right with the joints turned"
                f" {far['right']['turned_deg']:.0f}° in all and {abs(far['left']['tail_moved_m'][RIGHT]):.2f} m to the left with {far['left']['turned_deg']:.0f}°. Black: what the feet touch and the whole animal's weight, which a tail of"
                f" {percent(table['tail']['tails'][tool.TAIL]['share'])} takes {abs(far['right']['weight_moved_m'][tool.TAIL][RIGHT]):.2f} m and {abs(far['left']['weight_moved_m'][tool.TAIL][RIGHT]):.2f} m with it."
            ),
            "From above · the animal's left is up · pale: the tail and legs as they stand · a rule, and no way a tail is known to have been held",
        ],
        left, top, unit, into,
    )
    credited(left, foot - 1.0 * unit, unit, into)
    return left - unit, right + unit, foot - 4.6 * unit, top + head


def at_the_feet(table: Mapping[str, Any], animal: tool.Animal) -> tuple[float, float, float, float]:
    """The ground the feet touch, and the way the whole animal's weight goes over it with each tail."""
    into = view.group("Feet")
    origin("Feet.Origin", 0.0, 0.0, into)
    toes = tuple(name for name in animal.legs if name.startswith("pes"))
    legs("Feet.Leg", animal, "above", PALE, into, toes)
    base = np.asarray(table["animal"]["weight"])
    edges = np.array([[x, 0.0, z] for x, z in table["animal"]["outline"]])
    gone = {name: np.asarray(table["no_tail"][name]["weight"]) for name in tool.TAILS}
    places = [edges, *[at[None, :] for at in gone.values()]]
    for way in SIDES:
        path = np.asarray(table["ways"][way]["tail_path"])[:, 1:]
        places += [base + float(table["tail"]["tails"][name]["share"]) * path for name in tool.TAILS]
    seen = over(np.concatenate(places), "above")
    left, right, foot, top = float(seen[:, 0].min()) - 0.10, float(seen[:, 0].max()) + 0.16, float(seen[:, 2].min()) - 0.05, float(seen[:, 2].max()) + 0.05
    unit = (right - left) / 60
    fenced("Feet.Edge", table, 0.12 * unit, INK, into)
    for way in SIDES:
        far = table["ways"][way][tool.MAIN]["farthest"]
        path = np.asarray(table["ways"][way]["tail_path"])[:, 1:]
        for name in tool.TAILS:
            marks(f"Feet.Path.{way}.{name}", over(base + float(table["tail"]["tails"][name]["share"]) * path, "above", 1.0), 0.30 * unit, TONE[name], into)
            at = base + np.asarray(far["weight_moved_m"][name])
            dot(f"Feet.Far.{way}.{name}", at, "above", 0.75 * unit, TONE[name], into, 3.0)
            across, up = told_at(at, "above")
            said, out = f"{abs(far['weight_moved_m'][name][RIGHT]):.2f} m", 1.0 if way == "left" else -1.0
            # The lightest tail's figure stands inside the curve, the heaviest's outside it and the middle one's past the box, where nothing else is.
            if name == tool.TAIL:
                view.words(said, float(edges[:, 0].max()) + 0.8 * unit, up - 0.35 * unit, 0.95 * unit, into, TONE[name], y=-2 * NEARER)
            else:
                by = out if name == "heavy" else -out
                view.words(said, across, up + (1.3 if by > 0 else -2.1) * unit, 0.95 * unit, into, TONE[name], align="CENTER", y=-2 * NEARER)
    for name, at in gone.items():
        dot(f"Feet.NoTail.{name}", at, "above", 0.75 * unit, TONE[name], into)
        across, up = told_at(at, "above")
        view.words(f"no tail, {percent(table['tail']['tails'][name]['share'])}", across, up - 2.1 * unit, 0.95 * unit, into, TONE[name], align="CENTER", y=-2 * NEARER)
    dot("Feet.Weight", base, "above", 0.9 * unit, INK, into, 4.0)
    across, up = told_at(base, "above")
    view.words("standing", across - 1.4 * unit, up - 0.35 * unit, 0.95 * unit, into, INK, align="RIGHT", y=-2 * NEARER)
    for line, said, by in ((float(edges[:, 2].max()), "right foot", -3.0), (float(edges[:, 2].min()), "left foot", 2.3)):
        view.words(said, float(edges[:, 0].min()), -line + by * unit, 0.85 * unit, into, INK, y=-2 * NEARER)
    needs = table["one_foot"][0]["needs_m"]
    tails = table["tail"]["tails"]
    head = headed(
        "How far the tail carries the whole animal's weight",
        [
            (
                f"The black box is what the two feet touch, {2 * needs:.2f} m from side to side. Each line of dots is the weight as the tail swings until something ends it, for a tail of {percent(tails['light']['share'])},"
                f" {percent(tails['middle']['share'])} and {percent(tails['heavy']['share'])} of the animal, pale to dark. The large dots are where it is farthest to the side. To stand on one foot it has to reach that foot's"
                f" line, {needs:.2f} m away."
            ),
            "From above · ahead is to the right and the animal's left is up · pale: the foot bones, of which the model has one toe in three",
        ],
        left, top, unit, into,
    )
    credited(left, foot - 1.0 * unit, unit, into)
    return left - unit, right + unit, foot - 4.6 * unit, top + head


def stage(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], animal: tool.Animal) -> dict[str, tuple[float, float, float, float]]:
    """Everything the pictures show, staged in an empty scene. The pictures' boxes are handed back."""
    emptied()
    meshes: dict[str, Any] = {}
    return {"side": from_the_side(table, tail, animal, meshes), "above": from_above(table, tail, own, animal, meshes), "feet": at_the_feet(table, animal)}


# What follows checks the saved scene, and uses none of the functions above that place a thing.


def held_up(table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], animal: tool.Animal) -> tuple[list[str], dict[str, int]]:
    """What in the scene is not as the table has it, and what was looked at."""
    faults: list[str] = []
    looked = {"tails": 0, "parts": 0, "leg_bones": 0, "dots": 0, "path_marks": 0, "lines": 0}
    base = {name: stands(found(f"{name}.Origin")) for name in ("Side", "Above", "Feet")}
    seen_from = {"Side": "side", "Above": "above", "Feet": "above"}

    def off(name: str, there: tuple[float, float], place: Any) -> bool:
        picture = name.split(".")[0]
        wanted = placed(seen_from[picture], place)
        return math.hypot(there[0] - base[picture][0] - wanted[0], there[1] - base[picture][1] - wanted[1]) > EXACT

    def solid(name: str, corners: Any, faces: Any) -> None:
        thing = found(name)
        if len(thing.data.vertices) != len(corners) or len(thing.data.polygons) != len(faces):
            faults.append(f"{name}: not the bone it is named for, corner for corner")
        elif any(off(name, corner(thing, thing.data.vertices[k].co), corners[k]) for k in (0, len(corners) // 3, len(corners) // 2)):
            faults.append(f"{name}: the bone is not where the pose puts it")

    def copied(name: str, turns: Mapping[str, float]) -> None:
        looked["tails"] += 1
        for k, shape in enumerate(tail.posed(turns)):
            looked["parts"] += 1
            solid(f"{name}.{k}", [animal.seat[:3, :3] @ one + animal.seat[:3, 3] for one in shape.corners], shape.faces)

    def coloured(name: str, colour: Any) -> None:
        if max(abs(float(one) - float(two)) for one, two in zip(found(name).color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in the colour of what it stands for")

    def dotted(name: str, place: Any, colour: Any) -> None:
        looked["dots"] += 1
        coloured(name, colour)
        if off(name, stands(found(name)), place):
            faults.append(f"{name}: the dot is not where the table has it")

    def followed(name: str, wanted: Any, colour: Any) -> None:
        coloured(name, colour)
        thing = found(name)
        corners = [thing.matrix_world @ one.co for one in thing.data.vertices]
        middles = [np.mean([list(one) for one in corners[k : k + 6]], axis=0) for k in range(0, len(corners), 6)]
        looked["path_marks"] += len(middles)
        if len(middles) != len(wanted):
            faults.append(f"{name}: {len(middles)} marks are on the path and the table has {len(wanted)} places")
        elif any(off(name, (float(mark[0]), float(mark[2])), place) for mark, place in zip(middles, wanted, strict=True)):
            faults.append(f"{name}: a mark of the path is not where the table has it")

    def edge(name: str) -> tuple[float, float, float, float]:
        looked["lines"] += 1
        thing = found(name)
        ends = [thing.matrix_world @ one.co for one in thing.data.vertices]
        across, up = [float(one[0]) for one in ends], [float(one[2]) for one in ends]
        return min(across), max(across), min(up), max(up)

    weight, centre = np.asarray(table["animal"]["weight"]), np.asarray(table["tail"]["centre"])
    far = {way: table["ways"][way][tool.MAIN]["farthest"] for way in SIDES}
    copied("Side.Tail", {})
    copied("Above.Rest", {})
    for way in SIDES:
        copied(f"Above.Far.{way}", turned(own, way, far[way]["share"]))
    for name, only in (("Side", ""), ("Above", ""), ("Feet", "pes")):
        for part, shape in animal.legs.items():
            if part.startswith(only):
                looked["leg_bones"] += 1
                solid(f"{name}.Leg.{part}", shape.corners, shape.faces)
    dotted("Side.Weight", weight, INK)
    dotted("Side.TailWeight", centre, BLUE)
    dotted("Above.Weight", weight, INK)
    dotted("Above.TailWeight", centre, BLUE)
    dotted("Feet.Weight", weight, INK)
    for name in tool.TAILS:
        dotted(f"Side.Rest.{name}", table["rest_of_body"][name]["centre"], TONE[name])
        dotted(f"Side.NoTail.{name}", [table["no_tail"][name]["weight"][0], 0.0, 0.0], TONE[name])
        dotted(f"Feet.NoTail.{name}", table["no_tail"][name]["weight"], TONE[name])
    for way in SIDES:
        path = table["ways"][way]["tail_path"]
        followed(f"Above.Path.{way}", [centre + np.asarray(row[1:]) for row in path if row[0] <= far[way]["share"]], BLUE)
        dotted(f"Above.TailWeight.{way}", centre + np.asarray(far[way]["tail_moved_m"]), BLUE)
        dotted(f"Above.Weight.{way}", weight + np.asarray(far[way]["weight_moved_m"][tool.TAIL]), INK)
        for name in tool.TAILS:
            followed(f"Feet.Path.{way}.{name}", [weight + table["tail"]["tails"][name]["share"] * np.asarray(row[1:]) for row in path], TONE[name])
            dotted(f"Feet.Far.{way}.{name}", weight + np.asarray(far[way]["weight_moved_m"][name]), TONE[name])
    outline = table["animal"]["outline"]
    ends = [x for x, _ in outline]
    ground, feet, plumb = edge("Side.Ground"), edge("Side.Feet"), edge("Side.Plumb")
    if abs(ground[2] + ground[3] - 2 * base["Side"][1]) > EXACT:
        faults.append("Side.Ground: the ground is not at nothing up")
    if max(abs(feet[0] - base["Side"][0] - min(ends)), abs(feet[1] - base["Side"][0] - max(ends))) > EXACT:
        faults.append("Side.Feet: the strip is not as long as what the feet touch")
    if max(abs((plumb[0] + plumb[1]) / 2 - base["Side"][0] - weight[0]), abs(plumb[3] - base["Side"][1] - weight[1])) > EXACT:
        faults.append("Side.Plumb: the line does not hang from the weight")
    for name in ("Above.Feet", "Feet.Edge"):
        at = base[name.split(".")[0]]
        for k, ((x0, z0), (x1, z1)) in enumerate(zip(outline, outline[1:] + outline[:1], strict=True)):
            strip = edge(f"{name}.{k}")
            middle = ((strip[0] + strip[1]) / 2 - at[0], (strip[2] + strip[3]) / 2 - at[1])
            # A strip is as wide past its ends as it is thick, so its long side less its short side is the way between its corners.
            long = abs((strip[1] - strip[0]) - (strip[3] - strip[2]))
            if math.hypot(middle[0] - (x0 + x1) / 2, middle[1] + (z0 + z1) / 2) > EXACT or abs(long - math.hypot(x1 - x0, z1 - z0)) > EXACT:
                faults.append(f"{name}.{k}: the edge is not where the feet's outline has it")
    return faults, looked


# The self-test's made-up animal.

COUNT = 4


def made() -> tuple[dict[str, Any], sweep.Chain, dict[str, dict[str, Any]], tool.Animal]:
    """A block and four bars behind it on two posts for legs, and the table the study finds for them."""

    def boxed(points: Any) -> tuple[float, Any]:
        """A block's volume and centre from its corners: Blender has nothing that finds a hull, and here every bone is a block."""
        low, high = np.asarray(points).min(axis=0), np.asarray(points).max(axis=0)
        return float(np.prod(high - low)), (low + high) / 2

    def mesh(low: tuple[float, float, float], high: tuple[float, float, float]) -> simm.Mesh:
        points, faces = block(low, high, 2)
        return simm.Mesh(points, tuple(tuple(int(one) for one in face) for face in faces))

    bones = [f"bone_{k + 1}" for k in range(COUNT)]
    centres = np.array([[-1.0 * k, 0.0, 0.0] for k in range(COUNT)])
    model = chain.model("a made-up tail", "root", bones, centres, np.stack([np.eye(3)] * COUNT), [["root"], *[[one] for one in bones]], bend.CAP)
    meshes = {"root": mesh((0.05, -0.3, -0.3), (0.6, 0.3, 0.3)), **{one: mesh((-0.95, -0.05, -0.05), (-0.05, 0.05, 0.08)) for one in bones}}
    tail = sweep.chained(model, meshes)
    lean = math.radians(10.0)
    seat = np.array([[1.0, 0.0, 0.0, 0.5], [0.0, math.cos(lean), -math.sin(lean), 2.0], [0.0, math.sin(lean), math.cos(lean), -0.2], [0.0, 0.0, 0.0, 1.0]])
    posts = {}
    for name, low, high in (("femur", (0.6, 0.2, -0.05), (0.7, 1.5, 0.05)), ("femur_L", (0.6, 0.2, -0.45), (0.7, 1.5, -0.35)), ("pes", (0.1, 0.0, -0.05), (1.2, 0.2, 0.05)), ("pes_L", (0.1, 0.0, -0.45), (1.2, 0.2, -0.35))):
        points, faces = block(low, high, 2)
        posts[name] = clear.Shape(points, faces, np.empty((0, 3)))
    animal = tool.Animal(
        ("pelvis", "femur", "femur_L"),
        np.array([700.0, 150.0, 150.0]),
        np.array([[0.6, 2.1, -0.2], [0.5, 1.0, 0.0], [0.5, 1.0, -0.4]]),
        0,
        seat,
        seat[:3, 3].copy(),
        {"ground": np.array([[0.1, 0.0], [1.2, 0.0]]), "ground2": np.array([[0.1, -0.4], [1.2, -0.4]])},
        posts,
    )
    limits = np.array([40.0, 35.0, 30.0, 25.0])
    own = {way: {"least": 0.8 * limits, "mean": limits, "most": 1.1 * limits} for way in swept.WAYS}
    told = {"ways": {way: {row: {"meets": None, "farthest": {"share": 0.5}} for row in swept.ROWS} for way in swept.WAYS}}
    walked = {"cases": {tool.CASE: {"carried_m": 0.5, "feet": {"lines_z": {"ground": 0.0, "ground2": -0.4}}}}}
    with mock.patch.object(tail_weight, "hull", boxed), mock.patch.object(tool, "STEEPER", {**tool.STEEPER, "share": 0.75, "behind": 1}):
        table = tool.study(animal, tail, own, told, walked)
    return table, tail, own, animal


def self_test() -> None:
    """Stage a made-up animal, see the saved scene held up, and see each spoiled scene noticed."""
    table, tail, own, animal = made()

    def moved(name: str, by: tuple[float, float, float]) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            thing.location = [thing.location[k] + by[k] for k in range(3)]

        return spoil

    def fewer(name: str, corners_gone: int, faces_gone: int) -> Callable[[], None]:
        def spoil() -> None:
            thing = found(name)
            corners = [list(one.co) for one in thing.data.vertices][corners_gone:]
            sides = [[k - corners_gone for k in face.vertices] for face in thing.data.polygons if min(face.vertices) >= corners_gone][faces_gone:]
            mesh = bpy.data.meshes.new("Fewer")
            mesh.from_pydata(corners, [], sides)
            thing.data = mesh

        return spoil

    def painted(name: str, colour: Any) -> Callable[[], None]:
        def spoil() -> None:
            found(name).color = colour

        return spoil

    def wider(name: str) -> Callable[[], None]:
        def spoil() -> None:
            found(name).scale = (1.05, 1.0, 1.0)

        return spoil

    aside, up = (0.02, 0.0, 0.0), (0.0, 0.0, 0.02)
    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a part of a swung tail moved": (moved("Above.Far.right.3", up), "Above.Far.right.3: the bone is not where"),
        "the hip moved": (moved("Side.Tail.0", up), "Side.Tail.0: the bone is not where"),
        "a face gone from a part": (fewer("Above.Rest.2", 0, 1), "Above.Rest.2: not the bone it is named for"),
        "a leg moved": (moved("Side.Leg.femur", aside), "Side.Leg.femur: the bone is not where"),
        "a foot moved": (moved("Feet.Leg.pes_L", up), "Feet.Leg.pes_L: the bone is not where"),
        "the animal's weight moved": (moved("Side.Weight", aside), "Side.Weight: the dot is not where"),
        "the tail's weight moved": (moved("Above.TailWeight.left", up), "Above.TailWeight.left: the dot is not where"),
        "the rest of the body moved": (moved("Side.Rest.heavy", aside), "Side.Rest.heavy: the dot is not where"),
        "the weight with no tail moved": (moved("Feet.NoTail.light", aside), "Feet.NoTail.light: the dot is not where"),
        "the weight at its farthest moved": (moved("Feet.Far.right.middle", up), "Feet.Far.right.middle: the dot is not where"),
        "a dot in another tail's colour": (painted("Feet.Far.left.light", TONE["heavy"]), "Feet.Far.left.light: not in the colour"),
        "a path in another tail's colour": (painted("Feet.Path.right.heavy", TONE["middle"]), "Feet.Path.right.heavy: not in the colour"),
        "a mark gone from a path": (fewer("Feet.Path.left.heavy", 6, 0), "Feet.Path.left.heavy: 20 marks are on the path and the table has 21"),
        "a path moved": (moved("Above.Path.right", up), "Above.Path.right: a mark of the path"),
        "the ground moved": (moved("Side.Ground", up), "Side.Ground: the ground"),
        "the feet's strip stretched": (wider("Side.Feet"), "Side.Feet: the strip"),
        "the plumb line moved": (moved("Side.Plumb", aside), "Side.Plumb: the line"),
        "an edge of the feet's outline moved": (moved("Feet.Edge.1", aside), "Feet.Edge.1: the edge"),
        "an edge of the feet's outline stretched": (wider("Above.Feet.0"), "Above.Feet.0: the edge"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        stage(table, tail, own, animal)
        bpy.ops.wm.save_as_mainfile(filepath=path)
        for said, (spoil, wanted) in spoiled.items():
            bpy.ops.wm.open_mainfile(filepath=path)
            if spoil is not None:
                spoil()
                bpy.context.view_layer.update()
            faults, looked = held_up(table, tail, own, animal)
            if wanted is None:
                if faults:
                    raise SystemExit(f"bones tail weight view self-test: the scene {said} is not held up: {faults[0]}")
                # Four tails of five parts, four leg bones in two pictures and two feet in the third.
                # Five dots of the weight as it stands, three of each tail in three places, and to each side the tail's weight, the animal's and one for each tail.
                # The ground, the strip and the plumb line, and four edges in two pictures.
                marks_ = sum(sum(row[0] <= table["ways"][way]["mean"]["farthest"]["share"] for row in table["ways"][way]["tail_path"]) + 3 * 21 for way in SIDES)
                wanted_looked = {"tails": 4, "parts": 4 * (COUNT + 1), "leg_bones": 10, "dots": 5 + 9 + 2 * 5, "path_marks": marks_, "lines": 3 + 8}
                if looked != wanted_looked:
                    raise SystemExit(f"bones tail weight view self-test: {looked} was looked at in the scene {said}, which holds {wanted_looked}")
            elif not any(wanted in fault for fault in faults):
                raise SystemExit(f"bones tail weight view self-test: {said}, and it was not noticed")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def film(args: argparse.Namespace, table: Mapping[str, Any], tail: sweep.Chain, own: Mapping[str, Mapping[str, Any]], animal: tool.Animal) -> tuple[Path, int]:
    """The tail swung to where its weight is farthest out to each side and back, and the animal's weight over its feet beside it."""
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    shot = view.group("Film")
    far = {way: table["ways"][way][tool.MAIN]["farthest"] for way in SIDES}
    shares = {name: float(one["share"]) for name, one in table["tail"]["tails"].items()}
    base, centre = np.asarray(table["animal"]["weight"]), np.asarray(table["tail"]["centre"])
    low, high = spread(tail, frame("above") @ animal.seat, [{}, *[turned(own, way, part * far[way]["share"]) for way in SIDES for part in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)]])
    # The ground under the feet, larger, stands to the right of the animal.
    beside = np.array([float(high[0]) + 1.9, 0.0, -float(base[RIGHT])])
    left, right = float(low[0]) - 0.4, beside[0] + 1.6
    across = max(right - left, float(high[2] - low[2]) / 0.66)
    half, middle = across / 2, (float((left + right) / 2), float(high[2] + low[2]) / 2 + 0.02 * across)
    data = bpy.data.cameras.new("Film")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
    camera = bpy.data.objects.new("Film", data)
    camera.location, camera.rotation_euler = (middle[0], -100.0, middle[1]), (math.radians(90), 0, 0)
    shot.objects.link(camera)

    def larger(at: Any) -> list[float]:
        """A place on the ground in the view beside the animal: ahead to the right, the animal's left up, the standing weight in the middle."""
        x, _, z = (float(one) for one in np.asarray(at) - base)
        return [beside[0] + CLOSER * x, -2 * NEARER, beside[2] - CLOSER * z]

    corners = np.array([larger([x, 0.0, z]) for x, z in table["animal"]["outline"]])
    thick = 0.0016 * across
    for one, other in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        near, end = np.minimum(one, other), np.maximum(one, other)
        view.bar("Film.Edge", near[0] - thick, end[0] + thick, near[2] - thick, end[2] + thick, -2 * NEARER + 1, INK, shot)
    size = across * 0.0205
    view.words("under the feet,", float(corners[:, 0].min()), float(corners[:, 2].max()) + 4.4 * size, size, shot, SOFT, y=-2 * NEARER)
    view.words(f"{CLOSER:.0f} times as large", float(corners[:, 0].min()), float(corners[:, 2].max()) + 3.0 * size, size, shot, SOFT, y=-2 * NEARER)
    fenced("Film.Feet", table, thick / 2, INK, shot)
    legs("Film.Leg", animal, "above", PALE, shot)
    meshes: dict[str, Any] = {}
    Copy("Film.Rest", tail, meshes, shot, frame("above", depth=2.0) @ animal.seat, pale)
    moving = Copy("Film.Swung", tail, meshes, shot, frame("above") @ animal.seat, bone)
    view.ball("Film.TailWeight", over(centre, "above", 2.0)[0].tolist(), 0.011 * across, BLUE, shot)
    dots = {name: view.ball(f"Film.Weight.{name}", larger(base), 0.009 * across, TONE[name], shot) for name in tool.TAILS}
    follow = found("Film.TailWeight")
    view.caption("A Tyrannosaurus tail swung to each side, and the animal's weight over its feet", camera, -half * 0.94, half * 0.90, across * 0.0245, shot)
    now, then = (view.caption("", camera, -half * 0.94, half * at, across * 0.0215, shot, colour) for at, colour in ((0.835, INK), (0.777, BLUE)))
    view.caption("from above · the animal's left is up · blue on the tail: the tail's own weight", camera, -half * 0.94, half * 0.72, across * 0.0175, shot, SOFT)
    view.caption(
        f"in the box, pale to dark: a tail of {', '.join(percent(shares[name]) for name in tool.TAILS)} of the animal", camera, -half * 0.94, -half * 0.76, across * 0.0175, shot, SOFT
    )
    for k, credit in enumerate((SPECIMEN, TAIL_CREDIT, LEG_CREDIT, MASS_CREDIT, OWN)):
        view.caption(credit, camera, -half * 0.94, -half * (0.815 + 0.038 * k), across * 0.0118, shot, SOFT)
    view.only(shot)
    scene.camera = camera
    w = tool.Weighed(animal, tail, np.array([row[0] for row in table["tail"]["held"]]), np.array([row[1:] for row in table["tail"]["held"]]))
    each, made_ = round(args.seconds * FPS), 0
    for way in SIDES:
        for step in range(each):
            # There and back, slower at the ends than in the middle.
            share = far[way]["share"] * 0.5 * (1.0 - math.cos(2.0 * math.pi * step / (each - 1)))
            turns = turned(own, way, share)
            moving.pose(turns)
            gone = w.tail_at(turns) - centre
            follow.location = over(centre + gone, "above", 2.0)[0].tolist()
            for name, thing in dots.items():
                thing.location = larger(base + shares[name] * gone)
            now.data.body = f"swung to the {way}, the joints turned {share * table['ways'][way][tool.MAIN]['turned_deg']:.0f}° in all"
            then.data.body = f"the tail's own weight {abs(gone[RIGHT]):.2f} m to the side, the animal's {shares[tool.TAIL] * abs(gone[RIGHT]):.2f} m of the {table['one_foot'][0]['needs_m']:.2f} m to one foot"
            made_ += 1
            scene.render.filepath = str(frames / f"{made_:04d}.png")
            bpy.ops.render.render(write_still=True)
    out = args.out / "tail-weight.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(made_),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(out)],
        check=True,
    )
    return out, made_


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    read = {name: json.loads(getattr(args, name).read_text(encoding="utf-8")) for name in ("table", "joints", "sides", "ups", "weighed", "walked")}
    table = read["table"]
    tail = swept.read(args.shapes, read["joints"])
    own = swept.limits(read, len(tail.parts) - 1)
    with np.load(args.poses, allow_pickle=False) as poses, np.load(args.legs, allow_pickle=False) as bones:
        animal = tool.standing(poses, bones, read["weighed"], read["walked"])
    boxes = stage(table, tail, own, animal)
    args.scene.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.scene))
    bpy.ops.wm.open_mainfile(filepath=str(args.scene))
    faults, looked = held_up(table, tail, own, animal)
    if faults:
        raise SystemExit("bones tail weight view: the saved scene is not as the table has it: " + "; ".join(faults[:5]))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.publish:
        args.publish.mkdir(parents=True, exist_ok=True)
    pictures = {}
    for name, box in boxes.items():
        view.only(bpy.data.collections[name.title()])
        pictures[name] = args.out / f"{name}.png"
        framed(name.title(), pictures[name], box, 1400, args.publish / f"{name}.webp" if args.publish else None)
    told = {
        "about": "what tools/bones_tail_weight_view.py found when it opened its saved scene again and set every bone, dot, path and line against the table",
        "version": table["version"],
        "blender": bpy.app.version_string,
        "faults": len(faults),
        **looked,
    }
    if args.publish:
        (args.publish / DRAWN).write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    shown = {"pictures": {name: str(path) for name, path in pictures.items()}, **told}
    if args.film:
        out, count = film(args, table, tail, own, animal)
        shown |= {"film": str(out), "frames": count}
    print(json.dumps(shown))


if __name__ == "__main__":
    main()
