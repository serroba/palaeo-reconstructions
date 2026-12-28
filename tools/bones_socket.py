"""Fit a sphere to each hip socket, of the published leg model and of the scanned hip, and say where each puts its joint.

Bones V10 laid the leg model's two ilia on the scanned hip and carried
the model's hip joint centres along. Nothing checked a centre against a
socket. This tool does, by the standard of Gatesy and others (2022): a
sphere fitted to the wall of a socket has the joint at its centre.

On the model, which has an ilium, a pubis and an ischium on each side,
the wall is what the joint file's own centre sees of the three, and the
sphere fitted to it says how the file's centre sits in its own socket.

The scanned hip has ilia and vertebrae in one surface and no pubis or
ischium, so each of its sockets is a roof with the vertebrae standing
beyond its open side. The roof is picked by carrying over the part of the
model's ilium that was counted in the model's wall, by the placing Bones
V10 found, and taking every point of the scan within a short way of it. A
sphere is fitted to the scan's own surface there.

How sure each centre is, is asked five ways: the share of points counted
is changed, the short way is changed, the carried part is shifted by 3 cm
each of six ways, each of eight wedges of the roof is left out in turn,
and the sphere trimesh fits alone is set beside the one fitted to the
distances. The same shifts are made on the model's own ilium, to say
what the rule does where the socket is whole. The line between the scan's
two centres is set against the long axis of its own vertebrae. And the
scan's right side is mirrored and laid on its left side, which asks
nothing of the model, to say where the scan itself puts the right
centre's mirror image.

Needs `bones.npz` from `just bones-inventory --build` and `joined.npz`
from `just bones-hip-join --build`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bones import fit, socket
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v13"
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
JOINED = ROOT / "build" / "bones" / "v10" / "joined.npz"
FOUND = ROOT / "docs" / "bones" / "v1" / "bones.json"
JOIN = ROOT / "docs" / "bones" / "v10" / "join.json"
OUT = ROOT / "docs" / "bones" / "v13" / "socket.json"
KEPT = ROOT / "build" / "bones" / "v13" / "socket.npz"

ALONG, UP, ACROSS = 0, 1, 2
AXES = ("along", "up", "across")
HIP = "tail.hip.1"
PUBIS = "leg.pubis3.asc"


@dataclass(frozen=True)
class Side:
    """One side of the animal: which way is out, its bones in the model, its joint centre there and its ilium as Bones V10 laid it."""

    sign: int
    ilium: str
    ischium: str
    centre: str
    laid: str

    def bones(self) -> tuple[str, str, str]:
        return (self.ilium, PUBIS, self.ischium)


SIDES = {
    "right": Side(1, "leg.ilium_R3.asc", "leg.ischium_R3.asc", "centre.hip", "laid.right.points"),
    "left": Side(-1, "leg.ilium_L3.asc", "leg.ischium_L3.asc", "centre.hip_L", "laid.left.points"),
}
# The three bones of a socket, in the order their surfaces are handed over.
PARTS = ("ilium", "pubis", "ischium")
# How many points are spread over each of the model's bones and over the scanned hip, besides their corners.
SPREAD = 150_000
HIP_SPREAD = 600_000
# The shares, the short ways, in metres, and the reaches, in metres, that are tried beside the ones used.
KEEPS = (0.6, 0.7, 0.8, 0.9, 1.0)
# The shares tried where a place looks for its own wall: with every point counted there is no rule left to tell a wall from what stands beyond it, and that is asked apart.
WALL_KEEPS = (0.6, 0.7, 0.8, 0.9)
NEARS = (0.01, 0.02, 0.03)
REACHES = (0.25, 0.30, 0.35)
# How far the carried part is shifted, in metres, each of six ways.
SHIFT = 0.03
# The scan's vertebrae are the points within this of its middle, in metres.
MIDLINE = 0.06
# A side of the scan is the points further from its middle than each of these, in metres, and the side it is laid on begins this much nearer the middle.
OUTSIDE = (0.0, 0.08, 0.12)
MARGIN = 0.03
# How many of a side's corners are mirrored and laid, the shares of them counted, where the fits are started, and how many steps a fit may take.
MIRRORED = 6000
MIRROR_KEEPS = (0.6, 0.8)
MIRROR_SPREAD = 400_000
STARTS_ALONG = (-0.10, -0.05, 0.0, 0.05, 0.10)
STARTS_UP = (-0.05, 0.0, 0.05)
STEPS = 3000
# Two startings end at one placing when they carry the centre to within this of each other, in metres.
ONE_ENDING = 0.01
# Which row of the mirror test the pictures draw: the whole side, with the share of points the other fits count.
MAIN_ROW = 1
# A placing read back from Bones V10's laid ilium has to put every corner within this of where that study put it, in metres.
EXACT = 1e-9
# A carried centre has to be the one Bones V10's table has, to this many metres.
SAME = 5e-4
WRITTEN = 6
AGREES = 1e-5

ABOUT = {
    "method": "a sphere is fitted to the wall of a socket and its centre is where the socket puts the joint, after Gatesy and others (2022), who pick the wall by hand. Here it is picked by a rule."
    " The sphere is the one that leaves the least sum of squares of how far the points counted lie from it, and only the share of the points that lie nearest to it is counted",
    "plan": "the choices this study made: how many directions a place looks in, how far off a wall can stand, the share of points counted, how near a point of the scan has to lie to a carried point,"
    " how many points are spread over each surface, and what is tried beside each of them",
    "model": "of each side of the leg model: the sphere fitted to what the joint file's hip joint centre sees of that side's ilium and ischium and of the pubis. from_file_cm is from the file's centre to the sphere's,"
    " along the body, up and across, and its length. seen_of and counted_of say how many of the points seen and of the points counted are of each bone, nearest_cm_of how near the nearest point seen of each bone lies to the sphere,"
    " covered the share of all directions, from the place last looked from, in which the point seen was counted,"
    " off_cm how far the points counted lie from the sphere. ilium_alone is the sphere fitted to the ilium's counted points and nothing else, and as_the_scan_is_asked the sphere fitted to the model's own ilium"
    " by the steps the scan is asked with, with the part shifted each of six ways as it is on the scan. strays_cm is the farthest the centre went from where it settled in ten turns more. tried lists the sphere found with each other share and reach, whether the place settled,"
    " and lost where it moved until it saw no wall. farthest_cm is the farthest any centre that settled lies from the one used. every_point_counted is the same search with no point left out, which is not the rule."
    " squares_cm is how far the centre of the sphere trimesh fits to the same points lies from it",
    "scan": "of each side of the scanned hip: carried is the model's centres as Bones V10's placing puts them, the file's and the model's own socket's. roof is the sphere fitted to the scan's own surface within"
    " the short way of the carried part of the model's ilium. from_carried_file_cm and from_carried_socket_cm are from those carried centres to the roof's. tried lists the sphere found with each other share"
    " and short way, with the carried part shifted each of six ways and with each wedge of the roof left out, and farthest_cm says for each kind how far the farthest of its centres lies from the one used."
    " reach_cm is the least and the most of those centres along each axis, from the one used. follows is how far the centre moves for a shift of the carried part, as a share of the shift",
    "both": "of the two sides together: how far apart the two centres are, for the model's file, the model's own sockets, the centres carried to the scan and the scan's own roofs, and for the last the least and the most"
    " over everything tried, each side's in turn with the other side's as used, and both sides' together where the same thing was tried on both. left_ahead_cm, left_higher_cm and across_m split the line"
    " between the scan's two centres. off_square_deg is how far that line is from square to the long axis of the scan's own vertebrae. mirrored lays the mirror image of the scan's right side on its left side,"
    " for each choice of how far from the middle a side begins and each share of points counted: endings lists how many startings ended at each placing and what was left between the counted points,"
    " image_ahead_cm is how far the placing moves the mirror image of the right side's carried centre, left_from_image_cm is from where that image lands to the left side's own centre,"
    " for the centres carried and for the roofs', and apart_by_image_m is how far apart the scan's own two sides put the joints when the right centre and its image are taken, and when the left and its image are."
    " mirrored_reach gives the least and the most of those over the rows",
}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="bones.npz from tools/bones_inventory.py --build")
    parser.add_argument("--joined", type=Path, default=JOINED, help="joined.npz from tools/bones_hip_join.py --build, for each ilium as it was laid")
    parser.add_argument("--found", type=Path, default=FOUND, help="the inventory's table, which names the deposits the bones are from")
    parser.add_argument("--join", type=Path, default=JOIN, help="the hip join study's table, whose carried centres these have to be")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--kept", type=Path, default=KEPT, help="where the points counted are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def cm(length: Any) -> Any:
    """Metres as centimetres, a number or a row of them."""
    if np.ndim(length) == 0:
        return 100.0 * float(length)
    return [100.0 * float(one) for one in np.asarray(length, dtype=np.float64)]


def cloud(shapes: Mapping[str, Any], name: str, count: int) -> Array:
    """A surface as points: its corners, and points spread over it."""
    corners = np.asarray(shapes[f"{name}.points"], dtype=np.float64)
    faces = np.asarray(shapes[f"{name}.faces"]).astype(np.int64)
    out: Array = np.vstack([corners, fit.spread(corners, faces, count)])
    return out


def told(found: socket.Sphere) -> dict[str, Any]:
    """A sphere as a table tells it."""
    off = found.off[found.kept]
    return {
        "centre": found.centre.tolist(),
        "radius_m": found.radius,
        "points": len(found.kept),
        "counted": int(found.kept.sum()),
        "off_cm": {"median": cm(np.median(off)), "most": cm(off.max())},
        "fitted": found.rounds,
        "settled": found.settled,
    }


def between(one: Array, other: Array) -> dict[str, Any]:
    """From one place to another: along the body, up and across, and how far in all, in centimetres."""
    step = np.asarray(other, dtype=np.float64) - np.asarray(one, dtype=np.float64)
    return {**{axis: cm(step[k]) for k, axis in enumerate(AXES)}, "length": cm(np.linalg.norm(step))}


def farthest(main: Array, others: Sequence[Array]) -> float:
    """How far the farthest of some centres lies from the one used, in centimetres."""
    return cm(max(float(np.linalg.norm(np.asarray(one) - main)) for one in others))


def attempt(surfaces: Sequence[Array], file: Array, looking: cKDTree, keep: float = socket.KEEP, reach: float = socket.REACH) -> dict[str, Any]:
    """One other way of asking the model's wall, and whether the place settled. A place that loses the wall has no centre."""
    row: dict[str, Any] = {"share": keep, "reach_m": reach}
    try:
        other = socket.wall(surfaces, file, reach=reach, keep=keep, looking=looking)
    except socket.NoWall:
        return {**row, "settled": False, "lost": True, "centre": None, "radius_m": None, "strays_cm": None}
    return {**row, "settled": other.settled, "lost": False, "centre": other.sphere.centre.tolist(), "radius_m": other.sphere.radius, "strays_cm": cm(other.strays)}


def modelled(shapes: Mapping[str, Any], side: Side, looking: cKDTree, spread: int = SPREAD) -> tuple[dict[str, Any], dict[str, Array]]:
    """One side of the leg model: the sphere fitted to what the file's hip joint centre sees of its three bones."""
    surfaces = [cloud(shapes, name, spread) for name in side.bones()]
    file = np.asarray(shapes[side.centre], dtype=np.float64)
    found = socket.wall(surfaces, file, looking=looking)
    if not found.settled or not found.sphere.settled:
        raise SystemExit("bones socket: the model's wall did not settle")
    ball = found.sphere
    counted = found.points[ball.kept]
    whose = found.owner[ball.kept]
    alone = socket.sphere(counted[whose == 0], keep=1.0)
    # The model's own ilium asked as the scan is asked: every point of it within the short way of its counted part.
    ilium = surfaces[0]
    asked = socket.sphere(ilium[socket.under(ilium, counted[whose == 0])])
    shifted = {name: cm(np.linalg.norm(roofed(ilium, part)[1].centre - asked.centre)) for name, part in shifts(counted[whose == 0])}
    tried = [attempt(surfaces, file, looking, keep=keep) for keep in WALL_KEEPS] + [attempt(surfaces, file, looking, reach=reach) for reach in REACHES]
    stayed = [np.asarray(row["centre"]) for row in tried if row["settled"]]
    every = attempt(surfaces, file, looking, keep=1.0)
    every["from_used_cm"] = None if every["centre"] is None else cm(np.linalg.norm(np.asarray(every["centre"]) - ball.centre))
    square, _ = socket.squares(counted)
    out = {
        "file_centre": file.tolist(),
        **told(ball),
        "seen_within_reach": len(found.points),
        "seen_of": {part: int((found.owner == k).sum()) for k, part in enumerate(PARTS)},
        "counted_of": {part: int((whose == k).sum()) for k, part in enumerate(PARTS)},
        "nearest_cm_of": {part: cm(ball.off[found.owner == k].min()) if (found.owner == k).any() else None for k, part in enumerate(PARTS)},
        "covered": found.covered,
        "turns": found.turns,
        "strays_cm": cm(found.strays),
        "from_file_cm": between(file, ball.centre),
        "ilium_alone": {"centre": alone.centre.tolist(), "radius_m": alone.radius, "from_whole_cm": between(ball.centre, alone.centre)},
        "as_the_scan_is_asked": {
            "centre": asked.centre.tolist(),
            "radius_m": asked.radius,
            "points": len(asked.kept),
            "from_whole_cm": between(ball.centre, asked.centre),
            "shifted_cm": shifted,
            "follows": {name: moved / cm(SHIFT) for name, moved in shifted.items()},
        },
        "tried": tried,
        "settled_of_tried": [len(stayed), len(tried)],
        "every_point_counted": every,
        "farthest_cm": farthest(ball.centre, stayed),
        "squares_cm": cm(np.linalg.norm(square - ball.centre)),
    }
    return out, {"wall": found.points, "counted": ball.kept, "owner": found.owner, "centre": ball.centre, "radius": np.array(ball.radius), "file": file, "part": counted[whose == 0]}


def placed(shapes: Mapping[str, Any], joined: Mapping[str, Any], side: Side) -> fit.Placing:
    """The placing Bones V10 gave an ilium, read back from where that study wrote its corners."""
    mine = np.asarray(shapes[f"{side.ilium}.points"], dtype=np.float64)
    theirs = np.asarray(joined[side.laid], dtype=np.float64)
    if mine.shape != theirs.shape:
        raise SystemExit("bones socket: the laid ilium is not the model's ilium, corner for corner")
    placing = fit.laid(mine, theirs)
    if float(np.abs(placing.put(mine) - theirs).max()) > EXACT:
        raise SystemExit("bones socket: the laid ilium is not the model's ilium turned and shifted")
    return placing


def roofed(hip: Array, part: Array, near: float = socket.NEAR, keep: float = socket.KEEP) -> tuple[NDArray[np.int64], socket.Sphere]:
    """Which of a bone's points lie within a short way of a part carried on to it, and the sphere fitted to them."""
    under = socket.under(hip, part, near)
    if len(under) < socket.FEWEST:
        raise SystemExit("bones socket: no point of the bone lies under the carried part")
    return under, socket.sphere(hip[under], keep)


def shifts(part: Array, by: float = SHIFT) -> list[tuple[str, Array]]:
    """A part shifted each of six ways: back and forward along the body, down and up, and each way across."""
    return [(f"{'+' if sign > 0 else '-'}{AXES[axis]}", part + sign * by * np.eye(3)[axis]) for axis in range(3) for sign in (-1, 1)]


def scanned(hip: Array, corners: int, part: Array, file: Array, own: Array, looking: cKDTree) -> tuple[dict[str, Any], dict[str, Array]]:
    """One side of the scanned hip: the sphere fitted to its own surface under the carried part, and everything tried beside it.

    The first `corners` of the hip's points are its corners, and which of
    them were counted is handed back for the pictures.
    """
    index, ball = roofed(hip, part)
    under = hip[index]
    tried: list[dict[str, Any]] = []

    def one(kind: str, what: Any, found: socket.Sphere) -> None:
        tried.append({"kind": kind, "what": what, "centre": found.centre.tolist(), "radius_m": found.radius, "from_used_cm": cm(np.linalg.norm(found.centre - ball.centre)), "settled": found.settled})

    for keep in KEEPS:
        one("share", keep, socket.sphere(under, keep))
    for near in NEARS:
        one("near", near, roofed(hip, part, near)[1])
    for name, moved in shifts(part):
        one("shifted", name, roofed(hip, moved)[1])
    wedge = socket.wedges(under, ball.centre)
    for k in range(socket.WEDGES):
        one("without", k, socket.sphere(under[wedge != k]))
    kinds = ("share", "near", "shifted", "without")
    centres = np.array([row["centre"] for row in tried]) - ball.centre
    square, _ = socket.squares(under[ball.kept])
    out = {
        "carried": {"file_centre": file.tolist(), "socket_centre": own.tolist()},
        "roof": {**told(ball), "covered": socket.covered(under[ball.kept], ball.centre, looking), "carried_part_points": len(part)},
        "from_carried_file_cm": between(file, ball.centre),
        "from_carried_socket_cm": between(own, ball.centre),
        "tried": tried,
        "farthest_cm": {kind: max(row["from_used_cm"] for row in tried if row["kind"] == kind) for kind in kinds},
        "reach_cm": {axis: [cm(centres[:, k].min()), cm(centres[:, k].max())] for k, axis in enumerate(AXES)},
        "follows": {row["what"]: row["from_used_cm"] / cm(SHIFT) for row in tried if row["kind"] == "shifted"},
        "squares_cm": cm(np.linalg.norm(square - ball.centre)),
    }
    counted = index[ball.kept]
    drawn = {"corners": counted[counted < corners], "tried": np.array([row["centre"] for row in tried])}
    return out, {"roof": under, "counted": ball.kept, "centre": ball.centre, "radius": np.array(ball.radius), "file": file, "own": own, "part": part, **drawn}


def long_axis(hip: Array, half: float = MIDLINE) -> tuple[Array, Array, float]:
    """The long axis of the scan's vertebrae: the line of greatest spread of its corners near its middle, pointing forward, a place on it, and the middle."""
    middle = (float(hip[:, ACROSS].min()) + float(hip[:, ACROSS].max())) / 2
    near = hip[np.abs(hip[:, ACROSS] - middle) < half]
    if len(near) < 3:
        raise SystemExit("bones socket: the scanned hip has no corners near its middle")
    at = near.mean(axis=0)
    line = np.linalg.svd(near - at, full_matrices=False)[2][0]
    return line * np.sign(line[ALONG]), at, middle


def off_square(right: Array, left: Array, line: Array) -> float:
    """How far the line between two centres is from square to an axis, in degrees."""
    step = np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)
    return float(np.degrees(np.arcsin(abs(float(step @ line)) / float(np.linalg.norm(step)))))


def side_of(points: Array, middle: float, sign: int, outside: float) -> Array:
    """The points of a bone that lie further than so far from its middle, on one side."""
    out: Array = points[sign * (points[:, ACROSS] - middle) > outside]
    return out


def mirror_laid(corners: Array, cloud_: Array, middle: float, centres: Mapping[str, tuple[Array, Array]], outside: float, keep: float) -> dict[str, Any]:
    """The mirror image of the scan's right side laid on its left side, and where that puts each right centre's image.

    `centres` gives, by name, a right centre and the left one it is set
    against.
    """
    right = side_of(corners, middle, 1, outside)
    if len(right) < MIRRORED:
        raise SystemExit("bones socket: a side of the scanned hip has too few corners to mirror")
    right = right[np.random.default_rng(0).choice(len(right), MIRRORED, replace=False)]
    mine = socket.mirrored(right, middle, ACROSS)
    onto = fit.Onto(side_of(cloud_, middle, -1, outside - MARGIN))
    shifts_ = [np.array([along, up, 0.0]) for along in STARTS_ALONG for up in STARTS_UP]
    fits = fit.many(mine, onto, fit.starts(mine.mean(axis=0), shifts_, [np.eye(3)]), keep=keep, steps=STEPS)
    probe = socket.mirrored(next(iter(centres.values()))[0], middle, ACROSS)
    ends = fit.endings(fits, probe, same=ONE_ENDING)
    if not ends:
        raise SystemExit("bones socket: no fit of the mirrored side settled")
    best = ends[0].fit
    placing = best.placing
    out: dict[str, Any] = {
        "outside_m": outside,
        "share": keep,
        "points": len(mine),
        "onto_points": len(onto.points),
        "startings": len(fits),
        "settled": sum(1 for one in fits if one.settled),
        "endings": [[end.count, cm(end.fit.near)] for end in ends],
        "turn_deg": fit.about(placing.turn).tolist(),
        "apart_cm": {"median": cm(np.median(best.apart)), "nine_in_ten": cm(np.quantile(best.apart, 0.9))},
    }
    for name, (mine_, theirs) in centres.items():
        plain = socket.mirrored(mine_, middle, ACROSS)
        image = placing.put(plain)
        back = socket.mirrored(placing.back().put(theirs), middle, ACROSS)
        out[name] = {
            "image": image.tolist(),
            "image_ahead_cm": between(plain, image),
            "left_from_image_cm": between(image, theirs),
            "apart_by_image_m": {"right_and_its_image": apart(mine_, image), "left_and_its_image": apart(back, theirs)},
        }
    return out


def reach_of(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    """The least and the most, over the rows of the mirror test, of what each says of one pair of centres."""
    ahead = [row[name]["image_ahead_cm"]["along"] for row in rows]
    left = [row[name]["left_from_image_cm"]["along"] for row in rows]
    far = [row[name]["left_from_image_cm"]["length"] for row in rows]
    widths = [width for row in rows for width in row[name]["apart_by_image_m"].values()]
    return {"image_ahead_cm": [min(ahead), max(ahead)], "left_ahead_of_image_cm": [min(left), max(left)], "left_from_image_cm": [min(far), max(far)], "apart_by_image_m": [min(widths), max(widths)]}


def apart(right: Sequence[float] | Array, left: Sequence[float] | Array) -> float:
    return float(np.linalg.norm(np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)))


def widths_tried(scan: Mapping[str, Any]) -> list[float]:
    """How far apart the two roofs' centres are with each thing tried.

    Each side's tried centres with the other side's as used, and both
    sides' together where one thing was tried on both. A wedge left out of
    one roof is not that wedge of the other, so those are not put together.
    """
    right, left = (np.asarray(scan[name]["roof"]["centre"]) for name in SIDES)
    out = [apart(row["centre"], left) for row in scan["right"]["tried"]] + [apart(right, row["centre"]) for row in scan["left"]["tried"]]
    out += [apart(mine["centre"], yours["centre"]) for mine, yours in zip(scan["right"]["tried"], scan["left"]["tried"], strict=True) if mine["kind"] != "without"]
    return out


def study(
    shapes: Mapping[str, Any], joined: Mapping[str, Any], join: Mapping[str, Any], spread: int = SPREAD, hip_spread: int = HIP_SPREAD, mirror_spread: int = MIRROR_SPREAD
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Everything this study finds, and the points it counted."""
    looking = cKDTree(socket.directions())
    hip = cloud(shapes, HIP, hip_spread)
    corners = np.asarray(shapes[f"{HIP}.points"], dtype=np.float64)
    model: dict[str, Any] = {}
    scan: dict[str, Any] = {}
    kept: dict[str, Any] = {}
    for name, side in SIDES.items():
        model[name], mine = modelled(shapes, side, looking, spread)
        placing = placed(shapes, joined, side)
        file, own = placing.put(mine["file"]), placing.put(mine["centre"])
        theirs = np.asarray(join[name]["centre"]["carried"], dtype=np.float64)
        if float(np.abs(file - theirs).max()) > SAME:
            raise SystemExit(f"bones socket: the {name} centre as carried here is not the one the hip join study's table has")
        scan[name], yours = scanned(hip, len(corners), placing.put(mine["part"]), file, own, looking)
        kept.update({f"model.{name}.{key}": value for key, value in mine.items()})
        kept.update({f"scan.{name}.{key}": value for key, value in yours.items()})
    line, at, middle = long_axis(corners)
    right, left = (np.asarray(scan[name]["roof"]["centre"]) for name in SIDES)
    step = right - left
    widths = widths_tried(scan)
    carried = {key: [np.asarray(scan[name]["carried"][key]) for name in SIDES] for key in ("file_centre", "socket_centre")}
    pairs = {"carried_file": (carried["file_centre"][0], carried["file_centre"][1]), "scan_roofs": (right, left)}
    wide = np.vstack([corners, fit.spread(corners, np.asarray(shapes[f"{HIP}.faces"]).astype(np.int64), mirror_spread)])
    rows = [mirror_laid(corners, wide, middle, pairs, outside, keep) for outside in OUTSIDE for keep in MIRROR_KEEPS]
    both = {
        "apart_m": {
            "model_file": apart(model["right"]["file_centre"], model["left"]["file_centre"]),
            "model_sockets": apart(model["right"]["centre"], model["left"]["centre"]),
            "carried_file": apart(carried["file_centre"][0], carried["file_centre"][1]),
            "carried_sockets": apart(carried["socket_centre"][0], carried["socket_centre"][1]),
            "scan_roofs": apart(right, left),
            "scan_roofs_tried": [min(widths), max(widths)],
        },
        "left_ahead_cm": cm(-step[ALONG]),
        "left_higher_cm": cm(-step[UP]),
        "across_m": float(step[ACROSS]),
        "midway_from_middle_cm": cm((right[ACROSS] + left[ACROSS]) / 2 - middle),
        "long_axis": {"direction": line.tolist(), "through": at.tolist(), "middle_across_m": middle, "half_width_m": MIDLINE},
        "off_square_deg": {
            "scan_roofs": off_square(right, left, line),
            "carried_file": off_square(carried["file_centre"][0], carried["file_centre"][1], line),
            "carried_sockets": off_square(carried["socket_centre"][0], carried["socket_centre"][1], line),
        },
        "mirrored": rows,
        "mirrored_reach": {name: reach_of(rows, name) for name in pairs},
    }
    kept.update({"scan.axis": line, "scan.axis_through": at, "sides": np.array(list(SIDES))})
    kept.update({"scan.image": np.asarray(rows[MAIN_ROW]["carried_file"]["image"]), "scan.roof_image": np.asarray(rows[MAIN_ROW]["scan_roofs"]["image"])})
    plan = {
        "directions": socket.DIRECTIONS,
        "reach_m": socket.REACH,
        "share": socket.KEEP,
        "near_m": socket.NEAR,
        "still_m": socket.STILL,
        "wedges": socket.WEDGES,
        "spread": {"each_model_bone": spread, "scanned_hip": hip_spread},
        "tried": {"shares": list(KEEPS), "nears_m": list(NEARS), "reaches_m": list(REACHES), "shift_m": SHIFT},
        "mirrored": {
            "outside_m": list(OUTSIDE),
            "margin_m": MARGIN,
            "shares": list(MIRROR_KEEPS),
            "points": MIRRORED,
            "onto_spread": mirror_spread,
            "starts": {"along": list(STARTS_ALONG), "up": list(STARTS_UP)},
            "steps": STEPS,
            "same_m": ONE_ENDING,
            "drawn_row": MAIN_ROW,
        },
    }
    return {"plan": plan, "model": model, "scan": scan, "both": both}, kept


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    sources = json.loads(args.found.read_text(encoding="utf-8"))["sources"]
    join = json.loads(args.join.read_text(encoding="utf-8"))
    for which in ("leg", "tail"):
        if join["source"][which]["sha256"] != sources[which]["sha256"]:
            raise SystemExit("bones socket: the hip join study's table was not written from the archives the inventory read")
    with np.load(args.shapes, allow_pickle=False) as shapes, np.load(args.joined, allow_pickle=False) as joined:
        found, kept = study(shapes, joined, join, SPREAD, HIP_SPREAD, MIRROR_SPREAD)
    table = {
        "about": ABOUT,
        "version": VERSION,
        "source": {
            **{which: {key: sources[which][key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")} for which in ("leg", "tail")},
            "tables": {"found": json.loads(args.found.read_text(encoding="utf-8"))["version"], "join": join["version"]},
            "laid": named(args.joined, ROOT),
        },
        **tidy(found, WRITTEN),
    }
    both, scan = found["both"], found["scan"]
    reach = both["mirrored_reach"]["carried_file"]
    said = (
        f"bones socket: the scan's own roofs put the hip joints {both['apart_m']['scan_roofs']:.3f} m apart ({both['apart_m']['scan_roofs_tried'][0]:.3f} to {both['apart_m']['scan_roofs_tried'][1]:.3f} m over what was tried)"
        f" where the carried centres are {both['apart_m']['carried_file']:.3f} m apart · the right roof's centre lies {scan['right']['from_carried_file_cm']['length']:.1f} cm from the centre carried there"
        f" and the left's {scan['left']['from_carried_file_cm']['length']:.1f} cm · the left roof's centre is {both['left_ahead_cm']:.1f} cm ahead of the right's,"
        f" and the line between them {both['off_square_deg']['scan_roofs']:.1f}° from square to the scan's own vertebrae"
        f" · the scan's right side mirrored and laid on its left puts the right carried centre's image {reach['image_ahead_cm'][0]:.1f} to {reach['image_ahead_cm'][1]:.1f} cm ahead of its plain mirror image,"
        f" and the left carried centre is {reach['left_ahead_of_image_cm'][0]:.1f} to {reach['left_ahead_of_image_cm'][1]:.1f} cm ahead of that image"
    )
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        gap = differing(saved, json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones socket: the saved table is not what was found: {gap}")
        print(said + f" · agrees with {args.out.name}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.kept.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.kept, **kept)
    print(said)


if __name__ == "__main__":
    main()
