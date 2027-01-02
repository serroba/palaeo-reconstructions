"""Stand a Velociraptor up in the chicken's skin, with no more known of it than published outlines.

    python tools/bones_velociraptor.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_velociraptor_view.py -- --join
    python tools/bones_velociraptor.py --chicken Chicken.zip --theropods Theropods.zip --volumes scripts.zip --tinamou Tinamou.zip

The first lays the chicken's skin over the outlines and makes the parts a
chicken does not have. The second joins them into one skin. The third measures
that, tries the way of laying on a tinamou, whose skin is known, and writes the
table, or with `--verify` fails unless the saved table is what is found. It needs
the chicken as `tools/bones_wing.py` left it, and for the trial what
`tools/bones_tinamou.py` needs.

No scan of a Velociraptor's bones is used. Dempsey and others published the
convex hull of every part of one, standing with its back level and its limbs
straight down. Macaulay and others published the chicken's bones in that same
pose. So no bone has to be turned to find how it lies on the other, and
`tools/bones/outlined.py` carries the skin from hull to hull.

The skin over the neck, the trunk and the limbs down to the wrists and the
ankles is the chicken's. The head, the fingers and the toes are the outlines
themselves under an even skin. How much flesh the tail has, and what fills the
corner between it and the hips, are guesses, and so is the pose. Every corner of
the skin is kept with which of the three it is.

There is no living Velociraptor to hold this to. What can be tried is the way,
on the tinamou, as if only the outlines of its bones were known.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_join as join
import bones_mend as mended
import bones_tinamou as bird
import bones_wing as folded
import numpy as np
from bodyvolume import estimate, lengths, skeleton, source
from bones import coat, cuts, outlined, skin, soft, tailor
from bones.mend import Whole
from bones.outlined import Room
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v50"
OUT = ROOT / "docs" / "bones" / "v50" / "velociraptor.json"
BUILD = ROOT / "build" / "bones" / "v50"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
AGREES, WRITTEN = 6e-3, 4
ANIMAL = "Velociraptor"
SOURCES: dict[str, Any] = {
    "base": mended.SOURCES["scan"],
    "outlines": {"doi": "10.6084/m9.figshare.27283401", "file": "Theropods.zip", "sha256": skeleton.THEROPODS_SHA256, "animal": ANIMAL},
    "volumes": bird.SOURCES["volumes"],
    "trial": bird.SOURCES["other"],
}
TRUNK, HEAD, NECK, TOES = "trunk", "head", "neck", "toes"
LEG, ARM = ("thigh", "shank", "foot"), ("upper arm", "forearm", "hand")
# The joints those bones run between.
HIND, FORE = ("hip", "knee", "ankle", "toe_base"), ("shoulder", "elbow", "wrist", "finger_tip")
# What the authors of the birds call each bone in the pose they stood it in.
STOOD = {TRUNK: "TorsoTail", HEAD: "Skull", "thigh": "Femur", "shank": "Shank", "foot": "MTs", "upper arm": "Humerus", "forearm": "Forearm", "hand": "Manus"}
# The chicken's own bone, without its side.
BONES = {part: own.split(".")[1] for part, (_, _, own) in bird.LIMBS.items()}
# The birds' pose looks down the third axis, with the second up and the first to its right. The outlines look along the first, with the second up and the third to the right.
AHEAD = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
# A bird stands there with its wings held straight out, and is given them hanging down with the same edge ahead.
HANGING = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# Which way each bone lies in the birds' pose: its axis, the two across it, and which way along it runs.
LIES = {TRUNK: (2, (0, 1), -1.0), HEAD: (2, (0, 1), -1.0), **{part: (1, (0, 2), -1.0) for part in LEG}, **{part: (0, (1, 2), 1.0) for part in ARM}}
# In millimetres behind the chicken's hip: what of its trunk's bones is further back is its tail, which the outline of the other trunk leaves out.
BEHIND = 52.0

# Where that scrap is on the chicken as it was scanned.
SCRAP = (-45.3, 11.3, -82.0)
# A crocodilian's tail muscle is halved, as that of these animals was greatly reduced.
HALF = 0.5
# What hangs behind the chicken's trunk, its own tail, is drawn in so as to lie within the other's: along, across, and over how many millimetres.
DRAWN = (0.35, 0.25, 30.0)
# The chicken's own head is made so much smaller, along and across, and so lies within the other's.
HIDDEN = np.array([0.6, 0.4, 0.4])
# Three kinds of skin.
KINDS = ("carried", "outline", "guessed")
# The parts of the body the authors of the birds list, and which are on both sides.
TWICE = ("Humeral", "Forearm", "Hand", "Thigh", "Shank", "MT", "Pes")



@dataclass(frozen=True)
class Plan:
    """What is particular to one animal that is known by its outlines: what they are called, and what was chosen for it, in millimetres and degrees."""

    name: str
    # Which outlines each of its bones is, its tail's from the front back, and its neck's from the back forwards.
    outlines: Mapping[str, tuple[str, ...]]
    tail: tuple[str, ...]
    necks: tuple[str, ...]
    # The skin over a part that is only an outline.
    over: float
    # The upper arm points back and down by so much, and its elbow opens forwards, each so much outwards for one along.
    arm: tuple[float, float, float]
    # The leg is turned in until the foot is under the hip, and the snout is so far down.
    inwards: float
    nose: float
    # The fingers from the first to the third are spread by so much and bent towards the palm.
    spread: tuple[float, ...]
    bent: float
    # The toes from the outside in: each is turned out by so much, and up from straight on.
    toes: Mapping[str, tuple[float, float]]
    # How much of a crocodilian's flesh the tail has, or nothing where it is only under the even skin.
    flesh: float | None
    # Where the filling behind the hips meets the trunk and the tail, along the outlines, and from where to where the hips are the outline itself.
    hips: tuple[float, float]
    roots: tuple[float, float]
    rear: tuple[float, float]
    # How much of the top of a finger and of a toe is its knuckle, and how far into the back of the head the neck goes.
    knuckles: tuple[float, float]
    nape: float
    # Whether the outlines lie a little to one side, and are to be moved onto the middle line and given both sides alike.
    evened: bool = False
    # Whether the chicken's neck is straightened before its room is held to the other's, whose outline is of a straight neck. It should be. Bones V50 did not, which left the Velociraptor's neck too thin, and that study is kept as it was.
    straight: bool = False
    # How far round it the skin is drawn flat where the scan has a scrap of skin sticking up from the left shoulder. Bones V50 left it on.
    flat: float = 0.0
    # How deep the tail is behind the hips: so far along the outlines, so deep. The filling then follows that, and not a straight line from the hips to the roots. Its width still goes in one.
    sweep: tuple[tuple[float, float], ...] = ()


VELOCIRAPTOR = Plan(
    name=ANIMAL,
    outlines={TRUNK: ("Torso",), "thigh": ("Thigh",), "shank": ("Shank",), "foot": ("MT",), "upper arm": ("UpperArm",), "forearm": ("Forearn",), "hand": ("Wrist",)},
    tail=("Tail1", "Tail2"),
    necks=("Neck3", "Neck2", "Neck1"),
    over=2.5,
    arm=(50.0, 0.2, 0.45),
    inwards=5.0,
    # As far down as the chicken's.
    nose=8.0,
    spread=(15.0, 0.0, -10.0),
    bent=15.0,
    toes={"IV": (7.0, 0.0), "III": (0.0, 0.0), "II": (-4.0, 55.0), "I": (0.0, -45.0)},
    flesh=HALF,
    hips=(-60.0, -90.0),
    roots=(-215.0, -240.0),
    rear=(-95.0, 10.0),
    knuckles=(6.0, 8.0),
    nape=3.0,
)

ABOUT = {
    "units": "millimetres, litres, degrees, or times as much",
    "trial": "how far the tinamou's own skin is from the chicken's carried to it, by the middle one of the places asked after and by nine in ten, and which side it is on: more than nothing where the tinamou is the fuller. bones: with its bones known, as in Bones V49. outlines: with only their hulls. straight: with only their hulls, each bone stretched as a whole. All three with the breast filled. bare: outlines with the breast as it is",
    "neck": "how many times as wide as the chicken's the tinamou's neck is, by its bones and by their hulls",
    "stood": "how far each of the chicken's bones, turned from the pose it was published in to how it lay, is from the bone that lay there, by the middle corner",
    "laid": "how many times as long and as wide as the chicken's each of the Velociraptor's bones is, by its hull",
    "joints": "where the joints are in the pose chosen: ahead of the hip's middle, up, and to the right",
    "flesh": "how many times as much as its hull each part that is not the chicken's holds, before it is joined, and the middle one of the birds the authors list, or of their crocodilians for the tail",
    "skin": "the joined skin. litres: how much it holds; centre: the middle of that; base, tip: how far ahead the longest toe begins and ends; under: how far along that toe the centre is over; ground: how high the soles are; kinds: how much of its surface is the chicken's skin carried over, the outlines themselves, and guessed; moved: how far taking the edges off moved it, by the middle corner and the furthest; let: how much of the skin was then let out over the corners of the outlines, and by how much at most",
    "tails": "how far along the longest toe the middle would be over if the tail had no flesh beyond its outline, and if it had all of a crocodilian's, where it is given half",
    "rule": "how much each part would hold if it took as many times the room of its hull as in the birds the authors list, by the one a quarter of the way up, the middle one and the one three quarters up, in litres, with both sides counted. The tail's are by their crocodilians. all: together",
    "out": "how many in a hundred of the corners of the outlines are outside the skin, and how far the furthest is",
    "chosen": "what nothing measured gave",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones velociraptor: {message}")


# Turning things.


def about(axis: int, degrees: float) -> Array:
    """A turn by so much about one of the axes, the way a right hand's fingers go."""
    way = np.zeros(3)
    way[axis] = 1.0
    return coat.about(way, degrees)


def square(one: Array, other: Array) -> Array:
    """Three ways square to each other, as columns: the first along one, and the second as near to another as can be."""
    first = one / np.linalg.norm(one)
    second = other - (other @ first) * first
    second = second / np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


def turned(points: Array, by: Array, at: Array) -> Array:
    """Places turned about one of them."""
    out: Array = (points - at) @ by.T + at
    return out


# The birds as their authors stood them.


def standing(path: Path, animal: str, sha256: str, parts: Sequence[str]) -> dict[str, Array]:
    """The corners of a bird's bones in the pose they were published in."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        fail(f"{path.name} is not the scan this study read")
    with zipfile.ZipFile(path) as archive:
        lines = {part: archive.read(f"{animal}/Bones/{STOOD.get(part, 'Neck')}.obj").split(b"\n") for part in parts}
    return {part: np.array([line.split()[1:4] for line in some if line.startswith(b"v ")], dtype=float) for part, some in lines.items()}


def back(base: bird.Base, bones: Mapping[str, Array]) -> tuple[dict[str, Array], dict[str, float]]:
    """The turn that takes each bone of the chicken from that pose to where it lay, and how far off it then is."""

    def one(part: str) -> tuple[Array, float]:
        there = base.bones[part if part in (TRUNK, HEAD) else f"right.{BONES[part]}"]
        lay, _ = bird.put_on(bones[part], there)
        middle = bones[part].mean(axis=0)
        by = tailor.matrix(lay.turn, lay.move + (lay.size - 1.0) * lay.turn @ middle)
        return by, float(np.median(cKDTree(there).query(tailor.moved(bones[part][::7], by))[0]))

    with ThreadPoolExecutor(coat.WORKERS) as pool:
        found = dict(zip(bones, pool.map(one, bones), strict=True))
    return {part: by for part, (by, _) in found.items()}, {part: off for part, (_, off) in found.items()}


def corners(points: Array) -> Array:
    out: Array = points[ConvexHull(points).vertices]
    return out


def part_of(name: str) -> str:
    """Which part of the body a bone of the chicken's rig moves."""
    name = bird.owner(name)
    bone = name.split(".")[-1]
    for part, own in BONES.items():
        if bone == own:
            return part
    if "RHD" in bone:
        return TOES
    return NECK if name.startswith(f"{NECK}.") else name


# The trial on the tinamou.


def worn(chosen: bird.Base, rest: Mapping[str, Array], lies: Mapping[str, Array], necks: Array, across: Array, over: Mapping[str, Callable[[Array], Array]]) -> Array:
    """The chicken's skin laid on the tinamou: every bone's places are turned to how it stood, put over the other's there, and turned to how the other's lay. The neck's go by their own maps, and a leg or a wing that was not scanned goes by the mirror."""
    out = np.zeros_like(chosen.points)
    for n, name in enumerate(chosen.names):
        some = chosen.shares[:, n] > 0.0
        part, side = part_of(name), name.split(".")[0]
        points = chosen.points[some]
        if part == NECK:
            there = tailor.moved(points, necks[n])
        else:
            part = "foot" if part == TOES else part
            limb, fore = part in BONES, part in ARM
            if limb and side == "left":
                points = tailor.moved(points, np.linalg.inv(chosen.mirrors["fore" if fore else "hind"]))
            there = tailor.moved(over[part](tailor.moved(points, np.linalg.inv(rest[part]))), lies[part])
            # Only the left leg and the right wing of the tinamou were scanned.
            if limb and side != ("right" if fore else "left"):
                there = tailor.moved(there, across)
        out[some] += chosen.shares[some, n, None] * there
    return out


def narrower(chicken: Array, tinamou: Array) -> float:
    """How many times as wide the other neck is, by how much room its hull has along it, both standing."""
    rooms = [float(ConvexHull(one).volume) / float(np.ptp(one[:, 2])) for one in (chicken, tinamou)]
    return float(np.sqrt(rooms[1] / rooms[0]))


def tried(base: bird.Base, rest: Mapping[str, Array], chicken: Mapping[str, Array], tinamou: Mapping[str, Array], scan: Path, times: float) -> dict[str, Any]:
    """Lay the chicken's skin on the tinamou as if only the hulls of its bones were known, and hold it to the tinamou's own."""
    here = bird.lain(scan, bird.FITTED)
    across = bird.mirror(here)
    own, fit, faces = bird.owned(bird.JOINED, scan, here), bird.fitted(base, here), coat.halved(base.faces)
    hulls = [{part: corners(points) for part, points in one.items()} for one in (chicken, tinamou)]
    wide = narrower(hulls[0][NECK], hulls[1][NECK])
    rooms = {part: (outlined.roomed(hulls[0][part], *LIES[part]), outlined.roomed(hulls[1][part], *LIES[part])) for part in STOOD}
    whole = {part: tailor.sized(hulls[0][part], hulls[1][part], np.eye(4)) for part in STOOD}
    known, necks = (bird.told(base, one, "own", across) for one in (fit, replace(fit, across=wide)))
    hull = {part: partial(outlined.carried, one=rooms[part][0], other=rooms[part][1]) for part in STOOD}
    stretched = {part: partial(tailor.moved, by=whole[part]) for part in STOOD}
    full, _ = bird.fuller(base, times)
    jobs: dict[str, Any] = {"bones": lambda: bird.carried(full, known), "outlines": lambda: worn(full, rest, here.maps, necks, across, hull), "straight": lambda: worn(full, rest, here.maps, necks, across, stretched), "bare": lambda: worn(base, rest, here.maps, necks, across, hull)}
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        found = dict(zip(jobs, pool.map(lambda job: bird.held(own, job(), faces), jobs.values()), strict=True))
    return {"trial": found, "neck": {"bones": fit.across, "outlines": wide}}


# The chicken in the pose the other is to have.


@dataclass(frozen=True)
class Posed:
    """The chicken standing with both legs alike: where its bones and its skin are, the line of its neck, the mirror between its sides, and the middle between its hips."""

    moves: dict[str, Array]
    points: Array
    neck: Array
    mirror: Array
    hip: Array


def posed(film: Mapping[str, Any], base: bird.Base, plan: Plan = VELOCIRAPTOR) -> Posed:
    """Take the moment of the walk at which the right foot is under the hip, let the right arm hang half open, and give the left side the same."""
    names = [str(name) for name in film["names"]]
    moment = folded.standing(film)
    moves = {name: film["moves"][n, moment].astype(float) for n, name in enumerate(names)}
    heads = {name: film["heads"][n].astype(float) for n, name in enumerate(names)}
    trunk = moves[TRUNK]
    shoulder, elbow, wrist = (heads[f"right.{BONES[part]}"] for part in ARM)
    down, outwards, opened = np.radians(plan.arm[0]), *plan.arm[1:]
    along = np.array([-np.cos(down), -np.sin(down), outwards])
    opens = np.array([np.sin(down), -np.cos(down), opened])
    way = square(along, opens) @ square(elbow - shoulder, wrist - elbow).T
    arm = tailor.matrix(way, tailor.moved(shoulder[None], trunk)[0] - way @ shoulder)
    for name in names:
        if name.startswith("right.") and part_of(name) in ARM:
            moves[name] = arm
    # The upper arm's helpers share out its twist against the trunk, as they do in the walk.
    upper, axis = f"right.{BONES['upper arm']}", (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
    helpers = [name for name in names if name.startswith(f"{upper}.twist.")]
    wrung = float(coat.twist((arm[:3, :3].T @ trunk[:3, :3])[None], axis)[0])
    for name in helpers:
        by = coat.about(axis, wrung * int(name.rsplit(".", 1)[1]) / len(helpers))
        moves[name] = arm @ tailor.matrix(by, shoulder - by @ shoulder)
    if f"{upper}.fold" in moves:
        moves[f"{upper}.fold"] = skin.between(trunk, arm, shoulder)
    middle = 0.5 * (heads[f"left.{BONES['thigh']}"] + heads[f"right.{BONES['thigh']}"])
    middle = tailor.moved(middle[None], trunk)[0]
    mirror = np.diag([1.0, 1.0, -1.0, 1.0])
    mirror[2, 3] = 2.0 * middle[2]
    for name in names:
        if name.startswith("left."):
            own = base.mirrors["fore" if part_of(name) in ARM else "hind"]
            moves[name] = mirror @ moves[name.replace("left.", "right.", 1)] @ np.linalg.inv(own)
    necks, _ = bird.necked(base)
    line = np.array([tailor.moved(heads[name][None], moves[name])[0] for name in (*necks, HEAD)])
    points = coat.dual(film["points"].astype(float), film["shares"].astype(float), np.array([moves[name] for name in names]))
    return Posed(moves, points, line, mirror, middle)


# The animal known by its outlines.


@dataclass(frozen=True)
class Fossil:
    """Its outlines by name, the separate ones of its fingers and toes, and its joints, in millimetres."""

    parts: dict[str, Array]
    fingers: list[Array]
    toes: dict[str, Array]
    joints: dict[str, Array]
    hulls: dict[str, float]
    plan: Plan = VELOCIRAPTOR


def fossil(path: Path, plan: Plan = VELOCIRAPTOR) -> Fossil:
    """Read it. The fingers come from the first to the third, which is from the front edge of the hand back, and the toes from the fourth to the first, which is from the outside in."""
    named_ = skeleton.read_obj(skeleton.member(path, f"{plan.name}.obj"))
    regions = skeleton.regions(named_)
    joints = {name: 1000.0 * np.array(at) for name, at in lengths.measured(regions)["joints"].items()}
    parts = {name: 1000.0 * part.points for name, part in named_.items()}
    fingers = sorted((1000.0 * piece for piece in skeleton.pieces(named_["MD"])), key=lambda one: -float(one[:, 0].mean()))
    toes = sorted((1000.0 * piece for piece in skeleton.pieces(named_["PD"])), key=lambda one: -float(one[:, 2].mean()))
    if len(fingers) != len(plan.spread) or len(toes) != len(plan.toes):
        raise SystemExit(f"bones {plan.name.lower()}: its outlines have {len(fingers)} fingers and {len(toes)} toes")
    there = Fossil(parts, fingers, dict(zip(plan.toes, toes, strict=True)), joints, {name: 1000.0 * region.each_piece for name, region in regions.items()}, plan)
    return evened(there) if plan.evened else there


def evened(there: Fossil) -> Fossil:
    """The same moved until the trunk is on the middle line, and every part of the middle together with itself in a mirror. Joints of the middle are on that line already."""
    plan = there.plan
    trunk = there.parts[plan.outlines[TRUNK][0]]
    aside = np.array([0.0, 0.0, 0.5 * float(trunk[:, 2].min() + trunk[:, 2].max())])
    middle = {*plan.outlines[TRUNK], *plan.tail, *plan.necks, HEAD.capitalize()}

    def both(points: Array) -> Array:
        return np.concatenate([points, points * [1.0, 1.0, -1.0]])

    return replace(
        there,
        parts={name: both(points - aside) if name in middle else points - aside for name, points in there.parts.items()},
        fingers=[one - aside for one in there.fingers],
        toes={name: one - aside for name, one in there.toes.items()},
        joints={name: at - aside if name in (*HIND, *FORE) else at for name, at in there.joints.items()},
    )


def rooms_of(chicken: Mapping[str, Array], there: Fossil) -> dict[str, tuple[Room, Room]]:
    """Each bone's hull in the chicken and in the other, both as the outlines stand."""
    out = {}
    for part, names in there.plan.outlines.items():
        mine = chicken[part] @ AHEAD.T
        if part == TRUNK:
            mine = mine[mine[:, 0] > -BEHIND]
        if part in ARM:
            mine = mine @ HANGING.T
        theirs = np.concatenate([there.parts[name] for name in names])
        lies: tuple[int, tuple[int, int], float] = (0, (1, 2), 1.0) if part == TRUNK else (1, (0, 2), -1.0)
        out[part] = outlined.roomed(corners(mine), *lies), outlined.roomed(corners(theirs), *lies)
    return out


def upright(part: str, rest: Mapping[str, Array]) -> Array:
    """From where a bone of the chicken lay to where it is as the outlines stand."""
    way = HANGING @ AHEAD if part in ARM else AHEAD
    return tailor.matrix(way, np.zeros(3)) @ np.linalg.inv(rest[part])


def put(here: Posed, there: Fossil, rest: Mapping[str, Array]) -> tuple[dict[str, Array], dict[str, Array]]:
    """The turn and the slide that take each of the outlines from the pose they stand in to the chicken's, and where its joints are then. The trunk stays as it is."""
    places, joints = {TRUNK: np.eye(4)}, {}
    chains = ((LEG, HIND, about(0, there.plan.inwards)), (ARM, FORE, np.eye(3)))
    for parts, along, more in chains:
        at = there.joints[along[0]]
        joints[along[0]] = at
        for part, first, last in zip(parts, along, along[1:], strict=False):
            way = more @ here.moves[f"right.{BONES[part]}"][:3, :3] @ np.linalg.inv(upright(part, rest))[:3, :3]
            places[part] = tailor.matrix(way, at - way @ there.joints[first])
            at = tailor.moved(there.joints[last][None], places[part])[0]
            joints[last] = at
    return places, joints


def necks(here: Posed, there: Fossil) -> tuple[cuts.Line, cuts.Line, float]:
    """The line of the chicken's neck, the same one as long as the other's in its place, and how many times as wide that is, by how much room the hulls have along it."""
    first, last = (there.parts[name] for name in (there.plan.necks[0], HEAD.capitalize()))
    begins = np.array([0.5 * (there.parts["Torso"][:, 0].max() + first[:, 0].min()), float(np.median([0.5 * (one[:, 1].min() + one[:, 1].max()) for one in (there.parts[name] for name in there.plan.necks)])), 0.0])
    own = cuts.line(here.neck, np.array([0.0, 1.0, 0.0]))
    long = float(last[:, 0].min() - begins[0])
    times = long / own.long
    other = cuts.line(begins + times * (here.neck - here.neck[0]), np.array([0.0, 1.0, 0.0]))
    return own, other, times


def straightened(points: Array, thick: float = 10.0) -> Array:
    """A neck that stands along the third axis, with the middle of every slice of it, about a vertebra thick, moved onto one line."""
    middles = cuts.slices(points, thick)[::-1]
    return np.column_stack([points[:, n] - np.interp(points[:, 2], middles[:, 2], middles[:, n]) for n in (0, 1)] + [points[:, 2]])


def girth(chicken: Array, there: Fossil) -> float:
    """How many times as wide the neck is."""
    chicken = straightened(chicken) if there.plan.straight else chicken
    some = [there.parts[name] for name in there.plan.necks]
    room = sum(float(ConvexHull(one).volume) for one in some)
    long = max(one[:, 0].max() for one in some) - min(one[:, 0].min() for one in some)
    return float(np.sqrt(room / long / (ConvexHull(chicken).volume / np.ptp(chicken[:, 2]))))


def drawn_in(points: Array, room: Room) -> Array:
    """The chicken's tail, which hangs behind the hull of its trunk, drawn in."""
    along, across, over = DRAWN
    past = np.maximum(room.low - points[:, 0], 0.0)
    share = 1.0 - (1.0 - across) * np.minimum(past / over, 1.0)
    return np.column_stack([points[:, 0] + (1.0 - along) * past, points[:, 1:] * share[:, None]])


def dressed(here: Posed, there: Fossil, film: Mapping[str, Any], chicken: Mapping[str, Array], rest: Mapping[str, Array], places: Mapping[str, Array], joints: Mapping[str, Array]) -> tuple[Array, cuts.Line, dict[str, Any]]:
    """The chicken's skin over the outlines. Every bone says where it would have each place of the skin, and the place goes where they say by the share each has of it."""
    names = [str(name) for name in film["names"]]
    rooms = rooms_of(chicken, there)
    own, other, longer = necks(here, there)
    wider = girth(chicken[NECK], there)
    middles = 0.5 * (here.neck[:-1] + here.neck[1:])
    along = cuts.along(own, other, middles, wider, longer)
    groups: dict[tuple[str, str, int], list[int]] = {}
    for n, name in enumerate(names):
        part = part_of(name)
        groups.setdefault((name.split(".")[0] if name.startswith(("left.", "right.")) else "", part, int(name.split(".")[1]) if part == NECK else 0), []).append(n)
    toe = "right.RHDIIIa"
    toes = tailor.moved(film["heads"][names.index(toe)].astype(float)[None], here.moves[toe])[0]
    out = np.zeros_like(here.points)
    for (side, part, piece), some in groups.items():
        share = film["shares"][:, some].sum(axis=1).astype(float)
        asked = share > 0.0
        points = here.points[asked]
        if side == "left":
            points = tailor.moved(points, here.mirror)
        if part == NECK:
            points = tailor.moved(points, along[piece - 1])
        elif part == HEAD:
            points = other.at[-1] + (points - here.neck[-1]) * wider * HIDDEN
        elif part == TOES:
            # Drawn in under the ankle, where the other's toes begin.
            points = joints["toe_base"] + 0.3 * (points - toes)
        else:
            bone = TRUNK if part == TRUNK else f"right.{BONES[part]}"
            points = tailor.moved(points, upright(part, rest) @ np.linalg.inv(here.moves[bone]))
            if part == TRUNK:
                points = drawn_in(points, rooms[part][0])
            points = tailor.moved(outlined.carried(points, *rooms[part]), places[part])
        if side == "left":
            points = points * [1.0, 1.0, -1.0]
        out[asked] += share[asked, None] * points
    told = {part: [other_.long / own_.long, other_.wide / own_.wide] for part, (own_, other_) in rooms.items()}
    return out, other, {**told, NECK: [longer, wider]}


def flattened(points: Array, faces: NDArray[np.int64], tip: int, reach: float) -> Array:
    """The skin with every corner nearer than so much to one of them put in the middle of its neighbours, and the skin round those left as it was."""
    inner = np.linalg.norm(points - points[tip], axis=1) < reach
    sides = soft.edges(faces)
    sides = sides[inner[sides].any(axis=1)]
    which = np.cumsum(inner) - 1
    count = int(inner.sum())
    first, last = np.concatenate([sides, sides[:, ::-1]]).T
    mine = inner[first]
    first, last = which[first[mine]], last[mine]
    within = inner[last]
    each = coo_matrix((np.ones(int(within.sum())), (first[within], which[last[within]])), shape=(count, count))
    round_ = np.zeros((count, 3))
    np.add.at(round_, first[~within], points[last[~within]])
    out = points.copy()
    out[inner] = spsolve((diags(np.bincount(first, minlength=count).astype(float)) - each).tocsc(), round_)
    return out


def deepened(ring: Array, deep: float, wide: float) -> Array:
    """A slice of the tail whose lower half is drawn down until the whole is so deep, and which is drawn out from its middle until it is so wide."""
    (low, left), (high, right) = ring[:, 1:].min(axis=0), ring[:, 1:].max(axis=0)
    level, middle = 0.5 * (low + high), 0.5 * (left + right)
    under = np.minimum(ring[:, 1] - level, 0.0) * (deep - high + level) / (level - low)
    return np.column_stack([ring[:, 0], level + np.maximum(ring[:, 1] - level, 0.0) + under, middle + (ring[:, 2] - middle) * wide / (right - left)])


def swept(rings: Sequence[Array]) -> tuple[Array, Whole]:
    """One closed surface through slices that follow each other backwards, as corners and triangles that face outwards."""
    many, last = len(rings[0]), len(rings) - 1
    here = np.arange(many)
    after = np.roll(here, -1)
    sides = [np.concatenate([np.column_stack([a + here, a + after, a + many + after]), np.column_stack([a + here, a + many + after, a + many + here])]) for a in many * np.arange(last)]
    ends = [np.column_stack([np.zeros(many - 2, dtype=int), here[2:], here[1:-1]]), many * last + np.column_stack([np.zeros(many - 2, dtype=int), here[1:-1], here[2:]])]
    points, faces = np.concatenate(rings), np.concatenate([*ends, *sides]).astype(np.int64)
    return points, faces if coat.volume(points, faces) > 0.0 else faces[:, ::-1]


def pieces_of(there: Fossil, places: Mapping[str, Array], joints: Mapping[str, Array], neck: cuts.Line, tail: float | None) -> tuple[dict[str, tuple[Array, Whole, str]], dict[str, Array]]:
    """The parts that are not the chicken's, each a closed surface and which kind of skin it is, and the outlines themselves as they are posed. The tail is given so many times the room of its outline, or is only under the even skin."""
    plan = there.plan
    made: dict[str, tuple[Array, Whole, str]] = {}
    bare: dict[str, Array] = {name: tailor.moved(there.parts[name], places[part]) for part, names in plan.outlines.items() if part != TRUNK for name in names}

    def add(name: str, points: Array, kind: str, over: float, sides: bool = False) -> None:
        corner, faces = outlined.grown(points, over)
        if sides:
            made[f"right.{name}"] = corner, faces, kind
            made[f"left.{name}"] = corner * [1.0, 1.0, -1.0], faces[:, ::-1], kind
        else:
            made[name] = corner, faces, kind

    trunk = there.parts[plan.outlines[TRUNK][0]]
    room = outlined.roomed(corners(trunk), 0, (1, 2), 1.0, 0.01)

    def round_(one: Room, *at: float) -> Array:
        return np.concatenate([one.ring((x - one.low) / one.long) for x in at])

    add("hips", np.concatenate([trunk[trunk[:, 0] < plan.rear[1]], round_(room, *np.linspace(*plan.rear, 8))]), "outline", plan.over)
    wide = {name: there.parts[name] if tail is None else outlined.widened(there.parts[name], outlined.roomed(corners(there.parts[name]), 0, (1, 2), 1.0, 0.03), tail) for name in plan.tail}
    for name, points in wide.items():
        add(name.lower(), points, "outline" if tail is None else "guessed", plan.over)
    behind = outlined.roomed(corners(wide[plan.tail[0]]), 0, (1, 2), 1.0, 0.01)
    if plan.sweep:
        # The depths are of the skin, whose top is the even skin's thickness over the slice's. How wide it is goes in a straight line from the trunk's to the tail's.
        front, back = round_(room, plan.hips[1]), round_(behind, plan.sweep[-1][0])
        wides = np.interp([-x for x, _ in plan.sweep], [-front[0, 0], -back[0, 0]], [np.ptp(front[:, 2]), np.ptp(back[:, 2])])
        made["root"] = (*swept([*(round_(room, x) for x in plan.hips), *(deepened(round_(behind, x), deep - plan.over, wide) for (x, deep), wide in zip(plan.sweep, wides, strict=True))]), "guessed")
    else:
        add("root", np.concatenate([round_(room, *plan.hips), round_(behind, *plan.roots)]), "guessed", 0.0)
    head = there.parts["Head"]
    held = np.array([head[:, 0].min() + plan.nape, 0.5 * (head[:, 1].min() + head[:, 1].max()) + plan.nape, 0.0])
    bare["Head"] = (head - held) @ about(2, -plan.nose).T + neck.at[-1]
    add("head", bare["Head"], "outline", plan.over)
    add("palm", bare[plan.outlines["hand"][0]], "outline", plan.over, True)
    for n, (finger, spread) in enumerate(zip(there.fingers, plan.spread, strict=True), 1):
        knuckle = finger[finger[:, 1] > finger[:, 1].max() - plan.knuckles[0]].mean(axis=0)
        bare[f"finger{n}"] = tailor.moved(turned(finger, about(2, spread) @ about(0, plan.bent), knuckle), places["hand"])
        add(f"finger{n}", bare[f"finger{n}"], "outline", plan.over, True)
    for name, toe in there.toes.items():
        knuckle = toe[toe[:, 1] > toe[:, 1].max() - plan.knuckles[1]].mean(axis=0)
        at = tailor.moved(knuckle[None], places["foot"])[0]
        bare[f"toe{name}"] = (toe - knuckle) @ (about(1, -plan.toes[name][0]) @ about(2, 90.0 + plan.toes[name][1])).T + at
        add(f"toe{name}", bare[f"toe{name}"], "outline", plan.over, True)
    return made, {**bare, **{name: there.parts[name] for name in (*plan.outlines[TRUNK], *plan.tail)}}


def factors(path: Path) -> dict[str, list[float]]:
    """How many times the room of its hull the skin of each part takes, by the one a quarter of the way up, the middle one and the one three quarters up: in the birds, and for the tail in the crocodilians."""
    text = source.members(path)
    birds = source.animals(text[source.BIRDS], source.BIRD)
    crocodiles = [one for one in source.animals(text[source.OTHERS]) if one.group == source.CROCODILIAN]
    return {region: [float(one) for one in np.quantile([one.skin[region] / one.hull[region] for one in (crocodiles if region == "Tail" else birds) if one.has(region)], (0.25, 0.5, 0.75))] for region in estimate.REGIONS}


def ruled(there: Fossil, factor: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
    """How much each part holds by those."""
    out = {region: [(2.0 if region in TWICE else 1.0) * there.hulls[region] * one for one in factor[region]] for region in factor}
    return {**out, "all": [sum(one[n] for one in out.values()) for n in range(3)]}


def fleshed(plan: Plan, made: Mapping[str, tuple[Array, Whole, str]], bare: Mapping[str, Array], factor: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
    """How many times as much as its outlines each made part holds, and the middle one of the living animals."""
    groups = {"Head": {"head": "Head"}, "Tail": {name.lower(): name for name in plan.tail}, "Hand": {f"right.{name}": plan.outlines["hand"][0] if name == "palm" else name for name in ("palm", *(f"finger{n + 1}" for n in range(len(plan.spread))))}, "Pes": {f"right.toe{name}": f"toe{name}" for name in plan.toes}}
    return {region: [sum(coat.volume(*made[one][:2]) for one in some) / sum(float(ConvexHull(bare[one]).volume) for one in some.values()), factor[region][1]] for region, some in groups.items()}


def tails_of(there: Fossil, factor: Mapping[str, Sequence[float]], held: float) -> dict[str, float]:
    """How many times as much as it holds the tail would hold by other guesses. Where it was given flesh: with none beyond its outline, and with all of a crocodilian's. Where it was not: with half of a crocodilian's, and with all of it."""
    croc, plan = factor["Tail"][1], there.plan
    if plan.flesh is not None:
        return {"none": 1.0 / (plan.flesh * croc), "whole": 1.0 / plan.flesh}
    times = croc * sum(float(ConvexHull(there.parts[name]).volume) for name in plan.tail) / held
    return {"half": HALF * times, "whole": times}


# The joined skin.


def measured(joined: Mapping[str, Any], kept: Mapping[str, Any], factor: Mapping[str, Sequence[float]], there: Fossil) -> dict[str, Any]:
    """What the joined skin holds, where its middle is over, what kinds of skin it is of, and how well the outlines stay in it."""
    points, faces = joined["points"].astype(float), joined["faces"]
    triangles = coat.halved(faces)
    litres, centre = soft.held(points, faces)
    names = [str(name) for name in joined["names"]]
    kinds = dict(zip([str(name) for name in kept["pieces"]], [str(kind) for kind in kept["kinds"]], strict=True))
    area = 0.5 * np.linalg.norm(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1)
    of = np.array([KINDS.index(kinds[name]) for name in names])[joined["of"]]
    # A triangle is of the kind most of its corners are of.
    which = np.sort(of[triangles], axis=1)[:, 1]
    base, tip = kept["bones.points"][kept["bones.whose"] == "toeIII"][:, 0].min(), kept["bones.points"][kept["bones.whose"] == "toeIII"][:, 0].max()
    outside = -bird.off(kept["bones.points"], points, triangles)
    tails = [soft.held(kept[f"{name.lower()}.points"], kept[f"{name.lower()}.faces"]) for name in there.plan.tail]

    def over(times: float) -> float:
        """How far along the longest toe the middle would be over, if the tail held so many times as much."""
        ahead = litres * centre[0] + (times - 1.0) * sum(room * middle[0] for room, middle in tails)
        return float((ahead / (litres + (times - 1.0) * sum(room for room, _ in tails)) - base) / (tip - base))

    return {
        "skin": {
            "litres": litres / 1e6, "centre": centre.tolist(), "base": float(base), "tip": float(tip), "under": float((centre[0] - base) / (tip - base)), "ground": float(points[:, 1].min()), "long": float(np.ptp(points[:, 0])), "high": float(np.ptp(points[:, 1])),
            "hip": float(kept["joints.hip"][1] - points[:, 1].min()), "kinds": {kind: float(area[which == n].sum() / area.sum()) for n, kind in enumerate(KINDS)}, "moved": [float(one) for one in joined["moved"]], "let": [float(one) for one in joined["let"]], "corners": len(points),
        },
        "tails": {name: over(times) for name, times in tails_of(there, factor, sum(room for room, _ in tails)).items()},
        "rule": ruled(there, factor),
        "out": [100.0 * float((outside > 0.0).mean()), float(outside.max())],
    }  # fmt: skip


def chose(plan: Plan) -> dict[str, Any]:
    """What nothing measured gave."""
    return {
        "over": plan.over, "tail": plan.flesh, "arm": [*plan.arm], "leg": plan.inwards, "nose": plan.nose, "fingers": [*plan.spread, plan.bent], "toes": {name: [*one] for name, one in plan.toes.items()},
        "filling": [*plan.hips, *(() if plan.sweep else plan.roots)], **({"sweep": [[*one] for one in plan.sweep]} if plan.sweep else {}),
    }  # fmt: skip


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--chicken", type=Path, required=True, help="Chicken.zip of Macaulay and others (2023)")
    parser.add_argument("--theropods", type=Path, required=True, help="Theropods.zip of Dempsey and others (2025)")
    parser.add_argument("--volumes", type=Path, required=True, help="scripts.zip of Macaulay and others, which lists how much skin and hulls hold")
    parser.add_argument("--tinamou", type=Path, help="Tinamou.zip of Macaulay and others, for the trial")
    parser.add_argument("--walk", type=Path, default=folded.FILM, help="the chicken tools/bones_wing.py made")
    parser.add_argument("--mended", type=Path, default=mended.FILM, help="what tools/bones_mend.py made")
    parser.add_argument("--pieces", type=Path, default=PIECES, help="where the parts are written before they are joined")
    parser.add_argument("--skin", type=Path, default=SKIN, help="the joined skin tools/bones_velociraptor_view.py made")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--lay", action="store_true", help="lay the skin over the outlines, write the parts, and stop")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def lay(args: argparse.Namespace, base: bird.Base, plan: Plan = VELOCIRAPTOR) -> None:
    """Write every part of the animal, ready to be joined."""
    with np.load(args.walk) as opened:
        film = {name: opened[name] for name in ("names", "points", "faces", "shares", "moves", "heads", "tails")}
    chicken = standing(args.chicken, "Chicken", mended.SOURCES["scan"]["sha256"], (*STOOD, NECK))
    rest, off = back(base, {part: chicken[part] for part in STOOD})
    there, here, factor = fossil(args.theropods, plan), posed(film, base, plan), factors(args.volumes)
    places, joints = put(here, there, rest)
    points, neck, laid = dressed(here, there, film, chicken, rest, places, joints)
    if plan.flat:
        points = flattened(points, film["faces"], int(np.linalg.norm(film["points"] - SCRAP, axis=1).argmin()), plan.flat)
    made, bare = pieces_of(there, places, joints, neck, None if plan.flesh is None else plan.flesh * factor["Tail"][1])
    limbs = [n for n, name in enumerate(str(one) for one in film["names"]) if name.startswith(("left.", "right.")) and part_of(name) != "thigh"]
    told = {"stood": off, "laid": laid, "joints": {name: at.tolist() for name, at in joints.items()}, "flesh": fleshed(plan, made, bare, factor)}
    kept: dict[str, Any] = {"pieces": np.array(["carried", *made]), "kinds": np.array(["carried", *(kind for _, _, kind in made.values())]), "told": np.array(json.dumps(told))}
    kept |= {"carried.points": points, "carried.faces": coat.halved(film["faces"]), "quads": film["faces"], "chicken": here.points, "chicken.hip": here.hip, "limb": film["shares"][:, limbs].sum(axis=1)}
    kept |= {f"{name}.{what}": one for name, (corner, faces, _) in made.items() for what, one in (("points", corner), ("faces", faces))}
    kept |= {"bones.points": np.concatenate([corners(one) for one in bare.values()]), "bones.whose": np.repeat(np.array(list(bare)), [len(corners(one)) for one in bare.values()])}
    kept |= {f"joints.{name}": at for name, at in joints.items()} | {f"rest.{part}": by for part, by in rest.items()}
    args.pieces.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.pieces, **kept)
    print(f"bones {plan.name.lower()}: {len(made)} parts beside the chicken's skin · wrote {named(args.pieces, ROOT)}")


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    base = bird.based(args.walk, args.mended)
    if args.lay:
        lay(args, base)
        return
    for path, how in ((args.pieces, "--lay"), (args.skin, "tools/bones_velociraptor_view.py --join")):
        if not path.is_file():
            fail(f"{named(path, ROOT)} is missing. Make it with {how}")
    if args.tinamou is None:
        fail("--tinamou is needed")
    with np.load(args.pieces) as one, np.load(args.skin) as other:
        kept, joined = ({name: some[name] for name in some.files} for some in (one, other))
    there = fossil(args.theropods)
    fill = bird.filling(args.volumes)
    with ThreadPoolExecutor(2) as pool:
        jobs = ((args.chicken, "Chicken", str(mended.SOURCES["scan"]["sha256"])), (args.tinamou, "Tinamou", join.ANIMALS["tinamou"].sha256))
        chicken, tinamou = pool.map(lambda job: standing(job[0], job[1], job[2], (*STOOD, NECK)), jobs)
    rest = {part: kept[f"rest.{part}"] for part in STOOD}
    chosen = {**chose(VELOCIRAPTOR), "breast": "left as the chicken's, as no keel for flight muscle is in the outline"}
    result = {**tried(base, rest, chicken, tinamou, args.tinamou, fill["times"]), **json.loads(str(kept["told"])), **measured(joined, kept, factors(args.volumes), there), "chosen": chosen}
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    near, known = (result["trial"][way]["all"]["off"][0] for way in ("outlines", "bones"))
    line = f"bones velociraptor: it holds {result['skin']['litres']:.1f} litres, {100 * result['skin']['under']:.0f}% of the way along the longest toe · the way it was laid is {near:.1f} mm off on the tinamou, and {known:.1f} mm with the bones known"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    print(line)


if __name__ == "__main__":
    main()
