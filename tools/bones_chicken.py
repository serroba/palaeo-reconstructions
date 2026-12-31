"""Walk the scanned chicken in its own skin: another bird's filmed stride, brought to published chickens' angles.

    python tools/bones_chicken.py --bird pcbi.1008843.s006.zip
    python tools/bones_chicken.py --bird pcbi.1008843.s006.zip --verify

The first writes the table and what the picture tool draws. The second fails
unless the saved table is what is found. Both need what `tools/bones_mend.py`
wrote, and `tools/bones_coat_join.py` for `chicken` and `chicken-toes-apart`.

No chicken's bones were filmed in the round where we could read them. A
tinamou's were, by Bishop and others (2021). Its leg bones are laid on the
chicken's, bone on bone, which tells where the chicken's joints are and how
its bones go when the tinamou's do. Carried over as it is, that would be a
chicken that walks as a tinamou. Grossi and others (2014) printed how
chickens hold the same three bones as the foot comes down and as it leaves
the ground, and `tools/bones/gait.py` turns them to those angles, with the
tinamou's course between, and keeps the feet where they stand.

The skin is the one `tools/bones_mend.py` put back as it lay. There its toes
touched and grew together, so it is joined again with a gap between them. It
is hung on the bones as `tools/bones_coat.py` hung the alligator's, and asked
the same questions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_coat as hang
import bones_four as four
import bones_mend as mended
import numpy as np
from bones import coat, gait, laid, legs, simm, skin
from bones.gait import AHEAD, MIRROR, RIGHT
from bones.mend import Whole
from bones.recorded import ahead
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_coat import BLEND, DUAL, STRUNG, Hung
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v43"
OUT = ROOT / "docs" / "bones" / "v43" / "chicken.json"
BUILT = ROOT / "build" / "bones" / "v42"
FILM = ROOT / "build" / "bones" / "v43" / "chicken.npz"
AGREES, WRITTEN = 6e-3, 4
SOURCES: dict[str, Any] = {
    "scan": mended.SOURCES["scan"],
    "stride": bird.SOURCE,
    "angles": {"doi": "10.1371/journal.pone.0088458", "table": "the control group: four chickens, filmed from the side, by marks on the skin"},
    "beside": {"doi": "10.1371/journal.pone.0040800", "table": 2},
}

# How the leg's bones lie as the foot comes down and as it leaves the ground, in degrees below level seen from the side: the thigh and the foot from where they point ahead, the shin from where it points back.
PUBLISHED = {"RFemur": (36.9, 52.3), "RTibiotarsus": (88.7, 26.6), "RTarsometatarsus": (42.1, 108.2)}
FACES = {"RFemur": 1.0, "RTibiotarsus": -1.0, "RTarsometatarsus": 1.0}
# The same bones by the tinamou's names, the file of the chicken's bones each is laid on, and the joint each begins at.
LEG = tuple(PUBLISHED)
OF = {"RFemur": ("Right_thigh", "R_Femur.obj", "Femur", "hip"), "RTibiotarsus": ("Right_crus", "R_TBT_fibula.obj", "Shank", "knee"), "RTarsometatarsus": ("Right_pes", "R_TMT.obj", "MTs", "ankle")}
# Where the tinamou's model has its joints. A segment's own beginning is not one: the shin's is 5 mm below the knee.
JOINTS = {"hip": "Right_hip at", "knee": "Right_knee at", "ankle": "Right_ankle at", "toes": "Right_MTP_joint at"}
DIGIT = "Right_digits"
# Chickens and jungle fowl that crossed a floor as they liked, from another paper: the middle and the spread among the birds. Nothing here is fitted to them.
BESIDE = {
    "jungle_fowl": {"seconds": (0.77, 0.12), "stride": (401.19, 28.31), "stands": (56.35, 2.27), "sway": (26.70, 6.23), "bob": (6.41, 1.41), "speed": (562.76, 111.96)},
    "broilers": {"seconds": (0.63, 0.14), "stride": (513.96, 106.60), "stands": (52.46, 7.06), "sway": (71.07, 17.19), "bob": (24.75, 5.54), "speed": (1006.48, 357.38)},
}
# How many moments the stride is told at, and how many of its waves are kept: of the turns, and of the body's sway.
MOMENTS, WAVES, SWAYS = 96, 6, 4
# How many corners of a bone are asked, and the share of the pairs that count, when one is laid on another.
ASKED, KEPT = 5000, 0.8
# The hips are laid by their tilt and size, both joints held: how far round, in degrees, and how many times as large are tried, how near the bones must be, in millimetres, and where the trunk's bones are asked.
TILTS, SIZES, FAR, AROUND = np.arange(-16.0, 16.5, 1.0), np.arange(1.0, 1.41, 0.05), 20.0, 110.0
# The three front toes: the pieces of each, from the foot outwards, and the tinamou's own that tells which way it points. The first toe points back. It stays with the foot, and is only bent up where it would go into the ground.
DIGITS = {"RHDIIa": ("RHDIIa", "RHDIIb"), "RHDIIIa": ("RHDIIIa", "RHDIIIb", "RHDIIIc"), "RHDIVa": ("RHDIVa", "RHDIVb")}
TOES = {"RHDIIa": "II", "RHDIIIa": "III", "RHDIVa": "IV"}
FIRST = "RHDIb"
PIECES = (FIRST, *(one for ones in DIGITS.values() for one in ones))
# How far a toe may be tipped to touch the ground, down and up.
TIPS = (-60.0, 80.0)
LONGEST = "RHDIIIa"
# The side of a cube of the body in millimetres, and at how many of the moments the skin is measured.
CUBE, EVERY = 1.0, 8
# The moment at which the right foot is drawn close up.
SEEN = 24
RINGS = {
    "hip": (("trunk",), "right.RFemur"), "knee": (("right.RFemur",), "right.RTibiotarsus"), "ankle": (("right.RTibiotarsus",), "right.RTarsometatarsus"),
    "toes": (("right.RTarsometatarsus",), "right.RHDIIIa"),
}  # fmt: skip
SIDES = hang.SIDES

ABOUT = {
    "units": "millimetres, millilitres, degrees, seconds, or shares; [least, most] over the moments",
    "laid": "each of the tinamou's leg bones on the chicken's: how many times as large it was made, and how far its corners then are from the nearest of the chicken's, the middle one and the ninetieth of a hundred. joints: how far apart a joint is told from the bone on its one side and on its other. hips: how much larger the tinamou's are made with both hip joints held, how far the scan's trunk is tilted on them, nose down as negative, and how far off the nearer four fifths of their corners are on average",
    "bones": "from joint to joint, the tinamou's and the chicken's",
    "stride": "stands: the share of the stride one foot is down, in hundredths; seconds: the tinamou's, longer by the root of how much longer the leg is; sway and bob: how far the body goes from side to side and up and down; over: how high the joint at the base of the toes is with the toes flat, and the hip over the ground; published: two other groups of birds, the middle and the spread",
    "angles": "each bone below level as the foot comes down and at the last moment it stands: carried, as the tinamou has them; asked, as published for chickens; walked, once the foot is kept in its place. knee and ankle: the angle in the joint",
    "planted": "slid: how far a standing foot would go from its place with the published angles alone; turned: the most that each bone, and the whole leg to its side, is turned to keep it there",
    "toes": "pitch: how far each front toe is tipped up from level as it stands; yaw: how far each points to the right of the way ahead, as the tinamou's; parted: the widest gap that opens between each toe's first bone and the foot's; lifts: from which part of the stand on the toes come up from the back; steep: how far they are tipped at the last moment they stand; bent: the most the first toe is bent up from the foot to stay out of the ground",
    "skin": "as in docs/bones/v39/coat.json: scan, in the pose of the scan; ways, three ways to carry the skin through the walk",
    "drawn_out": "how many times as long some way as in the scan the most stretched triangle of the skin is: apart, with a gap between the toes, as it is used here; touching, with the toes grown together where they touched in the scanner, as docs/bones/v42 has it",
    "ground": "sole: how far the lowest skin is under the ground, less than nothing where it is over it; clear: how high the lowest skin of the right foot is over the ground, at the moment it is highest and at the one it is lowest",
    "turns": "how far each right bone is turned from where it lay in the scan, as seen from the bone before it",
    "twist": "how far the thigh is turned about its own line against the trunk",
    "supposed": "that the leg's joints are where the tinamou's are on the same bones; that a chicken goes between the two published poses as the tinamou does, and to its sides as the tinamou does; that both legs do the same half a stride apart; that the left leg is the right one in a mirror; that the front toes are straight, and stand as wide as the tinamou's; that the trunk, the neck, the head, the wings and the tail are one stiff piece that stays as it lay in the scanner; and that the skin is held by the bones alone",
}


def fail(message: str) -> None:
    raise SystemExit(f"bones chicken: {message}")


# The filmed bird.


@dataclass(frozen=True)
class Filmed:
    """A stride of the tinamou's right leg: how the body and each bone are turned, in the walk's own axes, the body's path beside its course, and the bones with their joints, in millimetres."""

    turns: Mapping[str, Array]
    path: Array
    down: float
    seconds: float
    joints: Mapping[str, Array]
    points: Mapping[str, Array]
    hips: Array
    pelvis: Array
    yaw: Mapping[str, float]
    pitch: Array


def filmed(deposit: bird.Deposit) -> Filmed:
    motion, forces = deposit.motions["walk"]
    one = bird.case(deposit.read, motion, forces, "walk", "right")
    changes = np.flatnonzero(np.diff(one.down.astype(int)))
    if not one.down[0] or len(changes) != 2:
        fail("the tinamou's foot does not come down, leave the ground and come down again")
    lifted, again = (int(at) + 1 for at in changes)
    free = legs.wide(deposit.read.model)
    worlds = [simm.placed(free, {name: float(motion.column(name)[k]) for name in motion.names}, "ground") for k in range(again + 1)]
    still = simm.placed(free, {}, one.leg.body)
    way = ahead(np.array([world[one.leg.body][:3, 3] for world in worlds]))
    turns = {name: np.array([way.T @ world[of][:3, :3] for world in worlds]) for name, of in {**{name: of for name, (of, *_) in OF.items()}, "toes": DIGIT}.items()}
    body = np.array([way.T @ world[one.leg.body][:3, :3] @ bird.BODY_AXES for world in worlds])
    path = 1000.0 * np.array([world[one.leg.body][:3, 3] for world in worlds]) @ way
    # A joint is told in the segment of each bone it is an end of.
    at = {joint: still[of][:3, 3] for joint, of in JOINTS.items()}
    points = {name: 1000.0 * deposit.shapes[file].points for name, (_, file, *_) in OF.items()}
    joints = {}
    for n, name in enumerate(LEG):
        back = np.linalg.inv(still[OF[name][0]])
        joints[name] = np.array([1000.0 * mended.moved(at[joint][None], back)[0] for joint in list(JOINTS)[n : n + 2]])
    hips = 1000.0 * np.array([still[f"{side}_thigh"][:3, 3] for side in ("Right", "Left")])
    begin = 1000.0 * mended.moved(at["toes"][None], np.linalg.inv(still[DIGIT]))[0]
    stands = slice(0, lifted)
    yaw, pitch = {}, np.zeros(again + 1)
    for name in bird.DIGITS:
        corners = 1000.0 * deposit.shapes[f"R_Digit_{name}.obj"].points - begin
        tip = corners[np.argmax(np.linalg.norm(corners, axis=1))]
        ways = turns["toes"] @ (tip / np.linalg.norm(tip))
        yaw[name] = float(np.median(np.degrees(np.arctan2(ways[stands, 2], ways[stands, 0]))))
        if name == "III":
            pitch = np.degrees(np.arcsin(ways[:, 1]))
    seconds = float(motion.times[again] - motion.times[0])
    return Filmed({**turns, "trunk": body}, path[:, 1:], (lifted - 0.5) / again, seconds, joints, points, hips, 1000.0 * deposit.shapes["Pelvis.obj"].points, yaw, pitch)


# The chicken.


@dataclass(frozen=True)
class Scan:
    """The chicken's bones as published and what puts each piece where it lay, the skin of its toes as published, and the mirror that makes a left leg of the right one."""

    points: Mapping[str, Array]
    faces: Mapping[str, Whole]
    at: Mapping[str, Array]
    hide: Mapping[str, Array]
    hind: Array
    trunk: Array
    trunk_faces: Whole


def scanned(kept: Mapping[str, Any]) -> Scan:
    """The bones by the pieces of skin they lie in, and the trunk with all that stays with it, the left wing in a mirror."""
    names = [str(name) for name in kept["pieces"]]
    at = dict(zip(names, kept["at"], strict=True))
    points: dict[str, Array] = {}
    faces: dict[str, Whole] = {}
    trunk: list[tuple[Array, Whole]] = []
    legs_ = (*LEG, *PIECES)
    for file in mended.BONES:
        corners, triangles, piece = kept[f"bone.{file}.points"].astype(float), kept[f"bone.{file}.faces"], kept[f"bone.{file}.piece"]
        for n in np.unique(piece):
            name = names[int(n)]
            one = hang.cut(corners, triangles, piece == n)
            if name in legs_:
                # A foot's own bones are in two files.
                points[name], faces[name] = hang.together([(points[name], faces[name]), one]) if name in points else one
                continue
            there = mended.moved(one[0], at[name])
            trunk.append((there, one[1]))
            if name in mended.FORE:
                trunk.append((mended.moved(there, kept["fore"]), one[1][:, ::-1]))
    if set(points) != set(legs_):
        fail("the leg's bones are not the ones the walk moves")
    whole = hang.together(trunk)
    hide = {name: kept[f"skin.{name}.points"].astype(float) for name in PIECES}
    return Scan(points, faces, at, hide, kept["hind"], *whole)


def framed(points: Array) -> tuple[Array, Array, float]:
    """A cloud's middle, its own three ways, the longest first, and how far it reaches along that."""
    middle = points.mean(axis=0)
    wide, ways = np.linalg.eigh(np.cov((points - middle).T))
    ways = ways[:, ::-1]
    return middle, ways @ np.diag([1.0, 1.0, np.sign(np.linalg.det(ways))]), float(np.sqrt(wide[-1]))


def laid_on(points: Array, onto: Array) -> laid.Laid:
    """One animal's bone laid on the same bone of another, begun each of the four ways round it can lie."""
    points, onto = (each[:: max(1, len(each) // ASKED)] for each in (points, onto))
    (here, mine, long), (there, theirs, wide) = framed(points), framed(onto)
    found = []
    for way in ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)):
        turn = theirs @ np.diag(way) @ mine.T
        one = laid.lay(points, onto, laid.Laid(wide / long, turn, there - wide / long * turn @ here), KEPT, both=True)
        found.append((float(np.median(cKDTree(onto).query(one.at(points))[0])), one))
    return min(found, key=lambda each: each[0])[1]


@dataclass(frozen=True)
class Jointed:
    """The chicken's leg as the tinamou's bones have it: each bone's laying, its two joints where the chicken lay, and what was found on the way."""

    laid: Mapping[str, laid.Laid]
    joints: Mapping[str, Array]
    said: dict[str, Any]


def jointed(film: Filmed, scan: Scan) -> Jointed:
    with ThreadPoolExecutor(len(LEG)) as pool:
        found = dict(zip(LEG, pool.map(lambda name: laid_on(film.points[name], scan.points[name]), LEG), strict=True))
    # A joint between two bones is told by both, and taken midway.
    told: dict[str, list[Array]] = {joint: [] for joint in JOINTS}
    for n, name in enumerate(LEG):
        for joint, place in zip(list(JOINTS)[n : n + 2], mended.moved(found[name].at(film.joints[name]), scan.at[name]), strict=True):
            told[joint].append(place)
    said: dict[str, Any] = {}
    for name, one in found.items():
        far = cKDTree(scan.points[name]).query(one.at(film.points[name][:: max(1, len(film.points[name]) // ASKED)]))[0]
        said[name] = {"size": one.size, "off": [float(np.median(far)), float(np.percentile(far, 90.0))]}
    said["joints"] = {joint: float(np.linalg.norm(both[0] - both[1])) for joint, both in told.items() if len(both) == 2}
    return Jointed(found, {joint: np.mean(both, axis=0) for joint, both in told.items()}, said)


def hips_in(film: Filmed, trunk: Array, right: Array, left: Array) -> tuple[Array, Array, dict[str, float]]:
    """The way ahead, up and to the right in the chicken's trunk, as the tinamou's walk tells them of its own, and the place midway between the hips. Both hip joints are held, so only the tilt about the line through them, and the size, are left to find."""
    middle, across = 0.5 * (right + left), (right - left) / np.linalg.norm(right - left)
    fore = np.array([0.0, 0.0, -1.0])
    fore = fore - across * (fore @ across)
    fore = fore / np.linalg.norm(fore)
    level = np.stack([fore, np.cross(across, fore), across], axis=1)
    there = (trunk - middle) @ level
    tree = cKDTree(there[np.linalg.norm(there, axis=1) < AROUND])
    mine = (film.pelvis - film.hips.mean(axis=0)) @ bird.BODY_AXES
    mine = mine[:: max(1, len(mine) // (ASKED // 2))]

    def off(asked: tuple[float, float]) -> float:
        far = np.sort(tree.query(asked[0] * mine @ gait.turned(np.array(asked[1]), RIGHT)[0].T, distance_upper_bound=FAR)[0])
        return float(np.minimum(far[: int(KEPT * len(far))], FAR).mean())

    asked = [(float(size), float(tilt)) for size in SIZES for tilt in TILTS]
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        every = list(pool.map(off, asked))
    best = int(np.argmin(every))
    size, tilt = asked[best]
    if size in (SIZES[0], SIZES[-1]) or tilt in (TILTS[0], TILTS[-1]):
        fail("the hips fit best at the end of what was tried")
    return level @ gait.turned(np.array(tilt), RIGHT)[0], middle, {"size": size, "tilt": tilt, "off": every[best]}


# The toes.


def begun(points: Array, way: int, sign: float) -> Array:
    """Where a published bone begins: the middle of its corners within two millimetres of its end that way."""
    along = sign * points[:, way]
    out: Array = points[along > along.max() - 2.0].mean(axis=0)
    return out


def flattest(points: Array) -> tuple[float, float]:
    """How a stiff thing rests on level ground, seen from its side: how far it is turned for that, in degrees, and how high its first joint, from which it is told, is then. It rests on the longest flat of its underside."""
    side = points[:, :2]
    hull = side[ConvexHull(side).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    # Round the outline the underside is gone along ahead.
    under = np.where(edges[:, 0] > 0.0, np.linalg.norm(edges, axis=1), 0.0)
    way = edges[int(np.argmax(under))]
    turn = -float(np.degrees(np.arctan2(way[1], way[0])))
    return turn, -float((side @ gait.turned(np.array(turn), RIGHT)[0][:2, :2].T)[:, 1].min())


def touching(points: Array, base: Array, ground: float) -> float:
    """How far a toe is tipped about where it is joined, in degrees, so that its lowest skin just touches the ground."""
    low, high = TIPS
    # A toe that points back goes down when one that points ahead goes up.
    way = float(np.sign(points[:, 0].mean()))

    def over(turn: float) -> float:
        return float((points @ gait.turned(np.array(way * turn), RIGHT)[0].T)[:, 1].min() + base[1] - ground)

    if over(high) < 0.0 or over(low) > 0.0:
        # It does not reach the ground, or cannot be kept out of it.
        return way * (low if over(low) > 0.0 else high)
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if over(middle) > 0.0 else (middle, high)
    return way * 0.5 * (low + high)


@dataclass(frozen=True)
class Toes:
    """The foot's toes as they stand: what brings each from where it was published to the joint at their base, with ahead, up and right as its axes, how high that joint is, where the longest one ends, how far each is tipped, and where each is joined to the foot as published."""

    flat: Mapping[str, Array]
    high: float
    tip: Array
    pitch: Mapping[str, float]
    base: Mapping[str, Array]


def standing_toes(scan: Scan, yaw: Mapping[str, float], joint: Array, foot: Array) -> Toes:
    """Lay the front toes on the ground. `joint` is where the foot ends, as published, and `foot` the turn from there to the walk's axes while it stands. The ground is as high as the lowest toe has it that lies on its flat, and the others are tipped down to it."""
    # The published toes hang straight down from the foot, their upper side ahead.
    level = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    base, hide = {}, {}
    for digit, ones in DIGITS.items():
        base[digit] = begun(scan.points[digit], 1, 1.0)
        # Tipped about the way to the right, each is seen from its own side, and only then swung to where it points.
        hide[digit] = (np.vstack([scan.hide[name] for name in ones]) - base[digit]) @ level.T, gait.turned(np.array(-yaw[TOES[digit]]), gait.UP)[0]
    place = {digit: foot @ (one - joint) for digit, one in base.items()}
    lies = {digit: flattest(points) for digit, (points, _) in hide.items()}
    ground = min(float(place[digit][1]) - high for digit, (_, high) in lies.items())
    pitch, flat = {}, {}
    for digit, (points, turn) in hide.items():
        lowest = float(place[digit][1]) - lies[digit][1] <= ground
        pitch[digit] = lies[digit][0] if lowest else touching(points, place[digit], ground)
        whole = turn @ gait.turned(np.array(pitch[digit]), RIGHT)[0] @ level
        flat[digit] = mended.matrix(whole, place[digit] - whole @ base[digit])
    ends = np.vstack([mended.moved(scan.points[name], flat[LONGEST]) for name in DIGITS[LONGEST]])
    return Toes(flat, -ground, ends[np.argmax(ends[:, 0])], pitch, base)


# The walk.


@dataclass(frozen=True)
class Walk:
    """Where every bone goes: for the trunk and each bone and moment, the matrix from the scan to the walk, with the ground at nought; the right leg's joints; where they are from the hip as the foot comes down and as it leaves the ground, by each telling; and what was found on the way."""

    moves: Mapping[str, Array]
    stride: float
    seconds: float
    joints: Array
    legs: Mapping[str, Array]
    said: dict[str, Any]


def first_toe(scan: Scan, foot: Array) -> tuple[Array, Array]:
    """Where the first toe goes, from where it was published, when the foot goes so, and how far it is bent up from it at every moment."""
    hide, base = scan.hide[FIRST], begun(scan.points[FIRST], 2, -1.0)
    out, bent = foot.copy(), np.zeros(len(foot))
    for k, one in enumerate(foot):
        there, joint = (hide - base) @ one[:3, :3].T, one[:3, :3] @ base + one[:3, 3]
        if float(there[:, 1].min()) + joint[1] < 0.0:
            bent[k] = touching(there, joint, 0.0)
            turn = gait.turned(bent[k], RIGHT)[0] @ one[:3, :3]
            out[k] = mended.matrix(turn, joint - turn @ base)
    return out, np.abs(bent)


def tipped(film: Filmed) -> Array:
    """How far the toes are tipped down from how they stand, at every moment: not at all until the heel comes up."""
    pitch = gait.even(film.pitch, MOMENTS, WAVES)
    stands = gait.standing(MOMENTS, film.down)
    flat = float(np.median(pitch[stands]))
    out = np.maximum(0.0, flat - pitch)
    last = int(np.flatnonzero(stands & (pitch >= flat))[-1])
    out[: last + 1] = 0.0
    return out


def walked(film: Filmed, scan: Scan, leg: Jointed) -> Walk:
    stands = gait.standing(MOMENTS, film.down)
    end = int(stands.sum()) - 1
    right = leg.joints["hip"]
    left = mended.moved(right[None], scan.hind)[0]
    axes, middle, hips = hips_in(film, scan.trunk, right, left)
    half = 0.5 * float(np.linalg.norm(right - left))
    # From the scan's axes to the walk's, bone by bone, as the tinamou has them.
    turns = {name: gait.even_turns(film.turns[name], MOMENTS, WAVES) @ leg.laid[name].turn.T @ scan.at[name][:3, :3].T for name in LEG}
    trunk = gait.both_sides(gait.even_turns(film.turns["trunk"], MOMENTS, WAVES))
    spans = {name: leg.joints[joint] - leg.joints[before] for name, before, joint in zip(LEG, list(JOINTS), list(JOINTS)[1:], strict=False)}
    carried = {name: turns[name] @ spans[name] for name in LEG}
    for name, (first, last) in PUBLISHED.items():
        turns[name] = gait.turned(gait.brought(carried[name], FACES[name], first, last, film.down), RIGHT) @ turns[name]
    asked = {name: turns[name] @ spans[name] for name in LEG}
    longer = sum(float(np.linalg.norm(one)) for one in spans.values()) / sum(float(np.linalg.norm(film.joints[name][1] - film.joints[name][0])) for name in LEG)
    sway = longer * gait.swayed(gait.even(film.path, MOMENTS, SWAYS))
    body = np.concatenate([np.zeros((MOMENTS, 1)), sway], axis=1)
    # The foot as published, turned as it is midway through its stand, tells how the toes stand.
    foot = turns["RTarsometatarsus"][end // 2] @ scan.at["RTarsometatarsus"][:3, :3]
    joint = mended.moved(leg.joints["toes"][None], np.linalg.inv(scan.at["RTarsometatarsus"]))[0]
    toes = standing_toes(scan, film.yaw, joint, foot)
    steep = tipped(film)
    # The longest toe's end stays where it is, and the joint goes round it.
    rolled = gait.turned(-steep, RIGHT) @ -toes.tip + toes.tip
    seen = trunk @ [0.0, 0.0, half] + body + np.sum(list(asked.values()), axis=0)
    course = gait.course(seen, rolled[:, 0], rolled[:, 1], stands)
    place = course.place(rolled[:, 0], rolled[:, 1])
    extra = np.zeros((MOMENTS, len(LEG) + 1))
    for k in np.flatnonzero(stands):
        extra[k] = gait.least([asked[name][k] for name in LEG], place[k] - seen[k] + np.sum([asked[name][k] for name in LEG], axis=0))
    extra = gait.through(extra, film.down)
    aside = gait.turned(extra[:, -1], AHEAD)
    for n, name in enumerate(LEG):
        turns[name] = aside @ gait.turned(extra[:, n], RIGHT) @ turns[name]
    # Everything is told from the body's even course, on the ground, and then moved along it.
    high = course.high + toes.high
    gone = np.zeros((MOMENTS, 3))
    gone[:, 0], gone[:, 1] = course.stride * np.arange(MOMENTS) / MOMENTS, high
    at = body + [0.0, high, 0.0]
    moves = {"trunk": placed(trunk @ axes.T, middle, at)}
    line = [at + trunk @ [0.0, 0.0, half]]
    for name, begin in zip(LEG, JOINTS, strict=False):
        moves[name] = placed(turns[name], leg.joints[begin], line[-1])
        line.append(line[-1] + turns[name] @ spans[name])
    toe = placed(gait.turned(-steep, RIGHT), np.zeros(3), line[-1])
    for digit, ones in DIGITS.items():
        for name in ones:
            moves[name] = toe @ toes.flat[digit] @ np.linalg.inv(scan.at[name])
    own = moves["RTarsometatarsus"] @ scan.at["RTarsometatarsus"]
    back, bent = first_toe(scan, own)
    moves[FIRST] = back @ np.linalg.inv(scan.at[FIRST])
    ways = {name: turns[name] @ spans[name] for name in LEG}
    slid = np.linalg.norm((seen - place)[stands], axis=1)
    bones = cKDTree(scan.points["RTarsometatarsus"])
    stood_: dict[str, Array] = {**{digit: toe @ flat for digit, flat in toes.flat.items()}, FIRST: back}
    parted = {digit: max(float(bones.query(mended.moved(scan.points[digit], one))[0].min()) for one in np.linalg.inv(own) @ there) for digit, there in stood_.items()}

    def seen_at(of: Mapping[str, Array], k: int) -> dict[str, float]:
        thigh, shin, foot_ = (of[name][k] for name in LEG)
        return {**{name: float(gait.below(of[name][k], FACES[name])) for name in LEG}, "knee": float(gait.between(thigh, shin)), "ankle": float(gait.between(shin, foot_))}

    seconds = film.seconds * float(np.sqrt(longer))
    told = {kind: np.cumsum([np.zeros((2, 3)), *(of[name][[0, end]] for name in LEG)], axis=0) for kind, of in (("tinamou", carried), ("published", asked), ("walked", ways))}
    said = {
        "laid": {**leg.said, "hips": hips},
        "bones": {name: [float(np.linalg.norm(film.joints[name][1] - film.joints[name][0])), float(np.linalg.norm(spans[name]))] for name in LEG},
        "stride": {
            "millimetres": course.stride, "seconds": seconds, "speed": course.stride / seconds, "stands": 100.0 * film.down, "sway": float(np.ptp(sway[:, 1])), "bob": float(np.ptp(sway[:, 0])),
            "over": {"toes": toes.high, "hip": high}, "tinamou": film.seconds, "published": BESIDE,
        },
        "angles": {
            "carried": {"down": seen_at(carried, 0), "up": seen_at(carried, end)},
            "asked": {"down": {name: PUBLISHED[name][0] for name in LEG}, "up": {name: PUBLISHED[name][1] for name in LEG}},
            "walked": {"down": seen_at(ways, 0), "up": seen_at(ways, end)},
        },
        "planted": {"slid": [float(np.median(slid)), float(slid.max())], "turned": {**{name: float(np.abs(extra[stands, n]).max()) for n, name in enumerate(LEG)}, "aside": float(np.abs(extra[stands, -1]).max())}},
        "toes": {"pitch": dict(toes.pitch), "yaw": dict(film.yaw), "parted": parted, "lifts": float(np.flatnonzero(steep[: end + 1] > 0.0)[0] / end), "steep": float(steep[end]), "bent": float(bent[: end + 1].max())},
    }  # fmt: skip
    return Walk({name: slid_on(one, gone[:, 0]) for name, one in moves.items()}, course.stride, seconds, np.array(line) + np.stack([gone[:, 0], np.zeros(MOMENTS), np.zeros(MOMENTS)], axis=1), told, said)


def placed(turns: Array, joint: Array, at: Array) -> Array:
    """The matrices that turn a bone so and put its joint there."""
    out = np.tile(np.eye(4), (len(turns), 1, 1))
    out[:, :3, :3], out[:, :3, 3] = turns, at - turns @ joint
    return out


def slid_on(matrices: Array, along: Array) -> Array:
    out: Array = matrices.copy()
    out[:, 0, 3] += along
    return out


def left_of(right: Array, hind: Array, stride: float) -> Array:
    """The left bone's matrices: the right one's in a mirror half a stride later."""
    late = np.roll(right, -(len(right) // 2), axis=0)
    # What comes from the next stride has gone a whole one farther, and all of it half a stride too far.
    late[len(right) - len(right) // 2 :, 0, 3] += stride
    late[:, 0, 3] -= 0.5 * stride
    over = np.eye(4)
    over[:3, :3] = MIRROR
    out: Array = over @ late @ np.linalg.inv(hind)
    return out


# The skin.


def every_bone(scan: Scan, walk: Walk) -> tuple[list[str], list[Array], list[Whole], Array]:
    """The trunk, then the right leg's bones and the left one's: what they are called, their corners and triangles in the scan, and their matrices."""
    names, points, faces, moves = ["trunk"], [scan.trunk], [scan.trunk_faces], [walk.moves["trunk"]]
    for side in SIDES:
        for name in scan.points:
            here = mended.moved(scan.points[name], scan.at[name])
            names.append(f"{side}.{name}")
            points.append(here if side == "right" else mended.moved(here, scan.hind))
            faces.append(scan.faces[name] if side == "right" else scan.faces[name][:, ::-1])
            moves.append(walk.moves[name] if side == "right" else left_of(walk.moves[name], scan.hind, walk.stride))
    return names, points, faces, np.array(moves)


def ends_of(scan: Scan, leg: Jointed) -> list[tuple[str, str, Array]]:
    """The joints of the right leg that fold: the bone before, the bone behind, and where the joint lay in the scan."""
    out = [(LEG[0], LEG[1], leg.joints["knee"]), (LEG[1], LEG[2], leg.joints["ankle"]), (LEG[2], FIRST, mended.moved(begun(scan.points[FIRST], 2, -1.0)[None], scan.at[FIRST])[0])]
    for ones in DIGITS.values():
        out += [(before, name, mended.moved(begun(scan.points[name], 1, 1.0)[None], scan.at[name])[0]) for before, name in zip((LEG[2], *ones), ones, strict=False)]
    return out


def rig_of(names: Sequence[str], scan: Scan, leg: Jointed) -> tuple[Array, Array, Whole]:
    """Where every bone of a rig begins and ends in the scan, and which one it hangs from: the first, the trunk, from none. A helper of a twist lies along its own bone, and one of a fold begins at its joint."""
    begins = {behind: joint for _, behind, joint in ends_of(scan, leg)} | {LEG[0]: leg.joints["hip"]}
    before = {behind: ahead_ for ahead_, behind, _ in ends_of(scan, leg)} | {LEG[0]: "trunk"}
    ends = {LEG[0]: leg.joints["knee"], LEG[1]: leg.joints["ankle"], LEG[2]: leg.joints["toes"], FIRST: mended.moved(begun(scan.points[FIRST], 2, 1.0)[None], scan.at[FIRST])[0]}
    ends |= {name: mended.moved(begun(scan.points[name], 1, -1.0)[None], scan.at[name])[0] for name in PIECES if name != FIRST}
    middle = 0.5 * (leg.joints["hip"] + mended.moved(leg.joints["hip"][None], scan.hind)[0])
    heads, tails, parents = [middle], [middle - [0.0, 0.0, 100.0]], [-1]
    for name in names[1:]:
        side, _, own = name.partition(".")
        bone, _, helper = own.partition(".")
        head, tail = begins[bone], ends[bone]
        if helper == "fold":
            tail = head + 0.25 * (tail - head)
        both = np.stack([head, tail])
        both = both if side == "right" else mended.moved(both, scan.hind)
        above = bone if helper.startswith("twist") else before[bone]
        heads.append(both[0])
        tails.append(both[1])
        parents.append(names.index(above if above == "trunk" else f"{side}.{above}"))
    return np.array(heads), np.array(tails), np.array(parents)


def folded(hung: Hung, before: str, behind: str, joint: Array) -> Hung:
    """The skin with a helper at a joint, which turns half as far as the joint folds. What both bones hold alike is given to it."""
    one, other = hung.names.index(before), hung.names.index(behind)
    both = np.minimum(hung.shares[:, one], hung.shares[:, other])
    shares = np.concatenate([hung.shares, 2.0 * both[:, None]], axis=1)
    shares[:, one] -= both
    shares[:, other] -= both
    half = np.array([skin.between(first, second, joint) for first, second in zip(hung.moves[one], hung.moves[other], strict=True)])
    return replace(hung, shares=shares, names=[*hung.names, f"{behind}.fold"], moves=np.concatenate([hung.moves, half[None]]))


@dataclass(frozen=True)
class Body:
    """All the chicken's bones, as `every_bone` tells them, and what is needed to hang a skin on them."""

    names: list[str]
    solid: list[Array]
    triangles: list[Whole]
    moves: Array
    scan: Scan
    leg: Jointed


def dressed(made: Mapping[str, Any], body: Body) -> tuple[Hung, Hung, Array]:
    """A joined skin hung on the bones the plain way, again with helpers along the thighs and in the joints that fold, and how far the right thigh is wrung."""
    if str(made["sha256"]) != SOURCES["scan"]["sha256"]:
        fail("the skin was made of another scan")
    marks = [one[:: max(1, len(one) // hang.CORNERS)] for one in body.solid]
    shares = hang.shared(hang.filled(body.solid, made, CUBE), made)
    hung = Hung(made["points"], coat.halved(made["faces"]), shares, np.concatenate(marks), np.repeat(np.arange(len(body.names)), [len(one) for one in marks]), body.names, body.moves)
    strung, twists = hung, {}
    folds = ends_of(body.scan, body.leg)
    right = np.array([body.leg.joints["hip"], body.leg.joints["knee"], *(joint for *_, joint in folds)])
    for side in SIDES:
        near, far, *joints = right if side == "right" else mended.moved(right, body.scan.hind)
        strung, twists[side] = hang.let_in(strung, f"{side}.{LEG[0]}", "trunk", near, far, at_near=True)
        for (before, behind, _), joint in zip(folds, joints, strict=True):
            strung = folded(strung, f"{side}.{before}", f"{side}.{behind}", joint)
    return hung, strung, twists["right"]


def drawn_out(hung: Hung, at: Sequence[int]) -> float:
    """How many times as long as in the scan the most stretched triangle of the skin is, at any of the moments."""
    with ThreadPoolExecutor(coat.WORKERS) as pool:
        return max(pool.map(lambda k: float(coat.stretch(hung.points, skin.skinned(hung.points, hung.shares, hung.moves[:, k]), hung.faces)[1].max()), at))


def foot_of(hung: Hung, quads: Whole, k: int) -> tuple[Array, Whole]:
    """The skin of the right foot and its toes at one moment, from the joint at the base of the toes."""
    own = [n for n, name in enumerate(hung.names) if name.startswith(("right.RHD", f"right.{LEG[2]}"))]
    held = hung.shares[:, own].sum(axis=1) > 0.98
    return hang.cut(skin.skinned(hung.points, hung.shares, hung.moves[:, k]), quads, held)


def rings(hung: Hung) -> dict[str, Whole]:
    """The skin round each joint of the right leg."""
    out = {}
    for joint, (before, after) in RINGS.items():
        one, other = hung.shares[:, [hung.names.index(name) for name in before]].sum(axis=1), hung.shares[:, hung.names.index(after)]
        out[joint] = np.flatnonzero(np.minimum(one, other) > hang.RING)
        if len(out[joint]) < 20:
            fail(f"only {len(out[joint])} corners of the skin are round the {joint}")
    return out


def turned_from(hung: Hung) -> dict[str, list[float]]:
    """How far each right bone is turned from where it lay in the scan, seen from the one before it."""
    out, before = {}, "trunk"
    for name in LEG:
        one, two = (hung.moves[hung.names.index(each)][:, :3, :3] for each in (f"right.{name}", before))
        angle = laid.apart(one, two)
        out[name], before = [float(angle.min()), float(angle.max())], f"right.{name}"
    return out


def stood(hung: Hung, at: Sequence[int]) -> dict[str, list[float]]:
    """How far the lowest skin is under the ground at each moment, and how high the right foot's is while it is halfway through the air."""
    foot = hung.shares[:, [n for n, name in enumerate(hung.names) if name.startswith("right.RHD")]].sum(axis=1) > 0.5
    soles, swung = [], []
    for k in at:
        there = skin.skinned(hung.points, hung.shares, hung.moves[:, k])[:, 1]
        soles.append(-float(there.min()))
        swung.append(float(there[foot].min()))
    return {"sole": [min(soles), max(soles)], "clear": [max(swung), min(swung)]}


def loaded(path: Path) -> dict[str, Any]:
    with np.load(path) as held:
        return {name: held[name] for name in held.files}


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="S1 Model File of Bishop and others (2021)")
    parser.add_argument("--joined", type=Path, default=FILM.with_name("apart.npz"), help="the skin tools/bones_coat_join.py --animal chicken-toes-apart made")
    parser.add_argument("--touching", type=Path, default=BUILT / "chicken.npz", help="the same skin with the toes grown together, as they lay, to show what that does")
    parser.add_argument("--mended", type=Path, default=BUILT / "mend.npz", help="the pieces as tools/bones_mend.py laid them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the skin, its shares and the walk are written for the picture tool")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    made, kept, touching = (loaded(path) for path in (args.joined, args.mended, args.touching))
    film, scan = filmed(bird.opened(args.bird)), scanned(kept)
    leg = jointed(film, scan)
    walk = walked(film, scan, leg)
    names, solid, triangles, moves = every_bone(scan, walk)
    body = Body(names, solid, triangles, moves, scan, leg)
    hung, strung, twist = dressed(made, body)
    grown = dressed(touching, body)[1]
    joints = rings(hung)
    hung, strung, grown = (replace(one, shares=coat.fewest(one.shares, hang.KEEP)) for one in (hung, strung, grown))
    at = range(0, MOMENTS, EVERY)
    room = coat.volume(hung.points, hung.faces)
    still = coat.lines(hung.points, hung.faces, hang.APART)
    missed = hang.outside(hung, still.within(hung.marks))
    result: dict[str, Any] = {
        **walk.said,
        "skin": {
            "room": room / 1000.0, "corners": len(hung.points), "faces": len(made["faces"]),
            "scan": {"twice": still.room(2) / 1000.0, "out": float((still.within(hung.marks) < 1).mean()), "worst": {names[int(n)]: float(missed[int(n)]) for n in np.argsort(-missed, kind="stable")[:4]}},
            "ways": {BLEND: hang.measured(hung, skin.skinned, at, room, joints), DUAL: hang.measured(hung, coat.dual, at, room, joints), STRUNG: hang.measured(strung, skin.skinned, at, room, joints)},
        },
        "drawn_out": {"apart": drawn_out(strung, at), "touching": drawn_out(grown, at)},
        "turns": turned_from(hung),
        "twist": [float(np.abs(twist).min()), float(np.abs(twist).max())],
        "ground": stood(strung, at),
        "chosen": {"cube": CUBE, "keep": hang.KEEP, "helpers": hang.HELPERS, "moments": MOMENTS, "measured": len(at), "waves": [WAVES, SWAYS]},
    }  # fmt: skip
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, WRITTEN)}
    best = result["skin"]["ways"][STRUNG]
    line = (
        f"bones chicken: it walks at {result['stride']['speed'] / 1000.0:.2f} m/s in strides of {result['stride']['millimetres']:.0f} mm; its skin keeps {100 * best['room'][0]:.1f} to {100 * best['room'][1]:.1f}% of its room, and its joints at least {100 * min(low for low, _ in best['girth'].values()):.0f}% of their girth"
        f"; {100 * best['out'][1]:.2f}% of the bones' corners are outside it at most, where {100 * result['skin']['scan']['out']:.2f}% are in the scan"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{line} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    drawn = [four.coarser(one, faces) for one, faces in zip(solid, triangles, strict=True)]
    corners, faces = hang.together(drawn)
    heads, tails, parents = rig_of(strung.names, scan, leg)
    feet = {f"foot.{kind}.{part}": each for kind, one, quads in (("apart", strung, made["faces"]), ("touching", grown, touching["faces"])) for part, each in zip(("points", "faces"), foot_of(one, quads, SEEN), strict=True)}
    bones: dict[str, Any] = {"bones.points": corners, "bones.faces": faces, "bones.whose": np.repeat(np.arange(len(names)), [len(one) for one, _ in drawn]), "foot.at": walk.joints[-1, SEEN]}
    bones |= {**feet, **{f"leg.{kind}": one for kind, one in walk.legs.items()}}
    np.savez_compressed(
        args.film, points=strung.points, faces=made["faces"], shares=strung.shares.astype(np.float32), names=np.array(strung.names), moves=strung.moves, stride=walk.stride, seconds=walk.seconds, joints=walk.joints,
        heads=heads, tails=tails, parents=parents, sole=np.array(float(np.mean(result["ground"]["sole"]))),
        **bones,
    )  # fmt: skip
    print(line)


if __name__ == "__main__":
    main()
