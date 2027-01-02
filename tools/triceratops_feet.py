"""Give the Triceratops of V2 other upper arms and other feet: no arm like a ball on a stick, and no toes like claws in the air.

    python tools/triceratops_feet.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip --lay
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/triceratops_view.py -- --join --pieces build/triceratops/v3/pieces.npz --skin build/triceratops/v3/skin.npz
    python tools/triceratops_feet.py --outlines Ornithischians.zip --skull e9c507f179ed4455aac3b208c9e6c973.glb --alligator Alligator.zip --rig coat.npz --volumes scripts.zip

It makes what `tools/triceratops_legs.py` makes, in the same three steps, with the
same pose, head, trunk, neck, tail, thighs, shanks and forearms. Only the upper arms,
the fingers, the toes and the pads under them differ, and with them what joins the
arms to the rest.

The upper arm of V1 and V2 came from the alligator's skin as it was published, cut at
a folded elbow, and swelled low down as V1's calf did. Here it is told from the whole
skin at the moment of a step when the elbow is open as wide as the Triceratops' is.
How full it is follows a fossil: on a Psittacosaurus that lies in the rock with its
skin, the arm is 4.5 times as wide as the bone at its thinnest. How thin the bone of
a Triceratops is, is measured on the Smithsonian's scan.

The outlines of the toes are kept, and turned about their knuckles: flat side down, as
far apart as in footprints of horned dinosaurs, and as steep as it takes to reach the
ground. Each ends in a blunt hoof that stands on the ground. The pad behind them is as
long for the foot's width as in those footprints. The fingers fan out as was published
for the hand of a horned dinosaur, and the first three stand on hooves as well.

All lengths are in centimetres.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import triceratops as first
import triceratops_flesh as flesh
import triceratops_legs as legs
from bones import outlined, tailor
from bones.mend import Whole
from bones.outlined import Room
from bones.simm import Array
from bones.table import named, tidy
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from triceratops_flesh import Flesh

ROOT = first.ROOT
VERSION = "triceratops-v3"
OUT = ROOT / "docs" / "triceratops" / "v3" / "triceratops.json"
BUILD = ROOT / "build" / "triceratops" / "v3"
PIECES, SKIN = BUILD / "pieces.npz", BUILD / "skin.npz"
SOURCES: dict[str, Any] = {
    **{name: one for name, one in legs.SOURCES.items() if name != "fossil"},
    "fossil": {**legs.SOURCES["fossil"], "figures": ["3a", "3e", "5a"], "how": "the upper arm from the text, the rest read off the screen by eye"},
    "tracks": {"doi": "10.1371/journal.pone.0324913", "table": 1, "animal": "footprints of horned dinosaurs, TMP L2467", "licence": "CC BY 4.0"},
    "foot": {"doi": "10.1371/journal.pone.0353362", "table": 5, "animal": "a horned dinosaur, UALVP 42", "licence": "CC BY 4.0"},
    "hand": {"url": "https://palaeo-electronica.org/2007_1/step/discus.htm", "by": "Thompson and Holmes 2007", "animal": "Chasmosaurus irvinensis", "how": "its words only"},
}
ARM = "upper arm"
PARTS = (*legs.LOWER, ARM)

# The fossil's upper arm in the middle of its length, as many times as wide as its bone is where it is thinnest.
TIMES = 4.5
# Where the left upper arm bone of the lying skeleton is, to begin with: the turn from the outline to the scan, and where the outline's middle comes. Found by trying places round it and keeping the nearest.
TURN = np.array([[-0.645, 0.375, -0.666], [-0.452, 0.516, 0.728], [0.617, 0.770, -0.164]])
SLIDE = np.array([-45.8, -3.1, 16.3])
KEPT, ROUNDS, ROOM = 0.9, 40, 1.06
# Between which shares of its length from the elbow up the bone's crest is, and its thinnest place.
CREST, SHAFT = (0.5, 0.7), (0.2, 0.5)

# The footprints: how long they are for their width, how far forward from the heel the pad between the toes goes, and how far each toe is turned out from straight ahead, from the inside out. The third points straight ahead.
RATIO, GAP = 1.1, 0.68
TOES = (-30.0, -17.0, 0.0, 18.0)
# The fingers were published in words: the first somewhat inward, the second more or less ahead, and the others further and further outward.
FINGERS = (-15.0, 5.0, 35.0, 70.0, 105.0)
# A toe slopes down from its knuckle by as much as it takes to reach the ground, between these. So do the first three fingers. The last two hang free and slope by so much.
SLOPES, FREE, STANDING = (15.0, 65.0), 40.0, 3
# How much of a toe is hoof, from its tip back, how thick the skin is over the toe and the hoof over its last bone, and how far the front of the hoof leans out for each centimetre down.
HOOF, SKINNED, HORN, WALL = 0.42, 1.5, 2.0, 0.35
# The pad is a cushion: so far above the ground it is so many times as long and wide as it is where it is widest.
CUSHION = ((0.0, 0.9), (6.0, 1.0), (13.0, 0.88))
# The muscle behind the upper arm runs from the edge of the shoulder blade to the point of the elbow. The hollow between is filled up to a place so far ahead of the shoulder's joint and so far above it, over this much of the forearm's length, and so far out.
BLADE, ELBOW, BEHIND = (-12.0, 30.0), 0.22, 3.0
# A foot is told to be as long and as wide as it is this near to the ground.
LOW = 15.0

ABOUT = {
    **{name: words for name, words in legs.ABOUT.items() if name not in ("legs", "fossil", "slices", "v1")},
    "flesh": legs.ABOUT["flesh"] + ". For the upper arm they are: its bones under nothing but the hide, what is taken here, and the middle crocodilian",
    "balance": legs.ABOUT["balance"] + ", and the same for the upper arms",
    "arm": "bone: how wide the upper arm bone is on the scan at its thinnest, seen with its crest to the side and seen the thinnest way, and how far the outline's corners are from the scan, by the middle one and by nine in ten. others: how many times as much as its outline the upper arm would hold if it were as far round as the fossil's for that bone, seen each way, by the mammals' rule at this size, under nothing but the hide, and as the least and the middle crocodilian's. opened: how wide the alligator's elbow was as it was published, how wide it is at the moment its flesh is told, and how wide the Triceratops' is. alligator: how many times as much as its bones' outline the alligator's upper arm holds in each eighth of its length from the shoulder down, cut as it was published and whole with the elbow open. every: how deep the upper arm is from front to back in the middle of each tenth of its length, from the elbow up, in V2, in V3 and of the outline alone, before the parts are joined. round: how far round it is in the middle, in V2 and in V3. filled: how many litres of both joined upper arms are what fills the hollow between the shoulder and the elbow",
    "feet": "digits: how steeply each toe and finger slopes down from level, and how high above the ground its bones end, in V3 and in V2. hind and fore: how long and how wide the joined right foot is near the ground, in V2 and in V3. behind: how far the hind foot goes on behind the joint of its ankle, in V2 and in V3",
    "v2": "what V2's table has, to compare: litres, tonnes, the share of its weight on its hands, and the litres of both upper arms, both forearms, both hands and both feet",
}


# The thinnest place of the upper arm bone.


def laid(own: Array, tree: cKDTree, size: float) -> tuple[Array, Array]:
    """The turn and the slide that lay an outline's corners on a scan, the nearest nine in ten of them, over and over."""
    turn, slide = tailor.matrix(TURN, SLIDE)[:3, :3], SLIDE
    for _ in range(ROUNDS):
        far, which = tree.query(size * own @ turn.T + slide)
        keep = far <= np.quantile(far, KEPT)
        a, b = own[keep], tree.data[which[keep]]
        u, _, v = np.linalg.svd((a - a.mean(axis=0)).T @ (b - b.mean(axis=0)))
        turn = v.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T))]) @ u.T
        slide = b.mean(axis=0) - size * turn @ a.mean(axis=0)
    return turn, slide


def across(points: Array, up: Array, heights: Array, ways: Array, near: float = 0.012) -> Array:
    """How wide some places are at each height, seen from each way."""
    return np.array([[float(np.ptp(points[np.abs(up - at) < near][:, [0, 2]] @ [np.cos(way), np.sin(way)])) for at in heights] for way in ways])


def thinnest(own: Array, points: Array, faces: Whole, size: float) -> dict[str, float]:
    """How thin the bone inside an upper arm's outline is on the scan: seen with its crest to the side, as the fossil lies, and seen the thinnest way. And how near the outline is to the scan."""
    own, tree = own - own.mean(axis=0), cKDTree(points)
    turn, slide = laid(own, tree, size)
    far = tree.query(size * own @ turn.T + slide)[0] / size
    back = (points - slide) @ turn / size
    inside = Delaunay(ROOM * own).find_simplex(back) >= 0
    bone = flesh.sown(*first.loose(back, faces[inside[faces].all(axis=1)])[0], 0.5)
    low, high = float(own[:, 1].min()), float(own[:, 1].max())
    up, ways = (bone[:, 1] - low) / (high - low), np.radians(np.arange(0.0, 180.0, 3.0))
    crest = int(across(bone, up, np.linspace(*CREST, 11), ways).max(axis=1).argmax())
    shaft = across(bone, up, np.linspace(*SHAFT, 31), ways).min(axis=1)
    return {"crest": float(shaft[crest]), "least": float(shaft.min()), "off": float(np.median(far)), "ninth": float(np.quantile(far, 0.9))}


def girth(room: Room, one: Flesh, up: float = 0.5) -> float:
    """How far round a hanging part is, so far up."""
    ways = flesh.ways()
    reach = flesh.reaches(room, one)[int(np.abs(flesh.places() - (1.0 - up)).argmin())]
    return float(ConvexHull(np.column_stack([reach * np.cos(ways), reach * np.sin(ways)])).area)


def filling(room: Room, one: Flesh, bone: float) -> float:
    """How many times as much as its outline an upper arm holds if it is as far round in the middle as the fossil's, for a bone so thin. A leg that is squashed flat is half its girth wide."""
    low, high = legs.bare(room) + 0.01, 8.0
    if girth(room, flesh.filled(room, one, low, first.HIDE)[0]) >= 2.0 * TIMES * bone:
        return low
    for _ in range(40):
        middle = 0.5 * (low + high)
        short = girth(room, flesh.filled(room, one, middle, first.HIDE)[0]) < 2.0 * TIMES * bone
        low, high = (middle, high) if short else (low, middle)
    return 0.5 * (low + high)


# The feet.


def heading(way: float) -> Array:
    """Level, and turned out from straight ahead by so many degrees."""
    return np.array([np.cos(np.radians(way)), 0.0, np.sin(np.radians(way))])


def running(way: float, slope: float) -> Array:
    """The way a digit runs that is turned out by so much and slopes down by so much."""
    out: Array = np.cos(np.radians(slope)) * heading(way) + np.sin(np.radians(slope)) * flesh.DOWN
    return out


def tip(digit: Array) -> Array:
    """The lower end of a finger or a toe that hangs."""
    out: Array = digit[digit[:, 1] < digit[:, 1].min() + 4.0].mean(axis=0)
    return out


def flat(digit: Array, front: Array) -> Array:
    """The way a hanging digit runs, the way across it, and its front, as the rows of a turn. Its front is the nearest to the one given that it is thinnest from."""
    down = tip(digit) - first.knuckle(digit)
    down /= np.linalg.norm(down)
    one = np.cross(down, front)
    one /= np.linalg.norm(one)
    other = np.cross(down, one)
    ways = np.radians(np.arange(-89.0, 90.0, 1.0))
    turns = np.cos(ways)[:, None] * one + np.sin(ways)[:, None] * other
    broad = turns[int(np.ptp(digit @ np.cross(turns, down).T, axis=0).argmin())]
    out: Array = np.vstack([down, broad, np.cross(broad, down)])
    return out


def sloped(digit: Array, front: Array, way: float, top: Array, ground: float, slope: float | None = None) -> tuple[Array, float]:
    """A digit with its knuckle at a place, its broad side level and its tip turned out by so much, and how steeply it slopes down: by as much as it takes to reach a height, or as asked."""
    own, ahead = flat(digit, front), heading(way)
    side = np.array([-ahead[2], 0.0, ahead[0]])
    knuckle = first.knuckle(digit)

    def put(down: float) -> Array:
        run = running(way, down)
        out: Array = (digit - knuckle) @ own.T @ np.vstack([run, side, np.cross(side, run)]) + top
        return out

    if slope is None:
        low, high = SLOPES
        for _ in range(30):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if float(put(middle)[:, 1].min()) > ground else (low, middle)
        slope = 0.5 * (low + high)
    return put(slope), slope


def ended(digit: Array, way: float, slope: float, ground: float) -> Array:
    """The end of a digit that is hoof, cut from its outline and moved on the way the digit runs until it is on the ground."""
    run = running(way, slope)
    along = digit @ run
    far = along - (along.max() - HOOF * np.ptp(along))
    sides = ConvexHull(digit).simplices
    a, b = np.concatenate([sides[:, [n, n - 1]] for n in range(3)]).T
    over = (far[a] > 0.0) & (far[b] < 0.0)
    a, b = a[over], b[over]
    end = np.concatenate([digit[far >= 0.0], digit[a] + (far[a] / (far[a] - far[b]))[:, None] * (digit[b] - digit[a])])
    out: Array = end + run * max(0.0, (float(end[:, 1].min()) - ground) / -run[1])
    return out


def printed(some: Array, way: float, ground: float, wall: float = 0.0) -> Array:
    """Some of a digit, and its print on the ground, whose front leans out from it by so much for each centimetre down."""
    under = some + (some[:, 1:2] - ground) * wall * heading(way)
    under[:, 1] = ground
    return np.concatenate([some, under])


def oval(behind: float, ahead: float, low: float, high: float, up: float, share: float = 1.0) -> Array:
    """A level ring between two places ahead and two across, drawn in to so much of itself."""
    round_ = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    long, wide = 0.5 * share * (ahead - behind), 0.5 * share * (high - low)
    return np.column_stack([0.5 * (behind + ahead) + long * np.cos(round_), np.full(len(round_), up), 0.5 * (low + high) + wide * np.sin(round_)])


def stepped(there: first.Fossil, pose: first.Stood) -> tuple[dict[str, Array], dict[str, float]]:
    """The fingers and the toes as they stand, and how steeply each slopes."""
    out, slopes = {}, {}
    jobs = (("finger", "hand", there.fingers, first.outwards(there) * [1.0, 0.0, 1.0], FINGERS), ("toe", "foot", there.toes, np.tile([1.0, 0.0, 0.0], (len(TOES), 1)), TOES))
    for name, part, digits, fronts, ways in jobs:
        for n, (digit, front, way) in enumerate(zip(digits, fronts, ways, strict=True), 1):
            top = tailor.moved(first.knuckle(digit)[None], pose.places[part])[0]
            out[f"{name}{n}"], slopes[f"{name}{n}"] = sloped(digit, front, way, top, pose.ground + HORN, FREE if name == "finger" and n > STANDING else None)
    return out, slopes


def behind(bones: Mapping[str, Array], shoulder: Array) -> Array:
    """The upper arm, the point of the elbow, and a place on the edge of the shoulder blade."""
    arm, fore = bones["UpperArm"], bones["Forearm"]
    point = (fore[:, 1] > fore[:, 1].max() - ELBOW * np.ptp(fore[:, 1])) & (fore[:, 0] < np.median(fore[:, 0]))
    return np.concatenate([arm, fore[point], [shoulder + [*BLADE, 0.0]]])


def shod(there: first.Fossil, pose: first.Stood, bones: Mapping[str, Array]) -> tuple[dict[str, Array], dict[str, first.Part]]:
    """The fingers and the toes under an even skin, a hoof on each that stands, and a pad under the hand and the foot."""
    digits, slopes = stepped(there, pose)
    made: dict[str, first.Part] = {name: (*outlined.grown(one, SKINNED), "outline") for name, one in digits.items()}
    ground = pose.ground
    for part, bone, name, ways in (("foot", "MT", "toe", TOES), ("hand", "Wrist", "finger", FINGERS[:STANDING])):
        hooves = []
        for n, way in enumerate(ways, 1):
            one = digits[f"{name}{n}"]
            end = ended(one, way, slopes[f"{name}{n}"], ground + HORN)
            made[f"{name}{n} under"] = (*outlined.grown(printed(np.concatenate([one, end]), way, ground + SKINNED), SKINNED), "guessed")
            made[f"{name}{n} hoof"] = (*outlined.grown(printed(end, way, ground + HORN, WALL), HORN), "guessed")
            hooves.append(made[f"{name}{n} hoof"][0])
        every, own = np.concatenate(hooves), bones[bone]
        under = own[own[:, 1] < own[:, 1].min() + first.PAD[part][0] * np.ptp(own[:, 1])]
        low, high, front = float(every[:, 2].min()), float(every[:, 2].max()), float(every[:, 0].max())
        if part == "foot":
            low, high = min(low, float(under[:, 2].min()) - first.PALM), max(high, float(under[:, 2].max()) + first.PALM)
            heel = front - RATIO * (high - low)
            gap = heel + GAP * (front - heel)
        else:
            heel, gap = float(own[:, 0].min()) - first.PALM, float(np.quantile(every[:, 0], 0.5))
        rings = [oval(heel, gap, low, high, ground + up, share) for up, share in CUSHION]
        made[f"{part} pad"] = (*outlined.grown(np.concatenate([own if part == "foot" else under, *rings]), 0.0), "guessed")
    made[f"{ARM} pad"] = (*outlined.grown(behind(bones, pose.joints["shoulder"]), BEHIND), "guessed")
    return digits, made


# The two versions side by side.


def prepared(args: argparse.Namespace, there: first.Fossil, base: legs.Parts, size: float) -> tuple[legs.Parts, dict[str, list[float]], dict[str, Any]]:
    """What the flesh of every part is told from, how much each is to hold, and what is said of the upper arm."""
    whole, factor, said = legs.prepared(args, there, base, PARTS)
    points, faces = first.loose(*first.scanned(args.skull))[0]
    bone = thinnest(there.parts["UpperArm"], 100.0 * points, faces, size)
    room, own = first.roomed(ARM, there.parts["UpperArm"]), first.worn(ARM, *whole[ARM])
    region = first.PARTS[ARM][2]
    others = {
        "fossil": filling(room, own[1], bone["crest"]), "edge on": filling(room, own[1], bone["least"]), "mammals": legs.mammal(ARM, flesh.holds(room) / 1000.0),
        "hide": legs.bare(room), "least crocodilian": factor[region][0], "crocodilians": factor[region][1],
    }  # fmt: skip
    factor[region] = [others["hide"], others["fossil"], others["crocodilians"]]
    told = {"cut": legs.steps(*first.worn(ARM, *base[ARM])), "whole": legs.steps(*own)}
    return whole, factor, {"bone": bone, "others": others, "opened": said["opened"]["elbow"], "alligator": told}


def beside(now: first.Dressed, before: first.Dressed) -> dict[str, Any]:
    """How deep the upper arm is from its elbow up in V2, in V3 and of the outline alone, and how far round it is in the middle in the two."""
    return {"every": [legs.deep(now.room, one, legs.EVERY) for one in (before.flesh, now.flesh, None)], "round": [girth(one.room, one.flesh) for one in (before, now)]}


def footed(skin: Mapping[str, Any], ankle: float) -> dict[str, Any]:
    """How long and how wide the right feet of a joined skin are near the ground, and how far the hind one goes on behind the joint of its ankle."""
    points = skin["points"]
    near = points[:, 1] < points[:, 1].min() + LOW
    out: dict[str, Any] = {}
    for leg, parts in legs.LEGS.items():
        own = np.array([str(name).startswith("right.") and str(name).split(".", 1)[1].startswith(parts) for name in skin["names"]])[skin["of"]] & near
        out[leg] = [float(np.ptp(points[own, axis])) for axis in (0, 2)]
        if leg == "hind":
            out["behind"] = ankle - float(points[own, 0].min())
    return out


def stands(there: first.Fossil, pose: first.Stood) -> dict[str, list[float]]:
    """How steeply each finger and toe slopes, and how high above the ground its bones end here and in V2."""
    (now, slopes), old = stepped(there, pose), first.bent(there, pose.places)
    return {name: [slopes[name], *(float(some[name][:, 1].min()) - pose.ground for some in (now, old))] for name in now}


def filled(skin: Mapping[str, Any]) -> float:
    """How many litres of a joined skin are what fills the hollow behind both upper arms."""
    return float(sum(litres for name, litres in zip(skin["names"], skin["litres"], strict=True) if str(name).endswith(f"{ARM} pad")))


def compared(table: Mapping[str, Any]) -> dict[str, float]:
    """What V3 is held against of V2's table."""
    return {"litres": table["skin"]["litres"], "tonnes": table["balance"]["tonnes"], "hands": table["balance"]["told"][1], **{name: table["parts"][name] for name in (*first.FORE, "foot")}}


def main(argv: Sequence[str] | None = None) -> None:
    args = first.arguments(argv, __doc__, PIECES, SKIN, OUT, legs.SKIN)
    there, head, base = first.read(args)
    told, factor, arm = prepared(args, there, base, head.lies[2])
    if args.lay:
        first.lay(args, first.parted(there, head, told, factor, legs.SHAPED, shod))
        return
    kept, skin = first.loaded(args)
    if not args.before.is_file():
        first.fail(f"{named(args.before, ROOT)} is missing. Make it with tools/triceratops_view.py --join")
    with np.load(args.before, allow_pickle=False) as opened:
        old = {name: opened[name] for name in ("points", "names", "of")}
    room = first.roomed(ARM, there.parts["UpperArm"])
    before, now = (first.Dressed(room, *flesh.filled(room, first.worn(ARM, *some[ARM])[1], amount, first.HIDE)) for some, amount in ((base, arm["others"]["crocodilians"]), (told, arm["others"]["fossil"])))
    pose, earlier = first.stood(there), json.loads(legs.OUT.read_text(encoding="utf-8"))
    was, have = (footed(some, float(pose.joints["ankle"][0])) for some in (old, skin))
    feet = {"digits": stands(there, pose), **{name: [was[name], have[name]] for name in have}}
    chosen = {
        **{name: one for name, one in earlier["chosen"].items() if name not in ("digits", "skin")}, "skin": [first.HIDE, first.THIN, SKINNED, first.PALM], "toes": list(TOES), "fingers": list(FINGERS), "slopes": [*SLOPES, FREE], "hooves": [HOOF, HORN, WALL],
        "pad": [RATIO, GAP, *(one for ring in CUSHION for one in ring)], "upper arms": "as far round for their bone as the fossil's", "behind the elbow": [*BLADE, ELBOW, BEHIND],
    }  # fmt: skip
    result = {**first.found(there, kept, skin, factor), "arm": {**arm, **beside(now, before), "filled": filled(skin)}, "feet": feet, "v2": compared(earlier), "chosen": chosen}
    table = {"about": ABOUT, "version": VERSION, "source": SOURCES, **tidy(result, first.WRITTEN)}
    first.written(args, table, f"triceratops: {result['skin']['litres']:.0f} litres, {100 * result['balance']['told'][1]:.0f}% of its weight on its hands · its upper arms hold {result['parts'][ARM]:.0f} litres where V2's held {result['v2'][ARM]:.0f} · its hind foot is {have['hind'][0]:.0f} cm long")


if __name__ == "__main__":
    main()
