"""Say why a refit stops on another skeleton. The second: where the trunk's bones are held while its width is fitted, and where they are set afterwards. With --neck the first: where the shoulder lies along the neck's bones before and after they are stretched.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/second_skeleton_why.py -- --animal Gorgosaurus

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/second_skeleton_why.py -- --animal Suchomimus --neck

The second refit narrows the trunk until its skin holds the published
hull of its bones no worse than before. It ends with a check of its own:
the hull that held the trunk's width must be the hull that is set on the
fitted rig, and how far each stands out of the skin must agree within a
millimetre. On the Tyrannosaurus they agree. On Gorgosaurus they differ
by 3.6 mm and the run stops.

This runs the second refit as it is, in this process, from the files
`second_skeleton.py` left for an animal. It watches two of the first
refit's own functions while the second refit calls them: `placements`,
which sets the published hulls on a rig, and `outside`, which says how far
a hull stands out of a skin. Neither is changed. Each is called as it is
and what it returns is passed on. From what they were given this reads,
for the placing the fit used and for the placing on the fitted rig, where
the middle of the hips and of the shoulders lay, how far apart the joints
were, how far the trunk's hull moved between the two, and how far out of
the fitted skin each placing stands.

Where the second refit stops later, at another check of its own, the
hull has been set and measured by then and is read all the same.

The run fails if the second refit stops before the hull was set four
times, if the fit's placing is not the placing
on the animal whose lengths alone were fitted, if the two distances read
here are not the ones the second refit's own message gives where it
stops, if they agree within its allowance where it stops or differ by
more where it passes, or if a middle has not moved by what bringing two
joints together about the mid-plane foretells.

With `--neck` it runs the first refit instead, and watches `measure`,
which the first refit calls once on the artist's animal and once on the
refitted copy. The first refit reads the neck along the line of the
back's joints, from the place on that line nearest the shoulders' middle
to the head, and solves one factor for the neck's bones as if that place
kept its distance along them. This solves the factor again by the same
two lines of `refit_maths.py`, and reads where the place lay before and
where it lies after, and which stretch of the line each is on by the
first refit's own `beside`. The run fails if the model was not measured
twice, if the neck's bones are not that many times as long afterwards,
if the neck is off by more or less than the place moved, if that is not
the figure in the first refit's own message where its check of the neck
stops it, or if the neck is beyond the allowance where the check passes.
An animal the first refit refuses for a segment scaled beyond its limit
is refused before anything is refitted, and there is nothing to read.

Nothing either refit writes is kept: each writes under `build/`, in a
folder of this tool's own. The numbers go beside the review page, a file
an animal: `why-<animal>.json` for the trunk and `neck-<animal>.json`
for the neck. `--verify` compares them with the saved ones and writes
nothing. `--self-test` checks this tool's reading against Blender's own
on a made-up rig and a made-up skin, and its reading of the neck on a
made-up line with a corner, and needs no study.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refit_maths as maths
import rex_refit as base
import second_skeleton as chain

# The second refit's own allowance between the two distances, in metres.
ALLOWED = 1e-3
# What the second refit says when that check stops it.
STOP = re.compile(r"the Torso's bones stand ([0-9.]+) m out as fitted and ([0-9.]+) m as set on the rig")
# The joints whose middles the trunk's hull is set between, and the bone each is the head of.
JOINTS = {"hips": "DEF-thigh", "shoulders": "DEF-upperarm"}
# How near two readings of one thing must lie, in metres: the message gives four places.
SAID, SAME = 6e-5, 1e-6
# Below this a saved number is written as nothing: a tenth of a micron, where a rig kept in single precision has only noise.
NOISE = 1e-7
ABOUT = {
    "what": "The second refit run as it is on one animal, with the first refit's `placements` and `outside` watched as it calls them.",
    "placings": "The trunk's hull is set four times: once for the fit, on the animal whose lengths alone were fitted, and then on each of the three animals.",
    "before": "The joints and their middle when the hull was set for the fit.",
    "after": "The same on the animal the second refit made, where the hull is set at the end.",
    "off_the_mid_plane_m": "How far to one side of the rig's own mid-plane the middle of the left and the right joint lies.",
    "closer": "How many times as far apart sideways the two joints are after the second refit as before.",
    "foretold_m": "How far the middle moves if the two joints are brought together about the mid-plane: what it lay off the plane, times one less closer.",
    "trunk_hull": "How far the hull's corners lie, at most, from where they were set for the fit, and by how much the line from hip to shoulder it is laid along has turned.",
    "farthest_outside_m": "How far the hull stands out of the fitted skin: as_fitted where the fit held it, as_set_on_the_rig where it is set at the end. The second refit stops if they are more than allowed apart.",
    "second_refit": "How the second refit ended: passed, or stopped_with its own message. stopped_by_this_check says whether the check of the two distances stopped it, or a later one.",
}


def fail(message):
    raise SystemExit(f"why: {message}")


def need(held, message):
    if not held:
        fail(message)


class Watch:
    """Call two of the first refit's functions as they are, and keep what each was given."""

    def __init__(self):
        self.placings = []
        self.kept = (base.placements, base.outside)

    def __enter__(self):
        base.placements, base.outside = self.placements, self.outside
        return self

    def __exit__(self, *_):
        base.placements, base.outside = self.kept

    def placements(self, rig, where, skeleton, pieces, scale):
        found = self.kept[0](rig, where, skeleton, pieces, scale)
        self.placings.append(
            {
                "rig": rig.name,
                "scale": float(scale),
                "hips": [base.head_of(rig, f"{JOINTS['hips']}.{side}") for side in base.SIDES],
                "shoulders": [base.head_of(rig, f"{JOINTS['shoulders']}.{side}") for side in base.SIDES],
                "middles": {"hips": np.array(where["hip"], dtype=float), "shoulders": np.array(where["shoulder"], dtype=float)},
                "torso": [np.array(hull["points"], dtype=float) for hull in found if hull["name"].startswith("Torso")],
            }
        )
        return found

    def outside(self, tree, points):
        # The first skin a hull is measured against after a placing is that animal's.
        if self.placings:
            self.placings[-1].setdefault("tree", tree)
        return self.kept[1](tree, points)


def farthest(tree, hulls):
    """How far the farthest corner of some hulls stands out of a skin, in the skin's own units."""
    return max(float(base.proud(tree, hull).max()) for hull in hulls)


def joints_of(placing, name):
    """Two joints of one placing in metres: how far apart, how far apart sideways and where their middle lies."""
    left, right = (np.array(at) * placing["scale"] for at in placing[name])
    middle = (left + right) / 2
    need(float(np.abs(middle - placing["middles"][name] * placing["scale"]).max()) < SAME, f"the middle of the {name} is not the point the hull was set by")
    return {"apart_m": float(np.linalg.norm(left - right)), "apart_sideways_m": float(abs(left[0] - right[0])), "off_the_mid_plane_m": float(middle[0])}, middle


def read(placings, stopped):
    """What four placings of the trunk's hull say, in metres. `stopped` is the second refit's message where this check stopped it."""
    need(len(placings) == 4, f"the trunk's hull was set {len(placings)} times, not four")
    fit, _, lengths, body = placings
    need(fit["rig"] == lengths["rig"], "the hull was not set for the fit on the animal whose lengths alone were fitted")
    need(len(fit["torso"]) == len(body["torso"]) > 0, "the trunk has no hull, or not the same hulls each time")
    need(all(float(np.abs(a - b).max()) == 0.0 for a, b in zip(fit["torso"], lengths["torso"], strict=True)), "the fit's placing is not the placing on the lengths animal")
    need("tree" in body, "the hull set on the fitted rig was never measured against its skin")
    scale = body["scale"]
    found = {}
    for name in JOINTS:
        before, was = joints_of(fit, name)
        after, now = joints_of(body, name)
        closer = after["apart_sideways_m"] / before["apart_sideways_m"]
        moved, foretold = float(np.linalg.norm(now - was)), abs(before["off_the_mid_plane_m"]) * abs(1.0 - closer)
        need(abs(moved - foretold) < SAME, f"the middle of the {name} moved {moved:.6f} m where bringing them together about the mid-plane foretells {foretold:.6f} m")
        found[name] = {"before": before, "after": after, "closer": closer, "middle_moved_m": moved, "foretold_m": foretold}
    along = [placing["middles"]["shoulders"] - placing["middles"]["hips"] for placing in (fit, body)]
    cosine = float(np.dot(along[0], along[1]) / (np.linalg.norm(along[0]) * np.linalg.norm(along[1])))
    found["trunk_hull"] = {
        "hulls": len(fit["torso"]),
        "corners": int(sum(len(hull) for hull in fit["torso"])),
        "hip_to_shoulder_m": float(np.linalg.norm(along[0])) * scale,
        "farthest_corner_moved_m": max(float(np.linalg.norm(a - b, axis=1).max()) for a, b in zip(fit["torso"], body["torso"], strict=True)) * scale,
        "line_turned_deg": math.degrees(math.acos(max(-1.0, min(1.0, cosine)))),
    }
    fitted, as_set = farthest(body["tree"], fit["torso"]) * scale, farthest(body["tree"], body["torso"]) * scale
    apart = abs(fitted - as_set)
    if stopped:
        told = [float(figure) for figure in STOP.search(stopped).groups()]
        need(abs(told[0] - fitted) < SAID and abs(told[1] - as_set) < SAID, f"read {fitted:.4f} m and {as_set:.4f} m where the second refit says {told[0]:.4f} m and {told[1]:.4f} m")
        need(apart > ALLOWED, "the second refit stopped though the two distances agree within its allowance")
    else:
        need(apart <= ALLOWED, "the second refit passed though the two distances differ by more than its allowance")
    found["farthest_outside_m"] = {"as_fitted": fitted, "as_set_on_the_rig": as_set, "apart": apart, "allowed": ALLOWED}
    return found


def tidy(value):
    """Numbers as they are saved: six figures, and nothing where a single-precision rig left only noise."""
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, float):
        return 0.0 if abs(value) < NOISE else float(f"{value:.6g}")
    return value


def second_refit(animal, build):
    """Run the second refit as it is on what the chain left for an animal. Returns the placings and what stopped it, if anything did."""
    import rex_body

    step = {one.key: one for one in chain.PLAN}["body"]
    mine = build / "why"
    argv = chain.command(step, animal, Path("-"), Path("-"), build, "-", "-")
    flags = argv[argv.index("--") + 1 :]
    for flag in ("--out", "--build"):
        flags[flags.index(flag) + 1] = str(mine)
    for flag, by, name in step.reads:
        need(Path(flags[flags.index(flag) + 1]).is_file(), f"{by} left no {name} for {animal}: run second_skeleton.py first")
    kept, sys.argv = sys.argv, [sys.argv[0], "--", *flags]
    stopped = None
    try:
        with Watch() as watch:
            try:
                rex_body.main()
            except SystemExit as stop:
                stopped = str(stop)
    finally:
        sys.argv = kept
    need(len(watch.placings) == 4, f"the second refit stopped before the trunk's hull was set four times: {stopped}")
    return watch.placings, stopped


# --- the first refit's neck ---------------------------------------------------

# What the first refit says when its check of the neck stops it.
NECK_STOP = re.compile(r"the neck is ([+-][0-9.]+)% off the skeleton's after the refit")
# How near the bones' length after the refit must lie to the factor times their length before, in file units: the rig is kept in single precision.
STRETCHED = 2e-6
# How near the miss read here must lie to the one the first refit's message gives, which has two decimals of a per cent.
TOLD = 5.1e-5
NECK_ABOUT = {
    "what": "The first refit run as it is on one animal, with its own `measure` watched as it calls it: once on the artist's animal, once on the refitted copy.",
    "units": "Lengths ending _units are in the model's file units, which are the same for every animal. Those ending _m are in this animal's metres.",
    "neck": "The neck is read along the line of the back's joints, from the place on that line nearest the shoulders' middle to the joint of the head.",
    "solved": "The factor the first refit gives the neck's bones. It is the one that makes the neck as long as asked if the shoulder keeps its place along the bones: factor × bones − shoulder_along = asked.",
    "shoulder_along_the_neck_units": "How far along the line from the first neck joint the place nearest the shoulders lies: before, on the artist's animal, and after, on the copy whose neck was stretched.",
    "shift": "How far that place moved back along the line. The neck reads longer by exactly this, since its bones are as long as solved.",
    "miss": "How far the neck read after the refit is from the neck asked for, as a share. allowed is the first refit's own limit.",
    "shoulder_nearest": "The stretch of the line the shoulders' middle lies nearest, by the first refit's own `beside`: the two joints it runs between, how far along it the place is, how long it is and how far the shoulder is from it.",
    "first_refit": "How the first refit ended: passed, or stopped_with its own message. stopped_by_this_check says whether its check of the neck stopped it.",
}


class Measured:
    """Call the first refit's `measure` as it is, and keep what it returned each time."""

    def __init__(self):
        self.seen = []
        self.kept = base.measure

    def __enter__(self):
        base.measure = self.measure
        return self

    def __exit__(self, *_):
        base.measure = self.kept

    def measure(self, rig, skin, bones, shares):
        found = self.kept(rig, skin, bones, shares)
        lengths, where = found
        self.seen.append(
            {
                "rig": rig.name,
                "lengths": {name: float(length) for name, length in lengths.items()},
                "line": np.array(where["line"], dtype=float),
                "far": np.array(where["far"], dtype=float),
                "shoulder": np.array(where["shoulder"], dtype=float),
                "at_shoulder": float(where["at_shoulder"]),
                # The joints the line runs through, from the tip of the tail to the head, as `measure` lists them.
                "stations": ["tip", *reversed(base.TAIL), *where["spine"]],
            }
        )
        return found


def place_of(measure):
    """The stretch of the back's line that a measure's shoulder lies nearest, by the first refit's own `beside`."""
    line, far, shoulder = measure["line"], measure["far"], measure["shoulder"]
    at = base.beside(line, far, shoulder)
    need(abs(at - measure["at_shoulder"]) < 1e-9, "the shoulder's place along the line is not the one the first refit read")
    stretch = int(np.clip(np.searchsorted(far, at, side="right") - 1, 0, len(far) - 2))
    long = float(far[stretch + 1] - far[stretch])
    foot = line[stretch] + (at - far[stretch]) / long * (line[stretch + 1] - line[stretch])
    return {
        "from_the_joint_of": measure["stations"][stretch],
        "to_the_joint_of": measure["stations"][stretch + 1],
        "along_units": float(at - far[stretch]),
        "long_units": long,
        "shoulder_off_the_line_units": float(np.linalg.norm(shoulder - foot)),
    }


def read_neck(seen, stopped, wanted):
    """What two measures say of the neck. `wanted` is the skeleton's lengths in metres, `stopped` the first refit's message where its check of the neck stopped it."""
    need(len(seen) == 2, f"the model was measured {len(seen)} times, not once before a refit and once after")
    before, after = seen
    need(before["rig"] != after["rig"], "the same rig was measured twice")
    was, now = before["lengths"], after["lengths"]
    # The two lines of `refit_maths.factors` that solve the neck.
    scale = maths.base(was["trunk"], wanted["trunk"])
    factor = maths.chain(wanted["neck"], scale, -was["neck_before"], was["neck_bones"])
    asked = wanted["neck"] / scale
    need(abs(now["neck_bones"] - factor * was["neck_bones"]) < STRETCHED, f"the neck's bones are {now['neck_bones'] / was['neck_bones']:.5f} times as long after the refit, not {factor:.5f}")
    shift = was["neck_before"] - now["neck_before"]
    miss = now["neck"] / asked - 1.0
    # The neck is its bones less the part behind the shoulder, so with the bones as long as solved all of the miss is the shoulder's place having moved along them.
    need(abs(miss - shift / asked) < STRETCHED / asked, "the neck misses by more or less than the shoulder's place moved")
    if stopped:
        told = float(NECK_STOP.search(stopped)[1]) / 100.0
        need(abs(told - miss) < TOLD, f"read a neck {miss:+.2%} off where the first refit says {told:+.2%}")
        need(abs(miss) > base.CLOSE, "the first refit stopped though the neck is within its allowance")
    else:
        need(abs(miss) <= base.CLOSE, "the first refit passed though the neck is beyond its allowance")
    return {
        "metres_for_one_file_unit": scale,
        "neck": {
            "asked_m": wanted["neck"],
            "asked_units": asked,
            "factor": factor,
            "bones_units": {"before": was["neck_bones"], "after": now["neck_bones"]},
            "shoulder_along_the_neck_units": {"before": was["neck_before"], "after": now["neck_before"]},
            "shift_units": shift,
            "shift_m": shift * scale,
            "read_m": now["neck"] * scale,
            "miss": miss,
            "allowed": base.CLOSE,
        },
        "shoulder_nearest": {"before": place_of(before), "after": place_of(after)},
    }


def first_refit(animal, build):
    """Run the first refit as it is on what the chain left for an animal. Returns its measures, what stopped it if anything did, and the skeleton's lengths."""
    step = {one.key: one for one in chain.PLAN}["refit"]
    mine = build / "why-neck"
    argv = chain.command(step, animal, Path("-"), Path("-"), build, "-", "-")
    flags = argv[argv.index("--") + 1 :]
    for flag in ("--out", "--build"):
        flags[flags.index(flag) + 1] = str(mine)
    for flag, by, name in step.reads:
        need(Path(flags[flags.index(flag) + 1]).is_file(), f"{by} left no {name} for {animal}: run second_skeleton.py first")
    wanted = json.loads(Path(flags[flags.index("--skeleton") + 1]).read_text(encoding="utf-8"))["lengths"]
    kept, sys.argv = sys.argv, [sys.argv[0], "--", *flags]
    stopped = None
    try:
        with Measured() as watch:
            try:
                base.main()
            except SystemExit as stop:
                stopped = str(stop)
            except ValueError as refused:
                # A segment beyond the first refit's stated limit: it refuses before it refits anything.
                fail(f"the first refit refused {animal} before any refit: {refused}")
    finally:
        sys.argv = kept
    need(len(watch.seen) == 2, f"the first refit stopped before it measured its copy: {stopped}")
    return watch.seen, stopped, wanted


def neck(args, name):
    """Read the first refit's neck for one animal, and write or compare the table."""
    seen, stopped, wanted = first_refit(args.animal, args.build.resolve() / name)
    here = bool(stopped and NECK_STOP.search(stopped))
    found = read_neck(seen, stopped if here else None, wanted)
    ended = {"passed": stopped is None, "stopped_with": stopped, "stopped_by_this_check": here}
    whole = tidy({"about": NECK_ABOUT, "version": chain.VERSION, "animal": args.animal, "first_refit": ended, **found})
    read, places = whole["neck"], whole["shoulder_nearest"]
    print(
        f"why: {args.animal}: the neck's bones are stretched {read['factor']:.3f} times; the place nearest the shoulders lay {read['shoulder_along_the_neck_units']['before']:.5f} file units along them,"
        f" between {places['before']['from_the_joint_of']} and {places['before']['to_the_joint_of']}, and lies {read['shoulder_along_the_neck_units']['after']:.5f} after,"
        f" between {places['after']['from_the_joint_of']} and {places['after']['to_the_joint_of']}; the neck reads {read['miss']:+.2%} off where {base.CLOSE:.1%} is allowed; the first refit"
        f" {'passed' if stopped is None else 'stopped here' if here else 'passed this check and stopped at a later one'}"
    )
    settled(whole, args.out.resolve() / f"neck-{name}.json", args.verify)


def settled(whole, saved, verify):
    """Write a table, or compare it with the saved one and write nothing."""
    if verify:
        need(saved.is_file(), f"nothing saved to compare: {saved}")
        gaps = chain.differing(whole, json.loads(saved.read_text(encoding="utf-8")))
        need(not gaps, "the numbers differ from the saved ones: " + "; ".join(gaps[:6]))
        print(f"why: the numbers agree with {saved.name}")
        return
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(whole, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"why: wrote {saved.name}")


def neck_self_test():
    """Check the neck's reading on made-up measures: a line with a corner, and a shoulder beside the corner."""
    # A line that runs 1 forward and then turns straight up, and a shoulder just past the corner: nearest the second stretch, 0.3 along it.
    stations = ["tip", "DEF-neck.01", "DEF-neck.02"]
    shoulder = np.array([0.2, 0.9, 0.3])

    def measured(rig, first, lengths):
        line = np.array([[0.0, 0.0, 0.0], [0.0, first, 0.0], [0.0, first, 1.0]])
        far = base.run_of(line)
        return {"rig": rig, "lengths": lengths, "line": line, "far": far, "shoulder": shoulder, "at_shoulder": base.beside(line, far, shoulder), "stations": stations}

    before = measured("Rig", 1.0, {"trunk": 2.0, "neck_bones": 2.0, "neck_before": 1.3, "neck": 0.7})
    place = place_of(before)
    need((place["from_the_joint_of"], place["to_the_joint_of"]) == ("DEF-neck.01", "DEF-neck.02"), "self-test: a shoulder past a corner is not read as nearest the stretch after it")
    need(abs(place["along_units"] - 0.3) < 1e-12 and abs(place["long_units"] - 1.0) < 1e-12, "self-test: the place along its stretch is not read as made")
    need(abs(place["shoulder_off_the_line_units"] - math.hypot(0.2, 0.1)) < 1e-12, "self-test: how far the shoulder is from the line is not read as made")
    # The skeleton asks for a neck of 3.4 m at 2 m a file unit: 1.7 units, so the bones are stretched (1.7 + 1.3) / 2 = 1.5 times.
    # The first stretch is then 1.5 long, the shoulder's foot on it at 0.9 is nearer than the second stretch, and its place jumps back from 1.3 to 0.9.
    wanted = {"trunk": 4.0, "neck": 3.4}
    after = measured("Rig.001", 1.5, {"trunk": 2.0, "neck_bones": 3.0, "neck_before": 0.9, "neck": 2.1})
    place = place_of(after)
    need((place["from_the_joint_of"], place["to_the_joint_of"]) == ("tip", "DEF-neck.01") and abs(place["along_units"] - 0.9) < 1e-12, "self-test: a shoulder beside a stretched stretch is not read as nearest it")
    said = "refit: the neck is +23.53% off the skeleton's after the refit"
    found = read_neck([before, after], said, wanted)
    read = found["neck"]
    need(found["metres_for_one_file_unit"] == 2.0 and abs(read["factor"] - 1.5) < 1e-12 and abs(read["asked_units"] - 1.7) < 1e-12, "self-test: the neck's factor is not read as solved")
    need(abs(read["shift_units"] - 0.4) < 1e-12 and abs(read["shift_m"] - 0.8) < 1e-12, "self-test: the shoulder's place is not read as moved by 0.4")
    need(abs(read["miss"] - 0.4 / 1.7) < 1e-12 and abs(read["read_m"] - 4.2) < 1e-12, "self-test: the neck is not read as 0.4 of 1.7 long")
    # Refused: another figure in the message, a pass with the neck this far off, bones not as long as solved, and one measure alone.
    shorter = {**after, "lengths": {**after["lengths"], "neck_bones": 2.9, "neck": 2.0}}
    for measures, message, wanted_words in (
        ([before, after], said.replace("23.53", "13.53"), "where the first refit says"),
        ([before, after], None, "passed though"),
        ([before, shorter], said, "times as long after the refit"),
        # A neck that is not its bones less the part behind the shoulder: bones as solved, the place moved 0.4, and the neck 0.5 long.
        ([before, {**after, "lengths": {**after["lengths"], "neck": 2.2}}], said.replace("23.53", "29.41"), "more or less than the shoulder's place moved"),
        ([before], said, "not once before a refit and once after"),
        ([before, {**after, "rig": "Rig"}], said, "measured twice"),
    ):
        try:
            read_neck(measures, message, wanted)
            fail("self-test: a reading of the neck that does not fit was let pass")
        except SystemExit as stop:
            need(wanted_words in str(stop), f"self-test: a reading of the neck that does not fit was let pass: {stop}")
    # A neck within the allowance is a pass, and a stop there is refused.
    near = {**after, "lengths": {"trunk": 2.0, "neck_bones": 3.0, "neck_before": 1.295, "neck": 1.705}}
    need(abs(read_neck([before, near], None, wanted)["neck"]["miss"] - 0.005 / 1.7) < 1e-12, "self-test: a neck within the allowance is not read as a pass")
    try:
        read_neck([before, near], said.replace("23.53", "0.29"), wanted)
        fail("self-test: a stop with the neck within the allowance was let pass")
    except SystemExit as stop:
        need("stopped though" in str(stop), "self-test: a stop with the neck within the allowance was let pass")

    # The watched function is a stand-in here: it must be called as it is, its answer passed on, and put back.
    def stand_in(rig, skin, bones, shares):
        return {"trunk": 2.0, "neck": 0.7}, {"line": before["line"], "far": before["far"], "shoulder": shoulder, "at_shoulder": before["at_shoulder"], "spine": ["DEF-spine", "DEF-neck.01"]}

    class Named:
        name = "Rig"

    was = base.measure
    base.measure = stand_in
    try:
        with Measured() as watch:
            lengths, where = base.measure(Named(), None, None, None)
            need(lengths == {"trunk": 2.0, "neck": 0.7} and where["spine"] == ["DEF-spine", "DEF-neck.01"], "self-test: what the watched measure returned was not passed on")
        need(base.measure is stand_in, "self-test: the watched measure was not put back")
    finally:
        base.measure = was
    one = watch.seen[0]
    need(len(watch.seen) == 1 and one["rig"] == "Rig" and one["lengths"] == {"trunk": 2.0, "neck": 0.7}, "self-test: a measure was not kept")
    need(one["stations"] == ["tip", *reversed(base.TAIL), "DEF-spine", "DEF-neck.01"] and one["at_shoulder"] == before["at_shoulder"], "self-test: the line's joints were not kept as the first refit lists them")
    need(np.array_equal(one["line"], before["line"]) and np.array_equal(one["far"], before["far"]) and np.array_equal(one["shoulder"], shoulder), "self-test: the line, how far along it runs and the shoulder were not kept")


# How much closer the made-up joints are in each of the self-test's four placings: the fit, the artist's animal, the lengths animal, the fitted one.
CLOSER = (1.0, 0.8, 1.0, 0.25)


def self_test():
    """Check the watching and the reading on a made-up rig and a made-up skin."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bones = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", bones)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    # The shoulders' middle lies 0.02 to one side. The hips' lies on the mid-plane.
    heads = {"DEF-thigh.L": (0.5, 0.0, 2.0), "DEF-thigh.R": (-0.5, 0.0, 2.0), "DEF-upperarm.L": (0.62, -2.0, 1.8), "DEF-upperarm.R": (-0.58, -2.0, 1.8)}
    for name, head in heads.items():
        bone = bones.edit_bones.new(name)
        bone.head, bone.tail = head, (head[0], head[1], head[2] - 0.5)
    bpy.ops.object.mode_set(mode="OBJECT")

    def where_of(closer):
        at = {name: np.array(head) * np.array([closer, 1.0, 1.0]) for name, head in heads.items()}
        return {"hip": (at["DEF-thigh.L"] + at["DEF-thigh.R"]) / 2, "shoulder": (at["DEF-upperarm.L"] + at["DEF-upperarm.R"]) / 2}

    # A skin that is a box, and a hull that is a smaller box standing 0.05 out of its side.
    corners = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-3.0, 1.0) for z in (0.0, 3.0)])
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tree = BVHTree.FromPolygons([tuple(corner) for corner in corners], faces)
    hull = np.array([[x, y, z] for x in (0.5, 1.05) for y in (-2.0, -1.0) for z in (1.0, 2.0)])
    need(abs(farthest(tree, [hull]) - 0.05) < 1e-6, "self-test: a hull 0.05 out of a box is not read as 0.05 out")
    need(abs(farthest(tree, [hull + np.array([0.004, 0.0, 0.0])]) - 0.054) < 1e-6, "self-test: a hull moved 0.004 farther out is not read as 0.004 farther out")
    need(farthest(tree, [hull - np.array([0.2, 0.0, 0.0])]) == 0.0, "self-test: a hull inside a box is read as standing out of it")

    # The functions watched are stand-ins here: what matters is that each is called as it is and its answer passed on.
    given = []

    def stand_in(rig, where, skeleton, pieces, scale):
        given.append(where)
        return [{"name": "Torso 1", "points": hull + np.array([where["shoulder"][0] - 0.02, 0.0, 0.0])}, {"name": "Neck 1", "points": hull * 2.0}]

    kept = (base.placements, base.outside)
    base.placements = stand_in
    try:
        with Watch() as watch:
            # The second placing is the artist's own animal, which is another: here it stands in with joints a little closer.
            for closer in CLOSER:
                answer = base.placements(rig, where_of(closer), None, None, 2.0)
                need(len(answer) == 2 and answer[1]["name"] == "Neck 1", "self-test: what the watched function returned was not passed on")
                # The rig itself is not narrowed here, so the joints are given as the fourth placing would find them.
                watch.placings[-1]["hips"] = [np.array(heads[f"DEF-thigh.{side}"]) * np.array([closer, 1.0, 1.0]) for side in base.SIDES]
                watch.placings[-1]["shoulders"] = [np.array(heads[f"DEF-upperarm.{side}"]) * np.array([closer, 1.0, 1.0]) for side in base.SIDES]
                share, far = base.outside(tree, answer[0]["points"])
                need(abs(far - (0.03 + 0.02 * closer)) < 1e-6 and 0.0 < share <= 0.5, "self-test: the watched measure does not give the first refit's own answer")
        need(base.placements is stand_in and base.outside is kept[1], "self-test: the watched functions were not put back")
    finally:
        base.placements, base.outside = kept
    need(len(given) == 4 and len(watch.placings) == 4 and all("tree" in placing for placing in watch.placings), "self-test: a placing or its skin was not kept")
    need(watch.placings[0]["rig"] == "Rig" and len(watch.placings[0]["torso"]) == 1, "self-test: the trunk's hull was not picked out of what was placed")

    said = "body: the Torso's bones stand 0.1000 m out as fitted and 0.0700 m as set on the rig"
    found = read(watch.placings, said)
    shoulders, hips = found["shoulders"], found["hips"]
    # In metres: one file unit is 2 m here. The middle lay 0.04 m off and the joints came a quarter as far apart, so it moved three quarters of that, 0.03 m.
    need(abs(shoulders["before"]["off_the_mid_plane_m"] - 0.04) < 1e-9 and abs(shoulders["closer"] - 0.25) < 1e-9, "self-test: the shoulders are not read as set")
    need(abs(shoulders["middle_moved_m"] - 0.03) < 1e-9 and abs(shoulders["foretold_m"] - 0.03) < 1e-9, "self-test: the middle of the shoulders did not move as foretold")
    need(hips["middle_moved_m"] == 0.0 and hips["before"]["off_the_mid_plane_m"] == 0.0, "self-test: hips that mirror each other have a middle that moved")
    need(abs(found["trunk_hull"]["farthest_corner_moved_m"] - 0.03) < 1e-9 and found["trunk_hull"]["corners"] == 8, "self-test: the hull is not read as moved by 0.03 m")
    # The line ran 0.02 to one side over a length of hypot(2.0, 0.2) and now runs 0.005 to that side.
    long = math.hypot(2.0, 0.2)
    need(abs(found["trunk_hull"]["line_turned_deg"] - math.degrees(math.atan(0.02 / long) - math.atan(0.005 / long))) < 1e-6, "self-test: the line from hip to shoulder is not read as turned")
    out = found["farthest_outside_m"]
    # Against the fourth skin, which is the same box: 0.10 m as fitted and 0.07 m as set, farther apart than is allowed.
    need(abs(out["as_fitted"] - 0.10) < 1e-6 and abs(out["as_set_on_the_rig"] - 0.07) < 1e-6, "self-test: the two distances are not read as made")
    # A message that gives another distance is refused, and so is a pass where the two are farther apart than is allowed,
    # and so is a stop where the hull was set where the fit held it and the two agree.
    unmoved = [*watch.placings[:3], {**watch.placings[3], "torso": watch.placings[0]["torso"]}]
    for placings, message, wanted in (
        (watch.placings, said.replace("0.1000", "0.2000"), "where the second refit says"),
        (watch.placings, None, "passed though"),
        (unmoved, said.replace("0.0700", "0.1000"), "stopped though"),
    ):
        try:
            read(placings, message)
            fail("self-test: a reading that does not fit how the second refit ended was let pass")
        except SystemExit as stop:
            need(wanted in str(stop), "self-test: a reading that does not fit how the second refit ended was let pass")
    need(read(unmoved, None)["farthest_outside_m"]["apart"] == 0.0, "self-test: a hull set where the fit held it is not read as agreeing")
    try:
        read(watch.placings[:3], None)
        fail("self-test: three placings were read as four")
    except SystemExit as stop:
        need("not four" in str(stop), "self-test: three placings were read as four")
    need(tidy({"a": 0.123456789, "b": 2e-8, "c": 3, "d": {"e": -2e-7}}) == {"a": 0.123457, "b": 0.0, "c": 3, "d": {"e": -2e-7}}, "self-test: numbers are not saved to six figures")
    neck_self_test()
    print(
        "why: self-test passed · a made-up rig whose shoulders lie 0.04 m off the mid-plane, brought a quarter as far apart, moves its trunk's hull 0.03 m and is read so,"
        " and a made-up neck stretched 1.5 times past its shoulder reads 0.4 long of 1.7"
    )


def arguments():
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--animal", default="Gorgosaurus", help="by its name in the archive or by its file's name here")
    parser.add_argument("--out", type=Path, default=chain.REVIEW, help="the folder of the tables, beside the review page")
    parser.add_argument("--build", type=Path, default=chain.BUILDS, help="where second_skeleton.py left each animal's files")
    parser.add_argument("--neck", action="store_true", help="read the first refit's neck in place of the second refit's trunk")
    parser.add_argument("--verify", action="store_true", help="compare, write nothing")
    parser.add_argument("--self-test", action="store_true", help="check the reading on a made-up rig and stop")
    return parser.parse_args(own)


def main():
    args = arguments()
    if args.self_test:
        self_test()
        return
    name = chain.slug(args.animal)
    # An animal may be asked for by its file's name, which a shell takes more kindly than brackets.
    args.animal = chain.recorded(args.animal, args.build.resolve())
    if args.neck:
        neck(args, name)
        return
    placings, stopped = second_refit(args.animal, args.build.resolve() / name)
    here = bool(stopped and STOP.search(stopped))
    found = read(placings, stopped if here else None)
    ended = {"passed": stopped is None, "stopped_with": stopped, "stopped_by_this_check": here}
    whole = tidy({"about": ABOUT, "version": chain.VERSION, "animal": args.animal, "second_refit": ended, "metres_for_one_file_unit": placings[-1]["scale"], **found})
    saved = args.out.resolve() / f"why-{name}.json"
    out, shoulders = whole["farthest_outside_m"], whole["shoulders"]
    print(
        f"why: {args.animal}: the shoulders' middle lies {abs(shoulders['before']['off_the_mid_plane_m']) * 1000:.1f} mm off the mid-plane and moved {shoulders['middle_moved_m'] * 1000:.1f} mm;"
        f" the trunk's hull moved up to {whole['trunk_hull']['farthest_corner_moved_m'] * 1000:.1f} mm; it stands {out['as_fitted'] * 1000:.1f} mm out as fitted and"
        f" {out['as_set_on_the_rig'] * 1000:.1f} mm as set, {out['apart'] * 1000:.1f} mm apart where {ALLOWED * 1000:.0f} mm is allowed; the second refit"
        f" {'passed' if stopped is None else 'stopped here' if here else 'passed this check and stopped at a later one'}"
    )
    settled(whole, saved, args.verify)


if __name__ == "__main__":
    main()
