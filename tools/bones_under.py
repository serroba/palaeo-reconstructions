"""Set a two-legged animal's feet under its weight, see whether a living bird does, and say what the weight leaves open for the Tyrannosaurus.

    python tools/bones_under.py --bird pcbi.1008843.s006.zip --leg "Hutchinson Trex SIMM 2005-2013.zip"
    python tools/bones_under.py --bird pcbi.1008843.s006.zip --leg "Hutchinson Trex SIMM 2005-2013.zip" --verify

Bones V29 told the leg rule eight numbers about a walk. The one that matters
most to a bird, how far ahead of the hip the foot is set, is in no track and
no skeleton. But an animal on two legs that does not tip over has its feet
press under its weight, so the number follows from where the weight is:
`tools/bones/under.py`.

A walking and a running tinamou are asked first, twice. Where was the weight
as they were filmed, and where did the feet press? And where are the feet put
by what a fossil could give: what each part weighs, how high the hip is, how
long the stride, and legs posed by the rule? The knee is then as far off as
it is. The forces are a simulation's in both.

The Tyrannosaurus is asked the other way round. Others have worked out where
its weight can have been, from the lightest to the heaviest flesh on four
adults' bones, and as far ahead and as far behind as each allows. Its leg is
walked with the weight at each, to see how far the knee moves and whether the
leg still reaches the ground.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_balance
import bones_bird as bird
import bones_fall as fell
import bones_few as told
import bones_hip_walk
import bones_let_out as let_out
import bones_step
import bones_sway
import numpy as np
from bones import balance, clear, fall, few, simm, sway, under, walks
from bones.few import Few
from bones.recorded import Asked, answered, each
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from bones_balance import Scales
from bones_stand import joints

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "bones"
OUT, FILM = DOCS / "v30" / "under.json", ROOT / "build" / "bones" / "v30" / "under.npz"
VERSION = "bones-v30"
IN_USE = walks.KEEPS_GOING
PACE = fell.WALKS[IN_USE.name]
JOBS = 8
AGREES, WRITTEN = 2e-3, 4

# How the bird's knee is found with each foot set by its own recording, by the middle of its two legs', by the weight, and as the Tyrannosaurus sets its own.
OWN, PAIR, WEIGHED, LENT = "own", "pair", "weighed", "lent"
WAYS = (OWN, PAIR, WEIGHED, LENT)
# At how many moments of a stride a leg is posed to be weighed, and the parts of one that weigh something, the toes last.
PHASES = 12
PARTS = ("thigh", "crus", "pes", "digits")
BODY = "Body"

# How far ahead of the hip the weight of each adult lies, in metres and in hundredths of its leg's length, by Hutchinson and others (2011), Table 7: the models with the
# weight as far ahead and as far behind as they would have it, and the heaviest and the lightest.
PUBLISHED: dict[str, Any] = {
    "source": {"what": "whole body masses and centre of mass positions of adult Tyrannosaurus", "doi": "10.1371/journal.pone.0026037", "table": "Table 7, without the juvenile and the two models that move the weight up or down", "licence": "CC BY", "read_on": "2026-12-31"},
    "models": {
        "MOR 555": {"most ahead": (0.881, 28.8), "lightest": (0.572, 18.7), "heaviest": (0.386, 12.6), "most behind": (0.056, 1.8)},
        "Carnegie": {"most ahead": (0.827, 27.2), "lightest": (0.549, 18.1), "heaviest": (0.376, 12.4), "most behind": (-0.024, -0.8)},
        "Sue": {"most ahead": (1.160, 36.3), "lightest": (0.801, 26.6), "heaviest": (0.572, 18.3), "most behind": (0.116, 5.4)},
        "Stan": {"most ahead": (0.869, 28.3), "lightest": (0.524, 17.1), "heaviest": (0.504, 16.4), "most behind": (0.154, 5.0)},
    },
    # Where they find an adult's weight likeliest to have been, in hundredths of the thigh bone's length, and the first of MOR 555's again in those.
    "likeliest": (30.0, 45.0),
    "by_thigh_bone": (0.881, 68.8),
}  # fmt: skip
# The one whose leg bones these are.
MINE = "MOR 555"
# How much lower than in use the hips are held, in metres, the least at which the leg reaches being kept.
LOWER = tuple(round(0.05 * k, 2) for k in range(13))
# The walk in use with its feet pressing farther back, a share of the toes' length from their base: where the birds' authors put the round pad by which each foot touches the ground in
# their simulation. It is their choice and was not measured.
BACK, AT_PAD = "pressed farther back", 0.41
# The strides kept for the pictures.
SHOWN = (OWN, BACK, f"{MINE} lightest", "Sue lightest")

ABOUT = {
    "what": "where a two-legged animal sets its feet by where its weight is: asked of a walking and a running tinamou, and what it leaves open for this project's Tyrannosaurus",
    "bird": "lengths in hip heights. The walk and the run are of two birds on one model of the bones. Their forces are a simulation's, made to follow plates in the walk, in which each foot touches the ground at one round pad its authors put under the toes: where a foot pressed along them was not measured, and that it is under the weight is how the simulation was made. filmed: over one stride, how far ahead of the hip the weight was and, counted by how hard each foot pressed, the base of the toes, how far ahead of the base of the toes the feet pressed, how far ahead of the weight they pressed,"
    " and as a share of the toes' length. set: how far ahead of the hip the base of the toes is halfway through the foot's time down, the middle of the two legs and each, as recorded; and as found from what each part weighs,"
    " with the legs posed by the rule and the foot pressing at half its longest toe; and as this project's Tyrannosaurus sets its own. knee: how far the knee then is from the recorded one, in thighs, the middle moment's of each leg and the mean of the two",
    "tyrannosaurus": "metres. rests: how far ahead of the hip the weight is as the leg's file rests it. thigh: how long it is from the hip to the knee. off_saved: how far the knee and the ankle of that stride are, from the hip, from the walk in use as it was saved, which begins and ends at rest: the middle and the most. likeliest: between where and where ahead of the hip the others find an adult's weight likeliest, on these bones. presses: how far ahead of the base of its toes a foot presses on this project's walk, how long the toes are and the one as a share of the other."
    " walks: one stride of the walk in use, going on for ever, with the weight so far ahead of the hip at rest and the feet pressing so far behind where they do: how much lower than in use the hips are held,"
    " the least in steps of 5 cm at which the leg reaches in every frame; through the stride, how far the weight is ahead of the hip; how far the base of the toes is while the foot is down;"
    " how far the thigh leans ahead of straight down, in degrees, and how far the knee is bent, the middle frame's; how far the knee is from where the walk in use has it, the middle frame's and the most",
}  # fmt: skip


@dataclass(frozen=True)
class Weights:
    """What a bird's parts weigh, and how its toes lie."""

    model: simm.Model
    # How far ahead of the base of its toes a foot presses, by its bones alone.
    press: float


def toes(deposit: bird.Deposit) -> float:
    """How long the longest toe is, from the joint at the base of the toes: the mean of the two feet."""
    return float(np.mean([max(np.linalg.norm(deposit.shapes[f"{side[0].upper()}_Digit_{digit}.obj"].points, axis=1).max() for digit in bird.DIGITS) for side in bird.SIDES]))


def at_phase(share: float, down: float) -> few.Moment:
    """How far through its time down or in the air a foot is, so far through a stride that begins as it comes down."""
    return few.Moment(True, share / down) if share < down else few.Moment(False, (share - down) / (1.0 - down))


def lain(weights: Weights, walk: told.Walk, rows: Array, bodies: Sequence[Array]) -> Array:
    """What one leg weighs times how far from the hip it is, along the ground's axes: the mean of its poses."""
    side = "Right" if walk.outward > 0 else "Left"
    out = []
    for row, body in zip(rows, bodies, strict=True):
        world = simm.placed(walk.model, dict(zip(walk.leg.joints, row[12:], strict=True)), walk.leg.body)
        summed = np.zeros(3)
        for part in PARTS[:-1]:
            one = weights.model.segments[f"{side}_{part}"]
            summed += one.mass * (simm.moved(np.array([one.centre], dtype=np.float64), body @ world[one.name])[0] - row[:3])
        # The toes are not in the leg that is posed, and weigh little: they are taken to be where they begin.
        summed += weights.model.segments[f"{side}_{PARTS[-1]}"].mass * (row[9:12] - row[:3])
        out.append(summed @ walk.axes)
    mean: Array = np.mean(out, axis=0)
    return mean


def ahead(weights: Weights, pair: Sequence[told.Walk], numbers: Few, jobs: int = 1) -> float:
    """How far ahead of the hip a bird's weight is through a stride of a walk by such numbers, with its legs posed by the rule."""
    asked, bodies = [], []
    for walk in pair:
        for n in range(PHASES):
            at = at_phase((n + 0.5) / PHASES, numbers.down)
            body, ground = told.told(walk, numbers, told.TOLD, 0, at, np.zeros(3))
            asked.append(Asked(walk.leg, walk.model, body, ground, leans=(told.LEAN,)))
            bodies.append(body)
    rows = np.array([one[told.LEAN] for one in each(answered, asked, jobs)])
    total = np.zeros(3)
    for n, walk in enumerate(pair):
        mine = slice(n * PHASES, (n + 1) * PHASES)
        there = np.isfinite(rows[mine]).all(axis=1)
        if there.sum() <= PHASES // 2:
            fail(f"{walk.name}: the leg reaches at too few moments to be weighed")
        total += lain(weights, walk, rows[mine][there], [body for body, held in zip(bodies[mine], there, strict=True) if held])
    trunk = weights.model.segments[BODY]
    # Both hips, so that the middle between them is what is measured from.
    hips = np.mean([walk.body[0][:3, :3].T @ (walk.joints[0, 0] - walk.body[0][:3, 3]) for walk in pair], axis=0)
    total += trunk.mass * (few.level(numbers.tilt) @ bird.BODY_AXES.T @ (np.asarray(trunk.centre) - hips))
    return float(total[sway.AHEAD] / sum(one.mass for one in weights.model.segments.values()))


def filmed(deposit: bird.Deposit, gait: str, hip: float, toe: float) -> dict[str, float]:
    """Where the weight was over one stride, and where the feet pressed, in hip heights."""
    stood, extra = bones_sway.from_bird(deposit, gait)
    forces = deposit.motions[gait][1]
    kept = bones_sway.whole(sway.changes(*(bones_sway.forces(forces, side)[0][:, 1] for side in bird.SIDES)))
    press, force, base, hips = [], [], [], []
    for n, side in enumerate(bird.SIDES):
        push, at = (sway.turned(rows[kept], extra["way"]) for rows in bones_sway.forces(forces, side))
        there = {part: np.array([sway.turned(world[f"{side.capitalize()}_{part}"][None, :3, 3], extra["way"])[0, sway.AHEAD] for world in extra["worlds"]]) for part in ("thigh", "digits")}
        press.append(at[:, sway.AHEAD])
        force.append(np.where(stood.down[:, n], np.maximum(push[:, sway.UP], 0.0), 0.0))
        base.append(there["digits"])
        hips.append(there["thigh"])
    weight, middle = stood.weight[:, sway.AHEAD], np.mean(hips, axis=0)
    pressed, by = np.array(press).T, np.array(force).T
    feet, ahead_of_base = np.array(base).T, float(((np.nan_to_num(pressed) - np.array(base).T) * by).sum() / by.sum())
    return {
        "weight": float((weight - middle).mean()) / hip,
        "feet": float(((feet - middle[:, None]) * by).sum() / by.sum()) / hip,
        "press": ahead_of_base / hip,
        "press_of_toes": ahead_of_base / toe,
        "press_ahead_of_weight": under.apart(weight[:, None], pressed, by) / hip,
    }


def knees(walkers: Sequence[told.Walk], sets: Mapping[str, Mapping[str, float]], jobs: int = 1) -> dict[str, dict[str, float]]:
    """How far off the knee is while the foot is down, for each kind of walk and each way of setting the foot: `sets` has how far ahead of the hip, in hip heights, for each leg by its name."""
    asked, of = [], []
    for one in walkers:
        at, stands, numbers = few.phases(one.down, one.stride, one.share), told.prints(one), one.numbers
        for way, by_leg in sets.items():
            for k in one.asked:
                if one.down[k]:
                    body, ground = told.told(one, replace(numbers, ahead=by_leg[one.name] * numbers.hip), told.TOLD, k, at[k], stands[k])
                    asked.append(Asked(one.leg, one.model, body, ground, leans=(told.LEAN,)))
                    of.append((one, way, k))
    rows: dict[tuple[str, str, str], list[float]] = {}
    for (one, way, k), found in zip(of, each(answered, asked, jobs), strict=True):
        rows.setdefault((one.kind, way, one.name), []).append(told.off(one, found[told.LEAN], k)[0])
    out: dict[str, dict[str, float]] = {}
    for kind in dict.fromkeys(one.kind for one in walkers):
        out[kind] = {way: float(np.mean([np.median(row) for (this, that, _), row in rows.items() if (this, that) == (kind, way)])) for way in sets}
    return out


def birds(deposit: bird.Deposit, ours: Few, jobs: int = 1) -> dict[str, Any]:
    """Both birds: where the weight was and the feet pressed, where the feet are set by the weight, and what that does to the knee."""
    walkers, toe = told.birds(deposit), toes(deposit)
    weights = Weights(deposit.read.model, 0.5 * toe)
    out: dict[str, Any] = {}
    sets: dict[str, dict[str, float]] = {way: {} for way in WAYS}
    for gait in bird.GAITS:
        pair = [one for one in walkers if one.kind == f"tinamou.{gait}"]
        # One walk for both legs: the middle of the two in what is seen of them, and the Tyrannosaurus's in the rest.
        seen = Few(*np.mean([astuple(one.numbers) for one in pair], axis=0).tolist())
        found = under.feet(told.supposed(seen, ours), partial(ahead, weights, pair, jobs=jobs), weights.press)
        each_leg = [one.numbers.shared.ahead for one in pair]
        out[gait] = {
            "filmed": filmed(deposit, gait, seen.hip, toe),
            "set": {"recorded": seen.ahead / seen.hip, "legs": each_leg, "weighed": found.few.shared.ahead, "weight": found.weight / seen.hip, "press": weights.press / seen.hip, "rounds": found.rounds, "lent": ours.shared.ahead},
        }
        for one, own in zip(pair, each_leg, strict=True):
            sets[OWN][one.name], sets[PAIR][one.name], sets[WEIGHED][one.name], sets[LENT][one.name] = own, float(np.mean(each_leg)), found.few.shared.ahead, ours.shared.ahead
    for kind, row in knees(walkers, sets, jobs).items():
        out[kind.removeprefix("tinamou.")]["knee"] = row
    return out


@dataclass(frozen=True)
class Rex:
    """The Tyrannosaurus's model and what its walk in use was made with."""

    model: simm.Model
    who: let_out.Subject
    # How far the hips are below where the file rests them, what share of a step is on one foot, and how high the weight is.
    drop: float
    alone: float
    height: float
    # The segment that begins at the base of the right foot's toes, and the shape of that foot.
    toes: str = told.TOES
    foot: str = "pes"

    @property
    def rest(self) -> dict[str, Array]:
        return simm.placed(self.model, None, self.who.stands_in)

    @property
    def rests(self) -> float:
        """How far ahead of the hip the weight is as the file rests it."""
        return under.ahead_of(self.model, self.rest, self.who.leg.bones[0], np.array([1.0, 0.0, 0.0]))

    def ready(self, at: float) -> Scales:
        """The model made ready to walk with its weight so far ahead of the hip at rest."""
        model = under.carried(self.model, self.who.pelvis, self.rest[self.who.pelvis][:3, :3], np.array([at - self.rests, 0.0, 0.0]))
        return let_out.readied(bones_balance.scales(model), let_out.leaned(model, {}, self.who.leg)[let_out.OWN])


def strode(job: tuple[Rex, float, float, Sequence[str]]) -> tuple[float | None, dict[str, Array]]:
    """One stride of the walk in use that goes on for ever, with the weight so far ahead of the hip at rest and the feet pressing so far behind where they do: how much lower than in use the hips have to be held for the leg to reach in every frame, if it ever does, and the poses."""
    rex, at, back, order = job
    w = rex.ready(at)
    if PACE.step_m is None:
        raise ValueError("a stride is of steps of some length")
    first, moves = bones_step.stride(w, PACE.step_m)
    shift, _, whole = fell.counted(PACE, rex.alone)
    asked = bones_step.moments(first, moves, [shift, whole, shift, whole], PACE.lift_m)
    pressed = fell.pressed_at(w, asked) - np.array([back, 0.0])
    for lower in LOWER:
        there = fall.round_and_round(pressed[:-1], fell.apart_s(PACE), rex.height - lower, pressed[-1] - pressed[0])
        frames, lost = bones_step.walked(w, [(which, replace(moment, at=(float(to[0]), float(to[1])))) for (which, moment), to in zip(asked[:-1], there, strict=True)], rex.drop + lower)
        if lost is None:
            kept = [{**one, "values": one["pose"].values, "feet": one["moment"].feet, "down": one["moment"].down, "weight": where} for one, where in zip(frames, weighed(w, frames), strict=True)]
            return lower, {**bones_hip_walk.posed(w, kept, order), "bend": np.array([one["pose"].values[rex.who.leg.knee] for one in frames])}
    return None, {}


def weighed(w: Scales, frames: Sequence[Mapping[str, Any]]) -> list[Array]:
    """Where the weight is in each frame."""
    return [balance.weighed(w.st.model, bones_step.placed(w, one["pose"].values, one["moment"].feet))[1] for one in frames]


def stepped(rex: Rex, order: Sequence[str], poses: Mapping[str, Array], by: Mapping[str, Array] | None) -> dict[str, float]:
    """What a stride comes to while the right foot is down, and how far its knee is from another stride's, frame by frame."""
    down = poses["down"][:, 0].astype(bool)
    hip, knee, toe = (poses["world"][:, order.index(name), :3, 3] for name in (*rex.who.leg.bones[:2], rex.toes))
    thigh = (knee - hip)[down]
    out = {
        "weight": float((poses["weight"] - hip)[:, sway.AHEAD].mean()),
        "set": float((toe - hip)[down, sway.AHEAD].mean()),
        "thigh_ahead_deg": float(np.median(np.degrees(np.arctan2(thigh[:, sway.AHEAD], -thigh[:, sway.UP])))),
        "bent_deg": float(np.median(poses["bend"][down])),
    }
    if by is not None:
        far = np.linalg.norm(knee - by["world"][:, order.index(rex.who.leg.bones[1]), :3, 3], axis=1)[down]
        out |= {"knee_m": float(np.median(far)), "knee_most_m": float(far.max())}
    return out


def presses(rex: Rex, film: Mapping[str, Any], name: str) -> dict[str, float]:
    """Where in its toes the right foot presses on this project's walk while it stands alone, and how long they are."""
    order, kept = [str(one) for one in film["segments"]], slice(*(int(k) for k in film[f"{name}.stride"]))
    world, down = film[f"{name}.world"][kept], film[f"{name}.down"][kept].astype(bool)
    alone = down[:, 0] & ~down[:, 1]
    base = world[alone][:, order.index(rex.toes), 0, 3]
    tips = np.array([simm.moved(np.asarray(film[f"shape.{rex.foot}.corners"], dtype=np.float64), one[order.index(rex.foot)])[:, 0].max() for one in world[alone]])
    ahead_of, long = float((film[f"{name}.pressed"][kept][alone][:, 0] - base).mean()), float((tips - base).mean())
    return {"press": ahead_of, "toes": long, "press_of_toes": ahead_of / long}


def rexes(rex: Rex, film: Mapping[str, Any], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """The walk in use with the weight at each place it may have been, and with the feet pressing farther back."""
    order = [str(one) for one in film["segments"]]
    models: Mapping[str, Mapping[str, tuple[float, float]]] = PUBLISHED["models"]
    # A leg's length by which the others' weights are brought to this one's size.
    metres, hundredths = models[MINE]["most ahead"]
    size = metres / hundredths
    by_bone: tuple[float, float] = PUBLISHED["by_thigh_bone"]
    press = presses(rex, film, IN_USE.name)
    places = {OWN: (rex.rests, 0.0), BACK: (rex.rests, press["press"] - AT_PAD * press["toes"])}
    places |= {f"{who} {which}": (size * share, 0.0) for who, rows in models.items() for which, (_, share) in rows.items()}
    got = dict(zip(places, each(strode, [(rex, at, back, order) for at, back in places.values()], jobs), strict=True))
    lower, own = got[OWN]
    if lower != 0.0:
        fail("the leg does not reach through the walk in use")
    # The saved stride begins halfway through a shift of the weight, and this one as it begins.
    begins = int(film[f"{IN_USE.name}.stride"][0]) - fell.counted(PACE, rex.alone)[0] // 2
    saved = film[f"{IN_USE.name}.world"][begins : begins + len(own["world"])]
    off = np.linalg.norm(joined(own["world"], order, rex) - joined(saved, order, rex), axis=2)
    femur, tibia, _ = rex.who.leg.bones
    out: dict[str, Any] = {
        "rests": rex.rests,
        "thigh": float(np.linalg.norm(rex.rest[tibia][:3, 3] - rex.rest[femur][:3, 3])),
        "leg_length": 100.0 * size,
        "likeliest": [share * by_bone[0] / by_bone[1] for share in PUBLISHED["likeliest"]],
        "presses": press,
        "off_saved_m": [float(np.median(off)), float(off.max())],
        "walks": {name: {"at": places[name][0], "back": places[name][1], "lower": down, **(stepped(rex, order, poses, None if name == OWN else own) if poses else {})} for name, (down, poses) in got.items()},
    }
    return out, {"segments": film["segments"], "step_s": np.array(fell.apart_s(PACE))} | {f"{name}.{key}": item for name in SHOWN for key, item in got[name][1].items()}


def joined(world: Array, order: Sequence[str], rex: Rex) -> Array:
    """The right leg's joints from the hip, so that two walks are compared wherever on the ground they are."""
    at = np.stack([world[:, order.index(name), :3, 3] for name in rex.who.leg.bones], axis=1)
    return np.asarray(at[:, 1:] - at[:, :1])


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--leg", type=Path, required=True, help="the archive of the published Tyrannosaurus leg")
    parser.add_argument("--poses", type=Path, default=IN_USE.poses, help="the walk in use, from tools/bones_fall.py")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--film", type=Path, default=FILM, help="where the poses the pictures show are written")
    parser.add_argument("--jobs", type=int, default=JOBS, help="how many poses or walks are asked at once")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    return parser.parse_args(argv)


def fail(message: str) -> None:
    raise SystemExit(f"bones under: {message}")


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    film = walks.held(args.poses)
    tables = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in {"stood": let_out.STOOD, "joined": let_out.JOINED, "fell": told.FELL}.items()}
    if clear.marked(film, [str(name) for name in film["walks"]]) != tables["fell"]["source"]["poses_sha256"]:
        fail("the Tyrannosaurus's poses are not the ones the saved table was made from")
    source = json.loads(let_out.FOUND.read_text(encoding="utf-8"))["sources"]["leg"]
    model = bones_hip_walk.shaped(joints(args.leg, source), float(tables["joined"]["both"]["hip_centres_apart"]["carried"]), True)
    rex = Rex(model, let_out.REX, float(tables["stood"]["own_height"]["drop_m"]), float(tables["fell"]["one_foot"]), float(tables["fell"]["height_m"]))
    walked, poses = rexes(rex, film, args.jobs)
    found = {"bird": birds(bird.opened(args.bird), told.tyrannosaurus(film), args.jobs), "tyrannosaurus": walked}
    marks = {"bird": bird.SOURCE, "leg": {key: source[key] for key in ("what", "doi", "paper", "file", "bytes", "sha256", "licence")}, "weights": PUBLISHED["source"], "walk": {"table": tables["fell"]["version"], "walk": IN_USE.name, "poses_sha256": tables["fell"]["source"]["poses_sha256"]}}
    table = {"about": ABOUT, "version": VERSION, "source": marks, "published": PUBLISHED["models"], **tidy(found, WRITTEN)}
    walk = found["bird"]["walk"]
    said = f"bones under: by its weight the walking bird's foot is set {walk['set']['weighed']:.2f} hip heights ahead of the hip, where it was {walk['set']['recorded']:.2f}, and its knee is {walk['knee'][WEIGHED]:.2f} thighs off"
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            fail(f"the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.film.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.film, **poses)
    print(said)


if __name__ == "__main__":
    main()
