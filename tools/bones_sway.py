"""Ask a living bird how it carries its weight over its feet, and hold the walk of this project's Tyrannosaurus to that.

The Tyrannosaurus is walked by two rules. One folds its legs, and Bones V19
and V20 held it to living animals. The other says that its weight is over the
feet that are down in every frame, so that it would stay up if it stopped.
That one nobody has asked a living animal about here, and it is the one that
makes the body go from side to side.

Bishop and others (2021) give what is needed for one bird that walks: how
every bone moved, what each part weighs, and the force under each foot. From
these come where the weight fell, how far it went from side to side and how
much of the way ahead it went on one foot. The same is asked of the
Tyrannosaurus's walk by the same code. And both are held to a pendulum that
falls away from the foot it stands on, which has no number to fit: see
`tools/bones/sway.py`.

    python tools/bones_sway.py --bird pcbi.1008843.s006.zip
    python tools/bones_sway.py --bird pcbi.1008843.s006.zip --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_bird as bird
import bones_step
import numpy as np
from bones import balance, clear, legs, osim, simm, sway, walks
from bones.simm import Array
from bones.table import differing, dump, named, tidy
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
VERSION = "bones-v23"
OUT = ROOT / "docs" / "bones" / "v23" / "sway.json"
SHOWN = ROOT / "build" / "bones" / "v23" / "sway.npz"
SIDES = sway.SIDES
# The Tyrannosaurus's walk this study was made on.
REX = walks.LET_OUT
# What the bird is weighed in, and the parts its feet are drawn from.
LEG_PARTS = {"thigh": ("Femur",), "crus": ("TBT_fibula",), "pes": ("TMT",), "digits": tuple(f"Digit_{digit}" for digit in bird.DIGITS)}
TRUNK = ("Pelvis", "Head_neck", "Trunk_wings")
# The Tyrannosaurus's feet, right and left: the segment each foot's bones hang on and the piece of ground it stands in.
FEET = (("pes", "ground"), ("pes_L", "ground2"))
# How many steps a second the tail's own swing says a Tyrannosaurus took: the likeliest, and the least and the most, from van Bijlert, van Soest and Schulp (2021).
PACES = {"slowest": 0.41, "likeliest": 0.66, "quickest": 0.84}
PACED = "https://doi.org/10.1098/rsos.201441"
# How little force a foot may carry and still be down, as shares of the bird's weight: the one used, and two others to see what hangs on it.
CARRIES = (bird.CARRIES, 0.02, 0.15)
AGREES, WRITTEN = 1e-4, 6

# A part drawn: its corners and its faces, told where its body is, and where that body is at each moment.
Part = tuple[Array, NDArray[np.int64], Array]

ABOUT = {
    "units": "metres, seconds, metres a second, and shares between nothing and one",
    "walks": "the tinamou's walk and its run, one whole stride of each, and the Tyrannosaurus's walk with its hip let out, all 319 frames",
    "between_m": "how far apart the two feet's lines are. The bird's line is where the force under a foot is, to the side, on the average over the time it is down and by how much force there is. The Tyrannosaurus's is the line of its piece of ground",
    "sway_m": "how far the mass centre goes from side to side, sway_heights is that in heights of the mass centre, and share is that as a share of between_m: one is all the way from over one foot to over the other. There is no share where the lines are nearer together than a twentieth of the height, as they are in the run",
    "steps_s": "how long the shortest and the longest step take, from one change of feet to the next: the moments when the force passes from more on one foot to more on the other",
    "beat": "how long a step takes on the average, times the square root of gravity over the height of the mass centre. pendulum: the share a weight on a pendulum covers at that beat, 1 - 1 / cosh(beat / 2), with nothing fitted. pendulum_of_each: the same for the shortest and the longest step",
    "one_foot": "of the moments with one foot alone down, the share of the time and the share of the way ahead the mass centre goes",
    "inside": "at what share of those moments the mass centre is over the outline of that foot's toe bones, and how far inside that outline it is at its farthest out, in the middle and at its farthest in. Less than nought is outside",
    "least_margin_m": "the least of Hof's margin to the side on one foot: how far inside the foot's line the mass centre is once moved on by its speed over the square root of gravity over its height",
    "hangs_on": "the walking bird's share again with the feet's lines taken at the joint at the base of the toes, with the way ahead told by where the two feet went and not by where the weight did, and with a foot counted as down from less and from more force",
    "agree": "how far the walking bird sways, and how alike its path is, from the bones and masses and from the sideways forces alone. The authors moved the motion a little to agree with the forces, so this is a check of the reading and not of the bird",
    "paces": "what the pendulum says of the Tyrannosaurus at its own height and with its feet's lines where they are, at the pace the walk is filmed at and at three from the literature",
    "not_measured": "a second walking bird, a bird that is not small, the flesh under the toes, and anything of how a Tyrannosaurus swayed",
}


def whole(changes: Sequence[int]) -> slice:
    """The one whole stride of a record: from the first change of feet to the third."""
    if len(changes) != 3:
        raise SystemExit(f"bones sway: the feet change {len(changes)} times in the record, and one whole stride has three")
    return slice(changes[0], changes[2] + 1)


def forces(told: osim.Motion, side: str) -> tuple[Array, Array]:
    """The force under a foot and where it is, at each moment."""
    own = side[0].upper()
    return tuple(np.stack([told.column(f"{own}_ground_force_{kind}{axis}") for axis in "xyz"], axis=1) for kind in "vp")  # type: ignore[return-value]


def from_bird(deposit: bird.Deposit, gait: str, carries: float = bird.CARRIES, joints: bool = False, by_feet: bool = False) -> tuple[sway.Walked, dict[str, Any]]:
    """One stride of the bird as `sway` reads it, and what the picture tool and the checks need."""
    model = deposit.read.model
    motion, told = deposit.motions[gait]
    if np.abs(motion.times - told.times).max() > 1e-5:
        raise SystemExit(f"bones sway: the {gait}'s motion and its forces are not told at the same moments")
    weight = sway.GRAVITY * sum(one.mass for one in model.segments.values())
    pressed = {side: forces(told, side) for side in SIDES}
    down = np.stack([pressed[side][0][:, 1] > carries * weight for side in SIDES], axis=1)
    changes = sway.changes(*(pressed[side][0][:, 1] for side in SIDES))
    kept = whole(changes)
    free = legs.wide(model)
    worlds = [simm.placed(free, {name: float(motion.column(name)[k]) for name in motion.names}, "ground") for k in range(len(motion.times))[kept]]
    masses = {name for name, one in model.segments.items() if one.mass}
    centre = np.array([balance.weighed(model, {name: world[name] for name in masses})[1] for world in worlds])
    # The way ahead is the way the weight went in the stride, or the way the two feet did.
    way = centre[-1] - centre[0]
    if by_feet:
        way = np.sum([worlds[-1][f"{side.capitalize()}_digits"][:3, 3] - worlds[0][f"{side.capitalize()}_digits"][:3, 3] for side in SIDES], axis=0)
    down = down[kept]
    lines, under = [], []
    for n, side in enumerate(SIDES):
        word, own = side.capitalize(), side[0].upper()
        force, at = (sway.turned(rows[kept], way) for rows in pressed[side])
        toes = np.vstack([deposit.shapes[f"{own}_Digit_{digit}.obj"].points for digit in bird.DIGITS])
        under.append(np.array([sway.turned(simm.moved(toes, world[f"{word}_digits"]), way)[:, [sway.AHEAD, sway.RIGHT]] for world in worlds]))
        base = np.array([sway.turned(world[f"{word}_digits"][None, :3, 3], way)[0] for world in worlds])
        held = np.where(down[:, n], force[:, 1], 0.0)
        lines.append(float(np.average(base[:, sway.RIGHT] if joints else at[:, sway.RIGHT], weights=held)))
    times = motion.times[kept]
    stood = sway.Walked(times, sway.turned(centre, way), down, (lines[0], lines[1]), (under[0], under[1]), tuple(float(step) for step in np.diff(motion.times[changes])))
    return stood, {"worlds": worlds, "way": way, "push": sway.turned(np.sum([force for force, _ in pressed.values()], axis=0)[kept], way)}


def pushed(stood: sway.Walked, push: Array, mass: float) -> dict[str, float]:
    """How far the weight goes to the side by the sideways forces alone, and how like the filmed path that is."""

    def level(row: Array) -> Array:
        return np.asarray(row - np.polyval(np.polyfit(stood.times, row, 1), stood.times))

    step = float(np.diff(stood.times).mean())
    speed = np.cumsum(push[:, sway.RIGHT] / mass) * step
    there, filmed = level(np.cumsum(speed) * step), level(stood.weight[:, sway.RIGHT])
    return {"from_forces_m": float(np.ptp(there)), "from_bones_m": float(np.ptp(filmed)), "alike": float(np.corrcoef(there, filmed)[0, 1])}


def from_rex(walk: walks.Walk) -> sway.Walked:
    """The Tyrannosaurus's walk as `sway` reads it."""
    film, shapes = walks.held(walk.poses), walks.held(walk.shapes)
    why = walks.unlike(film, shapes)
    if why:
        raise SystemExit(f"bones sway: {why}")
    # A whole step and the shift of the weight that follows it, as Bones V5 timed them.
    return trod(film, shapes, walk.name, 1.0 / bones_step.FPS, bones_step.WHOLE + bones_step.SHIFT)


def trod(film: Mapping[str, Any], shapes: Mapping[str, Any], name: str, apart_s: float, step_s: float, kept: slice = slice(None), feet: Sequence[tuple[str, str]] = FEET) -> sway.Walked:
    """A walk of the Tyrannosaurus's legs as `sway` reads it, from its poses and its bones' shapes: its frames so long apart and its steps so long, or a stretch of it."""
    order = [str(part) for part in film["segments"]]
    worlds, down = np.asarray(film[f"{name}.world"], dtype=np.float64)[kept], np.asarray(film[f"{name}.down"], dtype=bool)[kept]
    under, lines = [], []
    for foot, ground in feet:
        bones = np.asarray(shapes[f"shape.{foot}.corners"], dtype=np.float64)
        under.append(np.array([simm.moved(bones, world[order.index(foot)])[:, [sway.AHEAD, sway.RIGHT]] for world in worlds]))
        lines.append(float(np.median(worlds[:, order.index(ground), sway.RIGHT, 3])))
    return sway.Walked(np.arange(len(worlds), dtype=np.float64) * apart_s, np.asarray(film[f"{name}.weight"], dtype=np.float64)[kept], down, (lines[0], lines[1]), (under[0], under[1]), (step_s,))


def paced(rex: Mapping[str, Any]) -> dict[str, Any]:
    """What a pendulum of the Tyrannosaurus's height does at each pace."""
    rates = {"filmed": 1.0 / rex["step_s"], **PACES}
    out = {}
    for name, rate in rates.items():
        share = sway.pendulum(rex["height_m"], 1.0 / rate)
        out[name] = {"steps_a_second": rate, "beat": sway.beat(rex["height_m"], 1.0 / rate), "share": share, "sway_m": share * rex["between_m"]}
    return out


def study(deposit: bird.Deposit, walk: walks.Walk) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the table holds, and what the picture tool draws from."""
    strides = {gait: from_bird(deposit, gait) for gait in bird.GAITS}
    rex = from_rex(walk)
    table = {gait: sway.summed(stood) for gait, (stood, _) in strides.items()}
    table["rex"] = sway.summed(rex)
    model = deposit.read.model
    mass = sum(one.mass for one in model.segments.values())
    stood, extra = strides["walk"]
    hangs = {"lines_at_the_joint": sway.summed(from_bird(deposit, "walk", joints=True)[0])["share"], "ahead_by_the_feet": sway.summed(from_bird(deposit, "walk", by_feet=True)[0])["share"]}
    hangs |= {f"down_from_{share}": sway.summed(from_bird(deposit, "walk", carries=share)[0])["share"] for share in CARRIES[1:]}
    found = {"walks": table, "hangs_on": hangs, "agree": pushed(stood, extra["push"], mass), "paces": paced(table["rex"])}
    return found, seen({"bird": (stood, birds(deposit, extra)), "rex": (rex, rexes(walk))})


def birds(deposit: bird.Deposit, extra: Mapping[str, Any]) -> dict[str, Part]:
    """The walking bird's parts: the corners and faces of each, told where its body is, and where that body is at each moment, with the way ahead first and the right last."""
    turn = np.eye(4)
    turn[:3, :3] = sway.turned(np.eye(3), extra["way"]).T
    parts: dict[str, tuple[str, tuple[str, ...]]] = {name: ("Body", (name,)) for name in TRUNK}
    for side in SIDES:
        own = side[0].upper()
        parts |= {f"{own}_{part}": (f"{side.capitalize()}_{part}", tuple(f"{own}_{file}" for file in files)) for part, files in LEG_PARTS.items()}
    out = {}
    for name, (segment, files) in parts.items():
        meshes = [deposit.shapes[f"{file}.obj"] for file in files]
        starts = np.cumsum([0, *(len(mesh.points) for mesh in meshes)])
        faces = [(face[0] + start, face[n] + start, face[n + 1] + start) for mesh, start in zip(meshes, starts[:-1], strict=True) for face in mesh.faces for n in range(1, len(face) - 1)]
        out[name] = (np.vstack([mesh.points for mesh in meshes]), np.array(faces, dtype=np.int64), np.array([turn @ world[segment] for world in extra["worlds"]]))
    return out


def rexes(walk: walks.Walk) -> dict[str, Part]:
    """The Tyrannosaurus's, in the same form."""
    return legged(walks.held(walk.poses), walks.held(walk.shapes), walk.name)


def legged(film: Mapping[str, Any], shapes: Mapping[str, Any], name: str) -> dict[str, Part]:
    """The parts of a walk of the Tyrannosaurus's legs, from its poses and its bones' shapes."""
    order, worlds = [str(part) for part in film["segments"]], film[f"{name}.world"]
    pelvis = str(film["pelvis"][0]) if "pelvis" in film else "pelvis"
    names = {str(name): str(name) for name in shapes["parts"]} | {str(name): pelvis for name in shapes["hips"]}
    return {part: (shapes[f"shape.{part}.corners"], shapes[f"shape.{part}.faces"], worlds[:, order.index(segment)]) for part, segment in names.items()}


def seen(animals: Mapping[str, tuple[sway.Walked, Mapping[str, Part]]]) -> dict[str, Any]:
    """What the picture tool draws of each animal: its parts, its weight, its feet's lines and its footprints."""
    out: dict[str, Any] = {}
    for who, (stood, parts) in animals.items():
        out[f"{who}.parts"], out[f"{who}.world"] = np.array(list(parts)), np.stack([world for _, _, world in parts.values()], axis=1)
        for name, (points, faces, _) in parts.items():
            out[f"{who}.shape.{name}.points"], out[f"{who}.shape.{name}.faces"] = points, faces
        out |= {f"{who}.times": stood.times, f"{who}.weight": stood.weight, f"{who}.down": stood.down, f"{who}.lines": np.array(stood.lines)}
        falls = sway.footfalls(stood)
        out[f"{who}.falls"] = np.array([fall[:3] for fall in falls])
        out |= {f"{who}.print.{k}": outline for k, (*_, outline) in enumerate(falls)}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bird", type=Path, required=True, help="the tinamou article's S1 Model File")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--shown", type=Path, default=SHOWN, help="where the arrays for the picture tool are written")
    parser.add_argument("--verify", action="store_true", help="write nothing, and fail unless the saved table is what is found")
    args = parser.parse_args(argv)
    found, shown = study(bird.opened(args.bird), REX)
    film = walks.held(REX.poses)
    source = {"bird": bird.SOURCE, "rex": {"study": REX.study, "name": REX.name, "sha256_of_matrices": clear.marked(film, [str(name) for name in film["walks"]])}, "paces": PACED}
    table = {"about": ABOUT, "version": VERSION, "source": source, **tidy(found, WRITTEN)}
    walk, rex = found["walks"]["walk"], found["walks"]["rex"]
    said = (
        f"bones sway: the walking bird's weight goes {walk['share']:.2f} of the way from foot to foot, where a pendulum goes {walk['pendulum']:.2f}, and the Tyrannosaurus's {rex['share']:.2f}, where a pendulum goes {rex['pendulum']:.2f}."
        f" On one foot the bird makes {walk['one_foot']['way']:.2f} of its way and the Tyrannosaurus {rex['one_foot']['way']:.2f}"
    )
    if args.verify:
        gap = differing(json.loads(args.out.read_text(encoding="utf-8")), json.loads(dump(table)), within=AGREES)
        if gap:
            raise SystemExit(f"bones sway: the saved table is not what was found: {gap}")
        print(f"{said} · agrees with {named(args.out, ROOT)}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump(table) + "\n", encoding="utf-8")
    args.shown.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.shown, **shown)
    print(said)


if __name__ == "__main__":
    main()
