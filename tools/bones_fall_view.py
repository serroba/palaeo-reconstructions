"""Draw the Tyrannosaurus's walk in use and the walk that keeps going over each foot, one above the other: two pictures and, with --film, both walks.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_fall_view.py -- --publish docs/bones/v24 --film

It reads what `tools/bones_fall.py` wrote and works nothing out. Both walks are
drawn by the balance study's own page: seen from the right, and under that from
above, a metre as long in one as in the other. Every bone and mark is keyed,
and the saved scene is opened again and held against the arrays.

The film has two parts. First the walks go in step, frame for frame, so that
the feet can be compared; the new one is then slower than it goes. After that
each goes at its own pace. `--walk strides` draws the walk with longer steps in
the new one's place. The second picture is the living bird the rule was tried
on. `--self-test` stages two made-up walks and spoils the saved scene.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_sway_view as page
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET, flat
from bones_view import SOFT

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v24" / "fall.json"
SHOWN = ROOT / "build" / "bones" / "v24" / "shown.npz"
OUT = ROOT / "build" / "bones" / "v24"
STANDS, FALLS = "stands", "falls"
LIKELIEST, STRIDES = "likeliest", "strides"
RATE = page.RATE
# How long the second part of the film goes on after the new walk has stopped, and how long it stands before it, in seconds.
REST = 1.0
# How much of the page's width the longer of the walks may take from above.
ACROSS = 9.0
CREDITS = page.CREDITS
BLUE, ORANGE, TEAL = (page.PLACES[who].colour for who in ("bird", STANDS, FALLS))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--shown", type=Path, default=SHOWN, help="what tools/bones_fall.py wrote for this tool")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--walk", choices=(LIKELIEST, STRIDES), default=LIKELIEST, help="which of the new walks to draw")
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--part", type=int, help="used by --film: draw one share of the film's frames from the saved scene")
    parser.add_argument("--self-test", action="store_true", help="stage two made-up walks and spoil the saved scene, with nothing built")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones fall view: {message}")


def in_step(old: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Which moment of each walk to show so that both change feet together, for as long as the walk in use lasts."""
    if np.ptp(old["stride"]) != np.ptp(new["stride"]):
        fail("a step is not as many frames in both walks")
    k = np.arange(len(old["times"]))
    return k, np.clip(k + int(new["stride"][0]) - int(old["stride"][0]), 0, len(new["times"]) - 1)


def own_pace(old: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Which moment of each walk to show so that a second of film is a second of both, until the new one has stopped."""
    late = max(float(new["times"][int(new["still"])]) - REST, 0.0)
    stops = float(new["times"][len(new["times"]) - 1 - int(new["still"])]) - late
    film = np.arange(round((stops + REST) * RATE) + 1) / RATE
    return tuple(np.clip(np.searchsorted(one["times"], film + since - 1e-9), 0, len(one["times"]) - 1) for one, since in ((old, 0.0), (new, late)))  # type: ignore[return-value]


def paired(shown: Mapping[str, Any], walk: str) -> tuple[dict[str, Any], int]:
    """The two walks under the page's names with the moment each frame shows, and how many frames the first part of the film has."""
    held: dict[str, Any] = {}
    for who, name in ((STANDS, STANDS), (FALLS, walk)):
        held |= {f"{who}.{key.split('.', 1)[1]}": item for key, item in shown.items() if key.split(".", 1)[0] == name}
    old, new = ({key: held[f"{who}.{key}"] for key in ("times", "stride", "still")} for who in (STANDS, FALLS))
    parts = [in_step(old, new), own_pace(old, new)]
    for who, rows in zip((STANDS, FALLS), zip(*parts, strict=True), strict=True):
        held[f"{who}.order"] = np.concatenate(rows)
    long = max(float(held[f"{who}.print.{n}"][:, 0].max() - held[f"{who}.print.0"][:, 0].min()) for who in (STANDS, FALLS) for n in range(len(held[f"{who}.falls"])))
    apart = float(held[f"{STANDS}.lines"][0] - held[f"{STANDS}.lines"][1])
    held["above"] = min(page.APART / apart, ACROSS / long)
    return held, len(parts[0][0])


def as_told(held: Mapping[str, Any], table: Mapping[str, Any], walk: str) -> str | None:
    """What of the arrays is not what the table beside them says, or None."""
    for who, name in ((STANDS, STANDS), (FALLS, walk)):
        kept = slice(*(int(k) for k in held[f"{who}.stride"]))
        weight, told = held[f"{who}.weight"][kept], table["walks"][name]
        rate = 1.0 / (float(held[f"{who}.times"][1] - held[f"{who}.times"][0]) * (kept.stop - kept.start - 1) / 2)
        if abs(float(np.ptp(weight[:, 2])) - told["stride"]["sway_m"]) > 1e-5 or abs(rate - told["steps_a_second"]) > 1e-4:
            return f"the walk {name} is not the one the table was written with"
    return None


def slower(held: Mapping[str, Any]) -> float:
    """How many times slower than it goes the new walk is in the first part."""
    return 1.0 / RATE / float(held[f"{FALLS}.times"][1] - held[f"{FALLS}.times"][0])


def captions(held: Mapping[str, Any]) -> tuple[str, str]:
    return f"In step: the new walk is shown {slower(held):.1f} times slower than it goes.", "Each at its own pace."


def lettered(table: Mapping[str, Any], held: Mapping[str, Any], walk: str, first: int, into: Any) -> None:
    """The words that stay through the film, and the line that says which part it is."""
    old, new = table["walks"][STANDS], table["walks"][walk]
    view.words("The walk in use stops over each foot.", 0.4, 15.55, 0.44, into)
    view.words("The new one keeps going.", 0.4, 15.0, 0.44, into)
    for who, told, title, z in ((STANDS, old, "The walk in use", 14.45), (FALLS, new, "The new walk" if walk == LIKELIEST else "The new walk, with longer steps", 7.6)):
        view.words(f"{title} · steps of {told['step_m']:.2f} m, {told['steps_a_second']:.2f} a second", 0.4, z, 0.235, into, QUIET)
        view.words("From above: its feet and the path of its weight", 0.4, page.PLACES[who].ground - 0.33, 0.2, into, QUIET)
        way = told["stride"]["one_foot"]["way"]
        view.words(f"It makes {'none' if way < 0.005 else page.percent(way)} of its way ahead on one foot, and sways {100 * told['stride']['sway_m']:.0f} cm.", 0.4, page.PLACES[who].above - 1.02, 0.24, into, page.PLACES[who].colour)
    for n, said in enumerate(captions(held)):
        line = view.words(said, 0.4, 1.4, 0.26, into)
        line.name = f"part.{n}"
        for k in range(page.frames(held)):
            line.hide_render = (k >= first) != bool(n)
            line.keyframe_insert("hide_render", frame=k + 1)
    view.words("Ball: the middle of all its weight. Gold: a foot that is down. Pelvis and legs only.", 0.4, 1.0, 0.21, into)
    view.words(CREDITS[1], 0.4, 0.55, 0.155, into, QUIET)
    view.words("Pace: van Bijlert, van Soest and Schulp 2021, doi:10.1098/rsos.201441 · a rule's walk, not a recorded one", 0.4, 0.31, 0.155, into, QUIET)


def said_at(first: int, every: Sequence[int]) -> Iterator[str]:
    """Where the line that says which part of the film it is, is not the right one."""
    for k in every:
        bpy.context.scene.frame_set(k + 1)
        if [page.found(f"part.{n}").hide_render for n in (0, 1)] != [k >= first, k < first]:
            yield f"the wrong part of the film is told in frame {k + 1}"


def shown_at(held: Mapping[str, Any], first: int) -> int:
    """The frame that is printed: of those in step with both on one foot, the one in which the two weights are farthest apart ahead."""
    best, most = 0, -1.0
    old, new = held[f"{STANDS}.weight"], held[f"{FALLS}.weight"]
    for k in range(first):
        at = {who: page.moment(held, who, k) for who in (STANDS, FALLS)}
        if any(held[f"{who}.down"][one].sum() != 1 for who, one in at.items()):
            continue
        # Each against its own start, since steps may be of two lengths.
        apart = abs(float((new[at[FALLS], 0] - new[0, 0]) / np.ptp(new[:, 0]) - (old[at[STANDS], 0] - old[0, 0]) / np.ptp(old[:, 0])))
        if apart > most + 1e-9:
            best, most = k, apart
    return best


# The bird's picture.


LONG, WIDE_LINE = 10.0, 0.07
PATHS = (("was", BLUE, "where the bird's weight was", WIDE_LINE), (STANDS, ORANGE, "the rule in use", WIDE_LINE), (FALLS, TEAL, "the new rule", WIDE_LINE))


def birds(shown: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The bird's paths and footprints on the picture: ahead across it, left up it, all to one scale."""
    was = shown["bird.was"]
    prints = {key: item for key, item in shown.items() if key.startswith("bird.print.")}
    across = [float(edge) for item in (was, *prints.values()) for edge in (item[:, 0].min(), item[:, 0].max())]
    size = LONG / (max(across) - min(across))
    middle = float(np.mean([item[:, 1].mean() for item in prints.values()]))
    return {key: np.stack([(item[:, 0] - min(across)) * size, np.zeros(len(item)), -(item[:, 1] - middle) * size], axis=1) for key, item in {**{f"bird.{name}": shown[f"bird.{name}"] for name, *_ in PATHS}, **prints}.items()}


def charted(table: Mapping[str, Any], shown: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture: a living bird's weight from above, where it was and where each rule says it was."""
    drawn, told = birds(shown), table["bird"]
    top = max(float(item[:, 2].max()) for item in drawn.values())
    low = min(float(item[:, 2].min()) for item in drawn.values())
    for key, item in drawn.items():
        if key.startswith("bird.print."):
            thing = bpy.data.objects.new(key, page.mesh_of(key, item + [0.0, 5.0, 0.0], [range(len(item))]))
            thing.color = SOFT
            into.objects.link(thing)
    for n, (name, colour, _, wide) in enumerate(PATHS):
        thing = bpy.data.objects.new(f"path.{name}", page.mesh_of(f"path.{name}", *page.ribbon(drawn[f"bird.{name}"], wide)))
        thing.color, thing.location = colour, (0.0, 3.0 - n, 0.0)
        into.objects.link(thing)
    view.words("Asked where a living bird's weight was, the new rule is ten times nearer", 0.0, top + 1.75, 0.34, into)
    view.words("A walking tinamou's one stride from above, left to right. Each rule was given only when and where its feet", 0.0, top + 1.38, 0.2, into, QUIET)
    view.words("pressed, how high its weight was and how long the stride is.", 0.0, top + 1.1, 0.2, into, QUIET)
    for n, (name, colour, said, _) in enumerate(PATHS):
        z = low - 0.55 - 0.36 * n
        view.bar(f"key.{name}", 0.0, 0.5, z + 0.03, z + 0.03 + WIDE_LINE, 1.0, colour, into)
        more = "" if name == "was" else f": {1000 * told[name]['off_m'][0]:.1f} mm away at the median, {1000 * told[name]['off_m'][1]:.0f} at the most"
        view.words(f"{said[0].upper()}{said[1:]}{more}", 0.65, z, 0.21, into)
    view.words(f"For comparison, a straight line down the middle at an even pace is {1000 * told['straight']['off_m'][0]:.1f} mm away at the median.", 0.0, low - 1.7, 0.18, into, QUIET)
    view.words("Grey: the bones of its toes where a foot was down. One bird, one stride, and the rule was picked after the bird had been looked at.", 0.0, low - 1.98, 0.16, into, QUIET)
    view.words(CREDITS[0], 0.0, low - 2.23, 0.125, into, QUIET)
    return (-0.3, LONG + 0.3, low - 2.43, top + 2.2)


def drawn_as_held(shown: Mapping[str, Any]) -> Iterator[str]:
    """What of the bird's picture is not where the arrays have it."""
    drawn = birds(shown)
    for name, colour, _, wide in PATHS:
        thing, corners = page.found(f"path.{name}"), page.ribbon(drawn[f"bird.{name}"], wide)[0]
        if page.unlike(thing.color, colour) or page.unlike(page.found(f"key.{name}").color, colour):
            yield f"path.{name}: not in its colour"
        if len(thing.data.vertices) != len(corners) or any(page.far(thing.matrix_world @ one.co, two) for one, two in zip(thing.data.vertices, corners, strict=True)):
            yield f"path.{name}: not where it was drawn"
    for key, item in drawn.items():
        if key.startswith("bird.print."):
            thing = page.found(key)
            if len(thing.data.vertices) != len(item) or any(page.far(thing.matrix_world @ one.co, two) for one, two in zip(thing.data.vertices, item, strict=True)):
                yield f"{key}: not where it was drawn"


# The self-test's made-up walks.


def made() -> dict[str, Any]:
    """Two walks of a few boxes, the new one with two moments of standing at each end, and a bird's paths."""
    boxes, out = page.made(), {}
    for name, still, apart_s in ((STANDS, 0, 1.0 / RATE), (LIKELIEST, 2, 0.5 / RATE)):
        ends = [0] * still + list(range(9)) + [8] * still
        for key, item in boxes.items():
            who, what = key.split(".", 1)
            if who == "rex":
                out[f"{name}.{what}"] = item[ends] if what in ("world", "weight", "down") else item + [[0, still, still]] if what == "falls" else item
        out[f"{name}.times"], out[f"{name}.still"], out[f"{name}.stride"] = np.arange(len(ends)) * apart_s, np.array(still), np.array([2 + still, 7 + still])
    # The weights are not at the same place on one foot, so that there is a frame in which they are farthest apart, and farther still in the one with both feet down.
    out[f"{LIKELIEST}.weight"] = out[f"{LIKELIEST}.weight"] + (np.sin(np.linspace(0.0, 6.0, 13)) + 5.0 * (np.arange(13) == 6))[:, None] * [0.2, 0.0, 0.0]
    out |= {f"bird.{name}": np.stack([np.linspace(0.0, 0.3, 12), 0.02 * np.sin(np.linspace(0, 6, 12) + n)], axis=1) for n, name in enumerate(("was", STANDS, FALLS))}
    out |= {f"bird.print.{n}": np.array([[0.0, -0.01], [0.04, -0.01], [0.05, 0.0], [0.0, 0.01]]) + [0.1 * n, 0.03 * (-1) ** n] for n in range(3)}
    return out


def told_of(shown: Mapping[str, Any]) -> dict[str, Any]:
    """A table that the made-up walks agree with."""
    walks = {}
    for name in (STANDS, LIKELIEST):
        kept, apart_s = slice(*shown[f"{name}.stride"]), float(shown[f"{name}.times"][1])
        walks[name] = {"step_m": 1.0, "steps_a_second": 1.0 / (apart_s * 2), "stride": {"sway_m": float(np.ptp(shown[f"{name}.weight"][kept][:, 2])), "one_foot": {"way": 0.0 if name == STANDS else 0.7}}}
    return {"walks": walks, "bird": {name: {"off_m": [0.01, 0.02]} for name in (STANDS, FALLS, "straight")}}


def self_test() -> None:
    """Stage the made-up walks and the bird's picture, see them held up, and see each spoiled scene noticed."""
    shown = made()
    table = told_of(shown)
    held, first = paired(shown, LIKELIEST)

    def keyed(name: str, path: str, value: Any) -> Callable[[], None]:
        def spoil() -> None:
            thing = page.found(name)
            bpy.context.scene.frame_set(3)
            setattr(thing, path, value(getattr(thing, path)) if callable(value) else value)
            thing.keyframe_insert(path, frame=3)

        return spoil

    def painted(name: str, colour: Any) -> Callable[[], None]:
        return lambda: setattr(page.found(name), "color", colour)

    def bent(name: str) -> Callable[[], None]:
        def spoil() -> None:
            page.found(name).data.vertices[1].co[2] += 0.02

        return spoil

    spoiled: dict[str, tuple[Callable[[], None] | None, str | None]] = {
        "as staged": (None, None),
        "a bone of the new walk moved at one frame": (keyed("falls.femur", "location", lambda at: [at[0] + 0.01, at[1], at[2]]), "falls.femur: not where the walk has it in frame 3"),
        "the old walk's weight off at one frame": (keyed("stands.weight", "location", lambda at: [at[0], at[1], at[2] + 0.01]), "stands.weight: not where the weight is in frame 3"),
        "a footprint lit too long": (keyed("falls.print.1", "color", page.LIT), "falls.print.1: not lit as the foot is down in frame 3"),
        "the new walk in the old one's colour": (painted("falls.path", ORANGE), "falls: its weight is not in its colour"),
        "the wrong part told": (keyed("part.1", "hide_render", False), "the wrong part of the film is told in frame 3"),
        "the bird's path bent": (bent("path.was"), "path.was: not where it was drawn"),
        "a rule's path bent": (bent("path.falls"), "path.falls: not where it was drawn"),
        "a rule in the other's colour": (painted("path.falls", ORANGE), "path.falls: not in its colour"),
        "a key in another's colour": (painted("key.stands", BLUE), "path.stands: not in its colour"),
        "the bird's footprint moved": (bent("bird.print.1"), "bird.print.1: not where it was drawn"),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "made.blend")
        page.stage(held)
        lettered(table, held, LIKELIEST, first, view.group("Words"))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        chart = str(Path(folder) / "chart.blend")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view.studio()
        charted(table, shown, view.group("Chart"))
        bpy.ops.wm.save_as_mainfile(filepath=chart)
        for said, (spoil, wanted) in spoiled.items():
            bird = wanted is not None and wanted.startswith(("path.", "bird."))
            faults = []
            for scene in (chart,) if bird else (path,) if wanted else (path, chart):
                bpy.ops.wm.open_mainfile(filepath=scene, use_scripts=False)
                if spoil is not None:
                    spoil()
                    bpy.context.view_layer.update()
                every = range(page.frames(held))
                faults += list(drawn_as_held(shown)) if scene == chart else [*page.held_up(held, every), *said_at(first, every)]
            if wanted is None and faults:
                fail(f"self-test: the scene {said} is not held up: {faults[0]}")
            if wanted is not None and not any(wanted in fault for fault in faults):
                fail(f"self-test: {said}, and it was not noticed: {faults[:2]}")
    order = {who: held[f"{who}.order"].tolist() for who in (STANDS, FALLS)}
    best = shown_at(held, first)
    drawn = birds(shown)
    # How far apart the two weights are ahead, by hand, and the frames in step with both walks on one foot. The farthest of all is not one of those.
    ways = [held[f"{who}.weight"][order[who][:first], 0] - held[f"{who}.weight"][0, 0] for who in (STANDS, FALLS)]
    far = np.abs(ways[1] / np.ptp(held[f"{FALLS}.weight"][:, 0]) - ways[0] / np.ptp(held[f"{STANDS}.weight"][:, 0]))
    alone = np.all([held[f"{who}.down"][order[who][:first]].sum(axis=1) == 1 for who in (STANDS, FALLS)], axis=0)
    # The same walks with the new one's steps three times as long, which no longer fit the page at the footprints' own scale.
    strides = paired({key: item * [3.0, 1.0] if key.startswith(f"{LIKELIEST}.print.") else item for key, item in shown.items()}, LIKELIEST)[0]
    ends = [strides[f"{FALLS}.print.{n}"][:, 0] for n in range(len(strides[f"{FALLS}.falls"]))]
    scales = [page.sheets(strides, who)["above"][0, 0] for who in (STANDS, FALLS)]
    whys = {
        "the walks do not change feet together": order[STANDS][:first] != list(range(9)) or order[FALLS][:first] != list(range(2, 11)),
        "a second of film is not a second of both walks": order[FALLS][first : first + 5] != [0, 2, 4, 6, 8] or order[STANDS][first : first + 5] != [0, 1, 2, 3, 4],
        "the film does not go on until the new walk has stopped": order[FALLS][-1] != 12 or len(order[FALLS]) - first != round((10 * 0.5 / RATE + REST) * RATE) + 1,
        "the new walk is not as slow as it is told": abs(slower(held) - 2.0) > 1e-9,
        "a frame does not show the moment it is to": any(page.moment(held, who, k) != one for who in (STANDS, FALLS) for k, one in enumerate(order[who])),
        "the frame printed is not the one with the weights farthest apart and both on one foot": not alone[best] or far[best] < far[alone].max() - 1e-9,
        "the made-up walks do not try that": bool(alone[int(far.argmax())]) or best == 0,
        "the longer walk is wider than the page from above": abs(scales[1] * (max(one.max() for one in ends) - ends[0].min()) - ACROSS) > 1e-6 or abs(scales[0] - scales[1]) > 1e-12,
        "a metre is not as long in one walk from above as in the other": abs(page.sheets(held, STANDS)["above"][0, 0] - page.sheets(held, FALLS)["above"][0, 0]) > 1e-12,
        "the bird's left is not up": not drawn["bird.print.1"][:, 2].mean() > drawn["bird.print.0"][:, 2].mean(),
        "the bird does not go from left to right": not drawn["bird.was"][0, 0] < drawn["bird.was"][-1, 0],
        "the table of these walks is refused": as_told(held, table, LIKELIEST) is not None,
    }
    for name in (STANDS, LIKELIEST):
        for what, value in (("steps_a_second", 9.0), ("stride", {"sway_m": 9.0})):
            other = {"walks": {**table["walks"], name: {**table["walks"][name], what: value}}}
            whys[f"another walk's table is taken: {name}, {what}"] = as_told(held, other, LIKELIEST) is None
    for name in (one for one, wrong in whys.items() if wrong):
        fail(f"self-test: {name}")
    print(json.dumps({"self_test": "passed", "spoiled_and_noticed": len(spoiled) - 1, "blender": bpy.app.version_string}))


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    # Each walk's scene, frames and film are kept apart from the other's. A share of a film is asked for with that folder itself.
    out = args.out / args.walk if args.part is None else args.out
    path = out / "fall.blend"
    if args.part is not None:
        bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
        page.drawn(out, args.part)
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    with np.load(args.shown, allow_pickle=False) as opened:
        shown = {name: opened[name] for name in opened.files}
    held, first = paired(shown, args.walk)
    why = as_told(held, table, args.walk)
    if why:
        fail(why)
    out.mkdir(parents=True, exist_ok=True)
    page.stage(held)
    lettered(table, held, args.walk, first, view.group("Words"))
    page.camera()
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    every = range(page.frames(held))
    faults = [*page.held_up(held, every), *said_at(first, every)]
    if faults:
        fail(f"{len(faults)} faults in the saved scene, the first: {faults[0]}")
    views = out / "views"
    views.mkdir(parents=True, exist_ok=True)
    best = shown_at(held, first)
    bpy.context.scene.frame_set(best + 1)
    view.only(*(bpy.data.collections[name] for name in ("Walk", "Words")))
    name = "walk" if args.walk == LIKELIEST else args.walk
    view.draw(views / f"{name}.png", bpy.data.objects["Page"], *page.SIZE, args.publish / f"{name}.webp" if args.publish else None)
    pictures = [str(views / f"{name}.png")]
    if args.walk == LIKELIEST:
        chart = view.group("Chart")
        box = charted(table, shown, chart)
        bpy.context.view_layer.update()
        faults = list(drawn_as_held(shown))
        if faults:
            fail(f"the bird's picture: {faults[0]}")
        flat(chart, box, views / "bird.png", args.publish / "bird.webp" if args.publish else None)
        pictures.append(str(views / "bird.png"))
    said = {"scene": str(path), "frame": best + 1, "frames": len(every), "in_step": first, "pictures": pictures}
    if args.film:
        said["film"] = str(page.filmed(out, len(every), __file__, "fall.mp4"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
