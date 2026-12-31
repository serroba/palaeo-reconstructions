"""Draw a scanned chicken as its authors published it, put back as it lay, and in one skin: a scene, two pictures and, with --film, the pieces going back.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_mend_view.py -- --publish docs/bones/v42 --film

It reads what `tools/bones_mend.py` wrote, and nothing is worked out here.
Every piece of skin and of bone is a thing of its own. In the film each goes
from where it was published to where it lay, turning about the middle of the
face it was cut by, with all that was cut from it. The way between is drawn
and not measured. The scene is saved, opened again, and every corner is held
against the arrays.

The second picture is how many corners of each piece fall on its neighbour's
where it was put, and at the best other place near by.

`--self-test` stages made-up boxes, spoils the saved scene and the chart and
looks whether it is noticed, with no scan. The film needs ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_tailor_view as cut
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_view import BONE, INK, SOFT
from mathutils import Matrix, Quaternion

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v42" / "mend.json"
OUT = ROOT / "build" / "bones" / "v42"
MEND = OUT / "mend.npz"
BLUE, ORANGE, GREY = paint("#257de0"), paint("#e8662a"), paint("#8a8578")
# Pieces that were one take turns in colour, so that the cuts can be seen.
SHADES = {"Torso": paint("#b9b2a4")} | dict.fromkeys(("Neck4", "Neck2", "Skull", "Tail", "RHumerus", "RHand", "RTibiotarsus", "RHDIIb", "RHDIIIb", "RHDIVb"), BLUE)
WHOLE, CLEAR = paint("#b9a68c"), (*paint("#b9a68c")[:3], 0.3)
# From the scan's axes, across to the right, up and tailwards, to Blender's: the animal's right side is towards the camera and its head is on the right.
OVER = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# The film in moments: how long it stands as published, goes back, stands as it lay, and turns round in one skin.
STANDS, GOES, LIES, TURNS = 30, 102, 30, 168
RATE, TIMES = 24, 2
LEFT, ABOVE = -5.5, 8.0
FILM, SHEETS = (1080, 1512), (1440, 2230)
FILM_BOX, BOX = (-5.7, 5.7, -0.45, 15.5), (-5.7, 5.7, -0.4, 17.25)
FILM_SIZE, SIZE = 0.0166, 0.0118
FILM_ROWS = {"skin": 10.45, "bone": 4.3}
# How high the middle of each row of animals is, and the first of the two lines over it. The legs that were set straight hang lower.
ROWS = {"published": 13.4, "laid": 7.7, "whole": 2.65}
OVERS = {"published": 15.4, "laid": 10.12, "whole": 5.07}
# Each still picture's animal is seen from its right and from ahead: how far across the page it is, and how far round it is turned.
SEEN = {"side": (-2.75, 0.0), "ahead": (3.0, 68.0)}
ROUND = 18.0
EXACT = 3e-4
LAST = STANDS + GOES + LIES + TURNS - 1
MOMENTS = (0, STANDS + 20, STANDS + 61, STANDS + GOES, STANDS + GOES + LIES, LAST - 40)
SAID = ("As published: cut into 21 pieces and set straight", "Each piece goes back to its place in the scan", "As it lay in the scanner", "One closed skin, its left limbs in a mirror")
CREDIT = "Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · changed: turned back, joined, mirrored"
OWN = "The scan has no bones for one stretch of the neck · the way between the two poses is drawn, not measured · colours chosen · not reviewed by a specialist"
# What people call each cut, in the order of the chart.
NAMED = {
    "Neck4 on Torso": "neck on trunk", "Neck3 on Neck4": "neck, third piece", "Neck2 on Neck3": "neck, second piece", "Neck1 on Neck2": "neck, first piece", "Skull on Neck1": "head on neck",
    "Tail on Torso": "tail on trunk", "RHumerus on Torso": "upper arm on trunk", "RForearm on RHumerus": "forearm on upper arm", "RHand on RForearm": "hand on forearm",
    "RFemur on Torso": "thigh on trunk", "RTibiotarsus on RFemur": "shank on thigh", "RTarsometatarsus on RTibiotarsus": "foot on shank",
    "RHDIb on RTarsometatarsus": "hind toe on foot", "RHDIIa on RTarsometatarsus": "inner toe on foot", "RHDIIIa on RTarsometatarsus": "middle toe on foot", "RHDIVa on RTarsometatarsus": "outer toe on foot",
    "RHDIIb on RHDIIa": "inner toe, end", "RHDIIIb on RHDIIIa": "middle toe, second piece", "RHDIIIc on RHDIIIb": "middle toe, end", "RHDIVb on RHDIVa": "outer toe, end",
}  # fmt: skip


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--mend", type=Path, default=MEND, help="the pieces and where they lay, as tools/bones_mend.py wrote them")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.


def gone_back(moment: int) -> float:
    """How far the pieces have gone back at a moment of the film: slowly at both ends."""
    along = min(1.0, max(0.0, (moment - STANDS) / GOES))
    return along * along * (3.0 - 2.0 * along)


def part_of(moment: int) -> int:
    """Which of the film's four parts a moment is in."""
    return sum(moment >= end for end in (STANDS, STANDS + GOES, STANDS + GOES + LIES))


def on_the_way(held: Mapping[str, Any], share: float) -> dict[str, Any]:
    """Where every piece is when all have gone so far back: each turns about the middle of its own cut, on the piece it was cut from."""
    names, onto = [str(one) for one in held["pieces"]], [str(one) for one in held["onto"]]
    at, pivot = dict(zip(names, held["at"], strict=True)), dict(zip(names, held["pivot"], strict=True))
    out: dict[str, Any] = {}

    def place(name: str) -> Any:
        if name in out:
            return out[name]
        base = onto[names.index(name)]
        if not base:
            out[name] = np.eye(4)
            return out[name]
        own = np.linalg.inv(at[base]) @ at[name]
        turn = np.eye(4)
        turn[:3, :3] = np.array(Quaternion().slerp(Matrix(own[:3, :3].tolist()).to_quaternion(), share).to_matrix())
        middle = pivot[name]
        turn[:3, 3] = middle + share * (own[:3, :3] @ middle + own[:3, 3] - middle) - turn[:3, :3] @ middle
        out[name] = place(base) @ turn
        return out[name]

    # At the end each is where it lay, and not nearly there.
    return dict(at) if share == 1.0 else {name: place(name) for name in names}


def page(held: Mapping[str, Any], round_: float, size: float, across: float, up: float) -> Any:
    """From the scan to the page, about the middle of the one skin, turned so far round."""
    middle = (held["points"].min(axis=0) + held["points"].max(axis=0)) / 2.0
    out, back = np.eye(4), np.eye(4)
    out[:3, :3] = size * coat.seen_from(round_, ABOVE) @ OVER
    out[:3, 3] = [across, 0.0, up]
    back[:3, 3] = -middle
    return out @ back


@dataclass(frozen=True)
class Thing:
    """One thing in the scene: its surface, colour and group, where it is at each moment, and in which parts of the film it is drawn. Nothing of a still picture moves."""

    points: Any
    faces: Any
    colour: Any
    group: str
    at: Callable[[int], Any]
    parts: tuple[int, ...] | None = None
    smooth: bool = False


def bones_by_piece(held: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The bones that were moved with each piece of skin."""
    names = [str(one) for one in held["pieces"]]
    out: dict[str, tuple[list[Any], list[Any]]] = {}
    for file in sorted({name.split(".")[1] for name in held if name.startswith("bone.")}):
        points, faces, piece = (held[f"bone.{file}.{part}"] for part in ("points", "faces", "piece"))
        for number in np.unique(piece):
            good = piece == number
            some = out.setdefault(names[number], ([], []))
            some[1].append((np.cumsum(good) - 1)[faces[good[faces[:, 0]]]] + sum(len(one) for one in some[0]))
            some[0].append(points[good])
    return {name: (np.concatenate(points), np.concatenate(faces)) for name, (points, faces) in out.items()}


def sides_of(held: Mapping[str, Any], piece: str) -> list[tuple[str, Any]]:
    """The mirrors that a piece is also seen in: none for the body's middle."""
    if not piece.startswith("R"):
        return []
    return [("left", held["fore"] if piece in ("RHumerus", "RForearm", "RHand") else held["hind"])]


def round_at(moment: int) -> float:
    """How far round the animal is turned: it goes once round in the last part."""
    return ROUND + 360.0 * max(0, moment - (LAST + 1 - TURNS)) / TURNS


def things(held: Mapping[str, Any]) -> dict[str, Thing]:
    """All there is in the scene."""
    out: dict[str, Thing] = {}
    ways: dict[int, dict[str, Any]] = {}
    skins = {str(name): (held[f"skin.{name}.points"], held[f"skin.{name}.faces"]) for name in held["pieces"]}
    bones, laid = bones_by_piece(held), on_the_way(held, 1.0)

    def way(moment: int) -> dict[str, Any]:
        if moment not in ways:
            ways[moment] = on_the_way(held, gone_back(moment))
        return ways[moment]

    def film(kind: str, moment: int) -> Any:
        return page(held, round_at(moment), FILM_SIZE, 0.0, FILM_ROWS[kind])

    def still(at: Any) -> Callable[[int], Any]:
        return lambda _: at

    for kind, some in (("skin", skins), ("bone", bones)):
        for name, (points, faces) in some.items():
            colour = BONE if kind == "bone" else SHADES.get(name, ORANGE)
            parts = (0, 1, 2) if kind == "skin" else (0, 1, 2, 3)
            out[f"{kind}.{name}"] = Thing(points, faces, colour, "Film", lambda moment, kind=kind, name=name: film(kind, moment) @ way(moment)[name], parts)
            for side, mirror in sides_of(held, name) if kind == "bone" else []:
                out[f"{kind}.{name}.{side}"] = Thing(points, faces, colour, "Film", lambda moment, name=name, mirror=mirror: film("bone", moment) @ mirror @ laid[name], (3,))
            for seen, (across, turn) in SEEN.items():
                for row, where in (("published", np.eye(4)), ("laid", laid[name])):
                    if kind == "skin":
                        out[f"{row}.{seen}.{name}"] = Thing(points, faces, colour, "Stills", still(page(held, turn, SIZE, across, ROWS[row]) @ where))
                if kind == "bone":
                    for side, mirror in [("own", np.eye(4)), *sides_of(held, name)]:
                        out[f"whole.{seen}.{name}.{side}"] = Thing(points, faces, colour, "Stills", still(page(held, turn, SIZE, across, ROWS["whole"]) @ mirror @ laid[name]))
    whole = held["points"], held["faces"]
    out["whole"] = Thing(*whole, WHOLE, "Film", lambda moment: film("skin", moment), (3,), True)
    out["clear"] = Thing(*whole, CLEAR, "Film", lambda moment: film("bone", moment), (3,), True)
    for seen, (across, turn) in SEEN.items():
        out[f"whole.{seen}"] = Thing(*whole, CLEAR, "Stills", still(page(held, turn, SIZE, across, ROWS["whole"])), None, True)
    return out


def shown(thing: Any, parts: tuple[int, ...]) -> None:
    """Draw a thing in some parts of the film only."""
    for frame in range(LAST + 2):
        if frame in (0, 1) or part_of(frame - 1) != part_of(frame - 2):
            thing.hide_render = part_of(max(0, frame - 1)) not in parts
            thing.keyframe_insert("hide_render", frame=frame)


def stage(every: Mapping[str, Thing], last: int = LAST) -> None:
    """Every piece, keyed at every moment it moves in. Moment n of the film is frame n + 1."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, groups = bpy.context.scene, {name: view.group(name) for name in dict.fromkeys(one.group for one in every.values())}
    meshes: dict[int, Any] = {}
    for name, one in every.items():
        if id(one.points) not in meshes:
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(one.points.tolist(), [], one.faces.tolist())
            mesh.polygons.foreach_set("use_smooth", [one.smooth] * len(one.faces))
            meshes[id(one.points)] = mesh
        thing = bpy.data.objects.new(name, meshes[id(one.points)])
        thing.color = one.colour
        groups[one.group].objects.link(thing)
        thing.rotation_mode = "QUATERNION"
        before = None
        for moment in range(last + 1) if one.parts else (0,):
            place, turn, size = Matrix(one.at(moment).tolist()).decompose()
            if before is not None and before.dot(turn) < 0.0:
                turn.negate()
            before = turn.copy()
            thing.location, thing.rotation_quaternion, thing.scale = place, turn, size
            if one.parts:
                thing.keyframe_insert("location", frame=moment + 1)
                thing.keyframe_insert("rotation_quaternion", frame=moment + 1)
        if one.parts:
            thing.keyframe_insert("scale", frame=1)
            shown(thing, one.parts)
    scene.frame_start, scene.frame_end = 1, last + 1
    bpy.context.view_layer.update()


def held_up(every: Mapping[str, Thing], moments: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count = [], 0
    for moment in moments:
        bpy.context.scene.frame_set(moment + 1)
        for name, one in every.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            # What does not move is looked at once.
            if one.parts is None and moment != moments[0]:
                continue
            thing, at = bpy.data.objects[name], one.at(moment)
            here = cut.told(name)
            if here.shape != one.points.shape or len(thing.data.polygons) != len(one.faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            count += len(here)
            if np.abs(here - (one.points @ at[:3, :3].T + at[:3, 3])).max() > EXACT:
                faults.append(f"{name}: not in its place at {moment}")
            if one.parts is not None and thing.hide_render == (part_of(moment) in one.parts):
                faults.append(f"{name}: drawn when it should not be, or not when it should, at {moment}")
            if max(abs(float(a) - float(b)) for a, b in zip(thing.color, one.colour, strict=True)) > 1e-4:
                faults.append(f"{name}: not in its colour")
    return faults, count


def saved(every: Mapping[str, Thing], path: Path, moments: tuple[int, ...] = MOMENTS, last: int = LAST) -> int:
    """Stage it, save it, open it again with scripts off and hold it against the arrays."""
    stage(every, last)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    faults, count = held_up(every, moments)
    if faults:
        raise SystemExit(f"bones mend view: {faults[0]}")
    return count


def as_told(table: Mapping[str, Any], held: Mapping[str, Any]) -> None:
    """Refuse pieces that are not the ones the table drawn beside them was written with."""
    for name, at in zip(held["pieces"], held["at"], strict=True):
        if abs(math.degrees(math.acos(min(1.0, max(-1.0, (float(np.trace(at[:3, :3])) - 1.0) / 2.0)))) - table["turned"][str(name)]) > 0.1:
            raise SystemExit(f"bones mend view: {name} is not turned as the table says")
    if len(held["faces"]) != table["skin"]["faces"]:
        raise SystemExit("bones mend view: the one skin is not the one the table was written with")


# The pages.


def footed(into: Any) -> None:
    view.words(CREDIT, LEFT, 0.05, 0.135, into, SOFT)
    view.words(OWN, LEFT, -0.2, 0.135, into, SOFT)


def ml(value: float) -> str:
    return f"{value:.0f} ml"


def lettered(table: Mapping[str, Any], into: Any) -> None:
    """The words of the first picture."""
    view.words("Putting a scanned chicken back as it lay", LEFT, 16.55, 0.5, into)
    view.words("Its authors cut it at the joints and set it straight, to weigh each part. The scan's own grid tells how it was before.", LEFT, 16.18, 0.2, into, SOFT)
    for row, said, more in (
        ("published", "As published", "21 pieces of skin, each joint straight. The right limbs only."),
        ("laid", "As it lay in the scanner", "Each piece is back on the one it was cut from, where the corners along the cut fall on each other."),
        ("whole", "One closed skin, with its bones inside", f"{ml(table['skin']['whole'])}. The left limbs are the right ones in a mirror."),
    ):
        view.words(said, LEFT, OVERS[row], 0.27, into)
        view.words(more, LEFT, OVERS[row] - 0.3, 0.185, into, SOFT)
    footed(into)


def lettered_film(table: Mapping[str, Any], into: Any) -> None:
    """The words of the film. One line goes with each part of it."""
    view.words("Putting a scanned chicken back as it lay", LEFT, 14.75, 0.5, into)
    for part, said in enumerate(SAID):
        view.words(said, LEFT, 14.3, 0.27, into)
        words = bpy.context.scene.collection.children[into.name].objects[-1]
        words.name = f"said.{part}"
        shown(words, (part,))
    view.words("Skin", LEFT, 13.65, 0.21, into, SOFT)
    view.words("Bones", LEFT, 7.35, 0.21, into, SOFT)
    footed(into)


def filmed(path: Path, drawn: tuple[Any, ...]) -> Path:
    scene = bpy.context.scene
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *FILM_BOX, *FILM)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM
    view.only(*drawn)
    for frame in range(1, LAST + 2):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-stream_loop", str(TIMES - 1), "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", "-frames:v", str(TIMES * (LAST + 1)), str(path)],
        check=True,
    )  # fmt: skip
    return path


# The second picture: for each cut, how many corners fall on each other where the piece was put and at the best other place, by the skin and by the bones.
ROW, DOT = 0.42, 0.075
PANELS = {"skin": (0.0, 5.2, 450), "bones": (6.1, 3.0, 200)}
LINE = paint("#b9c0ca")
# What stands in the place of the marks where the bones have nothing to say.
SILENT = {"none": "no bones on one side", "apart": "the bones do not touch"}


def counts(table: Mapping[str, Any]) -> dict[str, dict[str, list[int]]]:
    """By each kind of surface and each cut, how many corners fall on each other, [where it was put, at the best other place]."""
    skins = {name: one["matched"] for name, one in table["cuts"].items()} | {f"{name} on RTarsometatarsus": one["matched"] for name, one in table["toes"].items() if name != "all"}
    return {"skin": skins, "bones": {name: one["matched"] for name, one in table["bones"].items() if one["matched"][0]}}


def marks(table: Mapping[str, Any]) -> dict[str, tuple[float, float, Any]]:
    """Every mark of the chart: how far across and how high its middle is, and its colour."""
    out = {}
    for kind, some in counts(table).items():
        left, wide, most = PANELS[kind]
        for n, name in enumerate(NAMED):
            if name in some:
                for what, value, colour in (("other", some[name][1], GREY), ("put", some[name][0], BLUE if kind == "skin" else ORANGE)):
                    out[f"{kind}.{what}.{name}"] = (left + wide * value / most, ROW * (len(NAMED) - n - 0.5), colour)
    return out


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The second picture."""
    left, top = -3.0, ROW * len(NAMED)
    view.words("At one place near each cut the two pieces' corners fall on each other", left, top + 1.95, 0.33, into)
    view.words("How many corners match where each piece was put, and at the best other place within reach", left, top + 1.62, 0.18, into, QUIET)
    for kind, said in (("skin", "Skin, along the cut (used to place it)"), ("bones", "Bones (only asked)")):
        x, wide, most = PANELS[kind]
        view.words(said, x, top + 1.02, 0.2, into)
        for at, colour, what in ((0.0, BLUE if kind == "skin" else ORANGE, "Where it was put"), (1.75, GREY, "Best other")):
            view.ball(f"Key.{kind}.{at}", (x + at + 0.08, 0.0, top + 0.72), DOT, colour, into)
            view.words(what, x + at + 0.25, top + 0.66, 0.155, into)
        for value in range(0, most + 1, 100):
            here = x + wide * value / most
            view.bar("Rule", here - 0.007, here + 0.007, 0.0, top + 0.1, 6.0, coat.GRID, into)
            view.words(str(value), here, -0.24, 0.155, into, QUIET, "CENTER")
        for n, name in enumerate(NAMED):
            z = ROW * (len(NAMED) - n - 0.5)
            if name in counts(table)[kind]:
                a, b = (marks(table)[f"{kind}.{what}.{name}"][0] for what in ("other", "put"))
                view.bar(f"line.{kind}.{name}", min(a, b), max(a, b), z - 0.018, z + 0.018, 4.0, LINE, into)
            elif kind == "bones":
                view.words(SILENT["apart" if name in table["bones"] else "none"], x + 0.12, z - 0.05, 0.13, into, QUIET)
    for n, called in enumerate(NAMED.values()):
        view.words(called, -0.2, ROW * (len(NAMED) - n - 0.5) - 0.055, 0.18, into, INK, "RIGHT")
    for name, (x, z, colour) in marks(table).items():
        view.ball(name, (x, 0.0 if ".put." in name else 1.0, z), DOT, colour, into)
    view.words("The skin alone was used to place the pieces. Where another place matches more of the bones' corners,", left, -0.62, 0.15, into, QUIET)
    view.words("it also puts more corners of the one bone inside the other.", left, -0.87, 0.15, into, QUIET)
    view.words("Skin and bones: Macaulay and others 2023, doi:10.1038/s41467-023-37317-y, CC BY 4.0 · not reviewed by a specialist", left, -1.14, 0.115, into, QUIET)
    return (left - 0.2, 9.5, -1.35, top + 2.45)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """What of the open chart is not as its table."""
    faults = []
    for name, (x, z, colour) in marks(table).items():
        thing = bpy.data.objects.get(name)
        if thing is None:
            faults.append(f"no {name}")
            continue
        at = np.array([tuple(thing.matrix_world @ one.co) for one in thing.data.vertices])[:, [0, 2]]
        if np.abs((at.min(axis=0) + at.max(axis=0)) / 2.0 - [x, z]).max() > 2e-3:
            faults.append(f"{name}: not at its place")
        if max(abs(float(a) - float(b)) for a, b in zip(thing.color, colour, strict=True)) > 1e-4:
            faults.append(f"{name}: not in its colour")
        first, wide, _ = PANELS[name.split(".")[0]]
        if not first <= x <= first + wide:
            faults.append(f"{name}: off the chart")
    wanted = {name for some in counts(table).values() for name in some}
    # What is written under the chart is true of the table.
    faults += [f"{name}: the other place does not push the bones together" for name, one in table["bones"].items() if 0 < one["matched"][0] < one["matched"][1] and not one["sunk"][0] < one["sunk"][1]]
    return faults + [f"{name}: not on the chart" for name in sorted(wanted - set(NAMED))]


def fresh(table: Mapping[str, Any]) -> tuple[Any, tuple[float, float, float, float]]:
    """The chart by itself in an empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    group = view.group("Chart")
    box = charted(table, group)
    bpy.context.view_layer.update()
    return group, box


# The self-test.


def made() -> tuple[dict[str, Any], dict[str, Any]]:
    """A made-up animal, a trunk of one box with a thigh and a shank that were set straight, and a table to go with it."""

    def box(low: tuple[float, float, float], high: tuple[float, float, float]) -> Any:
        return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])

    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    pieces = {"Torso": box((-30, -20, -60), (0, 20, 60)), "RFemur": box((0, -60, -10), (15, 10, 10)), "RTibiotarsus": box((2, -110, -8), (12, -60, 8))}
    knee, hip = np.eye(4), np.eye(4)
    a, b = math.radians(40.0), math.radians(25.0)
    knee[:3, :3] = [[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]]
    knee[:3, 3] = [0.0, -14.0, 40.0]
    hip[:3, :3] = [[math.cos(b), -math.sin(b), 0.0], [math.sin(b), math.cos(b), 0.0], [0.0, 0.0, 1.0]]
    hip[:3, 3] = [1.0, 2.0, 0.5]
    held: dict[str, Any] = {
        "points": box((-60, -100, -60), (30, 25, 80)), "faces": np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]), "fore": np.diag([-1.0, 1.0, 1.0, 1.0]), "hind": np.diag([-1.0, 1.0, 1.0, 1.0]),
        "pieces": np.array(list(pieces)), "onto": np.array(["", "Torso", "RFemur"]), "at": np.array([np.eye(4), hip, hip @ knee]), "pivot": np.array([[0.0, 0.0, 0.0], [0.0, -5.0, 0.0], [7.0, -60.0, 0.0]]),
    }  # fmt: skip
    held["hind"][0, 3] = -30.0
    for number, (name, points) in enumerate(pieces.items()):
        held |= {f"skin.{name}.points": points, f"skin.{name}.faces": faces, f"bone.{name}.points": points.mean(axis=0) + 0.4 * (points - points.mean(axis=0)), f"bone.{name}.faces": faces, f"bone.{name}.piece": np.full(8, number)}
    some = {name: {"matched": [120 + 10 * n, 40 + 3 * n]} for n, name in enumerate(NAMED)}
    toes = {name.split(" ")[0]: one for name, one in some.items() if name.endswith("on RTarsometatarsus")}
    table = {
        "cuts": {name: one for name, one in some.items() if name.split(" ")[0] not in toes}, "toes": {**toes, "all": {"off": 0.5}}, "bones": {name: {"matched": [0 if n == 7 else 40 - n, 20 + n], "sunk": [5, 9]} for n, name in enumerate(NAMED) if n % 3},
        "turned": {"Torso": 0.0, "RFemur": 25.0, "RTibiotarsus": math.degrees(math.acos((float(np.trace((hip @ knee)[:3, :3])) - 1.0) / 2.0))}, "skin": {"faces": 6, "whole": 900.0},
    }  # fmt: skip
    return held, table


def tested() -> dict[str, int]:
    """Spoil the saved scene and the chart one thing at a time, and fail if any of it is not noticed."""
    held, table = made()
    noticed = 0

    def nudged(name: str) -> None:
        bpy.data.objects[name].data.vertices[3].co.x += 1.0

    def later(name: str, path: str) -> None:
        """Move the last key of one thing's movement."""
        action = bpy.data.objects[name].animation_data.action
        curves = [one for layer in action.layers for strip in layer.strips for bag in strip.channelbags for one in bag.fcurves if one.data_path == path]
        for point in curves[0].keyframe_points:
            point.co.y = point.co.y + 0.05 if path != "hide_render" else 1.0 - point.co.y

    def removed(name: str) -> None:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    def slid(name: str) -> None:
        bpy.data.objects[name].location.x += 0.05

    def painted(name: str) -> None:
        bpy.data.objects[name].color = (0.1, 0.9, 0.1, 1.0)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        every = things(held)
        count = saved(every, path)
        still = ("published.side.RFemur", "laid.ahead.RTibiotarsus", "whole.side", "whole.ahead.RFemur.left")
        spoils: list[Callable[[], None]] = [
            *(lambda name=name: nudged(name) for name in ("skin.Torso", "bone.RFemur", "whole")), *(lambda name=name: later(name, "location") for name in ("skin.RFemur", "bone.RTibiotarsus.left", "clear")),
            *(lambda name=name: later(name, "rotation_quaternion") for name in ("skin.RTibiotarsus", "bone.RTibiotarsus", "whole")), *(lambda name=name: later(name, "hide_render") for name in ("skin.Torso", "bone.RFemur.left", "whole")),
            *(lambda name=name: slid(name) for name in still), *(lambda name=name: painted(name) for name in ("skin.RFemur", *still)), *(lambda name=name: removed(name) for name in ("bone.Torso", "clear", *still)),
        ]  # fmt: skip
        for spoil in spoils:
            bpy.ops.wm.open_mainfile(filepath=str(path))
            spoil()
            if not held_up(every, MOMENTS)[0]:
                raise SystemExit(f"bones mend view self-test: spoil {spoils.index(spoil)} of the scene was not noticed")
            noticed += 1
    # The pieces begin as published and end as they lay, and half way a shank is still on its thigh: its pivot is half way along.
    first, half, last = (on_the_way(held, share) for share in (0.0, 0.5, 1.0))
    if max(np.abs(first[name] - np.eye(4)).max() for name in first) > 1e-6 or max(np.abs(last[str(name)] - at).max() for name, at in zip(held["pieces"], held["at"], strict=True)) > 0.0:
        raise SystemExit("bones mend view self-test: the pieces do not go from as published to as they lay")
    pivot, own = held["pivot"][2], np.linalg.inv(held["at"][1]) @ held["at"][2]
    wanted = half["RFemur"] @ [*(0.5 * (pivot + own[:3, :3] @ pivot + own[:3, 3])), 1.0]
    if np.abs(half["RTibiotarsus"] @ [*pivot, 1.0] - wanted).max() > 1e-6 or not 0.0 < np.abs(half["RFemur"] - first["RFemur"]).max() < np.abs(last["RFemur"] - first["RFemur"]).max():
        raise SystemExit("bones mend view self-test: a piece does not turn about its own cut")
    if [part_of(moment) for moment in (0, STANDS, STANDS + GOES, STANDS + GOES + LIES, LAST)] != [0, 1, 2, 3, 3] or gone_back(STANDS) != 0.0 or gone_back(STANDS + GOES) != 1.0 or gone_back(STANDS + GOES // 2) != 0.5 or round_at(STANDS + GOES + LIES) != ROUND:
        raise SystemExit("bones mend view self-test: the film's parts do not follow each other")
    # What is ahead of the animal is on the right of the page, what is over it is up, and what is on its right is towards the camera.
    if np.abs(np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]) @ OVER.T - [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).max() > 0.0 or np.linalg.det(OVER) < 0.0:
        raise SystemExit("bones mend view self-test: the animal does not stand the right way round")
    fresh(table)
    if misdrawn(table):
        raise SystemExit(f"bones mend view self-test: a good chart was refused: {misdrawn(table)[0]}")
    for name in ("skin.put.Tail on Torso", "skin.other.RHDIIa on RTarsometatarsus", "bones.put.Neck3 on Neck4"):
        for change in (slid, painted, removed):
            fresh(table)
            change(name)
            bpy.context.view_layer.update()
            if not misdrawn(table):
                raise SystemExit(f"bones mend view self-test: {change.__name__} {name} was not noticed")
            noticed += 1
    for spoil_, said in ((lambda one: one["cuts"]["Tail on Torso"].update(matched=[500, 2]), "off the chart"), (lambda one: one["cuts"].update({"Tail on Skull": {"matched": [5, 2]}}), "not on the chart"), (lambda one: one["bones"]["RHDIVb on RHDIVa"].update(sunk=[9, 5]), "push the bones together")):
        far = json.loads(json.dumps(table))
        spoil_(far)
        fresh(far)
        if not any(said in one for one in misdrawn(far)):
            raise SystemExit(f"bones mend view self-test: a mark {said} was not noticed")
        noticed += 1
    for other in ({"turned": {**table["turned"], "RFemur": 25.3}}, {"skin": {"faces": 7, "whole": 900.0}}):
        try:
            as_told({**table, **other}, held)
        except SystemExit:
            noticed += 1
        else:
            raise SystemExit("bones mend view self-test: another animal's table was taken")
    as_told(table, held)
    return {"corners_held": count, "noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    views = args.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    with np.load(args.mend, allow_pickle=False) as opened:
        held = {name: opened[name] for name in opened.files}
    as_told(table, held)
    said: dict[str, Any] = {"corners_held": saved(things(held), args.out / "mend.blend"), "pictures": []}
    film, stills = (bpy.data.collections[name] for name in ("Film", "Stills"))
    letters, moving = view.group("Words"), view.group("Film words")
    lettered(table, letters)
    lettered_film(table, moving)
    bpy.context.scene.frame_set(1)
    view.only(stills, letters)
    view.draw(views / "mend.png", view.side_camera("First", *BOX, *SHEETS), *SHEETS, args.publish / "mend.webp" if args.publish else None)
    said["pictures"].append(str(views / "mend.png"))
    if args.film:
        said["film"] = str(filmed(args.out / "mended.mp4", (film, moving)))
    group, box = fresh(table)
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones mend view: {faults[0]}")
    step.flat(group, box, views / "match.png", args.publish / "match.webp" if args.publish else None)
    said["pictures"].append(str(views / "match.png"))
    print(json.dumps(said))


if __name__ == "__main__":
    main()
