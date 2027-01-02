"""Draw the Velociraptor with its wider neck and curved tail root beside Bones V50, at the same angles.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/bones_velociraptor_neck_view.py -- --publish docs/bones/v52 --film

It needs the joined skins of both versions and the table `tools/bones_velociraptor_neck.py`
wrote. The first picture shows both animals from three sides. The second shows the
neck and the root of the tail of each, close to. The third shows how deep the tail
is at its root and beyond it, beside a fossil that kept its skin. The film shows
both turning round together. The scene is saved as a `.blend`, opened again and held
against the arrays before anything is drawn from it. `--self-test` does the same to
made-up boxes, and then spoils the scene and the chart to see that it is noticed.

All lengths are in millimetres.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_coat_view as coat
import bones_recorded_view as step
import bones_velociraptor_view as draft
import bones_view as view
import bpy
import numpy as np
from bones_recorded_view import QUIET
from bones_stand_view import paint
from bones_sway_view import mesh_of, ribbon
from bones_tailor_view import told
from bones_velociraptor_view import CREDIT, EXACT, TONE, UPRIGHT
from bones_view import INK, SOFT
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v52" / "velociraptor.json"
BUILD = ROOT / "build" / "bones"
VERSIONS = {"v50": "Bones V50", "v52": "Bones V52"}
OWN = "A draft. It has no feathers, which the animal had · the pose is chosen · the head is only its outline · not reviewed by a specialist"

# The film: both turn once, in so many moments, so many of them a second.
LAST, RATE = 240, 24
BOX, FILM = (-5.0, 5.0, 0.0, 10.4), (1080, 1124)
# How far from above they are seen, how large a millimetre is, how far ahead of the hip they turn about, and how high each stands on the page.
ABOVE, WIDE, HUB = 8.0, 0.0054, -125.0
ROWS = {"v50": 5.45, "v52": 1.15}
MOMENTS = (1, 30, 90, 200, LAST)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--build", type=Path, default=BUILD, help="the folder with the skins of v50 and v52")
    parser.add_argument("--publish", type=Path, help="also write the three pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--self-test", action="store_true", help="stage made-up boxes, spoil the saved scene and the chart, with no scan")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


# The scene.

Skins = Mapping[str, tuple[Any, Any]]


def grounded(points: Any) -> Any:
    """A skin with its soles on the ground. It is moved no other way, so that the hips of both versions are at one place."""
    return points - [0.0, points[:, 1].min(), 0.0]


def turned(moment: float) -> float:
    """How many degrees round both animals are."""
    return 360.0 * (moment - 1) / (LAST - 1)


def place(version: str, moment: float) -> Any:
    """The map a version is held by. It is the same for both but for how high on the page it stands."""
    out = np.eye(4)
    out[:3, :3] = WIDE * coat.seen_from(turned(moment), ABOVE) @ UPRIGHT
    out[:3, 3] = np.array([0.0, 0.0, ROWS[version]]) - out[:3, :3] @ [HUB, 0.0, 0.0]
    return out


def stage(both: Skins) -> None:
    """Both skins, held by their maps at every moment."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    view.studio()
    scene, into = bpy.context.scene, view.group("Animals")
    for name, (points, faces) in both.items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        thing = bpy.data.objects.new(name, mesh)
        thing.color = TONE
        into.objects.link(thing)
        thing.rotation_mode = "QUATERNION"
        for moment in range(1, LAST + 1):
            thing.location, thing.rotation_quaternion, thing.scale = Matrix(place(name, moment).tolist()).decompose()
            for path in ("location", "rotation_quaternion", "scale"):
                thing.keyframe_insert(path, frame=moment)
    scene.frame_start, scene.frame_end = 1, LAST
    bpy.context.view_layer.update()


def held_up(both: Skins, frames: tuple[int, ...]) -> tuple[list[str], int]:
    """What of the open scene is not as the arrays have it, and how many corners were held against them."""
    faults, count = [], 0
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, (points, faces) in both.items():
            if name not in bpy.data.objects:
                faults.append(f"no {name}")
                continue
            thing, here = bpy.data.objects[name], told(name)
            if thing.hide_render:
                faults.append(f"{name}: hidden at {frame}")
            if np.abs(np.array(thing.color) - TONE).max() > 1e-4:
                faults.append(f"{name}: not in its colour")
            if here.shape != points.shape or len(thing.data.polygons) != len(faces):
                faults.append(f"{name}: not the surface that was written")
                continue
            count += len(here)
            by = place(name, frame)
            if np.abs(here - (points @ by[:3, :3].T + by[:3, 3])).max() > EXACT:
                faults.append(f"{name}: not in its place at {frame}")
    return faults, count


def saved(both: Skins, path: Path) -> int:
    """Stage it, save it, open it again and hold it against the arrays."""
    stage(both)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    faults, count = held_up(both, MOMENTS)
    if faults:
        raise SystemExit(f"bones velociraptor neck view: {faults[0]}")
    return count


def read(build: Path, table: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Both joined skins, refused if they are not the ones the table was written with."""
    out = {}
    for version, one in (("v50", table["before"]), ("v52", table)):
        with np.load(build / version / "skin.npz", allow_pickle=False) as opened:
            points, faces = opened["points"].astype(float), opened["faces"]
        if len(points) != one["skin"]["corners"]:
            raise SystemExit(f"bones velociraptor neck view: the skin of {version} is not the one the table was written with")
        out[version] = grounded(points), faces
    return out


# The film.


def filmed(path: Path) -> Path:
    scene, letters = bpy.context.scene, view.group("Words")
    left, top = BOX[0] + 0.3, BOX[3]
    view.words("Velociraptor: a wider neck", left, top - 0.62, 0.46, letters)
    view.words("The two drafts turn together. Only the neck and the root of the tail differ", left, top - 1.0, 0.235, letters, SOFT)
    for version, said in VERSIONS.items():
        view.words(said, left, ROWS[version] + 3.45, 0.25, letters)
    view.words(OWN, left, 0.36, 0.142, letters, SOFT)
    view.words(CREDIT, left, 0.13, 0.108, letters, SOFT)
    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    scene.display.render_aa = "8"
    scene.camera = view.side_camera("Film", *BOX, *FILM)
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = FILM
    view.only(bpy.data.collections["Animals"], letters)
    for frame in range(1, LAST + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(RATE), "-start_number", "1", "-i", str(folder / "%04d.png"),
         "-frames:v", str(LAST), "-r", str(RATE), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(path)],
        check=True,
    )  # fmt: skip
    return path


# The pictures.

PAGE, SHEET = (-6.6, 6.6, -0.9, 12.3), (1440, 1440)
COLUMNS = {"v50": -3.25, "v52": 3.25}
ANGLES = (("From the side", 0.0, 0.0), ("From above", 0.0, 90.0), ("From nearly ahead", 52.0, 12.0))
# What is shown close to: what it is called, what of the skin is cut out, along and up in millimetres from under the hip, how far round it is seen from, the place of it that is put at a place of the page, how high that is, and how large a millimetre is.
CLOSE = (
    ("The neck, from the side", ((150.0, 640.0), (300.0, 660.0)), 0.0, (395.0, 300.0), 5.4, 0.0125),
    ("The root of the tail, from the side", ((-560.0, 90.0), (225.0, 480.0)), 0.0, (-235.0, 225.0), 1.35, 0.0097),
)


def headed(title: str, under: str, into: Any) -> None:
    left = PAGE[0] + 0.3
    view.words(title, left, 11.5, 0.46, into)
    view.words(under, left, 11.1, 0.22, into, SOFT)
    for version, x in COLUMNS.items():
        view.words({"v50": "Bones V50, as it was", "v52": "Bones V52"}[version], x, 10.5, 0.27, into, INK, "CENTER")
    view.words(OWN, left, -0.35, 0.165, into, SOFT)
    view.words(CREDIT, left, -0.65, 0.13, into, SOFT)


def animals(both: Skins, into: Any) -> None:
    """Both versions from three sides."""
    headed("The Velociraptor with a wider neck", "Both drafts at the same angles and the same size. Only the neck and the root of the tail differ", into)
    for n, ((said, round_, over), z) in enumerate(zip(ANGLES, (7.3, 5.55, 0.55), strict=True)):
        view.words(said, PAGE[0] + 0.3, (10.05, 6.55, 4.1)[n], 0.18, into, QUIET)
        for version, x in COLUMNS.items():
            points, faces = both[version]
            draft.laid(f"whole.{version}.{n}", points, faces, coat.seen_from(round_, over), (x, z), np.array([-229.0 if n < 2 else -100.0, 0.0, 0.0]), 0.0039 if n < 2 else 0.0054, TONE, into)


def cut(points: Any, faces: Any, box: tuple[tuple[float, float], tuple[float, float]]) -> tuple[Any, Any]:
    """What of a skin lies in a box, by its length and its height."""
    (back, front), (low, high) = box
    inside = (points[:, 0] > back) & (points[:, 0] < front) & (points[:, 1] > low) & (points[:, 1] < high)
    used, own = np.unique(faces[inside[faces].all(axis=1)], return_inverse=True)
    return points[used], own.reshape(-1, faces.shape[1])


def near(both: Skins, into: Any) -> None:
    """The neck and the root of the tail of both versions, close to."""
    headed("The neck and the root of the tail, close to", "Cut from the joined skins, both versions at one size", into)
    for said, box, round_, (along, up), z, size in CLOSE:
        view.words(said, PAGE[0] + 0.3, {"The neck, from the side": 9.65}.get(said, 4.15), 0.18, into, QUIET)
        for version, x in COLUMNS.items():
            points, faces = cut(*both[version], box)
            draft.laid(f"{said}.{version}", points, faces, coat.seen_from(round_, 0.0), (x, z), np.array([along, up, 0.0]), size, TONE, into)


# The chart.

# Which place in a row of the table each line goes through, its colour, what it is called, and how wide it is drawn. Where V50 and V52 are one line, both are seen.
LINES = {"v50": (2, "#8a8578", "Bones V50", 0.13), "v52": (3, "#257de0", "Bones V52", 0.05), "small": (4, "#8fbdf0", "The Microraptor of Bones V51", 0.06)}
FOSSIL = ("#e8662a", "Anchiornis, as its authors drew it")
# Where each half of the chart begins, how wide it is, and from where to where along the tail it goes.
HALVES = {"root": (0.0, 4.7, 0.0, 0.2), "tail": (6.4, 5.2, 0.2, 1.0)}
RISE, MOST, DOT = 1.7, 3, 0.085


def across(half: str, share: float) -> float:
    """Where a place along the tail is on the page."""
    begins, wide, first, last = HALVES[half]
    return begins + wide * (share - first) / (last - first)


def rows(table: Mapping[str, Any], half: str) -> list[Any]:
    """The rows of the table that a half of the chart shows."""
    return [row for row in table[half] if HALVES[half][2] <= row[0] <= HALVES[half][3]]


def spots(table: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Where every dot of the fossil is."""
    return {f"dot.{half}.{n}": (across(half, row[0]), RISE * row[1]) for half in HALVES for n, row in enumerate(rows(table, half))}


def lines(table: Mapping[str, Any]) -> dict[str, tuple[Any, Any, float]]:
    """The places each line goes through, its colour and how wide it is."""
    return {
        f"line.{half}.{name}": (np.array([(across(half, row[0]), 0.1 - 0.1 * which, RISE * row[which]) for row in rows(table, half)]), paint(colour), wide)
        for half in HALVES
        for name, (which, colour, _, wide) in LINES.items()
        if half == "tail" or name != "small"
    }


def charted(table: Mapping[str, Any], into: Any) -> tuple[float, float, float, float]:
    """The third picture."""
    left, top = -0.55, RISE * MOST
    view.words("The tail's root was too deep, and the rest of it was not", left, top + 2.15, 0.36, into)
    view.ball("Key", (left + 0.1, 0.0, top + 1.66), DOT, paint(FOSSIL[0]), into)
    view.words(FOSSIL[1], left + 0.3, top + 1.6, 0.19, into)
    for (_, colour, said, wide), x in zip(LINES.values(), (3.7, 5.6, 7.5), strict=True):
        view.bar("Key", x, x + 0.35, top + 1.66 - 0.5 * wide, top + 1.66 + 0.5 * wide, 2.0, paint(colour), into)
        view.words(said, x + 0.45, top + 1.6, 0.19, into)
    heads = {
        "root": ("The root, as so many times as deep as the tail a fifth of the way along", "V52 was shaped after the fossil here", ((0.0, "the hips"), (0.1, "a tenth"), (0.2, "a fifth of the way"))),
        "tail": ("The rest, as so many times as deep as its bones", "Nothing was fitted to the fossil here", ((0.2, "a fifth"), (0.5, "halfway"), (1.0, "the tip"))),
    }
    for half, (said, own, marks) in heads.items():
        begins, wide, _, _ = HALVES[half]
        view.words(said, begins, top + 0.85, 0.18, into)
        view.words(own, begins, top + 0.55, 0.18, into, QUIET)
        for n in range(MOST + 1):
            view.bar("Rule", begins, begins + wide, RISE * n - 0.008, RISE * n + 0.008, 6.0, coat.GRID if n else INK, into)
            view.words(f"{n}", begins - 0.12, RISE * n - 0.06, 0.18, into, QUIET, "RIGHT")
        for share, mark in marks:
            view.words(mark, across(half, share), -0.32, 0.18, into, QUIET, "CENTER")
    for name, (path, colour, wide) in lines(table).items():
        line = bpy.data.objects.new(name, mesh_of(name, *ribbon(path, wide)))
        line.color = colour
        into.objects.link(line)
    for name, (x, z) in spots(table).items():
        view.ball(name, (x, -1.0, z), DOT, paint(FOSSIL[0]), into)
    view.words("The fossil is pressed flat, which may have made its skin deeper. Counted on figure 1 of Wang and others 2017, doi:10.1038/ncomms14576, CC BY 4.0.", left, -0.78, 0.14, into, QUIET)
    view.words("The drafts' bones are the outlines of Dempsey and others, doi:10.6084/m9.figshare.27283401, CC BY 4.0. Not reviewed by a specialist", left, -1.02, 0.14, into, QUIET)
    return (left - 0.3, 12.1, -1.25, top + 2.7)


def misdrawn(table: Mapping[str, Any]) -> list[str]:
    """Which dots and lines of the open chart are not as the table has them."""
    faults = []

    def there(name: str, colour: Any) -> Any:
        if name not in bpy.context.scene.objects:
            faults.append(f"no {name}")
            return None
        if np.abs(np.array(bpy.data.objects[name].color) - colour).max() > 1e-4:
            faults.append(f"{name}: not in its colour")
        return told(name)

    for name, (x, z) in spots(table).items():
        here = there(name, paint(FOSSIL[0]))
        if here is not None and np.abs(0.5 * (here.min(axis=0) + here.max(axis=0))[[0, 2]] - [x, z]).max() > 1e-4:
            faults.append(f"{name}: not at its number")
    for name, (path, colour, _) in lines(table).items():
        here = there(name, colour)
        if here is not None and (len(here) != 2 * len(path) or np.abs(0.5 * (here[: len(path)] + here[len(path) :]) - path).max() > 1e-4):
            faults.append(f"{name}: not along its numbers")
    return faults


# The self-test.


def tested() -> dict[str, int]:
    """Stage two made-up boxes and a made-up chart, spoil them one thing at a time, and fail if any of it is not noticed."""
    corner = np.array([[x, y, z] for x in (-60.0, 60.0) for y in (-40.0, 40.0) for z in (-30.0, 30.0)])
    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    both = {"v50": (grounded(corner), faces), "v52": (grounded(corner * [1.0, 0.5, 1.0]), faces)}
    if [float(points[:, 1].min()) for points, _ in both.values()] != [0.0, 0.0] or np.abs(both["v50"][0][:, [0, 2]] - corner[:, [0, 2]]).max() > 0.0:
        raise SystemExit("bones velociraptor neck view: a skin is not put on the ground, or is moved along it")
    if [turned(moment) for moment in (1, LAST)] != [0.0, 360.0]:
        raise SystemExit("bones velociraptor neck view: it does not turn once")
    for moment in MOMENTS:
        one, other = place("v50", moment), place("v52", moment)
        if np.abs(one[:3, :3] - other[:3, :3]).max() > 0.0 or np.abs(one[:3, 3] - other[:3, 3] - [0.0, 0.0, ROWS["v50"] - ROWS["v52"]]).max() > 1e-9:
            raise SystemExit("bones velociraptor neck view: the two are not drawn alike")
    # Two boxes end to end, of which only the first is wholly in what is cut out.
    some, _ = cut(np.concatenate([corner, corner + [150.0, 0.0, 0.0]]), np.concatenate([faces, faces + 8]), ((-70.0, 80.0), (-50.0, 50.0)))
    if some.shape != corner.shape or np.abs(some - corner).max() > 0.0 or len(cut(corner, faces, ((-70.0, 100.0), (-50.0, 30.0)))[1]) != 1:
        raise SystemExit("bones velociraptor neck view: not what is in the box is cut out")
    noticed = 0

    def expect(faults: list[str], what: str) -> None:
        nonlocal noticed
        if not any(what in one for one in faults):
            raise SystemExit(f"bones velociraptor neck view: not noticed: {what}")
        noticed += 1

    with tempfile.TemporaryDirectory() as folder:
        count = saved(both, Path(folder) / "made.blend")
    for name in VERSIONS:
        thing = bpy.data.objects[name]
        colour = tuple(thing.color)
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(held_up(both, (1,))[0], f"{name}: not in its colour")
        thing.color = colour
        draft.nudged(thing, 5.0)
        expect(held_up(both, (30,))[0], f"{name}: not in its place at 30")
        draft.nudged(thing, -5.0)
        thing.hide_render = True
        expect(held_up(both, (1,))[0], f"{name}: hidden at 1")
        thing.hide_render = False
    if held_up(both, MOMENTS)[0]:
        raise SystemExit("bones velociraptor neck view: put right again, the scene is still at fault")
    expect(held_up({**both, "v52": (both["v52"][0], faces[:-1])}, (1,))[0], "v52: not the surface")
    bpy.data.objects.remove(bpy.data.objects["v52"])
    expect(held_up(both, (1,))[0], "no v52")
    table = {"root": [[0.05, 2.0, 3.0, 1.9], [0.1, 1.5, 2.0, 1.4], [0.2, 1.0, 1.0, 1.0]], "tail": [[0.1, 1.3, 2.5, 1.7, 1.0], [0.2, 1.5, 1.2, 1.25, 1.05], [0.6, 1.6, 1.3, 1.35, 1.1], [1.0, 1.55, 1.6, 1.65, 1.15]]}
    # Every line by itself, as the chart below is held to the same ones it is drawn from.
    for name, colour, x, z in (("root.v50", "#8a8578", 2.35, 2.0), ("root.v52", "#257de0", 2.35, 1.4), ("tail.v50", "#8a8578", 9.0, 1.3), ("tail.v52", "#257de0", 9.0, 1.35), ("tail.small", "#8fbdf0", 9.0, 1.1)):
        path, own, _ = lines(table)[f"line.{name}"]
        if tuple(own) != tuple(paint(colour)) or len(path) != 3 or np.abs(path[1, [0, 2]] - [x, RISE * z]).max() > 1e-9:
            raise SystemExit(f"bones velociraptor neck view: the line of {name} is not its own")
    if len(lines(table)) != 5 or lines(table)["line.tail.v52"][0][0, 1] >= lines(table)["line.tail.v50"][0][0, 1]:
        raise SystemExit("bones velociraptor neck view: not the lines that are to be drawn, or V52 is behind V50")
    for name, x, z in (("dot.root.1", 2.35, 1.5), ("dot.tail.1", 9.0, 1.6)):
        if np.abs(np.array(spots(table)[name]) - [x, RISE * z]).max() > 1e-9:
            raise SystemExit("bones velociraptor neck view: a dot is not the fossil's")
    charted(table, draft.fresh())
    bpy.context.view_layer.update()
    if misdrawn(table):
        raise SystemExit(f"bones velociraptor neck view: {misdrawn(table)[0]}")
    for half, which, what in (("root", 1, "dot.root.0: not at its number"), ("root", 2, "line.root.v50: not along"), ("root", 3, "line.root.v52: not along"), ("tail", 1, "dot.tail.2: not at its number"), ("tail", 3, "line.tail.v52: not along"), ("tail", 4, "line.tail.small: not along")):
        wrong = json.loads(json.dumps(table))
        wrong[half][0 if half == "root" else 3][which] += 0.01
        expect(misdrawn(wrong), what)
    for name in ("dot.root.1", "line.tail.v52"):
        thing = bpy.data.objects[name]
        thing.color = (0.0, 1.0, 0.0, 1.0)
        expect(misdrawn(table), f"{name}: not in its colour")
        bpy.data.objects.remove(thing)
        expect(misdrawn(table), f"no {name}")
    return {"corners_held": count, "spoiled_noticed": noticed}


def main() -> None:
    args = arguments()
    if args.self_test:
        print(json.dumps(tested()))
        return
    table = json.loads(args.table.read_text(encoding="utf-8"))
    both, out = read(args.build, table), args.build / "v52"
    views = out / "views"
    views.mkdir(parents=True, exist_ok=True)
    said: dict[str, Any] = {"corners_held": saved(both, out / "velociraptor.blend"), "pictures": []}
    if args.film:
        said["film"] = str(filmed(out / "velociraptor.mp4"))

    def published(name: str) -> tuple[Path, Path | None]:
        said["pictures"].append(str(views / f"{name}.png"))
        return views / f"{name}.png", args.publish / f"{name}.webp" if args.publish else None

    for name, draw in (("velociraptor", animals), ("close", near)):
        group = draft.fresh()
        draw(both, group)
        path, webp = published(name)
        view.only(group)
        view.draw(path, view.side_camera("Page", *PAGE, *SHEET), *SHEET, webp)
    group = draft.fresh()
    edge = charted(table, group)
    bpy.context.view_layer.update()
    faults = misdrawn(table)
    if faults:
        raise SystemExit(f"bones velociraptor neck view: {faults[0]}")
    path, webp = published("tail")
    step.flat(group, edge, path, webp)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
