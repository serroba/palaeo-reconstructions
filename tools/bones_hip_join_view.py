"""Draw the published legs' hip bones laid on the scanned hip, and the two deposits joined at the hip.

    blender --background --python tools/bones_hip_join_view.py -- --publish docs/bones/v10 --film

Reads the table and the joined bones `tools/bones_hip_join.py` wrote with
`--build`, and the bones `tools/bones_inventory.py` wrote. Two pictures:

- the model's two ilia as they were laid on the scanned hip, from the
  right side, from the front and from above, with the hip joint centres
  they carry;
- the scanned hip and tail with the model's legs hung at those centres,
  from the right side and from the front, beside the model's own pelvis
  and legs from the front at the same scale.

With `--film` the joined bones are turned once around. They are the bones
of two animals, and how the legs hang is the model's own pose with every
coordinate at zero and no stance.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_view as view
import bpy
import numpy as np
from bones_tail_range_view import emptied, framed
from bones_view import (
    BLUE,
    BONE,
    CHEVRON,
    FPS,
    INK,
    LEG_CREDIT,
    PALE,
    RED,
    SOFT,
    TAIL_CREDIT,
)

ROOT = Path(__file__).resolve().parents[1]
# The names tools/bones_hip_join.py uses. It is not read in here, since it needs a library that Blender's Python lacks.
SHAPES = ROOT / "build" / "bones" / "v1" / "bones.npz"
JOINED = ROOT / "build" / "bones" / "v10" / "joined.npz"
TABLES = ROOT / "docs" / "bones" / "v10"
MAIN = "join.json"
HIP = "tail.hip.1"
CENTRES = {"right": "centre.hip", "left": "centre.hip_L"}
ANIMALS = "Legs of MOR 555 · hip and tail of RGM.792000, with elements from BHI 3033 that the mesh does not mark · the bones of two animals"
OWN = "Laid on and hung here by a rule · no stance is meant · not reviewed by a specialist"
SIDE_COLOUR = {"right": BLUE, "left": RED}
LEG_COLOUR = {"right": (0.56, 0.70, 0.91, 1.0), "left": (0.93, 0.62, 0.56, 1.0)}
# Each way of looking, as the turn that brings it in front of the camera on the animal's right: across the picture, up it, and towards the eye.
SEEN = {
    "side": np.eye(3),
    "front": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "above": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--shapes", type=Path, default=SHAPES, help="the bones tools/bones_inventory.py wrote with --build")
    parser.add_argument("--joined", type=Path, default=JOINED, help="the bones tools/bones_hip_join.py wrote with --build")
    parser.add_argument("--tables", type=Path, default=TABLES, help="the folder with the table of the join")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "bones" / "v10" / "views")
    parser.add_argument("--publish", type=Path, help="also write the two pictures here as WebP")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--seconds", type=float, default=8.0, help="how long the film is")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def seen(points: np.ndarray, way: str, across: float = 0.0, up: float = 0.0) -> np.ndarray:
    """Points as one way of looking has them, moved across and up the picture."""
    out: np.ndarray = np.asarray(points, dtype=np.float64).reshape(-1, 3) @ SEEN[way].T + np.array([across, up, 0.0])
    return out


def tone(name: str) -> Any:
    return PALE if ".hip." in name else CHEVRON if ".chevron." in name else BONE


def side_of(name: str) -> str:
    return "left" if name.endswith(("_L.asc", "_L", ".left")) else "right"


class Bones:
    """Bones by name, as corners and faces."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as found:
            self.held = {name: np.asarray(found[name]) for name in found.files}

    def named(self, *starts: str) -> list[str]:
        return sorted(name[: -len(".points")] for name in self.held if name.startswith(starts) and name.endswith(".points"))

    def put(self, names: list[str], colour: Any, way: str, across: float, up: float, into: Any, about: np.ndarray | None = None) -> None:
        for name in names:
            points = seen(self.held[f"{name}.points"], way, across, up) - (0.0 if about is None else about)
            view.solid(name, points, self.held[f"{name}.faces"], colour(name), into)

    def reach(self, names: list[str], way: str) -> tuple[np.ndarray, np.ndarray]:
        """The least and the greatest of every corner, as one way of looking has them."""
        every = np.vstack([seen(self.held[f"{name}.points"], way) for name in names])
        return every.min(axis=0), every.max(axis=0)


def spot(at: np.ndarray, way: str, across: float, up: float, radius: float, into: Any) -> None:
    """A dark ball at a joint centre, drawn in front of every bone so that it is never hidden."""
    place = seen(at, way, across, up)
    place[0, 2] = 2.5
    view.ball("Centre", view.blender(place)[0].tolist(), radius, INK, into)


def credits(left: float, foot: float, into: Any, size: float) -> None:
    for k, credit in enumerate((ANIMALS, f"{LEG_CREDIT} · {TAIL_CREDIT}", OWN)):
        view.words(credit, left, foot - 1.5 * size * k, size, into, SOFT)


def main() -> None:
    args = arguments()
    table = json.loads((args.tables / MAIN).read_text(encoding="utf-8"))
    joined, model = Bones(args.joined), Bones(args.shapes)
    both = table["both"]
    apart = both["hip_centres_apart"]
    emptied()
    args.out.mkdir(parents=True, exist_ok=True)
    pictures = {}
    centres = {name: np.asarray(table[name]["centre"]["carried"]) for name in CENTRES}

    # The first picture: the two ilia as they were laid on the scanned hip, from three ways.
    first = view.group("Laid")
    shown = [HIP, "laid.right", "laid.left"]
    boxes = {way: joined.reach(shown, way) for way in SEEN}
    gap = 0.14
    place = {
        "side": (0.0, 0.0),
        "front": (float(boxes["side"][1][0] - boxes["front"][0][0]) + gap, 0.0),
        "above": (0.0, float(boxes["side"][0][1] - boxes["above"][1][1]) - gap),
    }
    for way, (across, up) in place.items():
        names = [HIP, "laid.right"] if way == "side" else shown
        joined.put(names, lambda name: SIDE_COLOUR[side_of(name)] if name.startswith("laid.") else PALE, way, across, up, first)
        for name in CENTRES if way != "side" else ("right",):
            spot(centres[name], way, across, up, 0.022, first)
    left, top = float(boxes["side"][0][0]), float(boxes["side"][1][1])
    right = place["front"][0] + float(boxes["front"][1][0])
    foot = place["above"][1] + float(boxes["above"][0][1])
    unit = (right - left) / 62
    for way, said in (("side", "from the right side"), ("front", "from the front"), ("above", "from above, front to the right")):
        view.words(said, place[way][0] + float(boxes[way][0][0]), place[way][1] + float(boxes[way][1][1]) + 0.6 * unit, 0.85 * unit, first, SOFT)
    view.words("The published model's two hip bones laid on the scanned hip", left, top + 8.0 * unit, 1.75 * unit, first)
    view.words("Pale: the scanned hip of one animal, its vertebrae and both ilia in one surface. Blue and red: the right and left ilium of the", left, top + 5.8 * unit, unit, first, SOFT)
    view.words("leg model of another, each turned and shifted, and not changed in size, until it lies closest. Where pale shows through, the", left, top + 4.4 * unit, unit, first, SOFT)
    view.words("scanned bone lies outside the model's. The dots are the model's hip joint centres, carried along with their ilia.", left, top + 3.0 * unit, unit, first, SOFT)
    x, z = place["front"][0] + float(boxes["front"][0][0]), place["above"][1] + float(boxes["above"][1][1]) - 1.2 * unit
    for k, name in enumerate(CENTRES):
        told = table[name]
        view.bar("Key", x, x + 0.9 * unit, z - 4.6 * unit * k, z - 4.6 * unit * k + 0.9 * unit, 0.0, SIDE_COLOUR[name], first)
        view.words(f"{name} ilium", x + 1.5 * unit, z - 4.6 * unit * k + 0.05 * unit, 1.05 * unit, first)
        view.words(f"half its points within {told['left_between']['median_cm']:.1f} cm,", x, z - 4.6 * unit * k - 1.35 * unit, 0.85 * unit, first, SOFT)
        view.words(f"nine in ten within {told['left_between']['nine_in_ten_cm']:.1f} cm", x, z - 4.6 * unit * k - 2.55 * unit, 0.85 * unit, first, SOFT)
    view.words(f"hip centres {apart['carried']:.2f} m apart,", x, z - 9.6 * unit, 1.05 * unit, first)
    view.words(f"{apart['model']:.2f} m in the model", x, z - 11.0 * unit, 1.05 * unit, first)
    credits(left, foot - 2.6 * unit, first, 0.75 * unit)
    view.only(first)
    pictures["laid"] = args.out / "laid.png"
    framed("First", pictures["laid"], (left - unit, right + unit, foot - 6.6 * unit, top + 11.0 * unit), 1400, args.publish / "laid.webp" if args.publish else None)

    # The second picture: the two deposits joined at the hip, beside the model as it was published.
    second = view.group("Joined")
    scan, legs = joined.named("tail."), joined.named("leg.")
    pelvis_and_legs = model.named("leg.")
    low, high = joined.reach(scan + legs, "side")
    front_low, front_high = joined.reach(legs + [HIP], "front")
    model_low, model_high = model.reach(pelvis_and_legs, "front")
    # The side view shows the hip, the legs and the front of the tail. The rest of the tail runs off to the left.
    cut = float(high[0]) - 4.3
    gap = 0.45
    front_at = float(high[0] - front_low[0]) + gap
    hip_height = float(np.mean([centres[name][1] for name in CENTRES]))
    model_centres = {name: model.held[held] for name, held in CENTRES.items()}
    model_at = (front_at + float(front_high[0] - model_low[0]) + gap, hip_height - float(np.mean([one[1] for one in model_centres.values()])))
    joined.put(scan, tone, "side", 0.0, 0.0, second)
    joined.put(legs, lambda name: LEG_COLOUR[side_of(name)], "side", 0.0, 0.0, second)
    joined.put(scan, tone, "front", front_at, 0.0, second)
    joined.put(legs, lambda name: LEG_COLOUR[side_of(name)], "front", front_at, 0.0, second)
    model.put(pelvis_and_legs, lambda name: LEG_COLOUR[side_of(name)], "front", *model_at, second)
    left, right = cut, model_at[0] + float(model_high[0])
    foot, top = float(low[1]), float(high[1])
    unit = (right - left) / 62
    for at, where, (across, up), said in (
        (centres, apart["carried"], (front_at, 0.0), "hung on the scanned hip"),
        (model_centres, apart["model"], model_at, "as the model has them"),
    ):
        ends = sorted(float(seen(at[name], "front", across, up)[0, 0]) for name in CENTRES)
        for name in CENTRES:
            spot(np.asarray(at[name]), "front", across, up, 0.03, second)
        z = top + 1.0 * unit
        view.bar("Apart", ends[0], ends[1], z, z + 0.25 * unit, -3.0, INK, second)
        view.words(f"{where:.2f} m", (ends[0] + ends[1]) / 2, z + 0.8 * unit, 1.2 * unit, second, INK, "CENTER")
        view.words(said, (ends[0] + ends[1]) / 2, z + 2.6 * unit, 0.85 * unit, second, SOFT, "CENTER")
    view.words("from the right side · the tail runs on to the left", left + unit, top + 1.0 * unit, 0.85 * unit, second, SOFT)
    view.words("The published legs hung on the scanned hip and tail", left + unit, top + 9.8 * unit, 1.75 * unit, second)
    view.words("Bone colour: the scanned hip and tail of one animal. Blue and red: the right and left leg of the leg model of another, each hung with", left + unit, top + 7.6 * unit, unit, second, SOFT)
    view.words("its hip joint centre where its ilium carried it when the ilium was laid on the scanned hip. On the right, the model's own pelvis and legs", left + unit, top + 6.2 * unit, unit, second, SOFT)
    view.words("from the front at the same scale: its two femora pass through each other. The legs hang as the model has them with every joint at", left + unit, top + 4.8 * unit, unit, second, SOFT)
    view.words("zero, which is no stance. The scan holds no pubis or ischium, and the model's are left out.", left + unit, top + 3.4 * unit, unit, second, SOFT)
    credits(left + unit, foot - 2.0 * unit, second, 0.75 * unit)
    view.only(second)
    pictures["joined"] = args.out / "joined.png"
    framed("Second", pictures["joined"], (left, right + unit, foot - 6.0 * unit, top + 12.8 * unit), 1400, args.publish / "joined.webp" if args.publish else None)
    if not args.film:
        print(json.dumps({"pictures": {name: str(path) for name, path in pictures.items()}}))
        return

    # The film: the joined bones turned once around.
    scene = bpy.context.scene
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    each = round(args.seconds * FPS)
    scene.render.resolution_x = scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"
    middle = (low + high) / 2
    middle[2] = 0.0
    across = float(high[0] - low[0]) / 0.9
    half = across / 2
    shot = view.group("Film")
    pivot = bpy.data.objects.new("Pivot", None)
    pivot.location = view.blender(middle[None])[0].tolist()
    shot.objects.link(pivot)
    before = set(shot.objects)
    joined.put(scan, tone, "side", 0.0, 0.0, shot, middle)
    joined.put(legs, lambda name: LEG_COLOUR[side_of(name)], "side", 0.0, 0.0, shot, middle)
    for thing in set(shot.objects) - before:
        thing.parent = pivot
    data = bpy.data.cameras.new("Film")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", across, 0.1, 200.0
    camera = bpy.data.objects.new("Film", data)
    camera.location, camera.rotation_euler = (float(middle[0]), -60.0, float(middle[1]) + 0.04 * across), (math.radians(90), 0, 0)
    shot.objects.link(camera)
    view.caption("The published legs hung on the scanned hip and tail", camera, -half * 0.93, half * 0.88, across * 0.03, shot)
    view.caption(f"hip joint centres {apart['carried']:.2f} m apart, and {apart['model']:.2f} m in the leg model as published", camera, -half * 0.93, half * 0.785, across * 0.03, shot, BLUE)
    view.caption("the bones turn once around and nothing else moves · bone colour: hip and tail · blue and red: right and left leg", camera, -half * 0.93, half * 0.70, across * 0.0195, shot, SOFT)
    view.caption("the bones of two animals · the legs hang as the model has them with every joint at zero, which is no stance", camera, -half * 0.93, half * 0.63, across * 0.0195, shot, SOFT)
    for k, credit in enumerate((ANIMALS, f"{LEG_CREDIT} · {TAIL_CREDIT}", OWN)):
        view.caption(credit, camera, -half * 0.93, -half * (0.84 + 0.045 * k), across * 0.0118, shot, SOFT)
    view.only(shot)
    scene.camera = camera
    for step in range(each):
        pivot.rotation_euler = (0.0, 0.0, 2 * math.pi * step / each)
        scene.render.filepath = str(frames / f"{step + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
    film = args.out / "hip-join.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%04d.png"), "-frames:v", str(each),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(film)],
        check=True,
    )
    print(json.dumps({"pictures": {name: str(path) for name, path in pictures.items()}, "film": str(film), "frames": each}))


if __name__ == "__main__":
    main()
