"""Give the walking skin a hide: the artist's own, drier, and one after the fossils, beside the plain colour it was drawn in.

    blender --background --factory-startup --python-exit-code 1 --python tools/bones_hide_view.py -- --publish docs/bones/v17 --film

It takes the skin that `tools/bones_skin.py` hung on the published leg bones
and hangs it as `tools/bones_skin_view.py` does, on an armature that follows
the bones. The study of the thirteenth refit is opened for the pictures the
artist made for the skin and for the eyes and the tongue, and is not saved.

The scene holds one animal with four skins, all of the same shape and moved
by the same bones: `plain`, `artist`, `dry` and `leather`. Only what light
does on them differs. The saved file is opened again and every corner held
against the arrays before anything is drawn. `--self-test` dresses a made-up
animal and spoils it, with no study.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bones_skin_read as read
import bones_skin_view as worn_view
import bones_view as view
import bpy
import numpy as np
from bones import hide, skin
from bones.simm import moved
from bones_hip_walk_view import mesh_of, shift
from bones_skin_view import PELVIS, UNDER, WALK, Worn
from bones_view import FPS, INK, SOFT
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "bones" / "v16" / "skin.json"
WORN = ROOT / "build" / "bones" / "v16" / "worn.npz"
ADULT = ROOT / "build" / "bones" / "v16" / "adult.npz"
POSES = ROOT / "build" / "bones" / "v11" / "film.npz"
BLEND = ROOT / "build" / "bones" / "v17" / "hide.blend"
OUT = ROOT / "build" / "bones" / "v17" / "views"
CASE = "set_out"
LOOKS = ("plain", "artist", "dry", "leather")
FILMED = (("plain", "one plain colour, as in the last film"), ("dry", "the artist's hide, drier and creased"), ("leather", "a leathery hide, after the fossils"))
NEARER = (("artist", "the artist's hide, as it came"), *FILMED[1:])
# What hangs on the head beside the skin, by the start of its name in the study.
HUNG = ("Eye", "Cornea", "TRex_Tongue")
# The parts that keep the artist's scales in the leathery hide: the fossil patches do not come from them, and they carry the claws.
KEEP = ("hand", "finger", "toe", "metatarsus")
# Behind this much of the animal's front the painted scales are gone, and over how much more they come back, in metres.
HEAD, FADE = 1.65, 0.45
PLAIN = (0.21, 0.34, 0.23, 1.0)
# What the fossils say, and where: every patch of Tyrannosaurus skin has scales less than this across, in millimetres.
FOSSIL = {"scales_under_mm": 1.0, "patches": "neck, over the hip bones and the base of the tail", "source": "Bell and others (2017), doi:10.1098/rsbl.2017.0092, as retold by M. Witton (2017); the paper itself could not be opened"}
# How the two hides are made. Roughness runs from nought, a mirror, to one.
DRY = {"rough_from": [0.45, 0.90], "rough_to": [0.72, 0.95], "rough_mottle": 0.2, "ior": 1.4, "specular": 0.35, "crease_m": 0.048, "crease_strength": 0.7, "grain_per_m": 60.0, "grain_m": 0.010, "grain_strength": 0.25}
LEATHER = {"mottle_per_m": 14.0, "mottle_from": [0.30, 0.70], "mottle_to": [0.62, 1.30], "grain_per_m": 45.0, "grain_m": 0.012, "grain_strength": 0.55, "spread": 3}
# Where the relief picture points into the skin it is left out: its third colour is never this low on a surface facing out.
INWARD = 0.6
SKY, GROUND = (0.62, 0.72, 0.85, 1.0), (0.42, 0.38, 0.32, 1.0)
CREDITS = (
    "Model, colours and relief: AnimalAnimator.com, CC BY 4.0, refitted here · Leg: Hutchinson et al., figshare 4982492, CC BY 4.0 by its DOI record",
    "The colours are an artist's guess · every frame a pose that would stay up if it stopped · not reviewed by a specialist",
)
FILM_PX, PANEL, FIRST, PITCH = (1080, 1856), (1080, 486), 214, 540
NEAR_PX = (660, 440)
STILL = 9
# How far ahead of the hips the film's camera keeps, in metres.
AHEAD = 2.05


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--worn", type=Path, default=WORN, help="the hung skin, from tools/bones_skin.py")
    parser.add_argument("--adult", type=Path, default=ADULT, help="the adult's skin, from tools/bones_skin_read.py")
    parser.add_argument("--poses", type=Path, default=POSES, help="the walks' poses, from tools/bones_hip_walk.py")
    parser.add_argument("--study", type=Path, default=read.STUDY, help="the study the pictures, the eyes and the tongue are taken from")
    parser.add_argument("--blend", type=Path, default=BLEND, help="where the scene is saved before it is drawn")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--publish", type=Path, help="also write the pictures here as WebP, and the table")
    parser.add_argument("--film", action="store_true", help="also draw the film")
    parser.add_argument("--frames-of", choices=LOOKS, help="only draw one skin's frames from the saved scene, which --film asks of three Blenders at once")
    parser.add_argument("--self-test", action="store_true", help="dress a made-up animal and spoil it, with no study")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])


def fail(message: str) -> None:
    raise SystemExit(f"bones hide view: {message}")


def shader(material: Any) -> Any:
    return next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")


def picture_of(material: Any, what: str) -> Any:
    """The picture that comes, by whatever way, into one of a material's inputs."""
    asked = [link.from_node for link in shader(material).inputs[what].links]
    while asked:
        node = asked.pop()
        if node.type == "TEX_IMAGE":
            return node.image
        asked += [link.from_node for one in node.inputs for link in one.links]
    raise SystemExit(f"bones hide view: {material.name} has no picture for its {what}")


def pixels(picture: Any) -> np.ndarray:
    """A picture's colours, its lowest row first."""
    wide, tall = picture.size
    flat = np.empty(wide * tall * 4, dtype=np.float32)
    picture.pixels.foreach_get(flat)
    return flat.reshape(tall, wide, 4)[..., :3]


def pieces(study_skin: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each corner of each triangle lies on its picture, which of the skin's materials the triangle has, and its points."""
    mesh = study_skin.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops, points, which = (np.empty(size, dtype=np.int32) for size in (3 * count, 3 * count, count))
    mesh.loop_triangles.foreach_get("loops", loops)
    mesh.loop_triangles.foreach_get("vertices", points)
    mesh.loop_triangles.foreach_get("material_index", which)
    laid = np.empty(2 * len(mesh.loops))
    mesh.uv_layers.active.data.foreach_get("uv", laid)
    return laid.reshape(-1, 2)[loops].reshape(count, 3, 2), which, points.reshape(count, 3)


def linked(tree: Any, kind: str, into: Any = None, **settings: Any) -> Any:
    """A new node with its settings, each the name of an input or of the node's own."""
    node = tree.nodes.new(kind)
    for name, value in settings.items():
        if name in {"operation", "data_type", "attribute_name", "use_clamp"}:
            setattr(node, name, value)
        else:
            node.inputs[name.replace("_", " ")].default_value = value
    if into is not None:
        tree.links.new(into, node.inputs[0])
    return node


def outward(tree: Any, relief: Any) -> None:
    """Leave a relief picture out wherever it points into the skin."""
    seen = relief.inputs["Color"].links[0].from_socket
    parts = linked(tree, "ShaderNodeSeparateColor", seen)
    facing = linked(tree, "ShaderNodeMath", parts.outputs["Blue"], operation="GREATER_THAN")
    facing.inputs[1].default_value = INWARD
    tree.links.new(facing.outputs[0], relief.inputs["Strength"])


def dry(material: Any, name: str) -> Any:
    """The artist's hide with no metal in it and little shine, its painted dark lines sunk and a grain laid over it."""
    made = material.copy()
    made.name = name
    tree, bsdf = made.node_tree, shader(made)
    colour, rough, relief = (bsdf.inputs[what].links[0].from_socket for what in ("Base Color", "Roughness", "Normal"))
    for link in list(bsdf.inputs["Metallic"].links):
        tree.links.remove(link)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value, bsdf.inputs["Specular IOR Level"].default_value = DRY["ior"], DRY["specular"]
    outward(tree, relief.node)
    at = linked(tree, "ShaderNodeAttribute", attribute_name="rest")
    mottle = linked(tree, "ShaderNodeTexNoise", at.outputs["Vector"], Scale=1.6, Detail=6.0)
    (low, high), (least, most) = DRY["rough_from"], DRY["rough_to"]
    run = linked(tree, "ShaderNodeMapRange", rough, From_Min=low, From_Max=high, To_Min=least - DRY["rough_mottle"] / 2, To_Max=most - DRY["rough_mottle"] / 2)
    both = linked(tree, "ShaderNodeMath", mottle.outputs[0], operation="MULTIPLY_ADD", use_clamp=True)
    both.inputs[1].default_value = DRY["rough_mottle"]
    tree.links.new(run.outputs[0], both.inputs[2])
    tree.links.new(both.outputs[0], bsdf.inputs["Roughness"])
    grey = linked(tree, "ShaderNodeRGBToBW", colour)
    crease = linked(tree, "ShaderNodeBump", Strength=DRY["crease_strength"], Distance=DRY["crease_m"])
    tree.links.new(grey.outputs[0], crease.inputs["Height"])
    tree.links.new(relief, crease.inputs["Normal"])
    fine = linked(tree, "ShaderNodeTexNoise", at.outputs["Vector"], Scale=DRY["grain_per_m"], Detail=4.0)
    grain = linked(tree, "ShaderNodeBump", Strength=DRY["grain_strength"], Distance=DRY["grain_m"])
    tree.links.new(fine.outputs[0], grain.inputs["Height"])
    tree.links.new(crease.outputs[0], grain.inputs["Normal"])
    tree.links.new(grain.outputs[0], bsdf.inputs["Normal"])
    return made


def leather(material: Any, name: str) -> Any:
    """The dry hide, with the painted scales taken out wherever the skin is bared: the colour round each point in their place, mottled, and the artist's folds under a fine grain."""
    made = dry(material, name)
    tree, bsdf = made.node_tree, shader(made)
    bare, soft, at = (linked(tree, "ShaderNodeAttribute", attribute_name=one) for one in ("bare", "soft", "rest"))
    mottle = linked(tree, "ShaderNodeTexNoise", at.outputs["Vector"], Scale=LEATHER["mottle_per_m"], Detail=10.0, Roughness=0.68)
    (low, high), (least, most) = LEATHER["mottle_from"], LEATHER["mottle_to"]
    tone = linked(tree, "ShaderNodeMapRange", mottle.outputs[0], From_Min=low, From_Max=high, To_Min=least, To_Max=most)
    toned = linked(tree, "ShaderNodeVectorMath", soft.outputs["Color"], operation="SCALE")
    tree.links.new(tone.outputs[0], toned.inputs["Scale"])
    fine = linked(tree, "ShaderNodeTexNoise", at.outputs["Vector"], Scale=LEATHER["grain_per_m"], Detail=8.0, Roughness=0.65)
    grain = linked(tree, "ShaderNodeBump", Strength=LEATHER["grain_strength"], Distance=LEATHER["grain_m"])
    tree.links.new(fine.outputs[0], grain.inputs["Height"])
    relief = next(node for node in tree.nodes if node.type == "NORMAL_MAP")
    tree.links.new(relief.outputs[0], grain.inputs["Normal"])
    for kind, what, new in (("RGBA", "Base Color", toned.outputs[0]), ("VECTOR", "Normal", grain.outputs[0])):
        was = bsdf.inputs[what].links[0].from_socket
        mix = linked(tree, "ShaderNodeMix", data_type=kind)
        one, two = [socket for socket in mix.inputs if socket.type == kind][-2:]
        tree.links.new(bare.outputs["Fac"], mix.inputs[0])
        tree.links.new(was, one)
        tree.links.new(new, two)
        tree.links.new(next(socket for socket in mix.outputs if socket.type == kind), bsdf.inputs[what])
    return made


def flat(name: str, colour: Sequence[float], rough: float) -> Any:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader(material).inputs["Base Color"].default_value, shader(material).inputs["Roughness"].default_value = colour, rough
    return material


def covered(mesh: Any, laid: np.ndarray, which: np.ndarray, materials: Sequence[Any], **by_point: np.ndarray) -> Any:
    """Give a mesh its materials, where each triangle lies on their pictures, and what its points know."""
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", laid.ravel())
    for material in materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", which.astype(np.int32))
    for name, values in by_point.items():
        if values.ndim == 1:
            mesh.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", values)
        elif name == "soft":
            mesh.attributes.new(name, "FLOAT_COLOR", "POINT").data.foreach_set("color", np.column_stack([values, np.ones(len(values))]).ravel())
        else:
            mesh.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", values.ravel())
    mesh.update()
    return mesh


def behind(material: Any, what: str) -> list[Any]:
    """Every node that has a say in one of a material's inputs."""
    asked, found = [link.from_node for link in shader(material).inputs[what].links], []
    while asked:
        node = asked.pop()
        if node not in found:
            found.append(node)
            asked += [link.from_node for one in node.inputs for link in one.links]
    return found


def unwired(material: Any, bared: bool) -> str | None:
    """What of a made hide's shine, relief or baring never reaches the light."""
    rough, relief = behind(material, "Roughness"), behind(material, "Normal")
    if not {"TEX_IMAGE", "MAP_RANGE", "TEX_NOISE"} <= {node.type for node in rough}:
        return "its shine is not the artist's made drier"
    if sum(node.type == "BUMP" for node in relief) != (3 if bared else 2):
        return "its creases or its grain are not drawn"
    for node in relief:
        if node.type == "NORMAL_MAP":
            by = [link.from_node for link in node.inputs["Strength"].links]
            if not by or by[0].type != "MATH" or by[0].operation != "GREATER_THAN":
                return "its relief is not left out where it points inward"
    for what in ("Base Color", "Normal") if bared else ():
        mix = shader(material).inputs[what].links[0].from_node
        if mix.type != "MIX":
            return "it is never bared"
        by = [link.from_node for link in mix.inputs[0].links]
        if not by or by[0].type != "ATTRIBUTE" or by[0].attribute_name != "bare" or sum(bool(socket.links) for socket in mix.inputs) != 3:
            return "it is not bared where it should be"
    return None


def undressed(meshes: Mapping[str, Any], shape: Any) -> str | None:
    """What is wrong with four skins that should be one shape in four hides."""
    kept = [np.array([part.vertices[:] for part in mesh.polygons]) for mesh in meshes.values()]
    if set(meshes) != set(LOOKS) or any(one.shape != kept[0].shape or (one != kept[0]).any() for one in kept):
        return "the skins are not four of one shape"
    laid = []
    for name, mesh in meshes.items():
        if len(mesh.uv_layers) != 1 or not len(mesh.materials):
            return f"the {name} skin has no hide"
        flat_uv = np.empty(2 * len(mesh.loops))
        mesh.uv_layers[0].data.foreach_get("uv", flat_uv)
        laid.append(flat_uv)
        for what in ("rest", "bare", "soft"):
            if what not in mesh.attributes:
                return f"the {name} skin's points have no {what}"
    if any(np.abs(one - shape).max() > 1e-6 for one in laid):
        return "the pictures lie elsewhere on the skin"
    for name in ("dry", "leather"):
        for material in meshes[name].materials:
            if shader(material).inputs["Metallic"].links or shader(material).inputs["Metallic"].default_value:
                return f"the {name} hide has metal in it"
            why = unwired(material, name == "leather")
            if why:
                return f"of the {name} hide, {why}"
    return None


def outside(scene: Any) -> None:
    """Open ground under a low sun."""
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    world.use_nodes = True
    sky = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    sky.inputs["Color"].default_value, sky.inputs["Strength"].default_value = SKY, 0.7
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.color, sun.data.angle = 3.5, (1.0, 0.94, 0.85), math.radians(2)
    sun.rotation_euler = (math.radians(48), 0.0, math.radians(-35))
    scene.collection.objects.link(sun)
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-200, -200, 0), (200, -200, 0), (200, 200, 0), (-200, 200, 0)], [], [(0, 1, 2, 3)])
    earth = flat("Earth", GROUND, 0.95)
    tree = earth.node_tree
    place = linked(tree, "ShaderNodeNewGeometry")
    patches = linked(tree, "ShaderNodeTexNoise", place.outputs["Position"], Scale=1.4, Detail=9.0, Roughness=0.66)
    tone = linked(tree, "ShaderNodeMapRange", patches.outputs[0], From_Min=0.3, From_Max=0.7, To_Min=0.62, To_Max=1.25)
    toned = linked(tree, "ShaderNodeVectorMath", operation="SCALE")
    toned.inputs[0].default_value = GROUND[:3]
    tree.links.new(tone.outputs[0], toned.inputs["Scale"])
    tree.links.new(toned.outputs[0], shader(earth).inputs["Base Color"])
    ground.materials.append(earth)
    scene.collection.objects.link(bpy.data.objects.new("Ground", ground))


def camera(name: str, target: Sequence[float], at: Sequence[float], lens: float) -> Any:
    data = bpy.data.cameras.new(name)
    data.lens, data.clip_end = lens, 500.0
    thing = bpy.data.objects.new(name, data)
    thing.location = at
    thing.rotation_euler = (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(thing)
    return thing


def wearing(look: str, among: Sequence[str] = LOOKS) -> None:
    for name in among:
        bpy.data.objects[f"animal.skin.{name}"].hide_render = name != look


def drawn(path: Path, look: str, seen_by: str, size: Sequence[int], among: Sequence[str] = LOOKS) -> Path:
    scene = bpy.context.scene
    wearing(look, among)
    scene.camera = bpy.data.objects[seen_by]
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGB"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def sheet(path: Path, size: Sequence[int], said: Sequence[tuple[str, float, float, float, Any, str]]) -> Path:
    """Words on paper, the places and sizes of them in pixels from the top left."""
    before, scene = bpy.context.window.scene, bpy.data.scenes.new("Sheet")
    bpy.context.window.scene = scene
    view.studio()
    group = view.group("Words")
    wide, tall = size
    for text, x, y, high, colour, align in said:
        view.words(text, x / 100, (tall - y) / 100, high / 100, group, colour, align=align)
    view.draw(path, view.side_camera("Sheet", 0.0, wide / 100, 0.0, tall / 100, wide, tall), wide, tall)
    bpy.context.window.scene = before
    bpy.data.scenes.remove(scene)
    return path


def ffmpeg(*said: Any) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, said)], check=True)


def laid_out(paper: Path, placed: Sequence[tuple[Sequence[Any], int, int]], out: Path, *how: Any) -> None:
    """Put pictures or films on a sheet of paper, each at its place."""
    asked: list[Any] = ["-i", paper]
    chain, last = [], "0:v"
    for k, (source, x, y) in enumerate(placed):
        asked += source
        chain.append(f"[{last}][{k + 1}:v]overlay={x}:{y}[o{k}]")
        last = f"o{k}"
    ffmpeg(*asked, "-filter_complex", ";".join(chain), "-map", f"[{last}]", *how, out)


def as_webp(source: Path, out: Path) -> None:
    """The same picture as a smaller file, its colours as they are."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # An image saved by itself keeps the kind it was read as, whatever its new name. A scene's settings change it.
    scene, picture = bpy.data.scenes.new("Kept"), bpy.data.images.load(str(source))
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode, scene.render.image_settings.quality = "WEBP", "RGB", 88
    picture.save_render(str(out), scene=scene)
    bpy.data.images.remove(picture)
    bpy.data.scenes.remove(scene)
    if out.read_bytes()[8:12] != b"WEBP":
        fail(f"{out.name} was not written as WebP")


def film_paper(out: Path, title: str) -> Path:
    said = [(title, 30, 62, 42, INK, "LEFT"), ("The same skin on the same published leg bones, frame for frame. Only the hide differs.", 30, 104, 22, SOFT, "LEFT"), ("The legs are set as far apart as the artist's own hips.", 30, 134, 22, SOFT, "LEFT")]
    said += [(says, 30, FIRST + PITCH * k - 16, 27, INK, "LEFT") for k, (_, says) in enumerate(FILMED)]
    said += [(credit, 30, FILM_PX[1] - 32 + 22 * k, 14.5, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
    return sheet(out / "paper-film.png", FILM_PX, said)


def frames_of(look: str, blend: Path, out: Path, seen_by: str = "Beside", size: Sequence[int] = PANEL, among: Sequence[str] = LOOKS) -> None:
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    scene = bpy.context.scene
    folder = out / "frames" / look
    folder.mkdir(parents=True, exist_ok=True)
    # The skins that are not drawn need not be moved either.
    for name in among:
        bpy.data.objects[f"animal.skin.{name}"].hide_viewport = name != look
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        drawn(folder / f"{frame:04d}.png", look, seen_by, size, among)


def scales(study_skin: Any, points: np.ndarray, faces: np.ndarray, laid: np.ndarray, which: np.ndarray) -> list[dict[str, Any]]:
    """For each of the skin's materials: how large a texel and a painted scale are on the animal, how rough and how much of metal it is, and how much of its relief points inward."""
    rows = []
    size = hide.areas(points[faces])
    for k, material in enumerate(study_skin.data.materials):
        mine = np.flatnonzero(which == k)
        colours, surface, relief = (pixels(picture_of(material, what)) for what in ("Base Color", "Roughness", "Normal"))
        there = len(colours)
        wide = 1000 * hide.texel(points[faces[mine]], laid[mine], there)
        largest = np.argsort(-size[mine], kind="stable")[:1500]
        middles = laid[mine].mean(axis=1)
        apart, asked = hide.pattern(colours.mean(axis=2).astype(np.float64), colours.max(axis=2) > hide.EMPTY, middles[largest] * there)
        across = apart * wide[largest][asked]
        shine, faced = hide.looked_up(surface, middles), hide.looked_up(relief, middles)[:, 2]
        rows.append(
            {
                "material": material.name,
                "skin_m2": float(size[mine].sum()),
                "texel_mm": hide.at_share(wide, size[mine], 0.5),
                "scales_mm": [float(np.percentile(across, share)) for share in (10, 50, 90)],
                "asked_at": len(across),
                "roughness": hide.at_share(shine[:, 1], size[mine], 0.5),
                "metal": hide.at_share(shine[:, 2], size[mine], 0.5),
                "relief_inward": float(size[mine][faced <= INWARD].sum() / size[mine].sum()),
            }
        )
    return rows


def six(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: six(one) for key, one in value.items()}
    if isinstance(value, list):
        return [six(one) for one in value]
    return float(f"{value:.4g}") if isinstance(value, float) else value


def made_up() -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Worn, np.ndarray]:
    """A tube of skin on a made-up pelvis and thigh: its points, its triangles, where they lie on a made-up picture, the material that has it, how it hangs, and four frames of its bones."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    around = [(0.2, 0.0), (0.0, 0.2), (-0.2, 0.0), (0.0, -0.2)]
    points = np.array([[x, y, z] for y in np.linspace(2.0, 0.0, 9) for x, z in around])
    faces = np.array([tri for k in range(8) for a in range(4) for tri in ((4 * k + a, 4 * k + (a + 1) % 4, 4 * k + 4 + a), (4 * k + (a + 1) % 4, 4 * k + 4 + (a + 1) % 4, 4 * k + 4 + a))])
    laid = np.random.default_rng(0).random((len(faces), 3, 2))
    made = flat("made", (0.5, 0.4, 0.3, 1.0), 0.6)
    tree = made.node_tree
    pictures = {what: linked(tree, "ShaderNodeTexImage") for what in ("Base Color", "Roughness", "Normal")}
    for what, node in pictures.items():
        node.image = bpy.data.images.new(what, 8, 8)
        node.image.pixels.foreach_set(np.tile(np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32), 64))
        node.image.pack()
    relief = linked(tree, "ShaderNodeNormalMap")
    tree.links.new(pictures["Normal"].outputs[0], relief.inputs["Color"])
    parts = linked(tree, "ShaderNodeSeparateColor", pictures["Roughness"].outputs[0])
    for source, what in ((pictures["Base Color"].outputs[0], "Base Color"), (parts.outputs["Green"], "Roughness"), (parts.outputs["Blue"], "Metallic"), (relief.outputs[0], "Normal")):
        tree.links.new(source, shader(made).inputs[what])
    shares = np.column_stack([np.clip(points[:, 1] / 2, 0, 1), 1 - np.clip(points[:, 1] / 2, 0, 1)])
    worn = Worn(points, shares, ["body", "thigh.R"], ["pelvis", "femur"], ["", ""], ["", ""], np.tile(np.eye(4), (2, 1, 1)), np.array([[[0, 1, 0], [0.5, 1, 0]], [[0, 1, 0], [0, 0, 0]]], dtype=np.float64))
    world = np.tile(np.eye(4), (4, 2, 1, 1))
    for frame in range(4):
        world[frame, 1] = skin.shifted(np.array([0.1 * frame, 0.0, 0.02 * frame]))
    return points, faces, laid, made, worn, world


def self_test() -> None:
    """Dress a made-up tube in four hides, save it, and see the opened scene held up and eight spoiled ones noticed."""
    points, faces, laid, made, worn, world = made_up()
    hides = {"plain": flat("plain", PLAIN, 0.5), "artist": made, "dry": dry(made, "dry"), "leather": leather(made, "leather")}
    known = {"rest": view.blender(points), "bare": np.linspace(0, 1, len(points)), "soft": np.full((len(points), 3), 0.4)}

    def built() -> Any:
        meshes = {look: (covered(mesh_of(f"skin.{look}", points, faces), laid, np.zeros(len(faces)), [hides[look]], **known), np.arange(len(points))) for look in LOOKS}
        eye = points[:8] * 0.1
        bones = {"Eye": (mesh_of("Eye", eye, faces[:8]), eye, "pelvis")}
        return worn_view.stage("animal", worn, world, world, ["pelvis", "femur"], lambda _: shift(0.0, 0.0, 0.1), meshes, dict.fromkeys(LOOKS, INK), bones, {"Eye": INK}, view.group("Animal"), [0, 1, 2, 3], True)

    def wrong(one: Any) -> str | None:
        found = worn_view.failing(worn_view.held_up([one], [0, 1, 3]))
        return found or undressed({look: bpy.data.objects[f"animal.skin.{look}"].data for look in LOOKS}, laid.ravel())

    def spoil_shape() -> None:
        bpy.data.objects["animal.skin.dry"].data.vertices[5].co.x += 0.01

    def spoil_laid() -> None:
        bpy.data.objects["animal.skin.leather"].data.uv_layers[0].data[7].uv.x += 0.1

    def spoil_metal() -> None:
        shader(bpy.data.materials["dry"]).inputs["Metallic"].default_value = 0.1

    def spoil_bare() -> None:
        next(node for node in bpy.data.materials["leather"].node_tree.nodes if node.type == "ATTRIBUTE" and node.attribute_name == "bare").attribute_name = "none"

    def spoil_grain() -> None:
        tree = bpy.data.materials["leather"].node_tree
        tree.links.remove(shader(bpy.data.materials["leather"]).inputs["Normal"].links[0].from_node.inputs[0].links[0])

    def spoil_inward() -> None:
        tree = bpy.data.materials["dry"].node_tree
        tree.links.remove(next(node for node in tree.nodes if node.type == "NORMAL_MAP").inputs["Strength"].links[0])

    def spoil_known() -> None:
        mesh = bpy.data.objects["animal.skin.plain"].data
        mesh.attributes.remove(mesh.attributes["rest"])

    def spoil_eye() -> None:
        bpy.data.objects["animal.Eye"].parent = bpy.data.objects["animal.femur"]

    staged = built()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "made.blend"
        worn_view.saved_and_opened(path)
        why = wrong(staged)
        if why:
            fail(f"a sound scene was refused: {why}")
        spoiled = {}
        for spoil in (spoil_shape, spoil_laid, spoil_metal, spoil_bare, spoil_grain, spoil_inward, spoil_known, spoil_eye):
            bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
            spoil()
            why = wrong(staged)
            if why is None:
                fail(f"nothing was noticed of {spoil.__name__}")
            spoiled[spoil.__name__] = why
    print(json.dumps({"self_test": "ok", "spoiled": spoiled}))


@dataclass(frozen=True)
class Taken:
    """What the skin study's arrays and the refit's study hold that a coloured scene is made from."""

    held: Any
    adult: Any
    worn: Worn
    order: list[str]
    world: np.ndarray
    by: np.ndarray
    out_by: float
    faces: np.ndarray
    # Where each corner of each triangle lies on its picture, and which of the artist's materials the triangle has.
    laid: np.ndarray
    which: np.ndarray
    rows: list[dict[str, Any]]
    artists: list[Any]
    # For each point the colour round it, how far its painted scales are taken off, and how far a part that keeps its own holds it.
    soft: np.ndarray
    bare: np.ndarray
    keep: np.ndarray
    # What hangs on the head beside the skin, and its materials.
    hung: dict[str, tuple[np.ndarray, np.ndarray]]
    coats: dict[str, tuple[np.ndarray, np.ndarray, list[Any]]]


def taken(table_at: Path, worn_at: Path, adult_at: Path, poses_at: Path, study: Path) -> Taken:
    """Read all of that, and leave Blender with the materials and pictures and with nothing in its scene."""
    table = json.loads(table_at.read_text(encoding="utf-8"))
    held, adult, poses = (np.load(path, allow_pickle=False) for path in (worn_at, adult_at, poses_at))
    if str(held["marked"]) != table["source"]["poses"]["sha256_of_matrices"] or str(adult["study_sha256"]) != table["source"]["adult"]["sha256"]:
        fail("the arrays are not the ones the skin study's table was made from")
    worn = Worn(held["points"], held["shares"], *([str(name) for name in held[key]] for key in ("carriers", "follows", "before", "behind")), held["onto"], held["lines"])
    out_by = dict(zip([str(name) for name in held["cases"]], held["out"].tolist(), strict=True))[CASE]
    order = [str(name) for name in poses["segments"]]
    world, by = np.asarray(poses[f"{WALK}.world"], dtype=np.float64), np.asarray(poses[f"{WALK}.by"], dtype=np.float64)
    faces = held["faces"]

    # From the study, which stays as it is on the disk: the pictures, where they lie, the eyes and the tongue.
    bpy.ops.wm.open_mainfile(filepath=str(study), use_scripts=False)
    source = bpy.data.objects[read.SKIN]
    laid, which, corners = pieces(source)
    if len(corners) != len(faces) or (corners != adult["faces"]).any():
        fail("the study's triangles are not in the order the arrays have them")
    rows = scales(source, adult["points"], corners, laid, which)
    artists = list(source.data.materials)
    total, weight = np.zeros((len(worn.points), 3)), np.zeros(len(worn.points))
    for k, material in enumerate(artists):
        mine = which == k
        some, by_some = hide.round_points(len(worn.points), faces[mine], worn.points[faces[mine]], laid[mine], pixels(picture_of(material, "Base Color")))
        total, weight = total + some, weight + by_some
    soft = hide.spread(total / np.maximum(weight, 1e-12)[:, None], faces, LEATHER["spread"])
    bones = [str(name) for name in adult["bones"]]
    keep = adult["shares"][:, [k for k, name in enumerate(bones) if any(part in name for part in KEEP)]].sum(axis=1)
    first, _ = skin.welded(adult["points"], adult["faces"])
    front = float(worn.points[:, 0].max())
    bare = hide.bared(worn.points[:, 0], keep[first], front - HEAD - FADE, FADE)
    rig = bpy.data.objects[read.RIG]
    rig.data.pose_position = "REST"
    body = worn.onto[worn.carriers.index("body")]
    hung, coats = {}, {}
    for thing in list(bpy.data.objects):
        if thing.type == "MESH" and thing.name.startswith(HUNG) and thing.name.endswith(read.SKIN[-4:]):
            at, tris = read.drawn(rig, thing)
            name, there = thing.name.rpartition(".")[0], moved(at, body)
            on, of, _ = pieces(thing)
            hung[name] = (there, tris)
            coats[name] = (on, of, list(thing.data.materials))
    if len(hung) != 5:
        fail(f"{len(hung)} things hang on the head beside its skin, and not two eyes, their two corneas and a tongue")
    for thing in list(bpy.data.objects):
        bpy.data.objects.remove(thing)
    for group in list(bpy.data.collections):
        bpy.data.collections.remove(group)
    return Taken(held, adult, worn, order, world, by, out_by, faces, laid, which, rows, artists, soft, bare, keep[first], hung, coats)


def cleared(coats: Mapping[str, tuple[Any, Any, Sequence[Any]]]) -> None:
    """The cornea is a clear film with a shine. Drawn white, as it came, it clouds the eye."""
    for name, (_, _, materials) in coats.items():
        if name.startswith("Cornea"):
            shader(materials[0]).inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)


def unburdened() -> None:
    """Drop whatever the study had that nothing in the scene uses."""
    for unused in (bpy.data.meshes, bpy.data.armatures, bpy.data.actions, bpy.data.materials, bpy.data.images):
        for one in list(unused):
            if not one.users:
                unused.remove(one)


def main() -> None:
    args = arguments()
    if args.self_test:
        self_test()
        return
    if args.frames_of:
        frames_of(args.frames_of, args.blend, args.out)
        return
    got = taken(args.table, args.worn, args.adult, args.poses, args.study)
    held, adult, worn, order, world, by, out_by, faces, laid, which = got.held, got.adult, got.worn, got.order, got.world, got.by, got.out_by, got.faces, got.laid, got.which
    artists, hung, coats, bare, count = got.artists, got.hung, got.coats, got.bare, len(world)
    scene = bpy.context.scene
    scene.name = "Walk"
    scene.frame_start, scene.frame_end, scene.render.fps = 1, count, FPS
    outside(scene)
    cleared(coats)
    plain = flat("plain", PLAIN, 0.5)
    hides = {"plain": [plain] * len(artists), "artist": artists, "dry": [dry(one, f"dry {one.name}") for one in artists], "leather": [leather(one, f"leather {one.name}") for one in artists]}
    known = {"rest": view.blender(worn.points), "bare": bare, "soft": got.soft}
    whole = np.arange(len(worn.points))
    meshes = {look: (covered(mesh_of(f"skin.{look}", worn.points, faces), laid, which, hides[look], **known), whole) for look in LOOKS}
    beside = {name: (covered(mesh_of(name, there, tris), *coats[name]), there, PELVIS) for name, (there, tris) in hung.items()}
    place = shift(0.0, 0.0, -UNDER)
    staged = worn_view.stage("animal", worn, held[f"{CASE}.carried"], worn_view.set_out(world, order, out_by), order, lambda _: place, meshes, dict.fromkeys(LOOKS, INK), beside, dict.fromkeys(beside, INK), view.group("Animal"), list(range(count)), True)

    def at(frame: int) -> np.ndarray:
        return staged.wanted(frame)

    # The film's camera keeps beside the hips; the still ones stand by the flank, the head and the foot.
    still = at(STILL)
    hips = float(world[STILL, order.index("femur"), 0, 3])
    top, nose = float(still[:, 2].max()), float(still[:, 0].max())
    foot = still[np.asarray(got.keep > 0.5) & (still[:, 1] < 0) & (still[:, 2] < 0.6)].mean(axis=0)
    beside_it = camera("Beside", (hips - 0.6, 0.0, top / 2 - 0.05), (hips + AHEAD, -17.0, top / 2 + 0.8), 48.0)
    for frame in range(count):
        beside_it.location.x = hips + AHEAD + float(by[frame][0] - by[STILL][0])
        beside_it.keyframe_insert(data_path="location", frame=frame + 1)
    camera("Flank", (hips + 1.0, 0.0, 2.6), (hips + 1.7, -5.2, 2.95), 50.0)
    camera("Head", (nose - 0.95, 0.0, top - 0.72), (nose + 0.6, -4.2, top - 0.25), 50.0)
    camera("Foot", (foot[0] + 0.05, foot[1], 0.45), (foot[0] + 1.2, foot[1] - 3.0, 1.0), 50.0)

    unburdened()
    worn_view.saved_and_opened(args.blend)
    scene = bpy.context.scene
    found = worn_view.held_up([staged], sorted({0, STILL, count // 2, count - 1}))
    why = worn_view.failing(found) or undressed({look: bpy.data.objects[f"animal.skin.{look}"].data for look in LOOKS}, laid.ravel())
    if why or scene.frame_end != count:
        fail(f"opened again, {why or 'the scene has not the walk\'s frames'}")

    args.out.mkdir(parents=True, exist_ok=True)
    title = "The walking adult in three skins"
    paper = film_paper(args.out, title)
    scene.frame_set(STILL + 1)
    shown = [drawn(args.out / f"beside-{look}.png", look, "Beside", PANEL) for look, _ in FILMED]
    wide, tall = NEAR_PX
    near_size = (3 * wide + 100, 3 * (tall + 60) + 230)
    said = [("The adult's skin from near by", 30, 66, 50, INK, "LEFT"), (f"The same pose, frame {STILL + 1} of {count}, in the same light. The leathery hide keeps the artist's scales on the head, hands and feet, from which the fossil patches do not come.", 30, 112, 25, SOFT, "LEFT")]
    said += [(says, 30, 172 + (tall + 60) * k, 32, INK, "LEFT") for k, (_, says) in enumerate(NEARER)]
    said += [(credit, 30, near_size[1] - 40 + 27 * k, 20, SOFT, "LEFT") for k, credit in enumerate(CREDITS)]
    near = []
    for k, (look, _) in enumerate(NEARER):
        for j, by_camera in enumerate(("Flank", "Head", "Foot")):
            near.append((("-i", drawn(args.out / f"{by_camera.lower()}-{look}.png", look, by_camera, NEAR_PX)), 30 + j * (wide + 20), 186 + (tall + 60) * k))
    near_paper = sheet(args.out / "paper-near.png", near_size, said)
    pictures = {"walk": (paper, [(("-i", path), 0, FIRST + PITCH * k) for k, path in enumerate(shown)]), "near": (near_paper, near)}
    for name, (under, placed) in pictures.items():
        laid_out(under, placed, args.out / f"{name}.png", "-frames:v", "1")
        if args.publish:
            as_webp(args.out / f"{name}.png", args.publish / f"{name}.webp")
    told = {
        "about": "how the adult's skin was coloured in this study, and how large its painted scales are on the animal beside those of the fossils. Of each of the skin's two"
        " materials: how much skin it covers, how wide a texel of its colours is on half of that skin or less, how far apart the painted marks lie at a tenth, half and nine"
        " tenths of the places asked, its roughness and its share of metal as the artist made them, and the share of it whose relief picture points into the skin",
        "version": "bones-v17",
        "blender": bpy.app.version_string,
        "walk": {"name": WALK, "frames": count, "each_leg_out_m": out_by, "still_frame": STILL + 1},
        "source": {"adult_sha256": str(adult["study_sha256"]), "poses_sha256_of_matrices": str(held["marked"])},
        "fossil": FOSSIL,
        "artist": got.rows,
        "dry": DRY,
        "leather": {**LEATHER, "head_m": HEAD, "fade_m": FADE, "keeps": list(KEEP), "bared_share": float((bare[faces].mean(axis=1) * hide.areas(worn.points[faces])).sum() / hide.areas(worn.points[faces]).sum())},
        "reopened": {**found, "skin_m": float(f"{found['skin_m']:.2g}"), "bones_m": float(f"{found['bones_m']:.2g}")},
    }
    if args.publish:
        (args.publish / "hide.json").write_text(json.dumps(six(told), indent=2) + "\n", encoding="utf-8")
    if args.film:
        asked = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blend", str(args.blend), "--out", str(args.out)]
        working = [subprocess.Popen([*asked, "--frames-of", look], stdout=subprocess.DEVNULL) for look, _ in FILMED]
        if sum(abs(one.wait()) for one in working):
            fail("a Blender stopped before its frames were drawn")
        films = [(("-framerate", FPS, "-start_number", 1, "-i", args.out / "frames" / look / "%04d.png"), 0, FIRST + PITCH * k) for k, (look, _) in enumerate(FILMED)]
        laid_out(paper, films, args.out / "hide.mp4", "-frames:v", count, "-r", FPS, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21")
    print(json.dumps(six({key: told[key] for key in ("artist", "leather", "reopened")})))


if __name__ == "__main__":
    main()
