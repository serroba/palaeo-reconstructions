"""Build a body study in Blender from the plan `tools/bodyvolume/study.py` wrote.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tools/body_study.py -- --animal Tyrannosaurus

The study holds the published bone hulls, one closed solid of rings round
each body region, and a readout of every solid's volume that Blender works
out again whenever a solid changes. Each shape of the plan is a shape key
with its own frame: frame 1 is the bones alone. The readout is made of
geometry nodes, so it needs no script and stays live in a file opened with
scripts disabled.

The file is saved, opened again and measured. The run fails unless every
reopened solid is closed and holds the plan's volume on every frame, and the
readout shows the same numbers. The solids of both sides are also merged
into one, to measure how much of the total is counted twice where they pass
through one another. Then matched views of every frame are rendered, and
one solid is scaled, slid half way to the next shape and reshaped, to see
that the readout follows each change.
`--sample` builds a small made-up plan instead, which needs no published
data.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# NumPy alone. Blender's Python has no SciPy, which the planning modules need.
from bodyvolume import sample, surface

VERSION = "envelope-v1"
REGION_NAMES = {"Humeral": "Upper arm", "MT": "Metatarsus", "Pes": "Foot"}
# The first shape, then the others in turn. A plan with more shapes than
# colours is refused.
SKIN = (
    (0.30, 0.52, 0.50, 0.42),
    (0.145, 0.49, 0.878, 0.40),
    (0.957, 0.447, 0.188, 0.40),
)
BONE = (0.52, 0.50, 0.46, 1.0)
INK = (0.04, 0.05, 0.06, 1.0)
FAINT = (0.36, 0.38, 0.40, 1.0)
PAPER = (1.0, 1.0, 1.0)
# The length of the skeleton this layout was drawn for, in metres. The board
# and the margins are sized in proportion to the animal's own length.
DRAWN_FOR = 11.52
WIDTH = 1600
# How closely the reopened file must agree with the plan. Blender keeps
# coordinates and node values in single precision.
MESH_CLOSE = 2e-5
READOUT_CLOSE = 1e-4
# Two of Blender's ways to merge solids into one. The merged volume is kept
# only where they agree this closely.
MERGERS = ("EXACT", "MANIFOLD")
MERGED_CLOSE = 5e-3


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--animal", default="Tyrannosaurus")
    parser.add_argument("--out", type=Path, help="folder for the numbers and views")
    parser.add_argument("--build", type=Path, help="folder with the plan")
    parser.add_argument("--no-views", action="store_true", help="measure only")
    parser.add_argument(
        "--sample", action="store_true", help="build a made-up plan instead"
    )
    own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(own)


def turned(points):
    """Dataset axes to Blender's: X fore and aft, Y across, Z up."""
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


args = arguments()
if args.sample:
    plan, arrays = sample.plan()
    made = args.build or ROOT / "build" / "body-volume" / "sample"
    out = args.out or made
else:
    lower = args.animal.lower()
    made = args.build or ROOT / "build" / "body-volume" / lower / VERSION
    out = args.out or ROOT / "docs" / "body-volume" / lower / VERSION
    plan = json.loads((made / "plan.json").read_text(encoding="utf-8"))
    arrays = np.load(made / "plan.npz", allow_pickle=False)
animal = plan["animal"]
shapes = plan["shapes"]
first = shapes[0]
titles = plan["titles"]
regions = plan["regions"]
if len(shapes) > len(SKIN):
    raise SystemExit(
        f"this study has colours for {len(SKIN)} shapes, not {len(shapes)}"
    )
colour_of = dict(zip(shapes, SKIN, strict=False))
shown_as = {name: REGION_NAMES.get(name, name) for name in regions}


def bones_of(name, shape=first):
    """Every piece of a region's published hulls as one set of points and faces."""
    points, faces, offset = [], [], 0
    for count in range(1, regions[name]["pieces"] + 1):
        corners = arrays[f"bone.{name}.{count}.{shape}"]
        points.append(corners)
        faces += (arrays[f"bone.{name}.{count}.faces"] + offset).tolist()
        offset += len(corners)
    return np.vstack(points), faces


def faces_of(name):
    """The faces of a region's solid: ring to ring and two caps, or plain triangles."""
    if f"skin.{name}.triangles" in arrays:
        return arrays[f"skin.{name}.triangles"].tolist()
    return arrays[f"skin.{name}.sides"].tolist() + arrays[f"skin.{name}.caps"].tolist()


# Where everything lies, both sides of the animal, in Blender's axes.
everything = turned(
    np.vstack(
        [arrays[f"skin.{name}.{shape}"] for name in regions for shape in shapes]
        + [bones_of(name)[0] for name in regions]
    )
)
low, high = everything.min(axis=0), everything.max(axis=0)
low[1], high[1] = -max(abs(low[1]), abs(high[1])), max(abs(low[1]), abs(high[1]))
unit = float(high[0] - low[0]) / DRAWN_FOR

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = f"{animal} body study"
scene.unit_settings.system = "METRIC"
scene.frame_start, scene.frame_end = 1, len(shapes)
scene.render.fps = 1
for frame, shape in enumerate(shapes, start=1):
    scene.timeline_markers.new(titles[shape], frame=frame)


def group(name, shown=True):
    made_here = bpy.data.collections.new(name)
    scene.collection.children.link(made_here)
    made_here.hide_viewport = made_here.hide_render = not shown
    return made_here


def mesh(name, points, faces, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points.tolist(), [], [tuple(face) for face in faces])
    data.update()
    if smooth:
        # The faces from ring to ring. The two flat caps stay flat.
        data.polygons.foreach_set("use_smooth", [len(face) == 4 for face in faces])
    return data


def placed(name, data, into, colour, at=(0.0, 0.0, 0.0), other_side=False):
    made_here = bpy.data.objects.new(name, data)
    into.objects.link(made_here)
    made_here.color = colour
    made_here.location = (at[0], -at[1], at[2]) if other_side else at
    if other_side:
        made_here.scale = (1, -1, 1)
    return made_here


def tinted(thing):
    """A solid takes each shape's colour on that shape's frame."""
    for frame, shape in enumerate(shapes, start=1):
        thing.color = colour_of[shape]
        thing.keyframe_insert("color", frame=frame)


# The published hulls, and each of them widened as the published rule widens it.
for shape in shapes:
    title = (
        "Bones · published hulls"
        if shape == first
        else f"Published rule · {titles[shape].lower()}"
    )
    into = group(title, shown=shape == first)
    colour = BONE if shape == first else (*colour_of[shape][:3], 0.3)
    for name, about in regions.items():
        points, faces = bones_of(name, shape)
        label = (
            f"{shown_as[name]} · {'bones' if shape == first else titles[shape].lower()}"
        )
        data = mesh(label, turned(points), faces)
        placed(label, data, into, colour)
        if about["copies"] == 2:
            placed(label + " · other side", data, into, colour, other_side=True)

# One closed solid for each region, with a shape key for each later shape.
# A solid's own origin is the middle of its bones, so its coordinates stay
# small and single precision loses little.
solids_group = group("Solids · one for each region")
solids, both_sides = {}, []
for name, about in regions.items():
    spread = turned(bones_of(name)[0])
    origin = (spread.min(axis=0) + spread.max(axis=0)) / 2
    faces = faces_of(name)
    lofted = about["lofted_along"] is not None
    data = mesh(
        shown_as[name], turned(arrays[f"skin.{name}.{first}"]) - origin, faces, lofted
    )
    thing = placed(shown_as[name], data, solids_group, SKIN[0], tuple(origin))
    thing.shape_key_add(name=titles[first])
    for own, shape in enumerate(shapes[1:], start=2):
        key = thing.shape_key_add(name=titles[shape], from_mix=False)
        moved = turned(arrays[f"skin.{name}.{shape}"]) - origin
        key.data.foreach_set("co", moved.astype("f").ravel())
        for frame in range(1, len(shapes) + 1):
            key.value = 1.0 if frame == own else 0.0
            key.keyframe_insert("value", frame=frame)
    tinted(thing)
    solids[name] = thing
    both_sides.append(thing)
    if about["copies"] == 2:
        other = placed(
            thing.name + " · other side",
            data,
            solids_group,
            SKIN[0],
            tuple(origin),
            True,
        )
        tinted(other)
        both_sides.append(other)


def socket(sockets, name):
    """The socket of that name that the node's present settings switch on."""
    return next(s for s in sockets if s.name == name and s.enabled)


def volume_nodes():
    """A node group that reads the volume inside a closed surface.

    Each triangle adds a third of its area times how far its centre lies
    from the object's origin along the way the triangle faces. That is the
    pyramid the triangle makes with the origin, and on a closed surface the
    pyramids add up to the volume inside.
    """
    tree = bpy.data.node_groups.new("Volume inside", "GeometryNodeTree")
    tree.interface.new_socket(
        "Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    tree.interface.new_socket("Volume", in_out="OUTPUT", socket_type="NodeSocketFloat")
    new, link = tree.nodes.new, tree.links.new
    enter, leave = new("NodeGroupInput"), new("NodeGroupOutput")
    cut = new("GeometryNodeTriangulate")
    # Split each four-sided face from its first corner, as the plan does.
    cut.inputs["Quad Method"].default_value = "Fixed"
    link(enter.outputs["Geometry"], cut.inputs["Mesh"])
    outward = new("ShaderNodeVectorMath")
    outward.operation = "DOT_PRODUCT"
    link(new("GeometryNodeInputPosition").outputs["Position"], outward.inputs[0])
    link(new("GeometryNodeInputNormal").outputs["True Normal"], outward.inputs[1])
    by_area = new("ShaderNodeMath")
    by_area.operation = "MULTIPLY"
    link(outward.outputs["Value"], by_area.inputs[0])
    link(new("GeometryNodeInputMeshFaceArea").outputs["Area"], by_area.inputs[1])
    third = new("ShaderNodeMath")
    third.operation = "DIVIDE"
    link(by_area.outputs["Value"], third.inputs[0])
    third.inputs[1].default_value = 3.0
    total = new("GeometryNodeAttributeStatistic")
    total.data_type, total.domain = "FLOAT", "FACE"
    link(cut.outputs["Mesh"], total.inputs["Geometry"])
    link(third.outputs["Value"], socket(total.inputs, "Attribute"))
    link(socket(total.outputs, "Sum"), leave.inputs["Volume"])
    return tree


def solid_nodes(inside):
    """A node group that reads the volume one solid object holds now.

    The mesh is measured in the object's own space, where its coordinates
    are small. A solid scaled as a whole object holds that volume times its
    three scales, whatever their signs.
    """
    tree = bpy.data.node_groups.new("Volume of a solid", "GeometryNodeTree")
    tree.interface.new_socket("Object", in_out="INPUT", socket_type="NodeSocketObject")
    tree.interface.new_socket("Volume", in_out="OUTPUT", socket_type="NodeSocketFloat")
    new, link = tree.nodes.new, tree.links.new
    read = new("GeometryNodeObjectInfo")
    link(new("NodeGroupInput").outputs["Object"], read.inputs["Object"])
    measure = new("GeometryNodeGroup")
    measure.node_tree = inside
    link(read.outputs["Geometry"], measure.inputs["Geometry"])
    each = new("ShaderNodeSeparateXYZ")
    link(read.outputs["Scale"], each.inputs["Vector"])
    scaled = measure.outputs["Volume"]
    for axis in "XYZ":
        by = new("ShaderNodeMath")
        by.operation = "MULTIPLY"
        link(scaled, by.inputs[0])
        link(each.outputs[axis], by.inputs[1])
        scaled = by.outputs["Value"]
    positive = new("ShaderNodeMath")
    positive.operation = "ABSOLUTE"
    link(scaled, positive.inputs[0])
    link(positive.outputs["Value"], new("NodeGroupOutput").inputs["Volume"])
    return tree


VOLUME = volume_nodes()
SOLID = solid_nodes(VOLUME)
board = group("Readout · worked out again whenever a solid changes")
upright = (math.pi / 2, 0.0, 0.0)


def words(text, x, z, size, align="LEFT", colour=FAINT):
    curve = bpy.data.curves.new(text, "FONT")
    curve.body, curve.size, curve.align_x = text, size, align
    made_here = bpy.data.objects.new(text, curve)
    board.objects.link(made_here)
    made_here.location, made_here.rotation_euler = (x, 0.0, z), upright
    made_here.color = colour
    return made_here


def live(name, things, x, z, size):
    """A number drawn by geometry nodes: the volume of some solids, read now."""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket(
        "Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    new, link = tree.nodes.new, tree.links.new
    total = None
    for thing in things:
        measure = new("GeometryNodeGroup")
        measure.node_tree = SOLID
        measure.inputs["Object"].default_value = thing
        if total is None:
            total = measure.outputs["Volume"]
        else:
            both = new("ShaderNodeMath")
            both.operation = "ADD"
            link(total, both.inputs[0])
            link(measure.outputs["Volume"], both.inputs[1])
            total = both.outputs["Value"]
    text = new("FunctionNodeValueToString")
    link(total, text.inputs["Value"])
    text.inputs["Decimals"].default_value = 4
    drawn = new("GeometryNodeStringToCurves")
    link(text.outputs["String"], drawn.inputs["String"])
    drawn.inputs["Size"].default_value = size
    drawn.inputs["Align X"].default_value = "Right"
    real = new("GeometryNodeRealizeInstances")
    link(drawn.outputs["Curve Instances"], real.inputs["Geometry"])
    filled = new("GeometryNodeFillCurve")
    link(real.outputs["Geometry"], filled.inputs["Curve"])
    # The number itself, kept on the drawn figures so that it can be read back.
    kept = new("GeometryNodeStoreNamedAttribute")
    kept.data_type, kept.domain = "FLOAT", "POINT"
    kept.inputs["Name"].default_value = "volume"
    link(filled.outputs["Mesh"], kept.inputs["Geometry"])
    link(total, socket(kept.inputs, "Value"))
    link(kept.outputs["Geometry"], new("NodeGroupOutput").inputs["Geometry"])
    made_here = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    board.objects.link(made_here)
    made_here.modifiers.new("Volume now", "NODES").node_group = tree
    made_here.location, made_here.rotation_euler = (x, 0.0, z), upright
    made_here.color = INK
    return made_here


# The board stands under the animal: a column for each region, the live row
# first, then the plan's own numbers to read it against.
size, pitch = 0.19 * unit, 0.36 * unit
left, top = float(low[0]), float(low[2]) - 0.75 * unit
first_column, column = 2.3 * unit, 0.8 * unit
WHOLE = "Whole body"
rows = [
    ("Now", INK, None, None),
    (
        "Published hulls",
        FAINT,
        lambda name: regions[name]["hull"],
        plan["hull_whole_body"],
    ),
    *[
        (
            titles[shape] + (" · these solids" if shape == first else ""),
            FAINT,
            lambda name, shape=shape: regions[name]["volume"][shape],
            plan["whole_body"][shape],
        )
        for shape in shapes
    ],
]
words(
    f"{animal} · volume in cubic metres · a limb column is one side,"
    " the whole body counts both",
    left,
    top + pitch,
    0.15 * unit,
)
readouts = {}
for at, name in enumerate([*regions, WHOLE]):
    right = left + first_column + (at + 1) * column
    words(shown_as.get(name, name), right, top, 0.13 * unit, "RIGHT")
    for row, (title, colour, value, whole) in enumerate(rows, start=1):
        z = top - row * pitch
        if at == 0:
            words(title, left, z, size * 0.9, "LEFT", colour)
        if value is None:
            readouts[name] = live(
                f"Now · {shown_as.get(name, name)}",
                [solids[name]] if name in regions else both_sides,
                right,
                z,
                size,
            )
        else:
            number = value(name) if name in regions else whole
            words(f"{number:.4f}", right, z, size, "RIGHT", colour)
bottom = top - len(rows) * pitch
board_right = left + first_column + (len(regions) + 1) * column

studio = group("Studio")
margin = 0.3 * unit


def camera(name, towards, frame_low, frame_high):
    """An orthographic camera that looks along `towards` and frames a box."""
    towards = Vector(towards).normalized()
    made_here = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    studio.objects.link(made_here)
    made_here.data.type = "ORTHO"
    made_here.rotation_euler = (-towards).to_track_quat("Z", "Y").to_euler()
    turn = made_here.rotation_euler.to_matrix()
    side, up = turn @ Vector((1, 0, 0)), turn @ Vector((0, 1, 0))
    corners = [
        Vector((x, y, z))
        for x in (frame_low[0], frame_high[0])
        for y in (frame_low[1], frame_high[1])
        for z in (frame_low[2], frame_high[2])
    ]
    across = [c.dot(side) for c in corners]
    upward = [c.dot(up) for c in corners]
    away = [c.dot(towards) for c in corners]
    wide = max(across) - min(across) + 2 * margin
    tall = max(upward) - min(upward) + 2 * margin
    made_here.location = (
        side * (max(across) + min(across)) / 2
        + up * (max(upward) + min(upward)) / 2
        + towards * (min(away) - 30 * unit)
    )
    made_here.data.ortho_scale = max(wide, tall)
    made_here.data.clip_start, made_here.data.clip_end = 0.1 * unit, 200 * unit
    made_here["picture"] = (WIDTH, round(WIDTH * tall / wide))
    return made_here


cameras = {
    "side": camera(
        "Side, with the readout",
        (0, 1, 0),
        (low[0], low[1], bottom - pitch),
        (max(high[0], board_right), high[1], high[2]),
    ),
    "above": camera("From above", (0, 0, -1), low, high),
    "quarter": camera(
        "Three-quarter",
        (
            -math.sin(math.radians(32)),
            math.cos(math.radians(32)),
            -math.tan(math.radians(16)),
        ),
        low,
        high,
    ),
}
scene.camera = cameras["side"]
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "OBJECT"
scene.display.shading.show_shadows = False
scene.display.shading.show_cavity = True
scene.world = bpy.data.worlds.new("Paper")
scene.world.color = PAPER
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 90
scene.render.resolution_percentage = 100
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.shading.type = "SOLID"
            view.shading.color_type = "OBJECT"
            view.region_3d.view_perspective = "CAMERA"
bpy.data.texts.new("Study notes").write(
    "\n".join(
        [
            f"{animal} body study, {plan['version']}.",
            "",
            "Frames: "
            + ", ".join(f"{i} {titles[s]}" for i, s in enumerate(shapes, 1))
            + ".",
            "Each region of the body is its own closed solid, and each frame is",
            "a shape key on it. The row 'Now' on the board is geometry nodes",
            "reading every solid's volume as it is at this moment, so it follows",
            "the frame, a shape key slider or an edit.",
            "",
            "To scale a whole solid: select it and press S. To try a shape in",
            "between: select a solid, open Object Data > Shape Keys and move a",
            "slider. To reshape by hand: in that list click the shape of the",
            "frame you are on, press Tab, Alt-click an edge that runs round the",
            "solid to select a ring, then press S to scale it. The readout stays",
            "right for any shape as long as the solid stays closed.",
            "",
            "A limb column is the solid of one side. Whole body adds every solid",
            "of both sides, and counts solids that pass through one another in",
            "full, as the published method does. The two sides of a limb share",
            "one mesh, so a reshaped ring changes both. Scaling a whole solid",
            "changes that side alone.",
            "",
            "Frames 1 to 3 set the sliders again whenever the frame changes. Save",
            "a shape of your own under another file name: building the study",
            "again writes this file afresh.",
            "",
            "The hidden collections hold the published hulls widened as the",
            "published rule widens them, for comparison.",
            "",
            "Bone hulls adapted from Dempsey (2025), Dinosaur Convex Hull Volumes,",
            "Figshare 27283401 version 2, CC BY 4.0. Factors computed from",
            "Macaulay et al. (2023), CC BY 4.0. Rings, solids and readout by",
            "Palaeo Reconstructions. No specialist has reviewed this study.",
        ]
        if not args.sample
        else [
            "A made-up sample that checks the body study builder.",
            "Nothing in it is an animal or comes from a dataset.",
        ]
    )
    + "\n"
)
scene.frame_set(1)
made.mkdir(parents=True, exist_ok=True)
path = str((made / f"{animal.lower().replace(' ', '-')}-body-study.blend").resolve())
bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)

# Opening a file drops every object this script holds, so keep their names.
solids = {name: thing.name for name, thing in solids.items()}
solids_group, VOLUME = solids_group.name, VOLUME.name
readouts = {name: thing.name for name, thing in readouts.items()}
cameras = {view: (eye.name, tuple(eye["picture"])) for view, eye in cameras.items()}
board = board.name

# Open the saved file again, with scripts off, and measure what is in it.
bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
scene = bpy.context.scene


def read(thing, depsgraph):
    """Points and faces of an object as Blender now shows it, in its own space."""
    data = thing.evaluated_get(depsgraph).data
    points = np.empty(len(data.vertices) * 3, "f")
    data.vertices.foreach_get("co", points)
    return points.reshape(-1, 3).astype(float), [
        tuple(f.vertices) for f in data.polygons
    ]


def showing(thing, depsgraph):
    """The number a readout object is showing."""
    data = thing.evaluated_get(depsgraph).data
    values = np.empty(len(data.vertices), "f")
    data.attributes["volume"].data.foreach_get("value", values)
    if len(values) == 0 or float(np.ptp(values)) != 0.0:
        raise SystemExit(f"{thing.name} shows no single number")
    return float(values[0])


def merging(solver):
    """An object that merges every solid of both sides into one and measures it.

    It is made in the reopened file and is never saved.
    """
    tree = bpy.data.node_groups.new(f"Merged · {solver}", "GeometryNodeTree")
    tree.interface.new_socket(
        "Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    new, link = tree.nodes.new, tree.links.new
    merge = new("GeometryNodeMeshBoolean")
    merge.operation, merge.solver = "UNION", solver
    for thing in bpy.data.collections[solids_group].objects:
        read = new("GeometryNodeObjectInfo")
        read.transform_space = "RELATIVE"
        read.inputs["Object"].default_value = thing
        source = read.outputs["Geometry"]
        if thing.matrix_world.determinant() < 0:
            # The other side's copy is a reflection, which turns it inside out.
            flip = new("GeometryNodeFlipFaces")
            link(source, flip.inputs["Mesh"])
            source = flip.outputs["Mesh"]
        link(source, merge.inputs["Mesh 2"])
    measure = new("GeometryNodeGroup")
    measure.node_tree = bpy.data.node_groups[VOLUME]
    link(merge.outputs["Mesh"], measure.inputs["Geometry"])
    kept = new("GeometryNodeStoreNamedAttribute")
    kept.data_type, kept.domain = "FLOAT", "POINT"
    kept.inputs["Name"].default_value = "volume"
    link(merge.outputs["Mesh"], kept.inputs["Geometry"])
    link(measure.outputs["Volume"], socket(kept.inputs, "Value"))
    link(kept.outputs["Geometry"], new("NodeGroupOutput").inputs["Geometry"])
    made_here = bpy.data.objects.new(tree.name, bpy.data.meshes.new(tree.name))
    scene.collection.objects.link(made_here)
    made_here.modifiers.new("Merged", "NODES").node_group = tree
    return made_here.name


def merged(depsgraph, whole, largest):
    """Volume of every solid merged into one, or None if it could not be trusted.

    Both ways of merging must agree, and the answer must lie between the
    largest single solid and the sum of them all.
    """
    values = []
    for thing in mergers:
        data = bpy.data.objects[thing].evaluated_get(depsgraph).data
        if not len(data.vertices) or "volume" not in data.attributes:
            return None, None
        values.append(data.attributes["volume"].data[0].value)
    apart = max(values) / min(values) - 1 if min(values) > 0 else math.inf
    trusted = apart <= MERGED_CLOSE and largest * (1 - MERGED_CLOSE) <= values[
        0
    ] <= whole * (1 + MERGED_CLOSE)
    return (values[0] if trusted else None), apart


mergers = [merging(solver) for solver in MERGERS]
checked = {"blender": bpy.app.version_string, "frames": {}}
mesh_off = readout_off = 0.0
for frame, shape in enumerate(shapes, start=1):
    scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    found = {}
    for name, thing in solids.items():
        points, faces = read(bpy.data.objects[thing], depsgraph)
        if not surface.closed(faces):
            raise SystemExit(f"{thing} is not a closed surface on frame {frame}")
        found[name] = surface.enclosed(points, faces)
    whole = sum(regions[name]["copies"] * volume for name, volume in found.items())
    seen = {
        name: showing(bpy.data.objects[thing], depsgraph)
        for name, thing in readouts.items()
    }
    for name, volume in found.items():
        want = regions[name]["volume"][shape]
        mesh_off = max(mesh_off, abs(volume / want - 1))
        readout_off = max(readout_off, abs(seen[name] / want - 1))
    mesh_off = max(mesh_off, abs(whole / plan["whole_body"][shape] - 1))
    readout_off = max(readout_off, abs(seen[WHOLE] / plan["whole_body"][shape] - 1))
    as_one, apart = merged(depsgraph, whole, max(found.values()))
    checked["frames"][shape] = {
        "frame": frame,
        "title": titles[shape],
        "whole_body": whole,
        "readout_whole_body": seen[WHOLE],
        "merged_whole_body": as_one,
        "merged_two_ways_differ_by": apart,
        "regions": found,
        "readout": {name: value for name, value in seen.items() if name != WHOLE},
    }
checked["largest_difference_from_plan"] = mesh_off
checked["largest_readout_difference"] = readout_off
print(f"reopened solids against the plan: {mesh_off:.2e}; readout: {readout_off:.2e}")
for shape, about in checked["frames"].items():
    as_one = about["merged_whole_body"]
    print(
        f"  {titles[shape]}: {about['whole_body']:.4f} m3 summed, "
        + (
            f"{as_one:.4f} m3 merged into one"
            if as_one
            else "merged volume not trusted"
        )
    )
if mesh_off > MESH_CLOSE or readout_off > READOUT_CLOSE:
    raise SystemExit("the reopened study does not hold the plan's volumes")

# A merging object would redo its work for every picture, so they go first.
for thing in mergers:
    bpy.data.objects.remove(bpy.data.objects[thing])
out.mkdir(parents=True, exist_ok=True)
if not args.no_views:
    for view, (eye, picture) in cameras.items():
        scene.camera = bpy.data.objects[eye]
        scene.render.resolution_x, scene.render.resolution_y = picture
        bpy.data.collections[board].hide_render = view != "side"
        for frame, shape in enumerate(shapes, start=1):
            scene.frame_set(frame)
            scene.render.filepath = str(out / f"{view}-{frame}-{shape}.png")
            bpy.ops.render.render(write_still=True)

# Does the readout follow a change made by hand? Three trials on one solid of
# the reopened file, which is not saved again. A limb is tried where there is
# one, because its whole solid belongs to one side and its mesh to both.
scene.frame_set(1)
lofted = [name for name in regions if regions[name]["lofted_along"] is not None]
paired = [name for name in lofted if regions[name]["copies"] == 2]
tried = max(paired or lofted, key=lambda name: regions[name]["volume"][first])
thing = bpy.data.objects[solids[tried]]
held, sides = regions[tried]["volume"][first], regions[tried]["copies"]
keys = thing.data.shape_keys.key_blocks
trials, hand_off = {}, 0.0


def trial(title, expected, counted):
    """Record what the readout shows against what the change should give."""
    global hand_off
    depsgraph = bpy.context.evaluated_depsgraph_get()
    whole = plan["whole_body"][first] + counted * (expected - held)
    shown = showing(bpy.data.objects[readouts[tried]], depsgraph)
    shown_whole = showing(bpy.data.objects[readouts[WHOLE]], depsgraph)
    hand_off = max(hand_off, abs(shown / expected - 1), abs(shown_whole / whole - 1))
    trials[title] = {
        "expected": expected,
        "shown": shown,
        "expected_whole_body": whole,
        "shown_whole_body": shown_whole,
    }


thing.scale = (1.0, 1.1, 1.2)
trial("whole_solid_scaled", held * 1.1 * 1.2, 1)
thing.scale = (1.0, 1.0, 1.0)
if len(shapes) > 1:
    slider = keys[titles[shapes[1]]]
    wider = math.sqrt(regions[tried]["volume"][shapes[1]] / held)
    slider.value = 0.5
    trial("slider_half_way", held * ((1 + wider) / 2) ** 2, sides)
    slider.value = 0.0
basis = np.empty(len(keys[0].data) * 3, "f")
keys[0].data.foreach_get("co", basis)
keys[0].data.foreach_set("co", basis * 1.1)
thing.data.update_tag()
trial("mesh_reshaped", held * 1.1**3, sides)
keys[0].data.foreach_set("co", basis)
thing.data.update_tag()
trial("put_back", held, sides)
checked["followed_by_hand"] = {
    "solid": tried,
    "trials": trials,
    "largest_difference": hand_off,
}
print(f"readout after changes made by hand to {tried}: {hand_off:.2e}")
if hand_off > READOUT_CLOSE:
    raise SystemExit("the readout does not follow a change made by hand")


def rounded(value):
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    return value


(out / "checked.json").write_text(
    json.dumps(rounded(checked), indent=1) + "\n", encoding="utf-8"
)
print("study:", path)
