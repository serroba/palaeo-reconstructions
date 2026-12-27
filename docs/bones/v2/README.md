# Bones V2 · The published leg is now a Blender armature of 13 bones turned by the joint file's own 18 coordinates, and in the saved file every corner of every bone lies within 1.2 micrometres of where the joint file puts it at 409 poses

27 December 2026 · One published model of a pelvis and hind legs · Blender 5.2.3 LTS · Built under `build/`, nothing fitted, nothing published · Specialist review pending

[The table](rig.json) · [Bones V3: this armature stood on two planted feet](../v3/README.md) · [Bones V1: what the deposits hold and where the leg's joints are](../v1/README.md) · [First refit: the rule the refits take their joints from](../../../species/tyrannosaurus-rex/reviews/refit-v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — The adult moves on an artist's rig of 84 bones, and no verified anatomical skeleton lies under it. [Bones V1](../v1/README.md) read a published model of the pelvis and hind legs of one Tyrannosaurus and found where its authors put each joint, about which axes each turns and through what range. Can that model be built as a Blender armature that moves exactly as its joint file says: the same centres, the same axes, the same order of turns, the same named coordinates and the same ranges?

**Result** — Yes, for this model. The armature has 13 bones, one for each segment of the joint file, hung from the pelvis. The head of each bone is the centre of the joint it hangs by. 18 numbers on the armature, named as the file names its coordinates, turn the bones, and each stops at the ends of the range the file gives it. The file was saved, opened again with scripts off and set to 409 poses. At each, every one of the 30,094 corners of its 14 bone meshes lay within 1.2 micrometres of where the reader of Bones V1 puts it from the joint file alone.

How the joint file is read is no longer only inferred. It was checked against the source of the importer for these files that OpenSim 4.1 ships, and the two agree: [how the reading was checked](#how-the-reading-was-checked).

This is a leg that can be posed by published numbers. It is not a gait, and it is not yet part of the adult. Nothing here was measured on a moving animal, and nothing says the animal could reach the ends of these ranges: [limits](#limits).

![The armature at rest from the right side. Six numbered red balls mark the right leg's joint centres from the hip to the ground, and beside them each joint's coordinates are listed with their ranges.](rig.webp)

*The armature at rest, with every coordinate at zero. A bone's head is its joint's centre, and each coordinate keeps the name and the range the joint file gives it.*

![Eight panels, one for each coordinate of the right leg but the last. In each, the leg at rest is grey, the leg with that coordinate at the low end of its range is blue and at the high end tan. Five are seen from the side and three from the front.](ranges.webp)

*Each panel turns one coordinate of the right leg to the two ends of its range and holds the rest at zero. The pelvis is held still. With `--film` the tool also draws a 20-second film that sweeps each of these coordinates through its range in turn. The film is under `build/` and is not in the repository.*

## The armature

The joint file runs from the ground up: its first joint sets a toe on the ground, and the pelvis sits on a femur six joints up. An armature needs one root, and a body is posed from its hips, so the armature hangs from the pelvis and walks the same joints the other way. The right leg, from the root down:

| Bone | Hangs from | Head above the ground | Length | Turned by | Carries |
| --- | --- | --- | --- | --- | --- |
| `pelvis` | nothing: it is the root | 3.225 m | 0.300 m | nothing | `ilium_L3.asc`, `ilium_R3.asc`, `ischium_L3.asc`, `ischium_R3.asc`, `pubis3.asc` |
| `femur` | `pelvis` by `hip` | 3.225 m | 1.220 m | `hip_abduction`, `hip_rotation`, `hip_extension` | `femur.asc` |
| `tibiotarsus` | `femur` by `knee` | 2.005 m | 1.270 m | `knee_varus`, `knee_angle` | `fibula4.asc`, `tibia4.asc` |
| `meta` | `tibiotarsus` by `ankle` | 0.735 m | 0.680 m | `ankle_angle` | `meta3.asc` |
| `phalanx1` | `meta` by `mtp` | 0.055 m | 0.224 m | `mtp_angle` | no mesh |
| `pes` | `phalanx1` by `phalanx_1` | 0.055 m | 0.430 m | `phalanx_angle` | `toe3.asc` |
| `ground` | `pes` by `foot` | 0.000 m | 0.300 m | `toe_roll` | no mesh |

The left leg's six bones are the same with `_L` after each name, and `ground2` for the ground under the left toe. They carry the 4 bones the first study found to be the right ones mirrored. The model's 9 stand-in shapes, which are not bones, are left out. `pelvis` and `ground` are 0.300 m long because the tool sets that length: nothing follows the ground, and two bones follow the pelvis.

A bone's tail is not a joint. The metatarsus bone runs 0.680 m straight down its segment, as the joint file's translation does, and its tail is 12 cm from the toe-base joint, which lies in front of it. Only heads are joint centres.

## What each coordinate does

Each coordinate turns one bone about one of the bone's own axes, degree for degree. The last two columns say where the point at which the toe meets the ground, joint 6 of the first picture, is carried from where it rests, with the pelvis held and every other coordinate at zero.

| Coordinate | Range in the file | Turns | Bone's turn at the two ends | Toe point at the low end | Toe point at the high end |
| --- | --- | --- | --- | --- | --- |
| `hip_abduction` | 0° to 45° | `femur` about its X | 0° and 45° | stays | up 0.930 m, right 2.286 m |
| `hip_rotation` | −30° to 30° | `femur` about its Y | −30° and 30° | back 0.114 m, left 0.384 m | back 0.094 m, right 0.390 m |
| `hip_extension` | −65° to 45° | `femur` about its Z | 65° and −45° | forward 2.476 m, up 2.564 m | back 2.507 m, up 0.397 m |
| `knee_varus` | −30° to 0° | `tibiotarsus` about its X | −30° and 0° | up 0.279 m, left 1.000 m | stays |
| `knee_angle` | −10° to 90° | `tibiotarsus` about its Z | 10° and −90° | forward 0.336 m, up 0.165 m | back 2.779 m, up 1.231 m |
| `ankle_angle` | −90° to 0° | `meta` about its Z | 90° and 0° | back 0.039 m, up 1.509 m | stays |
| `mtp_angle` | −45° to 90° | `phalanx1` about its Z | 45° and −90° | back 0.153 m, up 0.479 m | back 0.709 m, down 0.599 m |
| `phalanx_angle` | −45° to 0° | `pes` about its Z | 45° and 0° | back 0.087 m, up 0.320 m | stays |
| `toe_roll` | −45° to 45° | `ground` about its Y | 45° and −45° | stays | stays |

A bone's turn has the sign of the file's coordinate or the opposite one. That depends on which way the joint is walked and on which way the bone's axis points along its segment, and the table keeps both ends so that neither has to be remembered.

Which way each coordinate bends was not established in Bones V1. The table now says. A negative `hip_extension` swings the thigh forward and a positive one back. `knee_angle` folds the shank back. A negative `ankle_angle` swings the metatarsus forward and carries the toe up. A negative `mtp_angle` lifts the toe and a positive one points it down. `hip_abduction` carries the right foot 2.286 m to the right and the left foot 2.286 m to the left: away from the body on both sides. `knee_varus` leans each shank toward the midline. `hip_rotation` turns the right leg about its length, and carries the toe point 0.384 m toward the midline at −30° and 0.390 m away from it at 30°. `toe_roll` turns the ground under the toe and moves nothing else, because the armature hangs from the pelvis.

On the left leg every range is the same. Turns about the axis across the body are the same as on the right, and turns about the other two axes are reversed, so that both legs abduct outward.

## How a joint becomes a bone

1. **A tree from the pelvis.** The 12 joints join the 13 segments into one tree with no loop. The tool walks it from the pelvis and refuses a file whose joints close a loop or leave a segment unreached.
2. **A head at the joint's centre.** In every joint of this model the translation is applied last. Walked from the pelvis, the lower segment then turns about its own origin, so the bone's head is put there. This is the centre Bones V1 read. A joint that turns about any other point is refused.
3. **A bone's axes are its segment's, renamed.** A Blender bone runs along its own Y. Each bone is laid along the axis of its segment that points to the next joint, and its other two axes are the segment's other two. Every turn of the joint is then about one of the bone's own axes, and three turns in a set order are an Euler rotation, which a bone has.
4. **The turns reversed.** A joint walked against the way the file writes it is undone: its turns are applied in the opposite order and the opposite direction. All 12 joints of this model are walked that way. The made-up leg of the tests has joints walked each way.
5. **A number and a driver for each coordinate.** Each coordinate is a number kept on the armature under the file's name, with the file's range as its limits. A driver reads the number and sets one rotation of one bone through a straight line between the two ends of the range, held flat beyond them. There are 18 drivers. None is a line of Python, so they work in a file opened with scripts off.
6. **The bones.** Each of the 14 bone meshes is parented to the bone of its segment, with its corners as the archive gives them.

The tool refuses what it cannot build exactly: a joint that slides as it turns, a joint already turned at rest, an axis that is not one of its frame's own, and two turns of one joint about the same axis. This model has none of these. A model with a knee that slides would be refused and not approximated.

Since [Bones V6](../v6/README.md) the planner also takes a joint whose three axes are tilted from its frame's but square to one another, and gives the bone those axes. This leg has no such joint, and its plan is as it was.

## How the reading was checked

Bones V1 read a joint as: with the order `r3 r1 r2 t`, a point `c` of the upper segment lies at `R3 R1 R2 (c + t)` in the lower one. It inferred that from the model holding together, and said so.

The format's own program is SIMM, which is commercial. OpenSim carries an importer for SIMM's files, and its source is public: the folder [`OpenSim/Utilities/simmToOpenSim`](https://github.com/opensim-org/opensim-core/tree/4.1/OpenSim/Utilities/simmToOpenSim) at version 4.1 of `opensim-core`. Three of its files were read on 27 December 2026: `convert.c`, which builds the matrix across a joint, and the parts of `mathtools.c` and `function.c` it calls. What they do:

| What the importer's source does | What the reader here does |
| --- | --- |
| It works on row vectors, and the matrix it builds takes a point of the second segment a joint names into the first | The same matrix, written for column vectors |
| Each rotation carries the axes along, so the next is about an axis that has moved. The header of `convert.c` says of a transformation that "you move the coordinate system along with the object" | Rotations multiplied in the order listed, which is the same thing |
| The translation is taken along the axes as they stand when its turn comes | For a translation listed last, `R (c + t)` |
| Angles are degrees, and a rotation follows the right-hand rule about its axis | The same |
| A function is carried past its last point at the slope it ends with | The same. Every function of this model is a straight line through two points. One is used past its last point, for `mtp_angle` above 45°, where the end slope carries the same line on |

`tests/test_bones_rig.py` writes the importer's way of composing a joint out again, from that reading, and holds the reader to it in all 24 orders of one translation and three rotations, about axes that are not the frame's own, to twelve decimal places.

That rewrite is ours. The test shows the reader does what we understood the source to do. SIMM was not run and OpenSim was not run, so no other program has yet produced these poses.

## How the armature was checked

The tool builds the armature, saves the file, opens the saved file again with scripts off, and compares what Blender then does with what the reader of Bones V1 works out from the joint file. The two share the reading of a joint and the turn from the model's axes to Blender's, and nothing else: the reader places each segment by multiplying the joints' matrices, and Blender places bones with its own armature, Euler rotations, drivers and parenting.

At each pose the 18 numbers are set, Blender evaluates the scene, and every corner of every bone mesh is read where Blender put it.

| Kind of pose | Poses | Farthest corner, micrometres |
| --- | --- | --- |
| At rest | 1 | 0.57 |
| One coordinate at a time, at four values across its range | 72 | 0.84 |
| Every coordinate at once, each drawn from its range | 300 | 1.2 |
| One coordinate pushed 20° past an end of its range | 36 | 0.84 |

Past the end of a range a coordinate must leave the bones where the end does, and it does. The check fails above a tolerance of 0.1 mm. Beside the corners, no entry of any bone's matrix differs by more than 1.1 millionths. Blender keeps corners and matrices as single-precision numbers, whose steps at three metres are a quarter of a micrometre, so distances of this size are expected.

A check that cannot fail shows nothing, so the tool also tests itself on a made-up leg with a joint walked each way: `just bones-rig-check`, which continuous integration is set to run. It spoils the saved file four ways and fails unless each shows in the kinds of pose it should and in no other. A driver that turns a tenth too little shows in every kind but rest. A bone whose turns are applied in another order shows only when coordinates are turned together. A mesh set a centimetre off its bone shows everywhere. A driver that does not stop at the end of its range shows only beyond the range. It also fails unless an archive that is not the one named, by size or by checksum, is refused.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| What a joint does | SIMM's joint: three rotations about named axes and one translation in a stated order, each carrying the frame along. Read from the source of OpenSim's importer for these files | `across` in `tools/bones/simm.py`, as in Bones V1 |
| Segments into a tree of bones | A kinematic tree hung from a chosen root, walked breadth first, with a joint walked backwards replaced by its inverse. Standard in rigging and robotics; no source was read for it | `tree` and `turns` in `tools/bones/rig.py` |
| Where Blender puts a bone | A bone's pose is its parent's pose, then the bone's place at rest within its parent, then its own turn. The Blender manual could not be opened from here, so this was not taken from it. It was measured: the built file is compared with the reader | `posed` in the same file, and the check above |
| Which order Blender applies Euler turns in | Measured in Blender 5.2.3 LTS: the mode `XYZ` turns about X first, then Y, then Z | `mode` in the same file |
| A number that turns a bone | A custom property and a driver through an F-curve of two points, which is how Blender rigs are ordinarily given controls | `build` in `tools/bones_rig.py` |
| Knowing the file is right | Save, open again, compare with an independent calculation, and break it on purpose to see the comparison fail | `check` and `self_test` in the same file |

Existing tools were looked for late, once the armature already stood, and should have been looked for first. [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo), the Blender plugin the project's [survey of tools](../../animal-reconstruction-tools.md) recommends, lists importers for its own files, for OpenSim models and for GaitSym 2019 models in its readme, read on 27 December 2026. It does not name SIMM files. A search found no tool that reads a SIMM joint file into Blender. The route through existing tools would be to convert the model to OpenSim's format with OpenSim's importer and then import that with MuSkeMo. Neither program is installed here and nothing was installed for this study. That route is the independent check this armature has not had.

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Hutchinson, Delp, Anderson and Blemker (2017), [Tyrannosaurus SIMM musculoskeletal model](https://doi.org/10.6084/m9.figshare.4982492.v1), figshare, version 1: `Hutchinson Trex SIMM 2005-2013.zip`, 1,372,417 bytes, SHA-256 `19709d3d…a06f69d3`. Its readme names the paper it serves: Hutchinson, Anderson, Blemker and Delp (2005), [Paleobiology 31:676–701](https://doi.org/10.1666/04044.1) | The joint file and the 14 bone meshes. The muscle file was not read | **The two records of its licence disagree**, as [Bones V1](../v1/README.md#what-was-used) sets out: its DOI record says CC BY 4.0, and figshare's own record and its readme state none |
| The source of OpenSim's importer for SIMM files, [`simmToOpenSim`](https://github.com/opensim-org/opensim-core/tree/4.1/OpenSim/Utilities/simmToOpenSim) at version 4.1 of `opensim-core` | Read, to check how a joint is composed. Nothing was copied and nothing was run | The file read most, `convert.c`, carries a notice of MusculoGraphics, Inc. with all rights reserved. No line of it is in this repository |
| [Bones V1](../v1/README.md) and its [table](../v1/bones.json) | The archive's size and checksum, which bones are bones, and the reader | This project's |

Neither paper was read for this study, and neither was SIMM's manual. The archive was downloaded for Bones V1 with the project owner's approval. Neither the archive nor any bone from it is in the repository. The saved Blender file holds the deposit's bone meshes, so it stays under `build/`, which the repository does not keep. The repository holds the numbers and the two pictures.

## What was done

1. **A plan with no Blender in it.** `tools/bones/rig.py` reads the joint file through the reader of Bones V1 and works out, with NumPy alone, each bone's head, axes, length, order of turns and the straight line from each coordinate to a turn. It also works out where those bones would stand at any pose. The tests hold that to the reader on a made-up leg at 60 poses from each of three stances.
2. **The armature.** `tools/bones_rig.py` opens the archive only if its size and SHA-256 are the ones Bones V1 recorded, builds the armature from the plan in Blender, and saves it as `build/bones/v2/leg.blend`.
3. **The check.** The same tool opens the saved file again and compares it with the reader, as above. It writes the table only if the check passes.
4. **Pictures.** `tools/bones_rig_view.py` opens the saved file and draws the two pictures and the film by setting the 18 numbers, as a person would. Every number it writes on a picture is read from the saved table.

## Limits

- **It is not a gait.** The pictures and the film turn one published coordinate at a time through its published range. No walk, no step and no pose of a living animal is shown.
- **A range is the file's, and no more.** Neither paper was read, so what its authors meant each range to stand for is not known here. Nothing says the animal could reach the ends, and whether bones pass through each other at any pose was not tested.
- **The pelvis is held.** The armature hangs from the pelvis, so a foot is not planted: turning a hip swings the whole leg. Standing on a foot with the pelvis free needs the chain solved the other way, which was not built. [Bones V3](../v3/README.md) has since built it: both feet are planted, the pelvis is free, and the poses are played on this armature. This page is left as it was written.
- **Only joints that turn about a point.** The tool refuses the rest. That fits this model. Many published models have a knee that slides, and those would be refused.
- **One reading, one program.** The reading agrees with the importer's source as we read it. SIMM was not run and OpenSim was not run.
- **One specimen's hind legs.** The model is of MOR 555, with the changes its readme says were made after 2005. Its left leg is its right one mirrored by its authors, and across the body its femora pass through each other, as Bones V1 found. There is no tail, back, neck, skull, shoulder or arm in it, and one toe.
- **No muscle and no mass.** The deposit's muscle file was not read.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched. No skin is bound to this armature, nothing was fitted to it and no refit was changed.
- **The leg deposit's licence is not settled.** Its two records disagree. This page and its pictures credit it as its DOI record states.
- **No specialist has reviewed this.**

## Reproduce

The archive is the file named under [What was used](#what-was-used), from its DOI.

```bash
just bones-rig "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-rig-view --publish docs/bones/v2 --film
```

```bash
just bones-rig "path/to/Hutchinson Trex SIMM 2005-2013.zip" --verify
```

```bash
just bones-rig-check
```

The first builds `build/bones/v2/leg.blend`, checks it and writes the table here. The second draws the two pictures and, with `--film`, the film, which needs ffmpeg. The third builds and checks again and fails unless the table is the saved one, but for the distances the check measures, which may differ in their last digits from one machine to another. The fourth needs no archive.

In the saved file the 18 numbers are custom properties of the object `Legs`. Changing one turns its bone.

**Checks** — `just test` passes with nothing skipped, 1,684 tests, 34 of them new. 19 plan a made-up leg and a made-up arm, hold the plan to the reader at random poses, try each refusal, and hold the reader to the importer's way of composing a joint. 15 read the saved table and assert every row and every figure that this page, the readme, the roadmap and the first bones page state. `just bones-rig` with `--verify` agrees with the saved table, and `just bones-rig-check` passes. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. Drawn again from the saved file, the two pictures are the saved ones pixel for pixel. The first bones study's two pictures, whose tool now shares its scene with this one's, are also unchanged pixel for pixel. The study was then broken on purpose 72 ways, one at a time, in the plan, the tool, the table and the pages. The tests caught 53, the tool's test of itself 16 more, and 3 more were caught only by building from the archive again with `--verify`: those three are in how the tool writes its table, and continuous integration cannot run them because the archive is not in the repository. A first run of the same breaks missed four, and a test was added for each. The two pictures and sixteen frames of the film were looked at. The saved file was opened only by scripts: nobody has yet moved one of its numbers by hand in Blender's window.

Leg bones and joints adapted from the SIMM model deposited by Hutchinson, Delp, Anderson and Blemker (2017), CC BY 4.0 as its DOI record states. No endorsement by its authors, or by the authors of any work or program named on this page, is implied.
