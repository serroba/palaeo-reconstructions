# Bones V1 · Two open deposits hold the pelvis, hind legs and tail of Tyrannosaurus as separate bones, and on the leg's own bones the refits' rule puts the hip 9.5 cm above and the knee 5.9 cm below the joint centres its authors published

27 December 2026 · Two published deposits of bones, and the hulls the refits use · Python, and Blender 5.2.3 for the pictures · Read under `build/`, nothing fitted, nothing published · Specialist review pending

[The table](bones.json) · [Bones V2: this leg built as an armature](../v2/README.md) · [Bones V3: the armature stood on two planted feet](../v3/README.md) · [First refit: the rule and the lengths it read](../../../species/tyrannosaurus-rex/reviews/refit-v1/README.md) · [The hulls and the specimens behind them](../../body-volume/tyrannosaurus/README.md) · [Whether the refits' tools carry to another skeleton](../../second-skeleton/v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — The adult moves on an artist's animation rig of 84 bones. The skeleton the thirteen refits fitted it to is one convex hull to a body segment, and a hull says how long and how wide a segment is. It does not say where the segment turns. The refits took every joint from a rule of their own: the hip at the top of the thigh's hull, and each other joint half way between the bottom of one hull and the top of the next. Nothing in the project holds a bone, and nothing in it holds a joint that someone who studied the bones published. What do open deposits of Tyrannosaurus bones hold, does any say where a joint is, and what does the refits' rule give on bones whose joints are published?

**Result** — Two deposits were obtained and read. One is a model of the pelvis and both hind legs of one specimen with a joint file: 12 joints and 18 coordinates, each joint with its centre, its axes and the range its authors gave it. The other is a scan of the hip and tail of a second specimen in which every bone is a surface of its own: 41 vertebrae and 37 chevrons. Neither holds a skull, a neck, a back, a rib, a shoulder or an arm.

Applied to the leg model's own bones, the refits' rule puts the hip 9.5 cm above the centre the published model turns the femur about and the knee 5.9 cm below its centre. So the thigh comes out 12.7% longer and the shank 3.9% shorter than the lengths between the published centres: a thigh 1.127 times its shank where the joints give 0.961. The hulls give 1.130 by the same rule, so the proportion the refits gave the adult's leg is the rule's and not the joints'. Nothing was fitted here, and no refit was changed.

![The hip and tail of one specimen from the side, and the pelvis and hind legs of another from the front and the side, at one scale](deposits.webp)

Each deposit as its authors placed it, in its own frame, at one scale. Nothing is fitted, and the two are not set against each other: they are two animals.

![The published leg with its joint centres marked, beside the hulls the refits use with the joints the first refit's rule gave them, level at the ankle](joints.webp)

The published leg, left, with the centres its joint file gives. The hulls the refits use, right, with the joints the first refit's rule gave them. Set level at the ankle, the hulls' knee lies 8.6 cm below the published one and their hip 3.2 cm above. From the hip down, the hulls' knee is 11.8 cm lower. These are two skeletons, so this picture mixes the rule with the difference between them. [The table below](#the-refits-rule-on-the-same-bones) takes the rule alone.

A film turns once round the leg and swings to either side of the hip and tail. It was drawn under `build/` and is not kept here.

## What each deposit holds

| | The leg model | The hip and tail scan |
| --- | --- | --- |
| Specimen | MOR 555, which its readme says is now at the Smithsonian | RGM.792000. Its readme says missing elements were supplemented with scans of BHI 3033, and the mesh does not mark which |
| Form | Plain-text files for the SIMM modelling software: a folder of bone meshes, a joint file and a muscle file | One binary STL file |
| Units and axes | Metres, judged from the sizes of the bones: no file that was read states a unit. X forward, Y up, Z to the animal's right, read from the bones | Millimetres, as its readme says. Y forward, Z up, X to the right, read from the bones |
| Bones | Both ilia, both ischia and one pubis mesh; a femur, tibia, fibula and metatarsus for each leg; the third toe of the right foot | The hip part, the vertebrae behind it and the chevrons under them |
| Joints | Centres, axes and ranges for the hip, knee, ankle and toe of each leg | None. The bones are posed and nothing joins them |
| Posture | Every coordinate at zero stands the leg straight | The posture its authors used for their analyses, as its readme says |

The leg archive holds 23 bone files. 14 are meshes of bones and 9 are stand-ins: plain boxes drawn for a foot or a phalanx, and planes for the floor. The left leg's 4 bones are their right ones mirrored: `femur_L.asc`, `fibula4_L.asc`, `meta3_L.asc`, `tibia4_L.asc`. The two ilia are separate meshes, and so are the two ischia: neither is the other mirrored in the pelvis's frame. The readme says the meshes are of low resolution, that the left leg's files and the third toe were added after the paper, and that the model has had minor changes since.

## Where the published leg puts its joints

With every coordinate at zero the leg stands straight and its hip centre stands 3.225 m above the ground. Each joint turns about the axes the file names: `r3` about the axis across the body, `r1` about the axis fore and aft and `r2` about the upright one.

| Joint | What it joins | Turns by, with the range its authors give | Centre above the ground |
| --- | --- | --- | --- |
| `hip` | pelvis on femur | `hip_abduction` 0° to 45°, `hip_rotation` −30° to 30°, `hip_extension` −65° to 45° | 3.225 m |
| `knee` | femur on tibiotarsus | `knee_varus` −30° to 0°, `knee_angle` −10° to 90° | 2.005 m |
| `ankle` | tibiotarsus on metatarsus | `ankle_angle` −90° to 0° | 0.735 m |
| `mtp` | metatarsus on first phalanx | `mtp_angle` −45° to 90° | 0.055 m |
| `phalanx_1` | first phalanx on toe | `phalanx_angle` −45° to 0° | 0.055 m |
| `foot` | toe on ground | `toe_roll` −45° to 45° | 0.000 m |

The left leg has the same six. The straight line from ankle to the base of the toe is 0.691 m, since the metatarsus leans. The ranges are the ones written in the joint file. They were not derived from the bones here, and which way each coordinate counts as bending was not established.

## The refits' rule on the same bones

The first refit read a limb's joints from its hulls by one rule. Here the rule is given the leg model's bones in place of hulls, so that its joints and the published ones are of the same bones.

| Joint | Where the rule puts it | From the published centre | Why |
| --- | --- | --- | --- |
| Hip | the top of the femur | 9.5 cm above | the femur rises 9.5 cm above the centre its head turns about |
| Knee | half way between the bottom of the femur and the top of the shank | 5.9 cm below | the femur ends 5.2 cm below the centre and the shank begins 6.6 cm below it |
| Ankle | half way between the bottom of the shank and the top of the metatarsus | 0.9 cm below | the shank ends 0.6 cm above the centre and the metatarsus begins 2.4 cm below it |

The knee's centre lies inside the end of the femur and above the top of the shank, so a point half way between the two bones' ends falls below it. The last column is also what the reading of the joint file rests on: every bone ends within a few centimetres of the centre it meets.

| Length | Between the published centres | The rule on the same bones | The rule on the hulls, as the first refit saved it |
| --- | --- | --- | --- |
| Thigh, hip to knee | 1.220 m | 1.374 m, 12.7% longer | 1.338 m |
| Shank, knee to ankle | 1.270 m | 1.220 m, 3.9% shorter | 1.184 m |
| Hip to ankle | 2.490 m | 2.594 m, 4.2% longer | 2.522 m |
| Thigh over shank | 0.961 | 1.127 | 1.130 |
| Metatarsus, ankle to the base of the toe | 0.680 m | not applied: the model's toe lies flat | 0.706 m |

The first two columns are one set of bones, so their difference is the rule's alone. The third is another skeleton: the hulls are a digital sculpt its authors based on AMNH 5027 and on USNM 555000, formerly MOR 555, as the [body study](../../body-volume/tyrannosaurus/README.md) records. Beside the rule's lengths on the leg model's bones, the hulls' thigh and shank are 0.9735 and 0.9705 of them. So the two skeletons differ by about 3% in both segments, and the proportion between thigh and shank is the same to within half of one percent. That is two segments of one leg, and it is not a scale between the two skeletons.

Across the body the model cannot be read this way. The model's two hip centres are 0.200 m apart and its right femur reaches 4.9 cm past the middle, so its two femora pass through each other, and its whole pelvis is 0.447 m wide. The hulls' hips are 0.725 m apart, which is the distance between the middles of two hulls and not between two joint centres. No width is taken from either.

## The hip and tail

| | |
| --- | --- |
| The file | 308,798 triangles in 79 separate surfaces, 78 of them closed |
| The hip part, the one surface not closed | 46,009 corners; 1.572 m long, 0.626 m wide, 0.810 m high |
| Behind it | 41 vertebrae in the upper row and 37 chevrons in the lower |
| First vertebra | 0.341 m long, 0.439 m wide, 0.605 m high; its centre 1.468 m behind the front of the hip part |
| Last vertebra | 3.3 cm long, 1.6 cm wide, 1.6 cm high |
| First and last chevron | 21.0 cm and 1.6 cm high |
| The row of vertebrae | 6.316 m from the front of the first to the back of the last; 6.156 m along the line through their centres, which drops 0.281 m from first to last |
| The tip | 7.613 m behind the front of the hip part |

The file names no bone. The largest surface is taken as the hip part, and the rest are sorted into two rows by where they lie. Each bone's place, height, size and count of corners is in [the table](bones.json), in order from the hip. Whether the first of the upper row is a tail vertebra or the last of the hip's was not established, and neither was which bones come from the second specimen.

The two deposits both hold a hip, of two animals. The model's right ilium is 1.515 m long and 0.799 m high. The scan's hip part is 1.572 m long, 0.810 m high and 0.626 m wide, and it holds the vertebrae of the hip as well as both ilia, so the two lengths are not of the same thing.

## What these bones cover

| Part | Bones | Joints |
| --- | --- | --- |
| Pelvis | Two specimens | Not applicable |
| Thigh, shank and metatarsus | One specimen, the left side the right mirrored | Published centres, axes and ranges |
| Toes | The third toe of one foot, as one rigid piece | A joint at its base and one further along |
| Tail | One specimen, bone by bone, partly from another | None |
| Skull, lower jaw, neck, back, ribs, belly ribs, shoulders, arms | None | None |

## How the joint file is read

A joint in the file is three rotations about named axes and one translation, in a stated order. In every joint of this model the translation comes last: 10 have the order `r3 r1 r2 t` and the 2 that set a toe on the ground `r1 r3 r2 t`. An order is read here as: a point `c` of the upper segment lies at `R (c + t)` in the lower one, where `R` is the three rotations in the order given, `R3 R1 R2` for the first. The lower segment's origin is then the one point that keeps its place in both segments at every angle, and that point is taken as the joint's centre.

This reading was not taken from the SIMM manual, which was not read, and the software was not run. Three things support it. Under it every bone ends within a few centimetres of the centre it meets, as the table above shows. The knee then turns about the far end of the femur; read with the translation outside the rotations, it would turn about the hip. And the standing leg it gives looks like the picture of the model that the deposit holds, compared by eye.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| Where a joint is | A published musculoskeletal model's own joint file, in place of a rule of ours: the deposit of the model of Hutchinson, Anderson, Blemker and Delp (2005), which its readme describes | Centres, axes and ranges are read as written, at the pose with every coordinate at zero |
| A joint's centre | The centre of rotation: the point fixed in both bodies under the joint's turns. No source was read for it | `centre` in `tools/bones/simm.py`, tested on a made-up leg at several angles |
| A turn about an axis | Rodrigues' rotation formula, named and not read here | `turn` in the same file |
| One mesh into its bones | Connected components of a graph, by SciPy's `connected_components`, after corners at the same place are joined | `split` in `tools/bones/parts.py` |
| A tail's bones into two rows | A plain rule of ours: the eight bones nearest the hip are split at the widest gap in their heights, and each later bone joins the row whose last two bones point nearer to it. No published method was looked for | `rows` in the same file. It gives 41 and 37, which agrees with a count made by eye from a picture |

The established tools for a model like this are SIMM, which is commercial, OpenSim, into which the readme says the model can in theory be imported, and MuSkeMo in Blender, which the project's [survey of tools](../../animal-reconstruction-tools.md) recommends. None was installed or run. The files are plain text and were read directly.

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Hutchinson, Delp, Anderson and Blemker (2017), [Tyrannosaurus SIMM musculoskeletal model](https://doi.org/10.6084/m9.figshare.4982492.v1), figshare, version 1: `Hutchinson Trex SIMM 2005-2013.zip`, 1,372,417 bytes, SHA-256 `19709d3d…a06f69d3`. Its readme names the paper it serves: Hutchinson, Anderson, Blemker and Delp (2005), [Paleobiology 31:676–701](https://doi.org/10.1666/04044.1) | The 23 bone files and the joint file. The muscle file was not read | **The two records of its licence disagree.** The [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.4982492.v1) of its DOI gives CC BY 4.0. figshare's own record of the deposit states no licence, and neither does its readme. The deposit's page on figshare was not read |
| van Bijlert, van Soest and Schulp (2021), [3D model skeletal elements RGM.792000](https://doi.org/10.6084/m9.figshare.14387081.v1), figshare, version 1: `rsos201441_si_008.zip`, 7,402,316 bytes, SHA-256 `42c24966…a61fc645`. Its paper: [Royal Society Open Science, 10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441) | The one mesh it holds and its readme | CC BY 4.0 in both figshare's record and the [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.14387081.v1). Its readme says part of the mesh comes from scans of another specimen, BHI 3033, and does not say on what terms |
| Dempsey (2025), Dinosaur Convex Hull Volumes | The lengths the first refit saved from the Tyrannosaurus's hulls, and the hulls of its leg for the second picture. No file was downloaded for them | CC BY 4.0, as the [body study](../../body-volume/tyrannosaurus/README.md) records |

Neither paper was read for this study. Each archive's readme and files were, with the two records of each deposit, on 27 December 2026. Both archives were downloaded with the project owner's approval and checked against the size and checksum figshare gives. Neither archive, and no bone from one, is in the repository: it holds the numbers read from them and the two pictures drawn from them.

## What was done

1. **The archives.** Each was downloaded into a folder of its own under `build/sources/`, checked against figshare's size and MD5, and given the SHA-256 above. The tool opens an archive only if its size and SHA-256 are these, and reads it without unpacking.
2. **A reader for the model.** `tools/bones/simm.py` reads a bone file and a joint file: segments, joints, coordinates and functions. It refuses a bone file whose counts, faces or stated box are not what its points give, and a joint that names a segment, coordinate or function the file lacks. It places every segment from the ground up and refuses a value outside the range the authors gave.
3. **The leg placed and measured.** `tools/bones_inventory.py` places the bones with every coordinate at zero, reads each joint's centre, and measures each bone's ends against the centres.
4. **The rule on the same bones.** The first refit's rule is applied to the placed bones as far as the ankle, and the lengths it gives are set beside the published ones and the ones the first refit saved from the hulls.
5. **A reader for the scan.** `tools/bones/parts.py` reads the mesh, splits it into its connected surfaces and sorts the tail into two rows. The scan's axes are turned to the leg model's without mirroring.
6. **Pictures.** `tools/bones_view.py` draws both pictures and the film from the placed bones. Every number it writes on a picture is read from the saved table, and it fails if the bones it is given are not the ones the table counts.

## Limits

- **Nothing is fitted and nothing moves.** This is a reading of what two deposits hold. No bone was placed in the adult, no rig was built from these joints and no refit was changed.
- **One pose.** Every figure is at the pose with every coordinate at zero. No joint of the published model was turned for any figure here, so nothing on this page says the ranges can be reached or that the bones stay clear of each other.
- **The reading of the joint file is inferred.** It rests on the three things above and not on the format's manual. Which way each coordinate bends was not established.
- **The model is the deposit's and not the paper's.** Its readme says it has had minor changes since 2005. The paper was not read, so nothing here is checked against it.
- **One leg, fore and aft.** The left leg was added later by its authors, and across the body the model's femora pass through each other. The lengths along the leg are used and no width is.
- **Two animals and a composite.** The leg is one specimen, the hip and tail another with parts of a third, and the hulls a sculpt from two. Only the two columns of the same bones compare like with like. No scale between any two of them was established.
- **The tail's bones are named by where they lie.** Which is the first tail vertebra, which bones are from the second specimen, and which if any are restored is not known. The tail has no joints: where one vertebra turns on the next was not derived.
- **Most of the animal is missing.** There is no skull, neck, back, rib, shoulder or arm, and one toe.
- **The leg deposit's licence is not settled.** Its two records disagree. This page and its pictures credit it as its DOI record states.
- **The reading has since been checked and the leg built.** [Bones V2](../v2/README.md) checked how a joint is read against the source of OpenSim's importer for these files, and they agree. It built this leg as a Blender armature of 13 bones, which in the saved file stands within 1.2 micrometres of this reader at 409 poses, and it records which way each coordinate bends. This page is left as it was written.
- **The tail has since been given joints.** [Bones V6](../v6/README.md) measured 41 joints on this tail, one in front of each vertebra, from the ends of its centra, and built it as an armature. How far a joint could turn is still not known.
- **No specialist has reviewed this.**

## Reproduce

The two archives are the files named under [What was used](#what-was-used), from their DOIs. The hull file is the one `just rex-refit` leaves.

```bash
just bones "path/to/Hutchinson Trex SIMM 2005-2013.zip" path/to/rsos201441_si_008.zip --build build/bones/v1
```

```bash
just bones-view --bones build/bones/v1/bones.npz --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz --publish docs/bones/v1
```

```bash
just bones "path/to/Hutchinson Trex SIMM 2005-2013.zip" path/to/rsos201441_si_008.zip --verify
```

The first writes the table here and the placed bones under `build/`. The second draws the two pictures, and with `--film` the film, which needs ffmpeg. The third reads both archives again and fails unless the table is the saved one.

**Checks** — `just test` passes with nothing skipped, 1,650 tests, 36 of them new: 24 read made-up bone files, a made-up leg turned at its joints and made-up scans, and 12 read the saved table and assert every row and every figure that this page, the readme, the roadmap and the first refit's page state. `just bones` with `--verify` agrees with the saved table. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. `just bones-view` on the hull file named above draws the two pictures again pixel for pixel. The work was broken on purpose 80 ways, one at a time, and put back: the two readers, the tool, the table, this page and the pages that quote it. At first the tests missed two, a tail's rows followed without their slope and a line through bones measured straight from end to end, and a test was added for each. The tests now catch 79. The last, in the part of the tool that reads the real leg, is caught only by `--verify` with the archives, which CI does not have. A left bone was at first called a mirror only if its corners came in the right one's order; the left fibula's do not, so corners are now compared in any order. Both pictures and eight frames of the film were looked at. Not checked: the reading of the joint file against SIMM or its manual, any figure against either paper, and any joint turned on the real model.

Leg bones adapted from the SIMM model deposited by Hutchinson, Delp, Anderson and Blemker (2017), CC BY 4.0 as its DOI record states. Hip and tail adapted from van Bijlert, van Soest and Schulp (2021), CC BY 4.0. Bone hulls adapted from Dempsey (2025), CC BY 4.0. No endorsement by any of these authors, or by the authors of any work named on this page, is implied.
