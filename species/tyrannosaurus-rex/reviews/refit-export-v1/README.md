# Refit export V1 · The refitted adult written as a glTF file

26 December 2026 · Adult T. rex · Blender 5.2.3 · Local candidate under `build/`, not published · Specialist review pending

[Every number](export.json) · [Eighth refit: the animal exported here](../refit-v8/README.md) · [Second export: the tenth refit's animal, and whether a second run writes the same file](../refit-export-v2/README.md) · [Written again and again](again.json) · [How such a file is keyed: fewer keys, and nearer the study](../export-keys-v1/README.md) · [First export: the lips](../export-v1/README.md) · [What HistEclipse needs of a new export](../../../../docs/histeclipse.md#what-must-survive-a-new-export) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md)

**Question** — Every refit page ends by saying its animal has not been exported to the web format, so what a glTF viewer would draw was not looked at. Written as one glTF file the way the reference model was written, does the file draw the animal the [eighth refit](../refit-v8/README.md)'s study draws: every point, at every key of its four clips and between the keys? And is it a file the site could load in place of the reference?

**Result** — At the keys, yes. Played by the rules of the glTF specification, no point of the file's skin is more than 0.08 mm from where the study has it at any of the 490 keys, on an animal 11.1 m long. Between keys it strays by up to 22 mm for a moment in the run, because the file keeps the reference's thirty keys a second and the refits keyed the legs twenty-four times a second. The file is the reference's in size, names, textures and credit, and a copy of the site's own viewer loads it, plays idle and walk and frames the whole animal and the head. The refitted head is smaller, lower and farther back than the artist's, so the site's head view shows it off-centre.

1. **At every key the file draws the study's animal.** The four clips have 490 keys, thirty a second. At each of them every point of the skin is within 0.08 mm of the study's, and within 0.0014 mm on average. The tongue, eyes and corneas are within 0.005 mm. Blender's own importer, a second reader that shares no code with the first, puts the skin within 0.08 mm at the same keys.
2. **Between keys it strays, by 22 mm at most, and only because of how often it is keyed.** In every clip 27 curves are keyed on the study's own frames, twenty-four a second: the rotations of both thighs, shanks and metatarsi and the place of the pelvis, which the refits set. The artist's curves are keyed thirty times a second, and the file, like the reference, holds thirty keys a second. So three in four of the refits' keys fall between the file's. At the study's own frames the skin is up to 0.02 mm off in the idle, 6.2 mm in the walk, 4.6 mm in the attack and 22.4 mm in the run, where the mean is 0.67 mm. The idle hardly moves its legs, so nothing shows there.
3. **A file with every key on a frame never strays, and is 1.16 MB larger.** Written once more with 120 keys a second, which both rates divide, the file is within 0.08 mm of the study at its keys, between them and at the study's frames, in every clip. It is 7,259,788 bytes where the model here is 6,095,588. That file was measured and not kept. Which of the two the site should carry is the site's to decide.
4. **Nothing of the shape or the weights is lost.** The study shapes its skin with 14 shape keys held at fixed values. They are written into the skin once, so the file has no morph targets and a viewer does no work for a shape that never changes. No point of the skin hangs on more than four joints, which is all a viewer must carry, so no weight is dropped. All 28,633 points of the study's skin are drawn, 14,680 by a point of their own and 13,953 by that of a twin which rests in the same place and moves with them.
5. **In everything but the animal, the file is the reference.** It is 6,095,588 bytes and the reference 6,047,200, under the site's ceiling of 10,000,000. It has the same 84 joints by name and parent, the same 38,356 triangles, the four clips by name and length with the same number of keys, twelve textures of the same sizes, and five materials stated word for word as the reference states them. It asks a viewer for `EXT_texture_webp` and nothing else. It carries the artist's credit and licence and says what was changed.
6. **It is lit as the study is, which is a little less truly than the artist's animal.** Each normal in the file is within 0.005° of the study's own. Against the way its own surface faces, a normal of the file leans by 6.4° on average and the reference's by 5.0°, and 4.4% lean by more than 20° against 2.5%. The reshaping turned 34% of the normals by more than 5° from the artist's, as it had to where it turned the surface. The eyes and corneas, which no refit touched, have the reference's normals exactly. In the grey picture below I see no fault of shading. That is my reading of one picture.
7. **The site's viewer loads it, and frames the head off-centre.** A scratch copy of the site's build was served on this machine with this file in place of the reference, at desktop size and at 375 × 812. The viewer asked for the model once, after the tap, played idle and walk, and showed the whole animal and the head, with nothing in the console. Standing at the start of its idle the file's animal is 1.029 units long and the reference 0.993. Its snout is 0.065 units behind the reference's and its tail 0.102 units farther back, and its head joint is 0.025 units from the reference's, lower and farther back. Both stand on the ground. The site's head camera is fixed where the artist's head is, so the refitted head sits whole in the view, smaller and to one side, where the artist's fills it. This was not the parent's own checkout and not a phone.
8. **The crossing count cannot tell the file from the study, and it shifts with where the animal stands.** Over the 389 frames the eighth refit counted, the file's skin crosses itself in 23,742 pairs of triangles. The study's own skin, counted in the same place, crosses in 23,639, and the eighth refit, which counted it on its stand some metres away, saved 23,334. So moving the study's animal shifts the count by 305 pairs and exporting it by 103. In no frame are the pairs the very same, even in the idle, where no point of the file is more than 0.02 mm from the study's: 1,670 of the file's pairs are not among the study's and 1,567 of the study's are not among the file's, about one pair in 14. Two triangles with no corner in common count as a pair wherever they meet at all, so by my reading a pair that only just meets comes and goes with the last digits of where its corners are. The eighth refit's totals are therefore good to about 1.3%. Its findings rest on differences many times that.

This is a measured comparison of an editable file. It is not a corrected Tyrannosaurus.

![The reference above and the exported animal below, from the site's whole-animal camera](site-whole.webp)

*The reference file above, the file exported here below, at the start of the idle. Both are drawn by Blender's renderer from the site's whole-animal camera, with lights placed like the site's. The refitted animal is narrower, lower and longer, and stands farther back.*

![The same two files from the site's head camera](site-head.webp)

*The same two files from the site's head camera, which does not move. It was placed for the artist's head. The refitted animal's head is smaller, lower and farther back, so it sits low and to the right of the frame.*

![Both files in the attack](site-attack.webp)

*Both files 1.5 s into the attack, from the whole-animal camera.*

![Both files in the run](site-run.webp)

*Both files 0.4 s into the run, near where the file is farthest from the study between its keys.*

![Both files without textures](plain-whole.webp)

*Both files in plain grey, where shading that a texture would hide shows.*

A film of 22.8 s plays both files through the four clips, the reference above the exported animal. It is written to `build/` and is not in the repository.

## How far the file is from the study

Farthest any point of the skin is from where the study has it, in millimetres at the study's scale, with the mean in brackets. A key is a thirtieth of a second. Between keys is a quarter of the way from each key to the next, since half-way a straight blend of two rotations and an arc agree. The study's frames are the twenty-fourths of a second at which the eighth refit measured.

| Clip | Moments | At the keys | Between keys | At the study's frames | With 120 keys a second, at the study's frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Idle | 241 + 240 + 192 | 0.02 (0.0014) | 0.02 (0.0014) | 0.02 (0.0014) | 0.02 (0.0015) |
| Walk | 91 + 90 + 72 | 0.05 (0.0014) | 2.6 (0.0436) | 6.2 (0.1214) | 0.05 (0.0014) |
| Run | 37 + 36 + 29 | 0.08 (0.0014) | 11.2 (0.2865) | 22.4 (0.6745) | 0.08 (0.0014) |
| Attack | 121 + 120 + 96 | 0.08 (0.0014) | 2.6 (0.0163) | 4.6 (0.0288) | 0.08 (0.0014) |

## The file beside the reference

| | Reference | Exported here | With 120 keys a second |
| --- | ---: | ---: | ---: |
| Bytes | 6,047,200 | 6,095,588 | 7,259,788 |
| Textures, bytes | 3,023,640 | 2,995,868 | 2,995,868 |
| Points, triangles and weights, bytes | 2,395,000 | 2,466,036 | 2,466,036 |
| Clips, bytes | 404,332 | 405,100 | 1,569,052 |
| Morph targets, bytes | 0 | 0 | 0 |
| Keys in idle, walk, run and attack | 241, 91, 37, 121 | 241, 91, 37, 121 | 961, 361, 145, 481 |
| Points of the skin | 28,633 | 28,736 | 28,736 |
| Points of both eyes and corneas | 3,626 | 4,356 | 4,356 |
| Triangles | 38,356 | 38,356 | 38,356 |

A file holds a point once for each normal and each place on the texture it has, so the exported skin holds a few more points than the reference's for the same triangles. The eyes hold more for the same reason, with the same normals at every point that is where the reference has one. The reference was written by an earlier version of Blender's exporter.

## Where it stands

In the file's own axes, where Y is up and the animal faces +Z, at the start of the idle.

| | Reference | Exported here |
| --- | ---: | ---: |
| Length, units | 0.993 | 1.029 |
| Snout, Z | 0.498 | 0.432 |
| Tail, Z | -0.495 | -0.597 |
| Height, Y | 0.410 | 0.369 |
| Width, X | 0.252 | 0.193 |
| Head joint, X Y Z | -0.015, 0.334, 0.321 | -0.014, 0.314, 0.305 |
| Lowest point, Y | 0.0000 | 0.0000 |

## Crossings

Pairs of triangles of the skin that pass through each other, by the [motion check](../refit-motion-v1/README.md)'s count, summed over the frames the eighth refit counted.

| Clip | Frames | The file | The study in the same place | The study as the eighth refit saved it | Pairs only in the file | Pairs only in the study |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 192 | 8,594 | 8,480 | 8,401 | 780 | 666 |
| Walk | 72 | 4,684 | 4,666 | 4,624 | 348 | 330 |
| Run | 29 | 2,585 | 2,588 | 2,532 | 145 | 148 |
| Attack | 96 | 7,879 | 7,905 | 7,777 | 397 | 423 |
| All four | 389 | 23,742 | 23,639 | 23,334 | 1,670 | 1,567 |

## The technique and where it comes from

Nothing here is a new method. The file is written by Blender's own exporter, and what a viewer must draw from it is laid down by the format's specification. The study's part is to play the file by those rules with code that shares nothing with the exporter, and to set the result beside the study point for point.

| What | Source | How it is used here |
| --- | --- | --- |
| What a viewer must draw from a file | The [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), version 2.0.1, of the Khronos Group. Its section 3.5 places a node by a translation, a rotation and a scale, each under its parent. Section 3.7.3 moves a point of a skin by the weighted sum of its joints' matrices, each after its inverse bind matrix, and ignores the transform of the skinned mesh's own node. Section 3.7.2.2 applies morph targets before the skin. Section 5.8 says how a clip's keys are blended: straight for places and scales, along an arc for rotations, or held | Written out in plain NumPy in [`gltf_play.py`](../../../../tools/gltf_play.py), and used as the yardstick. Every distance in the first table is between this player's point and the study's |
| How a rig moves a skin | Linear blend skinning, as set out in [Jacobson, Deng, Kavan and Lewis 2014](https://doi.org/10.1145/2614028.2615427), *Skinning: real-time shape deformation*. It is what Blender's rig does here and what the specification asks of a viewer. One set of weights in a file holds [four joints to a point](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes) | The [seventh refit](../refit-v7/README.md) kept every point of the skin to four joints for this reason. Here that is checked and nothing is dropped |
| Writing the file | Blender 5.2.3's own glTF exporter, which names itself in the file as Khronos glTF Blender I/O v5.2.41, with the settings the reference and the [first export](../export-v1/README.md) were written with, less morph targets | The file. No code of this repository writes a point, a weight or a key into it |
| A second reader | Blender's own glTF importer | The file is opened again and its skin compared with the study at every key. It comes with the exporter, so it is a check on the player more than on the file |
| A third reader | The site's viewer, which draws with Three.js, in a scratch copy of the site's build as the [handoff guide](../../../../docs/histeclipse.md#deliver-or-roll-back-a-candidate) describes | Looked at, not measured |
| What the site needs of a file | The [handoff guide's list](../../../../docs/histeclipse.md#what-must-survive-a-new-export) and the checks the first export was held to, in [`candidate.py`](../../../../tools/candidate.py) and [`catalogue.py`](../../../../tools/catalogue.py) | Names, hierarchy, clips, textures, credit and size, each against the reference |
| Which point of the file is which point of the study | Blender's [KD-tree](https://docs.blender.org/api/current/mathutils.kdtree.html) over the points at rest, and four moments of the clips to tell apart points that rest in one place | A file holds a point once for each normal and place on the texture, so the two do not hold the same points in the same order |
| Whether a surface is lit truly | The angle between a stored normal and the mean of the faces about its point, weighted by their areas. It is plain geometry and no source is claimed for it | The file's skin and the reference's, each against its own surface |
| Finding where a skin passes through itself | The [motion check's](../refit-motion-v1/README.md#the-technique-and-where-it-comes-from) test | The file's skin in the frames the eighth refit counted |
| Checking the arithmetic | Blender's own rig and importer | On a made-up tube with two bones, one of them scaled unevenly, and a shape key: the player agrees with Blender's rig to within 0.0000004 units at the keys and 0.000004 between them |

One established tool was found and not used. The Khronos Group publishes a validator for glTF files, which is the usual first check of a new export. It is not on this machine and no download was made for this study, so the file has not been through it. The exporter's own option to leave out keys that repeat was on, as for the reference. No other way of thinning keys was tried.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal | The study the [eighth refit](../refit-v8/README.md#reproduce) builds under `build/`, and its [`refit.json`](../refit-v8/refit.json), SHA-256 `cf6eac556ef219c8fb5c42615ac9b54e97a2cfa121649441746fd9ae36526366` | As the eighth refit: the model by AnimalAnimator.com, CC BY 4.0, reshaped towards hulls adapted from Dempsey (2025), CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts and never saved over. Its last animal is exported: skin, tongue, eyes and corneas, the rig and the four clips that animal plays. No hull is exported |
| The reference | [`tyrannosaurus.glb`](../../reference/tyrannosaurus.glb) as the [manifest](../../manifest.json) records it | CC BY 4.0, AnimalAnimator.com | For its names, hierarchy, clips, textures, materials and normals, and for where its animal stands. It is not changed |
| The specification | glTF 2.0, version 2.0.1, 11 October 2021, the Khronos Group | Cited | Its sections on nodes, skins, morph targets and animations, through notes taken from the page for this study. It was not read line by line and nothing of it is copied |
| The exporter and the importer | Blender 5.2.3 | Used as a tool | As they come, with no change |
| The site's viewer | A scratch copy of the parent's build, made on 24 December 2026 from the snapshot the [handoff guide](../../../../docs/histeclipse.md#find-the-right-version) names | The parent project's. Nothing of it is in this repository | Served on this machine only, with this file in place of the reference and then the reference put back |

No hull file is copied into this repository, and the model file is written under `build/`, which is not in it either.

## What was done

1. **The eighth refit's study is opened and nothing is saved over it.** The run checks that the animal stands at the scale that refit's numbers give and plays the clips they name.
2. **The animal is measured before anything is changed.** Every point of the skin, the tongue, the eyes and the corneas is taken in the rig's own space at each of the 490 keys, at 486 moments a quarter of the way from a key to the next, and at the 389 frames the eighth refit measured.
3. **Everything else is taken out, in memory.** The animal is taken off its stand, which holds its place and its 10.798 m to a unit, so the file is in the reference's units and about one unit long.
4. **The 14 shape keys are written into the skin.** The refits hold each at a fixed value. The skin's rest shape takes their sum and the keys are removed.
5. **Everything is named as the reference names it**: the rig, the six meshes and the four clips. The clips of the other animals are removed.
6. **The clips are set to thirty frames a second, each key at the moment it had.** A key within a thousandth of a frame of a whole one is put on it, and the largest such move is 0.000015 of a frame. The refits' keys, made at twenty-four a second, fall between frames and are left there.
7. **The textures are sized as the reference's** and written as WebP at quality 88.
8. **Blender's exporter writes the file**, sampling every bone at every thirtieth of a second.
9. **The file is tidied as the first export's was.** The skin and the tongue are moved to the root of the scene, where the reference has them. White vertex colours would be dropped, and there were none. The credit, the licence and a sentence on what was changed are written into it.
10. **The file is read back and checked against the reference**: size, joints, hierarchy, clips, textures, materials and what it asks of a viewer.
11. **Each point of the file is matched to the study's point that rests in the same place**, and each point of the study to a point of the file that draws it.
12. **The file is played by the specification's rules** at every moment taken in step 2, and each point is set beside the study's.
13. **The file is written once more with 120 keys a second** and played the same way, to say what the thirty cost. That file is not kept.
14. **The normals are compared**: the file's with the study's own, with the artist's at the same place on the texture, and with the way the file's own surface faces.
15. **The crossings are counted** in the file's skin and in the study's own, both standing in the same place, in each of the 389 frames.
16. **Blender's importer opens the file** and the imported skin is set beside the study at every key.
17. **The pictures are drawn** by Blender's renderer from the site's two cameras, the reference imported the same way and drawn above. The film is drawn by Blender's Workbench.
18. **The file is tried in a scratch copy of the site's build**, and the reference put back after.

## Limits

- **A file that draws the study's animal is no nearer a Tyrannosaurus than the study is.** Everything the [eighth refit](../refit-v8/README.md#limits) says of its animal holds for this file. The clips are animation made by hand and changed here, and no frame is measured motion.
- **Thirty keys a second is the reference's rate, not a finding.** It keeps the file the size the site already carries. It is also why the run strays by 22 mm for a moment. With 120 keys a second nothing strays and the file is 1.16 MB larger. Rates between the two, and thinning the finer keys, were not tried here. A [later study](../export-keys-v1/README.md) tries both on the tenth refit's animal.
- **Between keys a viewer may blend otherwise.** The specification says a viewer should take the arc between two rotations. One that blends straight differs from the arc by less the nearer the keys are. The player here takes the arc.
- **One reader is not every viewer.** The player follows the specification as I read it. Blender's importer and the site's viewer agree with it as far as each was asked: the importer at the keys, the site's viewer by eye. The file has not been through the Khronos validator.
- **The site's viewer was looked at, not measured.** Idle and walk were watched for a few seconds each at two sizes. The site does not play the run or the attack. Its credit still reads as it does for the reference and does not name the reshaping, because it is fixed in the parent's source.
- **The head view was made for another head.** The site's head camera stays where the artist's head is. Framing the refitted head as well would be a change to the parent's camera or to where the animal stands, and neither was made.
- **The pictures here are Blender's, not the site's.** They use the site's cameras and lights placed like the site's. The site's own renderer draws tone and shadow otherwise.
- **The shading is the study's.** The refits moved the skin and Blender turned its normals with it. Whether a normal map made for the artist's surface still reads well on the reshaped one was judged from two pictures.
- **A count of pairs changes with rounding.** One pair in fourteen differs between the file and the study it draws to within 0.08 mm.
- **The matching trusts where points rest.** A point of the file is taken for the study's point that rests in the same place, and where two rest together they are told apart at four moments of the clips.
- **A second run wrote this file's bytes only on one thread.** This was found a day later, by the [second export](../refit-export-v2/README.md#written-again-and-again). On all ten threads of this machine 9 of 25 runs wrote another file than this one, parting from it in one or two numbers of its tangent vectors by 0.0001 and in nothing else. On one thread 26 runs wrote one file, and it is the file whose hash was first saved here. [`export.json`](export.json) is as it was, with one line added to say the file was written on one thread.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine. The file was not put into the parent's own checkout, and HistEclipse is unchanged.

## Reproduce

Build the [eighth refit](../refit-v8/README.md#reproduce) first. Then:

```bash
just refit-export --film
```

```bash
just refit-export --verify --no-views
```

```bash
just refit-export-check
```

The first opens `build/tyrannosaurus-rex/refit-v8/adult-knees.blend`, writes `build/tyrannosaurus-rex/refit-export-v1/tyrannosaurus.glb`, and writes the numbers and the pictures here. It took about 7 minutes here, film included. `--film` needs ffmpeg. The second exports again and compares every number with [`export.json`](export.json). Both need the eighth refit's study, which is built from hulls that are not in this repository, so neither runs in CI.

Since the [second export](../refit-export-v2/README.md), 27 December 2026, the recipe starts Blender on one thread and the second command also sets its file beside the kept one byte for byte, leaving the kept one as it is. `just refit-export --no-views --again 25` writes the model 25 times more on one thread and 25 on all, and saved [`again.json`](again.json). A run without pictures or film took under 2 minutes on one thread.

The third needs only Blender. It builds a made-up tube on two bones with a shape key, has Blender export it, plays the file with the player here and sets it beside Blender's own rig and Blender's importer. CI runs it.

The run fails if Blender was not started on one thread, if a run that compares writes a file that differs from the kept one in any byte, if the study's animal is not at the scale the eighth refit's numbers give, if a point of the file rests where no point of the study does, if a point of the study that a triangle uses is drawn by no point of the file, if the file lacks a part or its joints are not the reference's, if it fails the catalogue's own checks of a model against the reference, if it carries a morph target, or if it asks a viewer for more than the site's can load. Nothing in it is a pass or a fail for the animal. How far the file may stray from the study is reported and not ruled on.

The player is in [`gltf_play.py`](../../../../tools/gltf_play.py): reading an accessor, a rotation as a matrix, the arc between two rotations, blending between keys, where every node stands at a moment, and where a skin's points are drawn. Its tests on made-up files are in [`test_gltf_play.py`](../../../../tests/test_gltf_play.py), and the tests of the numbers saved here are in [`test_refit_export.py`](../../../../tests/test_refit_export.py). [`export_refit.py`](../../../../tools/export_refit.py) is the study itself.
