# Refit export V3 · The twelfth refit's adult written as a glTF file, keyed where its motion needs a key

27 December 2026 · Adult T. rex · Blender 5.2.3 · Local candidate under `build/`, not published · Specialist review pending

[Every number](export.json) · [Written again and again](again.json) · [Crossing depth: which crossings this file and its study disagree on, and why](../crossing-depth-v1/README.md) · [Twelfth refit: the animal exported here](../refit-v12/README.md) · [How such a file is keyed: the study this export follows](../export-keys-v1/README.md) · [Second export: the tenth refit's animal](../refit-export-v2/README.md) · [First export of a refit](../refit-export-v1/README.md) · [Eleventh refit: the flanks this animal has](../refit-v11/README.md) · [What HistEclipse needs of a new export](../../../../docs/histeclipse.md#what-must-survive-a-new-export) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md)

**Question** — The [second export](../refit-export-v2/README.md) wrote the tenth refit's animal with thirty keys a second, and between those keys its file strays from the study by up to 20.7 mm. A [study of the keys](../export-keys-v1/README.md) then thinned a file of that animal with a tool of its own and came within 0.25 mm in fewer bytes. Two refits on, the animal has wider flanks and a right knee turned a third time, and neither refit's animal was exported. Can the export itself be told to key a file where its motion needs a key? Does the [twelfth refit](../refit-v12/README.md)'s animal then come out as near its study and as small, and the same bytes on a second run?

**Result** — Yes to each. An export job may now give its keys a tolerance. Given 0.01 mm, the keys study's own, the twelfth refit's animal is written as a file of 6,027,084 bytes that is within 0.25 mm of its study at each of the 3,892 moments compared and at the study's own frames. The same animal written by the same run with thirty keys a second is 68,640 bytes larger and strays by 20.7 mm in the run, 12.2 mm in the attack and 6.2 mm in the walk. The file is 20,116 bytes smaller than the reference, as the keys study's file was and neither earlier export is. On one thread a second run and 25 more each wrote that file again, byte for byte. A copy of the site's viewer loads it. Keying it this way does not bring the count of its crossings nearer the study's.

1. **At every moment compared the file draws the study's animal to a quarter of a millimetre.** The four clips were compared at each 120th of a second and three tenths of the way from each to the next, 3,892 moments, and again at each thirtieth, a quarter past each thirtieth and at the study's own frames. The skin is never more than 0.24 mm from the study's in the idle, 0.10 mm in the walk, 0.08 mm in the run and 0.25 mm in the attack, and 0.018 mm on average at most. The tongue, eyes and corneas are within 0.14 mm. Blender's own importer puts the skin within 0.25 mm at the 490 thirtieths.
2. **With thirty keys a second the same animal strays by 20.7 mm, and farther in the attack than the tenth refit's did.** The same run wrote this animal with thirty keys a second, measured that file and did not keep it. It is within 0.08 mm at its keys and strays between them by 6.2 mm in the walk, 20.7 mm in the run and 12.2 mm in the attack. The tenth refit's animal strayed by 9.7 mm in the attack, at 3.04 s. This one strays by 9.7 mm there still and by 12.2 mm at 1.25 s, the study's frame 30. That is the one frame of the attack at which the twelfth refit's search tried a knee and the tenth's had not. That the new stray is the knee's is my reading of where it falls, and which point of the skin is farthest was not looked up.
3. **The file is smaller than the reference, and than the same animal keyed thirty times a second.** It is 6,027,084 bytes. The reference is 6,047,200, the thirty-key file of this animal 6,095,724 and the file with 120 keys a second 7,259,928, against the site's ceiling of 10,000,000. Its clips take 317,164 bytes where the reference's take 404,332 and thirty keys a second 405,100. Textures, points and weights take the bytes they took in the second export.
4. **17,938 keys are kept of 99,563, and no key left out matters by more than a hundredth of a millimetre.** Blender wrote the animal with a key at every 120th of a second, and the keys were thinned farthest first: a key is left out only if a viewer blending its two kept neighbours would put a point a metre from the joint within 0.01 mm of where the key had it. Of the file's 1,008 values, 229 had a key at every 120th and were thinned, and the other 779 already had two keys, for a value that does not move. The farthest key left out is 0.009997 mm off. Thirty keys a second is 26,231 keys. The busiest value keeps 185 keys in the idle, 137 in the walk, 72 in the run and 152 in the attack, where thirty a second gives every value 241, 91, 37 and 121. So the idle needs fewer keys than it had and the other three need more at their busiest joint.
5. **The keys kept are the tenth refit's animal's to within five.** The keys study kept 17,943 for the tenth refit's animal at the same tolerance. The idle and the walk keep the very same number here, 4,599 and 5,657, because the two animals play the same idle and walk. The run keeps 2,850 and the attack 4,832, where the knee is turned otherwise.
6. **Nothing of the shape or the weights is lost.** The study shapes its skin with 16 shape keys held at fixed values, one more than the tenth refit's: the eleventh refit's flanks. They are written into the skin once and the file has no morph targets. No point of the skin hangs on more than four joints, so no weight is dropped. All 28,633 points of the study's skin are drawn, 14,680 by a point of their own and 13,953 by that of a twin which rests in the same place and moves with them.
7. **In everything but the animal and its keys, the file is the reference and the second export.** It has the reference's 84 joints by name and parent, its 38,356 triangles, its four clips by name and length, its textures at the same sizes and five materials stated word for word. It asks a viewer for `EXT_texture_webp` and nothing else, and carries the artist's credit and licence. Its sentence on what was changed now names the flanks and says the file is keyed where the motion needs a key.
8. **It is lit as the study is.** Each normal in the file is within 0.005° of the study's own. Against the way its own surface faces, a normal of the file leans by 6.42° on average, the second export's by 6.41° and the reference's by 5.0°, and 4.5% lean by more than 20° against the reference's 2.5%. The eyes and corneas have the reference's normals exactly. In the grey picture below I see no fault of shading on the flank. That is my reading of one picture.
9. **The site's viewer loads it and plays it.** In the scratch copy of the site's build the earlier exports were tried in, this file was served in place of the reference, at desktop size and at 375 × 812. The viewer asked for no model before the tap and for one after it, showed the animal, played the walk, went back to standing, showed the head and returned to the globe at the address it was opened from, with nothing in the console. The file it was served was this one by its hash, taken at desktop size. At the start of its idle the animal stands where the second export's does to every digit saved. The site plays the idle and the walk only, so of what the thinning mends it shows the walk's 6.2 mm and not the run or the attack. This was not the parent's own checkout and not a phone, and nothing was measured there.
10. **Keying by need does not make the file's crossings the study's.** Over the 389 frames the twelfth refit counted, the file's skin crosses itself in 23,618 pairs of triangles and the study's own skin, counted in the same place, in 23,558. The thirty-key file of the same animal crosses in 23,598. At those frames the thirty-key file is up to 20.7 mm from the study and this file never more than 0.25 mm, yet in no frame of either are the pairs the very same. 2,846 pairs are in this file or the study and not in both, and 2,968 for the thirty-key file. In the walk this file has more such pairs than the thirty-key file, 594 for 585. So most of what the count sees differently is not the stray between keys. What it is was not found here.
11. **On one thread every run writes the same bytes, thinning and all.** A second run gave every saved number and wrote the kept file again, byte for byte. Written 25 times more on one thread, each time by a Blender of its own, the file came out the same every time. On all ten threads none of 25 runs wrote it. They wrote ten other files, each parting from the model in one to four numbers of its tangent vectors by 0.0001, five different numbers in all. That is the [second export](../refit-export-v2/README.md)'s finding again, and the thinning adds nothing to it: no key differed in any run.
12. **A job that gives no tolerance writes what it wrote before.** After the change the first and the second export were each run again to compare. Each gave every number it had saved and wrote its kept file again, byte for byte. A tolerance must be a length above nothing and no more than a millimetre, and a job is refused before Blender opens anything if it is not.

This is a measured comparison of an editable file. It is not a corrected Tyrannosaurus.

![The reference above and the exported animal below, from the site's whole-animal camera](site-whole.webp)

*The reference file above, the file exported here below, at the start of the idle. Both are drawn by Blender's renderer from the site's whole-animal camera, with lights placed like the site's. The refitted animal is narrower, lower and longer, and stands farther back.*

![The same two files from the site's head camera](site-head.webp)

*The same two files from the site's head camera, which does not move. It was placed for the artist's head. The refitted animal's head is smaller, lower and farther back, so it sits low and to the right of the frame.*

![Both files in the attack](site-attack.webp)

*Both files 1.5 s into the attack, from the whole-animal camera.*

![Both files in the run](site-run.webp)

*Both files 0.4 s into the run, near where a file with thirty keys a second is farthest from the study.*

![Both files without textures](plain-whole.webp)

*Both files in plain grey, where shading that a texture would hide shows.*

A film of 22.8 s plays both files through the four clips, the reference above the exported animal. It is written to `build/` and is not in the repository. It sets the file beside the reference and does not show how far the file is from the study.

## How far the file is from the study

Farthest any point of the skin is from where the study has it, in millimetres at the study's scale, with the mean in brackets. The study's frames are the twenty-fourths of a second at which the twelfth refit measured. The last two columns are the farthest at any of the five kinds of moment.

| Clip | Moments | At each thirtieth | A quarter past each thirtieth | At the study's frames | At each 120th | Three tenths past each 120th | Same animal, thirty keys a second | Same animal, 120 keys a second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 241 + 240 + 192 + 961 + 960 | 0.24 (0.0175) | 0.21 (0.0161) | 0.22 (0.0163) | 0.24 (0.0163) | 0.24 (0.0162) | 0.02 | 0.02 |
| Walk | 91 + 90 + 72 + 361 + 360 | 0.10 (0.0095) | 0.09 (0.0095) | 0.10 (0.0100) | 0.10 (0.0095) | 0.09 (0.0094) | 6.2 | 0.06 |
| Run | 37 + 36 + 29 + 145 + 144 | 0.08 (0.0012) | 0.08 (0.0015) | 0.08 (0.0012) | 0.08 (0.0014) | 0.08 (0.0015) | 20.7 | 0.08 |
| Attack | 121 + 120 + 96 + 481 + 480 | 0.25 (0.0131) | 0.24 (0.0125) | 0.25 (0.0135) | 0.25 (0.0125) | 0.25 (0.0126) | 12.2 | 0.08 |

The file is farthest from the study 3.33 s into the attack and 7.77 s into the idle. The thirty-key file of the same animal, by kind of moment:

| Clip | At each thirtieth | A quarter past each thirtieth | At the study's frames | At each 120th | Three tenths past each 120th |
| --- | ---: | ---: | ---: | ---: | ---: |
| Idle | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| Walk | 0.06 | 2.6 | 6.2 | 6.2 | 4.7 |
| Run | 0.08 | 10.4 | 20.7 | 20.7 | 17.6 |
| Attack | 0.08 | 9.7 | 12.2 | 12.2 | 10.4 |

## The keys

| Clip | Seconds | Keys with one at every 120th | Kept | Share kept | Most keys of one value, kept | With thirty a second | With 120 a second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 8 | 38,864 | 4,599 | 12% | 185 | 241 | 961 |
| Walk | 3 | 24,916 | 5,657 | 23% | 137 | 91 | 361 |
| Run | 1.2 | 10,371 | 2,850 | 27% | 72 | 37 | 145 |
| Attack | 4 | 25,412 | 4,832 | 19% | 152 | 121 | 481 |
| All four | | 99,563 | 17,938 | 18% | | | |

A value is one joint's place, turn or size in one clip, 1,008 in all. The file keys its values at 138 different sets of moments. The farthest key left out would have moved a point a metre from its joint by 0.009997 mm if it is a turn, 0.009989 mm if it is a place, and 0.0069 mm in a metre if it is a size.

## The file beside the reference and the second export

| | Reference | Second export | Exported here | Same animal, thirty keys a second | Same animal, 120 keys a second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bytes | 6,047,200 | 6,095,640 | 6,027,084 | 6,095,724 | 7,259,928 |
| Textures, bytes | 3,023,640 | 2,995,868 | 2,995,868 | 2,995,868 | 2,995,868 |
| Points, triangles and weights, bytes | 2,395,000 | 2,466,036 | 2,466,036 | 2,466,036 | 2,466,036 |
| Clips, bytes | 404,332 | 405,100 | 317,164 | 405,100 | 1,569,052 |
| Morph targets, bytes | 0 | 0 | 0 | 0 | 0 |
| Shape keys written into the skin | | 15 | 16 | 16 | 16 |
| Keys in all | | 26,231 | 17,938 | 26,231 | 99,563 |
| Most keys of one value in idle, walk, run and attack | 241, 91, 37, 121 | 241, 91, 37, 121 | 185, 137, 72, 152 | 241, 91, 37, 121 | 961, 361, 145, 481 |
| Points of the skin | 28,633 | 28,736 | 28,736 | 28,736 | 28,736 |
| Triangles | 38,356 | 38,356 | 38,356 | 38,356 | 38,356 |
| Length at the start of the idle, units | 0.993 | 1.029 | 1.029 | | |

The thirty-key file of this animal is 84 bytes longer than the second export, which is the longer sentence on what was changed. Where the animal stands is the first export's [table](../refit-export-v1/README.md#where-it-stands), number for number.

## Crossings

Pairs of triangles of the skin that pass through each other, by the [motion check](../refit-motion-v1/README.md)'s count, summed over the frames the twelfth refit counted. The last four columns are the thirty-key file of the same animal, counted the same way against the same study.

| Clip | Frames | The file | The study in the same place | The study as the twelfth refit saved it | Pairs only in the file | Pairs only in the study | Frames with the same count | Thirty keys: the file | Pairs only in the file | Pairs only in the study | Frames with the same count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 192 | 8,135 | 8,105 | 8,020 | 616 | 586 | 35 | 8,192 | 685 | 598 | 26 |
| Walk | 72 | 4,664 | 4,656 | 4,618 | 301 | 293 | 10 | 4,643 | 286 | 299 | 9 |
| Run | 29 | 2,646 | 2,656 | 2,600 | 123 | 133 | 6 | 2,642 | 135 | 149 | 6 |
| Attack | 96 | 8,173 | 8,141 | 8,019 | 413 | 381 | 12 | 8,121 | 398 | 418 | 13 |
| All four | 389 | 23,618 | 23,558 | 23,257 | 1,453 | 1,393 | 63 | 23,598 | 1,504 | 1,464 | 54 |

No frame of either file has just the study's pairs. Moving the study's animal off its stand shifts its own count by 301 pairs and exporting it by 60, so the twelfth refit's totals are good to about 1.3%.

## Written again and again

Each run is a Blender of its own that opens the study afresh and writes the model as a whole run does, thinning included, measuring nothing. Every file is set beside the model the run that asked had just written on one thread. This machine has 10 threads. The numbers are in [`again.json`](again.json) and, for the second export, in its own [`again.json`](../refit-export-v2/again.json).

| | The twelfth refit's animal | The tenth refit's animal, as the second export wrote it |
| --- | ---: | ---: |
| Runs on one thread, besides the run that asked | 25 | 25 |
| Different files among them and the model | 1 | 1 |
| Runs on all threads | 25 | 25 |
| Of those, the model byte for byte | 0 | 5 |
| Different files among them and the model | 11 | 7 |
| Numbers that differ from the model in a run: fewest, middle, most | 1, 1, 4 | 0, 1, 3 |
| Different numbers that differ in any run | 5 | 4 |
| What those numbers are | tangents | tangents |
| Largest difference | 0.0001 | 0.0001 |
| Numbers of tangents in the file | 136,332 | 136,332 |

Every one of a file's tangent numbers is a number of four decimals, so a difference of 0.0001 is one step of the last decimal. The first run of this export wrote the model three times more of each kind before the 25 were asked for: on one thread all three were the model, and on all threads none was.

## The technique and where it comes from

Nothing here is new. The file is written by Blender's own exporter with a key at every 120th of a second, its keys are thinned by the procedure the [keys study](../export-keys-v1/README.md#the-technique-and-where-it-comes-from) tried and by that study's own code, and the thinned file is judged as each export judged its file.

| What | Source | How it is used here |
| --- | --- | --- |
| Dropping the keys a viewer would put back | The procedure of Ramer (1972) and of Douglas and Peucker (1973), as the keys study took it from secondary accounts: keep the two ends, find the key between them farthest from what the ends give, keep it if it is farther than a tolerance, and do the same on either side of it. Neither paper was read | `keyed` in [`export_refit.py`](../../../../tools/export_refit.py) hands the file to `thinned` in [`gltf_keys.py`](../../../../tools/gltf_keys.py), which is not changed. The tolerance is the job's: 0.01 mm at a metre from the joint, the one the keys study kept |
| What a viewer draws between two keys | The [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), version 2.0.1: a value keyed as `LINEAR` is blended along a straight line, and a rotation along the arc between its two keys | The blend a key is compared with when it is thinned, and the rule the finished file is played by, in [`gltf_play.py`](../../../../tools/gltf_play.py) |
| Whether the thinned file is still a lawful file | The same specification: a keyed value's moments are single floats that rise, the file states their least and most, and there is one value for each moment | `faults` in `gltf_keys.py` is asked of the file before it is kept. It is not the Khronos validator, which is not on this machine |
| Whether a build can be repeated | The practice of [reproducible builds](https://reproducible-builds.org/docs/definition/): the same source, environment and instructions give a copy that is the same bit for bit | A second run's file is set beside the kept one byte for byte, as the second export set it up, and the thinning is now part of what must repeat |
| Writing the file | Blender 5.2.3's glTF exporter, Khronos glTF Blender I/O v5.2.41, on one thread | Asked for the animal twice, once at thirty frames a second and once at 120, with nothing else changed between the two |

glTF Transform's `resample` is the existing tool for thinning a file's keys. It is not on this machine and was not used. What the keys study found of the rule it follows was found with that rule written again from a reading of its source, and says nothing of what the tool itself would write from this file.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal | The study the [twelfth refit](../refit-v12/README.md#reproduce) builds under `build/`, and its [`refit.json`](../refit-v12/refit.json), SHA-256 `c44cb5542e3526e3bc5e450dba1bb669b42d7ff5e987e1ac2779c7ab8a208806` | As the twelfth refit: the model by AnimalAnimator.com, CC BY 4.0, reshaped towards hulls adapted from Dempsey (2025), CC BY 4.0, its belly and flanks brought to rules fitted to scans of three living animals. See [credits](../../../../CREDITS.md) | Opened without running its scripts and never saved over. Its last animal is exported: skin, tongue, eyes and corneas, the rig and the four clips that animal plays. No hull is exported |
| The reference | [`tyrannosaurus.glb`](../../reference/tyrannosaurus.glb) as the [manifest](../../manifest.json) records it | CC BY 4.0, AnimalAnimator.com | As in the earlier exports. It is not changed |
| The specification | glTF 2.0, version 2.0.1, the Khronos Group | Cited | As in the earlier exports and the keys study. Nothing of it is copied |
| The exporter and the importer | Blender 5.2.3 | Used as a tool | As they come, with no change |
| The site's viewer | The scratch copy of the parent's build the earlier exports were tried in | The parent project's. Nothing of it is in this repository | Served on this machine only, with this file in place of the reference and then the reference put back and checked by its hash |

No hull file is copied into this repository, and the model file is written under `build/`, which is not in it either.

## What was done

1. **A job was given a tolerance for its keys.** [`refit_export_job.py`](../../../../tools/refit_export_job.py) lets a job say how far a key left out may move a point a metre from its joint. The two earlier jobs say nothing and are written as before.
2. **The twelfth refit was given a job** that names its study, its numbers and what the export calls what it makes, with a tolerance of 0.01 mm.
3. **The study was exported by the earlier exports' steps**: measured before anything is changed, taken off its stand, its 16 shape keys written into the skin, named as the reference, written by Blender's exporter at thirty frames a second, tidied and checked against the reference.
4. **It was written once more with a key at every 120th of a second, and that file's keys were thinned** farthest first to the job's tolerance. The thinned file was packed again, asked for faults, and kept as the model. The thirty-key file and the 120 file stay under `build/` as working files.
5. **The model's points were matched to the study's through the thirty-key file**, which has the same points in the same order. The run stops if it does not.
6. **All three files were played by the specification's rules** at each thirtieth, a quarter past it, the study's frames, each 120th and three tenths past it, and set beside the study point by point.
7. **The model's normals were compared, its crossings counted, and it was opened by Blender's importer and drawn.** The thirty-key file's crossings were counted too.
8. **Both earlier exports were run again to compare**, to see that a job with no tolerance is written as it was.
9. **The model was run again to compare, and written again and again** by Blenders of their own on one thread and on all.
10. **It was tried in the scratch copy of the site's build**, and the reference put back.

## Limits

- **A file that draws the study's animal is no nearer a Tyrannosaurus than the study is.** Everything the [twelfth refit](../refit-v12/README.md#limits) says of its animal holds for this file. The clips are animation made by hand and changed here, and no frame is measured motion.
- **The tolerance is the keys study's, chosen on another animal.** 0.01 mm was the finest of six whose file of the tenth refit's animal was no larger than its thirty-key file. No other tolerance was tried on this animal.
- **One tolerance serves every joint, and it is not what the skin does.** A key is judged by what its own joint does to a point a metre away. The skin ends up 0.25 mm from the study because a point hangs from a chain of joints and what each is allowed adds up.
- **Where thirty keys a second were right, this file is a little farther from the study.** In the idle it is 0.24 mm off where the thirty-key file is 0.02 mm off, and at the thirtieths of every clip it is within 0.25 mm where that file is within 0.08 mm.
- **Compared at some moments, not at every moment.** They are each 120th of a second, one place between each two, each thirtieth, one place between each two of those, and the study's frames. A viewer draws at whatever moment its clock gives it.
- **Thinned from 120 keys a second, not from the study's own curves, and only with straight blends.** `CUBICSPLINE` could follow a bend with fewer keys. The reference has none.
- **The crossings are not nearer the study's, and why was not found.** The count differs from the study's in about as many pairs as the thirty-key file's does. Rounding in the file, the points drawn by a twin and the importer's own arithmetic were not told apart. The [crossing-depth study](../crossing-depth-v1/README.md) has since found why, and it is the count and not the skin: Blender's search has two triangles on one corner as a pair, or not, by the order their corners are listed in. Counted by the length each pair shares, with a floor of a tenth of a millimetre, this file has the study's pairs in 387 of 389 frames.
- **The eleventh refit's animal is still not exported.** Only its flanks are, as part of this animal.
- **The same bytes on one machine.** One thread gave one file in every run tried, on one machine with one build of Blender. The sample is 25 runs of each kind, and a difference that comes once in a hundred runs would likely not be among them.
- **The film sets the file beside the reference.** It does not show the file against its study, and a quarter of a millimetre would not show in it if it did.
- **The site's viewer was looked at, not measured.** Idle, walk, the way back to standing and the head view were watched for a few seconds each at two sizes. The file's hash was taken at desktop size only. The site does not play the run or the attack, where the keys matter most. Its credit does not name the reshaping, because it is fixed in the parent's source.
- **The file was checked against the rules for keys by code written here**, not by the Khronos validator. glTF Transform was not run on it.
- **The earlier exports' limits hold here**: one reader is not every viewer, the head view was made for another head, the pictures are Blender's and not the site's, the shading is the study's, and the matching trusts where points rest.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine. The file was not put into the parent's own checkout, and HistEclipse is unchanged.

## Reproduce

Build the [twelfth refit](../refit-v12/README.md#reproduce) first. Then:

```bash
just refit-export --of refit-v12 --film
```

```bash
just refit-export --of refit-v12 --verify --no-views
```

```bash
just refit-export --of refit-v12 --no-views --again 25
```

```bash
just refit-export-check
```

The first opens `build/tyrannosaurus-rex/refit-v12/adult-knees-flank.blend`, writes `build/tyrannosaurus-rex/refit-export-v3/tyrannosaurus.glb`, and writes the numbers and the pictures here. It took under 10 minutes here, film included. `--film` needs ffmpeg. The second exports again, compares every number with [`export.json`](export.json) and sets its file beside the kept one, which it leaves as it is. It took a little over 4 minutes. The third writes the model 50 times more and saves [`again.json`](again.json). It took about 15 minutes here. All three need the refit's study, which is built from hulls that are not in this repository, so none runs in CI.

The fourth needs only Blender. It checks that each job is sound, has Blender write a made-up tube twice and requires the two files to be one, thins the tube's keys and requires it to be drawn where it was, and then checks the player as before. CI runs it.

The run fails for every reason the second export's does. It also fails if the job's tolerance is not a length a job may give, if the thirty-key file and the 120 file do not have the same points, if the thinned file breaks a rule for keys, or if a key left out is farther than the tolerance. Nothing in it is a pass or a fail for the animal.

What a run is told is in [`refit_export_job.py`](../../../../tools/refit_export_job.py) with its tests in [`test_export_job.py`](../../../../tests/test_export_job.py). The thinning is in [`gltf_keys.py`](../../../../tools/gltf_keys.py) with its tests on made-up clips in [`test_gltf_keys.py`](../../../../tests/test_gltf_keys.py). The tests of the numbers saved here are in [`test_refit_export_third.py`](../../../../tests/test_refit_export_third.py). [`export_refit.py`](../../../../tools/export_refit.py) is the study itself.

**Checks** — A second run gave the saved numbers and wrote the kept file again, byte for byte. The file was then written twenty-five times more on one thread and twenty-five on all threads, with the result given above. `just test` passes with nothing skipped, 1,248 tests, 30 of them new. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass. `just blender-check study`, `just refit-export-check` and `just export-keys-check` pass. `export_refit.py` and `refit_export_job.py` were changed so that a job can name a tolerance, and its file is then keyed where its motion needs a key. After that change both earlier exports' own `--verify` runs and the keys study's were repeated, and each wrote its file again, byte for byte. Every link on this page and on the pages changed with it leads somewhere. The film is H.264 at 1280 by 1280, 22.8 seconds, and stills from it were looked at. The five pictures were looked at as they are saved here.

Model by AnimalAnimator.com, CC BY 4.0, with lengths, widths, skin, weights and two clips changed here. Bone hulls adapted from Dempsey (2025), CC BY 4.0. The belly's and the flanks' factors are this project's, from the scans of Macaulay et al. (2023), CC BY 4.0. No endorsement by any of these authors is implied.
