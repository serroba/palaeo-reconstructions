# Refit export V2 · The tenth refit's adult written as a glTF file, and written again

27 December 2026 · Adult T. rex · Blender 5.2.3 · Local candidate under `build/`, not published · Specialist review pending

[Every number](export.json) · [Written again and again](again.json) · [Tenth refit: the animal exported here](../refit-v10/README.md) · [First export of a refit: the eighth's animal](../refit-export-v1/README.md) · [How such a file is keyed: fewer keys, and nearer the study](../export-keys-v1/README.md) · [Third export: the twelfth refit's animal, keyed that way](../refit-export-v3/README.md) · [Ninth refit: the belly this animal has](../refit-v9/README.md) · [What HistEclipse needs of a new export](../../../../docs/histeclipse.md#what-must-survive-a-new-export) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md)

**Question** — The [first export](../refit-export-v1/README.md) wrote the eighth refit's animal as one glTF file and found that a viewer would draw the study's animal at every key. Two refits on, the animal has a deeper belly and a right knee turned farther. Told only which refit to write, does the same export draw the [tenth refit](../refit-v10/README.md)'s animal as closely? And does a second run of an export write the file the first run wrote?

**Result** — Yes to the first. To the second, not as the first export was run, and yes on one thread. The file draws the tenth refit's animal to 0.08 mm at each of the 490 keys and is the first export's file in size, names, textures and credit. Between keys it strays by 20.7 mm for a moment in the run and by 9.7 mm in the attack, twice the first export's there, at the frame where the knee that was turned farther starts back. A copy of the site's viewer loads it. Run on every thread the machine has, as the first export was, Blender's exporter wrote another file than the kept one in 20 of 25 runs for this animal and in 9 of 25 for the eighth refit's. Up to three of the 136,332 numbers of its tangent vectors came out a ten-thousandth apart and nothing else differed. On one thread all 26 runs of each animal wrote the same bytes, so the export now runs on one thread and a second run is held to the first byte for byte.

1. **At every key the file draws the study's animal.** The four clips have 490 keys, thirty a second. At each of them every point of the skin is within 0.08 mm of the study's, and within 0.0019 mm on average. The tongue, eyes and corneas are within 0.006 mm. Blender's own importer puts the skin within 0.08 mm at the same keys. The first export's file was as near at its keys, 0.08 mm, with a mean of 0.0014 mm.
2. **Between keys it strays as the first export did, and twice as far in the attack.** At the study's own frames the skin is up to 0.02 mm off in the idle, 6.2 mm in the walk, 20.7 mm in the run and 9.7 mm in the attack. The first export's file was 22.4 mm off in the run and 4.6 mm in the attack. The attack's 9.7 mm is at 3.04 s, the study's frame 73. Until that frame the right knee is held at 22° and from it the knee starts back at 3.1° a frame. The file has a key 0.008 s before that corner and the next 0.025 s after it, and a straight line between the two cuts the corner. The eighth refit's knee never turned by more than 2.3° from one frame to the next, and the first export's attack was farthest off at the frame its fastest step ends on. On average over the attack the skin is 0.03 mm off.
3. **A file with every key on a frame never strays, and is 1.16 MB larger.** Written once more with 120 keys a second, the file is within 0.08 mm of the study at its keys, between them and at the study's frames, in every clip. It is 7,259,844 bytes where the model here is 6,095,640. That file was measured and not kept.
4. **Nothing of the shape or the weights is lost.** The study shapes its skin with 15 shape keys held at fixed values, one more than the eighth refit's: the ninth refit's belly. They are written into the skin once and the file has no morph targets. No point of the skin hangs on more than four joints, so no weight is dropped. All 28,633 points of the study's skin are drawn, 14,680 by a point of their own and 13,953 by that of a twin which rests in the same place and moves with them.
5. **In everything but the animal, the file is the reference and the first export.** It is 6,095,640 bytes, the first export 6,095,588 and the reference 6,047,200, under the site's ceiling of 10,000,000. The 52 bytes are the longer sentence on what was changed, which now names the belly and the one knee. Textures, points and clips take the same bytes as in the first export. It has the reference's 84 joints by name and parent, its 38,356 triangles, its four clips by name, length and number of keys, twelve textures of the same sizes, and five materials stated word for word. It asks a viewer for `EXT_texture_webp` and nothing else, and carries the artist's credit and licence.
6. **It is lit as the study is, and the deeper belly hardly changes that.** Each normal in the file is within 0.005° of the study's own. Against the way its own surface faces, a normal of the file leans by 6.41° on average, the first export's by 6.38° and the reference's by 5.0°, and 4.4% lean by more than 20° in both exports against 2.5%. The reshaping has now turned 35% of the normals by more than 5° from the artist's, where the eighth refit's had turned 34%. The eyes and corneas have the reference's normals exactly. In the grey picture below I see no fault of shading on the belly. That is my reading of one picture.
7. **The site's viewer loads it, and frames it as it framed the first export.** In the scratch copy of the site's build the first export was tried in, this file was served in place of the reference, at desktop size and at 375 × 812. After the tap the viewer showed the animal, played idle and walk and showed the head, with nothing in the console, and the file it was served was this one by its hash. At the start of its idle the file's animal stands where the first export's does to every digit saved: 1.029 units long, the reference 0.993, its head joint 0.025 units from the reference's. The belly is not the lowest or the widest part of the animal there, and no knee is turned in the idle. So the head view shows the head whole and off-centre, as before. This was not the parent's own checkout and not a phone.
8. **The crossing count cannot tell the file from the study, here either.** Over the 389 frames the tenth refit counted, the file's skin crosses itself in 23,271 pairs of triangles. The study's own skin, counted in the same place, crosses in 23,119, and the tenth refit, which counted it on its stand, saved 22,904. Moving the study's animal shifts the count by 215 pairs and exporting it by 152. In no frame are the pairs the very same: 1,533 of the file's are not among the study's and 1,381 of the study's are not among the file's, about one pair in 16. The tenth refit's totals are therefore good to about 0.9%. Its findings rest on differences many times that. The file crosses itself in 471 fewer pairs than the first export's, as the tenth refit's study does in 430 fewer than the eighth's.
9. **On every thread the machine has, a second run need not write the first run's file.** The first export saved the hash of its file. Run again for this study with nothing of that animal changed, it gave every number it had saved and a file with another hash. Two such files, set beside each other, differed in two bytes, both in one number of one tangent vector. Written 25 times more on all ten threads, each time by a Blender of its own, this animal's file came out as the kept model 5 times and as one of six other files 20 times. Each of those parts from the model in one to three numbers of its tangents, each by 0.0001, which is the last decimal the exporter writes a tangent to. Four numbers in all go either way, of 136,332. The eighth refit's animal came out as its kept model 16 times in 25 and as one of five other files 9 times, and there too four numbers go either way. No place, normal, weight, index, key or picture differed in any run.
10. **On one thread it does, so the export now runs on one.** Written 25 times more on one thread, each animal's file came out the same every time: with the run that asked, 26 files that are one file. The recipe now starts Blender with `--threads 1` and the tool stops if it was started otherwise. On one thread the first export's file is, to the byte, the file whose hash that page had saved, so its numbers stand as they were with one line added to say how many threads wrote it. A run that only compares no longer writes over the kept model. It sets its own file beside the kept one byte for byte and names what any differing byte is for. A whole run on one thread took under 5 minutes here with the film.
11. **The export now writes any refit whose numbers hold what it reads.** The first export named the eighth refit's study, numbers and outputs in its code. They are now a job, and `--of refit-v10` names another. A job is refused before Blender opens anything if it would write over what another job made or names a file that does not say it is a study. A refit's saved numbers must give the animal's scale, the clip each of the four is played as, the frames it measured and the crossings it counted in each. The eighth's and the tenth's do. The ninth's do not say which clips its animal plays, so no job for it is offered.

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

Farthest any point of the skin is from where the study has it, in millimetres at the study's scale, with the mean in brackets. A key is a thirtieth of a second. Between keys is a quarter of the way from each key to the next. The study's frames are the twenty-fourths of a second at which the tenth refit measured. The last column is the first export's file at its own study's frames.

| Clip | Moments | At the keys | Between keys | At the study's frames | With 120 keys a second, at the study's frames | First export, at the study's frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 241 + 240 + 192 | 0.02 (0.0019) | 0.02 (0.0019) | 0.02 (0.0019) | 0.02 (0.0019) | 0.02 (0.0014) |
| Walk | 91 + 90 + 72 | 0.05 (0.0019) | 2.6 (0.0439) | 6.2 (0.1216) | 0.05 (0.0019) | 6.2 (0.1214) |
| Run | 37 + 36 + 29 | 0.08 (0.0019) | 10.4 (0.2863) | 20.7 (0.6716) | 0.08 (0.0020) | 22.4 (0.6745) |
| Attack | 121 + 120 + 96 | 0.08 (0.0019) | 9.7 (0.0179) | 9.7 (0.0312) | 0.08 (0.0019) | 4.6 (0.0288) |

In the attack the moment a quarter of the way past the key at 3.033 s is the study's frame 73, so the two columns give the same 9.7 mm.

## The file beside the reference and the first export

| | Reference | First export | Exported here | With 120 keys a second |
| --- | ---: | ---: | ---: | ---: |
| Bytes | 6,047,200 | 6,095,588 | 6,095,640 | 7,259,844 |
| Textures, bytes | 3,023,640 | 2,995,868 | 2,995,868 | 2,995,868 |
| Points, triangles and weights, bytes | 2,395,000 | 2,466,036 | 2,466,036 | 2,466,036 |
| Clips, bytes | 404,332 | 405,100 | 405,100 | 1,569,052 |
| Morph targets, bytes | 0 | 0 | 0 | 0 |
| Shape keys written into the skin | | 14 | 15 | 15 |
| Keys in idle, walk, run and attack | 241, 91, 37, 121 | 241, 91, 37, 121 | 241, 91, 37, 121 | 961, 361, 145, 481 |
| Points of the skin | 28,633 | 28,736 | 28,736 | 28,736 |
| Triangles | 38,356 | 38,356 | 38,356 | 38,356 |
| Length at the start of the idle, units | 0.993 | 1.029 | 1.029 | |

Where the animal stands is the first export's [table](../refit-export-v1/README.md#where-it-stands), number for number.

## Crossings

Pairs of triangles of the skin that pass through each other, by the [motion check](../refit-motion-v1/README.md)'s count, summed over the frames the tenth refit counted.

| Clip | Frames | The file | The study in the same place | The study as the tenth refit saved it | Pairs only in the file | Pairs only in the study |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 192 | 8,224 | 8,122 | 8,031 | 674 | 572 |
| Walk | 72 | 4,623 | 4,595 | 4,589 | 314 | 286 |
| Run | 29 | 2,604 | 2,582 | 2,573 | 145 | 123 |
| Attack | 96 | 7,820 | 7,820 | 7,711 | 400 | 400 |
| All four | 389 | 23,271 | 23,119 | 22,904 | 1,533 | 1,381 |

In the attack the file and the study in the same place have the same number of pairs and 400 of them are not the same pairs.

## Written again and again

Each run is a Blender of its own that opens the study afresh and writes the model as a whole run does, measuring nothing. Every file is set beside the model the run that asked had just written on one thread. This machine has 10 threads. The numbers are in [`again.json`](again.json) and, for the first export, in its own [`again.json`](../refit-export-v1/again.json).

| | The tenth refit's animal | The eighth refit's animal |
| --- | ---: | ---: |
| Runs on one thread, besides the run that asked | 25 | 25 |
| Different files among them and the model | 1 | 1 |
| Runs on all threads | 25 | 25 |
| Of those, the model byte for byte | 5 | 16 |
| Different files among them and the model | 7 | 6 |
| Numbers that differ from the model in a run: fewest, middle, most | 0, 1, 3 | 0, 0, 2 |
| Different numbers that differ in any run | 4 | 4 |
| What those numbers are | tangents | tangents |
| Largest difference | 0.0001 | 0.0001 |
| Numbers of tangents in the file | 136,332 | 136,332 |

A file's 34,083 tangent vectors have four numbers each. Every one of those numbers in the file is a number of four decimals, so a difference of 0.0001 is one step of the last decimal. The same few numbers go either way from run to run, which is what a number lying half-way between two steps would do.

Before `--again` was written the same was tried by a scratch script that is not kept. On one thread 25 runs of this animal and 10 of the eighth refit's each wrote one file. On all threads 18 of 25 and 7 of 10 wrote another file than that one. Five tangents had a number go either way among them, all of the skin, and nothing else differed.

## The technique and where it comes from

Everything the [first export](../refit-export-v1/README.md#the-technique-and-where-it-comes-from) used is used here unchanged: the file is written by Blender's own exporter, played by the rules of the glTF 2.0 specification with code that shares nothing with the exporter, opened again by Blender's importer, and looked at in a copy of the site's viewer. What is added is a way to say whether two runs wrote one file.

| What | Source | How it is used here |
| --- | --- | --- |
| What each byte of a file is for | The [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), version 2.0.1, sections 3.6.1 on buffers and buffer views and 3.6.2 on accessors. A file is statements in JSON and one block of bytes. The statements divide the block into buffer views and accessors, and the meshes, skins and clips say which accessor holds their places, normals, tangents, indices, matrices and keys | [`gltf_apart.py`](../../../../tools/gltf_apart.py) compares two files' statements as values and their blocks byte for byte, and gives each differing byte to the accessor or picture whose byte it is, read as the number it is part of. It is bookkeeping by the format's own layout and no source is claimed for it |
| Whether a build can be repeated | The practice of [reproducible builds](https://reproducible-builds.org/docs/definition/): a build is reproducible if, given the same source, environment and instructions, anyone can make a copy that is the same bit for bit | The check a second run is now held to, on this machine. The file's hash is saved, and a second run's file is set beside the kept one byte for byte |
| Writing the file | Blender 5.2.3's glTF exporter, Khronos glTF Blender I/O v5.2.41, asked to write tangents | Every one of the 136,332 numbers of the file's tangents is a number of four decimals, and its normals are not rounded so. The reference, written by v5.1.19, does not have its tangents rounded. That is read from the two files and not from the exporter's code |
| Running on one thread | Blender's own `--threads` option | Set to 1 by the recipe. The tool reads it from the command line and stops if it is anything else |

Why a tangent goes either way on more threads was not established. A number that lies half-way between two ten-thousandths is rounded up or down by its last bits, and work shared among threads need not add up in one order. That is my reading of where the difference shows and I did not trace it in Blender's code. The Khronos validator was again not used: it is not on this machine and no download was made.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal | The study the [tenth refit](../refit-v10/README.md#reproduce) builds under `build/`, and its [`refit.json`](../refit-v10/refit.json), SHA-256 `bbd8dfa23883ef803fca2fef7fd4c4dcd97b744adf241bde39ea08d33b975f6a` | As the tenth refit: the model by AnimalAnimator.com, CC BY 4.0, reshaped towards hulls adapted from Dempsey (2025), CC BY 4.0, its belly brought to a rule fitted to scans of three living animals. See [credits](../../../../CREDITS.md) | Opened without running its scripts and never saved over. Its last animal is exported: skin, tongue, eyes and corneas, the rig and the four clips that animal plays. No hull is exported |
| The eighth refit's animal | The study the [eighth refit](../refit-v8/README.md#reproduce) builds, for the first export written again | As the first export | Written again on one thread and compared with the first export's saved numbers |
| The reference | [`tyrannosaurus.glb`](../../reference/tyrannosaurus.glb) as the [manifest](../../manifest.json) records it | CC BY 4.0, AnimalAnimator.com | As in the first export. It is not changed |
| The specification | glTF 2.0, version 2.0.1, the Khronos Group | Cited | As in the first export, and its sections on buffers, buffer views and accessors, whose numbers and titles were looked up on the page for this study. Their text was not read line by line and nothing of it is copied. In the part of the page that was read, nothing says how many decimals a tangent is written to |
| The exporter and the importer | Blender 5.2.3 | Used as a tool | As they come, with no change |
| The site's viewer | The scratch copy of the parent's build the first export was tried in | The parent project's. Nothing of it is in this repository | Served on this machine only, with this file in place of the reference and then the reference put back and checked by its hash |

No hull file is copied into this repository, and the model file is written under `build/`, which is not in it either.

## What was done

1. **The export was given a job.** [`refit_export_job.py`](../../../../tools/refit_export_job.py) holds what a run starts from and what it calls what it makes. The eighth refit's job is the default and the tenth's is new.
2. **The tenth refit's study was exported by the first export's steps**, all eighteen of them, with nothing else changed: measured before anything is changed, taken off its stand, its 15 shape keys written into the skin, named as the reference, set to thirty frames a second, written by Blender's exporter, tidied, checked against the reference, matched point for point, played by the specification's rules, written once more with 120 keys a second, its normals compared, its crossings counted, opened by Blender's importer, drawn, and tried in the scratch copy of the site's build.
3. **The first export was run again to see that it gave what it gave before.** Every measured number agreed and the file's hash did not.
4. **Two such runs' files were set beside each other byte by byte.** They differed in two bytes, both in one number of one tangent.
5. **[`gltf_apart.py`](../../../../tools/gltf_apart.py) was written** to say what differing bytes are for, and the export was made to compare a second run's file with the kept one that way and no longer by a hash. A run that only compares had written over the kept model, and no longer does.
6. **The model was written again and again**, 25 times on all threads and 25 on one, each in a Blender of its own, for each of the two animals. `--again` does this and saves what it finds.
7. **The export was set to run on one thread**, and both exports were written once more that way. The first export's file came out with the hash its page had saved.
8. **Both were run a last time to compare**, and each wrote its kept file byte for byte.

## Limits

- **A file that draws the study's animal is no nearer a Tyrannosaurus than the study is.** Everything the [tenth refit](../refit-v10/README.md#limits) says of its animal holds for this file: the left thigh lies inside the belly in part of the run, and no count here sees it. The clips are animation made by hand and changed here, and no frame is measured motion.
- **The same bytes on one machine.** One thread gave one file in every run tried, on one machine with one build of Blender. Another machine, another processor or another version of Blender may write other bytes, in tangents or elsewhere. The saved hash is therefore not compared, and a fresh checkout has no kept model to compare with until it writes one.
- **Why the threads matter was not traced.** The finding is what differs and how often. The cause is my reading.
- **A ten-thousandth in a tangent was not looked at in a picture.** A tangent only steers how a normal map is laid on the surface. A turn of that size is far below anything a picture here could show, and none was drawn to show it.
- **The samples are 25 runs of each kind.** A tangent that goes the other way once in a hundred runs would likely not be among those counted. The two animals' samples were taken at the same time on one machine, so each run on all threads shared the processor with the other's, and how often a file differs may depend on that.
- **Thirty keys a second is the reference's rate, not a finding.** The attack now strays by 9.7 mm for a moment because of it. With 120 keys a second nothing strays and the file is 1.16 MB larger. Rates between the two were not tried here. A [later study](../export-keys-v1/README.md) tries them, and thins the finer keys. A [third export](../refit-export-v3/README.md) keys the twelfth refit's animal that way.
- **The site's viewer was looked at, not measured.** Idle, walk and the head view were watched for a few seconds each at two sizes. How many times it asked for the model was not counted this time, and the way back to the globe was not walked. The site does not play the run or the attack. Its credit does not name the reshaping, because it is fixed in the parent's source.
- **The first export's limits hold here**: one reader is not every viewer, the head view was made for another head, the pictures are Blender's and not the site's, the shading is the study's, a count of pairs changes with rounding, and the matching trusts where points rest.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine. The file was not put into the parent's own checkout, and HistEclipse is unchanged.

## Reproduce

Build the [tenth refit](../refit-v10/README.md#reproduce) first. Then:

```bash
just refit-export --of refit-v10 --film
```

```bash
just refit-export --of refit-v10 --verify --no-views
```

```bash
just refit-export --of refit-v10 --no-views --again 25
```

```bash
just refit-export-check
```

The first opens `build/tyrannosaurus-rex/refit-v10/adult-knees-again.blend`, writes `build/tyrannosaurus-rex/refit-export-v2/tyrannosaurus.glb`, and writes the numbers and the pictures here. It took under 5 minutes here, film included. `--film` needs ffmpeg. The second exports again, compares every number with [`export.json`](export.json) and sets its file beside the kept one, which it leaves as it is. The third writes the model 50 times more and saves [`again.json`](again.json). It took about 11 minutes here. Without `--of` each does the same for the eighth refit's animal. All need a refit's study, which is built from hulls that are not in this repository, so none runs in CI.

The fourth needs only Blender. It checks that each job is sound, has Blender write a made-up tube twice and requires the two files to be one, moves a point in one of them and requires that to be found as a moved point, and then checks the player as before. CI runs it.

The run fails for every reason the first export's does. It also fails if Blender was not started on one thread, if a job is unsound or a refit's numbers lack what is read from them, if a run that compares writes a file that differs from the kept one in any byte, if the runs of `--again` on one thread do not all write one file, or if a run on all threads parts from the model in anything but tangents or by more than 0.00015 there. Nothing in it is a pass or a fail for the animal.

The comparison of two files is in [`gltf_apart.py`](../../../../tools/gltf_apart.py) and its tests on made-up files in [`test_gltf_apart.py`](../../../../tests/test_gltf_apart.py). What a run is told is in [`refit_export_job.py`](../../../../tools/refit_export_job.py) with its tests in [`test_export_job.py`](../../../../tests/test_export_job.py). The tests of the numbers saved here are in [`test_refit_export_again.py`](../../../../tests/test_refit_export_again.py). [`export_refit.py`](../../../../tools/export_refit.py) is the study itself.
