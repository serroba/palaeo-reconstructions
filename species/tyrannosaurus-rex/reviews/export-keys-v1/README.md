# Export keys V1 · The exported adult keyed where its motion needs a key, not so many times a second

27 December 2026 · Adult T. rex · Blender 5.2.3 · Local candidate under `build/`, not published · Specialist review pending

[Every number](keys.json) · [Third export: the export itself keys a file this way, for the twelfth refit's animal](../refit-export-v3/README.md) · [Second export: the file whose keys are thinned here](../refit-export-v2/README.md) · [First export of a refit, where the stray between keys was found](../refit-export-v1/README.md) · [Tenth refit: the animal](../refit-v10/README.md) · [What HistEclipse needs of a new export](../../../../docs/histeclipse.md#what-must-survive-a-new-export)

**Question** — Both exports of a refitted animal wrote thirty keys a second, because the reference has thirty, and both found that the file leaves the study between its keys. The [second export](../refit-export-v2/README.md)'s is 20.7 mm off for a moment in the run. A file with 120 keys a second did not stray and was 1.16 MB larger. Can a file follow the study as the 120 one does and be no larger than the one that strays? And of the two ways there are to leave keys out, which keeps to the tolerance it is given?

**Result** — Yes, to a quarter of a millimetre, in fewer bytes. The file of 120 keys a second was thinned by the procedure cartographers use to thin the points of a coastline. It keeps 17,943 of its 99,563 keys and changes none of them. It is 6,027,364 bytes where the second export's file is 6,095,640. Played by the rules of the glTF specification at 3,892 moments of the four clips, half of them moments that are a key at no rate tried, no point of its skin is more than 0.25 mm from where the study has it, on an animal 11.1 m long. At the same moments the file of thirty keys a second is up to 20.7 mm off. A finer thinning, 9,476 bytes larger than the thirty-key file, is as near the study as 120 keys a second are: 0.08 mm. Sixty keys a second cost 388 kB more and still stray by 6.4 mm, and 240 are no nearer than 120. The other way of thinning goes through the keys once, forwards, as an existing tool was read to do. Written again here from that reading, it does not keep to its tolerance on keys this close together: told 0.003 mm it left out a key 0.15 mm from the blend that replaces it, and told 1 mm it left the skin more than a metre from the study. That tool itself was not run.

1. **Thirty keys a second stray wherever the motion turns between two of them, and in the run the whole animal strays.** At each 120th of a second the thirty-key file's skin is up to 20.7 mm from the study in the run, 9.7 mm in the attack, 6.2 mm in the walk and 0.02 mm in the idle. At moments three tenths of the way from one 120th to the next, which neither the study's frames nor any file's keys fall on, it is up to 17.6 mm off. At the worst of those, 0.419 s into the run, half the skin is 9.1 mm or more from the study and 94% of it more than 5 mm. The place of the pelvis is one of the curves the refits keyed on the study's own frames, twenty-four a second, so the whole animal rides off between two of the file's keys and only the foot on the ground stays. In the attack the stray is local: at its worst moment 2% of the skin, about the right knee, is more than 1 mm off.
2. **Sixty keys a second do not mend it and 240 add nothing.** With 60 keys a second the file is 388,116 bytes larger and its skin is still up to 6.4 mm off. With 120, the slowest rate at which every frame of the study and every thirtieth of a second is a key, it is within 0.08 mm at every moment compared and 1,164,204 bytes larger. With 240 it is 2,716,296 bytes larger and no nearer. At the moments that are no key at any rate the 120 file is as near as it is at its own keys, so nothing this measure can see is lost between two 120ths.
3. **Thinned farthest first, the 120 file fits in fewer bytes than the thirty-key file and stays within 0.25 mm.** A key is left out if a viewer's blend of the keys kept on either side of it comes within a tolerance of it. The tolerance is a length: how far a point one metre from the joint may be moved. At 0.01 mm the file keeps 17,943 keys, 18% of the 120 file's and fewer than the thirty-key file's 26,231. The kept file is 68,276 bytes smaller than the thirty-key file. Its skin is at most 0.25 mm from the study, in the idle and the attack, and 0.013 mm on average. No key it leaves out is farther from the blend that replaces it than the tolerance, at any of the six tolerances tried.
4. **Nine kilobytes more than thirty keys buy what 120 keys give.** At a tolerance of 0.003 mm the file keeps 21,866 keys and is 9,476 bytes larger than the thirty-key file. Its skin is at most 0.08 mm from the study, which is what the file it was thinned from gives. The kept file is the one at 0.01 mm, the finest that is no larger than the thirty-key file, because that is what the question asked for.
5. **Where thirty keys were already right, the thinned file is a little worse.** At the thirty-key file's own keys that file is within 0.08 mm and the kept one within 0.25 mm. In the idle, which thirty keys follow to 0.02 mm at every moment, the kept file is up to 0.25 mm off. On average over every thirtieth of a second the thirty-key file is 0.002 mm from the study and the kept file 0.014 mm. Thinning spends a small tolerance everywhere and in return never spends 20 mm anywhere.
6. **A tolerance of 0.01 mm at each joint is 0.25 mm on the skin.** The six tolerances gave skins at most 0.08, 0.25, 0.75, 2.6, 8.5 and 24.9 mm from the study, about 25 times the tolerance except at the finest, where the file is as near as the file it was thinned from. A tolerance is asked of each joint alone, a metre out. A point of the skin hangs from a chain of joints and can be several metres from the first of them, so what each joint is allowed adds up along the chain.
7. **One pass forwards does not keep to its tolerance on these keys.** That rule asks of each key only whether it lies near a blend from the last key kept to the very next key, and never asks again about a key it has dropped. With keys a 120th of a second apart almost every key passes, and a slow bend is lost a little at a time. Told 0.003 mm, it left out a key 0.15 mm from the blend that replaces it, fifty times the tolerance, and the skin was 1.45 mm from the study. Told 0.03 mm it left out a key 7.1 mm away and the skin was 32 mm off. Told 1 mm the skin was 1.09 m off in the walk. For four of its six files a farthest-first file is both smaller and nearer the study. The other two are smaller than any farthest-first file here and are 0.84 m and 1.09 m off.
8. **That is a finding about a rule, not about a tool.** The rule was written again here from a reading of the `keyframe-resample` package that glTF Transform's `resample` calls, with the angle between two rotations in place of the package's comparison of their four numbers. The package was not installed and not run, so what it writes from this file is not known.
9. **The kept file's keys no longer share a clock.** In the thirty-key file every value of a clip is keyed at the same moments or at the clip's two ends, 8 sets of moments in all. The kept file has 143, since each thinned value keeps its own. That is why 68% of the thirty-key file's count of keys takes 78% of its bytes of keys. The specification gives every keyed value its own moments. Of the 1,008 keyed values in the file, 229 were thinned. The other 779 already had two keys, for a value that does not move, and were left as they are.
10. **Deflated, the saving holds, and the finer thinning is smaller too.** By zlib at its highest setting the thirty-key file is 4,775,892 bytes. The file thinned to 0.01 mm is 4,697,308, which is 78,584 fewer. The file thinned to 0.003 mm is 4,750,633, which is 25,259 fewer, although undeflated it is 9,476 bytes more. The 120 file deflates to 864,766 bytes more than the thirty-key file. Whether the site's host compresses a `.glb` was not looked at.
11. **Blender's importer draws the kept file as the player does.** Opened again with Blender's importer and posed at each thirtieth of a second, the kept file's skin is at most 0.25 mm from the study in the idle, 0.10 mm in the walk, 0.08 mm in the run and 0.25 mm in the attack. The player gives the same four numbers.
12. **The site's viewer loads the kept file and plays it.** In the scratch copy of the site's build that the exports were tried in, the kept file was served in place of the reference, at desktop size and at 375 × 812. The viewer asked for the model once, after the tap. It showed the animal, played idle and walk, showed the head and went back to the globe at the same address, with nothing in the console, and the file it was served was the kept one by its SHA-256. This was looked at and not measured. It was not the parent's own checkout and not a phone.
13. **A second run wrote the kept file again, byte for byte.** Like the exports, the study runs Blender on one thread. Every file written or thinned here is also checked against the specification's rules for keys: that each value's moments are single floats that rise from nought or later, that the file states their least and most truly, and that there is one value for each moment.

This is a measured comparison of files of one editable animal. It is not a corrected Tyrannosaurus.

![What each file's keys cost in bytes, against how far the file strays from the study](keys.svg)

*Sixteen files of the same animal. Across, the bytes a file's keys take. Up, the farthest any point of its skin is from the study at any moment compared. Both scales are logarithmic. The kept file is ringed.*

![The thirty-key file above and the kept file below, 0.419 s into the run](run-off.webp)

*Both files 0.419 s into the run, a moment that is a key in neither, drawn as the specification's rules place their points. The skin is coloured by how far each point is from the study at that moment: grey within 0.1 mm, darkest red at 20 mm or more. With thirty keys a second the whole animal but the foot on the ground is off, most of it by 9 mm. The kept file is grey.*

![The same moment, close on the right foot](run-off-close.webp)

*The same moment, close on the right foot, where the thirty-key file is farthest from the study: 17.6 mm.*

![Both files 3.044 s into the attack](attack-off.webp)

*Both files 3.044 s into the attack, where the right knee starts back from where it was held.*

![The same moment, close on the right knee](attack-off-close.webp)

*The same moment, close on the right knee: 8.7 mm off with thirty keys a second and 0.15 mm in the kept file.*

A film of 25.6 s plays the run twice and the attack once, four times slower than life, the thirty-key file above the kept one, each coloured the same way at moments that are a key in neither. It is written to `build/` and is not in the repository.

## How far each file is from the study

Every file is played by the rules of the glTF 2.0 specification with [`gltf_play.py`](../../../../tools/gltf_play.py), which shares no code with Blender's exporter or its rig. Each of the 28,633 points of the study's skin is set beside the point the file draws for it. The numbers below are the farthest any point is, in millimetres, over the four clips, at five kinds of moment: each thirtieth of a second (490 moments), a quarter of the way from each to the next (486), the study's own frames (389), each 120th of a second (1,948), and three tenths of the way from each of those to the next (1,944). The first three are the moments both exports compared, and every one of them is also a 120th of a second. The last is a key at no rate tried and a frame of nothing. The fourth and fifth together are 3,892 different moments.

### Written with so many keys a second

| Keys a second | File, bytes | Against thirty | Deflated, bytes | Keys | Sets of moments | Each thirtieth | A quarter on | The study's frames | Each 120th | Three tenths on from a 120th |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 6,095,640 |  | 4,775,892 | 26,231 | 8 | 0.08 | 10.4 | 20.7 | 20.7 | 17.6 |
| 60 | 6,483,756 | +388,116 | 5,072,361 | 50,675 | 8 | 0.08 | 6.44 | 6.44 | 6.44 | 4.50 |
| 120 | 7,259,844 | +1,164,204 | 5,640,658 | 99,563 | 8 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |
| 240 | 8,811,936 | +2,716,296 | 6,738,164 | 197,339 | 8 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |

The file of thirty keys a second is the second export's own, byte for byte, and the first three of its numbers are the ones that export saved.

### The 120-key file thinned farthest first

| Tolerance, mm | File, bytes | Against thirty | Deflated, bytes | Keys kept | Farthest key left out: a rotation, mm at a metre | a translation, mm | Skin farthest from the study, mm | where | Skin on average at each 120th, mm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0.003 | 6,105,116 | +9,476 | 4,750,633 | 21,866 | 0.003 | 0.00291 | 0.08 | Attack, 2.700 s | 0.003 |
| 0.01 | 6,027,300 | −68,340 | 4,697,308 | 17,943 | 0.01 | 0.00999 | 0.25 | Attack, 3.333 s | 0.013 |
| 0.03 | 5,985,572 | −110,068 | 4,663,323 | 15,523 | 0.03 | 0.0299 | 0.75 | Attack, 3.333 s | 0.057 |
| 0.1 | 5,934,444 | −161,196 | 4,624,125 | 12,692 | 0.0999 | 0.0996 | 2.63 | Attack, 0.633 s | 0.224 |
| 0.3 | 5,890,480 | −205,160 | 4,591,135 | 10,347 | 0.3 | 0.299 | 8.53 | Attack, 0.067 s | 0.748 |
| 1 | 5,847,100 | −248,540 | 4,556,276 | 7,890 | 1 | 0.994 | 24.9 | Attack, 1.267 s | 2.804 |

A tolerance is the length a point one metre from a joint may be moved by a key that is left out. For a rotation that is an angle, for a translation it is the length itself, and for a scale it is the stretch of a metre. The farthest key left out is measured after the thinning, against the blend of the keys kept on either side of it, and is never beyond the tolerance. The one keyed scale in the file is left with no key farther than its tolerance either.

### The same file thinned in one pass

| Tolerance, mm | File, bytes | Against thirty | Deflated, bytes | Keys kept | Farthest key left out: a rotation, mm at a metre | a translation, mm | Skin farthest from the study, mm | where | Skin on average at each 120th, mm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0.003 | 6,019,680 | −75,960 | 4,696,603 | 17,889 | 0.151 | 0.0127 | 1.45 | Idle, 1.033 s | 0.070 |
| 0.01 | 5,953,404 | −142,236 | 4,646,039 | 14,383 | 0.659 | 0.0985 | 5.67 | Idle, 0.775 s | 0.375 |
| 0.03 | 5,907,220 | −188,420 | 4,608,979 | 11,766 | 7.11 | 0.947 | 31.8 | Idle, 4.333 s | 2.046 |
| 0.1 | 5,862,932 | −232,708 | 4,572,878 | 9,187 | 21.2 | 7.44 | 206 | Idle, 2.433 s | 15.741 |
| 0.3 | 5,821,532 | −274,108 | 4,542,462 | 7,080 | 46.7 | 31.7 | 837 | Idle, 3.100 s | 43.794 |
| 1 | 5,781,856 | −313,784 | 4,511,473 | 4,974 | 67 | 43.2 | 1,086 | Walk, 1.133 s | 98.411 |

The farthest key left out is measured the same way. It is beyond the tolerance at every one of the six, by 50 times at the finest and by more at the others.

### The kept file, clip by clip

| Clip | Keys at 120 a second | Kept | Most keys any one value keeps | Each thirtieth | A quarter on | The study's frames | Each 120th | Three tenths on | Thirty keys a second, worst of these | Blender's importer, each thirtieth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 38,864 | 4,599 | 185 | 0.25 | 0.21 | 0.22 | 0.25 | 0.24 | 0.02 | 0.25 |
| Walk | 24,916 | 5,657 | 137 | 0.10 | 0.08 | 0.10 | 0.10 | 0.09 | 6.18 | 0.10 |
| Run | 10,371 | 2,848 | 72 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 20.7 | 0.08 |
| Attack | 25,412 | 4,839 | 155 | 0.25 | 0.24 | 0.25 | 0.25 | 0.25 | 9.66 | 0.25 |

The kept file is the 0.01 mm row of the farthest-first table with what it says of itself changed: its version is `export-keys-v1` and its list of changes ends "Keyed where the motion needs a key, not so many times a second." That text makes it 64 bytes longer, 6,027,364 bytes. Its SHA-256 is `618a3289cd12716256ffe56979e5262756b2b68996de4d80411de0e46df3536e`.

## The technique and where it comes from

Nothing here is new. A file with a key at every frame is thinned by a procedure a cartographer would know, and the thinned file is judged the way both exports judged theirs: played by the rules of the glTF 2.0 specification with code that shares nothing with the exporter, and set beside the study's own animal point by point.

| What | Source | How it is used here |
| --- | --- | --- |
| Dropping the points of a line that the line between their neighbours already passes | The procedure of Ramer (1972), *An iterative procedure for the polygonal approximation of plane curves*, Computer Graphics and Image Processing 1, 244–256, and of Douglas and Peucker (1973), *Algorithms for the reduction of the number of points required to represent a digitized line or its caricature*, Cartographica 10, 112–122. Keep the two ends, find the point between them farthest from the line they make, keep it if it is farther than a tolerance, and do the same on either side of it. Read here from the [encyclopaedia's account](https://en.wikipedia.org/wiki/Ramer%E2%80%93Douglas%E2%80%93Peucker_algorithm) and the manual of an [R package](https://cran.r-project.org/web/packages/RDP/refman/RDP.html) that implements it, as a search returned them. Neither paper was read | `farthest_first` in [`gltf_keys.py`](../../../../tools/gltf_keys.py). The points are a value's keys. The distance is taken at a key's own moment, between the key and what a viewer would blend there, since a moment and a value have no common measure |
| The same idea for a moving figure's keys | Lim and Thalmann (2001), in an [EPFL record](https://infoscience.epfl.ch/record/98933) whose summary a search returned: key postures of recorded human motion found by simplifying its curve | Named as where the idea was applied to motion before. Not read past that summary and nothing is taken from it |
| What a viewer draws between two keys | The [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), version 2.0.1: a value keyed as `LINEAR` is blended along a straight line, and a rotation along the arc between its two keys | The blend a key is compared with, by [`gltf_play.py`](../../../../tools/gltf_play.py)'s own arithmetic, so that a key is dropped only if the reader that judges the file would put it back |
| The existing tool for this | [glTF Transform](https://gltf-transform.dev/modules/functions/functions/resample)'s `resample`, which its page describes as losslessly removing duplicate keys, and the `keyframe-resample` package it calls. The plain JavaScript version of that package, [`resampleDebug.ts`](https://unpkg.com/keyframe-resample@0.1.0/src/resampleDebug.ts) at version 0.1.0, goes through a value's keys once, forwards. A key is dropped if every one of its numbers is within a tolerance of the blend from the last key kept to the very next key, and keys dropped before it are not asked again. Its tolerance is 0.0001 unless another is given. glTF Transform's [own source](https://unpkg.com/@gltf-transform/functions@4.1.3/src/resample.ts) says in a remark that it follows Three.js's `KeyframeTrack.optimize`, which [as it reads today](https://raw.githubusercontent.com/mrdoob/three.js/dev/src/animation/KeyframeTrack.js) drops only a key that equals both its neighbours | `one_pass` in `gltf_keys.py` is that rule written again from that reading, with the angle between two rotations in place of their four numbers so that both ways are held to one measure. The package was not installed and not run, and what `one_pass` gives is not a measurement of the package |
| Whether a thinned file is still a lawful file | The same specification: a keyed value's moments are single floats that rise, the file states their least and most, and there is one value for each moment | `faults` in `gltf_keys.py` asks this of every file written or thinned here. It is not the Khronos validator, which is not on this machine |

The pages of glTF Transform, `keyframe-resample` and Three.js were read for me by a tool that fetches a page and answers questions about it, and I did not read them line by line myself. What is said of them above is what that reading reported.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal | The study the [tenth refit](../refit-v10/README.md#reproduce) builds under `build/`, and its [`refit.json`](../refit-v10/refit.json) | As the tenth refit: the model is AnimalAnimator.com's, CC BY 4.0, reshaped here | Its four clips at 3,892 moments, and its rig and skin as the second export read them |
| The file of thirty keys a second | Written here by [`export_refit.py`](../../../../tools/export_refit.py)'s own steps | As the second export's file | The same bytes as the second export's file, by its SHA-256 |
| The second export's numbers | [`export.json`](../refit-export-v2/export.json) | This project's, CC BY 4.0 | The hash of its file and what it found at the moments both studies compare |
| The procedures | The sources in the table above | Cited and not copied. No line of glTF Transform, `keyframe-resample` or Three.js is in this repository | As that table says |
| The site's viewer | The scratch copy of the parent's build the exports were tried in | The parent project's. Nothing of it is in this repository | Served on this machine only, with the kept file in place of the reference and then the reference put back |

## What was done

1. **The study was opened and measured before anything was changed**: every point of the animal at each thirtieth of a second, a quarter of the way to the next, at the study's own frames, at each 120th of a second and three tenths of the way from each of those to the next.
2. **The file was written four times** by the second export's steps, with 30, 60, 120 and 240 keys a second, each on one thread.
3. **The file of 120 keys a second was thinned twelve times**: farthest first and in one pass, each to a tolerance of 0.003, 0.01, 0.03, 0.1, 0.3 and 1 mm. A tolerance is the length a point one metre from a joint may be moved by a key that is dropped. For a rotation that is an angle, for a translation the length itself, and for a scale the stretch of a metre of bone.
4. **Each of the sixteen files was checked against the specification's rules for keys and played by its rules**, and every point of its skin was set beside the study's at every one of those moments. Each file was also deflated, to say what a host that compresses would send.
5. **One thinned file was kept** under `build/`, saying in its own words that it was keyed where its motion needs a key, and opened again with Blender's importer.
6. **The pictures and the film were drawn** from the two files as the specification's rules place their points, with nothing of Blender's rig in between.
7. **The kept file was tried in the scratch copy of the site's build**, at desktop size and at 375 × 812, and the reference put back after and checked by its SHA-256.

## Limits

- **One tolerance serves every joint, and it is not what the skin does.** A key is judged by what its own joint does to a point a metre away. The skin of the kept file is 0.25 mm from the study at a tolerance of 0.01 mm, because a point hangs from a chain of joints and what each is allowed adds up. The Animation Compression Library is described as measuring the error on the skin itself, through the chain. That description is a search result, the library was not read, and nothing like it was tried. A tolerance for each joint by how far its skin reaches would likely keep fewer keys for the same 0.25 mm.
- **The one-pass rule is a reading of a package, and the package was not run.** glTF Transform and `keyframe-resample` are not on this machine. What the rule gives here says how a forward pass that never asks again about a dropped key behaves on keys a 120th of a second apart. It does not say what `gltf-transform resample` would write from this file. The package compares a rotation's four numbers and not its angle, its tolerance is 0.0001 unless another is given, which is not a length, and it has a second, faster build that was not read. The reading itself was done by a tool that fetches a page and answers questions about it.
- **Neither paper was read.** The procedure of Ramer and of Douglas and Peucker is taken from secondary accounts.
- **Only straight blends were tried.** Every thinned value stays `LINEAR`. `CUBICSPLINE` could follow a bend with fewer keys still. The reference has none, and what the site's viewer makes of it was not looked at.
- **Thinned from 120 keys a second, not from the study's own curves.** Between two 120ths of a second the 120 file is within 0.08 mm of the study at the one place tried, three tenths of the way. Other places were not tried.
- **Compared at 3,892 moments, not at every moment.** They are each 120th of a second of the four clips and one place between each two. A viewer draws at whatever moment its clock gives it.
- **The kept file is a little farther from the study than thirty keys where thirty keys were right.** At each thirtieth of a second it is within 0.25 mm where the thirty-key file is within 0.08 mm, and in the idle it is 0.25 mm off where that file is 0.02 mm off.
- **The tolerance kept is the question's, not a finding.** It is the finest of six whose file is no larger than the thirty-key file. At 0.003 mm the file is 9,476 bytes larger and as near the study as 120 keys a second. Tolerances between the six were not tried. The [third export](../refit-export-v3/README.md) gives the same tolerance to the twelfth refit's animal and comes within the same 0.25 mm.
- **Deflated sizes are one build of zlib's at its highest setting.** Whether the site's host compresses a `.glb`, and with what, was not looked at.
- **The files were checked against the rules for keys by code written here, not by the Khronos validator,** which is not on this machine.
- **One viewer, looked at and not measured.** The scratch copy of the site's build is not the parent's own checkout. It was driven in a desktop browser, at desktop size and at the size of a phone, and not on a phone. How far its drawing is from the study's was not measured there.
- **One machine.** Every file was written by Blender 5.2.3 on one thread on one Mac. `--verify` compares the numbers on another machine and leaves out the file's hash and its deflated sizes, which another build may not repeat.
- **The eleventh and twelfth refits' animals are still not exported.** This is the tenth's, as the second export wrote it.
- **The film is under `build/` and not in the repository.**
- **No specialist has reviewed the animal,** and nothing here bears on whether it is right. Every file here is the same measured study of an artist's model.

## Reproduce

Build the [tenth refit](../refit-v10/README.md#reproduce) first. Then:

```bash
just export-keys --film
```

```bash
just export-keys --verify --no-views
```

```bash
just export-keys-check
```

The first opens `build/tyrannosaurus-rex/refit-v10/adult-knees-again.blend`, writes the sixteen files it measures, keeps one as `build/tyrannosaurus-rex/export-keys-v1/tyrannosaurus.glb`, and writes [`keys.json`](keys.json), [`keys.svg`](keys.svg) and the pictures here. It took about 17 minutes here with the film and 15 without, most of it playing each file at every moment. `--film` needs ffmpeg. The second runs the study again, compares every number with `keys.json` and sets its file beside the kept one, which it leaves as it is. `just export-keys --quick` writes two rates and two tolerances in about 4 minutes and saves nothing. All three need the tenth refit's study, which is built from hulls that are not in this repository, so none runs in CI.

The third needs only Blender. It gives a made-up rig of two bones a key on every one of 49 frames, has Blender write it, and thins the file both ways. Each thinned file must keep fewer keys and break none of the specification's rules for keys. Thinned farthest first, it must leave out no key beyond its tolerance, keep two keys of an even turn and more of a swing out and back, play within 0.4 mm of the whole file on a rig two metres tall, and be posed by Blender's importer where the player puts it. CI runs it.

The run fails if Blender was not started on one thread, if the tenth refit's study or numbers are missing or lack what an export reads, if any file does not hold the same points in the same order as the thirty-key file, if any file's keys break the specification's rules, and, when comparing, if a number differs from the saved one or the file differs from the kept one in any byte. Nothing in it is a pass or a fail for the animal.

The thinning is in [`gltf_keys.py`](../../../../tools/gltf_keys.py), plain Python with its tests on made-up clips in [`test_gltf_keys.py`](../../../../tests/test_gltf_keys.py). The chart is drawn by [`export_keys_chart.py`](../../../../tools/export_keys_chart.py), and its tests and the tests of the numbers saved here are in [`test_export_keys.py`](../../../../tests/test_export_keys.py). The steps that open the study and write a file are [`export_refit.py`](../../../../tools/export_refit.py)'s own. [`export_keys.py`](../../../../tools/export_keys.py) is the study itself.

**Checks** — A second run gave the saved numbers and wrote the kept file again, byte for byte. `just test` passes with nothing skipped, 1,218 tests, 60 of them new. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass. `just blender-check study`, `just export-keys-check` and `just refit-export-check` pass. `export_refit.py` was changed so that its steps can be asked for five kinds of moment and used from another tool. After that change both exports' own `--verify` runs were repeated and each wrote its file again, byte for byte, and the thirty-key file written here is the second export's by its SHA-256. The kept file passes the catalogue's own rules for a model of this animal. Every link on this page and on the pages changed with it leads somewhere. The film is H.264 at 1280 by 1280, 25.6 seconds, and stills from its run and its attack were looked at. The four pictures and the chart were looked at as they are saved here.

Model by AnimalAnimator.com, CC BY 4.0, with lengths, widths, skin, weights and two clips changed here. Bone hulls adapted from Dempsey (2025), CC BY 4.0. The belly's factors are this project's, from the scans of Macaulay et al. (2023), CC BY 4.0. No endorsement by any of these authors is implied.
