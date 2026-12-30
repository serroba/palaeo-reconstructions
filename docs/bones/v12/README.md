# Bones V12 · As its joint file sets them the published legs pass through each other in 127 of a walk's 319 frames and through the pubis in all 319; with the hips at the scanned width no bone of one leg passes through a bone of the other until the feet are set in, and with both feet on one line a lifted foot's leg overlaps the leg that stands by 0.25 m

28 December 2026 · One published deposit · Poses found by a rule and measured for crossings, nothing measured from an animal, nothing published · Specialist review pending

[The table](clear.json) · [What the picture tool found](drawn.json) · [Bones V11: the walks](../v11/README.md) · [Bones V1: the bones](../v1/README.md)

**Question** — [Bones V11](../v11/README.md) found eleven walks of the published leg: one as its joint file has it, and ten with its hips at the scanned width and its feet set in by steps until both are on one line. Each keeps its weight over the feet that are down, and that page says of them that nothing checks that one bone clears another. In each frame of each walk, does a bone of one leg pass through a bone of the other leg, or through a bone of the pelvis? Where one does, by how much?

**Result** — As the file sets them, the legs do not clear each other even before they walk. In the pose the file gives with every coordinate at nothing, its hips 0.200 m apart, the two thighs cut through each other along 1.97 m of their surfaces and overlap by 0.098 m sideways, the two shanks overlap by 0.136 m and the two metatarsi by 0.174 m. [Bones V1](../v1/README.md) had found as much of the thighs. Through the file's own walk a bone of one leg passes through a bone of the other in 127 of the 319 frames, a bone of a leg passes through the pubis in all 319, and in no frame does neither happen.

With the hips 0.378 m apart and the feet under them, no bone of one leg passes through a bone of the other in any frame, in either of the two walks made that way. The thighs are never nearer than 0.080 m sideways. Below the knee it is close: standing side by side the two metatarsi are 0.004 m apart sideways, and a lifted foot passes the leg that stands 0.050 m clear at the least.

Set in, the feet lose that. At every narrower track [Bones V11](../v11/README.md) walked, a bone below one knee passes through a bone below the other: in 80 and 83 frames with the feet's lines 0.25 m apart, and in 127 with both feet on one line. It happens while the model stands with its feet side by side at the start and the end of the walk, and each time a lifted foot is carried straight forward past the leg that stands. With the feet's lines 0.16 m apart, a little wider than the 13 cm of the one trackway read, the passing leg's bones overlap the standing leg's by 0.11 m sideways. With both feet on one line they overlap by 0.25 m and 0.27 m. So the narrow walks are not walks these bones could make as that study moves them. The overlap says how far one leg would have to go round the other, and nothing here finds a way round.

The pelvis is a second finding, and a weaker one. In every walk a leg passes through the file's pubis, in 168 to 258 of the 319 frames at the scanned width. The cuts are at the knee and not at the hip: on the thigh they lie between 0.88 m and 1.25 m below the centre of the hip joint and on the shank from 1.20 m below it, against the lower end of the pubis, and no part of a leg passes through an ilium or an ischium in any frame of any walk. The file's pubis is 0.154 m wide. It reaches 0.097 m to the right of the place midway between the hips and 0.058 m to the left, and at the scanned width the two thighs leave 0.080 m between them. It is mostly the right leg that passes through it: the left thigh never does, and comes within 4 mm to 13 mm of it, and the left shank does in four of the ten walks. In these walks the pelvis's bones are where the file has them for hips 0.200 m apart, so this is the file's pubis between the knees of legs hung further apart than the file hangs them. The scanned hip, whose width the hips were given, was not measured.

Every frame is a pose that would stay up if it stopped. None is how an animal walks. That no bone passes through another in a pose does not make it a pose the animal could take.

![One frame of the film. Four walks of the published legs seen from in front at frame 199 of 319, as a lifted left foot passes the right leg: as published, with the hips at the scanned width, with the feet set in as well, and with both feet on one line as well. Bones that pass through a bone of the other leg are red, and bones that pass through a bone of the pelvis are amber. Over them a strip for each walk, red and amber in the frames where that happens. Under each how many of its 319 frames have a bone through the other leg, 127, 0, 111 and 127, and through the pelvis, 319, 168, 258 and 258](clear.webp)

![The same four walks at two frames, standing before the first step and at frame 199 as a lifted foot passes. Standing, the published legs are red from hip to toe, the legs at the scanned width are clear of each other, and with the feet set in the bones below the knee are red. In all of them the pubis between the knees is amber](poses.webp)

A film of the four walks side by side, with the strips and a line that moves along them, is drawn under `build/` and is not in the repository.

## What is measured

Each leg has four parts that carry a bone: the thigh, the shank, whose tibia and fibula are taken as one surface, the metatarsus and the toe. The deposit holds one toe of three for the right foot and none for the left, so the left toe here is the right one's mirror image, which is this study's own. The pelvis has five bones: two ilia, two ischia and one pubis. The 13 surfaces have 82,511 triangles between them. Each is the deposit's mesh, placed as [Bones V1](../v1/README.md) placed it and moved with its part by the matrices [Bones V11](../v11/README.md) wrote.

Three things are measured between a part of the right leg and a part of the left, in every frame, for each of the 16 such pairs.

- **Through.** The triangles of one that cross a triangle of the other are found, and the lengths of the lines they share are summed: that is how long the line is along which the two surfaces cut each other. A frame with any crossing pair is no pose the bones could take. Two triangles are counted as crossing where the line they share is longer than a micrometre, and where it is shorter they only graze. The model's left leg is the mirror image of its right, so where the two overlap, triangles of one meet triangles of the other at a point on the plane between them, and the length found for such a pair is what rounding leaves, some 1e-17 m. Counted, those would make the number of pairs hang on the machine that counts.
- **Apart.** The least distance from a corner of one to a corner of the other.
- **Beside.** The two are looked at from the side on squares 2 cm wide, by points laid over every triangle no more than 1 cm apart. Where both fall in one square, the right bone's least place across the animal less the left bone's greatest is their sideways gap there, and the least over the squares they share is the pair's. Nothing or more, and no line across the animal meets the right bone before the left one, so the two cannot touch. Less than nothing is how far one leg's bones would have to be moved to their own side, as they are, to pass wholly outside the other's.

Each part of each leg is also held against each bone of the pelvis, 40 pairs, for the first two. Where a part's triangles cross a pelvis bone's, how far below the centre of that leg's hip joint they lie is kept, which tells a cut at the hip from a cut at the knee.

A sideways gap is a measure of an overlap and not a pose. No leg is moved sideways as it is.

## The pose the file sets

With every coordinate of the joint file at nothing the model stands straight-legged, its hips 0.200 m apart. Taken as a walk of one frame:

| Pair | Pairs of triangles that cross | Cut along, m | Sideways overlap, m |
| --- | --- | --- | --- |
| Thigh and thigh | 390 | 1.97 | 0.098 |
| Shank and shank | 1,059 | 5.86 | 0.136 |
| Metatarsus and metatarsus | 429 | 2.92 | 0.174 |
| Toe and toe | 257 | 0.42 | 0.028 |

Another 379 pairs of triangles of the two legs only graze in that pose and are not in those counts. Each thigh and each shank also passes through the pubis, and no part passes through an ilium or an ischium.

The reason is in the widths. As the file rests it, each thigh reaches 0.049 m past the place midway between the hips, so the two overlap by twice that. [Bones V1](../v1/README.md) found the same 4.9 cm, and wrote that the model's femora pass through each other and that its authors added the left leg later. Nothing read here says the model was made to hold two legs clear of each other.

## The eleven walks

Every walk has 319 frames, 155 with both feet down and 164 with one. A gap below nothing is an overlap.

| Model | Feet's lines apart, m | Frames with a bone through the other leg | At the thighs | Below the knee | Sideways gap standing side by side, m | Sideways gap as a foot passes, m | Frames with a bone through the pubis | Frames with neither |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| As published | 0.160 | 127 | 102 | 124 | −0.171 | −0.129 | 319 | 0 |
| Hips at the scanned width | 0.338 | 0 | 0 | 0 | 0.004 | 0.050 | 251 | 68 |
| Hips at the scanned width | 0.250 | 83 | 0 | 83 | −0.078 | −0.033 | 258 | 61 |
| Hips at the scanned width | 0.160 | 114 | 0 | 114 | −0.163 | −0.109 | 258 | 58 |
| Hips at the scanned width | 0.080 | 123 | 0 | 123 | −0.238 | −0.186 | 258 | 57 |
| Hips at the scanned width | 0.000 | 127 | 0 | 127 | −0.312 | −0.269 | 256 | 58 |
| Hips at the scanned width, mass centre on the midline | 0.338 | 0 | 0 | 0 | 0.004 | 0.053 | 168 | 151 |
| Hips at the scanned width, mass centre on the midline | 0.250 | 80 | 0 | 80 | −0.079 | −0.026 | 182 | 113 |
| Hips at the scanned width, mass centre on the midline | 0.160 | 111 | 0 | 111 | −0.164 | −0.114 | 258 | 60 |
| Hips at the scanned width, mass centre on the midline | 0.080 | 122 | 0 | 122 | −0.239 | −0.184 | 258 | 58 |
| Hips at the scanned width, mass centre on the midline | 0.000 | 127 | 0 | 127 | −0.314 | −0.254 | 258 | 58 |

**The thighs.** Only the published model's thighs pass through each other, in 102 frames, and in 22 a shank passes through the other leg's thigh. With the hips at the scanned width no thigh touches anything of the other leg in any of the ten walks: the two are never nearer than 0.080 m sideways.

**Below the knee.** The metatarsus reaches furthest in. As the file rests it, it reaches 0.087 m past the place midway between the hips, where the shank reaches 0.068 m and the thigh 0.049 m, and in every walk it is the two metatarsi that come nearest or overlap most. Side by side they fit on lines 0.338 m apart with 0.004 m to spare, and on no narrower track tried.

**Standing and passing.** Standing side by side is the worse of the two at every track, and that is partly the walk's own doing. It starts and ends with the feet side by side, and on one line that puts both feet in one place, which no walk has to do. A foot passing is what a walk cannot avoid. As [Bones V11](../v11/README.md) moves it, the lifted foot goes straight forward, and where the lines are 0.25 m apart or less the bones of its leg go through the standing leg's on the way.

## Where in a walk

The same nine stretches make up every walk: the weight moved on to the right foot as the model stands, the left foot forward half a step, the weight across, the right foot through a whole step, the weight across, the left foot through a whole step, the weight across, the right foot up beside the left, and the weight moved between the feet as it stands again. Of each stretch of the four walks the film shows: in how many of its frames a bone of one leg passes through a bone of the other, and the least sideways gap in it, in metres.

| Frames | Feet down | As published | Hips at the scanned width | and the feet set in | and both feet on one line |
| --- | --- | --- | --- | --- | --- |
| 1 to 31 | both | 31 of 31, −0.163 | 0 of 31, 0.004 | 31 of 31, −0.164 | 31 of 31, −0.314 |
| 32 to 66 | the right | 9 of 35, −0.165 | 0 of 35, 0.011 | 8 of 35, −0.163 | 12 of 35, −0.314 |
| 67 to 97 | both | 0 of 31, 0.109 | 0 of 31, 0.287 | 0 of 31, 0.287 | 0 of 31, 0.177 |
| 98 to 144 | the left | 23 of 47, −0.129 | 0 of 47, 0.058 | 10 of 47, −0.112 | 16 of 47, −0.253 |
| 145 to 175 | both | 0 of 31, 0.026 | 0 of 31, 0.287 | 0 of 31, 0.287 | 0 of 31, 0.185 |
| 176 to 222 | the right | 11 of 47, −0.124 | 0 of 47, 0.053 | 10 of 47, −0.114 | 16 of 47, −0.254 |
| 223 to 253 | both | 0 of 31, 0.109 | 0 of 31, 0.287 | 0 of 31, 0.287 | 0 of 31, 0.177 |
| 254 to 288 | the left | 22 of 35, −0.171 | 0 of 35, 0.010 | 21 of 35, −0.163 | 21 of 35, −0.314 |
| 289 to 319 | both | 31 of 31, −0.171 | 0 of 31, 0.004 | 31 of 31, −0.164 | 31 of 31, −0.314 |

The last three are the walks with the mass centre on the midline, the feet's lines 0.338 m, 0.160 m and 0.000 m apart. With one foot a step ahead of the other and both down, no bone of one leg passes through the other's in any of the four.

## The legs and the pelvis

In how many of a walk's 319 frames each part passes through the pubis. No other pair of a leg part and a pelvis bone crosses in any frame.

| Model | Feet's lines apart, m | Right thigh | Right shank | Left thigh | Left shank | Any | Nearest the left thigh comes, mm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| As published | 0.160 | 261 | 248 | 177 | 174 | 319 | through it |
| Hips at the scanned width | 0.338 | 231 | 220 | 0 | 0 | 251 | 13 |
| Hips at the scanned width | 0.250 | 234 | 251 | 0 | 0 | 258 | 12 |
| Hips at the scanned width | 0.160 | 213 | 252 | 0 | 0 | 258 | 9 |
| Hips at the scanned width | 0.080 | 214 | 253 | 0 | 0 | 258 | 6 |
| Hips at the scanned width | 0.000 | 213 | 256 | 0 | 15 | 256 | 4 |
| Hips at the scanned width, mass centre on the midline | 0.338 | 160 | 162 | 0 | 0 | 168 | 5 |
| Hips at the scanned width, mass centre on the midline | 0.250 | 170 | 176 | 0 | 0 | 182 | 4 |
| Hips at the scanned width, mass centre on the midline | 0.160 | 242 | 246 | 0 | 19 | 258 | 4 |
| Hips at the scanned width, mass centre on the midline | 0.080 | 228 | 249 | 0 | 29 | 258 | 5 |
| Hips at the scanned width, mass centre on the midline | 0.000 | 213 | 252 | 0 | 49 | 258 | 6 |

In the published model the right thigh's cuts begin 0.59 m below the hip joint's centre, on the shaft. With the hips at the scanned width the highest is 0.88 m below it and the lowest 1.25 m, and the shank's lie between 1.20 m and 1.44 m below it: the knee, against the pubis's lower end. The nearest any part of a leg comes to an ilium or an ischium is 0.041 m in the published model's walk and 0.085 m in the others.

The pubis does not sit midway between the hips. It reaches 0.097 m to the right of that place and 0.058 m to the left, which is why the right leg meets it and the left one, at the scanned width, just misses. The nearest the left thigh comes is a distance from corner to corner, and the surfaces may be nearer by about a triangle's side.

What this does not say is that the scanned animal's knees would not clear its pubis. [Bones V11](../v11/README.md) moved the two hip joints apart and no bone, and wrote that the model's own hip bones then no longer reach its hips. The pubis measured here is the published model's, where the published model has it. [Bones V21](../v21/README.md), added on 30 December 2026, walks the same leg let out at the hip, and fewer frames or none are left in which it passes through the pubis.

## What the floor leaves out

Every walk's frames were also counted with four other floors: none, 0.01 mm, 0.1 mm and 1 mm. With each of the five, every one of the 11 walks has the same number of frames in which a bone of one leg passes through a bone of the other, and the same number in which a bone of a leg passes through the pubis. In no frame of any walk do two bones only graze and nowhere cross. So no count of frames on this page hangs on the floor.

What the floor changes is how many pairs of triangles are counted. Pairs that only graze are found in 1 to 91 of a walk's 319 frames. There are never more than 28 of them in a frame, but for the two walks with both feet on one line, which have up to 868 and 876.

## In Blender

`tools/bones_clear_view.py` measures nothing. It reads the surfaces the measuring tool kept beside its measures, hangs each on a handle for its part, keys the handle at every frame with the matrix the walking tool wrote, and keys each bone's colour from the measures: red in the frames it passes through a bone of the other leg, amber in the frames it passes through a bone of the pelvis and none of the other leg, and for a bone of the pelvis amber in the frames a leg passes through it. It refuses poses that are not the ones the table was measured on.

It saves the scene, opens it again with scripts off, and holds it three ways before it draws anything. It holds 108 handles against those matrices, at frames 1, 160, 199 and 319 of the film's four walks and at the two frames of the second picture: the most any is off is under a micrometre, and the tool stops above a tenth of a millimetre. It holds 156 bones against the colour the measures give them. And for each of the 1,344 pairs of bones measured there, it asks Blender's own search for triangles that overlap, which is another program than the one that measured them, whether the two cross at all. They agree on every pair. [What it found](drawn.json) is saved here.

The two do not count the same pairs of triangles over those frames: 34,809 by the measures, with 2,581 more that only graze, and 36,671 by Blender's search. So that search has some of the pairs the floor leaves out and not others. The [crossing depth study](../../../species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md) found it to have every pair of triangles with no corner in common but grazes. Where it draws that line was not looked into here, and the tool holds the two to each other bone by bone and not by count. No pair of bones in those frames only grazes.

## How it was checked

- **Against closed forms.** Two boxes pushed through each other cut each other along a line whose length can be written down, and the tests hold the arithmetic to it. They also hold a surface to the squares it covers, a mirror image to its volume, and the sideways gap of two boxes to the distance between their faces.
- **Against the first study.** Each surface is carried into its part's frame and back out by the walking study's matrices before anything is measured. How far the right thigh then reaches past the place midway between the hips comes out as the 4.9 cm [Bones V1](../v1/README.md) has, and the tests hold the two tables to each other. Both start from the bones as that study placed them, so this checks the carrying and not the placing.
- **The poses are that study's.** The tool measures only walks the walking study's table names, with the feet down in the frames it says and the pelvis carried as far as it says, and the table keeps a checksum of every matrix measured. The picture tool draws nothing from other poses.
- **Blender's own search.** As above.
- **Tools that test themselves.** `tests/test_bones_clear.py` runs the whole study on a made-up animal of boxes whose crossings are known, frame by frame: a foot pushed through the other, a shin lifted into the pelvis, the pelvis let down on to a thigh. `just bones-clear-check` moves made-up blocks through each other in Blender, opens the saved scene again, and then spoils it four ways to see each noticed: a part moved after it was set, a bone left its own colour, a bone made too small to pass through anything, and a bone made so large that it passes through one it should clear.
- **Other floors.** As above: five floors from none to 1 mm give every walk the same frames.
- **By eye.** The two pictures and frames of the film.
- **The saved table.** The tests read it and check it against the tables of the studies before and against every row and figure this page states.

## The technique and where it comes from

- Demuth, Rayfield and Hutchinson (2020), [doi:10.1038/s41598-020-70175-y](https://doi.org/10.1038/s41598-020-70175-y), sort the poses of a joint by asking a modelling program whether the bone meshes intersect, and throw out a pose in which they do. It was read for this study in passages and not whole.
- Lowes, Jannel, Griffin, Prescott and Falkingham (2026), [doi:10.1111/joa.70179](https://doi.org/10.1111/joa.70179), describe that check done by a program over many poses, credit it to Manafzadeh and Padian (2018), and find its answers sensitive to the resolution of the meshes. It was read in passages.
- Manafzadeh and Padian (2018), [doi:10.1098/rspb.2018.0727](https://doi.org/10.1098/rspb.2018.0727): only its abstract was read. It reports that in quail hips ligaments ruled out nearly 95% of the poses the bones alone allowed, which is why a pose that is clear here is not thereby a possible one.
- Bishop, Clemente, Weems, Graham, Lamas, Hutchinson, Rubenson, Wilson, Hocknull, Barrett and Lloyd (2017), [doi:10.1098/rsif.2017.0276](https://doi.org/10.1098/rsif.2017.0276): only its abstract was read. It reports that in trackways of Late Triassic theropods the step narrows as the stride lengthens. No figure of it is used.
- Whether two triangles cross, and along how long a line, is read by the interval test of Möller (1997), *A fast triangle-triangle intersection test*, Journal of Graphics Tools 2(2), 25–30, as [`crossing_maths.py`](../../../tools/crossing_maths.py) already has it. That paper was not read, as the [crossing depth study](../../../species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md) says.
- The floor follows the [crossing depth study](../../../species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md), which counted with floors of 0.001 mm, 0.01 mm, 0.1 mm and 1 mm. Which of them to take is this study's choice.
- The sideways gap is this study's own measure. No published measure of how far two bones overlap was read.
- No work on how a walking theropod carries one leg past the other was read.

## What was used

- The model of Hutchinson, Delp, Anderson and Blemker (2017), [doi:10.6084/m9.figshare.4982492.v1](https://doi.org/10.6084/m9.figshare.4982492.v1): the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.
- [Bones V1](../v1/README.md) for the archive's size and checksum and the bones placed, and [Bones V11](../v11/README.md) for the walks' poses. Through that study the hip width is [Bones V10](../v10/README.md)'s, which took it from the scan of van Bijlert, van Soest and Schulp (2021). No bone of that scan is measured or drawn here.
- NumPy and SciPy 1.18.1, Blender 5.2.3 LTS for the pictures, and ffmpeg for the film.

Nothing was downloaded or installed for this study. The four works were read on Europe PMC and their records on Crossref. No archive and no bone from one is in the repository. The saved Blender file and the measures of every frame hold the deposit's bone meshes, so they stay under `build/`, which the repository does not keep, and so does the film. The repository holds the numbers and the two pictures.

## What was done

1. **The arithmetic.** `tools/bones/clear.py` joins meshes into one surface, mirrors one, lays points over one, finds the triangles of two that cross and the length they share, and finds the sideways gap.
2. **The study.** `tools/bones_clear.py` reads the bones [Bones V1](../v1/README.md) placed and the poses [Bones V11](../v11/README.md) wrote, refuses poses that are not the ones that study's table tells of, measures every pair in every frame of every walk and in the pose the file sets, and writes [the table](clear.json), and every frame's measures under `build/`.
3. **Pictures.** `tools/bones_clear_view.py` draws the two pictures and the film from those.

`tools/bones/made_up.py` gained a box whose faces are cut into small triangles, for the tests and the self-test. No tool of a study before was changed.

## Limits

- **Statics only.** Every pose is judged as if the body stood still in it, as in [Bones V5](../v5/README.md) and [Bones V11](../v11/README.md).
- **These walks and no others.** The lifted foot is carried straight forward and the feet stand side by side at each end, because that is how the walking study moves them. A leg swung out round the other, a knee turned out or a foot turned was not tried. That a bone passes through another here says these walks cannot be made, and not that a track that narrow cannot be walked.
- **A sideways gap is not a pose.** It says how far apart or how far into each other two bones are across the animal, as they are.
- **Bones clear is not legs clear.** There is no cartilage, muscle or skin here, and one toe of three on each foot, the left one a mirror image. The trackway [Bones V11](../v11/README.md) read has footprints 51.9 cm wide. Whole feet and flesh take more room than these bones, so a walk that is only just clear here, as the one on lines 0.338 m apart is by 0.004 m, would not be clear with them as these walks pose the legs. [Bones V16](../v16/README.md), added on 29 December 2026, hangs the refitted adult's skin on that walk's bones and finds one leg's skin passing through the other's in all 319 frames.
- **Clear is not possible.** Ligaments and cartilage rule out poses that bones allow, as the work read on quail hips reports.
- **The pelvis's bones are the file's, where the file has them.** In ten of the eleven walks the legs hang from hips set further apart than those bones reach. The scanned hip was not measured, and nothing here says what a pubis of the right width would meet.
- **The hip width is a place on another animal's hip**, with every limit [Bones V10](../v10/README.md) and [Bones V11](../v11/README.md) give it, and the mass centre on the midline is that study's change.
- **Triangles and corners.** How far below the hip a cut lies is known to within a triangle's side, which is up to 0.088 m on a thigh and 0.107 m on a shank. The least distance apart is from corner to corner. A bone lying wholly inside another, with no triangle crossing, would not be noticed, and 5 of the 13 surfaces are not closed. The meshes were measured as the deposit has them and not made finer or coarser, which the work read says such answers are sensitive to.
- **A floor of a micrometre.** Two triangles that share a shorter line are not counted as crossing. The frames counted are the same with no floor and with floors up to 1 mm. The numbers of pairs of triangles are not, and those at rest would be 379 more with none.
- **Squares of 2 cm.** The sideways gap is the least over the squares two bones share from the side, by points no more than 1 cm apart. Other squares were not tried.
- **Two counts that differ.** Blender's search and the measures agree on whether each pair of bones crosses and not on how many pairs of triangles do.
- **Works read in passages or by their abstracts**, as above.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched.
- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.
- **Found by a rule, and nobody who knows these bones has looked.**
- **Not reviewed by a specialist.**

## Reproduce

The archive is not in the repository. The tables of the studies named under [What was used](#what-was-used) have to be there first, with the bones written by `just bones "path/to/Hutchinson Trex SIMM 2005-2013.zip" path/to/rsos201441_si_008.zip --build build/bones/v1`, as [Bones V1](../v1/README.md) gives it, and the poses written by `just bones-hip-walk "path/to/Hutchinson Trex SIMM 2005-2013.zip"`, as [Bones V11](../v11/README.md) gives it.

```bash
just bones-clear --jobs 8
```

```bash
just bones-clear-view --publish docs/bones/v12 --film
```

The first measures the 11 walks, eight at a time, which took about four minutes here, and writes the table here and every frame's measures under `build/`. With `--verify` it writes nothing and fails unless the table is the saved one. The second draws the two pictures and, with `--film`, the film, which needs ffmpeg.

**Checks** — `just test` passes with nothing skipped, 2,449 tests, 95 of them new. 30 are arithmetic on made-up boxes and blades: a surface and its mirror image, the squares it covers from the side, the triangles that cross and the ones that only graze, and what is told of two bones in a pose. 14 pair the parts, cut a walk where the feet on the ground change and carry made-up bones into their parts' frames. 19 run the whole study on the made-up animal, frame by frame, and 5 run the tool as it is called: what is written, verified and refused. 27 read the saved tables and assert them against the tables of the studies before and against every row and figure that this page, its title, the readme, the roadmap and the credits state. `just bones-clear --verify` measured all 11 walks again on the deposit and agrees with the saved table. `just bones-clear-check` and `just blender-check study` pass, and the picture tool held its saved scene up, opened again, before it drew anything from it. To see what these checks would miss, the tools were spoiled 159 ways, one at a time, in copies of the project and not in it. Ten were not noticed by the tools' own tests at first. Five were there before the floor: a surface's open edges written as none, the frames with both feet down swapped with the others, the pose at rest taken from a walk's first frame, the walks never measured several at once, and a walk taken from the wrong place in the series, which only the tests that read the saved table noticed. Five came with the floor: the longest line two bones share written as the sum of their lines, the lines kept told with the places of other lines, the pelvis counted with no floor, its grazes counted as its crossings, and the pairs of bones that only graze counted by frames. Tests were added, and all 159 are noticed now. The picture tool was spoiled 28 ways. Its self-test in Blender did not notice one of the first 23, a bone that is through the other leg and through the pelvis at once drawn in the pelvis's colour, and a frame was added to the self-test for it. It notices all 28 now. The tables, the page's wording and the lists were spoiled 213 ways. Two of the first 190 were not noticed, a group's reach below the hip changed in the table and the guard taken off that keeps SciPy out of Blender, and all 213 are noticed now. Then each of the 465 numbers above this paragraph was changed in turn. Of the 444 then on the page 16 were not noticed at first, among them the years of three works, a journal's volume and pages, the numbers of a list and the hips' distance where it is said again. Tests were added, and all 465 are noticed now. The new tests were read for comparisons that could round differently on the Linux machine that runs the checks. One was found, a count of the pairs of triangles of two boxes whose edges meet, and looking into it is how the grazes were found: the floor, the count of what it leaves out and the five floors compared came from that reading. None of the tests now compares for exact equality two numbers found two ways, and where a made-up bone does not cross another it stands at least 3.6 cm off, so nothing there can round into a graze. Not checked: none of this has run on that machine yet, the walking study's own `--verify` was not run again since its tools are unchanged, nobody has opened the saved Blender file in Blender's window, and nobody who knows these bones has looked.
