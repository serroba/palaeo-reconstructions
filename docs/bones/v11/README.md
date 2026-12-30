# Bones V11 · With its hips 0.378 m apart, as the scanned hip puts them, the published leg takes the same steps with its weight over its feet, and its pelvis is carried 0.363 m from side to side where it was carried 0.173 m; with both feet set on one line it is carried 0.007 m

28 December 2026 · Two published deposits, of two animals · Poses found by a rule, nothing measured from an animal, nothing published · Specialist review pending

[The table](walk.json) · [What the picture tool found](drawn.json) · [Bones V5: the walk](../v5/README.md) · [Bones V10: the hip bones laid on the scanned hip](../v10/README.md)

The walk here is the one this project's Tyrannosaurus had until 30 December 2026. [Bones V22](../v22/README.md) moved it over to a leg let out at the hip and keeps this one as the control.

**Question** — [Bones V5](../v5/README.md) walked the published leg as its joint file has it, with the hips 0.200 m apart. [Bones V10](../v10/README.md) laid the model's hip bones on the scanned hip and found its two hip joint centres 0.378 m apart there. Can the leg still be walked, its weight over the feet that are down at every frame, with its hips that far apart? How far does the pelvis then go from side to side? And what happens when the feet are set towards one line, which is how the one fossil trackway read here has them?

**Result** — It can, and it takes the same steps. Each hip joint was moved 8.9 cm out from the place midway between the two, and nothing else of the joint file was changed. The walking study, run whole on that model, finds a walk of the same 319 frames in steps of 1.01 m, and the same longest step at each of its four heights: 1.07 m, 1.35 m, 1.75 m and 2.09 m. What changes is across the animal. The feet's lines are 0.338 m apart where they were 0.160 m apart, and the pelvis is carried 0.363 m from side to side where it was carried 0.173 m.

Set towards one line, the feet take that carrying away again. With each foot's piece of ground moved in until the feet's lines are 0.25 m, 0.16 m, 0.08 m and 0.00 m apart, a walk was found at every one, all 319 frames of it, and the pelvis is carried 0.268 m, 0.171 m, 0.089 m and 0.007 m. The model's hip can swing a leg out to the side and not in, so each leg reaches in at the knee. With both feet on one line each knee is bent in by between 5.2° and 7.0° through the whole walk, and both hips are at the inward end of their range in all 319 frames.

The trackway read gives something to hold this against, by this study's own arithmetic and not its authors'. Two paces of 174 cm and 173 cm and a stride of 346 cm put the middle footprint 13 cm from the line through the other two, or anywhere from 9 cm to 16 cm if the stride is no better known than the centimetre it is given to. That is 0.057 of the hip height the paper estimates for the trackmaker with its knee and ankle bent, and 0.046 of the one it estimates with the leg straight. The model's feet are 0.054 of its own hip height apart as the file sets them, and 0.113 with the hips at the scanned width and the feet left under them. So far as one trackway of another tyrannosaurid can say, feet 0.338 m apart are about twice as far apart as the trackmaker's by the first of those hip heights and about two and a half times by the second, and of the walks here the one with the feet 0.16 m apart is the nearest to it by either.

Every frame is a pose the model would stay up in if it stopped there. None is how an animal walks. [Bones V23](../v23/README.md) holds this to a living bird. Nothing here says that the narrow walks are ones the bones allow: a foot here is a line with no width, a lifted foot is carried straight forward past the leg that stands, and nothing checks that one bone clears another. [Bones V21](../v21/README.md), added on 30 December 2026, walks the same model with its legs let out at the hip.

![Above, the published legs from the right side at one frame of a walk, with the scanned hip and tail riding on the pelvis. Below, four walks at the same frame from in front: as published with the hips 0.20 m apart, with the hips 0.38 m apart, with the mass centre on the midline as well, and with both feet on one line as well. Over each a bar for how far the pelvis is carried: 0.17 m, 0.36 m, 0.36 m and 0.01 m](walks.webp)

![Five walks at one frame from in front, the hips 0.38 m apart and the mass centre on the midline, with the feet's lines 0.34 m, 0.25 m, 0.16 m, 0.08 m and 0.00 m apart. Over each a bar for how far the pelvis is carried, 0.36 m, 0.27 m, 0.17 m, 0.09 m and 0.01 m, and under each how far a knee is bent in and a hip swung out](tracks.webp)

A film of the four walks side by side, with the last of them from the side under the scanned hip and tail, is drawn under `build/` and is not in the repository.

## The hips set apart

The joint file hangs each leg from the pelvis by a joint that holds the thigh at a fixed place in the pelvis's frame, and those two places are 0.200 m apart across the animal. `tools/bones/hips.py` moves each by the same amount out from the place midway between them, here 8.9 cm, so that they are 0.378 m apart. Nothing else of the file is changed: not a length, a range, a mass or the way any joint turns. The model's own hip bones are not moved and no longer reach the hips, so on the pictures of the wide model they are left out and the scanned hip is drawn.

0.378 m is how far apart [Bones V10](../v10/README.md) found the two centres, whole. Each was carried by its own ilium and they did not come to one height or one place along the body: turned to the model's directions, 0.371 m of the 0.378 m is across the animal, 0.074 m along it and 0.005 m up. The model's joints are set that far apart straight across, so each lies 3.7 cm from where its ilium carried its centre.

The feet follow the hips. The file rests each foot's line 2.0 cm inside its hip, so with the hips 0.378 m apart the feet's lines are 0.338 m apart.

## Four models, one walk each

Each model was put through the walking study whole: how far the pelvis has to go to each side, the longest step at four heights, the walk, and every frame judged as it is saved.

| Model | Hips apart, m | Feet's lines apart, m | Pelvis to the right of where it rests, least and most, m | Carried from side to side, m | Right knee bent in by up to | Left knee bent in by up to |
| --- | --- | --- | --- | --- | --- | --- |
| As published | 0.200 | 0.160 | 0.065 and 0.237 | 0.173 | 7.8° | 0.0° |
| Hips at the scanned width | 0.378 | 0.338 | −0.030 and 0.333 | 0.363 | 10.8° | 1.0° |
| As published, mass centre on the midline | 0.200 | 0.160 | −0.094 and 0.078 | 0.172 | 2.6° | 3.1° |
| Hips at the scanned width, mass centre on the midline | 0.378 | 0.338 | −0.190 and 0.173 | 0.363 | 5.7° | 6.3° |

In all four the walk has 319 frames, 155 with both feet down and 164 with one, in steps of 1.01 m, and the longest step found at each height is the same to the four figures the search gives. Moving the hips apart changes nothing along the animal, where a step is made.

The first row is the model untouched. It has to come out as [Bones V5](../v5/README.md) has it, and it does: the tool holds its table against that study's saved one, key by key, and writes nothing if they differ.

The pelvis is carried as much further as the feet are further apart, and a little more: 0.190 m further, where the feet's lines are 0.178 m further apart. The weight has to go from over one foot's line to over the other's.

**The mass centre.** The file puts the mass centre of the pelvis segment, 6,148 kg of the model's 8,302 kg, 0.201 m to the left of the place midway between the hips. That is why the published model's pelvis is never to the left of where it rests, and with the hips set apart it is why the right knee takes the lean, bent in by up to 10.8° where the left one is bent in by 1.0°. For the two rows named for it that mass centre is put across at the place midway between the hips. This is a change to what the file says, made to show what the file's choice does. The pelvis is then carried as far, to both sides, and the two knees share the lean.

Not quite to both sides alike. With the pelvis's mass centre on the midline the weight at rest still falls 0.8 cm to the right of the place midway between the feet. The file gives the left thigh the same mass centre across as the right one, 3.9 cm to the right in each thigh's own frame, where it gives the left shank and the left metatarsus the mirror image of the right one's. [Bones V4](../v4/README.md)'s table holds each.

## The feet set towards one line

Each foot's piece of ground is moved across, towards the other foot's line, by the same amount, and the walk is asked for again: the same step of 1.01 m, the same moves and the same 319 frames. The first row of each table is the model's own walk, with nothing moved.

With the hips at the scanned width and the mass centre on the midline:

| Feet's lines apart, m | Each foot set in by, cm | Pelvis carried, m | Right knee bent in, least and most | Left knee bent in, least and most | Frames with the right hip at its inward end | Frames with the left hip at its inward end |
| --- | --- | --- | --- | --- | --- | --- |
| 0.338 | 0.0 | 0.363 | 0.0° and 5.7° | 0.0° and 6.3° | 154 | 165 |
| 0.250 | 4.4 | 0.268 | 0.0° and 5.6° | 0.0° and 6.2° | 178 | 186 |
| 0.160 | 8.9 | 0.171 | 0.0° and 5.5° | 0.4° and 6.0° | 223 | 319 |
| 0.080 | 12.9 | 0.089 | 2.5° and 5.5° | 3.1° and 6.0° | 319 | 319 |
| 0.000 | 16.9 | 0.007 | 5.2° and 6.1° | 5.7° and 7.0° | 319 | 319 |

With the hips at the scanned width and the mass centre where the file has it:

| Feet's lines apart, m | Pelvis carried, m | Pelvis to the right of where it rests, least and most, m | Right knee bent in, least and most | Left knee bent in by up to |
| --- | --- | --- | --- | --- |
| 0.338 | 0.363 | −0.030 and 0.333 | 0.0° and 10.8° | 1.0° |
| 0.250 | 0.270 | 0.016 and 0.285 | 2.0° and 10.7° | 0.9° |
| 0.160 | 0.175 | 0.062 and 0.237 | 5.0° and 10.6° | 0.9° |
| 0.080 | 0.091 | 0.103 and 0.194 | 7.7° and 10.5° | 0.9° |
| 0.000 | 0.007 | 0.144 and 0.151 | 10.2° and 11.6° | 0.8° |

All 10 walks were found, each through all 319 frames. In every one the two hip joints stay 0.378 m apart at every frame, and the weight is over the feet that are down as the walking study asks.

The pelvis is carried a little further than the feet's lines are apart, by between 0.7 cm and 2.5 cm with the mass centre on the midline. With both feet on one line the weight never has to change sides, and 0.007 m is all the pelvis moves across.

**How a leg reaches in.** The file lets each hip swing its leg out to the side by up to 45° and in not at all. With a foot inside its hip the hip stays at that end, and the leg is brought in below it: at the knee, which the file lets bend in by up to 30°, and by a roll at the toe. The file also lets each thigh turn about its own length by up to 30° either way, and the most any walk here turns one by is 4.0°. So the knees in these tables are not a finding about a knee. They are where this file's ranges and the walking study's way of choosing a pose send the lean, and a hip allowed to swing in could take it instead. Where the file's authors took those ranges from was not read.

With the file's mass centre the walk on one line is lopsided: the pelvis stays between 0.144 m and 0.151 m to the right of where it rests and the right knee is bent in by more than 10° throughout. That is the file's mass centre again, and it is why the pictures set the feet in on the model with the mass centre on the midline.

## What the trackway says

McCrea, Buckley, Farlow, Lockley, Currie, Matthews and Pemberton (2014) describe trackways they attribute to tyrannosaurids. Their Trackway A is three footprints in a row, left, right and left. The paper's first table gives the two paces between them as 174 cm and 173 cm and the stride from the first to the third as 346 cm, and the mean width of a footprint as 51.9 cm. Its text gives the trackmaker two hip heights: 2.87 m with the leg straight, found from the length of a footprint, and 2.30 m with the knee and ankle bent.

Two paces and the stride between their ends are the sides of a triangle whose corners are the three footprints. `tools/bones/trackway.py` finds its height over the stride, which is how far the middle footprint lies from the line through the other two: 13.2 cm. In a trackway that runs straight that is how far apart the left foot's line and the right foot's line are. The stride is given to the centimetre. Half a centimetre longer it gives 9.3 cm, and half a centimetre shorter 16.1 cm.

The angle between the two paces at the middle footprint comes to 171.3° by the same three lengths. The table prints 117° for it. The paper's diagnosis says the footprints are in line, with that angle near 180°, and that they overlap the middle of the trackway. That is what the lengths give, and footprints 51.9 cm wide on lines 13 cm apart do overlap its middle. So the lengths are taken here and the 117° is not. How the two came to differ is not known here. The correction published for the paper in 2015 concerns one reference and not the table.

As a share of hip height the trackway's lines are 0.057 apart by the bent-leg estimate and 0.046 by the straight-leg one. The model stands 2.987 m at the hip at the height it is walked at, with its knees bent, so the bent-leg estimate is the one held against it here, which is this study's choice. The model's feet's lines are 0.054 of its hip height apart as the file sets them and 0.113 with the hips at the scanned width and the feet under them.

This compares one animal with another. The trackmaker was not this animal, the paper's bent-leg estimate puts its hip lower than the model's is here, how wide its hips were is not known, and three footprints are one stride.

## The scanned hip and tail on the walking pelvis

On the pictures and the film the scanned hip and tail ride on the model's pelvis. They are turned back by the turn [Bones V10](../v10/README.md) turned both legs alike by, 1.5°, which takes the model's directions to the scan's, and the place midway between the two hip joint centres as that study carried them is put at the place midway between the model's hip joints. This is how they are drawn. Nothing here weighs the tail, moves it or lets it touch anything, and the mass the walk is judged by is the file's own. [Bones V15](../v15/README.md), added on 29 December 2026, gives the tail a weight of its own in this walk's first pose and asks how much of the pelvis's carrying a swing could do.

## In Blender

`tools/bones_hip_walk_view.py` solves nothing and weighs nothing. For each walk it draws it makes a handle for each segment, hangs the segment's bones on it, and keys the handle at every frame with the matrix the walking tool wrote. It saves the scene, opens it again with scripts off, and holds 40 handles at frames 1, 49, 160 and 319 against those matrices before it draws anything. The most any is off is under a micrometre, and the tool stops above a tenth of a millimetre. [What it found](drawn.json) is saved here.

The deposit holds no bone for the left foot's toes, only plain boxes, so the left toes are not drawn, as in the studies before.

## How it was checked

- **The model untouched.** Run through this tool, the published model has to be walked as [Bones V5](../v5/README.md) walked it. The tool holds 9 parts of its table against that study's saved table, numbers to within one part in ten thousand, and writes nothing unless they agree. What differs from one run to the next, four measures of how exactly a pose was reached, is left out of that.
- **Each first walk.** Walked again by the part of the tool that sets feet to a track, with nothing set in, each wide model has to give the walk it gave the first time, or nothing is written.
- **Judged as written.** Each pose is rounded as it is saved, read again from that and weighed, as in the walking study. The tool writes nothing if any frame of any of the 14 walks has its weight more than a hundredth of a millimetre from where it was told to fall, or outside the feet that are down by more than that. In all of them the most is under a micrometre.
- **The file's own way.** Every pose of every walk was read as the joint file is written, from the ground under the right foot up to the pelvis and down to the other ground, and both come out within a micrometre of where they were asked for.
- **The hips stay apart.** The distance between the two hip joints was measured in every pose of every walk set to a track: 0.378 m, least and most.
- **Blender.** As above.
- **Tools that test themselves.** `tests/test_bones_hips.py` sets a made-up pair of legs' hips apart and checks that each joint moves by the same amount, that the feet follow, and that a joint that does not move its segment straight across is refused. `tests/test_bones_trackway.py` sets footprints on two lines a known distance apart and finds that distance. `tests/test_bones_hip_walk.py` runs the whole study on the made-up pair: the feet's ground has to be exactly as far apart as each track says, a track too narrow for that pair's legs has to give out and say at which move, and the tool has to refuse a walking table that says something else, a joining table of another model, and a walk that does not keep its weight over its feet.
- **By eye.** The two pictures and frames of the film.
- **The saved table.** The tests read it and check it against the tables of the studies before and against every figure this page states.

## The technique and where it comes from

- The way of walking is [Bones V5](../v5/README.md)'s, unchanged, and that page says where it comes from.
- McCrea, Buckley, Farlow, Lockley, Currie, Matthews and Pemberton (2014), [doi:10.1371/journal.pone.0103613](https://doi.org/10.1371/journal.pone.0103613), for the trackway. It was read for this study in passages and not whole: its abstract, its diagnosis of the footprints, its account of Trackway A, its first table and its estimate of hip height.
- The correction to it, [doi:10.1371/journal.pone.0117606](https://doi.org/10.1371/journal.pone.0117606), was read whole.
- No published way of giving a jointed model the hip width of another specimen was read, and none of setting a model's feet to a trackway. Both are this study's own rule.
- No other work on trackways was read. How narrow the trackways of other large theropods are, and what has been written about how they placed their feet, is not known here.

## What was used

- The model of Hutchinson, Delp, Anderson and Blemker (2017), [doi:10.6084/m9.figshare.4982492.v1](https://doi.org/10.6084/m9.figshare.4982492.v1): the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.
- The scan of van Bijlert, van Soest and Schulp (2021), [doi:10.6084/m9.figshare.14387081.v1](https://doi.org/10.6084/m9.figshare.14387081.v1): the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and its figshare record.
- The trackway paper, for seven figures of its table and text. Its licence statement places it in the public domain. Nothing else of it is used.
- [Bones V1](../v1/README.md) for the archive's size and checksum and the bones placed, [Bones V3](../v3/README.md) for the stance and the height, [Bones V4](../v4/README.md) for the masses and the weighing, [Bones V5](../v5/README.md) for the walk, and [Bones V10](../v10/README.md) for the distance between the hips and the turn.
- NumPy and SciPy 1.18.1, Blender 5.2.3 LTS for the pictures, and ffmpeg for the film.

Nothing was downloaded or installed for this study. The paper and its correction were read on Europe PMC. Neither archive nor any bone from one is in the repository. The saved Blender file holds the deposits' bone meshes, so it stays under `build/`, which the repository does not keep, and so does the film. The repository holds the numbers and the two pictures.

## What was done

1. **Hips.** `tools/bones/hips.py` sets a model's two hip joints a chosen distance apart, puts the mass centre of the segment they hang from midway between them, and gives the matrix by which another frame's bones ride on that segment.
2. **Footprints.** `tools/bones/trackway.py` is the arithmetic of three footprints in a row.
3. **The study.** `tools/bones_hip_walk.py` opens the archive only if its size and SHA-256 are the ones [Bones V1](../v1/README.md) recorded and the three tables it is handed were written from it. It walks the four models, sets the two wide ones to each track, and writes [the table](walk.json), and the walks' poses under `build/`.
4. **Pictures.** `tools/bones_hip_walk_view.py` draws the two pictures and the film from those poses.

One thing was changed in the walking study's tool: the lines that sum up a walk's frames were made a function of their own, so that this tool tells a walk in the same words. That study's table is as it was, which the first check above shows.

## Limits

- **Statics only.** Every pose is judged as if the body stood still in it, as in [Bones V5](../v5/README.md). A walking animal is off balance for much of each step and catches itself. This walk never is, so how far the pelvis is carried here is how far statics asks, and no measure of how far an animal swayed.
- **The hip width is a place on another animal's hip.** It is [Bones V10](../v10/README.md)'s, with every limit that page gives: the legs are of MOR 555 and the hip of RGM.792000, with elements of BHI 3033 that the mesh does not mark, nothing checks a centre against a socket, and the two centres differ by 7.0 cm along the body as that page measures it. Here they are set straight across.
- **Only the two joints were moved.** No bone was reshaped, and no muscle, range or mass was changed to suit hips that far apart. The model's own hip bones no longer reach its hips.
- **The mass centre on the midline is this study's change.** The file's own puts it 0.201 m to the left. Neither was measured from an animal here, and why the file has it there was not read.
- **How a leg reaches in is the file's ranges.** The hip cannot swing in, so the knee bends in and the toe rolls, and the thigh's turn about its own length is little used. Whether a knee of this animal could bend in by 5° to 7°, or a hip could swing in instead, is not known here.
- **A foot is a line.** It has one toe, no width and no pad. The trackway's footprints are 51.9 cm wide. Feet's lines 0.00 m apart are two lines in one place, which no two feet can be.
- **Nothing keeps a bone from passing through another.** A lifted foot is carried straight forward. With the feet's lines close it is carried through the leg that stands, and nothing checks for it. The narrow walks are walks of lines and weights.
- **The trackway is another animal's.** A tyrannosaurid with an estimated hip height of 2.30 m with its leg bent and 2.87 m with it straight, where the model's is 2.987 m as it walks here. Its lines are this study's arithmetic on three lengths given to the centimetre, and the table's own angle does not agree with them.
- **One trackway paper, read in passages.**
- **The scanned hip and tail are drawn on, and no more.** No pubis and no ischium is drawn on the wide model.
- **One solver, one reader**, as in the walking study, and one way of choosing each pose.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched.
- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.
- **Found by a rule, and nobody who knows these bones has looked.**
- **Not reviewed by a specialist.**

## Reproduce

Neither archive is in the repository. The tables of the studies named under [What was used](#what-was-used) have to be there first, and for the pictures the bones written by `just bones "path/to/Hutchinson Trex SIMM 2005-2013.zip" path/to/rsos201441_si_008.zip --build build/bones/v1`, as [Bones V1](../v1/README.md) gives it.

```bash
just bones-hip-walk "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-hip-walk-view --publish docs/bones/v11 --film
```

The first walks the 14 walks, four at a time, which took a little over three minutes here, and writes the table here and the poses under `build/`. With `--verify` after the archive's name it writes nothing and fails unless the table is the saved one. The second draws the two pictures and, with `--film`, the film, which needs ffmpeg.

**Checks** — `just test` passes with nothing skipped, 2,354 tests, 89 of them new. 12 set a made-up pair of legs' hips apart, put its mass centre midway and carry another frame's bones on it. 8 are the arithmetic of three footprints. 41 run the tool on the made-up pair with masses: the four models, a track that can be walked and one that cannot, what is refused, and what is written and verified. 28 read the saved tables and assert them against the tables of the studies before and against every row and figure that this page, its title, the readme, the roadmap and the credits state. `just bones-hip-walk --verify` walked all 14 walks again on the deposit and agrees with the saved table, and `just bones-step --verify` agrees with the walking study's saved table after the change to its tool. `just blender-check study` passes. To see what these checks would miss, the tools were spoiled 127 ways, one at a time, in copies of the project and not in it. Of the 125 tried first, 121 were noticed by the tests and four were not: the least distance between the hips written for the most, that distance measured in the first frame alone, figures written to two places and not seven, and a walk's telling left without how much a coordinate changes from one frame to the next. Tests were added for those, and all 127 are noticed now. The tables, the page's wording and the lists were spoiled 137 ways, and every one was noticed. Then each of the 275 numbers above this paragraph was changed in turn. Five are not figures, the four numbers of a list and the 256 of SHA-256. Of the other 270, five were not noticed at first: the hips' distance where it is said again, the 180° of the paper's diagnosis, two specimen numbers in the limits, and the year where the paper is first named. Tests were added for those, and all 270 are noticed now. That run is also how the paper's second hip height was found: looking for the passage behind a sentence nothing held, the straight-leg 2.87 m turned up beside the 2.30 m this page had used alone, and the tool, the table and the page were changed to carry both. The new tests were read for comparisons that could round differently on the Linux machine that runs the checks, and none compares for exact equality two numbers found two ways. Not checked: nobody has opened the saved Blender file in Blender's window, and nobody who knows these bones or trackways has looked.
