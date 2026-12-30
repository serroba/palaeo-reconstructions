# Bones V3 · The published leg now stands on two planted feet with its pelvis free. The hips can sink 1.01 m, and which pose holds the feet is a choice: at the same hips one rule folds the knee 38° forward and another bends it 10° back

27 December 2026 · One published model of a pelvis and hind legs · SciPy 1.18.1 and Blender 5.2.3 LTS · Built under `build/`, nothing fitted, nothing published · Specialist review pending

[The table](stand.json) · [What Blender did with the poses](played.json) · [Bones V4: this stance weighed](../v4/README.md) · [Bones V2: this leg as an armature](../v2/README.md) · [Bones V1: what the deposits hold and where the leg's joints are](../v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — [Bones V2](../v2/README.md) built a published model of the pelvis and hind legs of one Tyrannosaurus as a Blender armature that hangs from its pelvis. Turning a hip there swings a whole leg through the air, and no foot is planted. An animal stands the other way round: its feet stay on the ground and its body moves over them. Can this leg stand on two planted feet with the pelvis free, using only the joint file's own coordinates inside the file's own ranges? Where can the hips then go, and what decides the pose?

**Result** — Yes. The pelvis is put somewhere, and for each leg a solver finds the file's coordinates, inside the file's ranges, that keep that leg's foot where it is planted. With the pelvis level and midway between the feet, a pose was found at 697 of the 2,701 places of a grid a tenth of a metre apart, 679 of them with each leg in its own plane. Straight down, the hips sink 0.95 m with each leg in its plane, where the knee and the ankle reach the ends of their ranges, and 1.01 m once each leg is let out of its plane.

A planted foot does not settle the pose. Each leg has nine coordinates between its ground and the pelvis. Planting the ground fixes six, and three are to spare, so many poses hold the same feet under the same hips and a rule has to choose among them. Two rules were run at the same hips. One stays nearest the pose the file rests in, and it bends the knee 10° backward, to the end of its range. The other stays nearest the middle of the ranges of the four joints that fold the leg, and it folds the knee 38° forward. Both keep both feet planted. The second is what this study draws and films. It is this study's choice and not anatomy: [which pose](#which-pose).

Left to choose the height as well, that rule puts the hips 0.238 m below where the file rests them, 2.987 m above the ground. The solved poses were keyed on the armature of Bones V2, the file was saved and opened again with scripts off, and through 503 frames both feet stay within 4.8 micrometres of where they are planted.

This is geometry and nothing more. Nothing here weighs the animal or asks whether a pose would keep it up, so most of the places the hips can reach are places it could not stand: [limits](#limits).

![Eight panels of the pelvis and hind legs. Six are seen from the right side: the legs straight as the file rests them, folded, with the knee bent back under the same hips, low, with the hips forward and with the hips back. Two are seen from the front, with the hips to each side. A red mark shows where the feet are planted, at the same place in every panel.](stand.webp)

*Eight of the poses of the table. The second and third have the same hips and the same planted feet, and differ only in the rule that chose the pose.*

![Small squares in an arch over the planted feet, drawn over the legs seen from the side. Most are blue. A few orange ones lie along the inner rim of the arch, above a hollow beneath it.](reach.webp)

*Where the hips can go with the pelvis level and midway between the feet. Each square is a place where a pose was found. With `--film` the tool also draws a film of 20.5 seconds, 493 frames, in which the pelvis sinks, leans, shifts and turns over the two planted feet, seen from the side and from the front at once. The film is under `build/` and is not in the repository.*

## Standing on a foot

The joint file is written from the ground up. Its first joint sets a piece of ground, `ground`, under the right toe. The pelvis sits six joints above it, and six more joints run down the left leg to a second piece of ground, `ground2`. The armature of Bones V2 walks the same joints from the pelvis.

Here both pieces of ground are kept where the file rests them, 0.16 m apart across the body. The pelvis is put where it is asked: shifted from where it rests, and turned about the point of it that lies midway between the feet. For each leg the solver then looks for the coordinates of the joints between that leg's ground and the pelvis. The legs share no coordinate, so each is solved by itself.

What is planted is the piece of ground and not the whole foot. Three of the file's coordinates lie in the foot. `toe_roll` swivels the toes on the ground about an upright axis, `phalanx_angle` bends the toes at their first joint, and `mtp_angle` bends them where they meet the metatarsus. So over a planted ground the toes may still swivel and the foot may still come up onto them, as far as those ranges go.

Each leg has nine coordinates between its ground and the pelvis. Planting the ground fixes six of them: three for where it lies and three for which way it is turned. Three are to spare.

## Where the hips can go

The hips were tried on a grid a tenth of a metre apart, from 3.6 m behind where they rest to 3.6 m in front, and from 3.2 m below to 0.4 m above, with the pelvis level and midway between the feet. A place is marked when a pose was found that holds both feet with the pelvis there. Nothing marked touches the edge of that box.

The marked places make one arch over the feet, reaching 2.9 m behind and 2.9 m in front of where the hips rest, and under it is a hollow. With the hips over the feet the legs cannot fold far enough to bring them lower than about a metre below rest. The arch comes lowest at its front end, where the hips are 0.4 m above the ground, and at its back end they are 0.9 m above it. No animal stands there. The map says only that the joints and their ranges allow it.

How far the hips go along single lines, each found to a millimetre or to a twentieth of a degree:

| The pelvis is moved | From | Before a foot is lost | What has then reached an end of its range |
| --- | --- | --- | --- |
| Straight down, each leg in its own plane | rest | 0.952 m | `ankle_angle` of both legs, `knee_angle` of both legs |
| Straight down, every coordinate free | rest | 1.010 m | `ankle_angle` of both legs, `knee_varus` of both legs, `knee_angle` of both legs |
| Straight up | rest | 0.156 m | `phalanx_angle` of both legs |
| Forward | the folded pose | 1.728 m | `phalanx_angle` of both legs |
| Back | the folded pose | 1.356 m | `phalanx_angle` of both legs |
| To its right | the folded pose | 1.023 m | `knee_varus` of the right leg |
| To its left | the folded pose | 1.023 m | `knee_varus` of the left leg |
| Turned to its right, about up | the folded pose | 38.2° | `knee_varus` of the left leg, `knee_angle` of the left leg, `hip_rotation` of both legs |
| Turned to its left, about up | the folded pose | 38.2° | `knee_varus` of the right leg, `knee_angle` of the right leg, `hip_rotation` of both legs |
| Front tipped up | the folded pose | 86.1° | `phalanx_angle` of both legs, `hip_extension` of both legs |
| Front tipped down | the folded pose | 80.0° | `knee_angle` of both legs, `hip_extension` of both legs |
| Rolled to its right | the folded pose | 18.4° | `knee_varus` of the left leg |
| Rolled to its left | the folded pose | 18.4° | `knee_varus` of the right leg |

Upward the hips rise as the foot comes up onto its toes: the joint within the toes, `phalanx_angle`, bends to the end of its range. Forward and back it is the same joint that stops them. To a side it is the knee of the leg on that side, leaning inward as far as `knee_varus` lets it. The tips and turns are large because nothing but the joints limits them.

## Which pose

A rule here is a pose to lean toward. Of all the poses that hold a foot, the solver keeps the one nearest the pose leant toward, where nearness is the sum over the leg's coordinates of the square of each one's distance from it as a share of its range.

Two rules, at the same hips, 0.238 m below rest:

| Rule | Leans toward | hip_extension | knee_angle | ankle_angle | mtp_angle |
| --- | --- | --- | --- | --- | --- |
| Nearest the middle of the folding ranges | hip −10°, knee 40°, ankle −45°, toe base 22.5°, and the rest where they rest | −13.6° | 38.0° | −45.8° | 21.5° |
| Nearest rest | hip 0°, knee 0°, ankle 0°, toe base 0°, and the rest where they rest | 13.8° | −10.0°, its end | −39.8° | 35.9° |

Nearest rest, the leg takes up the drop by bending the knee backward to the −10° the file allows and tipping the thigh back. Nothing in the geometry prefers a knee that folds forward. The second rule was written to get one: it leans toward the middle of the ranges of the hip's extension, the knee, the ankle and the toe base, and toward rest in the five coordinates that are left. It is one sentence of this study's and it stands in for everything that is not in the joint file: weight, muscle, balance and what a living leg does.

Given the height to choose as well, the second rule is nearest the pose it leans toward with the hips 0.238 m below where the file rests them, 2.987 m above the ground. That place is where the film and the lines above start from, and it is called the folded pose here. It is the rule's choice and not a measured stance.

The poses with both legs alike and each in its own plane. The five turns are the same in both legs:

| Pose | Hips from rest | Hips above the ground | hip_extension | knee_angle | ankle_angle | mtp_angle | phalanx_angle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| As the file rests it | not moved | 3.225 m | 0.0° | 0.0° | 0.0° | 0.0° | 0.0° |
| Folded: nearest the middle of the folding ranges | 0.238 m down | 2.987 m | −13.6° | 38.0° | −45.8° | 21.5° | −0.1° |
| The same hips, nearest rest | 0.238 m down | 2.987 m | 13.8° | −10.0° | −39.8° | 35.9° | 0.0° |
| Low | 0.571 m down | 2.654 m | −26.6° | 67.9° | −68.0° | 26.7° | 0.0° |
| Lowest with each leg in its own plane | 0.952 m down | 2.273 m | −34.3° | 90.0° | −90.0° | 34.5° | −0.2° |
| Hips forward | 1.037 m forward, 0.238 m down | 2.987 m | 9.2° | 28.0° | −30.8° | 0.3° | −6.6° |
| Hips back | 0.814 m back, 0.238 m down | 2.987 m | −24.2° | 24.0° | −28.4° | 30.9° | −2.3° |

The poses that take a leg out of its plane. In every pose above, these four coordinates are within a fifth of a degree of zero:

| Pose | Hips from rest | Leg | toe_roll | knee_varus | hip_abduction | hip_rotation |
| --- | --- | --- | --- | --- | --- | --- |
| Hips to its right | 0.238 m down, 0.614 m right | right | 19.2° | −19.4° | 0.0° | 2.5° |
| Hips to its right | 0.238 m down, 0.614 m right | left | −11.6° | 0.0° | 11.6° | 0.0° |
| Hips to its left | 0.238 m down, 0.614 m left | right | −11.6° | 0.0° | 11.6° | 0.0° |
| Hips to its left | 0.238 m down, 0.614 m left | left | 19.2° | −19.4° | 0.0° | 2.5° |
| Lowest of all | 1.010 m down | right | 15.9° | −29.9° | 8.4° | 17.5° |
| Lowest of all | 1.010 m down | left | 15.9° | −29.9° | 8.4° | 17.5° |

With the hips to one side the two legs do different things: the leg on that side leans its shank inward at the knee, and the other swings out at the hip. Shifted to the other side, the legs exchange their coordinates to within a hundredth of a degree. At the very lowest each leg leaves its plane the same way: the thigh swings out and turns, and the shank leans back in at the knee to within half a degree of the end of `knee_varus`.

## In Blender

The armature is the one Bones V2 builds, from the same archive: 13 bones, 18 drivers and 14 bone meshes. One thing is changed. The pelvis bone, which that study locked, is freed.

Each pose is one frame, and 25 numbers at every frame are keyed: three for where the pelvis is, four for its turn, and the 18 coordinates, which the drivers of Bones V2 turn into the bones' turns. Nothing in the file solves anything. No bone has a constraint and no driver is a line of Python, so the file plays with scripts off, and what it plays is numbers found outside it.

Blender's own inverse-kinematics constraint was not tried. It turns bones directly, and in this armature each bone's turn is already set by a driver from a named coordinate, which is what keeps every pose in the joint file's own terms.

## How it was checked

| What is compared | Poses | Farthest apart, micrometres |
| --- | --- | --- |
| The solver's poses, read from the ground under the right foot as the joint file is written | 503 | pelvis 0.53, the other ground 0.094 |
| The saved Blender file, opened again: the two ground bones against where they are planted | 503 | 4.8 |
| The same file: every corner of every bone mesh against the reader | 503 | 4.8 |

- **The file's own way.** The solver works from the pelvis down each leg. Every pose it wrote, the 10 of the table and the 493 of the film, was then read as the joint file is written, from the ground under the right foot up to the pelvis and down to the other ground, with the reader of Bones V1. The pelvis and the other ground come out where they were asked for.
- **Poses with no solver.** The right leg's four folding hinges were stepped through their ranges, and the hip set to keep the pelvis level: 24,206 poses. 14,180 of them leave the pelvis level with the hip inside its range. 2 of those have hips with no marked place at any corner of their cell, the farther 0.146 m from a marked place, which is at the rim of the map. Going the other way, 676 of the 679 marked places have a stepped pose in a cell they are a corner of.
- **Blender.** The saved file was opened again with scripts off and stepped through its frames. The armature hangs from the pelvis and the reader stands on a foot, so the two agree only if the pelvis was keyed where the poses say and every joint between turns as the file says. Blender keeps single-precision numbers, and the check fails above a tenth of a millimetre.
- **Left and right.** How far the pelvis shifts, turns about up and rolls is the same to the left as to the right, to within the fineness each was found to, and what stops it on one side is the other leg's coordinate of what stops it on the other.
- **Tools that test themselves.** `tests/test_bones_stand.py` holds the solver to the reader on a made-up pair of legs: poses the pair certainly stands in are found again, a foot out of reach is said to be out of reach, and the lean decides the pose and not the feet. `just bones-stand-check`, which continuous integration is set to run, plays a made-up pair in Blender in poses made with no solver, then spoils the saved file five ways and fails unless each is noticed: hips left at rest, hips keyed a centimetre off, a knee keyed a tenth short, hips whose turn is read another way, and a mesh set off its bone. It spoils it three more ways and fails unless the check refuses to measure each file: a bone given a constraint, a driver made a script, and a frame too few.

Two faults were found this way and are worth knowing about. The first map was searched through the four places beside each marked one, and the stepped poses showed hips 0.26 m outside it: the rim of the arch runs corner to corner there, and the search had stopped. It now goes through corners as well. And the solver that chooses a pose sometimes arrives at it and runs on to its last iteration without saying it has ended, which first showed as one frame of the film with no pose chosen. It is now begun again from where it stopped, up to three times, and a pose still counts as not chosen if it never says so.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| Finding a pose that puts points where they are wanted | Inverse kinematics as least squares over a model's coordinates. OpenSim's documentation of its own inverse-kinematics tool, [How Inverse Kinematics Works](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim33/pages/53674149), read on 27 December 2026, describes it as minimising a weighted sum of squared marker errors and coordinate errors | `plant` in `tools/bones/stand.py`. Four marks fixed in the planted ground stand in for markers: its origin and a point half a metre along each of its axes. There are no weights, and nothing was measured |
| Keeping each coordinate inside its range | Bounded non-linear least squares. SciPy's [`least_squares`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) with its method `trf`, which its documentation, read the same day, calls Trust Region Reflective and credits to Branch, Coleman and Li (1999) | The first of the solver's two steps, with exact slopes worked out from the joints |
| Choosing among the poses that hold a foot | Minimising a distance from a preferred pose subject to the foot staying put. SciPy's [SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html), sequential least-squares programming, which its documentation credits to Kraft (1988) | The second step, with the ground's place and turn as six equalities. The first solver then sets the foot exactly |
| Leaning toward the middle of a joint's range | A standard way to use a spare joint in robotics. A search found it credited to Liégeois (1977), IEEE Transactions on Systems, Man, and Cybernetics 7(12):868–871. That paper was not read | The second rule |
| Mapping what a limb can reach and ruling poses out | A search found Gatesy, Bäker and Hutchinson (2009), [Journal of Vertebrate Paleontology 29(2):535–544](https://doi.org/10.1671/039.029.0213), which by the search's account of it maps a space of candidate limb poses for a theropod, excludes those that fail constraints, and found that geometric constraints alone did not settle the pose at mid-stance. That paper was not read | The map. Their finding, as reported, is the caution this page repeats: geometry leaves the pose open |
| Following the edge of what can be reached | A flood through neighbouring places of a grid, each begun from the pose found beside it. Standard; no source was read for it | `flood` and `farthest` in the same file |
| Knowing the poses are right | Read each back by an independent calculation, play it in another program and compare, and break things on purpose to see the comparison fail | `read_back` in `tools/bones_stand.py`, `check` and `self_test` in `tools/bones_stand_play.py` |

The established program for this job is OpenSim, whose inverse-kinematics tool solves the same kind of problem on models in its own format. It is not installed here and nothing was installed for this study, so no other program has yet produced these poses. Converting the model with OpenSim's importer and solving the same stance there is the independent check these poses have not had.

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Hutchinson, Delp, Anderson and Blemker (2017), [Tyrannosaurus SIMM musculoskeletal model](https://doi.org/10.6084/m9.figshare.4982492.v1), figshare, version 1: `Hutchinson Trex SIMM 2005-2013.zip`, 1,372,417 bytes, SHA-256 `19709d3d…a06f69d3`. Its readme names the paper it serves: Hutchinson, Anderson, Blemker and Delp (2005), [Paleobiology 31:676–701](https://doi.org/10.1666/04044.1) | The joint file and the 14 bone meshes. The masses the joint file gives its segments were not used, and the muscle file was not read | **The two records of its licence disagree**, as [Bones V1](../v1/README.md#what-was-used) sets out: its DOI record says CC BY 4.0, and figshare's own record and its readme state none |
| [SciPy](https://scipy.org) 1.18.1 | `least_squares` and SLSQP, run as a library | BSD 3-Clause. Nothing was copied from it |
| OpenSim's and SciPy's documentation, at the three pages linked above | Read, to name the techniques. Nothing was copied and OpenSim was not run | Theirs |
| [Bones V1](../v1/README.md) and [Bones V2](../v2/README.md) | The archive's size and checksum, the reader, and the armature | This project's |

Neither paper of the deposit was read for this study, and neither were the two papers a search found. The archive was downloaded for Bones V1 with the project owner's approval, and nothing was downloaded or installed for this study. Neither the archive nor any bone from it is in the repository. The saved Blender file holds the deposit's bone meshes, so it stays under `build/`, which the repository does not keep, and so does the film. The repository holds the numbers and the two pictures.

## What was done

1. **A solver with no Blender in it.** `tools/bones/stand.py` finds the coordinates that keep a planted segment where it is while another segment is put somewhere, with NumPy and SciPy, and follows the edge of what can be reached. Its tests run on a made-up pair of legs.
2. **The study.** `tools/bones_stand.py` opens the archive only if its size and SHA-256 are the ones Bones V1 recorded. It maps where the hips can go, finds how far they go along single lines, runs the two rules, solves one pose for each frame of the film, each begun from the last so that the legs do not jump, and reads every pose back the file's own way. It writes [the table](stand.json), and the film's poses under `build/`.
3. **Blender.** `tools/bones_stand_play.py` builds the armature with the code of Bones V2, frees the pelvis, keys every pose as a frame, saves `build/bones/v3/stand.blend`, opens it again and checks it. It writes [what it found](played.json) only if the check passes.
4. **Pictures.** `tools/bones_stand_view.py` opens the saved file and draws the two pictures and the film from its frames. Every number it writes on a picture is read from the saved tables.

## Limits

- **Geometry only.** No mass, no force and no balance. The joint file gives each segment a mass, and it was not used. Most of the places marked on the map would not keep the animal up, and the search found reported for Gatesy, Bäker and Hutchinson (2009) is that geometry alone does not settle a standing pose. [Bones V4](../v4/README.md) has since weighed these poses with those masses and says which places keep the weight over the feet. This page is left as it was written.
- **The pose is one of many.** Three coordinates of each leg are to spare. The rule that chooses is this study's, and another rule gives another leg under the same hips, as the second and third panels show. [Bones V19](../v19/README.md), added later on 30 December 2026, asks the second rule of living alligators whose steps were recorded.
- **A mark is a pose found, and a blank is not a proof.** Every marked place has a pose that was checked. A blank is a search that found nothing, begun from each pose found beside it and then from five fresh starts.
- **One stance.** The feet are where the file rests them, side by side and 0.16 m apart. No foot is moved, so there is no stride and no step, and the map is for a level pelvis midway between them. The pelvis is tipped and turned only along six lines.
- **A range is the file's, and no more.** Neither paper was read, so what its authors meant each range to stand for is not known here. Nothing keeps a bone from passing through another or through the ground, and across the body the femora already pass through each other at rest, as Bones V1 found.
- **Only the ground is planted.** The toes may swivel on it and the foot may come up onto them as far as the file's ranges go. Nothing says how a living foot bears on the ground.
- **It is not a gait.** The film is a pelvis moved by hand along straight lines over feet that do not move. No pose in it was measured, and nothing in it is timed as an animal moves.
- **One solver, one reader.** The poses come from SciPy and are confirmed by this project's reader and by Blender playing them. OpenSim was not run.
- **One specimen's hind legs.** The model is of MOR 555, with the changes its readme says were made after 2005. Its left leg is its right one mirrored by its authors. There is no tail, back, neck, skull, shoulder or arm in it, and one toe.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched. No skin is bound to this armature, nothing was fitted to it and no refit was changed.
- **The leg deposit's licence is not settled.** Its two records disagree. This page and its pictures credit it as its DOI record states.
- **No specialist has reviewed this.**

## Reproduce

The archive is the file named under [What was used](#what-was-used), from its DOI.

```bash
just bones-stand "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-stand-play "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-stand-view --publish docs/bones/v3 --film
```

```bash
just bones-stand-check
```

The first solves the poses, which takes about four minutes, and writes the table here and the film's poses under `build/`. The second builds `build/bones/v3/stand.blend`, checks it and writes what it found here. The third draws the two pictures and, with `--film`, the film, which needs ffmpeg. The fourth needs no archive. The first two take `--verify`, which writes nothing and fails unless what is found is what is saved: numbers to one part in ten thousand, since the solvers stop at a tolerance and not at an answer, and without the distances the checks measure.

In the saved file each pose is a frame: the film is frames 1 to 493, and the 10 poses of the table follow it.

**Checks** — `just test` passes with nothing skipped, 1,750 tests, 66 of them new. 49 hold the solver to the reader on a made-up pair of legs, try each refusal, hand the choosing step a solver that stays silent and one that returns a worse pose, and test the search of the map and the helpers that write a table. 17 read the two saved tables and assert every row and every figure that this page, the readme and the roadmap state, and that the credits and the armature page point here. `just bones-stand` and `just bones-stand-play` with `--verify` agree with the saved tables, and `just bones-stand-check` and `just bones-rig-check` pass. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. Drawn again from the saved file, the two pictures are the saved ones pixel for pixel. The study was then broken on purpose 116 ways, one at a time, in the solver, the two tools, the tables and the pages. The tests failed on 95. On one more they never ended and were stopped by hand: a search of the map that no longer stops at the edge of its grid. The Blender tool's test of itself caught 16, and 4 in how the study writes its table were caught only by solving from the archive again with `--verify`, which continuous integration cannot run because the archive is not in the repository. A first run of the same breaks missed ten, and a test was added for each. Three of those are the files the Blender check now refuses. The two pictures and 25 frames of the film were looked at. In the film the pelvis is drawn dark from the front while it is turned to its right. That is how its inner surface is lit, and the check of the saved file finds the pose where it should be. The saved file was opened only by scripts: nobody has yet played it in Blender's window.

Leg bones and joints adapted from the SIMM model deposited by Hutchinson, Delp, Anderson and Blemker (2017), CC BY 4.0 as its DOI record states. The poses are solved by this project and are not its authors'. No endorsement by its authors, or by the authors of any work or program named on this page, is implied.
