# Bones V4 · The published leg is weighed, and most of where it can stand it cannot balance: of the 679 places the hips can be over two planted feet, 83 keep its 8,302 kg over the feet, and at its standing height the hips go 0.49 m forward and 0.32 m back before the weight leaves them

27 December 2026 · One published model of a pelvis and hind legs · SciPy 1.18.1 and Blender 5.2.3 LTS · Built under `build/`, nothing fitted, nothing published · Specialist review pending

[The table](balance.json) · [What Blender did with the poses](played.json) · [Bones V5: this leg walked](../v5/README.md) · [Bones V3: this leg stood on two planted feet](../v3/README.md) · [Bones V2: this leg as an armature](../v2/README.md) · [Bones V1: what the deposits hold and where the leg's joints are](../v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — [Bones V3](../v3/README.md) stood a published model of the pelvis and hind legs of one Tyrannosaurus on two planted feet and mapped where its hips can go. That was geometry: nothing there weighed the animal, and the page said most of those places are ones it could not stand in. The joint file gives every segment a mass and a mass centre. Using them, in which of those places does the weight fall over the feet, how far can the hips go before it does not, and does the choice of pose move the weight?

**Result** — The file gives its eleven segments 8,302 kg: 1,077 kg to each leg and the rest to the pelvis, which stands in for the whole body. A body standing still stays up only if its mass centre is over the ground its feet touch. It is needed for standing and it is not enough: [limits](#limits).

The standing study held both feet at 679 places for the hips with each leg in its own plane. At each, three poses were found here: the one that puts the weight farthest back, the one that puts it farthest forward, and the one that puts it nearest the middle of the feet. At 37 of the 679 the weight falls over the part of the toes that is always on the ground in every pose found. At 27 more it does in some pose found. At 19 more it falls over the feet only with the toes flat on the ground. At the other 596 the feet are held and no pose found keeps the weight over them. So 83 places balance, and they make one column over the feet, from the top of the map down to the lowest the hips go.

At the height the standing study chose for its folded pose, the hips go 0.486 m forward and 0.320 m back with the weight over the feet. The feet themselves stay planted for 1.728 m forward and 1.356 m back, so the weight gives out at about a quarter of the way. Straight down it does not give out at all: the hips sink 0.951 m, as far as the joints let them, with the weight over the feet throughout.

The pose moves the weight. Under the same hips, the poses found with the weight farthest back and farthest forward put it 0.119 m apart, and of the standing study's two rules the one that bends the knee back puts the weight behind the part of the toes that is always down, and the one that folds the knee forward keeps it inside.

All of this is along the way the animal faces. Across the animal the file does not agree with itself, and nothing here judges balance from side to side: [across the animal](#across-the-animal).

![Eight panels of the pelvis and hind legs with a dot at the mass centre and a line dropped from it to the ground. In seven, seen from the right side, the line meets the ground on or beside a blue bar under the feet: on it with the legs straight, folded and low, at its ends in three poses, and well ahead of it in the last, where its mark is orange. One panel is seen from the front, and there the line meets the ground just outside the feet.](weight.webp)

*Seven poses of the table and one view from the front. The blue bar is the ground the feet touch in that pose. The last panel is the standing study's pose with the hips forward: the feet are held, and the weight falls 0.565 m ahead of them.*

![Small marks in an arch over the planted feet, drawn over the legs seen from the side. A column of blue squares rises over the feet, darkest in its middle and palest at its back edge. All the rest of the arch is small grey dots.](balance.webp)

*Where the hips can be with the pelvis level and midway between the feet. The blue squares are the 83 places that balance, and the grey dots are the 596 where the feet are held and the weight is not over them. With `--film` the tool also draws a film of 13.0 seconds, 313 frames, in which the hips go forward, back, down and up at the standing height with the weight marked at every frame; in 190 of them the weight falls over what the feet touch. The film is under `build/` and is not in the repository.*

## What the file weighs

| Segment | Mass | How many | Share of the whole |
| --- | --- | --- | --- |
| `pelvis` | 6,148 kg | one | 74.1% |
| `femur` | 820 kg | one in each leg | 19.8% |
| `tibiotarsus` | 177 kg | one in each leg | 4.3% |
| `meta` | 31 kg | one in each leg | 0.7% |
| `phalanx1` | 1 kg | one in each leg | 0.0% |
| `pes` | 48 kg | one in each leg | 1.2% |

Each segment also has a mass centre, given in the segment's own frame. The model has no tail, back, neck or skull, so the mass of everything that is not a leg is the pelvis segment's, with one centre that moves with the pelvis and cannot move against it. That centre lies 0.482 m forward of the pelvis segment's origin, 0.358 m below it and 0.251 m to its left.

The deposit does not say where its masses come from. Its readme names the 2005 paper the model serves and says the model was changed afterwards. A search found Hutchinson, Ng-Thow-Hing and Anderson (2007), [Journal of Theoretical Biology 246:660–680](https://doi.org/10.1016/j.jtbi.2007.01.023), which by the search's account of it estimates the masses and mass centres of the body segments of a Tyrannosaurus from a three-dimensional model. That paper was not read, so whether these masses are its masses is not known here.

The weight of a pose is found two ways that share no code path: summed from the reader, which places every segment from the ground under the right foot, and summed down each leg from the pelvis as the solver works. Over every pose written the two agree to within 0.51 micrometres.

## What counts as over the feet

A foot here is a line. The file ties the toes to a piece of ground by a swivel, and the joints of the foot lie along the way the animal faces, so what a foot touches is taken from the centres of its joints and not from the shape of its bones. The front of a foot is the joint that ties it to the ground. The part of the toes in front of the joint within the toe, 0.430 m long, lies on the ground in every pose. The part behind that joint, 0.224 m more, lies on the ground while that joint is not bent, and lifts when it bends. So a foot touches 0.430 m of ground, or 0.654 m with the toes flat.

A pose is over its feet when the mass centre, dropped straight down, meets the ground within that stretch, and how far inside is measured to its nearer end. Both feet are side by side, so along the way the animal faces the two lines are one stretch.

As the file rests it, the weight falls 0.413 m behind the front of the feet. The toes are flat there, so that is 0.241 m inside what the feet touch, and 0.017 m inside the back end of the part of the toes that is always down. The file's rest pose balances with very little to spare behind.

## Where the hips can be

The places are the standing study's: a grid a tenth of a metre apart, with the pelvis level and midway between the feet. The balanced places lie from 0.3 m behind where the hips rest to 0.5 m in front, and from 0.1 m above rest to 0.9 m below. The places where every pose found balances lie from rest to 0.4 m in front. At the places with the weight over the feet only with the toes flat, the hips are behind rest and the weight is over the back of the toes.

There are also the 18 places it held only by taking a leg out of its plane, along the inner rim of the arch. Each was weighed in the pose found with the weight nearest the middle, and 7 of them keep the weight over the feet.

How much the pose matters depends on the place. Between the pose found with the weight farthest back and the one with it farthest forward, the weight's place differs by 0.163 m at most, at a place 0.7 m in front of rest and 0.7 m below it.

How far the hips go along single lines, each found to a millimetre:

| The hips are moved | From | The weight is kept over | Before it is not | The feet stay planted for |
| --- | --- | --- | --- | --- |
| Forward | the folded height | the part of the toes that is always down | 0.486 m | 1.728 m |
| Back | the folded height | the part of the toes that is always down | 0.103 m | 1.356 m |
| Back | the folded height | the toes, kept flat | 0.320 m | 1.356 m |
| Straight down | rest | the part of the toes that is always down | 0.951 m | 0.952 m |

The folded height is 0.238 m below where the file rests them, the height the standing study's rule chose. Forward, the toes cannot help: the back of the toe is behind the weight. Back, the hips go three times as far with the toes kept flat as on the front part alone.

## The pose moves the weight

Many poses hold the same feet under the same hips, which is what the standing study found. Here they are weighed. At the folded height, with the hips where the file rests them fore and aft:

| Pose | The weight falls, from the front of the feet | From the back end of the part always down |
| --- | --- | --- |
| The standing study's rule nearest rest, the knee bent back | 0.448 m behind it | 0.018 m behind it |
| The standing study's rule nearest the middle of the folding ranges | 0.394 m behind it | 0.036 m inside it |
| Found here: the weight as far back as it goes | 0.451 m behind it | 0.021 m behind it |
| Found here: the weight as far forward as it goes | 0.333 m behind it | 0.097 m inside it |

The standing study said nothing in the geometry prefers a knee that folds forward. Weight does, a little: with the knee bent back the thigh tips back, and its 820 kg goes back with it.

Of the ten poses the standing study named, the six with the hips over the feet keep the weight over them, each by more than 0.2 m with the toes flat. Its poses with the hips forward and with the hips back do not: the weight falls 0.565 m ahead of the feet in one and 0.726 m behind them in the other. Its two poses with the hips to a side are a matter of balance across the animal, which is not judged here.

## The poses

| Pose | Hips from rest | Hips above the ground | The weight falls, from the front of the feet | Ground touched | Inside it by |
| --- | --- | --- | --- | --- | --- |
| As the file rests it | not moved | 3.225 m | 0.413 m behind it | 0.654 m, toes flat | 0.241 m |
| Folded, the weight over the middle of the feet | 0.193 m forward, 0.238 m down | 2.987 m | 0.215 m behind it | 0.430 m | 0.215 m |
| As low as the hips go | 0.951 m down | 2.274 m | 0.362 m behind it | 0.654 m, toes flat | 0.292 m |
| The farthest forward | 0.486 m forward, 0.238 m down | 2.987 m | 0.001 m behind it | 0.430 m | 0.001 m |
| The farthest back on the part of the toes always down | 0.103 m back, 0.238 m down | 2.987 m | 0.430 m behind it | 0.430 m | 0.000 m |
| The farthest back, toes flat | 0.320 m back, 0.238 m down | 2.987 m | 0.653 m behind it | 0.654 m, toes flat | 0.001 m |
| The standing study's hips forward | 1.037 m forward, 0.238 m down | 2.987 m | 0.565 m ahead of it | 0.430 m | outside, by 0.565 m |

The joints that fold a leg, the same in both legs. The four that take a leg out of its plane are within a fifth of a degree of zero in every pose:

| Pose | hip_extension | knee_angle | ankle_angle | mtp_angle | phalanx_angle |
| --- | --- | --- | --- | --- | --- |
| As the file rests it | 0.0° | 0.0° | 0.0° | 0.0° | 0.0° |
| Folded, the weight over the middle of the feet | −10.1° | 38.5° | −46.0° | 18.1° | −0.6° |
| As low as the hips go | −34.3° | 90.0° | −89.8° | 34.2° | 0.0° |
| The farthest forward | 24.8° | −10.0° | −53.4° | 77.1° | −38.5° |
| The farthest back on the part of the toes always down | −42.7° | 62.3° | 0.0° | 25.4° | −45.0° |
| The farthest back, toes flat | −35.3° | 46.5° | 0.0° | −11.3° | 0.0° |
| The standing study's hips forward | 9.2° | 28.0° | −30.8° | 0.3° | −6.6° |

The second pose is the standing study's folded leg with the hips moved 0.193 m forward, where its rule puts the weight over the middle of the part of the toes that is always down, as far from both of its ends as it can be. The film starts and ends there.

The farthest forward is a pose with the knee bent back to the −10° the file allows and the foot high on its toes. It is the solver's extreme and not a stance: it was asked only how far forward the hips go with the weight still over the feet, and that is the pose that answers.

## Across the animal

Across the animal the file does not agree with itself, and this study reports that and does not repair it.

The two feet are planted 0.16 m apart and the hips are 0.20 m apart. The body's mass centre, the pelvis segment's, lies 0.301 m to the left of the right hip, which is 0.101 m beyond the left one. So the whole weight falls 0.061 m outside the line of the left foot, in the rest pose and in every pose that keeps the hips midway between the feet. Read as it is given, the model would fall to its left.

The likeliest reading is that the model was made for one leg, and that the body's mass centre was set off to the middle of a body whose hips are farther apart than the 0.20 m at which the mirrored leg was attached. If the body's centre lay midway between the hips, they would be 0.602 m apart. It is this study's reading and no source's: the deposit says nothing on it, and the papers were not read.

Two things follow. Balance is judged here along the way the animal faces and not across it. And the hips can be shifted 1.023 m to either side with the feet held, as the standing study found, so there is room to carry the weight over either foot. No pose here does that.

## In Blender

The poses were played on the armature of Bones V2 by the standing study's tool, given this study's poses: 13 bones, 18 drivers, 14 bone meshes, the pelvis freed, and 25 numbers keyed at every frame. The file was saved and opened again with scripts off, and through 320 frames both feet stay within 3.4 micrometres of where they are planted.

Blender weighs nothing here. The weight on each picture and each frame of the film is drawn from the table, at the place the reader gives it, over bones that Blender has placed. The saved file holds no constraint and no driver that is a line of Python, as before.

## How it was checked

| What is compared | Poses | Farthest apart, micrometres |
| --- | --- | --- |
| The solver's poses, read from the ground under the right foot as the joint file is written | 320 | pelvis 0.53, the other ground 0.083 |
| The weight summed down each leg from the pelvis, against the weight from that reading | 320 | 0.51 |
| The saved Blender file, opened again: the two ground bones against where they are planted | 320 | 3.4 |
| The same file: every corner of every bone mesh against the reader | 320 | 3.3 |

- **Poses with no solver, drawn at random.** The farthest-back and farthest-forward poses are a search's answers, so they were tested against poses that no search made. The right leg's four folding hinges were given angles drawn at random, the hip set to keep the pelvis level, and the left leg given the same angles: 40,000 poses. 25,386 of them leave the pelvis level with the hip inside its range, and 24,379 of those have solved places on all four sides. For each, how far ahead of the hips its weight falls was compared with the least and the greatest the solver found at those four places. None lies outside them, within 5 mm.
- **Poses with no solver, stepped.** The same hinges stepped evenly through their ranges give 24,206 poses, of which 14,180 leave the pelvis level. They are where every search is also begun from, as set out below.
- **The file's own way.** Every pose written, the 7 of the table and the 313 of the film, was read as the joint file is written, from the ground under the right foot up to the pelvis and down to the other ground. The pelvis and the other ground come out where they were asked for.
- **Blender.** The saved file was opened again with scripts off and stepped through its frames, as in the standing study, and the check fails above a tenth of a millimetre.
- **Tools that test themselves.** `tests/test_bones_balance.py` holds the weighing to hand sums on a made-up pair of legs with masses, checks the slope of the weight against small steps, checks what a foot touches with the toe flat and lifted, and checks that the solver given an aim still holds the feet and that no pose beside the one it finds does better. `just bones-stand-check`, which continuous integration is set to run, still passes, and now also carries its made-up pair along from frame to frame and fails unless a floor said a centimetre from where it is shows.

One fault was found this way and is worth knowing about. The first search for the farthest poses began each place from the pose found beside it, and the random draw showed 15 poses whose weight lay outside what the search called farthest, the worst by 0.077 m. A leg can fold a second way, with the knee bent back to the end of its range, and a search begun from a neighbour that folds forward does not cross to it. Every search is now also begun from the stepped pose nearest what it looks for, and the draw finds none outside.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| Deciding whether a body standing still stays up | The support polygon. Wikipedia's article [Support polygon](https://en.wikipedia.org/wiki/Support_polygon), read on 27 December 2026, gives it as the region the centre of mass must lie over for an object resting on the ground to be statically stable, which on flat ground is the convex hull of its points of contact, and cites McGhee and Frank (1968) and Bretl and Lall (2008) for it. Those two were not read | `touching` and `inside` in `tools/bones/balance.py`. Along the way the animal faces, the hull of two lines side by side is one stretch |
| Saying how far inside | The shortest distance from where the weight falls to the edge of that region. A search found this called the static stability margin. No source was read for it | `inside_m` in the table |
| One mass centre from many segments | The mean of the segments' mass centres, each counted by its mass. Standard. No source was read for it | `weighed` in the same file, and `carried`, which sums the same thing down each leg |
| Finding the pose with the weight farthest one way | Minimising a quantity over a model's coordinates subject to the feet staying put. SciPy's [SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html), as in the standing study, with where the weight falls in place of the distance from a preferred pose | `plant` in `tools/bones/stand.py`, given an aim |
| Knowing a search's extreme is one | Sampling at random and looking for anything beyond it. Standard. No source was read for it | `drawn` in `tools/bones_balance.py` |
| The mass and mass centre of this animal | A search found Hutchinson, Ng-Thow-Hing and Anderson (2007), cited above. That paper was not read | Not used. The masses are the joint file's |

The established program for this job is OpenSim, which reads models of this kind and reports their mass centres. It is not installed here and nothing was installed for this study. OpenSim was not run, so no other program has weighed these poses.

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Hutchinson, Delp, Anderson and Blemker (2017), [Tyrannosaurus SIMM musculoskeletal model](https://doi.org/10.6084/m9.figshare.4982492.v1), figshare, version 1: `Hutchinson Trex SIMM 2005-2013.zip`, 1,372,417 bytes, SHA-256 `19709d3d…a06f69d3`. Its readme names the paper it serves: Hutchinson, Anderson, Blemker and Delp (2005), [Paleobiology 31:676–701](https://doi.org/10.1666/04044.1) | The joint file, now with the mass and mass centre it gives each segment, and the 14 bone meshes. The muscle file was not read | **The two records of its licence disagree**, as [Bones V1](../v1/README.md#what-was-used) sets out: its DOI record says CC BY 4.0, and figshare's own record and its readme state none |
| [SciPy](https://scipy.org) 1.18.1 | `least_squares` and SLSQP, run as a library | BSD 3-Clause. Nothing was copied from it |
| Wikipedia, [Support polygon](https://en.wikipedia.org/wiki/Support_polygon) | Read, to name the criterion. Nothing was copied | CC BY-SA 4.0 |
| [Bones V1](../v1/README.md), [Bones V2](../v2/README.md) and [Bones V3](../v3/README.md) | The archive's size and checksum, the reader, the armature, the solver, the places and the poses | This project's |

Neither paper of the deposit was read for this study, and neither were the three papers named above that a search found or an article cited. The archive was downloaded for Bones V1 with the project owner's approval, and nothing was downloaded or installed for this study. Neither the archive nor any bone from it is in the repository. The saved Blender file holds the deposit's bone meshes, so it stays under `build/`, which the repository does not keep, and so does the film. The repository holds the numbers and the two pictures.

## What was done

1. **The reader reads the masses.** `tools/bones/simm.py` now keeps the mass centre the joint file gives each segment, and refuses one that is not three numbers.
2. **Weighing, with no Blender in it.** `tools/bones/balance.py` finds a pose's one mass centre, what each foot touches, and how far inside it the weight falls. It also finds the outline round several feet and how far inside that a point lies, which this study's one stretch does not need and its tests cover.
3. **A solver that takes an aim.** `tools/bones/stand.py` can now be told what to bring least among the poses that hold a foot. With no aim it does what it did, and the standing study's saved tables still verify.
4. **The study.** `tools/bones_balance.py` opens the archive only if its size and SHA-256 are the ones Bones V1 recorded and the standing study's table was written from it. It weighs the file's rest pose and the standing study's named poses, finds three poses at every place of the map, finds the edges, runs the two checks with no solver, weighs each frame of a film, and reads every pose back the file's own way. It writes [the table](balance.json), and the film's poses under `build/`.
5. **Blender.** `tools/bones_stand_play.py`, the standing study's tool, plays any study's table of poses. It writes [what it found](played.json) only if its check passes. It also learnt to check poses that say where their feet are, which no pose here does.
6. **Pictures.** `tools/bones_balance_view.py` opens the saved file and draws the two pictures and the film. Every number it writes on a picture is read from the saved tables.

## Limits

- **Standing still only.** The criterion is for a body at rest. Nothing here asks what force a joint or a muscle would need to hold a pose, whether the ground or a bone would bear it, or what happens once the body moves. A pose that passes is one that would not tip over if it could be held. A pose that fails would tip.
- **Along the animal only.** Across it the file's masses and its hips do not fit each other, and balance from side to side is not judged.
- **The masses are the file's.** Where they come from is not stated in the deposit, and the paper a search found was not read. Three quarters of the mass is one segment with one fixed centre standing in for the tail, body, neck and head, so nothing here can move the tail or the neck to help. [Bones V15](../v15/README.md), added on 29 December 2026, takes the tail's share out of that segment and swings it.
- **A foot is a line of joint centres.** It has one toe, no width, no claw and no pad. Whether the back of the toe is down is decided by whether its joint is within a millimetre of where it rests. A living foot bears on the ground some other way.
- **Every pose and no pose are a search's answers.** The marks of balance are poses found and weighed. That nothing lies beyond the farthest poses was tested with random draws, with each leg in its plane and both legs alike. The places held only out of plane were weighed in one pose each.
- **One stance.** The feet are side by side where the file rests them and the pelvis is level and midway between them. No foot is moved. [Bones V5](../v5/README.md) has since lifted each foot in turn, with the pelvis carried to the side until the weight is over the other. This page is left as it was written.
- **The extremes are not stances.** The farthest-forward pose bends the knee backward. Nothing keeps a bone from passing through another or through the ground.
- **It is not a gait.** The film is a pelvis moved by hand along straight lines over feet that do not move, each frame weighed as if it stood still. No pose in it was measured.
- **One solver, one reader.** The poses come from SciPy, and the weight is confirmed only by this project's two ways of summing it.
- **One specimen's hind legs.** The model is of MOR 555, with the changes its readme says were made after 2005. Its left leg is its right one mirrored by its authors.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched. No skin is bound to this armature, nothing was fitted to it and no refit was changed.
- **The leg deposit's licence is not settled.** Its two records disagree. This page and its pictures credit it as its DOI record states.
- **No specialist has reviewed this.**

## Reproduce

The archive is the file named under [What was used](#what-was-used), from its DOI. The standing study's table has to be there first.

```bash
just bones-balance "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-balance-play "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-balance-view --publish docs/bones/v4 --film
```

The first weighs the poses, which takes about seven minutes, and writes the table here and the film's poses under `build/`. The second builds `build/bones/v4/balance.blend`, checks it and writes what it found here. The third draws the two pictures and, with `--film`, the film, which needs ffmpeg. The first two take `--verify`, which writes nothing and fails unless what is found is what is saved: numbers to one part in ten thousand, and without the distances the checks measure.

In the saved file each pose is a frame: the film is frames 1 to 313, and the 7 poses of the table follow it.

**Checks** — `just test` passes with nothing skipped, 1,826 tests, 76 of them new. 55 hold the weighing to hand sums on a made-up pair of legs with masses, check each slope against small steps, try each refusal, and test the marking of a place, the search of the map and its edges, the two checks with no solver and the helpers that write a table. 21 read the two saved tables and assert every row and every figure that this page, the readme and the roadmap state, and that the credits and the standing page point here. `just bones-balance` and `just bones-balance-play` with `--verify` agree with the saved tables. So do `just bones-stand` and `just bones-stand-play`, the standing study's, after the changes made here to the reader, the solver and the tool that plays poses. `just bones-stand-check` and `just bones-rig-check` pass. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. Drawn again from the saved file, the two pictures are the saved ones pixel for pixel. The study was then broken on purpose 78 ways, one at a time, in the weighing, the tool, the solver, the reader, the tables and the pages, and the tests failed on all 78. A first run of 74 breaks missed seven, and a test was added for each. Breaks that only solving from the archive again would show were not tried: that takes seven minutes a time, and continuous integration cannot run it because the archive is not in the repository. The two pictures and 5 frames of the film were looked at. The saved file was opened only by scripts: nobody has yet played it in Blender's window.

Leg bones, joints and masses adapted from the SIMM model deposited by Hutchinson, Delp, Anderson and Blemker (2017), CC BY 4.0 as its DOI record states. The poses are solved and weighed by this project and are not its authors'. No endorsement by its authors, or by the authors of any work or program named on this page, is implied.
