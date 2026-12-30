# Bones V5 · The published leg is walked 3.03 m with its weight over the feet that are down at every frame: steps of 1.01 m, the pelvis carried 0.17 m from side to side to get over each foot, and the longest step it can take that way grows from 1.07 m to 2.09 m as the hips sink

27 December 2026 · One published model of a pelvis and hind legs · SciPy 1.18.1 and Blender 5.2.3 LTS · Built under `build/`, nothing fitted, nothing published · Specialist review pending

[The table](step.json) · [What Blender did with the poses](played.json) · [Bones V4: this leg weighed standing](../v4/README.md) · [Bones V3: this leg stood on two planted feet](../v3/README.md) · [Bones V2: this leg as an armature](../v2/README.md) · [Bones V1: what the deposits hold and where the leg's joints are](../v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — [Bones V4](../v4/README.md) weighed a published model of the pelvis and hind legs of one Tyrannosaurus as it stood on two planted feet, and found where its hips can be with its weight over them. No foot moved. Can a foot be lifted, carried forward and put down with the weight over what is still on the ground the whole time? Where does the pelvis have to go for that, and how long a step can be taken so?

**Result** — Yes. The way is the one robotics calls static walking: a walk made of poses in each of which the body would stay up if it stopped there. Before a foot is lifted the weight is brought over the other foot, and it stays there until the lifted foot is down again. It is a very cautious way to walk, and nothing here says the animal walked so: [limits](#limits).

The walk goes from standing with the feet side by side to standing so again 3.03 m on: half a step, two whole steps and half a step, each step 1.01 m, with the hips 2.987 m up as the standing study chose. It is 319 poses, one for each frame of a film of 13.3 seconds. In 155 of them both feet are down, and the weight falls inside the outline round both or on its edge. In the other 164 one foot is in the air, and the weight falls on the line of the other within 0.049 micrometres, at the middle of the part of that foot that is always down.

Three things follow from the poses.

- **The pelvis has to go a long way to the side.** The feet's lines are 0.16 m apart, and to take the weight from over one to over the other the pelvis is carried 0.172 m. It is never midway between the feet. It stays between 0.065 m and 0.237 m to the right of where it rests, because the file puts the body's mass centre to the left of its own hips, as the balance study found. So how far it goes to each side is the file's and not an animal's: [how far the pelvis goes to a side](#how-far-the-pelvis-goes-to-a-side).
- **The pelvis goes forward only while both feet are down.** Each time the weight is taken from the rear foot to the front one the pelvis goes 1.09 m forward. While a foot is carried the pelvis goes back, by 0.04 m to 0.08 m: the leg being carried takes its own mass forward, and the weight has to stay where it is.
- **A lower pelvis takes a longer step.** The longest step for which every pose tried of a whole stride was found is 1.07 m with the hips 3.125 m up, 1.35 m at the height of the walk, 1.75 m at 2.725 m and 2.09 m at 2.425 m. What gives out each time is the first thing asked: standing with the feet a step apart and the weight over the rear one.

Through the whole walk the knees stay bent forward, between 21.0° and 51.4°, and no coordinate leaves its range. Two sit at an end of theirs in every frame. The file lets a hip swing out to the side and not in, so the right leg, which the pelvis leans over throughout, cannot lean at its hip. It leans at its knee and at its toe: [what the joints do](#what-the-joints-do).

On one foot there is nothing to spare to either side. A foot here is a line with no width, so the weight is on that line or it is off the foot.

![Six poses of the pelvis and hind legs seen from the right side, in two columns, each with a dot at the mass centre and a line dropped from it to the ground. Under each pose the feet are seen from above as two short lines with a dot where the weight falls: between the two lines where the animal stands on both feet, and on one line where the other foot is in the air and its line is drawn pale.](step.webp)

*Six of the 319 poses. Under each, the feet are seen from above with the animal's left up the page. A dark line is a foot that is down, a pale one a foot that is carried, and the shaded shape is the outline round the feet that are down.*

![A plan of the walk seen from above. Dark lines mark where each foot stands: three places for the left foot along the top and three for the right along the bottom. Blue dots run in a zigzag from one foot's line to the other's. Grey dots run in the same zigzag lower down, to the right of the feet. Below the plan four blue bars grow longer from top to bottom.](walk.webp)

*The whole walk from above, and the longest step found at four heights of the hips. Across, the plan is drawn four times as wide as it is along. With `--film` the tool also draws a film of the walk, 13.3 seconds and 319 frames, square to suit a phone held upright, with the weight marked at every frame from the side and from above. The film is under `build/` and is not in the repository.*

## The way of walking

Every frame is asked three things. The pelvis is level and 0.238 m below where the file rests it, which is the height the standing study chose. Each foot's piece of ground is where the frame says: on the ground and still, or carried. And the weight falls where the frame says: over one foot, or on the way from one foot to the other.

Over a foot means over the middle of the part of that foot that is always on the ground, 0.215 m from either end of it. On the way from one foot to the other means on the straight line between those two middles. That line starts and ends on the edge of the outline round both feet and stays inside it between.

A carried foot's piece of ground is kept level and lifted 0.15 m at the middle of its swing. Every move is eased at both ends, as the standing study's film was. A shift of weight takes 30 frames, a half step 36 and a whole step 48. None of those times is measured from anything: they are this study's, chosen so that the film can be followed, and the poses do not depend on them.

Where the pelvis has to be is found by trying. The legs are solved for a place, as the standing study solves them. The model is weighed, as the balance study weighs it. The pelvis is then moved by what the weight is off by, and that is done again until the weight is within a tenth of a micrometre of where it was told to fall.

## How far the pelvis goes to a side

With the feet side by side as the file rests them, and the hips at the height of the walk:

| The weight falls | Pelvis to the right of where it rests | Pelvis forward of where it rests |
| --- | ---: | ---: |
| Midway between the feet | 0.151 m | 0.193 m |
| On the line of the right foot | 0.237 m | 0.194 m |
| On the line of the left foot | 0.065 m | 0.193 m |

At rest the weight falls 0.221 m to the left of the right foot's line and 0.061 m to the left of the left foot's, which is outside both feet. That is the disagreement the balance study set out [across the animal](../v4/README.md#across-the-animal): the body's mass centre is to the left of the model's own hips. This study takes the file as it is given. Every pose here therefore has the pelvis to the right of where it rests, and how far it stands from each foot is not a finding about the animal.

What does not depend on that is the distance between the two: 0.172 m of pelvis to move the weight the 0.16 m from one foot's line to the other's. The pelvis goes farther than the weight because the planted legs do not go with it.

## The walk

| Move | Foot carried | Frames | Pelvis forward | Pelvis to the right |
| --- | --- | ---: | ---: | ---: |
| Weight onto the right foot | none | 30 | 0.001 m | 0.086 m |
| Left foot forward, half a step | left | 36 | −0.035 m | 0.000 m |
| Weight onto the left foot | none | 30 | 1.086 m | −0.172 m |
| Right foot through, a whole step | right | 48 | −0.077 m | 0.000 m |
| Weight onto the right foot | none | 30 | 1.088 m | 0.172 m |
| Left foot through, a whole step | left | 48 | −0.077 m | 0.000 m |
| Weight onto the left foot | none | 30 | 1.086 m | −0.172 m |
| Right foot up beside it, half a step | right | 36 | −0.042 m | 0.000 m |
| Weight between the feet | none | 30 | 0.001 m | 0.086 m |

A step is the distance from one foot to the other when both are down, so a foot carried through travels two. The walk begins with one standing pose, which with the 318 frames of the moves makes 319.

## The longest step

A whole stride was tried at each length: standing with the feet a step apart and the weight over the rear foot, the weight taken to the front foot, the rear foot carried through to a step in front, and the same again on the other side. The longest step is the longest length at which a pose was found for every frame tried, 8 of each move. Lengths were tried 0.25 m apart and then halved down to 0.01 m.

| Hips | Below where the file rests them | Longest step | At the next length tried, no pose was found for |
| --- | ---: | ---: | --- |
| 3.125 m up | 0.100 m | 1.07 m | standing with the feet a step apart |
| 2.987 m up | 0.238 m | 1.35 m | standing with the feet a step apart |
| 2.725 m up | 0.500 m | 1.75 m | standing with the feet a step apart |
| 2.425 m up | 0.800 m | 2.09 m | standing with the feet a step apart |

At the height of the walk the longest step was then tried again through 24 poses of each move, and a pose was found for every one.

The walk takes steps of 1.01 m, which is 75% of the longest at its height. That share is this study's choice. Nothing here says how long a step the animal took, and no trackway was compared.

## What the joints do

The least and the most each coordinate is given in the 319 poses, beside the range the joint file allows it. The names are the joint file's. `hip_extension` swings a thigh forward and back, `hip_abduction` swings it out to the side and `hip_rotation` turns it about its own length. `knee_angle` bends a knee and `knee_varus` tilts the shank to the side. `mtp_angle` bends the toe where it meets the metatarsus, `phalanx_angle` bends it at its first joint, and `toe_roll` swivels it on the ground.

| Coordinate | The file's range | Right leg | Left leg | Frames at an end of the range, right and left |
| --- | --- | --- | --- | --- |
| `hip_extension` | −65° to 45° | −24.3° to 14.7° | −25.5° to 14.9° | 0 and 0 |
| `hip_abduction` | 0° to 45° | 0.0° to 0.0° | 1.2° to 4.8° | 319 and 0 |
| `hip_rotation` | −30° to 30° | −0.6° to 1.6° | 0.0° to 0.0° | 0 and 0 |
| `knee_angle` | −10° to 90° | 21.7° to 51.4° | 21.0° to 51.1° | 0 and 0 |
| `knee_varus` | −30° to 0° | −7.8° to −2.2° | 0.0° to 0.0° | 0 and 319 |
| `ankle_angle` | −90° to 0° | −58.7° to −21.5° | −58.1° to −20.7° | 0 and 0 |
| `mtp_angle` | −45° to 90° | −3.8° to 32.4° | −3.7° to 34.1° | 0 and 0 |
| `phalanx_angle` | −45° to 0° | −11.1° to 0.0° | −11.5° to 0.0° | 31 and 50 |
| `toe_roll` | −45° to 45° | 2.1° to 7.7° | −4.8° to −1.2° | 0 and 0 |

The pelvis is to the right of where it rests in every pose, so both legs lean the same way. The left leg leans by swinging out at the hip. The right leg has its foot nearer the middle of the animal than its hip, and the file's range lets a hip swing out and not in. So the right hip stays at the end of its range, which is where it rests, through all 319 frames, and the lean is taken at the knee and the toe. The left knee is at the end of its sideways range, where it rests, in every frame as well. This is the file's sideways disagreement again, and not a finding about the animal.

Each foot is on the ground in 237 of the 319 frames. The toe lies flat, with every joint named for the foot on the ground, in 11 of those for the right foot and 20 for the left. In the rest the back of the toe is lifted and the foot stands on the part that is always down.

A planted foot does not stay quite still. As the leg over it leans, its line turns on the ground by up to 0.98°. From one frame to the next no coordinate changes by more than 2.6°.

## In Blender

The poses were played on the armature of Bones V2 by the standing study's tool, given this study's poses: 13 bones, 18 drivers, 14 bone meshes, the pelvis freed, and 25 numbers keyed at every frame. Here each pose also says where each foot's piece of ground is, and the check measures each ground bone against that. The file was saved and opened again with scripts off, and through 319 frames both ground bones stay within 1.2 micrometres of where their frame puts them.

Blender weighs nothing here. The weight on each picture and each frame of the film is drawn from the table, at the place the reader gives it, over bones that Blender has placed. The saved file holds no constraint and no driver that is a line of Python, as before.

## How it was checked

| What is compared | Poses | Farthest apart, micrometres |
| --- | --- | --- |
| The solver's poses, read from the ground under the right foot as the joint file is written | 319 | pelvis 0.13, the other ground 0.1 |
| Where the weight falls, against where the frame tells it to fall | 319 | 0.18 |
| With one foot down, the weight against that foot's line | 164 | 0.049 |
| The saved Blender file, opened again: the two ground bones against where each frame puts them | 319 | 1.2 |
| The same file: every corner of every bone mesh against the reader | 319 | 1.1 |

- **Judged as written.** Each pose is rounded as it is saved, read again from that, and weighed. What the table and the film say of a frame is what the saved numbers give.
- **Nothing is written if a frame fails.** The tool stops, and writes no table, if any frame's weight is more than a hundredth of a millimetre from where it was told to fall, outside the outline of the feet that are down by more than that, or past an end of the one foot it stands on.
- **Every pose ended.** In all 319 the solver's choosing step ended, so none is a pose it gave up on.
- **The file's own way.** Every pose was read as the joint file is written, from the ground under the right foot up to the pelvis and down to the other ground, with that ground where the frame puts it. The pelvis and the other ground come out where they were asked for.
- **Blender.** The saved file was opened again with scripts off and stepped through its frames, as in the standing study, and the check fails above a tenth of a millimetre.
- **Tools that test themselves.** `tests/test_bones_step.py` walks a made-up pair of legs with masses: it checks that every frame's weight is over the feet that are down, that a foot the weight is on cannot be lifted, that a walk too long for the legs stops at the move that loses a foot, and that the whole study and its tool run on that pair and refuse what they should. `just bones-stand-check`, which continuous integration is set to run, carries its made-up pair along from frame to frame and fails unless a floor said a centimetre from where it is shows.

One fault was found this way and is worth knowing about. The first walk told the weight to fall on a point fixed on the ground under each foot. A planted foot turns a little as the leg over it leans, so that point was not on the foot's line, and on the made-up pair a frame on one foot had its weight 2.5 mm off the line it stood on. Where the weight is told to fall is now read from the foot as it lies in each pose.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| Walking without ever being off balance | Static walking. Rokbani, Ammar Cherif and Alimi (2009), "Toward Intelligent Biped-Humanoids Gaits Generation", a chapter of *Humanoid Robots*, InTech, [doi:10.5772/6732](https://doi.org/10.5772/6732), read on 27 December 2026 in the copy at [arXiv:1212.1800](https://arxiv.org/abs/1212.1800). Its section 4.3 describes static walking as a succession of stable standing positions, so that a robot halted at any moment of it is still standing. With both feet down it puts the centre of mass at the centre of the polygon of support, and on one foot it puts it on the supporting foot | `moments` and `walk` in `tools/bones_step.py`. With both feet down the weight here is taken in a straight line from one foot to the other, which keeps it inside the outline and not at its centre |
| Deciding whether a pose stays up | The support polygon, as in [Bones V4](../v4/README.md#the-technique-and-where-it-comes-from) | `outline` and `within` in `tools/bones/balance.py`, which that study wrote and did not need |
| Finding where the pelvis has to be | Moving it by what the weight is off by and weighing again, until it is off by nothing. Standard. No source was read for it | `settled` in `tools/bones_step.py` |
| Finding each pose | SciPy's `least_squares` and SLSQP, as in the standing study | `hold` in `tools/bones/stand.py`, unchanged |
| Finding the longest step | Stepping out until a length fails, then halving the gap. Standard. No source was read for it | `longest` in `tools/bones_step.py` |

Walking that is not static is judged in robotics by where the push of the ground acts, which is called the zero-moment point. A search found it described, no source was read for it, and nothing here uses it.

The established program for this job is OpenSim, which reads models of this kind. It is not installed here and nothing was installed for this study. OpenSim was not run, so no other program has weighed these poses.

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Hutchinson, Delp, Anderson and Blemker (2017), [Tyrannosaurus SIMM musculoskeletal model](https://doi.org/10.6084/m9.figshare.4982492.v1), figshare, version 1: `Hutchinson Trex SIMM 2005-2013.zip`, 1,372,417 bytes, SHA-256 `19709d3d…a06f69d3`. Its readme names the paper it serves: Hutchinson, Anderson, Blemker and Delp (2005), [Paleobiology 31:676–701](https://doi.org/10.1666/04044.1) | The joint file, with the mass and mass centre it gives each segment, and the 14 bone meshes. The muscle file was not read | **The two records of its licence disagree**, as [Bones V1](../v1/README.md#what-was-used) sets out: its DOI record says CC BY 4.0, and figshare's own record and its readme state none |
| [SciPy](https://scipy.org) 1.18.1 | `least_squares` and SLSQP, run as a library | BSD 3-Clause. Nothing was copied from it |
| Rokbani, Ammar Cherif and Alimi (2009), [arXiv:1212.1800](https://arxiv.org/abs/1212.1800) | Read, to name the way of walking and what it asks of each pose. Nothing was copied | Its licence was not looked up |
| [Bones V1](../v1/README.md), [Bones V2](../v2/README.md), [Bones V3](../v3/README.md) and [Bones V4](../v4/README.md) | The archive's size and checksum, the reader, the armature, the solver, the height, the masses and the weighing | This project's |

Neither paper of the deposit was read for this study. The archive was downloaded for Bones V1 with the project owner's approval, and nothing was downloaded or installed for this study. Neither the archive nor any bone from it is in the repository. The saved Blender file holds the deposit's bone meshes, so it stays under `build/`, which the repository does not keep, and so does the film. The repository holds the numbers and the two pictures.

## What was done

1. **The study.** `tools/bones_step.py` opens the archive only if its size and SHA-256 are the ones Bones V1 recorded and the standing and balance studies' tables were written from it. It finds how far the pelvis goes to each side, finds the longest step at four heights, makes the walk, judges every frame as it is saved, and reads every pose back the file's own way. It writes [the table](step.json), and the walk's poses under `build/`.
2. **Blender.** `tools/bones_stand_play.py`, the standing study's tool, plays the poses. It writes [what it found](played.json) only if its check passes. This is the first study whose poses say where their feet are, which the balance study taught the tool to check.
3. **Pictures.** `tools/bones_step_view.py` opens the saved file and draws the two pictures and the film. Every number it writes on a picture is read from the saved tables.

Nothing was changed in the reader, the solver or the weighing.

## Limits

- **Statics only.** Every pose is judged as if the body stood still in it. Nothing here asks what force a joint or a muscle would need to hold a pose or to move between two, how fast anything moves, or what the body's own motion would do to its balance. A walking animal is off balance for much of each step and catches itself. This walk never is, and that is what makes it a test of reach and weight and not a gait. [Bones V23](../v23/README.md) asks a living bird whether it walks so, and it does not. [Bones V24](../v24/README.md) walks this leg off balance.
- **It is not how an animal walks.** The pelvis is kept level at one height and does not turn. The carried foot's piece of ground is kept level. The times are chosen for the film. No pose was measured from an animal or a trackway, and no step length was compared with one.
- **Across the animal the file does not agree with itself.** The body's mass centre is to the left of the model's hips. The poses are right for the file as it is given, and the pelvis's place to the side, the hip held at the end of its range and the knee that takes the lean all come from that.
- **A foot is a line of joint centres.** It has one toe, no width, no claw and no pad. On one foot the weight is put on that line with nothing to spare to either side. A foot with width would leave room, and how much is not known here.
- **The masses are the file's.** Three quarters of the mass is one segment with one fixed centre standing in for the tail, body, neck and head, so nothing here can move the tail or the neck to help.
- **The longest step is a search's answer.** It is the longest for which poses were found, through 8 frames of each move and, at one height, through 24. A longer one might be found another way: with the pelvis lower, tilted or turned, or with the weight told to fall elsewhere on a foot than its middle.
- **One way of choosing each pose.** Among the poses that hold the feet and put the weight where it is told, the solver takes the one that departs least from the pose the standing study's rule leans toward, with the four joints that fold a leg at the middle of their ranges. Another rule would give other angles.
- **Nothing keeps a bone from passing through another.** The two legs pass each other 0.16 m apart, and nothing checks that their bones clear.
- **One solver, one reader.** The poses come from SciPy, and the weight is confirmed only by this project's own reading.
- **One specimen's hind legs.** The model is of MOR 555, with the changes its readme says were made after 2005. Its left leg is its right one mirrored by its authors.
- **Not joined to the adult.** The adult's rig of 84 bones is untouched. No skin is bound to this armature, nothing was fitted to it and no refit was changed. [Bones V16](../v16/README.md), added on 29 December 2026, hangs the refitted adult's skin on these bones and finds which of them it does not cover.
- **The leg deposit's licence is not settled.** Its two records disagree. This page and its pictures credit it as its DOI record states.
- **No specialist has reviewed this.**

## Reproduce

The archive is the file named under [What was used](#what-was-used), from its DOI. The standing and balance studies' tables have to be there first.

```bash
just bones-step "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-step-play "path/to/Hutchinson Trex SIMM 2005-2013.zip"
```

```bash
just bones-step-view --publish docs/bones/v5 --film
```

The first makes the walk, which takes about three minutes, and writes the table here and the walk's poses under `build/`. The second builds `build/bones/v5/step.blend`, checks it and writes what it found here. The third draws the two pictures and, with `--film`, the film, which needs ffmpeg. The first two take `--verify`, which writes nothing and fails unless what is found is what is saved: numbers to one part in ten thousand, and without the distances the checks measure.

In the saved file each pose is a frame: the walk is frames 1 to 319.

**Checks** — `just test` passes with nothing skipped, 1,881 tests, 55 of them new. 40 walk a made-up pair of legs with masses: they check what each frame is asked, where the pelvis settles and that it is moved until the weight is right both forward and to the side, every frame of a walk, how a pose is judged, the longest step and what gives out past it, what the joints and the feet are counted as doing, and the whole study and its tool with each refusal. 15 read the two saved tables and assert every row and every figure that this page, the readme and the roadmap state, that every link on this page leads to a file and a heading, and that the credits and the balance page point here. `just bones-step` and `just bones-step-play` with `--verify` agree with the saved tables, and so do `just bones-stand-play` and `just bones-balance-play` with theirs. The standing and balance studies' own solving was not run again: nothing in their tools, tests or tables was changed. `just bones-stand-check` and `just bones-rig-check` pass. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. Drawn again from the saved file, the two pictures are the saved ones pixel for pixel. The study was then broken on purpose 159 ways, one at a time, in the tool, the outline it uses, the tables and the pages. A first run missed 17, all in the tool. A test was added for each, and the tests now fail on all 159. Three more breaks that only making the walk again from the archive would show were tried, and `--verify` failed on all three. Continuous integration cannot run that, because the archive is not in the repository. The two pictures and 12 frames of the film were looked at. The saved file was opened only by scripts: nobody has yet played it in Blender's window.

Leg bones, joints and masses adapted from the SIMM model deposited by Hutchinson, Delp, Anderson and Blemker (2017), CC BY 4.0 as its DOI record states. The poses are solved and weighed by this project and are not its authors'. No endorsement by its authors, or by the authors of any work or program named on this page, is implied.
