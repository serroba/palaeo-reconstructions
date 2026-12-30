# Bones V24 · A Tyrannosaurus that keeps going over each foot: its leg can do it at every pace tried, and the rule behind it finds a living bird's weight to within 5 mm

30 December 2026 · A rule's walk, not a recorded one · This study did not change the walk in use · Specialist review pending

[The table](fall.json) · [Bones V23: the bird does not walk as our Tyrannosaurus does](../v23/README.md) · [Bones V22: the walk in use](../v22/README.md) · [Bones V5: where the old balance rule comes from](../v5/README.md)

The walk in use on this page is the one of [Bones V21](../v21/README.md), which this project's Tyrannosaurus had until 30 December 2026. [Bones V26](../v26/README.md) moved it over to the walk with longer steps found here.

**Question** — Bones V23 found that a living bird falls from foot to foot, where this project's Tyrannosaurus stops over each one. Can the Tyrannosaurus's leg walk with a body that keeps going, on the footprints it treads now, and what does that change?

**Result** — Yes. At the walking pace others think likeliest the leg reaches the ground in every frame, the body makes 72% of its way ahead on one foot where it made none, and it sways 19 cm where it swayed 34. The bird makes 77% on one foot. Asked first where that bird's own weight was, the new rule is 2.4 mm off at the median and the old one 25.3 mm. The leg can also take longer steps this way: up to 2.12 m, where 1.35 m was the most.

![Two walks of a pelvis and two legs, one above the other, each with a ball at the middle of the animal's weight and its path from above. In the walk in use the path is a zigzag from the middle of one foot to the middle of the next. In the new walk it is a smooth wave that stays between the feet.](walk.webp)

![A living bird's stride from above, with four footprints. The path its weight took and the path the new rule gives lie almost on each other, a shallow wave between the feet. The rule in use gives a zigzag from foot to foot.](bird.webp)

## The rule

A body on one foot is a weight on top of a stick: it tips away from where the foot presses, and faster the farther it has gone. Kajita and others (2003) use that the other way round for walking robots. If it is known where the feet will press, there is one path along which the weight has to go for them to press there. The weight then starts to move before the foot does.

Where the feet press is the same as before: the middle of the foot that is down, and from one to the other while both are down. Nothing is fitted. The old rule is this one for a body with no height.

## First, the bird

The rule was given when and where the walking tinamou's feet pressed, how high its weight was and how long the stride is. It then said where the weight was at each moment.

| | Median | Most |
|---|---:|---:|
| The rule in use | 25.3 mm | 52.5 mm |
| The new rule | 2.4 mm | 4.8 mm |
| A straight line down the middle, at an even pace | 8.7 mm | 10.7 mm |

The motion and the forces in that file come out of one simulation, in which they have to agree. So that the weight falls over the press is how the file was made. What this shows is that a whole bird, with its legs swinging and its body rising and falling, goes as a single weight at one height would.

The straight line is there because it knows nothing of balance, and it already beats the rule in use. The new rule puts 76% of the bird's way ahead on one foot, and it was 77%.

## Then the Tyrannosaurus

The footprints, the height of the pelvis, the way the hips are let out, how a lifted foot is carried and the solver are those of the walk in use. That walk was made again by the same code and came out as it was saved, bone for bone. One whole stride from the middle of each walk is told of here, 157 frames.

| | In use | New rule, same timing | 0.41 steps a second | 0.66 | 0.84 | 0.66, longer steps |
|---|---:|---:|---:|---:|---:|---:|
| One step | 1.01 m | 1.01 m | 1.01 m | 1.01 m | 1.01 m | 1.94 m |
| Speed | 0.31 m/s | 0.31 m/s | 0.41 m/s | 0.65 m/s | 0.80 m/s | 1.25 m/s |
| Time on one foot | 60% | 60% | 81% | 81% | 81% | 81% |
| Way ahead made on one foot | 0% | 32% | 63% | 72% | 75% | 72% |
| Weight goes from side to side | 34 cm | 31 cm | 28 cm | 19 cm | 15 cm | 19 cm |
| Frames in which the ground would have to press outside the feet | 44 | 0 | 0 | 0 | 0 | 1 |
| Frames in which a leg bone passes through the pubis | 63 | 41 | 29 | 0 | 0 | 0 |
| Fastest joint | 63°/s | 52°/s | 43°/s | 64°/s | 81°/s | 167°/s |

- **The rule alone is not enough.** At the timing of the walk in use the body still makes only 32% of its way on one foot. The pace matters as much.
- **The walk in use would not stay up in motion.** Each of its poses is one the body could stand still in. But it starts and stops between them, and for that the ground would have to press outside the feet in 44 frames, by as much as 0.86 m. Hurried to 0.66 steps a second it would be 56 frames and 4.6 m.
- **The bones clear each other more.** The body sways less, so a leg passes through the pubis in none of the frames at 0.66 steps a second, against 63. The file has the pubis to one side. With it moved up to 3 cm across that is still none, and with 4 cm it is 47 against 71. The longer steps are at 10 with 3 cm and 58 with 4. No leg passes through the other in any of these walks. Fewer crossings do not show that a walk is right.
- **Longer steps are in reach.** Van Bijlert, van Soest and Schulp (2021) give a Tyrannosaurus of about this size steps of 1.94 m, from a tyrannosaurid's trackway, at 1.28 m/s. The leg walks that in every frame, with its ankle turning more than twice as fast.

![The walk in use above and the new walk with longer steps below. The lower animal's legs are spread wider, and its footprints are nearly twice as far apart.](strides.webp)

## What was chosen

- **81% of a step on one foot** is the bird's share, given to an animal thousands of times as heavy.
- **0.41, 0.66 and 0.84 steps a second** are what van Bijlert and others work out from the swing of the tail. They are not measured either.
- **1.01 m** is this project's step. The 1.94 m walk is there because that number was published, and it was read before the leg's reach was known.
- **Two whole steps between a start and a stop.** What is left of those in the stride told of puts the weight up to 5 cm from where a walk without end would have it, and makes the speeds a little less than the pace times the step.
- **The pelvis stays level and at one height.** A living bird's does not. The weight is taken to stay at one height too, and does to within 3 mm, or 5 mm with the longer steps.

## What this does not show

- **How a Tyrannosaurus walked.** Nobody has recorded one. This shows what its leg model can reach and what balance asks for.
- **That the rule holds for birds.** It is one bird and one stride, and the rule was picked after the bird's sway was known. How its weight went ahead, moment by moment, had not been held to any rule before. [Bones V31](../v31/README.md) asks the leg: walking, a bird's knee comes out a little nearer by this rule than at an even pace, and by the older one farther off than by chance.
- **That muscles could do it.** No joint was asked for its force.
- **That all of the body is reckoned with.** The ground's press was worked out from each part's own motion, as a point at its own mass centre. The trunk and the tail are carried stiffly with the pelvis. The lifted leg moves the press by up to 4 cm from where the rule has it, and by 10 cm with the longer steps.
- **How the skin sits on it.** The adult's skin was hung on the walk in use, and not on this one. [Bones V25](../v25/README.md) hangs it on this one.
- **Where the weight and the press were.** The foot presses 72% of the way along its toes here, by the points at which the leg's file has them touch the ground. [Bones V30](../v30/README.md) asks what another press and other weights would change.

## How it was checked

- **What was expected** was written down before anything was measured. The bird, the sway, the reach and the press came out as expected. The rule alone was expected to give 10% to 25% of the way on one foot, and gives 32%.
- **The sum over the body's parts** was held to the forces in the bird's file. It puts the press 3 mm from where they have it at the median ahead and 0.6 mm to the side, and 21 mm at the most.
- **Two faults were found and mended on the way.** The longest step first came out as 1.35 m for every rule, because the search began with the pelvis in the wrong place. And the weight first followed the small swivel of the foot under it, 2 mm, which asked for the ground to press outside the feet in 10 frames at the likeliest pace. A test found the second.
- **The scene** is saved, opened again and held against the arrays in every frame.
- **The sums** have 41 tests, on paths known another way, on a made-up bird and on a made-up pair of legs. Ten more hold this page, the README and the roadmap to the saved table.
- **142 planned breaks** were made in copies, 118 in the sums and the saved table and 24 in the picture tool. An unbroken copy was tried first and passed. 17 went unnoticed at first, and all are noticed now.
- **The study was run twice** and gave the same table. The tables of the four studies whose code it shares were found again as they were saved.

## Files and commands

```bash
just bones-fall "Hutchinson Trex SIMM 2005-2013.zip" pcbi.1008843.s006.zip
just bones-fall "Hutchinson Trex SIMM 2005-2013.zip" pcbi.1008843.s006.zip --verify
just bones-fall-view --publish docs/bones/v24 --film
just bones-fall-view --walk strides --publish docs/bones/v24 --film
```

The first takes about three minutes and needs what Bones V1 and V21 write under `build/`. The sums are in `tools/bones/fall.py`. Two films were drawn, each with the walk in use above a new one, first in step and then at their own paces. They are not in the repository.

The bird, its bones, its motion and the forces are the S1 Model File of Bishop, Michel, Falisse, Cuff, Allen, De Groote and Hutchinson (2021), PLOS Computational Biology, [doi:10.1371/journal.pcbi.1008843](https://doi.org/10.1371/journal.pcbi.1008843), under CC BY 4.0. The Tyrannosaurus's leg is the model of Hutchinson, Delp, Anderson and Blemker (2017), [doi:10.6084/m9.figshare.4982492.v1](https://doi.org/10.6084/m9.figshare.4982492.v1). Its DOI record gives CC BY 4.0 and its figshare record states no licence. [All credits](../../../CREDITS.md).

Two papers were read for this, and nothing of theirs is copied but numbers. Kajita, Kanehiro, Kaneko, Fujiwara, Harada, Yokoi and Hirukawa (2003), Biped walking pattern generation by using preview control of zero-moment point, [doi:10.1109/robot.2003.1241826](https://doi.org/10.1109/robot.2003.1241826), gives the equations, and credits solving them for a whole walk at once to Kagami and others, whose paper was not read. Van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441), gives the paces and the longer step.
