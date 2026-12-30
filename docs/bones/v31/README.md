# Bones V31 · Over the feet: a body that falls from foot to foot puts a walking bird's knee a little nearer than an even pace, and one that stands over each foot puts it worse than chance

31 December 2026 · The leg rule of the bird-line base model, tried on living birds · No new walk and nothing in use changed · Specialist review pending

[The table](over.json) · [Bones V29: told less](../v29/README.md) · [Bones V24: the walk in use](../v24/README.md) · [Bones V23: how a bird sways](../v23/README.md)

**Question** — Our Tyrannosaurus first walked with its weight over whichever foot was down, so that it could have stopped at any moment. Since Bones V24 it keeps going, as a weight does that falls from one foot to the next. That was chosen by how a bird's weight goes. What does the leg say? Bones V29 told the leg rule eight numbers about a living bird's walk and had its hips go at an even pace. If they go as a falling body's do, or as a standing one's, does the knee come out nearer to where it was?

**Result** — Falling, yes when the bird walks. Its knee is 0.15 of a thigh off while the foot is on the ground, where an even pace has it 0.16 off, and 0.16 while it is in the air, where an even pace has it 0.24. When the bird runs it makes no difference. Standing puts the knee 0.51 off in the walk and 0.81 in the run, twice as far as a pose picked by no rule.

**All that falling gains is gained to the side.** A walking bird's hips swing out over the foot that stands, and a falling body's do so at the same moments. Moved only to the side as they were recorded, the hips gave a knee 0.15 and 0.17 off in Bones V29, which is no nearer. Ahead and behind, a falling body strays from an even pace by a twentieth of a hip's height, and not when the bird did.

So a living bird sides with the walk in use and against the older one, and the bird-line base model can be told how its hips go by two more numbers, how long a stride takes and how high the weight is.

![A walking bird's leg and hips from its right side and from behind, twice, with a rule's over them. On the left, falling from foot to foot, the blue hips and leg lie nearly on the bone-coloured ones. On the right, standing over each foot, the orange hips are ahead of the recorded ones by more than half a thigh's length and the knee with them.](tinamou.webp)

![A chart of how far off the knee is, in four rows: a walking and a running bird, foot on the ground and in the air. A blue dot, falling, and a hollow dark one, an even pace, are nearest nought in every row and lie together in all but the walking bird's foot in the air, where the blue one is nearer. A pose by no rule is farther off, and an orange dot, standing, farthest.](nearest.webp)

## How far off the knee is

In lengths of the bird's own thigh. All but the last row are told the same eight numbers of that leg's walk.

| The hips go | Walking, foot down | Walking, in the air | Running, foot down | Running, in the air |
|---|---:|---:|---:|---:|
| At an even pace | 0.16 | 0.24 | 0.36 | 0.33 |
| As a falling body | 0.15 | 0.16 | 0.36 | 0.34 |
| As a falling body, only ahead | 0.16 | 0.24 | 0.36 | 0.33 |
| As a standing body | 0.51 | 0.49 | 0.81 | 0.81 |
| As a standing body, only ahead | 0.48 | 0.39 | 0.81 | 0.74 |
| Ahead as the bird's weight went | 0.15 | 0.23 | 0.37 | 0.32 |
| Ahead as the hips themselves went | 0.14 | 0.20 | 0.32 | 0.27 |
| At an even pace, and the leg by no rule | 0.25 | 0.41 | 0.42 | 0.48 |

Falling puts the walking knee nearer than an even pace at 17 of the 24 moments asked with the foot down and at 14 of 16 with it in the air. Standing does at 4 and at none.

## How far the hips go

From the least to the most while the foot is down, in hip heights.

| | Walking, ahead | Walking, to the side | Running, ahead | Running, to the side |
|---|---:|---:|---:|---:|
| A falling body | 0.05 | 0.07 | 0.04 | 0.01 |
| A standing body | 0.59 | 0.27 | 1.54 | 0.04 |
| The bird's hips | 0.12 | 0.14 | 0.20 | 0.14 |

- **To the side the falling body and the walking bird go together**, 0.80 and 0.90 by its two legs, where 1 is wholly and 0 not at all. Running they do not.
- **Ahead they do not go together**, −0.37 and 0.68 walking and −0.09 and 0.49 running. The two legs of one bird disagree. Much of what the hips do ahead is that one step is longer than the next, which an even walk has nothing of.
- **A runner cannot stand over its feet.** Between them there is a time with none down, and a body that waited over each would have to leap 1.6 hip heights. It is in the table to be complete.

## Our Tyrannosaurus

No leg can be asked here, since nothing was recorded. This is how far the same two bodies would carry its hips by its own eight numbers.

| | Steps a second | Ahead | To the side | The weight would fall, in one stride |
|---|---:|---:|---:|---:|
| Falling, slowest | 0.41 | 43 cm | 14 cm | 9.6 times |
| Falling, likeliest | 0.66 | 21 cm | 10 cm | 6.0 times |
| Falling, quickest | 0.84 | 14 cm | 7 cm | 4.7 times |
| Standing | any | 153 cm | 25 cm | |

The last column says how alike in this two animals of unlike size are. The walking tinamou's weight would fall 4.5 times in one of its strides, and the running one's 2.4. So the Tyrannosaurus at its likeliest pace goes slower for its size than the walking bird does, and is nearest to it at its quickest. The paces are by the swing of its tail, as Bones V23 has them.

## What this means for the two base models

- **For the bird line**, how long a stride takes and how high the weight is say how the hips go. `tools/bones/over.py` does it and knows of no animal. A track gives a stride's length but not its time, which has to be supposed.
- **For the crocodile line** it does not hold. An alligator stands on its front legs as well.
- **The walk in use** has gone so since Bones V24 and stays as it is.

## What this does not show

- **That a bird falls as this says.** The filmed walk was moved by its authors' simulation until its motion and its forces agreed, by typically 8 mm to the side. A falling body's whole sway here is 10 mm. So some of the likeness to the side may be the simulation's. It cannot be why standing fails, whose hips go 83 mm ahead of and behind an even pace, all told.
- **That it is so for every bird.** It is two tinamous, one stride of each, pieced together from several. What falling gains with the foot down is a hundredth of a thigh.
- **Which way of falling is best.** Each foot was taken to press at one spot all the time it is down, though a real one's press moves along the toes. The body was taken to stay at one height.
- **That the hips go as the weight does.** They were told to. In the birds they went otherwise by 3 mm in the walk and just under 6 mm in the run, ahead and to the side alike.

## What was expected

Written after a first look at Bones V29's numbers and before any leg was posed this way.

| Expected | Found |
|---|---|
| Ahead, the hips stray as the falling body does, more than halfway alike in both birds | **No**: one leg in four |
| Falling puts the knee 0.15 to 0.17 off walking and 0.33 to 0.36 running, nearer than an even pace in both | Walking yes, 0.15. Running 0.36, **no** nearer |
| It is not as near as with the hips' own way | Yes: 0.14 and 0.32 with that |
| Standing is worse than an even pace in both | Yes, and worse than chance |
| The falling body goes at least half as far ahead as the hips, and not over twice as far | **No**: 0.05 where they went 0.12, and 0.04 where they went 0.20 |

A falling body that came no nearer than an even pace when the bird walks would have counted against the walk in use.

## How it was checked

- **At an even pace, and with the hips' own way ahead**, the knee is as far off as Bones V29 found it, to the last digit kept.
- **The falling body** was held against the law it is made by: at every moment what speeds it up is gravity, times how far it is from where its feet press, over its height.
- **The table** was found again after the last change to the code and came out the same.
- **The sums** have 20 tests on made-up walks and a made-up bird, and 9 more hold this page, the README and the roadmap to the saved table.
- **The checks themselves** were tried on 112 deliberate mistakes in copies of the code, the table and this page. At first 4 went unnoticed. The checks were made stronger and all 112 are noticed now.
- **The scene** was saved, opened again and held against the arrays at every one of 67 moments. Nine spoiled scenes and six spoiled charts were noticed.
- **The pictures and the film** were looked at.

## Files and commands

```bash
just bones-over pcbi.1008843.s006.zip
just bones-over pcbi.1008843.s006.zip --verify
just bones-over-view --publish docs/bones/v31 --film
```

The first takes under a minute on eight cores and needs the deposit and the walk Bones V24 writes under `build/`. The film shows the walking bird's stride both ways, about six times slower than it went, and is not in the repository.

The tinamous are of Bishop and others (2021), [doi:10.1371/journal.pcbi.1008843](https://doi.org/10.1371/journal.pcbi.1008843), CC BY 4.0. The paces are of van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441).
