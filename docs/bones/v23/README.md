# Bones V23 · A living bird does not keep its weight over its feet as this project's Tyrannosaurus does: it falls from foot to foot, and makes three quarters of its way ahead on one foot, where the Tyrannosaurus makes none

30 December 2026 · One stride of one small ground bird · The balance of the walk, not the pose of the leg · Specialist review pending

[The table](sway.json) · [Bones V20: the leg rule on the same bird](../v20/README.md) · [Bones V22: the walk in use](../v22/README.md) · [Bones V5: where the balance rule comes from](../v5/README.md)

The Tyrannosaurus's walk on this page is the one of [Bones V21](../v21/README.md), which it had until 30 December 2026. [Bones V26](../v26/README.md) moved it over to a body that keeps going.

**Question** — This project's Tyrannosaurus walks by two rules. One folds its legs, and Bones V19 and V20 held it to living animals. The other keeps its weight over the feet that are down in every frame, so that it would stay up if it stopped at any moment. That one is what makes the body go from side to side, and it had not been held to anything. Does a living bird walk so?

**Result** — No. While the bird stands on one foot its weight is never over the bones of that foot's toes. It goes 37% of the way from one foot's line to the other's, where the Tyrannosaurus goes all the way. And it does not stop: the bird makes 77% of its way ahead while on one foot, and the Tyrannosaurus none. A body that simply falls away from each foot would go 41% of the way at the bird's pace. The Tyrannosaurus is not changed here.

![Two walks, one above the other, each with a ball at the middle of the animal's weight and its path seen from above. The bird's path is a shallow wave between its footprints and never reaches them. The Tyrannosaurus's is a zigzag from the middle of one footprint to the middle of the next.](walk.webp)

![A curve that rises from nought to nearly a hundred per cent as a step takes longer. The walking bird lies just under it at 37%. A band along it marks where a Tyrannosaurus would be at the walking paces others have worked out, 44% to 82%. The Tyrannosaurus as filmed is at the top right, all the way.](pace.webp)

## What was done

Bishop and others (2021) give, for one elegant crested tinamou walking over plates that measure force, how every bone moved, what each part of the bird weighs, and the force under each foot. The first two say where the middle of its weight was at each moment. The third says when each foot was down and where it pressed. The motion and the forces in the file are those of the authors' simulation, which follows what was filmed and what the plates measured. In it each foot stands on one round pad under its toes, so where along them the bird pressed is not known from it, and is not used here.

One whole stride was taken, from one change of feet to the third: the moments at which the force passes from more on one foot to more on the other. The same code then read the Tyrannosaurus's walk.

| | Bird, walking | Tyrannosaurus, as filmed |
|---|---:|---:|
| Weight's height | 0.134 m | 2.51 m |
| Between the feet's lines | 48 mm | 338 mm |
| Weight goes from side to side | 18 mm | 344 mm |
| As a share of the way between the feet | 0.37 | 1.02 |
| A falling body at the same pace | 0.41 | 0.92 |
| Time spent on one foot | 81% | 52% |
| Way ahead made on one foot | 77% | 0% |
| On one foot, weight over the foot | never | always |
| One step takes | 0.26 s | 3.25 s |

The Tyrannosaurus goes a hair past each foot's line because the foot swivels by some millimetres under it.

On one foot the bird's weight is 3 to 38 mm outside the bones of its toes, and 12 mm at the middle moment. The flesh of the foot is not in the file, so the nearest of these moments may be on its edge. The rest are not.

## Why a pendulum

The falling body is a pendulum stood on its head: all the weight at one height, on a leg that only holds it up. It is the usual way to reckon with balance in walking, for people (Hof and others 2005) and for robots (Kajita and others 2001). It gives one number for how far the weight goes to each side, and that number depends only on how long a step takes and how high the weight is. Nothing in it can be adjusted to fit.

The slower the step, the farther the weight has to go. A step of 3.25 seconds is so slow that even a falling Tyrannosaurus would go 92% of the way. So at the pace of the film the sway from side to side is nearly right. What is not is that the body stands still over each foot and goes ahead only while both are down.

Nor is the pace a likely one. Van Bijlert and others (2021) work out from the swing of the tail that a Tyrannosaurus took about 0.66 steps a second, or between 0.41 and 0.84. This walk takes 0.31. At their paces a falling body as high as this one, with its feet where they are, would go:

| Steps a second | Share of the way | Side to side |
|---|---:|---:|
| 0.31, as filmed | 0.92 | 0.31 m |
| 0.41 | 0.82 | 0.28 m |
| 0.66 | 0.57 | 0.19 m |
| 0.84 | 0.44 | 0.15 m |

It now goes 0.34 m.

## How far the bird's number can be trusted

- **It hangs a little on which way is ahead.** The bird did not end the stride quite as it began. By the way the weight went it is 0.37, and by the way the feet went 0.41. With the feet's lines taken at the base of the toes it is 0.39. How little force counts as a foot being down makes no difference.
- **Its two steps differ.** They took 0.23 and 0.29 s, and a pendulum gives 0.34 and 0.47 for those.
- **The forces and the bones agree, but they were made to.** From the sideways forces alone the weight goes 18.2 mm, and from the bones 17.5 mm, along the same path. The authors' simulation moved the motion so that it would agree. This checks the reading and not the bird.
- **The bird was moved sideways by half as much as it sways.** By the article's Table 3 the simulation has the walking pelvis a typical 8 mm to the side of where it was filmed, and 5 mm ahead or behind. A steady shift would leave the 18 mm of sway as it is, and one that came and went would not. The article does not say which it was.

## What this does not show

- **That the pendulum foretells how birds walk.** It was picked after the bird's number had been seen, so the bird is no blind test of it. The running bird of the same file was meant to be one. It could not be: its feet fall in one line, so there is no way between them to take a share of. Its forces were worked out and not measured, too.
- **How a Tyrannosaurus walked.** The bird weighs half a kilogram and the Tyrannosaurus eight tonnes. A fall would cost a large animal more, so it may have walked with more care. No animal so heavy walks on two legs today.
- **That it sways too much for its size.** Against its own height the Tyrannosaurus goes from side to side as much as the bird does, 0.14 of it and 0.13. Its feet are much closer together, and that is this project's choice.
- **Any other bird.** This is one bird and one stride, pieced together by the authors from more than one step.
- **What the legs would make of it.** Whether the Tyrannosaurus's leg can reach the ground through a step in which the body keeps going was not asked here. [Bones V24](../v24/README.md) asks it.
- **Where the weight is.** One place is taken for the Tyrannosaurus's here. [Bones V30](../v30/README.md) walks it with others that have been worked out.

## How it was checked

- **One code for both.** The bird and the Tyrannosaurus are read into one form and asked by the same sums. The Tyrannosaurus's walk was made to keep its weight over its feet, and comes out as doing so in every frame.
- **The pendulum's sum** is held to a fall worked out in twenty thousand small steps.
- **The first idea of a stride was wrong.** It took a record that ends as it began, and neither of the bird's does. The tool refused both, and the stride was then cut at the changes of feet.
- **What was expected** was written down before the weight was worked out, when only how far the file moves the pelvis and when each foot is down had been seen: that the bird would not keep its weight over its feet, and that its share would be between 0.2 and 0.5.
- **The scene** is saved, opened again and held against the arrays in every frame: the bones, the footprints and when each is down, and the weight.
- **The sums** have 23 tests on walks whose numbers are known and on a made-up bird. Eight more hold this page, the README and the roadmap to the saved table.
- **123 planned breaks** were made in copies, 95 in the sums and the saved table and 28 in the picture tool. An unbroken copy was tried first and passed. Six went unnoticed at first, and all are noticed now.

## Files and commands

```bash
just bones-sway pcbi.1008843.s006.zip
just bones-sway pcbi.1008843.s006.zip --verify
just bones-sway-view --publish docs/bones/v23 --film
```

The first takes a few seconds and needs what Bones V21 writes under `build/`. A film of both walks was drawn and is not in the repository.

The bird, its bones, its motion and the forces are the S1 Model File of Bishop, Michel, Falisse, Cuff, Allen, De Groote and Hutchinson (2021), PLOS Computational Biology, [doi:10.1371/journal.pcbi.1008843](https://doi.org/10.1371/journal.pcbi.1008843), under CC BY 4.0. The Tyrannosaurus's leg is the model of Hutchinson, Delp, Anderson and Blemker (2017), [doi:10.6084/m9.figshare.4982492.v1](https://doi.org/10.6084/m9.figshare.4982492.v1). Its DOI record gives CC BY 4.0 and its figshare record states no licence. [All credits](../../../CREDITS.md).

Three works are leant on for numbers or method, and nothing of theirs is copied. Of van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441), the abstract was read. Hof, Gazendam and Sinke (2005), [doi:10.1016/j.jbiomech.2004.03.025](https://doi.org/10.1016/j.jbiomech.2004.03.025), and Kajita and others (2001), [doi:10.1109/iros.2001.973365](https://doi.org/10.1109/iros.2001.973365), are known here by their records only. The sum for the share is worked out in `tools/bones/sway.py` from the pendulum's own equation.
