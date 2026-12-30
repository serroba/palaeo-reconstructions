# Bones V32 · Relatives: an alligator's leg is told as well by the other alligators' walks as by its own, and a bird's walk puts it worse than chance

31 December 2026 · Both base models' walks, tried on living animals · No new walk and nothing in use changed · Specialist review pending

[The table](kin.json) · [Bones V29: told less](../v29/README.md) · [Bones V19: the alligators](../v19/README.md) · [Bones V20: the bird](../v20/README.md)

**Question** — The project keeps two base models, one for the crocodile line and one for the line of dinosaurs and birds, and means to make other animals from them. A new animal brings its bones and no recorded walk. Bones V29 told the leg rule eight numbers about the very walk it was to pose. Can they come from the animal's relatives? And do they have to come from its own line?

**Result** — Yes to both, for the foot on the ground. Eight alligators were each told only how the other seven walk. The knee then comes out 0.34 of a thigh off, and 0.34 when an alligator is told its own walk. A pose picked by no rule is 0.48 off, and in all eight the relatives' was nearer than that. Told a walking bird's numbers instead, the knee is 0.90 off. A bird told the alligators' is 1.40 off, where its own walk puts it 0.16 off.

**The hip's height has to go by size.** Larger alligators stand taller for their legs: the hip is 0.35 to 0.38 of the leg's length up in the three smallest and 0.72 in the largest. The other numbers carry over as shares of the leg's length as they are. Without the animal's size the knee is 0.38 off.

![A chart of how far off the knee is, a row for each of eight alligators from 0.23 to 140 kilograms, one for the middle of them and one for a walking bird. A hollow dark dot, told its own walk, and a blue one, told its line's, lie close together and nearest nought in the alligators' rows. A grey one, by no rule, is farther off, and an orange one, told the other line's, farthest in all but the largest alligator's row.](nearest.webp)

![An alligator's hind leg and hips from its right side and from behind, twice, with a rule's over them. On the left, told the other alligators' walks, the blue hips are at the recorded height and somewhat ahead and to the inside. On the right, told a bird's walk, the orange hips stand far above the recorded ones on a much straighter leg.](alligator.webp)

![A chart of how high the hip is as a share of the leg, over the length of the leg. Three alligators with legs of 8 centimetres are near 0.37, three of 13 to 15 centimetres between 0.51 and 0.57, one of 20 at 0.53 and one of 46 at 0.72. Blue dots, where the others and its size put each, follow them within a tenth. A tinamou with a leg of 17 centimetres is at 0.82.](height.webp)

## How far off the knee is

In lengths of the animal's own thigh, with the foot on the ground. Every animal counts once, by its middle step.

| Alligator | Steps | Told its own walk | Told the others', by its size | Told the others', any size | Told a bird's | By no rule |
|---|---:|---:|---:|---:|---:|---:|
| 0.23 kg | 7 | 0.30 | 0.29 | 0.36 | 1.10 | 0.44 |
| 0.24 kg | 4 | 0.39 | 0.35 | 0.38 | 1.06 | 0.44 |
| 0.25 kg | 8 | 0.30 | 0.27 | 0.42 | 1.25 | 0.42 |
| 1.4 kg | 8 | 0.31 | 0.31 | 0.28 | 0.93 | 0.45 |
| 1.6 kg | 2 | 0.56 | 0.55 | 0.54 | 0.81 | 0.65 |
| 2.0 kg | 7 | 0.38 | 0.37 | 0.38 | 0.77 | 0.58 |
| 5.6 kg | 13 | 0.25 | 0.33 | 0.30 | 0.87 | 0.51 |
| 140 kg | 1 | 0.46 | 0.49 | 0.68 | 0.46 | 0.53 |
| **The middle one** | 50 | **0.34** | **0.34** | **0.38** | **0.90** | **0.48** |

- **Its size helps five of the eight.** It helps the largest and the three smallest, and does next to nothing for those between, whose hips are near the middle height anyway.
- **An animal's own walk told in full would be nearer.** Told where the body and the foot were at every moment, Bones V19 had the knee about 0.2 off. What the eight numbers leave out costs more than whose they are.

## Which of the bird's numbers does the harm

The others' numbers by its size, with one of them changed for the bird's.

| Changed for the bird's | Knee off | Moments at which the leg does not reach, of 400 |
|---|---:|---:|
| None | 0.34 | 18 |
| How high the hip is | does not reach | 183 |
| How far out the foot is set | 0.51 | 18 |
| How far ahead of the hip the foot is set | 0.49 | 52 |
| How long the stride is | 0.40 | 1 |
| How long the foot is down | 0.37 | 2 |

An alligator that stands as tall as a bird, and still sets its foot as far out and steps as far as an alligator, has too short a leg for it. In five of the eight it does not reach the ground at half the moments or more. So the numbers belong together. A line's walk is better taken whole than mended a number at a time.

## By what to measure

| | Among the eight, by the leg's length | By the hip's height |
|---|---:|---:|
| Stride, most over least | 1.29 | 2.03 |
| How far out the foot is set, most over least | 1.60 | 2.77 |
| Hip's height, most over least | 2.08 | |

Bones V29 told the numbers as shares of the hip's height, as is done with tracks. In this line that makes animals of unlike size look less alike than they are, since the hip's height is itself what changes. The leg's length can be had from bones alone.

The hip's height as a share of the leg goes up by 0.47 for a leg ten times as long, and by 0.53 without the largest animal. That larger alligators walk with the thigh closer in and the knee straighter is in Iijima and others (2021), for animals of 0.3 to 5.6 kg. Only its abstract was read.

## What this means for the two base models

- **A walk for a new animal** can be asked of `tools/bones/kin.py`: the animal's leg and its relatives' walks go in, and eight numbers come out. It knows of no animal. [Bones V33](../v33/README.md) holds such a guess to what the leg can reach.
- **The two lines need two bases.** That was supposed from their hips. Here each line's walk put on the other's leg is worse than no rule.
- **The bird line has one kind of bird in it**, so the same test cannot be made there yet. A second one, larger or smaller, would show whether its hip's height goes by size as well.

## What this does not show

- **That another species can be told so.** All eight are American alligators. A caiman or a crocodile was not tried.
- **Anything of large animals.** One of the eight weighs more than 5.6 kg, and it was recorded for one step. Its knee is 0.49 off, hardly nearer than by no rule, and told its own walk it does little better. A bird's walk tells it as well as its own does. An extinct animal of tonnes lies far outside.
- **The foot in the air.** One alligator's swing was recorded, so none could be told of it. In the step that is drawn the foot is lifted as it was. There the relatives' numbers put the knee 0.62 off in the air, and the bird's 0.42.
- **That the bones are each animal's own.** The authors fitted one alligator's bones to each animal by its size, so the eight legs are nearly one leg enlarged.
- **That 0.34 is good.** It is a third of a thigh. It is as good as the eight numbers get.

## What was expected

Written after the eight numbers of every animal had been looked at, and before any knee was found.

| Expected | Found |
|---|---|
| Told the others' numbers, any size, the knee is 0.35 to 0.45 off | Yes, 0.38 |
| By its size it is nearer by 0.02 or more | Yes, 0.34, in five of the eight |
| As shares of the hip's height the numbers do worse than as shares of the leg | **Not settled**: 0.39 by the middle animal, but 0.34 against 0.35 by the middle step |
| The bird's numbers do worse than any alligator's | Yes, 0.90, but not for the largest |
| Size makes the largest animal's knee nearer by 0.1 or more | Yes, 0.68 to 0.49 |

Relatives' numbers no better than no rule would have counted against having base models at all.

## How it was checked

- **Told its own walk**, every alligator is told what Bones V29 told it, and the middle step's knee and the bird's come out as they did there.
- **No animal is told anything of itself but its bones.** With its own walk changed for another, what it is told stays the same.
- **The table** was found again after the last change to the code and came out the same.
- **The sums** have 20 tests on made-up animals, and 10 more hold this page, the README and the roadmap to the saved table.
- **The checks themselves** were tried on 107 deliberate mistakes in copies of the code, the table and this page. At first 5 went unnoticed. The checks were made stronger and all 107 are noticed now.
- **The scene** was saved, opened again and held against the arrays at every one of 68 moments. Nine spoiled scenes and twelve spoiled charts were noticed.
- **The pictures and the film** were looked at.

## Files and commands

```bash
just bones-kin pcbi.1008843.s006.zip osim_analysis.zip
just bones-kin pcbi.1008843.s006.zip osim_analysis.zip --verify
just bones-kin-view --publish docs/bones/v32 --film
```

The first takes about two minutes on eight cores and needs the two deposits. The film shows one alligator's step both ways at half its pace, and is not in the repository.

The alligators are of Iijima, Blob and Hutchinson (2025), [Figshare 28485011](https://doi.org/10.6084/m9.figshare.28485011.v1). Its DOI record gives CC BY 4.0 and its figshare record states no licence. The tinamou is of Bishop and others (2021), [doi:10.1371/journal.pcbi.1008843](https://doi.org/10.1371/journal.pcbi.1008843), CC BY 4.0. How alligators change as they grow is in Iijima, Munteanu, Elsey and Blob (2021), [doi:10.1242/jeb.242990](https://doi.org/10.1242/jeb.242990). [All credits](../../../CREDITS.md).
