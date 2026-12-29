# Bones V7 · Bent by a published experiment as far as it can be run on this scan, each of the scanned tail's 41 joints turns, at the median, 14.8° to the right, 13.4° to the left, 23.1° down, 11.4° up and 5.0° and 7.4° in a roll before overlapping bone or the rims of its centra stop it; counted with the chevrons the bends down come to less than half, the experiment's limit on the zygapophyses is not applied so bends down and up are too large, and at 22 joints the scan's two vertebrae already pass through each other before anything is turned

28 December 2026 · One published scan of a hip and tail · Blender 5.2.3 LTS · No bone moved, nothing fitted, nothing published · Specialist review pending

[The table](range.json) · [Bones V6: the joints this bends](../v6/README.md) · [Bones V1: what the scan holds](../v1/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — [Bones V6](../v6/README.md) gave the scanned tail of one Tyrannosaurus 41 joints, and ended by saying that how far any of them could turn was not measured. How far does each joint turn before its bones stop it, by a method others have published and tested, and how much does the answer hang on how the scan lies?

**Result** — Each joint was bent by the experiment of Jones, Brocklehurst and Pierce (2021). The vertebra behind a joint is turned about the joint's centre half a degree at a time until it overlaps the vertebra in front by more than an allowance, or until the rims of the two centrum ends that face each other have closed or opened too far. Each joint was bent six ways, and eight times each way with the settings the experiment's authors vary. At the median a joint turns 14.8° to the right, 13.4° to the left, 23.1° down, 11.4° up, and 5.0° and 7.4° in a roll. Summed along the tail that is 591° to the right, 606° to the left, 1009° down and 530° up.

What stops a turn depends on the way. A bend up is stopped by overlapping bone in 275 of 328 runs. A bend down is stopped by the rims in 255 and by nothing before 45° in 36: between two vertebrae there is little bone under the centra. The chevrons are that bone. With each chevron counted with the vertebra behind its joint, a bend down stops sooner at 36 joints and the bends down sum to 484°, not 1009°.

Three things keep these figures from being how far a tail bent.

- **The limit on the zygapophyses is not applied.** The experiment has a third limit, on how far the facets of the zygapophyses may slide apart. It needs two marks placed by hand at every joint. Its authors found it the limit that most decides a bend down or up, and that without it those bends come out much too large. So they do here.
- **No bone is set straight first.** The experiment starts from a pose set by hand, with the centra parallel and the zygapophyses overlapping as far as they go. Here every bone is where the scan has it. At 22 of the 41 joints the two vertebrae already pass through each other before anything is turned, at 9 of them by more than the experiment lets an overlap grow in a turn. Where they overlap, a bend up stops at a median of 4.6°; where they do not, at 17.4°. The right and the left of one joint differ by 4.9° at the median, in an animal that was the same on both sides.
- **The experiment has not been tested on such an animal.** Its authors tested it against bending experiments on dead cats and tegus, a mammal and a lizard, and expect it to serve for others. They have since used it on the backs of fossil relatives of mammals (Jones, Angielczyk and Pierce 2024). Nothing tests it on a tail, or on bones of this size.

For scale, the 17 joints between the first 18 vertebrae here sum to 225° and 223° to the sides, 99° up and 291° down, or 189° down with the chevrons. A study of the first 18 tail vertebrae of a sauropod from its bones alone (Díez Díaz et al. 2025) gives 42° to 79° to a side, 82° to 108° up and 44° to 53° down, by where the centre of a joint is put. That is another animal stopped by another rule, and it tests nothing here. Set beside it, the bends up here are about as large, and those to the sides and down several times as large.

Bent three times from the start, the table came out the same in every row.

![Three charts of the tail's 41 joints, numbered from the hip. Each joint has a bar above the line and one below: to the right and to the left, up and down, and rolled to the right and to the left. A bar is the mean of eight runs with a line from the least to the greatest, and is red where overlapping bone stopped most runs, blue where the rims closed too far, amber where they opened too far and grey where nothing stopped the turn before 45°. Bars to the sides are mostly 10° to 20°. Bars up are short and red near the hip and longer behind joint 18; bars down are longer, mostly blue and amber, with a tick across each where the chevron stops it sooner. Rolls are short and red from joint 21 to joint 37, and long or grey at some joints near the hip and at the tip.](reach.webp)

![Vertebrae 2 and 3 drawn four times: both from the right side, both from above, vertebra 3 alone from in front and vertebra 2 alone from behind. A red patch marks what lies in both bones. It is in the neural arch above the centra, where the processes of one reach over the other. Below, a bar for each joint gives how much its two vertebrae overlap before anything is turned: the tallest 2.37% at joint 3, nine bars red for more than 0.5%, and none behind joint 33.](overlap.webp)

![The tail from the right side and from above. In each view the tail as the scan has it lies straight and pale, and two copies are bent with every joint turned as far as the table lets it. From the side one copy curls down and forward under the hip part and the other curls up into a spiral. From above the two copies curl to the right and to the left into loops that close on themselves.](bent.webp)

## The experiment

Jones, Brocklehurst and Pierce (2021) describe a way of finding how far a joint between two vertebrae turns from digital bones alone, and tested it against bending experiments on dead cats and tegus. Their paper was read in full, and so was the program they published with it, which is written for another modelling program. That program was read for what it measures. It was not run and no line of it is copied: what follows was written from the paper's description and those definitions.

**The turn.** The vertebra in front is held and the one behind is turned about the joint's centre, which does not move. A turn goes half a degree at a time, six ways: to the right and the left, down and up, and rolled each way. If nothing has stopped it at 45° it is stopped there. The centre is the joint of [Bones V6](../v6/README.md): midway between the middles of the two centrum ends that face each other.

**The first limit: the bones overlap.** At each step the solid that lies in both bones is made, and the area of its surface is taken as a share of the mean of the two vertebrae's surface areas. A turn stops when that share has grown by more than an allowance, 0.25% or 0.5%, from what it was before the turn. The paper gives the allowance as a share of surface. That it is counted from the overlap at rest is how the published program does it. Here Blender's Boolean modifier makes the solid. At the first joint the bone in front is the hip part, which is no vertebra, and the share is of the first vertebra's own area.

**The second limit: the rims.** Four marks are put on each of the two facing centrum ends: at its top, its bottom, its right and its left. In a bend the two marks on the inside of the bend close and the two on the outside open. A turn stops when the inside pair is nearer than a share of its distance at rest, or the outside pair farther, the share being 45% or 55% either way. In a roll all four pairs open and the mean of the four is held to the same share. The experiment's authors place the marks by hand. Here a mark is the corner of the end's patch that lies farthest up, down, right or left of the joint's centre by the joint's own axes.

**Eight runs.** As the authors do to see how much the settings matter, each turn is made eight times: with the gap between the two bones a tenth narrower and a tenth wider, the smaller and the larger allowance, and the tighter and the looser rims. The centre is kept midway as the gap changes.

**What is reported.** The reach of a run is the last angle, in half degrees from rest, at which nothing has gone too far. The published program reports the step at which a limit is first passed, half a degree further. The table gives the least, the mean and the greatest of a joint's eight runs, and what stopped each.

**Two more answers.** The table also gives how far the bones alone let a joint turn, with the rims not looked at, and how far the rims alone do. And it gives the experiment's answer with each chevron counted as part of the vertebra behind its joint: the overlaps of every pair of bones across the joint are summed.

What is this project's own and not the experiment's: the marks found from the ends and not placed by hand, the bones bent from where the scan has them, the chevrons, and reporting the last angle before a limit. What is left out: the third limit, and the neutral pose.

## The joints

Fourteen of the 41. The rest are in [the table](range.json). Each angle is the mean of the joint's eight runs. An angle of 45.0° means nothing stopped the turn.

| Joint | Between | Overlap at rest | To the right | To the left | Down | Down, with the chevron | Up | Rolled to the right | Rolled to the left |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | the hip part and vertebra 1 | none | 7.8° | 15.4° | 12.6° | 12.6° | 4.1° | 6.1° | 16.5° |
| 2 | vertebrae 1 and 2 | 0.75% | 13.6° | 12.8° | 22.9° | 10.5° | 2.6° | 8.3° | 24.6° |
| 3 | vertebrae 2 and 3 | 2.37% | 19.1° | 19.0° | 29.4° | 27.5° | 2.0° | 45.0° | 34.3° |
| 4 | vertebrae 3 and 4 | 1.14% | 7.8° | 17.2° | 29.1° | 10.1° | 8.5° | 45.0° | 2.6° |
| 5 | vertebrae 4 and 5 | 0.01% | 13.9° | 4.9° | 12.8° | 8.6° | 5.6° | 1.0° | 4.3° |
| 10 | vertebrae 9 and 10 | 0.13% | 6.4° | 14.6° | 23.1° | 16.0° | 9.5° | 3.4° | 2.0° |
| 12 | vertebrae 11 and 12 | 0.32% | 9.9° | 9.8° | 8.4° | 8.4° | 3.8° | 25.1° | 28.3° |
| 15 | vertebrae 14 and 15 | 0.93% | 12.0° | 16.7° | 15.3° | 8.6° | 1.8° | 26.8° | 34.4° |
| 20 | vertebrae 19 and 20 | none | 17.6° | 16.9° | 25.1° | 4.8° | 17.3° | 12.6° | 19.8° |
| 25 | vertebrae 24 and 25 | 0.68% | 11.8° | 9.1° | 22.0° | 2.0° | 10.6° | 1.1° | 2.0° |
| 30 | vertebrae 29 and 30 | none | 15.3° | 20.1° | 23.1° | 10.3° | 12.0° | 5.0° | 2.8° |
| 35 | vertebrae 34 and 35 | none | 18.6° | 8.0° | 33.4° | 23.5° | 18.6° | 2.6° | 11.5° |
| 40 | vertebrae 39 and 40 | none | 21.8° | 30.1° | 44.8° | 44.8° | 33.4° | 39.3° | 25.4° |
| 41 | vertebrae 40 and 41 | none | 34.3° | 40.0° | 45.0° | 45.0° | 45.0° | 45.0° | 45.0° |

## Along the tail

| Way | A joint at the median | Summed along the tail | Least and greatest of the eight runs, summed | With the chevrons | Bones alone | Rims alone |
| --- | --- | --- | --- | --- | --- | --- |
| To the right | 14.8° | 591° | 488.5° to 714.5° | 569° | 767° | 790° |
| To the left | 13.4° | 606° | 506.0° to 721.5° | 575° | 740° | 787° |
| Down | 23.1° | 1009° | 855.5° to 1159.0° | 484° | 1459° | 1039° |
| Up | 11.4° | 530° | 431.5° to 636.5° | 548° | 556° | 1060° |
| Rolled to the right | 5.0° | 492° | 367.5° to 595.5° | 480° | 518° | 1640° |
| Rolled to the left | 7.4° | 558° | 357.5° to 697.5° | 529° | 630° | 1597° |

The sums are of every joint turned as far as it goes alone. The third picture and the film show a tail so turned, and it is no way a tail was held: it passes through itself. [Bones V14](../v14/README.md), added on 29 December 2026, turns the joints together by one share of these limits and finds where the tip goes on the way, and at which share the tail first reaches its own hip.

What stopped the 328 runs each way, eight at each of 41 joints:

| Way | The bones overlap | The rims close too far | The rims open too far | Nothing before 45° |
| --- | --- | --- | --- | --- |
| To the right | 150 | 72 | 106 | 0 |
| To the left | 174 | 48 | 104 | 2 |
| Down | 37 | 91 | 164 | 36 |
| Up | 275 | 31 | 14 | 8 |
| Rolled to the right | 270 | 0 | 19 | 39 |
| Rolled to the left | 250 | 0 | 58 | 20 |

**To the sides.** Overlapping bone stops 150 and 174 of the runs and the rims all but 2 of the rest. The bones alone would let the joints go 767° and 740° in all and the rims alone 790° and 787°: neither limit is much the tighter.

**Up.** Bone stops it: 275 of 328 runs. The rims alone would let the joints go 1060° in all, and with the bones the sum is 530°.

**Down.** The rims stop it. The bones alone would let the joints go 1459° in all, and 56 of their 164 runs reach 45° with nothing in the way.

**Rolled.** Bone stops 270 and 250 of the runs. From joint 21 to joint 37 no roll is more than 11.8°, and half are 2.4° or less. At 3 joints a roll to the right reaches 45°. Two of them are joints 3 and 4, the two whose vertebrae overlap most at rest: see below.

## The chevrons

Each chevron hangs under a joint and is counted with the vertebra behind it, as [Bones V6](../v6/README.md) hangs it and as Díez Díaz et al. (2025) fix a haemal arch in one of their two models. The experiment's authors worked on backs, which have none.

With the chevrons a bend down stops sooner at 36 joints, and at the median joint after 8.6° and not 23.1°. Overlapping bone then stops 280 of the 328 runs down. To the sides the chevrons take 22° and 30° off the sums.

A bend up comes out larger with the chevrons at 13 joints, 548° in all against 530°. That is the rule and not the bones. An overlap is counted from what it is at rest, and at 9 joints a chevron already overlaps the vertebra in front of it, and at more when the gap is made a tenth narrower, which slides the chevron forward with its vertebra. As the joint bends up the chevron draws out of that vertebra, and what it gives back is set against what the neural arches take. Tried outside the tools at joint 20 with the gap narrowed, the chevron's overlap fell from 0.20% of the surface to nothing in the first 5° of a bend up.

## Overlap before anything is turned

At 22 of the 41 joints the two vertebrae pass through each other as the scan has them: at 15 by more than the smaller allowance and at 9 by more than the larger. The most is 2.37% of their surface, at joint 3. The second picture shows that joint: what lies in both bones is in the neural arch, above the centra. No joint behind joint 33 overlaps. The hip part and the first vertebra do not.

The bones lie as the scan's authors articulated them. The experiment counts an overlap from what it is at rest, so such a joint is bent like any other, and two things follow. A turn that drives the bones further into each other stops almost at once: where the vertebrae overlap at rest a bend up stops at a median of 4.6°, and where they do not at 17.4°. And a turn that draws them apart is not stopped by bone at all until they meet somewhere else. Joints 3 and 4 roll 45° to the right, and 34.3° and 2.6° to the left: tried outside the tools, their overlap never grows by the smaller allowance as they roll to the right, and is gone by 30°.

## How steady the answer is

| Way | Between the least and the greatest of a joint's eight runs, at the median | A joint at the median where the vertebrae do not overlap at rest | Where they do |
| --- | --- | --- | --- |
| To the right | 5.0° | 17.8° | 12.2° |
| To the left | 5.0° | 15.9° | 12.9° |
| Down | 6.5° | 30.5° | 17.7° |
| Up | 4.5° | 17.4° | 4.6° |
| Rolled to the right | 1.5° | 6.1° | 4.9° |
| Rolled to the left | 2.0° | 9.4° | 5.6° |

**The settings.** The eight runs of a joint lie 4.5° to 6.5° apart at the median for a bend, and 1.5° to 2.0° for a roll.

**The two sides.** An animal is the same on its right and its left, so the difference between a joint's two sides is how much the answer hangs on how the scan lies, on which bones are whose, and on the marks. To the sides it is 4.9° at the median and 11.9° at the most, at joint 39. In a roll it is 3.9° at the median and 42.4° at joint 4. The sums of the two sides are 14° apart: the differences mostly cancel along the tail. One joint's figure for one side is good to about five degrees, and the sums are steadier.

**The marks.** A rim is measured against how far apart its marks lie at rest. Where the two ends are far from parallel, two marks lie much nearer each other than the middles of their ends, and a small turn is a large share of the little between them. At joint 9 the nearest pair of marks is 0.25 of the gap apart.

**The overlap.** Blender has two ways of making the solid that lies in two bones. Tried once outside the tools, both gave the same overlap at rest at all 40 joints between closed bones. The hip part's surface has six open edges, and the quicker way, which wants closed surfaces, hands the whole hip part back for it: the first joint is measured the slower way.

**Run again.** The whole table was made three times from the start, the third time after the tools were rearranged, and every row came out the same.

## How it was checked

- **The arithmetic.** `tools/bones/bend.py` holds the turn, the marks, the rims, the rule that stops a run, which bones meet at a joint and what the rows come to along the tail, with no Blender in it. Its tests bend a made-up joint whose rims close and open by closed forms, see each of the six ways move the tip as it says, see a turn agree with the armature's own number, stop runs at each limit in turn, set out a made-up chain of a hip, two vertebrae and a chevron, and sum made-up rows by hand.
- **In Blender, on a made-up joint.** `just bones-tail-range-check` bends two blocks with a gap between them, and a third that hangs under one as a chevron does. The angles at which a corner meets the flat end, at which the rims have closed too far, and at which the hanging block stops a bend down are known by closed forms, and the check fails unless Blender gives them, through the same steps that make the table of the scan. It then measures three ways wrongly, taking what lies in either bone for what lies in both, leaving the joint's centre behind when the gap changes, and turning the other way from the arithmetic, and fails unless each is noticed.
- **On the scan.** The tool refuses bones and joints that are not the ones the joints' table holds, and `--verify` bends the tail again and fails unless the table is the saved one. With `--only 1,3,20` it bends those joints alone, in about a minute, and compares their rows.
- **By eye.** The three pictures and four frames of the film were looked at.
- **The saved table.** The tests read it and check that every row has its eight runs accounted for, that each reach is a number of half degrees within the cap, that a joint with every limit goes as far as the nearer of its two limits lets it, that the summary is what the arithmetic makes of the rows, and that every row and figure on this page is what the table holds.

## The technique and where it comes from

- Jones, Brocklehurst and Pierce (2021), [doi:10.1093/iob/obab026](https://doi.org/10.1093/iob/obab026), describe the experiment and test it. Read in full text. Their program, [AutoBend](https://github.com/katrinajones/AutoBend), is published under the GPL-3.0 and written for Autodesk Maya. It was read for its definitions, among them that an overlap is counted from the overlap at rest. It was not run, and none of it is in this repository.
- Jones, Angielczyk and Pierce (2024), [doi:10.1098/rspb.2024.0820](https://doi.org/10.1098/rspb.2024.0820), run the same experiment on the trunks of fossil synapsids. Read in full text for how it is run on fossils: the same three limits, the rims and the zygapophyses held to half and varied by a tenth, the turns to the right and the left of a joint averaged, and the whole side alone used where the other is damaged.
- Díez Díaz and others (2025), [doi:10.1098/rsos.250851](https://doi.org/10.1098/rsos.250851), study how far a sauropod's tail turns from its bones, turning each joint until bone meets bone. Read in full text for the figures given for scale above, and for how they treat the haemal arches.

## What was used

- The scan of van Bijlert, van Soest and Schulp (2021), [doi:10.6084/m9.figshare.14387081.v1](https://doi.org/10.6084/m9.figshare.14387081.v1): the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and the deposit's own page.
- [Bones V6](../v6/README.md) for the joints, their axes, the two ends of each centrum and which chevron hangs under which joint.
- [Bones V1](../v1/README.md) for the reader of joint files, which poses the bent tail in the third picture and the film.
- Blender 5.2.3 LTS and NumPy.

## What was done

- `tools/bones/bend.py` holds the experiment's arithmetic, and what the joints' rows come to along the tail.
- `tools/bones_tail_range.py` measures the overlaps in Blender, bends every joint and writes [the table](range.json).
- `tools/bones_tail_range_view.py` draws the three pictures and a film of the bent tail, which is under `build/` and not in the repository.

## Limits

- **The limit on the zygapophyses is not applied.** Bends down and up are too large by an amount this study cannot give.
- **No neutral pose.** The bones are bent from the scan's own articulation, whose ends are up to 16.3° from parallel and whose vertebrae overlap at 22 joints. Another articulation of the same bones would give other figures, most of all for one side of one joint.
- **Not tested on this animal.** The experiment's settings were chosen against cats and tegus. Whether a rim may close by half in a Tyrannosaurus's tail is not known.
- **The marks are found, not placed.** A mark is the corner of a patch that lies farthest one way. On an end that is hollow, or covered with holes, that corner may not be on the rim.
- **A joint is bent alone and about one centre.** Nothing slides, and nothing here says how far a tail bends when its joints turn together: the sums are sums.
- **Bone and rims only.** Nothing stands for ligament, muscle, tendon or skin, beyond what the rims' share stands for.
- **The first joint is the least sure.** The hip part is one surface with the whole pelvis, and its overlap is a share of the first vertebra's surface, not of two vertebrae's.
- **The last joints.** The last vertebrae have few triangles, the last 39 corners in all, and at joint 41 nothing stops most turns.
- **Two specimens in one mesh.** Which bones are from BHI 3033 is not marked, so a joint may lie between bones of two animals.
- **Not reviewed by a specialist.**
- **The limit on the zygapophyses has since been applied.** [Bones V8](../v8/README.md) finds the marks from the bones and bends each joint down and up again. Its figures are not how far a tail bent either: see its limits.

## Reproduce

The archive is not in the repository. With the bones and joints written by `just bones-tail rsos201441_si_008.zip --build build/bones/v6`, as [Bones V6](../v6/README.md) gives it:

```bash
just bones-tail-range
```

```bash
just bones-tail-range-view --publish docs/bones/v7 --film
```

The first takes about fifteen minutes. It takes `--verify`, which writes nothing and fails unless the table is the saved one, and with it `--only 1,3,20`, which bends those joints alone. With no archive:

```bash
just bones-tail-range-check
```

**Checks** — `just test` passes with nothing skipped, 2,011 tests, 68 of them new. 41 bend a made-up joint, set out a made-up chain and sum made-up rows. 27 read the saved table and assert its rows, its summary, and every row and figure that this page, its title, the readme, the roadmap and the credits state. `just bones-tail-range --verify` agrees with the saved table, and `just bones-tail-range-check` passes. To see what these checks would miss, the tools, the table and the pages were spoiled 162 ways, one at a time, and 153 were noticed. Six of the other nine led to new tests and a new step in the check, and are noticed now. Of the last three, one changes nothing, and two alter an area and a distance at rest that only the scan can vouch for, as `--verify` does. Then each of the 400 numbers above this paragraph was changed in turn: 396 were noticed, and the four that were not are the figures given as tried outside the tools. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes.

Hip and tail adapted from the scan deposited by van Bijlert, van Soest and Schulp (2021), CC BY 4.0. The bending follows the published description of Jones, Brocklehurst and Pierce (2021) and is not their program. No endorsement by the authors of any work or program named on this page is implied.
