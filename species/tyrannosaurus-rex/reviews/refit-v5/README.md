# Refit V5 · The refitted adult's thighs seated on its hips

25 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [Measured by direction: this skin against its bone hulls, beside an alligator's](../../../../docs/body-volume/direction-v1/README.md) · [Sixth refit: folds beside the limbs parted](../refit-v6/README.md) · [In motion: every frame of four clips](../refit-motion-v1/README.md) · [Fourth refit: neck, tail and hips one by one](../refit-v4/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [fourth refit](../refit-v4/README.md) put the body's volume in the right places along its length and left the thighs standing off the trunk. Its limits said that seating them needs a wider thigh region or skin moved sideways. Where exactly is the ledge, and does a wider thigh region mend it?

**Result** — Largely. The ledge is where two regions meet, and letting the skin beside a thigh move with the thigh removes most of it. How much skin that should be is this study's choice.

1. **The ledge lay along a seam.** In the artist's skin the thighs stood 6 cm proud of the trunk beside them on each side. In the fourth refit's they stood 24 cm proud. Skin held by the spine's bones had gone 87% of the way to those bones, and the skin held by a thigh's bones beside it only 10% of the way. Along 67 edges across that seam the move changed by more than 10 cm.
2. **The skin beside a thigh now goes with the thigh.** The spine's skin within 0.6 m of a thigh's own skin moves with that thigh's shape key, all of it where they touch and less and less with distance. That is 12% of what the spine's bones hold.
3. **The thighs stand 10 cm proud a side, from 24 cm.** Their outer skin is 1.87 m apart, from 1.98 m, and the trunk beside them is 1.67 m across, from 1.50 m. A thigh holds its estimate with its skin 37% of the way in, where it was 10%.
4. **No edge across a hip's seam steps by more than 10 cm.** Over the whole skin the move changes by more than 10 cm along 136 of 44,033 edges, from 213, and 22 triangles fold over, from 26.
5. **A wider region alone made a new crease, and evening the moves took it out.** As Shrinkwrap left the keys, 255 edges stepped by more than 10 cm, more than in the fourth refit. The moves near the hips are evened with the arithmetic of Blender's Smooth modifier.
6. **Everything else is as it was.** The neck, the tail and the whole body hold the same estimates. The shank, metatarsus, upper arm and forearm hold theirs. The feet meet the ground as the fourth refit's do in all four clips, to within a thousandth of a millimetre.
7. **It has a cost.** Measured between its two joints alone, a thigh now holds 0.43 m³ against 0.55 m³ estimated. The estimate is reached only by counting the skin beside the thigh as thigh, and no published rule says how much of it should be.
8. **The reach is a choice and the result depends on it.** Half the reach leaves the thighs 7 cm farther apart and twice the reach brings them 7 cm closer. In all three they stand 10 to 13 cm proud of the trunk.

This is a measured comparison and an editable file. It is not a corrected Tyrannosaurus.

![From above: the fourth refit above and this one below](above.webp)

![The hips from behind and above](behind.webp)

![The hips and the root of the tail](hips.webp)

![Standing, from the left](side.webp)

![From the front and left](quarter.webp)

![The same shape keys set for two published sets of factors: 10.1 m³ above, 9.0 m³ below](range.webp)

![From the left with the skin ghosted and the published hulls inside](side-bones.webp)

[Walking, frame 18](walk.webp) · [The feet and the floor](feet.webp) · [From the front](front.webp) · [The neck, the chest and the arms](chest.webp) · [From above with the bones](above-bones.webp) · [From the front with the bones](front-bones.webp)

Each picture but the sixth shows two animals in metres at the same camera and the same frame, playing the same clip: the fourth refit's above and this one below. The sixth shows the new animal twice. `--film` also writes a 24 second film of the walk, the feet on the floor and a turn with and without the bones, under `build/`. It is not in this repository.

## Where the ledge was

Three widths are measured side to side at rest, each on the second refit's skin, the fourth's and this one's. The thighs' width is across the skin that a thigh's bones hold most. The trunk's is across the skin that the spine's bones hold most, taken only as far along the body as the thighs reach.

| | Second refit, m | Fourth refit, m | This refit, m |
| --- | --- | --- | --- |
| Across the outer skin of the two thighs | 2.08 | 1.98 | 1.87 |
| Across the trunk beside them | 1.97 | 1.50 | 1.67 |
| Each thigh proud of the trunk by | 0.06 | 0.24 | 0.10 |

The published hulls of the two thigh bones are 1.55 m apart at their outermost, and the envelope of the spine's bones between them is 1.29 m wide. Neither changes.

The seam is counted on the skin's edges, with points in the same place taken as one. An edge is on a hip's seam where a thigh's hold changes by more than a tenth along it and the lower leg holds neither end by a twentieth. There are 859 such edges.

| How far the move changes along an edge | Fourth refit | This refit as Shrinkwrap left its keys | This refit |
| --- | --- | --- | --- |
| On the hips' seams: largest, m | 0.20 | 0.17 | 0.07 |
| On the hips' seams: over 5 cm | 273 | 53 | 13 |
| On the hips' seams: over 10 cm | 67 | 14 | 0 |
| Whole skin: largest, m | 0.20 | 0.22 | 0.17 |
| Whole skin: over 5 cm | 2,072 | 1,929 | 1,616 |
| Whole skin: over 10 cm | 213 | 255 | 136 |

The middle column is this refit's skin at the same key values with its keys as Shrinkwrap left them, before they were evened. That skin is not kept and does not hold the estimates.

Of the 136 that remain, most are on the long edges of the back, where one edge spans more than 15 cm of skin, and at or below the knee, where the thigh's key meets the shank's.

## The technique and where it comes from

Nothing here is a new method. The moves are Blender's, as in the two refits before. The two changes each follow something that already exists.

| What | Source | How it is used here |
| --- | --- | --- |
| Moving skin towards a solid, kept as an editable amount | Blender's [Shrinkwrap modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html) and [shape keys](https://docs.blender.org/manual/en/latest/animation/shape_keys/introduction.html), as the [fourth refit](../refit-v4/README.md#the-technique-and-where-it-comes-from) sets them | Thirteen keys on the second refit's skin, towards the same two solids |
| Where a thigh ends | [Bates et al. 2009](https://doi.org/10.1371/journal.pone.0004532) expand their thigh segments upward at the sacral segment's expense, to hold the tail and pelvic muscle that inserts on the hind limb. The fourth refit [quotes them](../refit-v4/README.md#the-technique-and-where-it-comes-from) | The spine's skin beside a thigh goes with the thigh's key |
| A weight that falls off with distance from other geometry | Blender's [Vertex Weight Proximity modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/modify/weight_proximity.html) with its Smooth falloff | How much of a point goes with a thigh, by its distance to the thigh's own skin. The tool's sum is checked against the modifier |
| Finding the nearest point of a surface | Blender's own [BVH tree](https://docs.blender.org/api/current/mathutils.bvhtree.html) | The distance from each point of the skin to a thigh's own skin |
| Evening a surface by its neighbours | Blender's [Smooth modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/smooth.html): each point taken part of the way to the mean of the points its edges join it to | Done to each key's move, not to the skin. The tool's sum is checked against the modifier |

**Why the move is evened and not the skin** — Smoothing the skin would rub out the artist's scales and folds. Evening only how far each point is moved leaves them as they were and takes out the jumps in the move. The sum is linear, so the evened move is the Smooth modifier run on the moved skin less the same run on the skin it started from. The self-test checks exactly that.

**Volume is published. Shape is not.** As in the two refits before, the direction each point moves is this study's choice and only the amount is fitted. [Coatham et al. 2021](https://doi.org/10.1098/rsos.210836) found the thigh the least predictable limb segment in mammals and noted how hard it is to fix where a thigh ends and the trunk begins. [Macaulay et al. 2023](https://doi.org/10.1038/s41467-023-37317-y), where the factors come from, say their skins were split into functional body segments. Where a thigh was cut from the trunk was not found in their text or in the first forty pages of their supplement, which is as far as it was searched here.

**Tried first and put aside** — These runs are not saved here. Steps are edges where the move changes by more than 10 cm.

| Tried | What happened |
| --- | --- |
| The wider region alone, over 0.3, 0.6 and 1.2 m, each fitted on its own | The thighs came in to 8, 10 and 13 cm proud. The steps rose to 236, 240 and 240, and the largest to 21, 25 and 34 cm. At 0.6 m, 113 of them lay within the thighs' own skin, in a new crease low on the thigh |
| Blender's Target Normal Project in place of Nearest Surface Point, for the thigh's wrap and then for every wrap | No real change: 239 and 231 steps, the largest still 25 cm. The crease comes from the solid's shape, where the nearest point jumps between a thigh bone's hull and the pelvis |
| Evening every key's move over the whole skin, 5 to 20 times | The shank's, metatarsus's and upper arm's keys reached one without holding their estimates, and at 20 the whole body missed its own |
| Evening every key's move near the thighs only | The shank's key rose from 0.64 to between 0.82 and 0.98: the knee was being evened into the thigh |
| Evening the thighs' and the spine's keys near the thighs 3, 7, 10, 20 and 40 times in place of 5 | 3 and 7 gave 125 and 141 steps against 136, which is much the same. 10, 20 and 40 gave 152, 182 and 243: the trunk's key climbs to 0.90, 0.94 and one, and at 40 the body is still too large |
| Evening with no wider region, 30 times | The thigh's key fell to nothing and the trunk's rose to 0.91. The thighs stood 16 cm proud and 2.02 m apart, wider than in the fourth refit. Evening lets the trunk out. It does not bring a thigh in |
| Fitting a thigh between its two joints alone, with the wider region | The thigh's key stopped at 0.02 and the trunk's reached one with the body at 9.41 m³ for 9.05 m³. The skin beside a thigh has to be counted with it if it is to move with it |

**How the result depends on the reach** — With the moves evened 5 times:

| Reach, m | Thigh's key | Trunk's key | Thighs apart, m | Proud a side, m | Steps over 10 cm | Thigh between its joints, m³ |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 0.24 | 0.89 | 1.93 | 0.10 | 165 | 0.476 |
| 0.6, kept | 0.37 | 0.87 | 1.87 | 0.10 | 136 | 0.429 |
| 1.2 | 0.55 | 0.81 | 1.80 | 0.13 | 58 | 0.372 |

A longer reach gives a smoother move and narrower hips. It also takes skin more than a metre up the back and along the tail with the thigh, and leaves the thigh itself a third under its estimate. 0.6 m is the length the fourth refit already uses to hand over between its keys along the spine.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal it starts from | The study the [fourth refit](../refit-v4/README.md#reproduce) builds under `build/`, with its hulls and its two solids, and its [`refit.json`](../refit-v4/refit.json), SHA-256 `7d9b99ba…ad47985` | As the fourth refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved over. Its last animal is copied and the copy is changed |
| Volumes | `estimated_m3` and `segments_wanted_m3` in the [second refit's numbers](../refit-v2/refit.json), SHA-256 `402c2460…23b96d`, which are the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) | As the second refit | Read as numbers, for the mixed, bird and crocodilian factors |
| How a thigh is counted | Bates et al. 2009 in *PLoS ONE*, Coatham et al. 2021 in *Royal Society Open Science* and Macaulay et al. 2023 in *Nature Communications* | Open access, CC BY | Read as text. No model, figure or table of theirs is used |

No hull file is copied into this repository, and neither are the moves or the surfaces worked out from them. The pictures show the hulls as drawn solids.

## What was done

Two animals stand in the pictures: the fourth refit's, unchanged with its own thirteen keys, and a copy of it two stands along. The copy's keys are taken off, which leaves the second refit's skin, and thirteen new ones are made on it. Its rig, its clips and its skin weights are the second refit's. The envelope round the spine's bones and the solid of the hips are the fourth refit's own, copied with the animal. Their volumes are checked against that study's numbers.

**Beside a thigh** — A thigh's own skin is the triangles its thigh bone and two helper bones hold most. For every point of the skin the distance to that skin is found for each side. Where the spine's bones hold a point, a share of that hold goes to the nearer thigh's key: all of it at no distance, half of it at 0.3 m, none of it at 0.6 m, easing in and out. 2,540 points give up some of the spine's hold this way, 12% of it in all. The rest stays with the three keys along the spine, shared among them by the fourth refit's rule.

**Thighs** — As the fourth refit, a thigh's keys move its skin towards the solid of the hips, and one thigh is what its keys hold over those bones, with the 0.061 m³ of its own bone that stands out of the envelope. Its keys now hold more skin. In the second refit's skin that count comes to 0.894 m³ where the fourth refit's narrower count came to 0.606 m³. Both sides take the one value at which it is the thigh's estimate of 0.547 m³.

**Evened** — When every key has been made, the moves of the two thighs' keys and of the three keys along the spine are each evened over the skin that lies within 0.6 m of a thigh and that some key holds: each point's move goes half way to the mean of its neighbours' moves, five times, with points in the same place taken as one. The evened moves are written back into the keys, so the keys in the file are the evened ones. 3,264 points are free to be evened. Points outside that skin keep the moves Shrinkwrap gave them, and the shank's, metatarsus's, upper arm's and forearm's keys are not evened at all.

**Other limb segments** — As the fourth refit: towards the published hull of their own bones, fitted between their two joints.

| Segment | Estimated from its bones, m³ | Second refit, m³ | This refit, m³ | With the skin on its bones, m³ | Amount | Fourth refit's amount |
| --- | --- | --- | --- | --- | --- | --- |
| Thigh, with its hip and the skin beside it | 0.547 | 0.894 | 0.547 | 0.061 | 0.37 | 0.10 |
| Shank | 0.146 | 0.290 | 0.146 | 0.087 | 0.64 | 0.65 |
| Metatarsus | 0.0371 | 0.0669 | 0.0371 | 0.0321 | 0.81 | 0.81 |
| Upper arm | 0.0035 | 0.0163 | 0.0035 | 0.0017 | 0.80 | 0.80 |
| Forearm | 0.0016 | 0.0024 | 0.0016 | 0.0006 | 0.39 | 0.39 |

Volumes are for one side. Measured between its two joints as the second refit measured it, a thigh holds 0.429 m³, from 0.542 m³ in the fourth refit and 0.547 m³ in the second.

**Along the body** — The three cuts are the fourth refit's, and each stretch holds what it held there to four figures: head 0.661 m³, neck 0.773 m³, trunk with the legs and arms 6.356 m³, tail 1.257 m³, whole 9.047 m³. The neck's key is at 0.25, the tail's at 0.71 and the trunk's at 0.87, each within a hundredth of the fourth refit's.

**For each set of factors** — Every value is fitted again for each published set. The study is left at the mixed set.

| Factors | Whole body, m³ | Neck | Tail | Trunk | Thigh | Skin then holds, m³ |
| --- | --- | --- | --- | --- | --- | --- |
| Crocodilian | 10.13 | 0, and holds 0.88 of 1.47 m³ | 0.80 | 0.52 | 0.38 | 10.13 |
| Mixed, fitted here | 9.05 | 0.25 | 0.71 | 0.87 | 0.37 | 9.05 |
| Bird | 8.66 | 0.53 | 0.87 | 0.79 | 0.52 | 8.66 |

As in the fourth refit, the crocodilian factors ask for a neck and a metatarsus larger than this skin's. Skin is never pushed outward, so both keys stay at nothing.

**What is left alone** — The head, the hands and the feet are in no key and do not move. Neither do the 148 points the animal stands on in some frame of some clip.

**Fitting** — As the fourth refit: each value is found by halving with the others as they stand, the thigh first and the trunk last, until none changes by more than a hundred-thousandth. It took five rounds. The keys are evened before any value is fitted, so the fitted volumes are those of the evened keys.

**What moved** — 10,381 of the skin's 28,633 points went more than 1 cm and the farthest went 0.54 m.

## The bones inside the skin

For each region the table gives the hull with the largest share of its corners outside the skin, by the second refit's [test](../refit-v2/README.md#the-bones-inside-the-skin).

| Region | Second refit: corners outside | farthest, m | Fourth refit: corners outside | farthest, m | This refit: corners outside | farthest, m |
| --- | --- | --- | --- | --- | --- | --- |
| Trunk | 21% | 0.13 | 24% | 0.13 | 24% | 0.13 |
| Forearm | 28% | 0.02 | 48% | 0.02 | 48% | 0.02 |
| Shank | 6% | 0.01 | 18% | 0.02 | 18% | 0.02 |
| Upper arm | 7% | 0.00 | 16% | 0.01 | 16% | 0.01 |
| Neck | 2% | 0.01 | 2% | 0.01 | 2% | 0.01 |
| Metatarsus | 6% | 0.03 | 14% | 0.03 | 14% | 0.03 |
| Feet | 85% | 0.16 | 86% | 0.16 | 86% | 0.16 |
| Thigh | 0% | 0.00 | 0% | 0.00 | 0% | 0.00 |
| Head | 57% | 0.22 | 57% | 0.22 | 57% | 0.22 |
| Tail | 46% | 0.07 | 47% | 0.05 | 47% | 0.05 |
| Hands | 100% | 0.07 | 100% | 0.08 | 100% | 0.08 |

The thigh's skin comes in more than three times as far as it did and still covers its bone's hull. No region's bones show more than in the fourth refit.

## Limits

- **How much skin goes with a thigh is this study's choice.** Bates et al. describe the expansion in words and by figure, and the factors' source does not say where its thigh segments were cut from the trunk. 0.6 m, the easing and the rule that a point goes with the nearer thigh are choices made here. The table above shows what half and twice the reach give.
- **The thigh's estimate is now met by a wider count.** Between its two joints the thigh holds 0.43 m³ against 0.55 m³ estimated, about a fifth under. If the published estimate is meant for the thigh between its joints, this thigh is too lean and the trunk beside it too full by the same amount. The run cannot tell which reading is right.
- **The thighs still stand 10 cm proud a side.** The artist's stood 6 cm. The published models this follows are not available here to say what theirs do.
- **Evening is a second choice.** Five passes at a half were picked by counting steps and by looking at pictures. Three to seven give much the same. More passes let the trunk out and take the thigh in, and past twenty the body misses its estimate.
- **Evening leaves 136 sharp steps.** Most lie on long edges of the back and at the knee, where nothing was evened. The knee was left alone because evening it took the shank's key away from its own estimate.
- **Nothing here is muscle.** The seated thigh is skin moved towards bone until a volume is met. No muscle is drawn, no attachment is used, and the outline over the hips is not anatomy.
- **Distance is measured at rest and through the air.** A point 0.5 m from a thigh's skin counts the same whether it is on the back, the belly or the root of the tail.
- **The head is not fitted, the feet and hands are not fitted, the cuts are straight, and the keys are fitted at rest.** As the [fourth refit](../refit-v4/README.md#limits). No test was run for the skin passing through itself in a clip.
- **One skeleton, one set of factors, convex hulls.** As the three refits before.
- **Not checked.** No specialist has seen this. The walk and the turn were looked at as a film and the other clips as numbers only, on a desktop. It has not been viewed on a phone. The copy has not been exported to the web format, so the keys have not been tried as morph targets, and HistEclipse is unchanged.

## Reproduce

Build the [fourth refit](../refit-v4/README.md#reproduce) first. Then:

```bash
just rex-seat --film
```

```bash
just rex-seat --verify --no-views
```

```bash
just rex-seat-check
```

The first opens `build/tyrannosaurus-rex/refit-v4/adult-parts.blend`, adds the sixth animal, saves `build/tyrannosaurus-rex/refit-v5/adult-seat.blend`, reopens it, and writes the numbers and pictures here. `--film` needs ffmpeg. The second builds it again and compares every number with [`refit.json`](refit.json). Both need the hulls, which are not in this repository, so neither runs in CI.

The third needs only Blender. On made-up solids it checks the distance Blender's tree gives against a box whose distances are known, the share by distance against the Vertex Weight Proximity modifier, an evened move against the Smooth modifier, and that a key whose points are written back is mixed by Blender as the arithmetic mixes it. CI is set to run it and has not yet done so.

The run fails as the fourth refit's does: if a fitted volume misses what it was fitted to while its value was free, if Blender's mix of the keys is not the skin the arithmetic gives, if a point in no key has moved, if the skin holds more than it did, if the legs' skin behind the last cut is not closed off by that cut, or if the animal's lowest point or a planted foot is more than 1 mm from the fourth refit's in any frame of any clip. It also fails if the copied solids do not hold what the fourth refit's numbers say.

The arithmetic added for this study is in [`refit_wrap_maths.py`](../../../../tools/refit_wrap_maths.py): the share that falls off with distance, the evening of a move, and the welding of points in one place that both it and the count of steps use. Its tests on made-up shapes and on the saved numbers are in [`test_seat_refit.py`](../../../../tests/test_seat_refit.py). [`rex_seat.py`](../../../../tools/rex_seat.py) is the Blender step. It builds on [`rex_parts.py`](../../../../tools/rex_parts.py), [`rex_wrap.py`](../../../../tools/rex_wrap.py), [`rex_body.py`](../../../../tools/rex_body.py) and [`rex_refit.py`](../../../../tools/rex_refit.py), names this model's bones, and would need a table of names for another rig.
