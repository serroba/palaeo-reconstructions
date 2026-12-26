# Refit V4 · The refitted adult's neck, tail and hips fitted one by one

25 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [Measured by direction: this skin against its bone hulls, beside an alligator's](../../../../docs/body-volume/direction-v1/README.md) · [Fifth refit: thighs seated on the hips](../refit-v5/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [third refit](../refit-v3/README.md) brought the whole skin to the volume estimated from its bones with one shape key for the spine. It left a ledge at each hip and a hump with creases at the root of the tail, and its limits said it could not tell where along the body the volume lay. Where does it lie, and does fitting the neck, the tail and the hips each to its own published volume mend the hips?

**Result** — Partly. The volume was in the wrong places. Putting it right mends the root of the tail, the neck and the trunk. The thighs still stand off the trunk.

1. **The third refit's volume was in the wrong places.** Cut across where one published region's bones end and the next one's begin, its tail held 1.76 m³ against 1.26 m³ estimated, and its neck 0.51 m³ against 0.77 m³. The whole came to the right 9.05 m³ only because the neck and trunk gave up what the tail kept.
2. **The neck and the tail now each hold their own estimate, and the whole still holds 9.05 m³.** Three keys along the spine replace one. Every fitted volume is within a millionth of what it was fitted to.
3. **The hump at the root of the tail is gone, and so are most of the creases behind the thigh.** The back runs in one line from the neck to the tail.
4. **The trunk no longer lies on its bones.** Its skin goes 87% of the way to the envelope round the spine's bones, where the third refit's went 97%. The worst-covered hull of the trunk has 24% of its corners outside the skin, from 43%. The second refit had 21%.
5. **A thigh is counted with its hip.** Bates et al. 2009 count the muscle beside the pelvis as the top of the thigh. Counted that way a thigh of the second refit held 0.61 m³, 11% more than its estimate, where the measure between its two joints said it was exactly right. It now holds its estimate.
6. **The move is smoother.** It changes by more than 10 cm along 213 of the skin's 44,033 edges, from 397, and 26 of its triangles fold over, from 82.
7. **The bird factors' 8.66 m³ can be reached.** The third refit stopped at 8.96 m³ with its skin on the envelope.
8. **The feet meet the ground as they did** in all four clips, to within a thousandth of a millimetre.
9. **The thighs still stand off the trunk.** Their outer skin is 1.98 m apart, from 2.01 m. The published hulls of the two thigh bones are 1.55 m apart at their outermost, and the envelope of the spine's bones between them is 1.29 m wide. A thigh holds its estimate with its skin a tenth of the way in, and nothing here moves skin sideways.

This is a measured comparison and an editable file. It is not a corrected Tyrannosaurus.

![Standing, from the left: the third refit above and this one below](side.webp)

![The hips and the root of the tail](hips.webp)

![From above: the tail and the neck change, and the thighs still stand off the trunk](above.webp)

![The hips from behind and above](behind.webp)

![The neck, the chest and the arms](chest.webp)

![The same shape keys set for two published sets of factors: 10.1 m³ above, 9.0 m³ below](range.webp)

![From the left with the skin ghosted and the published hulls inside](side-bones.webp)

[Walking, frame 18](walk.webp) · [The feet and the floor](feet.webp) · [From the front](front.webp) · [From the front and left](quarter.webp) · [From above with the bones](above-bones.webp) · [From the front with the bones](front-bones.webp)

Each picture but the sixth shows two animals in metres at the same camera and the same frame, playing the same clip: the third refit's above and this one below. The sixth shows the new animal twice. `--film` also writes a 24 second film of the walk, the feet on the floor and a turn with and without the bones, under `build/`. It is not in this repository.

## Where the volume lies along the body

The closed skin is cut straight across the body at three places: half way between the hindmost point of one published region's hulls and the foremost point of the next one's. That is 3.38 m and 2.40 m ahead of the rig's origin and 0.69 m behind it. Each stretch is set beside the volume estimated from the bones that lie in it.

| Stretch | Estimated from its bones, m³ | Second refit, m³ | Third refit, m³ | This refit, m³ | Every key at one, m³ |
| --- | --- | --- | --- | --- | --- |
| Head | 0.523 | 0.662 | 0.659 | 0.661 | 0.658 |
| Neck | 0.773 | 0.903 | 0.515 | 0.773 | 0.503 |
| Trunk, with the legs and arms | 6.494 | 9.473 | 6.112 | 6.356 | 4.887 |
| Tail | 1.257 | 2.117 | 1.761 | 1.257 | 0.958 |
| Whole | 9.047 | 13.154 | 9.047 | 9.047 | 7.007 |

The trunk's estimate here is the trunk's own 4.969 m³ with both legs' 1.512 m³ and both arms' 0.012 m³.

The third refit left the tail alone, so the tail kept 40% more than its estimate. Its one key then took the same share from the neck as from the trunk, and the neck ended a third under. In this refit the head is still not fitted and holds 0.14 m³ more than its estimate. The trunk's stretch holds that much less than its own, which is 2%.

**A foot under the tail** — At rest the rig's right foot is set back. It stands behind the last cut, under the root of the tail, and a straight cut counts it as tail: 0.15 m³ in the second refit's skin and 0.10 m³ in the other two. The tail's stretch is therefore measured on the skin without the legs' skin, and the trunk's stretch is everything the other three do not hold. The run checks that the cut closes off what it leaves out. The first build of this study did not do this. It fitted the tail and that foot together to the tail's estimate. A test that the legs hang in the trunk's stretch found it.

## The technique and where it comes from

The moves are made as the third refit makes them, with tools Blender already has. What is new is taken from how published body models are measured.

| What | Source | How it is used here |
| --- | --- | --- |
| Moving skin towards a solid, kept as an editable amount | Blender's [Shrinkwrap modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html) and [shape keys](https://docs.blender.org/manual/en/latest/animation/shape_keys/introduction.html), as the [third refit](../refit-v3/README.md#the-technique-and-where-it-comes-from) sets them | Thirteen keys on the second refit's skin |
| One closed surface from several solids | Blender's [Remesh modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/remesh.html) in voxel mode | The bones of the hips: the third refit's envelope and both thigh bones' hulls |
| A volume for each region of the body | Macaulay et al. 2023 and Dempsey et al. 2025, as the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) reads them | What the neck's, the tail's and each limb segment's keys are fitted to |
| Measuring a body in segments cut across it | [Bates et al. 2009](https://doi.org/10.1371/journal.pone.0004532) and [Hutchinson et al. 2011](https://doi.org/10.1371/journal.pone.0026037) divide one skin into head, neck, trunk, tail and limb segments and report each | The three cuts, and a key for each stretch |
| Where a thigh ends | Bates et al. 2009 keep the trunk close to the skeleton over the hips and write that their thigh segments are "expanded proximally (at the expense of the sacral segment)", to hold the tail and pelvic muscle that inserts on the hind limb | A thigh is counted down to the bones of the hips and not only between its two joints |
| One region giving way to the next | A weight that eases from one to nothing along the body, as a gradient painted on a vertex group does | The hand-over between the neck's, the trunk's and the tail's keys |

**Volume is published. Shape is not.** As in the third refit, the direction each point moves is this study's choice and only the amount is fitted. [Hutchinson et al. 2011](https://doi.org/10.1371/journal.pone.0026037) found that two teams modelling the same adult skeletons differed most in the tail and the thigh, which are the two regions this study fits.

**Tried first and put aside** — These runs are not saved here.

| Tried | What happened |
| --- | --- |
| On the third refit's one key: letting the trunk's skin near a thigh go with the thigh, over 0.3, 0.5 and 0.8 m | The thighs came in by 13, 17 and 22 cm. The sharp steps stayed, 412 to 422 against 397, and so did the creases behind the thigh |
| On the third refit's one key: easing the spine's move beside skin left alone, over 0.5 and 0.3 m | The key reached one with the body still at 9.21 and 9.10 m³, and a smooth hump stayed at the root of the tail |
| Three keys shared out by bone: the neck's bones, the tail's, and the pelvis, back and shoulder blades | The pelvis bone holds skin more than a metre into the tail's stretch and the neck's bones hold skin over the shoulders, so a key and its measure did not cover the same skin. The trunk's key went 97% of the way again and a step stood over the shoulders, where skin taken a quarter of the way met skin taken nearly all of it. 285 edges changed by more than 10 cm and 42 triangles folded |
| A hand-over of 1.2 m between the keys in place of 0.6 m | The same to within three sharp steps and one folded triangle. The shorter one was kept as nearer the published stretches |
| Wrapping a thigh towards its own bone's hull while counting it down to that bone | It counts as thigh the part of the pelvis inside the envelope, which the trunk's estimate already covers. It had fewer sharp steps than the same build without it, 158 against 230, and was put aside for the double count |

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal it starts from | The study the [third refit](../refit-v3/README.md#reproduce) builds under `build/`, with its hulls and its envelope, and its [`refit.json`](../refit-v3/refit.json), SHA-256 `df6af667…7d7e83` | As the third refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved over. Its last animal is copied and the copy is changed |
| Volumes | `estimated_m3` and `segments_wanted_m3` in the [second refit's numbers](../refit-v2/refit.json), SHA-256 `402c2460…23b96d`, which are the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) | As the second refit | Read as numbers, for the mixed, bird and crocodilian factors |
| How segments are counted | Bates et al. 2009 and Hutchinson et al. 2011, both in *PLoS ONE* | Open access, CC BY | Read as text. No model, figure or table of theirs is used |

No hull file is copied into this repository, and neither are the moves or the surfaces worked out from them. The pictures show the hulls as drawn solids.

## What was done

Two animals stand in the pictures: the third refit's, unchanged with its own eleven keys, and a copy of it two stands along. The copy's keys are taken off, which leaves the second refit's skin, and thirteen new ones are made on it. Its rig, its clips and its skin weights are the second refit's.

**Along the spine** — The skin that the bones of the pelvis, back, shoulder blades, neck and tail hold is shared among three keys by where it lies along the body at rest: the neck's stretch and all ahead of it, the trunk's stretch, the tail's stretch. One key gives way to the next over 0.6 m centred on the cut between them, easing in and out, so the amount changes nowhere suddenly. All three move skin towards the third refit's envelope round the spine's bones. The neck's value is set where the neck's stretch holds the neck's estimate, the tail's where the tail's stretch holds the tail's, and the trunk's where the whole skin holds the whole body's.

**Thighs** — The envelope and both thigh bones' hulls are joined into one closed surface by Remesh at cells 4 cm across. It holds 6.46 m³ where the envelope holds 6.34 m³, so 0.061 m³ of each thigh bone's hull stands out of the envelope. A thigh's keys move the skin its thigh bone and two helper bones hold towards that surface. One thigh is then what its keys hold over those bones, which is half of what the whole skin loses when both thighs' keys go to one, with the 0.061 m³ of its own bone. Both sides take the one value at which that is the thigh's estimate.

**Other limb segments** — As the third refit: towards the published hull of their own bones, fitted between their two joints.

| Segment | Estimated from its bones, m³ | Second refit, m³ | This refit, m³ | With the skin on its bones, m³ | Amount |
| --- | --- | --- | --- | --- | --- |
| Thigh, with its hip | 0.547 | 0.606 | 0.547 | 0.061 | 0.10 |
| Shank | 0.146 | 0.290 | 0.146 | 0.090 | 0.65 |
| Metatarsus | 0.0371 | 0.0669 | 0.0371 | 0.0321 | 0.81 |
| Upper arm | 0.0035 | 0.0163 | 0.0035 | 0.0017 | 0.80 |
| Forearm | 0.0016 | 0.0024 | 0.0016 | 0.0006 | 0.39 |

Volumes are for one side. Measured between its two joints as before, a thigh holds 0.542 m³, from 0.547 m³.

**For each set of factors** — Every value is fitted again for each published set. The study is left at the mixed set.

| Factors | Whole body, m³ | Neck | Tail | Trunk | Thigh | Skin then holds, m³ |
| --- | --- | --- | --- | --- | --- | --- |
| Crocodilian | 10.13 | 0, and holds 0.88 of 1.47 m³ | 0.80 | 0.59 | 0.10 | 10.13 |
| Mixed, fitted here | 9.05 | 0.25 | 0.70 | 0.87 | 0.10 | 9.05 |
| Bird | 8.66 | 0.53 | 0.87 | 0.80 | 0.31 | 8.66 |

The crocodilian factors ask for a neck of 1.47 m³ and a metatarsus of 0.116 m³. The second refit's skin holds 0.88 and 0.066 m³ there. Skin is never pushed outward, so both keys stay at nothing and the whole is reached without them.

**What is left alone** — The head, the hands and the feet are in no key and do not move. Neither do the 148 points the animal stands on in some frame of some clip, as in the third refit.

**Fitting** — Each value is found by halving with the others as they stand, the thigh first and the trunk last, and the round is repeated until none changes by more than a hundred-thousandth. It took five rounds.

**What moved** — 10,208 of the skin's 28,633 points went more than 1 cm and the farthest went 0.54 m. Along an edge of the skin, with points in the same place counted as one, the move changes by 20 cm at most, from 24 cm in the third refit's, and by more than 5 cm along 2,072 edges, from 2,654.

## The bones inside the skin

For each region the table gives the hull with the largest share of its corners outside the skin, by the second refit's [test](../refit-v2/README.md#the-bones-inside-the-skin).

| Region | Second refit: corners outside | farthest, m | Third refit: corners outside | farthest, m | This refit: corners outside | farthest, m |
| --- | --- | --- | --- | --- | --- | --- |
| Trunk | 21% | 0.13 | 43% | 0.13 | 24% | 0.13 |
| Forearm | 28% | 0.02 | 49% | 0.02 | 48% | 0.02 |
| Shank | 6% | 0.01 | 18% | 0.02 | 18% | 0.02 |
| Upper arm | 7% | 0.00 | 16% | 0.01 | 16% | 0.01 |
| Neck | 2% | 0.01 | 14% | 0.01 | 2% | 0.01 |
| Metatarsus | 6% | 0.03 | 14% | 0.03 | 14% | 0.03 |
| Feet | 85% | 0.16 | 86% | 0.16 | 86% | 0.16 |
| Thigh | 0% | 0.00 | 0% | 0.00 | 0% | 0.00 |
| Head | 57% | 0.22 | 57% | 0.22 | 57% | 0.22 |
| Tail | 46% | 0.07 | 46% | 0.07 | 47% | 0.05 |
| Hands | 100% | 0.07 | 100% | 0.08 | 100% | 0.08 |

The trunk and the neck are covered about as well as in the second refit, at two thirds of its volume. The tail's worst hull was already half outside the artist's skin and stays so. The limbs are as the third refit left them.

## Limits

- **The thighs still stand off the trunk.** This is the ledge the study set out to mend, and it brings their outer skin in by 3 cm. About 22 cm of flesh is left outside each thigh bone's hull, and the trunk between the thighs has gone in much farther than they have. The thigh's keys can only bring skin towards the bones under it, and with its hip counted a thigh needs only a tenth of that move to hold its estimate. What the published models do differently is not volume but extent: their thigh segment reaches up over the pelvis and back along the tail, and the artist's thigh skin does not. Seating the thigh needs skin moved sideways or a wider thigh region, and neither was built.
- **Straight cuts are crude.** A plane across the body is not where a neck ends. The neck slopes and the shoulder blades lie over it. 143 of the 1,041 points of the arms' skin lie ahead of the neck's last cut and are counted as neck. Both arms' estimates come to 0.012 m³, under 2% of the neck's.
- **The head is not fitted and cannot be by this method.** It holds 0.66 m³ against 0.52 m³ estimated, while 57% of the corners of the skull's hull already stand out of it. The trunk gives up the difference.
- **The feet and hands are not fitted.** What they hold was not measured apart from the stretches they stand in.
- **Where a thigh ends is one reading of one paper.** Bates et al. describe the expansion in words and by figure. Here a thigh is the skin the artist gave the thigh's bones, counted down to the envelope. Another boundary gives another number.
- **The hand-over is a judgement.** 0.6 m was chosen and 1.2 m gave nearly the same. No published rule sets it.
- **The check that the foot is closed off has a blind side.** It compares the volume measured across two directions. An opening that faced straight along the body would not show.
- **The envelope is a judgement, nearest is not anatomical, and the keys are fitted at rest.** As the [third refit](../refit-v3/README.md#limits). No test was run for the skin passing through itself in a clip.
- **One skeleton, one set of factors, convex hulls.** As the second and third refits. The factors give a wide range, and the crocodilian set asks for a neck and a metatarsus larger than this skin's.
- **Not checked.** No specialist has seen this. The walk and the turn were looked at as a film and the other clips as numbers only, on a desktop. It has not been viewed on a phone. The copy has not been exported to the web format, so the keys have not been tried as morph targets, and HistEclipse is unchanged.

## Reproduce

Build the [third refit](../refit-v3/README.md#reproduce) first. Then:

```bash
just rex-parts --film
```

```bash
just rex-parts --verify --no-views
```

```bash
just rex-parts-check
```

The first opens `build/tyrannosaurus-rex/refit-v3/adult-wrap.blend`, adds the fifth animal, saves `build/tyrannosaurus-rex/refit-v4/adult-parts.blend`, reopens it, and writes the numbers and pictures here. `--film` needs ffmpeg. The second builds it again and compares every number with [`refit.json`](refit.json). Both need the hulls, which are not in this repository, so neither runs in CI.

The third needs only Blender. It joins two made-up boxes into one closed surface and checks its volume, cuts a made-up ball in half and in four, and checks that a copy with a key taken off is the skin it started from while the original keeps its key. CI is set to run it and has not yet done so.

The run fails if a fitted volume misses what it was fitted to while its value was free, if Blender's mix of the keys is not the skin the arithmetic gives, if a point in no key has moved, if the skin holds more than it did, if the legs' skin behind the last cut is not closed off by that cut, or if the animal's lowest point or a planted foot is more than 1 mm from the third refit's in any frame of any clip.

The arithmetic added for this study is in [`refit_wrap_maths.py`](../../../../tools/refit_wrap_maths.py): what a closed skin holds on one side of a plane and between two, the hand-over between stretches, and how sharply a move changes along an edge. Its tests on made-up shapes and on the saved numbers are in [`test_parts_refit.py`](../../../../tests/test_parts_refit.py). [`rex_parts.py`](../../../../tools/rex_parts.py) is the Blender step. It builds on [`rex_wrap.py`](../../../../tools/rex_wrap.py), [`rex_body.py`](../../../../tools/rex_body.py) and [`rex_refit.py`](../../../../tools/rex_refit.py), names this model's bones, and would need a table of names for another rig.
