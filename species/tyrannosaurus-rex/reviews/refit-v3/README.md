# Refit V3 · The refitted adult's skin brought towards its bones

25 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [Measured by direction: this skin against its bone hulls, beside an alligator's](../../../../docs/body-volume/direction-v1/README.md) · [Fourth refit: neck, tail and hips one by one](../refit-v4/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [second refit](../refit-v2/README.md) could only narrow a whole trunk or a whole limb segment by one factor. That left the copy holding 13.2 m³ against 8.7 to 10.1 m³ estimated from its bones, and its lower legs and arms at 1.5 to 4.7 times their estimates. Its limits named what was not tried: bringing the skin towards the bones, more where it stands farther off. Is there a standard tool for that, and does the copy then hold the published volumes with its feet still on the ground?

**Result** — Yes to both. The shape that comes out is very lean, and at the hips it is not yet right.

1. **The whole skin holds the estimate.** 9.05 m³, from 13.15 m³. That is the volume the mixed factors give for the same bones.
2. **Each fitted limb segment holds its estimate.** The shank, metatarsus, upper arm and forearm held 2.0, 1.8, 4.7 and 1.5 times theirs. Each now holds its own to within a millionth. The thigh already did and is hardly moved.
3. **The trunk and neck end up almost on their bones.** To come down to 9.05 m³ their skin goes 97% of the way to an envelope drawn round the bones of the spine. Skin held wholly by those bones is left at most 1.9 cm off it. For the crocodilian factors' 10.13 m³ it goes 64% of the way. The bird factors' 8.66 m³ cannot be reached: with the skin on the envelope the animal still holds 8.96 m³.
4. **The feet meet the ground as they did.** In all four clips the animal's lowest point and each planted foot are within a thousandth of a millimetre of the second refit's.
5. **The change is eleven dials, not a new mesh.** Each region's move is a shape key on the second refit's skin. At nothing the skin is the second refit's again. The spine's key alone takes the animal across the published range.
6. **It is not smooth where a moved region meets one left alone.** The thighs keep their volume while the trunk beside them goes in, so they stand off it as a ledge at each hip. Creases stand behind the thigh at the root of the tail. 82 of the skin's 29,356 triangles fold over, mostly wrinkles of the artist's neck pressed flat.

This is a measured comparison and an editable file. It is not a corrected Tyrannosaurus.

![Standing, from the left: the second refit above and this one below](side.webp)

![One shape key set for two published sets of factors: 10.1 m³ above, 9.0 m³ below](range.webp)

![From above: the trunk narrowed to its bones and the thighs left standing off it](above.webp)

![The hips and the root of the tail: the creases behind the thigh](hips.webp)

![The neck, the chest and the arms](chest.webp)

![From the left with the skin ghosted: the skin of the trunk now lies on the published hull](side-bones.webp)

[Walking, frame 18](walk.webp) · [The feet and the floor](feet.webp) · [From the front](front.webp) · [From the front and left](quarter.webp) · [From above with the bones](above-bones.webp) · [From the front with the bones](front-bones.webp)

Each picture but the second shows two animals in metres at the same camera and the same frame, playing the same clip. The second shows the new animal twice. `--film` also writes a 24 second film of the walk, the feet on the floor and a turn with and without the bones, under `build/`. It is not in this repository.

## The technique and where it comes from

The second refit stalled on a rule made up for it. This one was built after reading what is already established, in graphics and in published body models.

| What | Source | How it is used here |
| --- | --- | --- |
| Moving a mesh onto another surface | Blender's [Shrinkwrap modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html), set to Nearest Surface Point with the snap mode Inside and a vertex group | Each point of the skin goes to the nearest point of a solid round its bones. A point already inside the solid stays where it is, so skin is never pushed outward. The vertex group weights the move by the artist's own skinning |
| Keeping a deformation as an editable amount | Blender's [shape keys](https://docs.blender.org/manual/en/latest/animation/shape_keys/introduction.html), made with the modifier's Apply as Shape Key | A key's value is how far along its move the skin is taken. The keys sit under the rig, so every clip plays on the changed skin |
| One closed surface from several solids | Blender's [Remesh modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/remesh.html) in voxel mode, on convex hulls made with Blender's own convex hull tool | The envelope round the bones of the spine |
| How much volume a body has round its bones | Macaulay et al. 2023 and Dempsey et al. 2025, as the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) and the second refit read them | Where each key stops |
| How published body models get their shape | Bates et al. 2009 and Hutchinson et al. 2011, as read for the [editable body study](../../../../docs/body-volume/tyrannosaurus/envelope-v1/README.md#what-was-read-before-building) | Both set outlines round the skeleton by judgement and loft a skin through them. Neither gives a rule |

**Volume is published. Shape is not.** [Dempsey et al. 2025](https://doi.org/10.1111/brv.70026) say that the factors cannot predict shape within a body segment, and offer them as bounds for reconstructions made by hand. So the direction each point moves here, towards the nearest point of its bones, is this study's choice and is not taken from a paper. Only the amount is fitted to a published number.

**Tried first and put aside** — These runs are not saved here.

| Tried | What happened |
| --- | --- |
| Blender's Corrective Smooth, the technique published as delta mush ([Mancewicz et al. 2014](https://doi.org/10.1145/2633374.2633376)), over the wrapped skin | It smoothed the creases and gave the volume back: the body went from 9.05 m³ to between 10.5 and 11.1 m³ |
| Blender's own smoothing of the vertex groups, to fade each move at its edge | The skin came apart. The artist's skin is 2,155 separate pieces that only meet, and anything that works along the mesh treats each piece alone |
| Fading each move at its edge on a welded copy of the skin | The thigh lost up to 13% of its volume to the trunk's move and the creases stayed |
| Widening every hull of the spine to its estimated volume before joining them | The joins filled far too much: an envelope of 10.8 m³ and an animal of 11.8 m³ |
| Fading each move by distance from the skin left alone | The metatarsus and forearm could no longer reach their estimates, and a step stood at the root of the tail |
| The snap mode On Surface | Skin inside the envelope was pulled out to it: plates stood out through each thigh and the whole stopped at 9.18 m³ |

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animal it starts from | The study the [second refit](../refit-v2/README.md#reproduce) builds under `build/`, with its hulls, and its [`refit.json`](../refit-v2/refit.json), SHA-256 `402c2460…23b96d` | As the second refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved over. Its last animal is copied and the copy is changed |
| Bones | The published hulls as that study sets them on the rig | As above | 32 solids. Five limb hulls a side and the eight of the head, neck, trunk and tail are wrapped round |
| Volumes | `estimated_m3` and `segments_wanted_m3` in the second refit's numbers, which are the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) with the mixed factors | As the second refit | Read as numbers |

No hull file is copied into this repository, and neither are the moves worked out from them. The pictures show the hulls as drawn solids.

## What was done

Two animals stand in the pictures: the second refit's last one, unchanged, and a copy of it two stands along. Only the copy's skin is changed. Its rig, its clips and its skin weights are the second refit's.

**Limbs** — The thigh, shank, metatarsus, upper arm and forearm of each side are wrapped towards the published hull of their own bones. Both sides of a pair take one amount. It is the one at which the skin between the segment's two joints holds the volume estimated from those bones, measured as the second refit measures it.

| Segment | Estimated from its bones, m³ | Second refit, m³ | This refit, m³ | With the skin on the hull, m³ | Amount |
| --- | --- | --- | --- | --- | --- |
| Thigh | 0.547 | 0.547 | 0.547 | 0.094 | 0.05 |
| Shank | 0.146 | 0.290 | 0.146 | 0.090 | 0.65 |
| Metatarsus | 0.0371 | 0.0669 | 0.0371 | 0.0321 | 0.81 |
| Upper arm | 0.0035 | 0.0163 | 0.0035 | 0.0017 | 0.82 |
| Forearm | 0.0016 | 0.0024 | 0.0016 | 0.0006 | 0.39 |

Volumes are for one side. The thigh already held its estimate. Its small amount takes back what its neighbours' moves add to that measure where they share skin.

**Spine** — The skin held by the bones of the pelvis, back, shoulder blades and neck is wrapped towards one envelope. The envelope is the published hulls of the head, the two parts of the neck, the trunk and the four parts of the tail, put in order along the body. Each is joined to the next by the smallest convex solid that holds both, and Remesh makes the seven joins one closed surface from cells 4 cm across. It holds 6.34 m³, where the eight hulls hold 4.78 m³. The spine's amount is the one at which the whole closed skin holds the volume estimated for the whole body.

| Factors | Estimated whole body, m³ | Spine's amount | Skin then holds, m³ |
| --- | --- | --- | --- |
| Crocodilian | 10.13 | 0.64 | 10.13 |
| Mixed, fitted here | 9.05 | 0.97 | 9.05 |
| Bird | 8.66 | 1.00, on the envelope | 8.96 |

The limbs keep the amounts fitted for the mixed factors in all three rows.

**What is left alone** — The head, the tail, the hands and the feet are in no region and do not move. Neither does any point the animal stands on: the 148 points of the skin that come within 2.2 cm of the animal's lowest point in some frame of some clip. Without that, thinning the metatarsus lifted the pad under it, and a planted foot was left 4 cm off the ground in the walk.

**Fitting** — Each amount is found by halving, with the others as they stand, limbs first and the spine last, and the round is repeated until no amount changes by more than a hundred-thousandth. It took five rounds. An amount stops at one. The skin is not taken past its bones.

**What moved** — 10,434 of the skin's 28,633 points went more than 1 cm, and the farthest went 0.60 m.

## The bones inside the skin

For each region the table gives the hull with the largest share of its corners outside the skin, by the second refit's [test](../refit-v2/README.md#the-bones-inside-the-skin).

| Region | Second refit: corners outside | farthest, m | This refit: corners outside | farthest, m |
| --- | --- | --- | --- | --- |
| Trunk | 21% | 0.13 | 43% | 0.13 |
| Forearm | 28% | 0.02 | 49% | 0.02 |
| Shank | 6% | 0.01 | 18% | 0.02 |
| Upper arm | 7% | 0.00 | 16% | 0.01 |
| Neck | 2% | 0.01 | 14% | 0.01 |
| Metatarsus | 6% | 0.03 | 14% | 0.03 |
| Feet | 85% | 0.16 | 86% | 0.16 |
| Thigh | 0% | 0.00 | 0% | 0.00 |
| Head | 57% | 0.22 | 57% | 0.22 |
| Tail | 46% | 0.07 | 46% | 0.07 |
| Hands | 100% | 0.07 | 100% | 0.08 |

More corners are outside and hardly any is farther out. On the shank the farthest goes from 1.0 to 2.3 cm. The likely cause was not tested: a skin laid on a solid has its points on the solid and its flat triangles just under it, and the envelope's 4 cm cells round off the corners of the trunk's hull. The second refit refused any narrowing that did this. Here it is let pass and counted.

## Limits

- **The trunk is about as lean as a body can be drawn round these bones.** Its skin lies on the convex hull of its bones, with no thickness of muscle or skin over the ribs. The published factor for the trunk asks for a third more than its hull, and the whole body still adds up. So the volume the trunk gave up is held somewhere else: in the envelope's joins at the root of the neck and of the tail, or in the artist's head and tail. The parts of the spine were not measured apart, so this study cannot say where. Nothing here says the living animal was this lean.
- **The envelope is a judgement.** Joining neighbouring hulls by convex solids is this study's choice. A different join gives a different animal at the same volume.
- **The thighs stand off the trunk.** A thigh already holds its estimate, so it stays where the artist's wider trunk put it. Shrinkwrap can only bring skin in. Seating the thigh against the narrower hips needs a tool that moves skin sideways.
- **Creases and folds.** A region's edge is the artist's skin weights, which change over one ring of faces. Smoothing them was tried twice and made things worse. The folded triangles were counted and not mended.
- **Nearest is not anatomical.** A point goes to the nearest point of its bones, which is not where muscle would carry it. The arms come out very thin: an upper arm holds 3.5 litres and a forearm 1.6, round hulls of 1.5 and 0.7 litres.
- **Volume is right for the whole and for five limb segments.** The neck, trunk, tail and head are not fitted one by one. The feet and hands are not fitted at all.
- **Fitted at rest.** The keys are made with the rig at rest and ride with it. No test was run for the skin passing through itself in a clip, or for a thigh crossing the belly.
- **One skeleton, one set of factors.** As the second refit. The hulls are convex and overstate every bone, and they are set on a rig made to animate a skin.
- **Not checked.** No specialist has seen this. The walk and the turn were looked at as a film and the other clips as numbers only, on a desktop. It has not been viewed on a phone. The copy has not been exported to the web format, so the keys have not been tried as morph targets, and HistEclipse is unchanged.

## Reproduce

Build the [second refit](../refit-v2/README.md#reproduce) with its hulls first. Then:

```bash
just rex-wrap --film
```

```bash
just rex-wrap --verify --no-views
```

```bash
just rex-wrap-check
```

The first opens `build/tyrannosaurus-rex/refit-v2/adult-body.blend`, adds the fourth animal, saves `build/tyrannosaurus-rex/refit-v3/adult-wrap.blend`, reopens it, and writes the numbers and pictures here. `--film` needs ffmpeg. The second builds it again and compares every number with [`refit.json`](refit.json). Both need the hulls, which are not in this repository, so neither runs in CI.

The third needs only Blender. It wraps a made-up ball round a made-up box and joins three made-up boxes, and checks each step this study leaves to Blender: that a point outside the group or inside the solid does not move, that a wrapped point lies on the solid, that Blender's mix of a key is what the arithmetic says, and that the join is one closed surface of the right volume. CI is set to run it and has not yet done so.

The run fails if a fitted volume misses what it was fitted to while its amount was free, if Blender's mix of the keys is not the skin the arithmetic gives, if a point in no region has moved, if the skin holds more than it did, or if the animal's lowest point or a planted foot is more than 1 mm from the second refit's in any frame of any clip.

The arithmetic is in [`refit_wrap_maths.py`](../../../../tools/refit_wrap_maths.py), with tests on made-up shapes and on the saved numbers in [`test_wrap_refit.py`](../../../../tests/test_wrap_refit.py). [`rex_wrap.py`](../../../../tools/rex_wrap.py) is the Blender step. It builds on [`rex_body.py`](../../../../tools/rex_body.py), whose film now takes the animals it is to show, and on [`rex_refit.py`](../../../../tools/rex_refit.py). It names this model's bones and would need a table of names for another rig.
