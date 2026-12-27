# Refit V2 · The refitted adult narrowed towards its bones, with its feet replanted

25 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [First refit, lengths only](../refit-v1/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [This refit given five other skeletons, and a fault it found here](../../../../docs/second-skeleton/v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [first refit](../refit-v1/README.md) gave a copy of the licensed adult one published skeleton's lengths. It left the copy as wide as the artist made it, and a planted foot hung up to 20 cm off the ground. Can the copy also be brought to the skeleton's widths and to the volumes estimated from its bones, with its legs solved again so both feet stay down?

**Result** — The feet, yes. The widths, in part. The volumes, only at the thigh.

1. **The feet stay down.** In all four clips a foot the artist planted is within a thousandth of a millimetre of the ground, where lengths alone left it 4.5 to 19.7 cm above. The thigh and the shank are turned by up to 3° standing, 8° walking and 10° running. Nothing else is turned.
2. **The hips and shoulders are at the skeleton's spacing.** 0.72 m and 0.64 m apart, from 1.25 m and 1.45 m.
3. **The trunk is narrower.** 1.97 m wide, from 2.32 m. Its outline from above would let it narrow to 0.78 of the artist's width before touching a solid drawn round the trunk's bones. It was stopped at 0.87, where narrowing it further would leave more of the published trunk hull outside the skin than this study lets pass.
4. **Only the thigh reaches its estimate.** The thigh was made 1.09 times as thick and holds the 0.547 m³ estimated from its bones. The shank, metatarsus, upper arm and forearm would have to be 0.68, 0.68, 0.44 and 0.77 of their girth. Narrowed evenly that far, each leaves 23% to 41% of the corners of its bone hull outside the skin on its worse side, by up to 7 cm. They are held at 1.00, 0.94, 0.96 and 1.00, and hold 2.0, 1.8, 4.7 and 1.5 times their estimates.
5. **The animal is still heavy.** Its skin holds 13.2 m³, from 15.1 m³ with lengths alone and 16.8 m³ as the artist made it, against 8.7 to 10.1 m³ estimated from the same bones.
6. **Left and right are even again.** The first refit gave each side its own factors, and that left the skin of the left foot 0.88 times the right's and of the left hand 0.79 times. One factor for both sides gives 1.04 and 0.91, near the artist's 1.02 and 0.90.

This is a measured comparison and an editable file. It is not a corrected Tyrannosaurus.

![Standing, from the left: the artist's adult, the first refit and this one](side.webp)

![From the front: the hips and shoulders brought in and the trunk narrowed](front.webp)

![From above, with the skin ghosted: the thigh hulls now lie beside the trunk hull](above-bones.webp)

![Walking, frame 18: the feet and the floor](feet.webp)

![The arms and the chest: the skin folds behind each arm where the shoulder came in](arms.webp)

[Walking, painted](walk.webp) · [From the front and left](quarter.webp) · [From above, painted](above.webp) · [From the left with the bones](side-bones.webp) · [From the front with the bones](front-bones.webp)

Each picture shows three animals in metres at the same camera, the same frame and, for the first two, the same joint angles. `--film` also writes a 24 second film of the walk, the feet on the floor and a turn with and without the bones, under `build/`. It is not in this repository.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| Model | [`adult.blend`](../../source/adult.blend), SHA-256 `6ba7a125…224994`, by AnimalAnimator.com | CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved over |
| Skeleton | Dempsey, [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2), version 2, 2025. `Tyrannosaurus.obj` in `Theropods.zip`, SHA-256 `6f9b606b…46302a` | CC BY 4.0 in the [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.27283401.v2). The licence a visitor to Figshare is shown is not verified | The hulls as the first refit wrote them under `build/` |
| Lengths and the control | The first refit's [`skeleton.json`](../refit-v1/skeleton.json) and [`refit.json`](../refit-v1/refit.json) | As the first refit | The control is built again and must equal the saved numbers |
| Volume of each region's bones | [`results.json`](../../../../docs/body-volume/tyrannosaurus/results.json) of the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md) | As the skeleton | Read as numbers |
| Factors from bones to body | The preset "Mixed (Bird and Non-Avian Sauropsid)" as [MuSkeMo 0.9.86](https://github.com/PashavanBijlert/MuSkeMo) ships it, from Macaulay et al., 2023, [Nature Communications](https://doi.org/10.1038/s41467-023-37317-y). The [body-volume study](../../../../docs/body-volume/README.md#compared-with-muskemos-presets) reproduced each number from the paper's table and saved it | The paper and its tables are CC BY 4.0 | Read as numbers. MuSkeMo was not run |

No hull file is copied into this repository. The pictures show the hulls as drawn solids.

The mixed preset takes living birds' ratio of body to bone hull for the neck, shank, metatarsus and foot, the non-avian sauropsids' for the tail, and the mean of the two for the rest. `--factors bird` and `--factors crocodilian` fit to the body estimate's own two sets instead. Which set suits a Tyrannosaurus nothing here can say: the body-volume study found no living archosaur left to test the mixed preset on.

## What was done

Three animals are built in one file: the artist's, the first refit again as the control, and this one. This one starts from the control's lengths.

**One factor for both sides** — The rig's joints are not mirror images of each other, and the artist's skin is. The first refit fitted each side's joints exactly, which made a left toe 0.72 and a right toe 0.86 of the artist's and left the two feet visibly unlike. Here each pair takes the factor that fits the mean of its two sides.

| Part | Artist's, m (left / right) | Skeleton, m | Made this many times longer | This refit, m (left / right) | Each side off the skeleton by |
| --- | --- | --- | --- | --- | --- |
| Thigh | 1.232 / 1.202 | 1.338 | 1.099 | 1.354 / 1.322 | 1.2% |
| Shank | 1.130 / 1.128 | 1.184 | 1.049 | 1.185 / 1.183 | 0.1% |
| Metatarsus | 0.979 / 0.990 | 0.706 | 0.718 | 0.702 / 0.710 | 0.6% |
| Longest toe | 0.925 / 0.776 | 0.669 | 0.786 | 0.727 / 0.610 | 8.8% |
| Upper arm | 0.374 / 0.387 | 0.317 | 0.832 | 0.311 / 0.322 | 1.7% |
| Forearm | 0.427 / 0.369 | 0.203 | 0.509 | 0.218 / 0.188 | 7.3% |
| Hand | 0.245 / 0.227 | 0.298 | 1.263 | 0.310 / 0.287 | 3.8% |

The neck, tail and head are as in the first refit: 0.893, 1.234 and 0.720.

**Hips and shoulders** — Each hip joint and each shoulder joint is moved sideways, with everything that hangs from it, until the pair is as far apart as the skeleton's: 0.579 and 0.442 of the artist's spacing. The skin that follows a shoulder blade goes inward with its shoulder.

**Trunk** — The [body study](../../../../docs/body-volume/tyrannosaurus/envelope-v1/README.md) draws a solid round each region's bones. For the trunk that is the published hull made 1.152 times wider, which holds the 4.97 m³ estimated from it. Seen from above it is 0.97 to 1.55 m wide along the trunk. The skin of the pelvis and the spine is narrowed sideways by one factor, and the tail's and the base of the neck's with it. The neck goes on narrowing to the head with the first refit's taper. Depth is not changed.

Left to its outline alone, the trunk narrows to 0.783 before the solid touches it, near the shoulders. Held by the bones as described below, it stops at 0.868. The outline is then 1.09 to 2.10 times as wide as the solid. From the hips to the middle of the trunk the outline is the thighs', not the belly's.

**Girth** — A limb segment's skin is what follows its bones between its two joints. It is made evenly thicker or thinner about the line between them, by one factor for both sides, until it holds the volume estimated from its bones.

**The bones decide** — A width or a girth that fits a volume can leave the bones outside the skin. So the published hull of the trunk and of each fitted segment is set on the rig, and nothing is narrowed further than this allows: on each side, no hull may stand more than 5 mm farther out of the skin, and no more than 2 points more of its corners may be outside, than before anything was narrowed. "Before" has the hips and shoulders already brought in and the thigh already thickened.

The trunk is narrowed first, then the thigh, shank, metatarsus, upper arm and forearm in turn. Each goes as far as the rule allows with those before it as they end and those after it not yet narrowed. Whatever the rule did not stop is then fitted again round what it did.

| Hull | Before narrowing: corners outside | farthest, cm | Narrowed as asked: corners outside | farthest, cm | As fitted: corners outside | farthest, cm |
| --- | --- | --- | --- | --- | --- | --- |
| Trunk | 19% | 12.8 | 22% | 12.8 | 21% | 12.8 |
| Thigh, left and right | 0% | 0.0 | 0% | 0.0 | 0% | 0.0 |
| Shank, left | 4% | 0.7 | 37% | 7.0 | 6% | 1.0 |
| Shank, right | 0% | 0.0 | 20% | 4.7 | 0% | 0.0 |
| Metatarsus, left | 1% | 0.4 | 22% | 3.3 | 1% | 0.4 |
| Metatarsus, right | 6% | 2.5 | 28% | 5.3 | 6% | 3.0 |
| Upper arm, left | 5% | 0.3 | 23% | 2.5 | 7% | 0.4 |
| Upper arm, right | 0% | 0.0 | 5% | 0.4 | 0% | 0.0 |
| Forearm, left | 11% | 1.1 | 41% | 1.5 | 11% | 1.1 |
| Forearm, right | 28% | 2.5 | 32% | 2.5 | 28% | 2.5 |

The hulls lie against the skin on one side of each segment. Thinning the skin evenly about the bone's line takes as much from that side as from the side with room to spare. That is why the lower leg and the arm could hardly be narrowed at all.

| Segment, one side | Bone hull, m³ | Artist's skin | Lengths only | This refit | Estimate | This refit over the estimate | Made this many times as thick | What the estimate asks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Thigh | 0.114 | 0.432 | 0.503 | 0.547 | 0.547 | 1.00 | 1.093 | 1.074 |
| Shank | 0.084 | 0.275 | 0.291 | 0.290 | 0.146 | 1.99 | 0.999 | 0.676 |
| Metatarsus | 0.037 | 0.108 | 0.074 | 0.067 | 0.037 | 1.80 | 0.944 | 0.679 |
| Upper arm | 0.0015 | 0.026 | 0.024 | 0.016 | 0.0035 | 4.67 | 0.962 | 0.437 |
| Forearm | 0.0007 | 0.0052 | 0.0024 | 0.0024 | 0.0016 | 1.53 | 0.998 | 0.769 |
| Neck, read only | 0.202 | 2.698 | 1.889 | 1.639 | 0.773 | 2.12 | | |
| Tail, read only | 0.373 | 1.085 | 1.401 | 1.216 | 1.257 | 0.97 | | |

The last column is the girth each would need with nothing held back. The thigh's differs from what it was given because the trunk beside it ended wider. The metatarsus's estimate is its hull: the birds' factor for it is under one, and no region is taken to hold less than its bones. The neck and the tail are read on the skin of the rig's neck and tail bones, which do not start where the dataset's regions do, and they are not fitted.

Take the neck, the tail and the ten limb segments from the whole 13.2 m³ and 8.5 m³ is left for the trunk, head, feet and hands. Their estimates add up to 5.5 m³. Most of what the animal holds over its estimate is there.

**Feet** — Each clip is copied for this animal and solved again at every key and every whole frame. Each foot is put back where the artist's is, under the narrower hips, with its lowest point as high as the original's. The metatarsus and the toes keep the artist's angles. The pelvis is set at the height that leaves each leg as nearly as straight as the artist had it, and the thigh and the shank are turned to meet at a knee that bends the way it did.

| Clip | A planted foot hangs with lengths alone, cm | Replanted, cm | Pelvis moved from the artist's keys, m | Thigh turned by up to | Shank | Straightest a leg gets |
| --- | --- | --- | --- | --- | --- | --- |
| Idle | 4.5 | 0.0 | −0.159 to −0.154 | 3.2° | 1.9° | 0.842 |
| Walk | 16.2 | 0.0 | −0.154 to −0.056 | 7.8° | 7.5° | 0.970 |
| Run | 19.7 | 0.0 | −0.121 to −0.047 | 10.3° | 10.4° | 0.977 |
| Attack | 4.5 | 0.0 | −0.184 to −0.125 | 6.8° | 4.4° | 0.848 |

Straightness is the distance from hip to ankle over the thigh and shank laid end to end. No leg had to be held back from 0.995.

## The bones inside the skin

The hulls are set on each rig at rest as in the [first refit](../refit-v1/README.md#the-bones-inside-the-skin). For each region the table gives the hull with the largest share of its corners outside the skin.

| Region | Artist's: corners outside | farthest, m | Lengths only: corners outside | farthest, m | This refit: corners outside | farthest, m |
| --- | --- | --- | --- | --- | --- | --- |
| Tail | 82% | 1.17 | 46% | 0.07 | 46% | 0.07 |
| Head | 31% | 0.16 | 57% | 0.22 | 57% | 0.22 |
| Trunk | 16% | 0.13 | 16% | 0.13 | 21% | 0.13 |
| Feet | 66% | 0.09 | 79% | 0.14 | 85% | 0.16 |
| Hands | 100% | 0.10 | 100% | 0.08 | 100% | 0.07 |
| Forearm | 0% | 0.00 | 25% | 0.03 | 28% | 0.02 |
| Metatarsus | 4% | 0.02 | 6% | 0.03 | 6% | 0.03 |
| Shank | under 1% | 0.05 | 4% | 0.01 | 6% | 0.01 |
| Upper arm | 0% | 0.00 | under 1% | 0.00 | 7% | 0.00 |
| Neck | 0% | 0.00 | under 1% | 0.00 | 2% | 0.01 |
| Thigh | 0% | 0.00 | 0% | 0.00 | 0% | 0.00 |

By this measure this refit covers its bones a little worse than the first. Bringing the shoulders in uncovered part of the trunk's hull, and narrowing the trunk a little more. One factor for both sides fits neither side's toes, forearm or upper arm as closely as its own factor did.

**How inside is decided** — A ray is sent from each corner of a hull. The corner is inside if the ray leaves the skin more often than it enters it. A corner the first ray calls outside is tried with two more in other directions, and is outside only if one of them agrees. The first refit only counted crossings. That called corners outside where the skin overlaps itself, as behind a bent knee, and a ray that grazed an edge could put a deep corner 30 cm outside. The count along one ray was checked against the solid angle the skin fills round 1,500 sampled corners and agreed on every one. The two further rays were added afterwards, because single corners still changed sides between runs, and were not checked that way. The first refit's table was worked out again with this test.

## Limits

- **Even thinning is the wrong tool for the lower leg and the arm.** They hold 1.5 to 4.7 times their estimates because the hulls lie against the skin on one side. Bringing the skin towards the hull, more where it stands farther off, was not tried.
- **The trunk is fitted one way only.** One sideways factor, set where the outline is tightest. Its depth, the neck and the tail are not fitted. The neck reads at twice its estimate. The solid is tested against the outline from above only.
- **The allowance decides the trunk.** 5 mm and 2 points are choices of this study. With 2 points the trunk stops at 0.87. At 0.78, where its outline alone would put it, 22% of the trunk hull's corners are outside against 21%, and an earlier run of this tool, not saved here, measured the whole skin at 12.3 m³ instead of 13.2 m³.
- **The order is a choice too.** Each factor is found with the others fixed, trunk first and then outward along each limb. The whole set is then checked once, a fifth less strictly.
- **Pivots are not joints.** The hulls are set on a rig made to animate a skin. The trunk's hull stands 13 cm out of the skin at those pivots in all three animals. The hulls are convex and overstate every bone.
- **The arms.** The skin folds into a dark slot behind each arm where the shoulder came in, and the hands nearly meet under the chest.
- **Each side misses the skeleton.** One factor for both sides leaves a toe 8.8%, a forearm 7.3% and a hand 3.8% off the skeleton's length on each side.
- **The legs are solved by geometry.** Nothing checks balance, speed or what a joint could do. The pelvis sits 5 to 18 cm lower than the artist keyed it. No test was run for the thighs crossing the belly or each other.
- **One skeleton, one set of factors.** Another specimen or another preset gives other numbers. The mixed preset was fitted to living birds and reptiles and is not validated for a dinosaur.
- **The head, hands and toes** keep the size their lengths give them. The head is still not a skull's shape.
- **The trunk's bones are not set where the fit held them, as has since been found.** The [other-skeletons study](../../../../docs/second-skeleton/v1/README.md) ran this tool as it is on five other skeletons. It stopped on all five, on three of them at its own check of the trunk's hull. The artist's two shoulders do not mirror each other: their middle lies 10.8 mm to one side of the rig's mid-plane at this animal's size. Bringing the shoulders together moves that middle 6.0 mm, and the hull laid from the hips towards it turns about the hip, so its corners lie up to 6.3 mm from where they lay while the trunk's width was fitted. This animal passed because the one distance the check compares changed by 0.2 mm. The trunk here, and in every refit built on this one, was fitted that way. It is under one per cent of the half width of the trunk's bones, and it is not corrected.
- **Not checked.** No specialist has seen this. All four clips were looked at as eight frames each and the walk as a film, on a desktop. It has not been viewed on a phone. The copy has not been exported to the web format, and HistEclipse is unchanged.

## Reproduce

The first command of the [first refit](../refit-v1/README.md#reproduce) reads the archive and writes the hulls under `build/`. Then:

```bash
just rex-body --film
```

```bash
just rex-body-check
```

The first builds `build/tyrannosaurus-rex/refit-v2/adult-body.blend` with the three animals, their clips and the bone hulls, reopens it, and writes the numbers and pictures here. `--film` needs ffmpeg. The second builds the animals again without the hulls, taking the factors the bones held from [`refit.json`](refit.json), and compares every other number with it. It needs no download and draws nothing. CI is set to run it and has not yet done so.

The run fails if a fitted length, width or volume misses what it was fitted to, if the stored skin is not what the rig draws at rest, if a foot's lowest point is not as high as the original's at every key, if a bone outside the legs was turned, or if the fitted skin covers its bones worse than the rule allows.

The arithmetic is in [`refit_body_maths.py`](../../../../tools/refit_body_maths.py), with tests on made-up shapes and on the saved numbers in [`test_body_refit.py`](../../../../tests/test_body_refit.py). [`rex_body.py`](../../../../tools/rex_body.py) is the Blender step and builds on [`rex_refit.py`](../../../../tools/rex_refit.py). It names this model's bones and would need a table of names for another rig.
