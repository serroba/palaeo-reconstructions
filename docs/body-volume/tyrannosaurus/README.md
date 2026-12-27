# Tyrannosaurus · A body estimated from published bone hulls

24 December 2026 · First estimate · Roadmap milestone W · Specialist review pending

[Side and top drawing](outline.svg) · [Volume along the body](along-the-body.svg) · [Every number](results.json) · [The same estimate and the refits given sixteen other skeletons](../../second-skeleton/v1/README.md) · [Editable body study](envelope-v1/README.md) · [Skin against bone hull by direction](../direction-v1/README.md) · [The same in three living animals](../direction-v2/README.md) · [A by-direction rule tested on animals held out](../direction-v3/README.md) · [That rule acted on: the refit's belly brought down, and 0.21 m³ over this estimate](../../../species/tyrannosaurus-rex/reviews/refit-v9/README.md) · [Held-out test on living animals](../README.md) · [Roadmap](../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Result** — Three things came out of this.

1. **The tools reproduce the published figures.** From the published hulls of one Tyrannosaurus skeleton, this project's code gives 5,664 kg, 9,073 kg and 8,364 kg for three models whose authors report 5,664 kg, 9,072 kg and 8,363 kg.
2. **The method cannot tell a lean Tyrannosaurus from a bulky one.** Factors from birds give a body of 8.6 m³ and factors from crocodilians 10.1 m³, against 5.3 m³ for the bare hulls. Carrying the errors the same factors made on living animals outside their own group, the body without its tail lies anywhere from 4.6 to 10.8 m³. That is a spread of 2.4 times. Published lean and bulky models of one specimen differ by 1.3 to 2.0 times. This is the roadmap's stop condition, so **the range is recorded here and is not offered as evidence for a body shape**.
3. **The licensed adult does not have this skeleton's proportions.** Scaled to the skeleton by whole length, trunk, thigh or shank it is 10.7 to 12.2 m long and holds 17 to 24 m³. Scaled by its head or its metatarsus it is 7.0 to 8.2 m long and holds 4.6 to 7.4 m³. No single scale fits it. For its body length its head is about 1.65 times as long as the skeleton's.

![Side and top view: bone hulls in grey, the body from bird factors in blue, from crocodilian factors in dashed orange, and the contour of the licensed adult as thin black lines](outline.svg)

The grey shapes are the published convex hulls of the bones. The coloured outlines are the same hulls, each widened about its own centre until its volume is the estimate. They show where the volume sits. They are not an outline of the animal: a volume does not fix an outline, and every piece is a convex solid. The thin black lines are the licensed adult at the same whole length, with its hip pivots placed on the top of the thigh hull.

![Cross-sectional area along the body for the bone hulls, the two estimates and the licensed adult](along-the-body.svg)

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| Bone hulls | Dempsey, [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2), version 2, 2025. `Theropods.zip`, 5,784,142 bytes, SHA-256 `6f9b606b…46302a` | CC BY 4.0 in the [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.27283401.v2). Figshare's own interface returned no licence and its web page could not be read here, so the licence a visitor is shown is not verified | `Tyrannosaurus.obj`, in memory, after a checksum test |
| The paper they belong to | Dempsey, Cross, Maidment, Hutchinson and Bates (2025), [New perspectives on body size and shape evolution in dinosaurs](https://doi.org/10.1111/brv.70026), *Biological Reviews* 100, 1829–1860 | CC BY 4.0 | Text, Table S1 and Table S4 |
| Factors | [Macaulay et al. (2023)](https://doi.org/10.1038/s41467-023-37317-y), the volume table in the supplementary code | CC BY 4.0 | As in the [held-out test](../README.md) |
| Licensed adult | [`tyrannosaurus.glb`](../../../species/tyrannosaurus-rex/reference/tyrannosaurus.glb), SHA-256 `21afbc9d…292d21` | See [credits](../../../CREDITS.md) | Skin surface and rig pivots |

No hull file is copied into this repository. It holds numbers and drawings made from them. The 3D shapes are written under `build/`, which is not tracked.

**The skeleton** — The dataset's authors list AMNH 5027 as the reference specimen and describe the model as a "Digital sculpt based on scan data and measurements from multiple equivalently sized near-complete specimens", naming AMNH 5027 and USNM 555000, formerly MOR 555. It is a composite built for their study. It is not a scan of one mount. They do not state its length. In its pose the file is 11.52 m from snout to tail tip and 4.42 m tall, with the back level and the legs straight under the hips.

**Regions** — The file has 16 named parts and 20 separate convex surfaces. Each is assigned to one of the eleven regions of the factor table: two for the neck, four for the tail, four for the foot and three for the hand. Reading the parts named `Wrist` and `MD` as the hand and `PD` as the foot is this study's inference from the names. The limbs are given on one side and counted twice.

**How a region is totalled** — The factors were fitted to one hull per region. The dataset cuts the neck, tail, hand and foot into several hulls so that they follow a curved or spread skeleton. This study applies the factor to each separate surface and sums, as the dataset's authors do, which is what reproduces their figures. One hull round a whole region is also recorded: it adds 3% to the bare hulls and 4 to 6% to the estimates of the ratio rules.

## Check against the published figures

The dataset's authors publish masses for this skeleton, not volumes. Their densities are 800 kg/m³ for the neck, 850 for the torso and 1,000 for every other region. The same densities are applied here to compare like with like.

| Published model, Dempsey et al. 2025 | Published, kg | This study, kg | What this study did |
| --- | ---: | ---: | --- |
| Hulls enlarged by 21%, after Sellers et al. 2012 | 5,664 | 5,664 | Hull of each surface, times 1.21 |
| Average factors of the non-avian sauropsids | 9,072 | 9,073 | Mean ratio of the crocodilians and lepidosaurs, each surface |
| Average factors of the birds | 8,363 | 8,364 | Mean ratio of the birds, with the non-avian tail, and the neck and metatarsus never below their hulls |

The agreement is within one kilogram in each row. It shows that the hulls are read correctly, that the parts are assigned to the right regions and that the factors are those of the paper. It says nothing about whether the factors are right for a Tyrannosaurus.

The authors' other three models use allometric equations or a mix chosen region by region, which this study does not reproduce. They report 9,193 kg (7,579 to 10,854) for their preferred model, 10,919 kg (8,892 to 12,947) from the non-avian equations and 8,024 kg (6,295 to 9,802) from the bird equations.

## The estimate

| Donor group | Rule | Body, m³ | Without tail, m³ | Mass at the published densities, kg | With one hull per region, m³ |
| --- | --- | ---: | ---: | ---: | ---: |
| None | Bare hulls | 5.28 | 4.91 | 4,681 | 5.45 |
| Birds | Median ratio | 8.64 | 7.55 | 7,732 | 9.02 |
| Birds | Mean ratio | 9.31 | 8.05 | 8,349 | 9.74 |
| Birds | Log fit | 8.90 | 7.96 | 7,914 | 9.17 |
| Crocodilians | Median ratio | 10.12 | 8.95 | 9,063 | 10.74 |
| Crocodilians | Mean ratio | 10.73 | 9.28 | 9,665 | 11.40 |
| Crocodilians | Log fit | 16.55 | 15.51 | 14,960 | 22.96 |
| Crocodilians and lepidosaurs | Median ratio | 9.67 | 8.58 | 8,665 | 10.22 |
| Crocodilians and lepidosaurs | Mean ratio | 10.11 | 8.85 | 9,073 | 10.73 |
| Crocodilians and lepidosaurs | Log fit | 12.11 | 11.18 | 10,940 | 12.76 |

Birds have no tail region in the table, so the bird rows take the tail from the crocodilians and lepidosaurs. A dinosaur sits between birds and crocodilians on the tree, which is why those two groups are drawn.

The ratio rules agree within a quarter of each other. The log fit from six crocodilians does not: it carries a line fitted over a small range of sizes far beyond that range and returns a body of 16.6 m³, or 23 m³ with one hull per region. That figure is recorded as a warning about the rule. It is not an estimate.

By region, for the median ratio, in cubic metres for one side. The factor is in brackets.

| Region | Surfaces | Hull | Bird factors | Crocodilian factors | Hull against the largest bird's | Against the largest crocodilian's |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 1 | 0.460 | 0.464 (1.01) | 0.451 (0.98) | 531× | 97× |
| Neck | 2 | 0.202 | 0.669 (3.31) | 1.466 (7.26) | 45× | 342× |
| Torso | 1 | 3.742 | 5.172 (1.38) | 5.080 (1.36) | 75× | 129× |
| Tail | 4 | 0.373 | 1.091 (2.92, borrowed) | 1.169 (3.13) | none | 90× |
| Upper arm | 1 | 0.0015 | 0.0025 (1.73) | 0.0052 (3.60) | 3.6× | 12× |
| Forearm | 1 | 0.0007 | 0.0011 (1.59) | 0.0019 (2.82) | 3.5× | 9.5× |
| Hand | 3 | 0.0004 | 0.0004 (1.11) | 0.0019 (5.18) | 19× | 41× |
| Thigh | 1 | 0.114 | 0.429 (3.78) | 0.544 (4.80) | 59× | 658× |
| Shank | 1 | 0.084 | 0.137 (1.63) | 0.259 (3.07) | 26× | 630× |
| Metatarsus | 1 | 0.037 | 0.028 (0.76) | 0.116 (3.12) | 29× | 506× |
| Foot | 4 | 0.015 | 0.024 (1.57) | 0.048 (3.12) | 181× | 3,647× |

The torso is 3.7 of the 5.3 m³ of hull and both groups give it nearly the same factor, so the two bodies differ mostly in the neck and legs. With crocodilian factors the neck becomes 1.5 m³, deeper in the drawing than the head beside it. With bird factors the metatarsus comes out smaller than its own bones. Both are signs of a factor used outside the animals it describes.

The last two columns compare each hull with the largest one of that region among the donors, measured with one hull per region as the table is. The largest bird hull is an ostrich's for most regions and a pelican's for the head and forearm. The largest crocodilian is a black caiman. The dataset's authors give the living sample as 0.005 to 105 kg. Nothing in it tests a factor at this size.

## Can it tell a lean body from a bulky one?

The [held-out test](../README.md) applied each group's factors to living animals outside that group and recorded how far the whole body, tail left out, was off. If the Tyrannosaurus estimate is off by as much, its body without the tail is:

| Factors from | Error measured on | Animals | Error, % | Implied volume, m³ |
| --- | --- | ---: | ---: | ---: |
| Birds, 7.55 m³ | Crocodilians | 6 | −15 (−20 to +6) | 8.9 (7.1 to 9.4) |
| Birds, 7.55 m³ | Lepidosaurs | 10 | +2 (−17 to +40) | 7.4 (5.4 to 9.1) |
| Crocodilians, 8.95 m³ | Birds | 31 | +31 (−17 to +96) | 6.9 (4.6 to 10.8) |
| Crocodilians, 8.95 m³ | Lepidosaurs | 10 | +13 (−7 to +54) | 7.9 (5.8 to 9.6) |

Each cell gives the middle animal first and the two extremes in brackets. The implied volume is the estimate divided by one plus the error. Across the two groups the extremes run from 4.6 to 10.8 m³, a factor of 2.4, and the four middle values from 6.9 to 8.9 m³, a factor of 1.3. The tail adds about 1.1 m³. The dataset's authors report a mean error of 52% for the tail, against 10 to 14% for the torso.

How far apart are a lean and a bulky Tyrannosaurus in published work?

| Study | Specimen and length | Lean | Bulky | Bulky ÷ lean |
| --- | --- | ---: | ---: | ---: |
| [Bates et al. 2009](https://doi.org/10.1371/journal.pone.0004532), volumes | BHI 3033, about 11.9 m | 7.97 m³ | 11.01 m³ | 1.38 |
| Bates et al. 2009, volumes | MOR 555, about 11.1 m | 6.26 m³ | 8.38 m³ | 1.34 |
| [Hutchinson et al. 2011](https://doi.org/10.1371/journal.pone.0026037), masses | BHI 3033, 11.78 m | 5,934 kg | 10,837 kg | 1.83 |
| Hutchinson et al. 2011, masses | MOR 555, 11.60 m | 5,777 kg | 10,768 kg | 1.86 |
| Hutchinson et al. 2011, masses | CM 9380, 11.88 m | 7,394 kg | 14,564 kg | 1.97 |
| Hutchinson et al. 2011, masses | FMNH PR 2081, 12.29 m | 9,502 kg | 18,489 kg | 1.95 |

Bates et al. shrink and swell one model by 7.5% and 15%. Hutchinson et al. build a minimal and a maximal model of each skeleton and write that the minimal ones are "much more plausible".

**Judgement** — The spread this method leaves, 2.4 times, is wider than the gap between a lean and a bulky model of one animal, 1.3 to 2.0 times. Even its four middle values are as far apart as the lean and bulky models of Bates et al. Measured this way the method cannot place a Tyrannosaurus between them. The roadmap's stop condition is met. The numbers above are a record of what the method gives and how uncertain it is. They are not evidence that the animal was lean or bulky.

What the estimate can still do is say where a figure sits against the published work. The 7.7 to 9.7 tonnes of the ratio rules fall inside the range the dataset's authors report, 6.3 to 12.9 tonnes over all their models, which is expected since the hulls and factors are theirs. The whole-body volumes of 8.6 to 10.1 m³ fall between the lean and bulky models Bates et al. give for an animal of about 11.9 m.

## The licensed adult beside it

The [licensed adult](../../../species/tyrannosaurus-rex/README.md) is an artist's model with an animation rig and no verified skeleton. Its skin is one closed surface holding 0.01337 cubic file units. It has no real size, so it is scaled until one of its own lengths matches the same length on the skeleton. Volume goes with the cube of that scale.

| Matched length | In the model, file units | On the skeleton, m | Model length at that scale, m | Model volume, m³ |
| --- | ---: | ---: | ---: | ---: |
| Whole length, snout to tail tip | 0.9986 | 11.52 | 11.5 | 20.5 |
| Hip to shoulder | 0.2125 | 2.29 | 10.7 | 16.7 |
| Thigh | 0.1141 | 1.40 | 12.2 | 24.5 |
| Shank | 0.1046 | 1.20 | 11.5 | 20.3 |
| Thigh and shank | 0.2187 | 2.60 | 11.9 | 22.4 |
| Metatarsus | 0.0906 | 0.74 | 8.2 | 7.4 |
| Head | 0.1988 | 1.39 | 7.0 | 4.6 |

In the model a limb length is the distance between rig pivots, and the head is measured from the pivot between head and neck to the farthest skin ahead of it. On the skeleton a limb or head length is the greatest length of its hull, and hip and shoulder are the tops of the thigh and upper arm hulls.

The body lengths agree with each other within 14%. The head and the metatarsus do not agree with them. Whole length gives a scale 1.65 times the one the head gives, and 1.41 times the one the metatarsus gives. Read plainly, the model's head is about 1.65 times as long for its body as the skeleton's, and its metatarsus about 1.4 times. The [head study](../../../species/tyrannosaurus-rex/reviews/rex-08/README.md) measured 0.191 units from snout tip to the same pivot on the stored pose, which gives the same answer within 4%.

At the scale of its body length the model holds 20.5 m³. That is about twice the 8.6 to 10.1 m³ estimated from the bones and above the bulkiest volume Bates et al. give for an animal of that length, 11.0 m³. Hutchinson et al. tabulate masses. Dividing their maximal masses by the density of about 970 kg/m³ they report for maximal models gives roughly 11 to 15 m³ for their three skeletons of 11.6 to 11.9 m and 19 m³ for the largest, FMNH PR 2081, at 12.3 m. That division is this study's and not theirs. For its length cubed the model still holds 1.3 times as much as that largest maximal model. The second drawing shows where the difference sits: the model is deeper through the hips and the base of the tail, and its tail stays thick for longer.

**What this means for the project** — The licensed adult remains what the project says it is, a general comparison. This study puts numbers on how far it departs from one composite skeleton. A length or a volume read from its body should not be reported as a Tyrannosaurus measurement, and no scale for it should be quoted without the anchor it came from. The work on its mouth is not changed by this, but the head it sits on is large for the body behind it. A body built outward from bones is the reusable alternative, and the hull pieces and widened shapes written by this tool are a first stage of one.

## What this does not show

- No specialist has reviewed any of it.
- It is one skeleton, and that skeleton is a composite sculpt. Another specimen or another reconstruction of the ribcage would move every number. The torso hull alone is 71% of the hull volume.
- The factors come from animals of at most about 100 kg. Whether they hold at seven to ten tonnes is not tested here or anywhere in the table.
- The errors carried into the range were measured with one hull per region. The estimate applies the factor to each published surface. The difference between the two is 4 to 6% and is small beside the range.
- The widened shapes are convex solids placed where the bones are. They do not show a belly, a throat, muscle bulges or skin, and they overlap at the hips.
- The masses use the three densities the dataset's authors assume. A different density moves a mass in proportion.
- The comparison with the licensed adult depends on where the artist put the rig's pivots. A pivot lies inside the end of a bone, so the limb scales err on the large side. If the pivots sit 5% inside, the model's volume at that scale is 14% lower.
- The model's stored pose has the head turned about 23° and the two animals stand differently. Whole length is measured along the body's axis in each pose. Straightening the head would lengthen the model by about 1.5% and lower its volume at that scale by about 4%. The model's neck and tail also curve, which is not corrected. The trunk anchor depends on neither and gives 16.7 m³.
- The head length depends on where the artist put the pivot between head and neck. If it sits a tenth of the head's length behind the back of the skull, the head is 1.5 times as long for its body, not 1.65. The skeleton's head is a hull of bone and the model's is skin, which accounts for a few centimetres.
- The published volumes and masses compared here are of other specimens and other reconstructions. They are context, not a test.

## Reproduce

```bash
just body-fossil path/to/Theropods.zip path/to/scripts.zip --model species/tyrannosaurus-rex/reference/tyrannosaurus.glb --shapes build/body-volume/tyrannosaurus/shapes
```

The command needs NumPy, SciPy and trimesh. It refuses either archive if its checksum differs, and it refuses a held-out results file made from a different table. It writes `results.json`, `outline.svg` and `along-the-body.svg` beside this page and three OBJ files of the bone hulls and the two widened bodies under `build/`. The code is [`skeleton.py`](../../../tools/bodyvolume/skeleton.py), [`fossil.py`](../../../tools/bodyvolume/fossil.py), [`artistic.py`](../../../tools/bodyvolume/artistic.py) and [`outline.py`](../../../tools/bodyvolume/outline.py), with tests on made-up shapes in [`test_fossil.py`](../../../tests/test_fossil.py).

## Sources

- Bates, Manning, Hodgetts and Sellers (2009). [Estimating mass properties of dinosaurs using laser imaging and 3D computer modelling](https://doi.org/10.1371/journal.pone.0004532). *PLoS ONE* 4, e4532.
- Dempsey (2025). [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2). Figshare, version 2.
- Dempsey, Cross, Maidment, Hutchinson and Bates (2025). [New perspectives on body size and shape evolution in dinosaurs](https://doi.org/10.1111/brv.70026). *Biological Reviews* 100, 1829–1860. Tables S1 and S4. A [correction](https://doi.org/10.1002/brv.70118) concerns the Archaeopteryx hulls.
- Hutchinson, Bates, Molnar, Allen and Makovicky (2011). [A computational analysis of limb and body dimensions in Tyrannosaurus rex with implications for locomotion, ontogeny, and growth](https://doi.org/10.1371/journal.pone.0026037). *PLoS ONE* 6, e26037. Tables 3 and 6.
- Macaulay et al. (2023). [Decoupling body shape and mass distribution in birds and their dinosaurian ancestors](https://doi.org/10.1038/s41467-023-37317-y). *Nature Communications* 14, 1575.
- Sellers et al. (2012). [Minimum convex hull mass estimations of complete mounted skeletons](https://doi.org/10.1098/rsbl.2012.0263). *Biology Letters* 8, 842–845. Not read in full here. The 21% figure is used as Dempsey et al. apply it.

Hull outlines adapted from Dempsey (2025), CC BY 4.0. Factors computed from Macaulay et al. (2023), CC BY 4.0. Model contour from the licensed adult in this repository. Grouping, widening, measurements, drawings and text by this project.
