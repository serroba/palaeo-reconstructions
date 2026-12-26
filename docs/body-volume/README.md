# Body volume from skeletal hulls · Test on animals held out of the fit

24 December 2026 · First held-out test of the method · Base `dd65f25` · Specialist review pending

[Chart](error-by-region.svg) · [Every number](results.json) · [By direction: where one alligator's flesh sits round its bones](direction-v1/README.md) · [By direction in three living animals](direction-v2/README.md) · [A by-direction rule tested on animals held out](direction-v3/README.md) · [That rule acted on: the refit's belly brought down over its bones](../../species/tyrannosaurus-rex/reviews/refit-v9/README.md) · [First alligator study](../alligator/README.md) · [Tool evaluation](../animal-reconstruction-tools.md) · [Roadmap](../../ROADMAP.md)

**Result** — Within a group the method is useful for the whole body and rough for single regions. Multiplying each region's hull by the median factor of the other animals in the same group puts the middle animal's whole body, tail left out, within 10% for 31 birds, 7% for 6 crocodilians and 16% for 10 lepidosaurs. The worst animal in each group is off by 42%, 25% and 45%. The plain hull is 33%, 40% and 28% too small. With the tail the crocodilian figure is 9% and the lepidosaur figure 21%. Between groups it is weaker and lopsided. Bird factors leave crocodilians 15% too small. Crocodilian factors make birds 31% too large, which is as far off as the plain hull on the other side. Torso and head carry over between the two groups. Neck, hand and metatarsus do not. A non-avian dinosaur such as Tyrannosaurus belongs to neither group and is far larger than any animal here, so the cross-group rows are the fairer guide to what the method can claim for one. Nothing here validates the method for a dinosaur.

![Estimated volume as a multiple of measured volume, by body region, for crocodilians and birds](error-by-region.svg)

| Whole body without the tail | n | Plain hull, signed | Median ratio, signed | Median ratio, absolute |
| --- | ---: | ---: | ---: | ---: |
| Birds from birds, each left out in turn | 31 | −33 (−54 to −7) | +1 (−34 to +42) | 10 (1 to 42) |
| Crocodilians from crocodilians, each left out in turn | 6 | −40 (−43 to −24) | −5 (−16 to +25) | 7 (1 to 25) |
| Lepidosaurs from lepidosaurs, each left out in turn | 10 | −28 (−44 to +4) | −1 (−19 to +45) | 16 (7 to 45) |
| Crocodilians from birds, unseen | 6 | −40 (−43 to −24) | −15 (−20 to +6) | 15 (6 to 20) |
| Birds from crocodilians, unseen | 31 | −33 (−54 to −7) | +31 (−17 to +96) | 31 (1 to 96) |

Every error is a percentage of the volume measured from the animal's CT skin surface. Negative is too small. A cell gives the middle animal first, then the least and the greatest in brackets. `n` is the number of animals scored. No cell is a significance test, and a range over six animals is six numbers.

The first study's result for the alligator, 13.1% low, could not say whether the method or the animal was responsible. Its six-donor factors are reproduced here from the table with no difference, and the same recipe is now scored on every animal. The alligator sits inside the spread of the other crocodilians.

| Animal | Whole body, from other crocodilians | No tail, from other crocodilians | No tail, from birds |
| --- | ---: | ---: | ---: |
| *Alligator mississippiensis* | −13 | −8 | −14 |
| *Crocodylus johnsoni* | +5 | −1 | −12 |
| *Crocodylus moreletii* | +3 | −5 | −17 |
| *Crocodylus niloticus* | −1 | −5 | −17 |
| *Melanosuchus niger* | −26 | −16 | −20 |
| *Osteolaemus tetraspis* | +31 | +25 | +6 |

## What was tested

- **Data** — [Macaulay et al. (2023)](https://doi.org/10.1038/s41467-023-37317-y) list, for each body region of 50 individuals, the volume of the convex hull round the bones and the volume of the skin surface from CT. There are 33 birds, 7 crocodilians and 10 lepidosaurs, which are nine squamates and the tuatara. Only the three volume tables and the tree in the supplementary code archive are read.
- **Rules** — Five ways to turn a hull volume into a body volume, and the hull alone as the baseline. *Median ratio* is the first alligator study's rule. *Mean ratio* is the recipe of MuSkeMo's arithmetic presets. *Log fit* is a straight line of log skin volume on log hull volume by ordinary least squares, which the authors' script fits and MuSkeMo's logarithmic presets use. *Tree log fit* is the script's tree-aware model, the same line fitted along the authors' dated tree with Pagel's λ. A fifth rule, the median ratio never allowed under one, is the first study's choice for the head.
- **Hold-outs** — *Each left out in turn* estimates one animal from the other members of its group. *Unseen* estimates every animal of one group from another group only. The results file has twelve such pairings. A rule needs at least four donors.
- **Whole body** — The sum of the regions with each limb region counted twice. Birds have no tail region in the table, so the whole body is also given without the tail, which is the only version that compares across all groups.

## Whole body

| Test animals and donors | n | Donors | Plain hull, signed | Median ratio, signed | Median ratio, absolute | Mean ratio, absolute | Log fit, absolute | Tree log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Birds from birds, each left out in turn | 31 | 30 | −33 (−54 to −7) | +1 (−34 to +42) | 10 (1 to 42) | 9 (0 to 51) | 11 (1 to 41) | 12 (1 to 43) |
| Crocodilians from crocodilians, each left out in turn | 6 | 5 | −40 (−43 to −24) | −5 (−16 to +25) | 7 (1 to 25) | 5 (2 to 29) | 7 (2 to 24) | 4 (0 to 25) |
| Lepidosaurs from lepidosaurs, each left out in turn | 10 | 9 | −28 (−44 to +4) | −1 (−19 to +45) | 16 (7 to 45) | 15 (4 to 45) | 16 (2 to 43) | 15 (2 to 40) |
| Crocodilians from crocodilians and lepidosaurs, each left out in turn | 6 | 15 | −40 (−43 to −24) | −10 (−19 to +17) | 11 (5 to 19) | 10 (3 to 19) | 9 (1 to 21) | 9 (1 to 17) |
| Lepidosaurs from crocodilians and lepidosaurs, each left out in turn | 10 | 15 | −28 (−44 to +4) | +6 (−12 to +47) | 12 (1 to 47) | 12 (1 to 51) | 15 (0 to 41) | 15 (1 to 41) |
| Crocodilians from birds, unseen | 6 | 31 | −40 (−43 to −24) | −15 (−20 to +6) | 15 (6 to 20) | 12 (8 to 16) | 13 (9 to 15) | 12 (9 to 17) |
| Birds from crocodilians, unseen | 31 | 6 | −33 (−54 to −7) | +31 (−17 to +96) | 31 (1 to 96) | 33 (2 to 102) | 25 (1 to 109) | 26 (1 to 152) |
| Birds from crocodilians and lepidosaurs, unseen | 31 | 16 | −33 (−54 to −7) | +19 (−24 to +86) | 20 (1 to 86) | 23 (1 to 92) | 22 (0 to 98) | 22 (0 to 96) |
| Crocodilians from lepidosaurs, unseen | 6 | 10 | −40 (−43 to −24) | −14 (−22 to +12) | 14 (8 to 22) | 14 (6 to 21) | 13 (7 to 19) | 13 (7 to 19) |
| Lepidosaurs from crocodilians, unseen | 10 | 6 | −28 (−44 to +4) | +13 (−7 to +54) | 13 (4 to 54) | 15 (2 to 60) | 13 (3 to 30) | 13 (6 to 32) |
| Lepidosaurs from birds, unseen | 10 | 31 | −28 (−44 to +4) | +2 (−17 to +40) | 13 (1 to 40) | 12 (5 to 47) | 13 (3 to 41) | 13 (6 to 48) |
| Birds from lepidosaurs, unseen | 31 | 10 | −33 (−54 to −7) | +13 (−28 to +78) | 14 (2 to 78) | 17 (0 to 85) | 15 (1 to 86) | 15 (1 to 85) |

With the tail, for the animals and donors that have one:

| Test animals and donors | n | Donors | Plain hull, signed | Median ratio, signed | Median ratio, absolute | Mean ratio, absolute | Log fit, absolute | Tree log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crocodilians from crocodilians, each left out in turn | 6 | 5 | −47 (−55 to −30) | +1 (−26 to +31) | 9 (1 to 31) | 8 (2 to 37) | 12 (1 to 32) | 13 (3 to 34) |
| Lepidosaurs from lepidosaurs, each left out in turn | 8 | 7 | −29 (−46 to −16) | +5 (−22 to +49) | 21 (9 to 49) | 18 (2 to 67) | 15 (7 to 21) | 15 (7 to 21) |
| Crocodilians from crocodilians and lepidosaurs, each left out in turn | 6 | 14 | −47 (−55 to −30) | −9 (−29 to +18) | 14 (4 to 29) | 10 (1 to 27) | 13 (3 to 30) | 13 (6 to 36) |
| Lepidosaurs from crocodilians and lepidosaurs, each left out in turn | 8 | 14 | −29 (−46 to −16) | +13 (−12 to +64) | 18 (3 to 64) | 18 (5 to 79) | 22 (1 to 66) | 22 (1 to 60) |
| Crocodilians from lepidosaurs, unseen | 6 | 8 | −47 (−55 to −30) | −16 (−34 to +9) | 16 (9 to 34) | 14 (5 to 30) | 26 (2 to 42) | 26 (2 to 42) |
| Lepidosaurs from crocodilians, unseen | 8 | 6 | −29 (−46 to −16) | +21 (−6 to +74) | 21 (3 to 74) | 26 (0 to 93) | 19 (3 to 80) | 21 (0 to 81) |

The choice of donors matters far more than the choice of rule. Without the tail the four rules differ by one to three points in eleven of the twelve rows and by eight in the twelfth. Between rows the error doubles or triples. The mean runs high where a few animals have large ratios: within birds it overestimates the whole body by 6% for the middle animal, against 1% for the median. The tree log fit is not consistently better or worse than the plain median on held-out animals.

The whole body looks better than its parts because the torso is half or more of the volume, and the torso is the region the method predicts best. The torso is 63% of the middle bird. It is 65% of the middle crocodilian with the tail left out, as in the table above, and 50% with the tail.

## By region, within a group

Torso is predicted well in every group: 17% for the middle bird, 7% for the middle crocodilian and 11% for the middle lepidosaur. Heads are good in birds at 9% and poor in crocodilians at 29%. Tails are poor, 35% in crocodilians and 54% in lepidosaurs. Feet are poor in every group, 28% to 55%. Even where the middle animal is close, single animals are far off: one bird's neck comes out 466% too large and one crocodilian's foot 304% too large.

| Region | n | Plain hull, signed | Plain hull, absolute | Median ratio, signed | Median ratio, absolute | Log fit, signed | Log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body, no tail | 31 | −33 (−54 to −7) | 33 (7 to 54) | +1 (−34 to +42) | 10 (1 to 42) | +2 (−33 to +41) | 11 (1 to 41) |
| Head | 33 | −1 (−45 to +40) | 9 (1 to 45) | +1 (−45 to +42) | 9 (1 to 45) | 0 (−46 to +38) | 7 (0 to 46) |
| Neck | 33 | −70 (−89 to +71) | 70 (33 to 89) | −1 (−63 to +466) | 27 (1 to 466) | +5 (−59 to +340) | 38 (3 to 340) |
| Torso | 33 | −28 (−54 to −3) | 28 (3 to 54) | +1 (−38 to +36) | 17 (1 to 38) | −3 (−39 to +40) | 15 (2 to 40) |
| Upper arm | 33 | −42 (−83 to +45) | 45 (10 to 83) | +2 (−72 to +160) | 31 (2 to 160) | +2 (−73 to +148) | 28 (2 to 148) |
| Forearm | 33 | −37 (−70 to +65) | 39 (1 to 70) | 0 (−53 to +166) | 28 (0 to 166) | +4 (−56 to +165) | 26 (0 to 165) |
| Hand | 33 | −10 (−79 to +108) | 38 (2 to 108) | −1 (−77 to +133) | 36 (1 to 133) | +3 (−77 to +145) | 37 (0 to 145) |
| Thigh | 31 | −74 (−91 to −41) | 74 (41 to 91) | 0 (−67 to +129) | 32 (0 to 129) | +7 (−65 to +139) | 39 (0 to 139) |
| Shank | 33 | −39 (−72 to +15) | 39 (8 to 72) | +2 (−55 to +93) | 22 (2 to 93) | 0 (−55 to +94) | 22 (0 to 94) |
| Metatarsus | 33 | +32 (−44 to +101) | 33 (0 to 101) | 0 (−57 to +54) | 19 (0 to 57) | −1 (−50 to +47) | 17 (0 to 50) |
| Foot | 33 | −36 (−74 to +50) | 37 (3 to 74) | 0 (−59 to +136) | 28 (0 to 136) | +2 (−60 to +155) | 30 (1 to 155) |

| Region | n | Plain hull, signed | Plain hull, absolute | Median ratio, signed | Median ratio, absolute | Log fit, signed | Log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body | 6 | −47 (−55 to −30) | 47 (30 to 55) | +1 (−26 to +31) | 9 (1 to 31) | +3 (−27 to +32) | 12 (1 to 32) |
| Whole body, no tail | 6 | −40 (−43 to −24) | 40 (24 to 43) | −5 (−16 to +25) | 7 (1 to 25) | −3 (−15 to +24) | 7 (2 to 24) |
| Head | 7 | +2 (−53 to +42) | 22 (2 to 53) | +7 (−55 to +51) | 29 (7 to 55) | +28 (−52 to +78) | 46 (3 to 78) |
| Neck | 7 | −86 (−91 to −82) | 86 (82 to 91) | +6 (−37 to +43) | 28 (6 to 43) | +14 (−46 to +34) | 32 (14 to 46) |
| Torso | 7 | −26 (−33 to −12) | 26 (12 to 33) | −1 (−11 to +21) | 7 (1 to 21) | −4 (−9 to +18) | 5 (3 to 18) |
| Tail | 7 | −68 (−83 to −58) | 68 (58 to 83) | +16 (−48 to +57) | 35 (16 to 57) | +18 (−67 to +68) | 35 (15 to 68) |
| Upper arm | 7 | −72 (−80 to −66) | 72 (66 to 80) | −4 (−33 to +27) | 25 (4 to 33) | +1 (−35 to +32) | 25 (1 to 35) |
| Forearm | 7 | −64 (−74 to −39) | 64 (39 to 74) | −3 (−31 to +73) | 10 (3 to 73) | −1 (−35 to +60) | 27 (1 to 60) |
| Hand | 6 | −81 (−85 to −68) | 81 (68 to 85) | +1 (−26 to +76) | 21 (13 to 76) | −14 (−51 to +65) | 44 (5 to 65) |
| Thigh | 7 | −79 (−86 to −75) | 79 (75 to 86) | +4 (−34 to +30) | 30 (4 to 34) | +9 (−40 to +38) | 33 (9 to 40) |
| Shank | 7 | −67 (−83 to −52) | 67 (52 to 83) | −6 (−51 to +48) | 15 (6 to 51) | +6 (−50 to +51) | 32 (1 to 51) |
| Metatarsus | 7 | −68 (−90 to −37) | 68 (37 to 90) | +20 (−69 to +145) | 40 (20 to 145) | +28 (−71 to +221) | 48 (28 to 221) |
| Foot | 7 | −68 (−83 to +24) | 68 (16 to 83) | −12 (−55 to +304) | 55 (12 to 304) | −3 (−78 to +230) | 78 (3 to 230) |

| Region | n | Plain hull, signed | Plain hull, absolute | Median ratio, signed | Median ratio, absolute | Log fit, signed | Log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body | 8 | −29 (−46 to −16) | 29 (16 to 46) | +5 (−22 to +49) | 21 (9 to 49) | +11 (−21 to +17) | 15 (7 to 21) |
| Whole body, no tail | 10 | −28 (−44 to +4) | 28 (4 to 44) | −1 (−19 to +45) | 16 (7 to 45) | −2 (−30 to +43) | 16 (2 to 43) |
| Head | 10 | −22 (−35 to −3) | 22 (3 to 35) | +1 (−21 to +33) | 16 (11 to 33) | 0 (−19 to +28) | 14 (6 to 28) |
| Neck | 10 | −88 (−94 to −81) | 88 (81 to 94) | +1 (−56 to +68) | 19 (10 to 68) | +2 (−55 to +67) | 20 (0 to 67) |
| Torso | 10 | −12 (−31 to +28) | 17 (4 to 31) | 0 (−24 to +51) | 11 (7 to 51) | −2 (−37 to +51) | 9 (1 to 51) |
| Tail | 8 | −57 (−89 to +18) | 57 (18 to 89) | 0 (−75 to +184) | 54 (7 to 184) | +1 (−65 to +243) | 23 (3 to 243) |
| Upper arm | 10 | −51 (−71 to −13) | 51 (13 to 71) | 0 (−41 to +76) | 28 (0 to 76) | +8 (−53 to +106) | 30 (6 to 106) |
| Forearm | 10 | −68 (−75 to −36) | 68 (36 to 75) | 0 (−23 to +102) | 19 (2 to 102) | −8 (−40 to +80) | 26 (5 to 80) |
| Hand | 10 | −63 (−73 to −53) | 63 (53 to 73) | 0 (−29 to +28) | 17 (3 to 29) | +3 (−32 to +41) | 16 (2 to 41) |
| Thigh | 10 | −80 (−88 to −66) | 80 (66 to 88) | 0 (−38 to +72) | 14 (1 to 72) | −7 (−39 to +57) | 23 (5 to 57) |
| Shank | 10 | −56 (−65 to −41) | 56 (41 to 65) | 0 (−21 to +37) | 6 (2 to 37) | −3 (−25 to +36) | 6 (1 to 36) |
| Metatarsus | 10 | −66 (−77 to −46) | 66 (46 to 77) | +2 (−38 to +76) | 31 (17 to 76) | −5 (−31 to +51) | 23 (5 to 51) |
| Foot | 10 | −46 (−73 to −27) | 46 (27 to 73) | +4 (−55 to +57) | 43 (24 to 57) | +14 (−62 to +63) | 41 (3 to 63) |

## By region, between birds and crocodilians

This is the test nearest to the question the project asks, since every living archosaur is a bird or a crocodilian and a non-avian dinosaur is neither. Torso and head carry over in both directions. The other regions hold soft tissue that differs between the groups. A crocodilian's neck is 7.3 times its hull and a bird's 3.3 times. For the hand the factors are 5.2 and 1.1, and for the metatarsus 3.1 and 0.8.

Bird factors therefore leave the neck and every limb region of the middle crocodilian too small, the hand by 79% and the metatarsus by 76%. For the metatarsus and the head the plain hull is closer.

| Region | n | Plain hull, signed | Plain hull, absolute | Median ratio, signed | Median ratio, absolute | Log fit, signed | Log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body, no tail | 6 | −40 (−43 to −24) | 40 (24 to 43) | −15 (−20 to +6) | 15 (6 to 20) | −13 (−15 to +9) | 13 (9 to 15) |
| Head | 7 | +2 (−53 to +42) | 22 (2 to 53) | +3 (−53 to +43) | 23 (3 to 53) | −7 (−56 to +32) | 17 (2 to 56) |
| Neck | 7 | −86 (−91 to −82) | 86 (82 to 91) | −54 (−69 to −42) | 54 (42 to 69) | −66 (−79 to −46) | 66 (46 to 79) |
| Torso | 7 | −26 (−33 to −12) | 26 (12 to 33) | +2 (−7 to +22) | 7 (1 to 22) | +7 (+2 to +29) | 7 (2 to 29) |
| Upper arm | 7 | −72 (−80 to −66) | 72 (66 to 80) | −52 (−65 to −42) | 52 (42 to 65) | −54 (−68 to −40) | 54 (40 to 68) |
| Forearm | 7 | −64 (−74 to −39) | 64 (39 to 74) | −43 (−59 to −3) | 43 (3 to 59) | −46 (−62 to +1) | 46 (1 to 62) |
| Hand | 6 | −81 (−85 to −68) | 81 (68 to 85) | −79 (−83 to −65) | 79 (65 to 83) | −78 (−82 to −64) | 78 (64 to 82) |
| Thigh | 7 | −79 (−86 to −75) | 79 (75 to 86) | −21 (−46 to −5) | 21 (5 to 46) | −21 (−48 to −4) | 21 (4 to 48) |
| Shank | 7 | −67 (−83 to −52) | 67 (52 to 83) | −47 (−72 to −22) | 47 (22 to 72) | −44 (−70 to −19) | 44 (19 to 70) |
| Metatarsus | 7 | −68 (−90 to −37) | 68 (37 to 90) | −76 (−92 to −52) | 76 (52 to 92) | −78 (−92 to −51) | 78 (51 to 92) |
| Foot | 7 | −68 (−83 to +24) | 68 (16 to 83) | −50 (−73 to +94) | 54 (26 to 94) | −49 (−72 to +97) | 53 (24 to 97) |

Crocodilian factors make the neck and every limb region of the middle bird too large, the hand by 368% and the metatarsus by 311%. In seven of the ten regions the plain hull is closer.

| Region | n | Plain hull, signed | Plain hull, absolute | Median ratio, signed | Median ratio, absolute | Log fit, signed | Log fit, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body, no tail | 31 | −33 (−54 to −7) | 33 (7 to 54) | +31 (−17 to +96) | 31 (1 to 96) | +25 (−34 to +109) | 25 (1 to 109) |
| Head | 33 | −1 (−45 to +40) | 9 (1 to 45) | −3 (−46 to +37) | 8 (0 to 46) | +28 (−31 to +66) | 28 (3 to 66) |
| Neck | 33 | −70 (−89 to +71) | 70 (33 to 89) | +119 (−18 to +1139) | 119 (7 to 1139) | +88 (−43 to +1640) | 88 (4 to 1640) |
| Torso | 33 | −28 (−54 to −3) | 28 (3 to 54) | −2 (−38 to +31) | 14 (1 to 38) | −16 (−51 to +18) | 18 (1 to 51) |
| Upper arm | 33 | −42 (−83 to +45) | 45 (10 to 83) | +108 (−39 to +422) | 108 (10 to 422) | +98 (−40 to +425) | 98 (4 to 425) |
| Forearm | 33 | −37 (−70 to +65) | 39 (1 to 70) | +77 (−16 to +364) | 77 (8 to 364) | +28 (−50 to +385) | 41 (4 to 385) |
| Hand | 33 | −10 (−79 to +108) | 38 (2 to 108) | +368 (+10 to +980) | 368 (10 to 980) | +323 (−2 to +867) | 323 (2 to 867) |
| Thigh | 31 | −74 (−91 to −41) | 74 (41 to 91) | +27 (−57 to +183) | 45 (1 to 183) | +25 (−60 to +191) | 48 (1 to 191) |
| Shank | 33 | −39 (−72 to +15) | 39 (8 to 72) | +88 (−15 to +253) | 88 (15 to 253) | +56 (−54 to +300) | 56 (0 to 300) |
| Metatarsus | 33 | +32 (−44 to +101) | 33 (0 to 101) | +311 (+76 to +529) | 311 (76 to 529) | +348 (+9 to +755) | 348 (9 to 755) |
| Foot | 33 | −36 (−74 to +50) | 37 (3 to 74) | +99 (−19 to +369) | 99 (7 to 369) | +29 (−90 to +564) | 36 (1 to 564) |

The whole-body errors of the two directions, 15% too small and 31% too large for the middle animal and from 20% too small to 96% too large across all animals, are what this table can say about an animal outside both groups. Whether that is too wide to tell a lean body from a bulky one is the stop condition of the [roadmap](../../ROADMAP.md)'s body-from-bones milestone. The [Tyrannosaurus estimate](tyrannosaurus/README.md) judges it: too wide.

## Compared with MuSkeMo's presets

[MuSkeMo 0.9.86](https://github.com/PashavanBijlert/MuSkeMo) ships whole-body expansion presets credited to the same paper. The presets file was read as text. The add-on was not run or changed. Every shipped number is reproduced from the table to the three decimals shipped, which shows where each preset comes from.

| Preset | Recipe that gives it | Largest gap |
| --- | --- | ---: |
| Bird | mean ratio of the 33 birds: head, neck, torso, upper arm, forearm, hand, thigh, shank, metatarsus, foot | 0.0005 |
| Non-Avian Sauropsid | mean ratio of the 17 non-avian sauropsids: head, neck, torso, tail, upper arm, forearm, hand, thigh, shank, metatarsus, foot | 0.0005 |
| Average (Bird and Non-Avian Sauropsid) | mean of those two means: head, neck, torso, upper arm, forearm, hand, thigh, shank, metatarsus, foot; mean ratio of the 17 non-avian sauropsids: tail | 0.0004 |
| Mixed (Bird and Non-Avian Sauropsid) | mean of those two means: head, torso, upper arm, forearm, hand, thigh; mean ratio of the 33 birds: neck, shank, metatarsus, foot; mean ratio of the 17 non-avian sauropsids: tail | 0.0005 |
| Logarithmic Bird | log fit to the 32 birds in the authors' tree: head, neck, torso, upper arm, forearm, hand, thigh, shank, metatarsus, foot | 0.0005 |
| Logarithmic Non-Avian Sauropsid | log fit to the 17 non-avian sauropsids: head, neck, torso, tail, upper arm, forearm, hand, thigh, shank, metatarsus, foot | 0.0005 |

So the arithmetic presets are means of this table and the logarithmic presets are its ordinary least squares lines. None uses the tree. The bird line uses the 32 birds on the authors' tree and leaves out the Leghorn.

| Region | Median of 7 crocodilians | Median of 17 non-avian sauropsids | Median of 33 birds | Preset: Bird | Preset: Non-Avian Sauropsid | Preset: Average (Bird and Non-Avian Sauropsid) | Preset: Mixed (Bird and Non-Avian Sauropsid) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 0.98 | 1.19 | 1.01 | 1.01 | 1.27 | 1.14 | 1.14 |
| Neck | 7.26 | 7.79 | 3.31 | 3.83 | 8.65 | 6.24 | 3.83 |
| Torso | 1.36 | 1.24 | 1.38 | 1.44 | 1.22 | 1.33 | 1.33 |
| Tail | 3.13 | 2.92 | – | – | 3.37 | 3.37 | 3.37 |
| Upper arm | 3.60 | 2.96 | 1.73 | 1.97 | 2.85 | 2.41 | 2.41 |
| Forearm | 2.82 | 2.88 | 1.59 | 1.74 | 2.87 | 2.30 | 2.30 |
| Hand | 5.18 | 3.15 | 1.11 | 1.30 | 3.56 | 2.43 | 2.43 |
| Thigh | 4.79 | 5.01 | 3.78 | 4.54 | 5.10 | 4.82 | 4.82 |
| Shank | 3.07 | 2.31 | 1.63 | 1.73 | 2.65 | 2.19 | 1.73 |
| Metatarsus | 3.12 | 3.12 | 0.76 | 0.79 | 3.49 | 2.14 | 0.79 |
| Foot | 3.12 | 2.16 | 1.57 | 1.72 | 2.55 | 2.13 | 1.72 |

The project's own factors do no better than the published ones. On crocodilians, the median of the other crocodilians, the preset's recipe refitted without the test animal, and the shipped preset are within three points of each other for the whole body and trade places region by region. With six animals these are not distinguishable. The same holds for birds. **Use the published presets. There is no case here for the project keeping factors of its own.**

| Region | n | Median of the other crocodilians, signed | Median of the other crocodilians, absolute | Preset's recipe without the test animal, signed | Preset's recipe without the test animal, absolute | Shipped preset, fitted with it, signed | Shipped preset, fitted with it, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole body | 6 | +1 | 9 (1 to 31) | −4 | 10 (1 to 27) | −4 | 9 (1 to 25) |
| Whole body, no tail | 6 | −5 | 7 (1 to 25) | −9 | 10 (3 to 19) | −9 | 10 (3 to 18) |
| Head | 7 | +7 | 29 (7 to 55) | +31 | 36 (11 to 85) | +29 | 34 (10 to 80) |
| Neck | 7 | +6 | 28 (6 to 43) | +20 | 22 (5 to 54) | +19 | 20 (4 to 51) |
| Torso | 7 | −1 | 7 (1 to 21) | −11 | 11 (2 to 19) | −10 | 10 (2 to 18) |
| Tail | 7 | +16 | 35 (16 to 57) | +8 | 25 (8 to 45) | +7 | 23 (7 to 42) |
| Upper arm | 7 | −4 | 25 (4 to 33) | −22 | 22 (4 to 44) | −21 | 21 (4 to 42) |
| Forearm | 7 | −3 | 10 (3 to 73) | +2 | 10 (1 to 80) | +2 | 10 (1 to 75) |
| Hand | 6 | +1 | 21 (13 to 76) | −33 | 33 (14 to 48) | −31 | 31 (13 to 45) |
| Thigh | 7 | +4 | 30 (4 to 34) | +7 | 25 (7 to 30) | +6 | 24 (6 to 28) |
| Shank | 7 | −6 | 15 (6 to 51) | −14 | 19 (1 to 58) | −14 | 18 (1 to 55) |
| Metatarsus | 7 | +20 | 40 (20 to 145) | +13 | 33 (13 to 130) | +12 | 31 (12 to 122) |
| Foot | 7 | −12 | 55 (12 to 304) | −19 | 49 (19 to 230) | −18 | 46 (18 to 216) |

Which preset to use for an animal outside both groups the table cannot say. The Bird and Non-Avian presets were each scored below on animals they had not seen, and those rows repeat the cross-group result above. The Average and Mixed presets were fitted to both groups, so every score they get here is on animals they had already seen, and no living archosaur is left to test them on.

| Preset | Applied to | Fitted to them | Scored on | n | Signed | Absolute |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Bird | Birds | yes | whole body, no tail | 31 | +6 (−28 to +50) | 9 (0 to 50) |
| Bird | Crocodilians | no | whole body, no tail | 6 | −11 (−16 to +12) | 12 (8 to 16) |
| Bird | Lepidosaurs | no | whole body, no tail | 10 | +8 (−13 to +47) | 12 (5 to 47) |
| Non-Avian Sauropsid | Birds | no | whole body, no tail | 31 | +23 (−22 to +92) | 23 (1 to 92) |
| Non-Avian Sauropsid | Crocodilians | yes | whole body | 6 | −4 (−25 to +23) | 9 (1 to 25) |
| Non-Avian Sauropsid | Lepidosaurs | yes | whole body | 8 | +15 (−8 to +74) | 17 (5 to 74) |
| Average (Bird and Non-Avian Sauropsid) | Birds | yes | whole body, no tail | 31 | +14 (−25 to +71) | 16 (0 to 71) |
| Average (Bird and Non-Avian Sauropsid) | Crocodilians | yes | whole body | 6 | −6 (−25 to +20) | 10 (1 to 25) |
| Average (Bird and Non-Avian Sauropsid) | Lepidosaurs | yes | whole body | 8 | +17 (−8 to +72) | 18 (6 to 72) |
| Mixed (Bird and Non-Avian Sauropsid) | Birds | yes | whole body, no tail | 31 | +4 (−30 to +56) | 11 (0 to 56) |
| Mixed (Bird and Non-Avian Sauropsid) | Crocodilians | yes | whole body | 6 | −10 (−27 to +15) | 13 (5 to 27) |
| Mixed (Bird and Non-Avian Sauropsid) | Lepidosaurs | yes | whole body | 8 | +15 (−10 to +68) | 18 (4 to 68) |
| Logarithmic Bird | Birds | yes | whole body, no tail | 31 | +2 (−31 to +40) | 10 (2 to 40) |
| Logarithmic Bird | Crocodilians | no | whole body, no tail | 6 | −12 (−15 to +9) | 12 (9 to 15) |
| Logarithmic Bird | Lepidosaurs | no | whole body, no tail | 10 | +5 (−16 to +42) | 13 (3 to 42) |
| Logarithmic Non-Avian Sauropsid | Birds | no | whole body, no tail | 31 | +20 (−30 to +98) | 22 (0 to 98) |
| Logarithmic Non-Avian Sauropsid | Crocodilians | yes | whole body | 6 | −7 (−25 to +18) | 12 (3 to 25) |
| Logarithmic Non-Avian Sauropsid | Lepidosaurs | yes | whole body | 8 | +8 (−19 to +58) | 18 (1 to 58) |

Two properties of the add-on matter when its presets are applied. It expands each hull object by its own factor, so a body cut into more or fewer pieces than the paper's regions is not the case the factors were fitted to. Its logarithmic mode expects cubic metres and is labelled experimental.

## Does the ratio change with size?

The table spans 4.4 powers of ten in body volume, from a 4.5 mL hummingbird to a 118 L ostrich. The crocodilians are small individuals, 4.3 L to 90 L.

| Group | n | Head, neck and torso, litres | Powers of ten spanned | Whole-body ratio per tenfold size, % | Regions whose interval excludes no change, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Birds | 31 | 0.0042 to 84 | 4.3 | +7 (−1 to +16) | neck −21, metatarsus −12 |
| Crocodilians | 6 | 1.4 to 55 | 1.3 | +14 (−14 to +53) | shank +65 |
| Lepidosaurs | 10 | 0.027 to 40 | 3.2 | +8 (−8 to +28) | metatarsus +22 |

No group shows a clear trend in the whole-body ratio. Every interval includes no change. The intervals are wide all the same, above all for crocodilians with six animals over 1.3 powers of ten. A few regions do trend: the bird neck and metatarsus ratios fall with size, and the crocodilian shank and lepidosaur metatarsus ratios rise.

A body of several cubic metres, which at the density of water is several tonnes, lies one to two powers of ten beyond the largest animal in the table. The last column carries each group's own trend across that gap, at both ends of its interval, to show how much room the data leave.

| Group | Largest whole body, litres | Body, m³ | Times larger | Powers of ten beyond | Ratio multiplier across the gap, if the group's trend held |
| --- | ---: | ---: | ---: | ---: | ---: |
| Birds | 118 | 1 | 8 | 0.9 | 0.99 to 1.14 |
| Birds | 118 | 5 | 42 | 1.6 | 0.99 to 1.27 |
| Birds | 118 | 10 | 84 | 1.9 | 0.99 to 1.32 |
| Crocodilians | 90.2 | 1 | 11 | 1.0 | 0.85 to 1.56 |
| Crocodilians | 90.2 | 5 | 55 | 1.7 | 0.76 to 2.10 |
| Crocodilians | 90.2 | 10 | 111 | 2.0 | 0.73 to 2.38 |

The data therefore cannot rule out a whole-body ratio at that size a quarter lower than the crocodilians' here, or more than twice as high, and cannot show that it stays the same. No number for a dinosaur is offered.

## Limits

- **Relatives flatter the test.** With one animal left out, its relatives stay among the donors. On the authors' tree, whose branch lengths fit millions of years, the middle crocodilian's nearest donor parted from it 12 units ago, and three of the seven are species of *Crocodylus*. The middle bird's nearest donor is 78 units away. Birds and crocodilians are 237 units apart. The Leghorn and the red junglefowl are one species and each is a donor for the other.
- **Small groups.** Six or seven crocodilians and eight to ten lepidosaurs. Each animal is one individual. A median of six is not a stable number, and the ranges are the least and greatest of what was seen, not intervals.
- **Volume is not shape.** A region with the right volume can have the wrong outline, and a whole body with the right volume can hide regions that are far off, as the limbs are here. The first alligator study found the torso right in volume and different in contour.
- **Factors belong to the paper's regions.** Each factor is tied to how the hull was cut. The paper wraps the whole tail in one hull, 229.2 mL for the alligator, where the two published tail hull files sum to 183.6 mL. A skeleton divided differently needs factors fitted to that division.
- **The tree fit is this study's own.** It follows the model in the authors' R script, which was read and not run. It was not checked against their output. It keeps λ between 0 and 1, which the routine their script calls does not require.
- **Trend intervals are too narrow.** They treat related animals as independent.
- **Pose, age and sex were not examined.** The table does not give them.

## What the table leaves unclear

- **Units** — None are stated. Cubic metres are inferred. Read as cubic metres, the alligator's listed volumes agree within 0.4% with this project's own measurements of the published meshes, which are in cubic millimetres. Body mass over listed skin volume for the birds has a median of 950, which fits kilograms and cubic metres for a body a little lighter than water. It ranges from 531 to 1,377, so the masses are probably not those of the scanned individuals.
- **One side or two** — Limb regions are one side. The alligator's listed thigh is the volume of the one right thigh mesh. The table's own whole-body totals equal the axial regions plus twice the limbs for 46 of 47 skin totals and 44 of 47 hull totals.
- **Totals that disagree with their parts** — Clark's grebe has a skin total 13% above its listed parts and a hull total 1% above. Its thigh cell is empty, so the totals seem to include a thigh the table does not list. The mallard's hull total is 2% above its parts. Morelet's crocodile has a hull total 16 times smaller than its parts. No total column is used here.
- **Missing cells** — Thigh for the mallard and Clark's grebe, hand for the spectacled caiman, tail for the chameleon and the Komodo dragon. An animal missing a region has no whole body that includes it.
- **Bird tails** — Birds have no tail region. Whether the bird torso includes the tail was not established.
- **Naming** — The two group tables spell the total columns differently. The combined table repeats the two group tables exactly and has no tail columns. Many cells carry three significant figures.
- **A row the script drops and the presets keep** — The authors' script leaves rows out of some models by number. Read in the tree's order, those numbers are the animals with a missing cell, and one more: the kingfisher, left out of the foot models although the table lists its foot. The shipped bird line for the foot matches a fit that keeps it.

## Reproduce

Python 3.12 or newer with the NumPy pinned in `tools/gator/requirements.txt`. No Blender. The archive is the supplementary code file linked from the [first alligator study](../alligator/README.md), saved as below. The tool checks its SHA-256, `1dbeddb75c0af886e9a319e186148f6a67f06886e0e164d025d76af73e4b4a26`, reads it in memory and unpacks nothing. It parses the add-on's presets file as text.

```sh
archive=build/alligator/scripts.zip
addon="$HOME/Library/Application Support/Blender/5.2/scripts/addons/MuSkeMo"
python -I tools/bodyvolume/holdout.py "$archive" --muskemo "$addon"
python -I tools/bodyvolume/holdout.py "$archive" --muskemo "$addon" --tables
python -m unittest tests.test_bodyvolume -v
```

The first command writes `results.json` and `error-by-region.svg` beside this file. The second also prints every table above. Without `--muskemo` the preset comparison is left out. The tests use made-up animals and need neither the archive nor the add-on.

**Checks** — The archive's checksum matched. The first study's six-donor factors were reproduced from the table with a largest difference of zero, and its alligator total came to −13.13% from the table against −13.14% from the meshes. Every shipped MuSkeMo preset was reproduced to within 0.0005. Two runs gave byte-identical `results.json` and chart, and so did Python 3.12 and 3.13. The 45 unit tests passed and fail when the hold-out, the limb count, the checksum or the rounding is broken on purpose. `ruff` and `mypy --strict` reported nothing for `tools/bodyvolume`. Not done: MuSkeMo was not run, the tree fit was not compared with the authors' R output, and no one outside the project has reviewed the method or the wording. Specialist review is pending.

**Credit** — Derived from the volume tables and tree of Macaulay et al., 2023, [University of Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164) and [Nature Communications](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes are the held-out estimates, error summaries, size trends, chart and tables. No table is copied here. The presets compared are those shipped in [MuSkeMo 0.9.86](https://github.com/PashavanBijlert/MuSkeMo) by Pasha van Bijlert, described in the [MuSkeMo preprint](https://doi.org/10.1101/2024.12.10.627828).
