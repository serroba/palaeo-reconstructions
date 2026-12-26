# Refit V7 · The refitted adult's weights shared across the folds its poses make

26 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [Tenth refit: knees found again for the deeper belly](../refit-v10/README.md) · [Ninth refit: the belly brought down over its bones](../refit-v9/README.md) · [Eighth refit: knees turned out beside the body](../refit-v8/README.md) · [The eighth refit's animal written as a glTF file](../refit-export-v1/README.md) · [Sixth refit: the folds parted at rest](../refit-v6/README.md) · [In motion: where the refits' skin passed through itself](../refit-motion-v1/README.md) · [Fifth refit: thighs seated on the hips](../refit-v5/README.md) · [Fourth refit: neck, tail and hips one by one](../refit-v4/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [sixth refit](../refit-v6/README.md) parted the folds beside the limbs for the rest pose, and ended on what that could not do: running and in the attack a thigh still goes into the belly, because a pose folds the skin again. Which of those crossings does the skin make and which the pose, and can the first kind be stopped in every pose without changing the animal at rest?

**Result** — The crossings sort into two kinds, and the first can be stopped. Two sheets of one fold lie a hand apart at rest and are held by different bones. They cross when one bone takes its sheet and leaves the other. Held nearly alike, they move together and seldom cross. The second kind is a knee drawn up against the flank: parts that lie most of a metre apart at rest. Weights cannot part those, and they are left as they were.

1. **A limb through the body is one of two things, and where its triangles lie at rest tells which.** Over the 389 frames the sixth refit's skin has 8,450 crossing pairs with one triangle on a limb and the other on the body. In 3,609 the two triangles lie within 0.15 m of each other at rest: two sheets of one fold. In 4,841 they lie farther apart, 3,320 of them over 0.6 m: a knee against the flank. Few lie between, 190 at 0.15 to 0.2 m.
2. **The meetings are nearly all in the attack and the run.** Idle has 0, the walk 31, the run 612 and the attack 4,198. The folds are in every clip: 291, 1,245, 768 and 1,305.
3. **There are two folds, and each takes its own reach.** The hips have 193 seeds from 3,314 pairs: 2,616 of the left thigh with the trunk and 698 of the right. A mean over 0.15 m leaves 2,085 of them, over 0.20 m 860 and over 0.25 m 819, less than a tenth fewer, so the hips take 0.20 m. Between the neck and the upper arms are 39 seeds from 295 pairs, and 0.15 m leaves none.
4. **With the weights shared the sheets of a fold seldom cross.** Such pairs fall from 3,601 over the 389 frames to 860. Standing idle none is left in any frame. Walking there are 0.1 a frame where there were 17.1, and 69 of the 72 frames have none. Running there are 2.0 for 26.5, and in the attack 8.3 for 13.7: 793 of the 860 that are left are in the attack.
5. **Every pair counted, it crosses itself less than the sixth refit in 380 of the 389 frames.** It has 67.7 pairs a frame, the sixth refit 83.4 and the artist's animal 80.3. Walking it averages 64.2 for 85.4, and its worst frame has 88 pairs where the sixth refit's had 176 and the artist's 136. It has more pairs than the sixth refit in 6 frames, 4 of the walk and 2 of the run, and no more than the artist's own animal in 336, where the sixth refit had no more in 301.
6. **The knee against the flank is as it was.** Pairs between parts that lie apart at rest number 4,730 over the frames, for 4,841. In the attack there are 44.2 a frame for 43.7, and 120 at most for 115. The skin holds up to 24.8 litres twice there, where the sixth refit's holds 30.1 and the artist's 7.6. The settled tool for this is a shape that corrects the skin and is driven by the pose. It is not built here. The [eighth refit](../refit-v8/README.md) measured it and found the pose at fault and not the skin: the bones of the leg and of the trunk all but touch there, and it turns the knee out instead.
7. **At rest the animal is the sixth refit's, point for point.** Weights change only how the bones move a skin. With no pose no point is more than 0.3 thousandths of a millimetre from where it was, the skin holds the same 9.047 m³, and in every frame of every clip the feet are within a thousandth of a millimetre of where the sixth refit has them. No shape key and no clip is changed.
8. **Under a tenth of the skin has new weights.** 1,275 of the skin's 14,680 places take some of the mean and 507 all of it. 2,522 of its 28,633 points have new weights. 905 of them have more than a tenth of their weight on other bones than before, and the most that any has is 0.45. A mean has up to 9 bones, and each point keeps its 4 largest.
9. **In motion the shared skin goes where neither bone alone would take it.** It is up to 41 cm from the sixth refit's: 40 cm in the walk, 41 in the run, 28 in the attack and 9 standing idle. At most 988 points are over a centimetre from it. That is the fold going with the thigh in place of being cut by it. It is also the price, because a point held by two bones goes less far than either would take it.
10. **The bones are covered as the sixth refit covers them.** Once checked, no region's hulls stand farther outside the skin in any frame than the sixth refit's do, to within a millimetre: a thigh's 4.1 cm in the attack for 4.2, a shank's 4.4 for 4.4 and a metatarsus's 3.1 for 3.1.
11. **The ray test every refit has used for this miscounts where this animal stands.** By the rays alone a thigh's hull stands 20.0 cm out of the skin in the walk, a metatarsus's 8.7 and a shank's 8.2. Each of those corners lies inside, by the winding number of the skin about it. The rays called some corner farther out than any truly is in 15 frames for a thigh, 14 for a shank, 5 for a metatarsus, 3 for a foot and 1 for an upper arm, and in no frame for the sixth refit's own animal, so what its page says of its bones stands. The fault is in the test and not in the skin: this animal stands 36 m from the origin of the file, and there a ray that starts again a hundredth of a millimetre past a sheet can meet the same sheet again.
12. **What else was tried.** One reach for every fold leaves 2,085 fold pairs at 0.15 m and 860, 819, 808 and 802 at each longer one, while the skin goes 34, 41, 47, 50 and 57 cm from the sixth refit's. Letting a limb's skin keep its weights, so that only the body's skin changes, leaves 3,142 fold pairs if the body takes the mean of both sheets and 1,769 if it takes the limb's weights, and the second drags the body's skin up to 103 cm. The other settings change the count of fold pairs by 7 at most.

This is a measured comparison of an editable file. It is not a corrected Tyrannosaurus.

![Pairs of triangles that cross in every frame of every clip, three ways: the artist's animal, the sixth refit and this one](weights.svg)

![The walk at frame 40, where most sheets cross: the hips from the left](walk-hips.webp)

![The same frame with the triangles that pass through others marked](walk-crossing.webp)

![The run at frame 13, with the triangles that pass through others marked](run-crossing.webp)

![The attack at frame 43 from the right: the knee against the flank, which is left](attack-crossing-right.webp)

[At rest, from the left](rest.webp) · [Idle, frame 96](idle.webp) · [Walking, frame 18](walk.webp) · [Running, frame 7](run.webp) · [The attack, frame 60](attack.webp) · [The walk's hips from the right](walk-right.webp) · [from the front and below](walk-under.webp) · [from the right, crossings marked](walk-crossing-right.webp) · [The run's hips from the left](run-hips.webp) · [from the right](run-right.webp) · [from the front and below](run-under.webp) · [from behind and above](run-behind.webp) · [from the right, crossings marked](run-crossing-right.webp) · [The attack's hips from the left](attack-hips.webp) · [from the right](attack-right.webp) · [from the front and below](attack-under.webp) · [from the left, crossings marked](attack-crossing.webp)

Each picture shows two animals in metres at the same camera and the same frame: the sixth refit's above and this one below. In the grey pictures the skin is a ghost and every triangle that passes through another is red. The close pictures of a clip are at the frame where the sixth refit's sheets cross most: 40 of the walk, 13 of the run and 43 of the attack. `--film` also writes a 44 second film under `build/`: the hips in the walk, the run and the attack, the four clips whole, and the walk, the run and the attack with their crossings marked. It is not in this repository.

## A fold or a meeting

Every frame of the four clips is played on the copy before its weights are changed, and each crossing pair with one triangle on a limb and the other on the head, the neck, the trunk or the tail is kept: 8,450 pairs, 1,328 of them different pairs of triangles. Each is sorted by how far apart its two triangles lie in the refitted skin at rest, corner to nearest corner:

| Apart at rest, m | 0 to 0.05 | 0.05 to 0.1 | 0.1 to 0.15 | 0.15 to 0.2 | 0.2 to 0.3 | 0.3 to 0.4 | 0.4 to 0.6 | 0.6 to 1 | 1 to 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pairs over the frames | 1,538 | 1,331 | 740 | 190 | 449 | 343 | 539 | 2,114 | 1,206 |

There are two heaps. One is under 0.15 m: 3,609 pairs of triangles that lie side by side at rest, the inner face of a thigh and the belly beside it. The other is over 0.6 m: 3,320 pairs of a knee or a shank with the flank, which lie far apart until the leg is drawn up. Between them the count falls to 190. The line is drawn there.

| Clip | Frames | Side by side at rest: a fold | Apart at rest: a meeting |
| --- | --- | --- | --- |
| Idle | 192 | 291 | 0 |
| Walk | 72 | 1,245 | 31 |
| Run | 29 | 768 | 612 |
| Attack | 96 | 1,305 | 4,198 |

These are counted on the copy, which stands 6 m from the sixth refit's own animal and is drawn with other rounding. Counted on that animal itself the folds number 3,601 and the meetings 4,841.

## The folds, and the reach each takes

The corners of the fold pairs' triangles are the seeds: 232 places. Seeds within 0.6 m of each other are one fold, and there are two:

| Fold, named for most of its pairs | Seeds | Pairs it comes from | Left at 0.15 m | Left at 0.20 m | Left at 0.25 m | Reach taken |
| --- | --- | --- | --- | --- | --- | --- |
| The left thigh with the trunk | 193 | 3,314 | 2,085, 29 in one frame | 860, 28 in one frame | 819, 23 in one frame | 0.20 m |
| The neck with the left upper arm | 39 | 295 | 0, 0 in one frame | – | – | 0.15 m |

The first is both hips: 2,616 of its pairs are the left thigh with the trunk and 698 the right. The second is both shoulders: 181 pairs of the neck's skin with the left upper arm and 114 with the right.

A reach is how far round a point the mean of the skin's weights is taken. It has to be several times the gap between two sheets, or each sheet's mean is mostly its own weights and the sheets still part company. A longer one shares the weights of skin that was never part of the fold. So the reaches are tried from the shortest, with all 389 frames played each time, and a fold takes the first that leaves none of its pairs, or else the last before one that leaves less than a tenth fewer. At the hips 0.25 m leaves 819 for 860, which is 5% fewer.

## What was tried instead

Each of these is played through all 389 frames. The middle columns are pairs a frame between a limb and the body: sheets side by side at rest, then parts apart at rest.

| Tried | Points with new weights | Fold pairs, all frames | Every pair, a frame | Idle | Walk | Run | Attack | Farthest from the sixth refit's |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| As fitted: both sheets share, each fold at its own reach | 2,522 | 860 | 67.7 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 16.7 | 8.3, 44.2 | 41 cm |
| Every fold at 0.15 m | 2,497 | 2,085 | 72.0 | 4.2, 0.0 | 0.6, 0.0 | 5.2, 19.3 | 11.3, 43.7 | 34 cm |
| Every fold at 0.20 m | 2,522 | 860 | 67.7 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 16.7 | 8.3, 44.2 | 41 cm |
| Every fold at 0.25 m | 2,535 | 819 | 69.4 | 0.0, 0.0 | 3.0, 0.0 | 2.9, 13.2 | 5.4, 45.8 | 47 cm |
| Every fold at 0.30 m | 2,539 | 808 | 67.4 | 0.0, 0.0 | 4.9, 0.0 | 3.7, 10.0 | 3.6, 45.7 | 50 cm |
| Every fold at 0.40 m | 2,539 | 802 | 70.0 | 0.0, 0.0 | 7.1, 0.0 | 5.3, 4.1 | 1.5, 46.0 | 57 cm |
| A limb's skin keeps its weights, and the body's takes the mean of both | 1,216 | 3,142 | 81.6 | 4.3, 0.0 | 2.8, 0.0 | 13.0, 20.5 | 18.1, 43.2 | 33 cm |
| A limb's skin keeps its weights, and the body's takes the limb's | 619 | 1,769 | 94.9 | 1.3, 0.0 | 4.7, 0.0 | 7.4, 16.2 | 10.1, 49.2 | 103 cm |
| All of the mean within 0.05 m of a seed, not 0.10 m | 2,522 | 857 | 68.4 | 0.0, 0.0 | 0.1, 0.0 | 1.9, 16.9 | 8.3, 44.5 | 41 cm |
| None of the mean beyond 0.20 m, not 0.30 m | 1,840 | 860 | 69.6 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 17.0 | 8.3, 44.3 | 41 cm |
| None of the mean beyond 0.60 m | 4,808 | 860 | 64.9 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 16.4 | 8.3, 44.2 | 43 cm |
| A fold is sheets within 0.40 m at rest, not 0.15 m | 2,609 | 860 | 66.2 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 16.4 | 8.3, 44.2 | 41 cm |
| Every limb through the body is a fold, however far apart at rest | 2,856 | 860 | 66.2 | 0.0, 0.0 | 0.1, 0.0 | 2.0, 16.4 | 8.3, 44.3 | 41 cm |
| As many bones a point as the mean gives, not four | 2,522 | 853 | 67.6 | 0.0, 0.0 | 0.0, 0.0 | 2.3, 17.2 | 8.2, 44.5 | 38 cm |

**The reach is what matters.** At 0.15 m each sheet's mean is still mostly its own weights, and 2,085 fold pairs are left. From 0.20 m on 800 to 860 are left whatever the reach, and what a longer reach changes is where they are. Walking there are 0.1, 3.0, 4.9 and 7.1 fold pairs a frame at 0.20, 0.25, 0.30 and 0.40 m, and in the attack 8.3, 5.4, 3.6 and 1.5. A longer reach also takes the skin farther from where the sixth refit has it. No one reach is best for every clip, and the rule stops at the shortest that does most of the work.

**Both sheets have to give.** A limb has a bone inside it, so letting its skin keep its weights and moving only the body's was tried, two ways. If the body's skin takes the mean of both sheets it goes part of the way, and 3,142 fold pairs are left, 3.7 times as many. If it takes the limb's weights it goes all the way, the fold is only moved to where that skin ends, and the animal crosses itself in 94.9 pairs a frame, more than the sixth refit's 83.4, with skin of the body up to 103 cm from where it was. Both are left in the tool as `--limb-skin`, off.

**The other choices hardly matter.** Taking all of the mean nearer a seed, fading it out sooner or later, calling sheets up to 0.40 m apart a fold, and keeping every bone of a mean in place of four each leave 853 to 860 fold pairs. Fading out at 0.60 m gives new weights to 4,808 points for 64.9 pairs a frame, and at 0.20 m to 1,840 for 69.6. Taking every limb through the body as a fold, the knee against the flank too, adds 131 seeds and leaves the attack's meetings at 44.3 a frame for 44.2: a mean over a fifth of a metre cannot join parts that lie most of a metre apart.

Where the hulls were followed too, in 6 of these rows, a thigh's stands 3.2 to 4.3 cm out at most once checked, and 0.0 cm when the body's skin takes the limb's weights.

## In motion

Every frame of every clip, 389 in all, as the [motion check](../refit-motion-v1/README.md#where-the-skin-passes-through-itself) measures it. The artist's animal and the sixth refit's measure here, frame by frame, as the sixth refit saved them. Each cell is the mean over a clip's frames, with the most in one frame in brackets.

| Clip | | Artist's | Sixth refit | This refit |
| --- | --- | --- | --- | --- |
| Idle | Every pair of triangles that cross | 60.5 (74) | 53.5 (63) | 43.8 (49) |
| Idle | A limb with skin of the body beside it at rest | 8.3 (10) | 1.5 (4) | 0.0 (0) |
| Idle | A limb with a part of the body apart from it at rest | 0.0 (0) | 0.0 (0) | 0.0 (0) |
| Idle | Litres held twice | 0.04 (0.1) | 0.04 (0.1) | 0.03 (0.0) |
| Walk | Every pair of triangles that cross | 85.2 (136) | 85.4 (176) | 64.2 (88) |
| Walk | A limb with skin of the body beside it at rest | 11.9 (15) | 17.1 (75) | 0.1 (4) |
| Walk | A limb with a part of the body apart from it at rest | 0.0 (0) | 0.4 (5) | 0.0 (0) |
| Walk | Litres held twice | 0.17 (0.3) | 0.20 (0.5) | 0.06 (0.1) |
| Run | Every pair of triangles that cross | 120.9 (190) | 138.8 (269) | 100.6 (173) |
| Run | A limb with skin of the body beside it at rest | 4.6 (17) | 26.5 (85) | 2.0 (9) |
| Run | A limb with a part of the body apart from it at rest | 1.2 (10) | 21.1 (78) | 16.7 (73) |
| Run | Litres held twice | 0.91 (5.7) | 0.82 (3.3) | 0.36 (2.0) |
| Attack | Every pair of triangles that cross | 103.8 (191) | 125.2 (261) | 108.4 (232) |
| Attack | A limb with skin of the body beside it at rest | 12.7 (35) | 13.7 (39) | 8.3 (28) |
| Attack | A limb with a part of the body apart from it at rest | 24.1 (82) | 43.7 (115) | 44.2 (120) |
| Attack | Litres held twice | 1.34 (7.6) | 7.62 (30.1) | 5.88 (24.8) |

| | Idle | Walk | Run | Attack | All |
| --- | --- | --- | --- | --- | --- |
| Frames | 192 | 72 | 29 | 96 | 389 |
| With fewer pairs than the sixth refit | 192 | 66 | 26 | 96 | 380 |
| With more | 0 | 4 | 2 | 0 | 6 |
| With no more pairs than the artist's animal | 192 | 70 | 20 | 54 | 336 |
| The same for the sixth refit | 184 | 53 | 13 | 51 | 301 |
| With no fold pair | 192 | 69 | 19 | 54 | 334 |
| The same for the sixth refit | 102 | 0 | 1 | 0 | 103 |

Each pair is named by the parts of the body that hold its two triangles most. The mean a frame, for the artist's animal, the sixth refit and this one:

| Pairs a frame | Idle | Walk | Run | Attack |
| --- | --- | --- | --- | --- |
| A thigh with the trunk | 0.2, 1.2, 0.0 | 2.8, 17.5, 0.1 | 5.3, 46.2, 18.7 | 25.7, 52.1, 49.4 |
| A shank with the trunk | 0.0, 0.0, 0.0 | 0.0, 0.0, 0.0 | 0.0, 0.0, 0.0 | 0.0, 3.2, 3.1 |
| The neck with an upper arm | 8.1, 0.3, 0.0 | 9.1, 0.0, 0.0 | 0.5, 1.4, 0.0 | 11.1, 2.1, 0.0 |
| A thigh with itself | 34.4, 36.2, 28.0 | 35.2, 33.7, 33.5 | 46.7, 45.5, 41.6 | 36.6, 37.8, 30.1 |
| The trunk with itself | 4.1, 5.3, 5.4 | 8.8, 9.0, 5.6 | 8.6, 10.7, 6.6 | 7.6, 10.5, 7.6 |
| The head with itself | 8.3, 8.0, 7.9 | 8.2, 8.5, 8.1 | 8.4, 8.0, 7.4 | 16.1, 16.0, 15.3 |

A thigh with the trunk is where the change is: walking 0.1 a frame for 17.5, running 18.7 for 46.2, and in the attack 49.4 for 52.1, where most are the knee against the flank. The neck with an upper arm is gone from every frame of every clip. A thigh's creases through itself are fewer too, 28.0 a frame for 36.2 standing idle. A shank goes into the trunk in the attack as it did, 3.1 a frame for 3.2 and 24 pairs at most.

How far the skin is from the sixth refit's, frame by frame:

| | Idle | Walk | Run | Attack |
| --- | --- | --- | --- | --- |
| Farthest point in the worst frame, cm | 8.8, frame 16 | 40.4, frame 46 | 41.2, frame 15 | 28.4, frame 56 |
| Farthest point, mean over the frames, cm | 8.2 | 19.1 | 20.7 | 17.6 |
| Points over a centimetre away, at most | 297 | 777 | 988 | 842 |

## Whether the bones stay inside

The published hulls ride on the rig's bones, and every refit has asked the same of them: does any corner of a hull lie outside the skin? The second refit's test asks it with three rays from each corner. Here the answer is checked. The farthest corner the rays call outside is asked again by the winding number of the skin about it, and so on down until one is outside by both.

| Region's hulls, farthest outside the skin in any frame, cm | Sixth refit, by the rays | Sixth refit, checked | This refit, by the rays | This refit, checked | Frames where the rays called a corner farther out that lies inside: sixth, this |
| --- | --- | --- | --- | --- | --- |
| Head | 22.1 | 22.1 | 22.1 | 22.1 | 0, 0 |
| Neck | 0.7 | 0.7 | 0.7 | 0.7 | 0, 0 |
| Trunk | 14.5 | 14.5 | 14.5 | 14.5 | 0, 0 |
| Tail | 8.2 | 8.2 | 8.2 | 8.2 | 0, 0 |
| Upper arm | 1.1 | 1.1 | 2.7 | 1.1 | 0, 1 |
| Forearm | 2.4 | 2.4 | 2.4 | 2.4 | 0, 0 |
| Hand | 8.0 | 8.0 | 8.0 | 8.0 | 0, 0 |
| Thigh | 4.2 | 4.2 | 20.0 | 4.1 | 0, 15 |
| Shank | 4.4 | 4.4 | 8.2 | 4.4 | 0, 14 |
| Metatarsus | 3.1 | 3.1 | 8.7 | 3.1 | 0, 5 |
| Foot | 24.6 | 24.6 | 24.6 | 24.6 | 0, 3 |

Once checked, the two animals are the same to within a millimetre in every region. By the rays alone a thigh, a shank, a metatarsus and an upper arm of this animal each seem to stand farther out, and those corners lie inside. For the sixth refit's animal the rays and the check agree in every frame, and at rest they agree for both.

The miscount is in the test's arithmetic and not in the skin. A ray starts again a hundredth of a millimetre past each sheet it meets. The eight animals stand in a row 6 m apart, the artist's at -6 m, the sixth refit's at 30 m and this one at 36 m. In a test of four frames of the walk, run outside the tool and not saved, a ray that miscounted met one triangle again and again, up to 43 times. No corner of a thigh's hull was called outside once the skin and the hulls were moved to the origin, nor once a ray started again a tenth of a millimetre on. That fits the single precision Blender's tree keeps places in, which is twice as coarse beyond 32 m as short of it. The 32 m line itself was not tested. The winding number has no ray in it and is worked out in double precision.

The head, the hands, the feet and the trunk are as the sixth refit has them: nothing here moves them.

## Which bones gave and took

The skin's area, counted by the weight each bone has in it. The eight bones whose share changed most, in m² of skin:

| Bone | `DEF-thigh.L` | `DEF-spine.01` | `DEF-spine.02` | `DEF-neck.02` | `DEF-shin.L` | `DEF-knee_helper.R` | `DEF-spine.03` | `DEF-thigh.R` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gained | -0.035 | +0.020 | +0.020 | -0.017 | -0.015 | -0.011 | +0.008 | +0.008 |

At the left hip the thigh's bone holds 0.035 m² less and two bones of the spine 0.020 m² more each: the belly's weights now reach a little way down the thigh, and the thigh's a little way up the belly. At the shoulders a bone of the neck gives up 0.017 m². No bone's share changes by more.

## The technique and where it comes from

Nothing here is a new method. The fold between a limb and the body is the best-known fault of the commonest way to move a skin by bones, and the trade has a settled answer to it in two steps. This study takes the first step and names the second.

| What | Source | How it is used here |
| --- | --- | --- |
| How a rig moves a skin | Linear blend skinning, as set out in [Jacobson, Deng, Kavan and Lewis 2014](https://doi.org/10.1145/2614028.2615427), *Skinning: real-time shape deformation*, the SIGGRAPH course. Blender's [Armature modifier](https://docs.blender.org/manual/en/5.2/modeling/modifiers/deform/armature.html) does it with vertex groups when Preserve Volume is off, and a glTF viewer does the same sum | Each point goes where each of its bones would take it, mixed by its weights. The run checks that this rig is moved that way and no other, then works the sum out itself in every frame and compares it with what Blender draws |
| The settled answer to a fold at a joint | Weights that place and soften the crease first, then shapes that correct what is left, driven by the pose: [Lewis, Cordner and Fong 2000](https://doi.org/10.1145/344779.344862), *Pose space deformation*. Blender's manual shows the second step as a [shape key driven by a bone](https://docs.blender.org/manual/en/5.2/animation/drivers/workflow_examples.html) | The first step only. The second is what the knee against the flank needs, and it is not built here |
| Weights that vary smoothly with place | Weights worked out from where a point lies and not painted point by point: [Baran and Popović 2007](https://doi.org/10.1145/1276377.1276467), bone heat, which Blender's Automatic Weights uses, and [Jacobson, Baran, Popović and Sorkine 2011](https://doi.org/10.1145/2010324.1964973), bounded biharmonic weights | For the idea that two points close together should be held nearly alike. Here the artist's weights are kept and only evened out near a fold, through space and not along the skin, so that the evening reaches across the gap between two sheets |
| A value at a point from values scattered round it | [Shepard 1968](https://doi.org/10.1145/800186.810616), a weighted mean in which the nearer count for more, as the [sixth refit](../refit-v6/README.md#the-technique-and-where-it-comes-from) uses it | The mean of the weights of all the skin within reach of a point. Each point counts by the area of skin it stands for and by how near it lies at rest |
| Moving a shape by moving the space it lies in | [Sederberg and Parry 1986](https://doi.org/10.1145/15922.15903), free-form deformation, as the sixth refit | Weights that depend only on where a point lies move the skin as they move the space round it, and two sheets side by side in a space stay side by side. The sixth refit did this to a shape, once. This does it to the weights, so it holds in every pose |
| Finding where a skin passes through itself | The [motion check's](../refit-motion-v1/README.md#the-technique-and-where-it-comes-from) test: Blender's [BVH tree](https://docs.blender.org/api/current/mathutils.bvhtree.html) asked to `overlap` with itself | It finds the seeds in every frame of the four clips, tests each reach, and measures the result |
| Four bones to a point | Blender's [Limit Total](https://docs.blender.org/manual/en/5.2/sculpt_paint/weight_paint/editing.html#limit-total) and [Normalize All](https://docs.blender.org/manual/en/5.2/sculpt_paint/weight_paint/editing.html#normalize-all). One set of weights in a [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes) file holds four bones a point | A mean can have more bones than four. Each point keeps its four largest weights, made to add up to one again, so the skin can be exported as it is |
| What is inside a skin that passes through itself | The winding number: [Jacobson, Kavan and Sorkine-Hornung 2013](https://doi.org/10.1145/2461912.2461916), as the motion check uses it | The litres held twice in every frame. New here: whether a corner of a bone's hull that the rays call outside the skin is outside it, worked out as the angles the skin's triangles fill as seen from the corner |
| Checking the arithmetic | Blender's own rig, its [Boolean modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/booleans.html), its vectors, its weight tools and its rays | On a made-up limb swung into a made-up body: the sum agrees with what Blender draws, the Boolean finds nothing shared once the weights are shared, the four largest weights are Blender's own, and the winding number is what rays from the same places count |

Two other established tools were found and not used. [Mancewicz, Derksen, Rijpkema and Wilson 2014](https://doi.org/10.1145/2633374.2633376), *Delta Mush*, smooths a skin after the rig has moved it, and is Blender's Corrective Smooth modifier. It does nothing about two sheets that meet, and a modifier is not part of a glTF file. [Vaillant and others 2013](https://doi.org/10.1145/2461912.2461960), *Implicit skinning*, does handle skin meeting skin at a joint, by pushing each point back to a surface of its own after the rig has moved it. Blender has no such tool, and writing one would be inventing here what the paper already does. Blender's Preserve Volume, on the same [manual page](https://docs.blender.org/manual/en/5.2/modeling/modifiers/deform/armature.html) as the rig, mixes the bones' turns in place of the places they lead to, and so does not draw a shared fold in towards its joint. It was left off, as the artist has it, because a glTF viewer does not do it. None of these papers was read in full: each is cited for where an idea comes from, and the course notes for what the trade does.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animals | The study the [sixth refit](../refit-v6/README.md#reproduce) builds under `build/`, with its seven animals and their hulls, and its [`refit.json`](../refit-v6/refit.json), SHA-256 `91ba827d1406d7f98217c88db284e454aba8372028800730b502e082bc4b5ef4` | As the sixth refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts and never saved over. The seventh animal is copied, and the copy's weights are changed. The run fails unless the artist's animal and the sixth refit's measure here, at rest and in every frame, as that refit saved them |
| The clips | The artist's four clips, and the second refit's versions of them with the feet replanted | As the model | Played as they are. No clip is changed |
| How a rig moves a skin, and what the trade does about a fold | Jacobson, Deng, Kavan and Lewis 2014, *Skinning: real-time shape deformation*, ACM SIGGRAPH 2014 Courses. Lewis, Cordner and Fong 2000, *Pose space deformation*, in *SIGGRAPH '00*, 165–172 | Cited | For the method and the practice. Neither was read in full |
| Weights from where a point lies | Baran and Popović 2007 in *ACM Transactions on Graphics* 26 (3), 72. Jacobson, Baran, Popović and Sorkine 2011 in *ACM Transactions on Graphics* 30 (4) | Cited | For the idea only. Neither was read in full, and no code of theirs is used |
| The mean, and moving a shape with its space | Shepard 1968 and Sederberg and Parry 1986, as the [sixth refit](../refit-v6/README.md#what-was-used) | Cited | As there. The arithmetic is the sixth refit's own, given weights in place of moves |
| The winding number | Jacobson, Kavan and Sorkine-Hornung 2013 in *ACM Transactions on Graphics* 32 (4), as the [motion check](../refit-motion-v1/README.md#what-was-used) | Cited | For the definition only. The sum is a few lines of this study's own |

No hull file is copied into this repository. No picture here shows the hulls.

## What was done

1. **The sixth refit's study is opened and its last animal copied.** The copy keeps every shape key at the sixth refit's values. The run checks first that the study is the one the sixth refit's numbers describe, that the copy stands on the same 148 points, that its skin has the artist's triangles and the artist's weights, and that the rig moves it by its weights alone, with Preserve Volume and bone envelopes off.
2. **Every frame of the four clips is played on the copy**, 389 in all, and the pairs of triangles that cross are found as the motion check finds them. A pair is kept if one triangle is on a limb and the other on the head, the neck, the trunk or the tail.
3. **Each kept pair is sorted by how far apart its two triangles lie at rest**, in the refitted skin, corner to nearest corner. Under 0.15 m they are two sheets of one fold. Otherwise they are two parts of the body that the pose has brought together, and the pair is counted and left alone.
4. **The seeds are the corners of the first kind.** Seeds within 0.6 m of each other are one fold, and each place of the skin belongs to the fold whose seeds it lies nearest.
5. **The weights are shared.** Within 0.10 m of a seed a point takes, in place of its own weights, the mean of the weights of all the skin within its fold's reach, whichever sheet that skin is of. Beyond 0.30 m it keeps its own. Between, it takes part of each. All these lengths are measured in the refitted skin at rest.
6. **Each point keeps its four largest weights**, made to add up to one again.
7. **Each fold's reach is found.** The folds are taken in turn, the later ones at the shortest reach meanwhile. For each, the reaches 0.15, 0.20, 0.25, 0.30 and 0.40 m are tried from the shortest and all 389 frames are played each time. A fold takes the first reach that leaves none of its pairs, or else the last one before a reach that leaves less than a tenth fewer.
8. **The weights are written to the copy.** A point whose weights are not shared holds what the sixth refit's file holds for it, to the last digit. No point the animal stands on is changed, and no shape key and no clip.
9. **The skin is measured at rest and in every frame of the four clips**, beside the artist's animal and the sixth refit's. In every frame the tool also works out where the weights and the bones put each point and compares that with what Blender draws.
10. **Whether the bones stay inside is asked twice.** First by the second refit's rays, as every earlier study asks it. Then the farthest corner the rays call outside is checked by the winding number of the skin about it, and so on down until one is outside by both.
11. **Other settings are tried**, each played through all 389 frames, to say what these were chosen over.
12. **The study is saved under `build/` and opened again**, and the reopened file is checked for its weights, its shape keys, its clips, its hulls and what it draws.

## Limits

- **Weights, not shapes.** Sharing weights keeps two sheets of a fold side by side. It does nothing for two parts of the body that a pose brings together, and it cannot push a skin back out over a bone. The second step of the settled answer, a shape that corrects the skin and is driven by the pose, is not built here.
- **A shared fold lies nearer its joint.** A point held by two bones goes less far than either would take it. That is how this rig and a glTF viewer move a skin, and it is why the skin about a shared fold is up to 41 cm from where the sixth refit has it. The hulls stay as far inside as they were, and over the clips the whole skin holds 8.72 to 9.32 m³, where the sixth refit's holds 8.71 to 9.29. What a single region holds was not followed in motion, so a thigh that thins at the hip as it swings would not show in these numbers.
- **The clips decide what is a fold.** A seed is a crossing that one of these four clips makes. A pose that no clip reaches has no seed, and a fold it would make is not shared.
- **0.15 m is a choice.** Between a fold and a meeting the pairs thin out but do not stop: 190 of the 8,450 lie 0.15 to 0.2 m apart at rest. Taking every pair as a fold, however far apart, adds 131 seeds and leaves the fold pairs at 860 and the attack's meetings where they were.
- **A reach is found from five lengths, by a rule with a number in it.** A fold takes the first of 0.15, 0.20, 0.25, 0.30 and 0.40 m that leaves none of its pairs, or else the last before one that leaves less than a tenth fewer. A length between two of those was not tried, and another tenth could stop at another reach.
- **Where a fold ends is a choice.** Seeds within 0.6 m are one fold, all of the mean is taken within 0.10 m of a seed and none beyond 0.30 m. The trials move the last two and the result hardly changes. The first was not moved.
- **Four bones a point.** A mean has up to nine bones and a point keeps four. With no limit 853 fold pairs are left for 860.
- **A count of pairs is not a size, and it changes with rounding.** The same skin on another stand, drawn with other rounding, crosses itself in 27 pairs at rest where the sixth refit's own animal has 32, and in 28 before its weights were changed. Played twice in one run, the same weights gave 26,348 pairs over the frames and 26,351. The litres held twice are the size.
- **Only the corners the rays call outside are checked.** The winding number is asked of the farthest corner the rays call outside the skin, and so on down until one is outside by both. A corner the rays wrongly call inside is not found. The share of a hull's corners outside the skin is still by the rays alone, and it is rougher than the farthest corner: in a test of four frames outside the tool, the rays called 332 corners of one shank's hull outside the sixth refit's skin where that animal stands and 371 with it moved to the origin, and the farthest of them was 2.3 cm out both times.
- **Earlier pages count bones outside the skin by the rays alone.** Here the sixth refit's animal was checked in all 389 frames and the rays miscounted in none, so its page stands. The second, fourth and fifth refits' animals, which the [motion check](../refit-motion-v1/README.md) measured, stand nearer the origin of the file and were not checked this way.
- **Nothing slides and nothing is soft.** A real knee does not pass into a flank: skin and what is under it move aside. Here a point of the skin goes where its bones take it.
- **Skin, not muscle.** No fold of skin here follows a muscle, a joint or a published soft-tissue outline.
- **Four clips, made by the artist for another body.** No clip is measured motion of any animal. How far a Tyrannosaurus could draw up its knee is not asked here.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine. The copy has not been exported to the web format, so what a glTF viewer draws from these weights was not looked at, and HistEclipse is unchanged.

## Reproduce

Build the [sixth refit](../refit-v6/README.md#reproduce) first. Then:

```bash
just rex-weights --film
```

```bash
just rex-weights --verify --no-views
```

```bash
just rex-weights-check
```

The first opens `build/tyrannosaurus-rex/refit-v6/adult-folds.blend`, adds the eighth animal, saves `build/tyrannosaurus-rex/refit-v7/adult-weights.blend`, reopens it, and writes the numbers, the chart and the pictures here. It took about 25 minutes here, film included. `--film` needs ffmpeg. The second builds it again and compares every number with [`refit.json`](refit.json). Both need the sixth refit's study with its hulls, which are not in this repository, so neither runs in CI. `--reach` gives every fold one reach in place of the search, `--limb-skin` chooses what the skin of a limb does at a fold, `--no-trials` leaves out the other settings tried, and `--stride` measures one frame in several.

The third needs only Blender. It swings a made-up limb into a made-up body about a hinge. It checks that Blender draws the skin where the arithmetic puts it, that the limb crosses the body and shares space with it by Blender's Boolean modifier, that with the weights shared no pair crosses and nothing is shared at any step of the swing, that nothing moves at rest and nothing is changed beyond the fade, that the four largest weights of a point are what Blender's Limit Total and Normalize All leave, and that the winding number of the skin about some hundreds of places is what rays sent from them count. CI is set to run it and has not yet done so.

The run fails if the study is not the one the sixth refit's numbers describe, if the sixth refit's skin or the artist's does not measure here as that refit saved it, at rest or in any frame, if the rig moves the skin by anything but its weights, if sharing would change a point the animal stands on, if a point's weights do not add up to one or more than four bones hold it, if a point that is not shared has not the weights the sixth refit's file holds, if the skin moves at rest, if Blender draws the skin more than a tenth of a millimetre from the arithmetic in any frame, or if a foot is more than 1 mm from where the sixth refit has it. Nothing in it is a pass or a fail for the animal.

The arithmetic is in [`refit_weight_maths.py`](../../../../tools/refit_weight_maths.py): which pairs lie between a limb and the body, how far apart two triangles lie at rest, the mean of the weights in reach, a point's largest few weights, the sum a rig does, and the winding number. It uses the sixth refit's [`refit_fold_maths.py`](../../../../tools/refit_fold_maths.py) for the mean itself. The chart is drawn by the motion check's [`refit_motion_chart.py`](../../../../tools/refit_motion_chart.py) from the rows in [`refit_weight_chart.py`](../../../../tools/refit_weight_chart.py). Their tests on made-up shapes and on the saved numbers are in [`test_weight_refit.py`](../../../../tests/test_weight_refit.py). [`rex_weights.py`](../../../../tools/rex_weights.py) is the study itself.
