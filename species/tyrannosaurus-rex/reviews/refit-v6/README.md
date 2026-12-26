# Refit V6 · The folds beside the refitted adult's limbs parted

26 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [Seventh refit: weights shared across the folds a pose makes](../refit-v7/README.md) · [In motion: where the refits' skin passed through itself](../refit-motion-v1/README.md) · [Fifth refit: thighs seated on the hips](../refit-v5/README.md) · [Fourth refit: neck, tail and hips one by one](../refit-v4/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [check of the refits in motion](../refit-motion-v1/README.md) found that the refitted skin passes through itself before any clip plays. The inner face of the left thigh lies inside the belly, and each upper arm lies in the skin of the chest. The second refit made both when it narrowed the animal. Can those folds be parted without undoing the fit: the same volumes, the same feet, and the bones covered as before?

**Result** — At rest, yes. The skin now crosses itself less than the artist's own does, every fitted volume is reached again, and little skin moves. In motion the idle and the walk come down to the artist's own level. The run and the attack do not, because there the pose itself takes a thigh into the belly.

1. **At rest no part of the body passes through another.** The fifth refit's skin crosses itself in 283 pairs of triangles and this one in 32. The artist's own crosses itself in 45 and the first refit's in 48. Of the fifth's pairs, 177 were one part of the body through another: the left thigh through the trunk in 90, and an upper arm through the chest or the trunk in 87. None is left.
2. **What is left are creases, as the artist's skin has.** The 32 pairs are 19 within the left thigh, 8 within the head and 5 within the trunk. Six of them are not pairs of the first refit's skin.
3. **The space held twice is all but gone.** The fifth refit's skin holds 3.68 litres twice at rest. This one holds 0.02, and the artist's 0.03.
4. **Every fitted volume is reached again.** Parted and not yet fitted again, the skin holds 21 litres less, 9.025 m³ for 9.047, and an upper arm holds a quarter more than its estimate. The thirteen keys are then fitted again to the fifth refit's eight estimates, and reach every one. An upper arm's keys go from 0.80 to 0.91. No other value moves by more than 0.015.
5. **Where to part, and how widely, were found and not set.** The places are the crossings that the first refit's skin does not have. They fall into seven folds. Three have one sheet of skin through another, and each takes the shortest reach that parts it: 0.25 m at the left hip, 0.20 m at the right shoulder and 0.15 m at the left. No one reach does both jobs. At 0.20 m everywhere the thigh is still in the belly, and at 0.25 m everywhere an upper arm holds a tenth more than its estimate with its keys at their end.
6. **Little skin moves, and none far.** 1,758 of the skin's 14,680 places take some of the change, 12%. 822 of its 28,633 points move more than a centimetre, and the farthest moves 78 mm. The feet are where the fifth refit has them in every frame, and the bones are covered as they were.
7. **In motion it crosses itself about as the artist's animal does.** Over all 389 frames it has 83 pairs on average, against 284 for the fifth refit and 80 for the artist's. It has fewer pairs than the fifth refit in every frame, and no more than the artist's own animal in 301 of them. Standing idle it averages 53.5 against the artist's 60.5, and walking 85.4 against 85.2.
8. **The run and the attack keep what the pose makes.** Running it averages 139 pairs against the artist's 121, and in the attack 125 against 104. In the attack a thigh still goes into the belly, in up to 126 pairs, and the skin holds up to 30.1 litres twice, where the fifth refit holds 31.5 and the artist's 7.6. Parting a skin for the rest pose does little for a pose that folds it again.

This is a measured comparison of an editable file. It is not a corrected Tyrannosaurus.

![Pairs of triangles that cross, and litres held twice, in every frame of every clip: the artist's animal, the fifth refit and this one](folds.svg)

![At rest, with the triangles that pass through others marked: the fifth refit above and this one below](crossing-rest.webp)

![A cut straight across the body through the hips: the first refit's skin, the fifth's and this one's](cut-hips.svg)

![A cut straight across the body through the chest and the arms: the first refit's skin, the fifth's and this one's](cut-chest.svg)

![The hips from the front and below, with the triangles that pass through others marked](crossing-under.webp)

![The chest and the arms, with the triangles that pass through others marked](crossing-chest.webp)

![The attack at frame 62, where the fifth refit crosses itself most](crossing-most.webp)

![The neck, the chest and the arms at rest](chest.webp)

![The hips and the root of the tail at rest](hips.webp)

[Standing, from the left](side.webp) · [The hips from behind and above](behind.webp) · [The hips from the left, crossings marked](crossing-hips.webp) · [Idle, frame 96](idle.webp) · [Walking, frame 18](walk.webp) · [Running, frame 7](run.webp) · [The run from behind and above](run-behind.webp) · [The attack, frame 60](attack.webp)

Each picture shows two animals in metres at the same camera and the same frame: the fifth refit's above and this one below. In the grey pictures the skin is a ghost and every triangle that passes through another is red. In the two cuts each line is the skin where a flat plane across the body meets it, seen from the front, with the first refit's skin on the left for what the fold looked like before it was narrowed. `--film` also writes a 36 second film of all four clips, the run and the attack again from other sides, and the attack with its crossings marked, under `build/`. It is not in this repository.

## Where the skin crosses itself at rest

With no clip and no pose, where every refit was fitted. Each skin is measured as the [motion check](../refit-motion-v1/README.md#where-the-skin-passes-through-itself) measures it, and the artist's and the fifth refit's measure here as that check saved them.

| | Artist's | First refit | Fifth refit | Parted, keys as the fifth's | This refit |
| --- | --- | --- | --- | --- | --- |
| Pairs of triangles that cross | 45 | 48 | 283 | 32 | 32 |
| Of them, not crossings of the first refit's skin | – | – | 270 | 7 | 6 |
| Of them, not crossings of the artist's skin | – | 22 | 275 | 8 | 8 |
| Triangles in some pair, of 29,356 | 61 | 60 | 270 | 42 | 42 |
| What the skin holds, m³ | 16.835 | 15.079 | 9.047 | 9.025 | 9.047 |
| Space held twice, litres | 0.03 | 0.03 | 3.68 | 0.02 | 0.02 |

Each pair is named by the parts of the body that hold its two triangles most, and here by its side too:

| Pairs at rest | Artist's | First refit | Fifth refit | This refit |
| --- | --- | --- | --- | --- |
| The left thigh with the trunk | 0 | 0 | 90 | 0 |
| The right thigh with the trunk | 0 | 0 | 0 | 0 |
| The left upper arm with the chest | 10 | 0 | 51 | 0 |
| The right upper arm with the chest or the trunk | 0 | 0 | 36 | 0 |
| The left thigh with itself | 15 | 25 | 51 | 19 |
| The right thigh with itself | 3 | 7 | 10 | 0 |
| An upper arm with itself | 0 | 0 | 17 | 0 |
| The trunk with itself | 4 | 4 | 16 | 5 |
| The head with itself | 8 | 7 | 6 | 8 |
| The chest or neck with itself | 0 | 0 | 5 | 0 |
| A metatarsus or a hand with itself | 5 | 5 | 1 | 0 |

A pair between two parts is one sheet of skin through another. A pair within one part is a crease folded through itself. The first kind is what the narrowing made, and none is left. The artist's own skin has ten pairs of the first kind, where its left upper arm meets the chest, and creases in the left thigh, the head and the trunk.

It is the left thigh alone, and the motion check's page said each thigh: that page is [corrected](../refit-motion-v1/README.md). The rig's rest pose is a stride with the left leg forward. The left thigh is drawn up under the belly, and narrowing the hips took its inner face through the belly wall. The right thigh hangs nearly straight down, clear of it.

## The folds, and the reach each takes

Seeds within 0.6 m of each other in the first refit's skin are one fold. The 256 seeds fall into seven:

| Fold, named for most of its pairs | Seeds | Pairs it comes from | Of them between two parts | Left at 0.15 m | Left at 0.20 m | Left at 0.25 m | Reach taken |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The left thigh with the trunk | 123 | 145 | 90 | 61 | 18 | 0 | 0.25 m |
| The left upper arm with the chest | 55 | 62 | 51 | 0 | – | – | 0.15 m |
| The right upper arm with the chest | 49 | 48 | 36 | 10 | 0 | – | 0.20 m |
| The right thigh with itself | 13 | 10 | 0 | 0 | – | – | 0.15 m |
| The trunk with itself | 6 | 3 | 0 | 0 | – | – | 0.15 m |
| The trunk with itself, elsewhere | 5 | 1 | 0 | 0 | – | – | 0.15 m |
| The head with itself | 5 | 1 | 0 | 0 | – | – | 0.15 m |

A reach is how far round a point the mean of the skin's moves is taken. It has to be several times the gap between two sheets, or each sheet's mean is mostly its own move and the sheets still meet. It should be no longer than that, because a reach longer than a limb is thick takes in the skin all round the limb. The mean of those moves is where the limb went, and not how it was narrowed, so the limb comes out as wide as it was.

So each fold takes the shortest of five reaches that leaves no pair between two parts of the body in its skin. The folds are taken in turn and the keys are fitted again at every try. The left hip needs 0.25 m. The shoulders need 0.15 m and 0.20 m. The four creases have no pair between two parts and take the shortest.

## What was tried instead

Each of these is parted and fitted again at rest alone. An upper arm's estimate is 3.50 litres.

| Tried | Pairs | Not the first refit's | Thigh with trunk | Upper arm with chest | An upper arm holds, litres | Its keys at | Farthest move |
| --- | --- | --- | --- | --- | --- | --- | --- |
| As fitted: each fold at its own reach | 29 | 8 | 0 | 0 | 3.50 | 0.91 | 78 mm |
| Every fold at 0.15 m | 101 | 83 | 61 | 10 | 3.50 | 0.87 | 60 mm |
| Every fold at 0.20 m | 58 | 35 | 18 | 0 | 3.50 | 0.94 | 77 mm |
| Every fold at 0.25 m | 29 | 8 | 0 | 0 | 3.85 | 1.00 | 81 mm |
| Every fold at 0.30 m | 38 | 12 | 3 | 0 | 4.85 | 1.00 | 85 mm |
| Every fold at 0.40 m | 38 | 13 | 0 | 0 | 7.40 | 1.00 | 106 mm |
| All of the mean within 0.05 m of a seed, not 0.10 m | 29 | 8 | 0 | 0 | 3.50 | 0.90 | 78 mm |
| None of the mean beyond 0.20 m, not 0.30 m | 28 | 7 | 0 | 0 | 3.50 | 0.89 | 78 mm |
| None of the mean beyond 0.40 m | 31 | 10 | 0 | 0 | 3.50 | 0.91 | 78 mm |
| None of the mean beyond 0.60 m | 29 | 7 | 0 | 0 | 3.50 | 0.92 | 78 mm |
| The arms' skin carried with the mean and keeping its own shape | 108 | 87 | 0 | 75 | 3.50 | 0.81 | 68 mm |
| The same, with the arms' skin counted eight times in the mean | 76 | 55 | 0 | 39 | 3.50 | 0.82 | 145 mm |

These skins are worked out in the tool and not drawn by the rig. The two differ by less than a tenth of a millimetre, and that is enough to change a count: the fitted skin has 29 pairs worked out and 32 as the rig draws it.

One reach for every fold was the first version of this study, at 0.25 m. It parts everything, and it leaves an upper arm at 3.85 litres with its keys at their end and nowhere further to go. A shorter one keeps the arm and leaves the thigh in the belly. That is what led to a reach for each fold.

The two lengths over which the mean fades in hardly matter. Halving the first or moving the second from 0.20 m to 0.60 m changes the count by two pairs at most.

Letting the arms keep their own shape while they are carried was the other way to save the upper arm's volume. It leaves the arms in the chest, in 75 pairs. Counting their skin for more brings the chest to the arms instead, which halves the pairs and nearly doubles the farthest move. Both are left in the tool as options, off.

Before any of this, a first try moved each point that lay inside the other sheet straight out of it, one point at a time. It made the crossing worse, because points moved one by one tear the sheet they belong to. That try is not in the tool and its numbers are not saved, so no figure is given for it here.

## What it holds

The fifth refit's measures, taken its way, to the same estimates for the same set of factors.

| | Estimated | Fifth refit | Parted, keys as the fifth's | This refit | Keys at, fifth | Keys at, this |
| --- | --- | --- | --- | --- | --- | --- |
| A thigh with its hip, m³ | 0.54707 | 0.54707 | 0.54651 | 0.54707 | 0.372 | 0.372 |
| A shank, m³ | 0.14565 | 0.14565 | 0.14585 | 0.14565 | 0.639 | 0.640 |
| A metatarsus, m³ | 0.03710 | 0.03710 | 0.03710 | 0.03710 | 0.812 | 0.812 |
| An upper arm, litres | 3.50 | 3.50 | 4.39 | 3.50 | 0.804 | 0.906 |
| A forearm, litres | 1.55 | 1.55 | 1.54 | 1.55 | 0.389 | 0.375 |
| The neck, m³ | 0.77265 | 0.77265 | 0.77229 | 0.77265 | 0.251 | 0.250 |
| The tail, m³ | 1.2570 | 1.2570 | 1.2570 | 1.2570 | 0.709 | 0.710 |
| The whole skin, m³ | 9.0467 | 9.0467 | 9.0253 | 9.0467 | 0.873 | 0.861 |

The keys settle in five rounds, and no volume misses its estimate by a millionth of itself. Along the body the head, the neck, the trunk and the tail hold what they held, to the fifth figure. A thigh measured between its two joints alone holds 0.427 m³ where it held 0.429: the fifth refit's page says why that is less than the estimate.

The upper arm is the one part that parting changes much. Even at reaches of 0.15 m and 0.20 m the mean evens out some of how the arm was narrowed, and parted it holds 4.39 litres for 3.50. Its keys had room: they go from 0.80 to 0.91 of the way to the bones, and the arm holds its estimate again.

## How far the skin moved

| | |
| --- | --- |
| Places that take some of the mean, of 14,680 | 1,758 |
| Of them, places that take all of it | 511 |
| Points of the skin at those places, of 28,633 | 3,499 |
| Points moved more than 1 cm by parting alone | 804 |
| The farthest of them | 80 mm |
| Points moved more than 1 cm by parting and fitting again | 822 |
| The farthest of them | 78 mm |
| The largest change of the parting move from one point to the next | 7.4 cm |
| Edges of the skin across which it changes by more than 5 cm, of 44,033 | 38 |
| By more than 10 cm | 0 |
| Triangles that face the other way than in the fifth refit's skin, of 29,356 | 31 |
| Points the animal stands on in any clip that are moved, of 148 | 0 |

The run fails if a point the animal stands on would be moved. In every frame of every clip the lowest point of this skin is within a thousandth of a millimetre of the fifth refit's, and so is every planted foot.

## In motion

Every frame of the four clips, measured as the motion check measures them. The artist's animal and the fifth refit's measure here, frame by frame, as that check saved them.

| Pairs of triangles that cross, on average | Artist's | Fifth refit | This refit | This refit, not the artist's |
| --- | --- | --- | --- | --- |
| Idle, 192 frames | 60.5 | 275.5 | 53.5 | 14.4 |
| Walk, 72 frames | 85.2 | 230.0 | 85.4 | 44.3 |
| Run, 29 frames | 120.9 | 300.4 | 138.8 | 93.2 |
| Attack, 96 frames | 103.8 | 337.7 | 125.2 | 75.9 |
| All 389 frames | 80.3 | 284.3 | 83.4 | 41.0 |

| The most pairs in any one frame | Artist's | Fifth refit | This refit |
| --- | --- | --- | --- |
| Idle | 74 | 310 | 63 |
| Walk | 136 | 333 | 176 |
| Run | 190 | 407 | 269 |
| Attack | 191 | 463 | 261 |

| Space held twice, litres: on average, and at most | Artist's | Fifth refit | This refit |
| --- | --- | --- | --- |
| Idle | 0.04, 0.06 | 2.80, 4.69 | 0.04, 0.06 |
| Walk | 0.17, 0.32 | 0.70, 1.69 | 0.20, 0.49 |
| Run | 0.91, 5.66 | 2.21, 5.61 | 0.82, 3.26 |
| Attack | 1.34, 7.56 | 10.18, 31.51 | 7.62, 30.09 |

This refit has fewer pairs than the fifth in all 389 frames. It has no more than the artist's own animal in 301 of them: 184 of the idle's 192, 53 of the walk's 72, 13 of the run's 29 and 51 of the attack's 96.

The two crossings the narrowing made behave differently once the rig moves:

| Pairs on average, fifth refit to this one | An upper arm with the chest | A thigh with the trunk |
| --- | --- | --- |
| At rest | 86 to 0 | 90 to 0 |
| Idle | 87.4 to 0.3 | 85.0 to 1.2 |
| Walk | 87.2 to 0.0 | 41.3 to 17.5 |
| Run | 83.9 to 1.4 | 88.2 to 46.2 |
| Attack | 86.4 to 2.1 | 133.9 to 52.1 |

The arms hardly move in any clip, and their crossing stays nearly gone: two pairs on average in the attack, and 21 in its worst frame. The thigh's does not. Where a clip swings a thigh forward and up, the rig takes its inner face into the belly again: up to 78 pairs in one frame of the walk, 163 in the run and 126 in the attack. The attack's 30 litres held twice come from that pose, and parting the skin at rest took 1.4 litres off its worst frame.

What the skin holds changes with the pose as it did. This refit holds between 8.71 m³ and 9.29 m³ across the clips, and the fifth between 8.71 m³ and 9.30 m³.

## The bones inside the skin

The published hulls ride on the rig's bones. By region: the largest share of one hull's corners outside the skin at rest, and the farthest any corner stands out.

| | Share outside, fifth refit | This refit | Farthest out, fifth refit | This refit |
| --- | --- | --- | --- | --- |
| Thigh | 0% | 0% | 0.0 cm | 0.0 cm |
| Shank | 18% | 18% | 2.3 cm | 2.3 cm |
| Metatarsus | 14% | 14% | 3.1 cm | 3.1 cm |
| Upper arm | 16% | 16% | 1.0 cm | 1.1 cm |
| Forearm | 48% | 43% | 2.5 cm | 2.4 cm |
| Neck | 2% | 2% | 0.7 cm | 0.7 cm |
| Trunk | 24% | 23% | 12.8 cm | 12.8 cm |
| Tail | 47% | 47% | 5.5 cm | 5.5 cm |

The foot, the hand and the head are fitted by no refit and stand out as they did. In the clips the farthest any corner stands out of this skin is within a millimetre of the fifth refit's figure for every region. A thigh's hull still comes 4.2 cm out of the skin in the attack and in no other clip.

## The technique and where it comes from

Nothing here is a new method. A first try of my own failed, and what replaced it is a plain use of two old ideas.

| What | Source | How it is used here |
| --- | --- | --- |
| Finding where a skin passes through itself | The [motion check's](../refit-motion-v1/README.md#the-technique-and-where-it-comes-from) test: Blender's [BVH tree](https://docs.blender.org/api/current/mathutils.bvhtree.html) asked to `overlap` with itself, at the setting Blender's 3D Print Toolbox uses | It finds the seeds, it tests each reach, and it measures every frame. The crossings of the first refit's skin are taken away first, so a seed is a crossing that the narrowing made |
| Moving a shape by moving the space it lies in | [Sederberg and Parry 1986](https://doi.org/10.1145/15922.15903), free-form deformation | Two sheets that lie side by side in a space stay side by side when the space is moved, because a space cannot pass through itself as easily as two sheets held by different bones can. Here the space has no lattice. Its move at a point is read from the skin's own moves round that point |
| A value at a point from values scattered round it | [Shepard 1968](https://doi.org/10.1145/800186.810616), a weighted mean in which the nearer count for more | The mean of the moves of all the skin within reach of a point. Each point counts by the area of skin it stands for, and by how near it lay in the first refit's skin: wholly at no distance and not at all at the reach |
| How the weight eases with distance | The ease Blender calls Smooth in its [Vertex Weight Proximity](https://docs.blender.org/manual/en/latest/modeling/modifiers/modify/weight_proximity.html) modifier, as the [fifth refit](../refit-v5/README.md) uses it | For the weight in the mean, and for how much of the mean a point takes between 0.10 m and 0.30 m from a seed |
| Keeping the change editable | Blender's [shape keys](https://docs.blender.org/manual/en/latest/animation/shape_keys/index.html), as the [third refit](../refit-v3/README.md) | The change to the narrowing is one new key. The change to each of the fifth refit's thirteen keys is put into that key, so each can still be set anywhere |
| Fitting the keys again | The fifth refit's own measures and its own estimates | Parting changes what the skin holds, so every key is settled again to the same eight volumes |
| What is inside a skin that passes through itself | The winding number: [Jacobson, Kavan and Sorkine-Hornung 2013](https://doi.org/10.1145/2461912.2461916), as the motion check uses it | The litres held twice, at rest and in every frame |
| Checking the arithmetic | Blender's [KD tree](https://docs.blender.org/api/current/mathutils.kdtree.html), its `bisect_plane`, its polygon areas and its [Boolean modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/booleans.html) | On two made-up balls, one pushed into the other: the mean, the nearest seed, the areas and the cuts agree with Blender's own, and after parting the Boolean finds nothing shared |

Two established ways to part a surface that passes through itself were found and not used: [Baraff, Witkin and Kass 2003](https://doi.org/10.1145/882262.882357), *Untangling cloth*, and [Volino and Magnenat-Thalmann 2006](https://doi.org/10.1145/1141911.1142007), which shortens the line along which two surfaces cross. Both are made for cloth in a simulation, and work from the crossing itself. Here a skin that does not cross itself is at hand, the first refit's, and nothing is simulated, so the simpler route was open. Neither was tried, and none of these papers was read in full: each is cited for where an idea comes from.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animals | The study the [fifth refit](../refit-v5/README.md#reproduce) builds under `build/`, with its six animals and their hulls, and its [`refit.json`](../refit-v5/refit.json), SHA-256 `a8fc167bcc692de8a1bdba637568cb64aa29a7d32acf507d66a0408fea8d90b4` | As the fifth refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts and never saved over. The sixth animal is copied, and the copy is changed |
| What each region should hold | The [second refit's numbers](../refit-v2/refit.json), SHA-256 `402c246023d1e05053fd0d7b5a6cc0b6da8f2797ab469d880c829d249123b96d`: volumes worked out from the hulls with the factors of Macaulay et al. (2023) | As the second refit | The same eight estimates the fifth refit was fitted to, for the same set of factors |
| What the skin did in motion before | The motion check's [`motion.json`](../refit-motion-v1/motion.json), SHA-256 `721974f5aa295e6c4d6ec9a1bc481ba5aa6b37cb3f21b4495be9d477de3c2395` | This repository's | The run fails unless the artist's animal and the fifth refit's measure here, at rest and in every frame, as that check saved them |
| The clips | The artist's four clips, and the second refit's versions of them with the feet replanted | As the model | Played as they are. No clip is changed |
| The mean, and moving a shape with its space | Shepard 1968 in *Proceedings of the 1968 23rd ACM National Conference*, 517–524. Sederberg and Parry 1986 in *SIGGRAPH '86*, 151–160 | Cited | For the idea only. Neither was read in full. The arithmetic is this study's own few lines |

No hull file is copied into this repository. No picture here shows the hulls.

## What was done

1. **The fifth refit's study is opened and its last animal copied.** The copy keeps all thirteen shape keys at the fifth refit's values. The run checks first that the study is the one the fifth refit's numbers describe, that the copy stands on the same 148 points, and that the fifth refit's skin measures here what its own numbers say, region by region.
2. **The seeds are found.** At rest the fifth refit's skin crosses itself in 283 pairs of triangles and the first refit's in 48. The 270 pairs the first refit has not are the narrowing's. The corners of their triangles are the seeds: 256 places.
3. **The seeds are gathered into folds.** Seeds within 0.6 m of each other in the first refit's skin are one fold. There are seven. Each place of the skin belongs to the fold whose seeds it lies nearest.
4. **Each move the skin has taken since the first refit is parted alike.** There are fourteen: the second refit's narrowing and the fifth refit's thirteen keys. Within 0.10 m of a seed a point takes, in place of its own move, the mean of the moves of the skin within its fold's reach. Beyond 0.30 m it keeps its own. Between, it takes part of each. All these lengths are measured in the first refit's skin, where the two sheets of a fold lie side by side.
5. **Each fold's reach is found.** The folds are taken in turn. For each, the reaches 0.15, 0.20, 0.25, 0.30 and 0.40 m are tried from the shortest, with the keys fitted again each time, until no pair between two parts of the body is left with a corner in that fold's skin.
6. **The change is kept as keys.** One new key, `Folds parted · the narrowing`, holds the change to the narrowing. Set it to nothing and the narrowing is as the second refit left it. The change to each of the thirteen keys is put into that key.
7. **Every key is fitted again**, as the fifth refit fits them and to the same estimates. Blender's own mix of the keys is compared with the arithmetic: the run fails if they are more than a tenth of a millimetre apart.
8. **The skin is measured at rest and in every frame of the four clips**, as the motion check measures it, beside the artist's animal and the fifth refit's.
9. **Other settings are tried at rest**, to say what these were chosen over.
10. **The study is saved under `build/` and opened again**, and the reopened file is checked for its keys, its volumes, its crossings, its clips and its hulls.

## Limits

- **Parted at rest, for the rest pose.** The seeds are the crossings of the skin with no clip and no pose. A crossing that only a pose makes has no seed and is not parted. The attack still takes the left thigh into the belly. The [seventh refit](../refit-v7/README.md) takes up the folds that a pose makes.
- **The first refit's skin is taken as the one that does not cross itself.** It crosses itself in 48 pairs, as the artist's does in 45: creases in the thigh, the head and the trunk. Those are left, and this refit has 32.
- **A count of pairs is not a size, and it changes with rounding.** The same skin worked out in the tool and drawn by the rig differs by up to a tenth of a millimetre, and crosses itself in 29 pairs one way and 32 the other. The litres held twice are the size.
- **A reach is found from five lengths.** A fold takes the shortest of 0.15, 0.20, 0.25, 0.30 and 0.40 m that parts it. A length between two of those was not tried. The two shoulders take different reaches, 0.15 m on the left and 0.20 m on the right: the arms are not set quite alike in the rest pose, and at 0.15 m the right shoulder still had ten pairs.
- **Where a fold ends is a choice.** Seeds within 0.6 m are one fold, all of the mean is taken within 0.10 m of a seed and none beyond 0.30 m. The trials move the last two and the result hardly changes. The first was not moved.
- **Skin near a fold loses some of its own shape.** A mean over 15 to 25 cm evens out what is smaller than that. Parted and not yet fitted again, an upper arm holds a quarter more than its estimate, and its keys are then taken a tenth of the way farther in to bring it back. Wrinkles and scales in the groin and the armpit are evened too.
- **The sheets end nearer than they lay.** Each sheet's mean leans to its own move, so the gap between two parted sheets is smaller than in the first refit. Nothing here says how wide a groin or an armpit should be.
- **Nothing slides and nothing is soft.** A real thigh does not pass into a belly: skin and what is under it move aside. This moves points of a skin once, for one pose.
- **Skin, not muscle.** No fold of skin here follows a muscle, a joint or a published soft-tissue outline.
- **Four clips, made by the artist for another body.** No clip is measured motion of any animal.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine. The copy has not been exported to the web format, and HistEclipse is unchanged.

## Reproduce

Build the [fifth refit](../refit-v5/README.md#reproduce) first. Then:

```bash
just rex-folds --film
```

```bash
just rex-folds --verify --no-views
```

```bash
just rex-folds-check
```

The first opens `build/tyrannosaurus-rex/refit-v5/adult-seat.blend`, adds the seventh animal, saves `build/tyrannosaurus-rex/refit-v6/adult-folds.blend`, reopens it, and writes the numbers, the chart, the cuts and the pictures here. It took about nine minutes here, film included. `--film` needs ffmpeg. The second builds it again and compares every number with [`refit.json`](refit.json). Both need the fifth refit's study with its hulls, which are not in this repository, so neither runs in CI. `--reach` gives every fold one reach in place of the search, `--no-trials` leaves out the other settings, and `--stride` measures one frame in so many for a quick look.

The third needs only Blender. It pushes one made-up ball into another and parts them. It checks that they then cross nowhere, that Blender's Boolean modifier finds nothing they share, that nothing is changed beyond the fade, and that a move which is the same everywhere is left alone. It checks the mean against one made from Blender's own search of the points in reach, the nearest seed against Blender's nearest, the areas against Blender's faces, a cut against Blender's own cut, and a key that holds a change against Blender's mix of it. CI is set to run it and has not yet done so.

The run fails if the study is not the one the fifth refit's numbers describe, if the fifth refit's skin or the artist's does not measure here as the earlier studies saved it, if parting would move a point the animal stands on, if a fitted volume misses its estimate, if Blender's mix of the keys is more than a tenth of a millimetre from the arithmetic, if the skin worked out and the skin drawn differ by more than four crossing pairs, or if a foot is more than 1 mm from where the fifth refit has it in any frame. Nothing in it is a pass or a fail for the animal.

The arithmetic is in [`refit_fold_maths.py`](../../../../tools/refit_fold_maths.py): the area a point stands for, the seeds, the folds they gather into, the mean of the moves in reach, the parting, and where a plane cuts a skin. The two cut drawings are made by [`refit_fold_chart.py`](../../../../tools/refit_fold_chart.py), and the chart by the motion check's [`refit_motion_chart.py`](../../../../tools/refit_motion_chart.py). Their tests on made-up shapes and on the saved numbers are in [`test_fold_refit.py`](../../../../tests/test_fold_refit.py). [`rex_folds.py`](../../../../tools/rex_folds.py) is the Blender step. It builds on [`rex_motion.py`](../../../../tools/rex_motion.py), [`rex_seat.py`](../../../../tools/rex_seat.py) and the tools before them, names this model's bones, and would need a table of names for another rig.
