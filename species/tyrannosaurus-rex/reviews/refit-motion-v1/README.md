# Refit in motion V1 · The refitted adult through every frame of its four clips

26 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](motion.json) · [Recount: the knee searches' gains under a count that has every pair](../crossing-recount-v1/README.md) · [Crossing depth: which pairs on a corner this check's count has, and which it has not](../crossing-depth-v1/README.md) · [Tenth refit: knees found again for the deeper belly](../refit-v10/README.md) · [Ninth refit: the belly brought down over its bones](../refit-v9/README.md) · [Eighth refit: knees turned out beside the body](../refit-v8/README.md) · [The eighth refit's animal written as a glTF file](../refit-export-v1/README.md) · [Seventh refit: weights shared across the folds a pose makes](../refit-v7/README.md) · [Sixth refit: folds beside the limbs parted](../refit-v6/README.md) · [Fifth refit: thighs seated on the hips](../refit-v5/README.md) · [Fourth refit: neck, tail and hips one by one](../refit-v4/README.md) · [Third refit: skin towards the bones](../refit-v3/README.md) · [Second refit: widths and feet](../refit-v2/README.md) · [First refit: lengths only](../refit-v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Corrected, 26 December 2026** — This page said that at rest the inner face of each thigh lies inside the belly. It is the left thigh alone. The [sixth refit](../refit-v6/README.md) names each crossing pair's side, and all 90 pairs of a thigh with the trunk are on the left. The rig's rest pose is a stride with the left leg forward, so the left thigh is drawn up under the belly and the right is not. The sentences that said otherwise are changed below. No number, chart or picture here is changed.

**Question** — Every refit was fitted with the rig at rest. The [fifth refit's](../refit-v5/README.md#limits) limits say that its keys are fitted at rest, that three of the four clips were looked at as numbers only, and that no test was run for the skin passing through itself. Does the refit hold when the rig moves? Does the skin pass through itself, do the bones stay inside it, and does it still hold what it was fitted to?

**Result** — It holds, and the test found a fault the refits had not looked for. Since the second refit the skin has passed through itself in two places, at rest and in every frame. The space involved is too small to change any fitted volume.

1. **The refits' skin passes through itself where the artist's hardly does.** At rest 45 pairs of the artist's triangles cross, 349 of the second refit's, 238 of the fourth's and 283 of the fifth's. Of the fifth's 283 pairs, 275 are not crossings of the artist's skin. They take in 270 of the skin's 29,356 triangles.
2. **It came with the narrowing, in two places.** The first refit changed lengths only, and its skin crosses itself as the artist's does, in 48 pairs. The second brought the hips and the shoulders in and has 349. Since then the inner face of the left thigh has lain just inside the belly, and each upper arm has lain in the skin of the chest. The third refit's keys took away a third of the pairs and nine tenths of the space. The fourth and fifth gave a little of both back.
3. **The space involved is small.** At rest the fifth refit's skin holds 3.7 litres twice, of 9,047: 0.04%. The volumes the third, fourth and fifth refits were fitted to count that space twice, and are not thrown off by it.
4. **Motion adds to it, most of all in the attack.** Over all 389 frames the fifth refit crosses itself in 284 pairs on average, and the artist's animal in 80. In the attack the fifth reaches 463 pairs and 31.5 litres held twice, which is 0.36% of what it holds. It is the crossing of the thighs with the belly that grows, from 90 pairs at rest to 224. The artist's reaches 191 pairs and 7.6 litres in the same clip.
5. **The fifth refit crosses itself a little more than the fourth.** It has more pairs in 370 of the 389 frames, 19 more on average, and holds 4.2 litres twice on average against 3.4. Seating the thighs took more of the left thigh's inner face into the belly. It has fewer pairs than the second refit in every frame.
6. **No limb passes through its fellow.** In no frame of any clip does a triangle of a left limb cross one of a right limb, in any of the four animals.
7. **The skin holds from 3.7% less than at rest to 2.8% more.** Least in the attack and most in the walk. The artist's skin ranges from 2.5% less to 1.5% more. The rig moves a skin without keeping what it holds.
8. **The feet stay where the second refit planted them.** The lowest point of the fifth refit's skin is within a thousandth of a millimetre of the second refit's in every frame.
9. **The limb bones stay covered much as at rest, with one exception.** A thigh's hull is wholly inside the skin at rest and reaches 4.2 cm out of it in the attack. The trunk's hull seems to fare worse, 24% of its corners outside at rest and 46% in the run, but it is one stiff solid on a back that bends, so the test cannot say what the ribs do.

This is a measurement of an editable file in motion. It is not a corrected Tyrannosaurus.

![Pairs of triangles that cross, and litres held twice, in every frame of every clip](motion.svg)

![At rest, with the triangles that pass through others marked: the artist's animal, the second refit and the fifth](crossing-rest.webp)

![The hips at rest: the inner face of the left thigh lies inside the belly](crossing-hips.webp)

![The chest and the arms at rest: each upper arm lies in the skin of the chest](crossing-chest.webp)

![The attack at frame 62, where the fifth refit crosses itself most](crossing-most.webp)

![The attack at frame 60](attack.webp)

![The run at frame 7, from behind and above](run-behind.webp)

[Walking, frame 18](walk.webp) · [Idle, frame 96](idle.webp) · [Running, frame 7](run.webp) · [The attack from the front and left](attack-quarter.webp) · [The attack at frame 62 from the front and left, crossings marked](crossing-most-quarter.webp)

Each picture shows three animals in metres at the same camera and the same frame of the same clip: the artist's above, the second refit's in the middle and the fifth's below. In the grey pictures the skin is a ghost and every triangle that passes through another is red. `--film` also writes a 36 second film of all four clips, the attack and the run again from other sides, and the attack with its crossings marked, under `build/`. It is not in this repository.

## Where the skin passes through itself

At rest, with no clip and no pose, where every refit was fitted. The first and third refits are measured here and in no clip:

| | Artist's | First refit | Second refit | Third refit | Fourth refit | Fifth refit |
| --- | --- | --- | --- | --- | --- | --- |
| Pairs of triangles that cross | 45 | 48 | 349 | 237 | 238 | 283 |
| Of them, not crossings of the artist's skin | – | 22 | 339 | 228 | 230 | 275 |
| Triangles in some pair, of 29,356 | 61 | 60 | 324 | 231 | 235 | 270 |
| What the skin holds, m³ | 16.835 | 15.079 | 13.154 | 9.047 | 9.047 | 9.047 |
| Space held twice, litres | 0.03 | 0.03 | 18.0 | 1.8 | 3.1 | 3.7 |
| As a share of what the skin holds | 0.0002% | 0.0002% | 0.14% | 0.02% | 0.03% | 0.04% |

Each pair is named by the parts of the body that hold its two triangles most:

| Pairs at rest | Artist's | First refit | Second refit | Third refit | Fourth refit | Fifth refit |
| --- | --- | --- | --- | --- | --- | --- |
| An upper arm with the chest | 10 | 0 | 157 | 69 | 86 | 86 |
| A thigh with the trunk | 0 | 0 | 88 | 60 | 65 | 90 |
| A thigh with itself | 18 | 32 | 46 | 49 | 48 | 61 |
| A forearm with the chest | 0 | 0 | 18 | 0 | 0 | 0 |
| An upper arm with itself | 0 | 0 | 8 | 21 | 18 | 17 |
| The trunk with itself | 4 | 4 | 4 | 11 | 7 | 16 |
| The chest or neck with itself | 0 | 0 | 8 | 19 | 7 | 5 |
| Everything else | 13 | 12 | 20 | 8 | 7 | 8 |

The numbers call the chest between the arms `neck`, because the rig's neck bones hold that skin. A left limb and a right limb are counted together, and a pair with a triangle on each side would be named apart: there is none.

The second refit made both crossings. The first refit, with the skeleton's lengths and the artist's widths, has neither: no pair of a thigh with the trunk and none of an upper arm with the chest. Narrowing the shoulders set each arm into the chest, and narrowing the hips set the left thigh's inner face into the belly. The third refit's keys more than halved the crossing at the arms and took the space held twice from 18.0 litres to 1.8. At the hips the third refit has 60 pairs, the fourth 65 and the fifth 90, as many as the second: its thighs are seated closer, and more of the left one's inner face is inside the belly.

A red patch a hand wide looks like more than it is. The inner face of a thigh lies a few millimetres inside the belly's skin over a wide area, so many triangles cross and little space is shared.

In motion, over every frame of each clip:

| Pairs of triangles that cross | Artist's | Second refit | Fourth refit | Fifth refit |
| --- | --- | --- | --- | --- |
| Idle, 192 frames | 48 to 74, mean 60 | 311 to 382, mean 348 | 205 to 284, mean 252 | 228 to 310, mean 275 |
| Walk, 72 frames | 63 to 136, mean 85 | 262 to 436, mean 319 | 172 to 318, mean 224 | 176 to 333, mean 230 |
| Run, 29 frames | 53 to 190, mean 121 | 337 to 529, mean 416 | 183 to 385, mean 281 | 191 to 407, mean 300 |
| Attack, 96 frames | 57 to 191, mean 104 | 326 to 564, mean 419 | 236 to 435, mean 319 | 267 to 463, mean 338 |
| All 389 frames | 48 to 191, mean 80 | 262 to 564, mean 365 | 172 to 435, mean 266 | 176 to 463, mean 284 |

| Space held twice, litres | Artist's | Second refit | Fourth refit | Fifth refit |
| --- | --- | --- | --- | --- |
| Idle | mean 0.0, at most 0.1 | mean 16.0, at most 18.3 | mean 2.1, at most 3.6 | mean 2.8, at most 4.7 |
| Walk | mean 0.2, at most 0.3 | mean 14.2, at most 15.0 | mean 0.6, at most 1.5 | mean 0.7, at most 1.7 |
| Run | mean 0.9, at most 5.7 | mean 13.7, at most 16.7 | mean 1.6, at most 4.8 | mean 2.2, at most 5.6 |
| Attack | mean 1.3, at most 7.6 | mean 27.9, at most 62.6 | mean 8.6, at most 28.9 | mean 10.2, at most 31.5 |
| All 389 frames | mean 0.4, at most 7.6 | mean 18.4, at most 62.6 | mean 3.4, at most 28.9 | mean 4.2, at most 31.5 |
| At most, as a share of what the skin holds | 0.05% | 0.49% | 0.33% | 0.36% |

Where the pairs are, as the mean over a clip's frames, for the artist's animal, the second refit and the fifth in that order:

| Mean pairs | Idle | Walk | Run | Attack |
| --- | --- | --- | --- | --- |
| A thigh with the trunk | 0 / 89 / 85 | 3 / 44 / 41 | 5 / 87 / 88 | 26 / 128 / 134 |
| An upper arm with the chest | 8 / 146 / 87 | 9 / 155 / 87 | 0 / 161 / 84 | 11 / 157 / 86 |
| A thigh with itself | 34 / 50 / 55 | 35 / 36 / 32 | 47 / 51 / 51 | 37 / 46 / 49 |
| An upper arm with itself | 0 / 9 / 17 | 0 / 8 / 17 | 0 / 18 / 18 | 0 / 8 / 21 |
| The trunk with itself | 4 / 5 / 14 | 9 / 7 / 20 | 9 / 8 / 20 | 8 / 7 / 19 |
| The head with itself | 8 / 8 / 8 | 8 / 9 / 8 | 8 / 9 / 8 | 16 / 17 / 16 |
| The toes with themselves | 3 / 3 / 3 | 6 / 8 / 6 | 15 / 15 / 11 | 3 / 2 / 2 |
| A metatarsus with its shank | 0 / 0 / 0 | 4 / 4 / 1 | 14 / 15 / 3 | 0 / 1 / 0 |

The crossing at the arms is the same in every clip, because the arms hardly move. The crossing at the thighs follows the legs: least in the walk, and most in the attack, where it reaches 224 pairs in one frame. The artist's own skin crosses itself too, within each thigh in every clip and at the ankle in the run, and the refits narrow the ankle's crossing.

## What it holds

| What the skin holds, against what it holds at rest | Artist's | Second refit | Fourth refit | Fifth refit |
| --- | --- | --- | --- | --- |
| At rest, m³ | 16.835 | 13.154 | 9.047 | 9.047 |
| Idle | −0.7% to −0.5% | −0.9% to −0.8% | −1.0% to −0.8% | −0.9% to −0.7% |
| Walk | +0.2% to +1.5% | −0.4% to +2.0% | −0.2% to +2.8% | −0.1% to +2.8% |
| Run | −0.5% to +1.0% | −1.4% to +1.3% | −1.6% to +1.7% | −1.4% to +1.9% |
| Attack | −2.5% to +0.0% | −2.9% to −0.5% | −3.9% to −0.3% | −3.7% to −0.2% |

The fifth refit holds between 8.71 m³ and 9.30 m³ in motion, against the 9.047 m³ it was fitted to. It is never at 9.047 m³ in a clip: even standing idle it holds 0.7% to 0.9% less, because the idle pose is not the rest pose.

The change is the rig's and not the refits'. The artist's own skin changes by four points of a percent across its clips and the fifth refit's by six and a half. Blender's [Armature modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/armature.html) has a Preserve Volume setting for what a skin loses at a bent joint. It is off on the artist's skin and on every refit's, and was not tried.

These volumes count the space a skin holds twice once for each time, as every refit's fitting did. At rest that is 3.7 litres for the fifth refit, so its 9.047 m³ covers 9.043 m³ of space.

A skin that folds through itself can also turn a pocket inside out, and the sum takes that space away. The second refit's skin does it in the attack, round 1.3 litres at most. No other skin does it round a tenth of a litre in any frame, and the fifth refit's never round more than 0.03.

## The bones inside the skin, in motion

The published hulls ride on the rig's bones. By region, for the fifth refit: the largest share of one hull's corners outside the skin, and the farthest any corner stands out.

| | Share outside at rest | At most in a clip | Farthest out at rest | At most in a clip |
| --- | --- | --- | --- | --- |
| Thigh | 0% | 2%, attack | 0.0 cm | 4.2 cm, attack frame 56 |
| Shank | 18% | 22%, run | 2.3 cm | 4.4 cm, attack frame 73 |
| Metatarsus | 14% | 19%, run | 3.1 cm | 3.1 cm |
| Foot | 86% | 87%, walk | 15.9 cm | 24.6 cm, run frame 5 |
| Upper arm | 16% | 16% | 1.0 cm | 1.0 cm |
| Forearm | 48% | 49%, run | 2.5 cm | 2.5 cm |
| Hand | 100% | 100% | 8.0 cm | 8.0 cm |
| Neck | 2% | 2% | 0.7 cm | 0.7 cm |
| Trunk | 24% | 46%, run | 12.8 cm | 14.5 cm, run frame 8 |
| Tail | 47% | 62%, attack | 5.5 cm | 8.2 cm, attack frame 44 |
| Head | 57% | 61%, attack | 22.1 cm | 22.1 cm |

The arms and the neck are covered in motion as at rest, to a point of a percent. The shank and the metatarsus lose a few points. The foot, the hand and the head are not fitted by any refit, and stand out as they did.

Two rows need care. The trunk's bones are one hull, and it rides on the pelvis bone. When the rig bends its back the hull does not, so its far end leaves the skin. Under the second refit's looser skin the same hull goes from 21% outside to 25%. Under the fifth's it goes from 24% to 46%. That says the tight skin has little room round a stiff trunk. It does not say where the ribs of a bending animal would be. The tail is four hulls on a tail that bends, and the same holds for it.

The thigh is the row that counts. Each thigh has one hull, on the thigh's own bone. It is wholly inside the skin at rest, and in the attack 2% of its corners come out, by 4.2 cm at most. In the fourth refit they come 1.2 cm out and in the second 5.5 cm.

## The technique and where it comes from

Nothing here is a new method. Each measure is an existing one, and where the tool works something out itself, that is checked against Blender on made-up solids.

| What | Source | How it is used here |
| --- | --- | --- |
| Finding where a mesh passes through itself | Blender's [BVH tree](https://docs.blender.org/api/current/mathutils.bvhtree.html) asked to `overlap` with itself. Blender's [3D Print Toolbox](https://extensions.blender.org/add-ons/print3d-toolbox/) finds its Intersections this way, in `bmesh_check_self_intersect_object` of its [`mesh_helpers.py`](https://github.com/blender/blender-addons/blob/main/object_print3d_utils/mesh_helpers.py), with a setting of 0.00001 | Every pair of the skin's triangles that cross, in every frame, at the same setting. The two calls are written here afresh. No code of the add-on's is copied |
| Which pairs count | Blender's own rule, in [`mathutils_bvhtree.cc`](https://github.com/blender/blender/blob/main/source/blender/python/mathutils/mathutils_bvhtree.cc): two triangles with two corners in common are never a pair, and two with one in common are a pair only where the square of the length of what else they share is more than the setting | Points of the skin that lie in one place are counted as one first, so triangles on either side of a seam are neighbours. At this setting a shared corner needs 3.2 mm more. The tool's check tries the rule on made-up triangles either side of it |
| What is inside a surface that passes through itself | The winding number of the surface about a point: [Jacobson, Kavan and Sorkine-Hornung 2013](https://doi.org/10.1145/2461912.2461916). For a closed surface it is a whole number, and it is two where the surface holds a point twice | Straight lines 2 cm apart are sent through the skin from side to side. Along each, the skin is entered and left, and a line that has entered twice and not left is in space held twice |
| Checking that sum | Blender's [Boolean modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/booleans.html) with its exact solver | Two made-up balls that overlap: what the lines find held twice is what the modifier's Intersect holds, and what they find held at all is what its Union holds, each to a fifth of a percent |
| What a closed skin holds | The sum the [third refit](../refit-v3/README.md) and those after it are fitted to | The lines must find the same whole, to a thousandth, in every frame, or the run fails |
| Whether the bones are inside | The [second refit's](../refit-v2/README.md) test: a ray from each corner of each published hull, with the hulls riding on the rig's bones | Run in every frame for the three refits |

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| The animals | The study the [fifth refit](../refit-v5/README.md#reproduce) builds under `build/`, with its six animals and their hulls, and its [`refit.json`](../refit-v5/refit.json), SHA-256 `a8fc167b…ea8d90b4` | As the fifth refit: the model by AnimalAnimator.com and the hulls adapted from Dempsey (2025), both CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved, and no animal in it is changed |
| The clips | The artist's four clips, and the [second refit's](../refit-v2/README.md) versions of them with the feet replanted | As the model | Played as they are. No clip is changed |
| How a crossing is found | The 3D Print Toolbox's `mesh_helpers.py` and Blender's `mathutils_bvhtree.cc` | GPL-2.0-or-later | Read as text, to learn which calls and which setting. Nothing is copied from either |
| What is inside a crossing surface | Jacobson, Kavan and Sorkine-Hornung 2013 in *ACM Transactions on Graphics* 32 (4) | Cited | For the definition only. The lines sent through the skin are this study's own few lines of arithmetic |

No hull file is copied into this repository. No picture here shows the hulls.

## What was done

1. **The fifth refit's study is opened and nothing in it is changed.** Four of its six animals are measured in every frame: the artist's, the second refit's, the fourth's and the fifth's. The other two, the first refit's and the third's, are measured at rest only, to say which step first made a skin cross itself. The run checks first that each refit's skin at rest holds what the [fifth refit's numbers](../refit-v5/refit.json) say and covers its bones as they say, that the fifth refit's 13 keys are at their fitted values, and that all six skins are the same 29,356 triangles held by the same bones.
2. **Points in one place are counted as one.** The skin keeps 28,633 points, and 14,680 places once those that lie together are joined, as the fifth refit joins them. The joining is made once, from the skin at rest, and used for every animal. In every frame the run checks that points joined at rest are still together: the farthest any came apart is far less than a millionth of a millimetre.
3. **Every frame of every clip is played.** 192 frames of the idle, 72 of the walk, 29 of the run and 96 of the attack. The artist's animal plays the artist's clips. The three refits play the second refit's versions, in which the feet were replanted.
4. **In each frame each skin is measured as the rig draws it.** Which pairs of its triangles cross, and of those which are not pairs of the artist's skin in the same frame. What it holds. How much of that it holds twice. Its lowest point. For the refits, how far each hull stands out of it.
5. **The frame in which the fifth refit crosses itself most is drawn**, with the frames looked at in the earlier refits.

## Limits

- **A count of pairs is not a size.** Two skins that lie almost on each other cross in many triangles and share almost no space. The count also depends on how finely the skin is cut into triangles, and two triangles with a corner in common count only where they share 3.2 mm more. The [crossing-depth study](../crossing-depth-v1/README.md) has since found that Blender's search has only 58% of the pairs on a corner that do share more, by the order in which each triangle's corners are listed. The [recount](../crossing-recount-v1/README.md) has since found that this leaves the count of a limb through a part of the body apart from it at rest as it was, because two triangles on one corner are never such a pair. The litres held twice are the size. The pairs say where to look.
- **A pair is named by the bones that hold its triangles.** A triangle held by the bones of two parts is given to the part that holds it most. The chest between the arms is held by the rig's neck bones, so the numbers call it neck.
- **Neighbours folded onto each other are not seen.** Blender's rule never counts two triangles with an edge in common, so a crease folded flat is missed. The fifth refit counted its 22 folded triangles another way.
- **A skin inside another without touching it is not a pair.** It would still be space held twice, and the litres would show it.
- **The lines are 2 cm apart.** Space narrower than that can fall between two lines and be missed by the litres. What the lines find a skin to hold agrees with the sum to a thousandth in every frame, and at rest to a hundredth of a percent.
- **Nothing was mended.** This study measures. Here the left thigh still lies in the belly and the arms in the chest. The [sixth refit](../refit-v6/README.md) parts those folds.
- **Whether a crossing shows from outside was not measured.** The crossings lie in the groin and the armpit, and the painted pictures here do not show them. No test says whether any shows from a given side.
- **The hulls are stiff and few.** One for the trunk and four for the tail. In motion the test is fair to the limbs, whose hulls ride on single bones that do not bend, and unfair to the back and tail.
- **The bones were not followed for the artist's animal.** Its hulls were never fitted to it.
- **Four clips, made by the artist for another body.** The second refit replanted the feet and kept everything else. No clip is measured motion of any animal, and none was made for these proportions.
- **Skin, not muscle, and nothing slides.** A real thigh does not pass into a belly: the skin and what is under it move aside. The rig moves each point by its bones alone.
- **Not checked.** No specialist has seen this. The film and the pictures were looked at on a desktop and not on a phone. The saved numbers come from one machine, measured twice there with every number the same. The copy has not been exported to the web format, and HistEclipse is unchanged.

## Reproduce

Build the [fifth refit](../refit-v5/README.md#reproduce) first. Then:

```bash
just rex-motion --film
```

```bash
just rex-motion --verify --no-views
```

```bash
just rex-motion-check
```

```bash
just rex-motion-chart
```

The first opens `build/tyrannosaurus-rex/refit-v5/adult-seat.blend`, saves nothing over it, and writes the numbers, the chart and the pictures here. It takes about 13 minutes. `--film` needs ffmpeg and takes about 7 more. The second measures again and compares every number with [`motion.json`](motion.json). Both need the fifth refit's study with its hulls, which are not in this repository, so neither runs in CI. `--draw-only` draws the pictures or the film again from the saved numbers without measuring a clip.

The third needs only Blender. On made-up solids it checks that a box alone has no crossing and that two boxes half way into each other cross on the sides that enter and no others, that boxes apart or meeting at a corner do not, that a strip bent through itself crosses there and nowhere else, and that two triangles with a corner in common are a pair either side of Blender's rule as that rule says. It then checks the space held twice against Blender's Boolean modifier on two overlapping balls. CI is set to run it and has not yet done so.

The fourth draws the chart again from the saved numbers and needs only Python. A test compares the chart here with what the saved numbers draw.

The run fails if the study is not the one the fifth refit's numbers describe, if the six skins are not the same triangles held by the same bones, if points that lie together at rest come more than a tenth of a millimetre apart, if a bone of the rig has no part of the body named for it, or if the lines sent through a skin do not find what the sum says it holds. Nothing in it is a pass or a fail for the animal.

The arithmetic is in [`refit_motion_maths.py`](../../../../tools/refit_motion_maths.py): naming the part of the body that holds a triangle, counting and naming pairs, and the lines that find what a skin holds twice. The chart is [`refit_motion_chart.py`](../../../../tools/refit_motion_chart.py). Their tests on made-up shapes and on the saved numbers are in [`test_motion_refit.py`](../../../../tests/test_motion_refit.py). [`rex_motion.py`](../../../../tools/rex_motion.py) is the Blender step. It builds on [`rex_seat.py`](../../../../tools/rex_seat.py) and the tools before it, names this model's bones, and would need a table of names for another rig.
