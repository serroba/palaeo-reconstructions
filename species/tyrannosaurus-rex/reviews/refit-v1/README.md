# Refit V1 · The licensed adult with one published skeleton's lengths

25 December 2026 · Adult T. rex · Blender 5.2.3 · Local study, not a release candidate · Specialist review pending

[Every number](refit.json) · [The skeleton's lengths](skeleton.json) · [Second refit: widths and feet](../refit-v2/README.md) · [This refit given sixteen other skeletons](../../../../docs/second-skeleton/v1/README.md) · [Its rule for joints on bones whose joints are published](../../../../docs/bones/v1/README.md) · [Body estimated from the same bones](../../../../docs/body-volume/tyrannosaurus/README.md) · [Editable master](../../source/adult.blend) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — The [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md#the-licensed-adult-beside-it) found that no single scale fits the licensed adult to a published skeleton. Can a copy of the adult be given that skeleton's lengths, segment by segment, and still stand, walk and keep its skin?

**Result** — Partly.

1. **The lengths fit.** Sixteen lengths of the copy are within 0.02% of the skeleton's: neck, tail, and on each side thigh, shank, metatarsus, longest toe, upper arm, forearm and hand. No bone was turned, so every clip plays with the artist's joint angles. The skin follows without tearing in idle and walk.
2. **The widths do not.** Only lengths were changed. The copy's hips are 1.25 m apart against 0.72 m in the skeleton, its shoulders 1.45 m against 0.64 m, and its trunk is 2.32 m wide against a trunk hull 1.34 m wide. It holds 15.1 m³, down from 16.8 m³, against 8.6 to 10.1 m³ estimated from the same bones.
3. **The walk is not right.** With longer thighs and shorter feet at the same joint angles, a foot the artist planted is left hanging: up to 4.5 cm in idle, 16.2 cm in the walk and 19.7 cm in the run. Keeping both feet down needs the legs solved again, which this study does not do. The [second refit](../refit-v2/README.md) does.
4. **The head is still not a skull's shape.** Scaled evenly, the head must stay at 0.72 of the artist's for its outline to hold the skull's hull at all. At that size 57% of the hull's corners are still outside the skin itself, by up to 22 cm, through the cheeks and the top of the head.

This is a measured comparison and an editable file. It is not a corrected Tyrannosaurus.

![Standing, from the left: the artist's adult above, the refitted copy below](side.webp)

![The same pose with the skin ghosted and the published bone hulls set on each rig](side-bones.webp)

![From above: the thigh hulls stand outside the trunk hull because the rig's hips are wider than the skeleton's](above-bones.webp)

![Walking, frame 18 of the walk clip, with the bone hulls](walk-bones.webp)

[Walking, painted](walk.webp) · [Standing, from the front and left](quarter.webp)

Each picture shows the two animals in metres at the same camera, the same frame and the same joint angles. `--film` also writes a 21 second film of the walk and a turn, with and without the bones, under `build/`. It is not in this repository.

## What was used

| | Source | Rights | Read here |
| --- | --- | --- | --- |
| Model | [`adult.blend`](../../source/adult.blend), SHA-256 `6ba7a125…224994`, by AnimalAnimator.com | CC BY 4.0. See [credits](../../../../CREDITS.md) | Opened without running its scripts. Never saved over |
| Skeleton | Dempsey, [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2), version 2, 2025. `Tyrannosaurus.obj` in `Theropods.zip`, SHA-256 `6f9b606b…46302a` | CC BY 4.0 in the [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.27283401.v2). The licence a visitor to Figshare is shown is not verified | In memory, after a checksum test |

No hull file is copied into this repository. [`skeleton.json`](skeleton.json) holds fourteen lengths, four widths and twelve joint positions read from the hulls. The pictures show the hulls as drawn solids. The hulls themselves are written under `build/`, which is not tracked.

The skeleton is a composite sculpted for its authors' study, 11.52 m from snout to tail tip, with the back level and the limbs hanging straight. The [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md#what-was-used) says more about it.

## What was done

**Scale** — One file unit of the model is taken as 10.798 m. That makes the model's trunk, from its hip pivots to its shoulder pivots, as long as the skeleton's: 2.286 m. The trunk is not changed.

**Lengths** — A limb segment of the skeleton runs from the middle of the gap or overlap between two hulls to the next. The same segment of the model runs from one rig pivot to the next. Each bone of the copy is stretched along the line to its next pivot by the ratio of the two, and whatever hangs from it is carried along. Left and right are fitted separately, because the rig's two sides differ in length.

| Part | Artist's, m (left / right) | Skeleton, m | Made this many times longer |
| --- | --- | --- | --- |
| Thigh | 1.232 / 1.202 | 1.338 | 1.086 / 1.113 |
| Shank | 1.130 / 1.128 | 1.184 | 1.048 / 1.049 |
| Metatarsus | 0.979 / 0.990 | 0.706 | 0.722 / 0.714 |
| Longest toe | 0.925 / 0.776 | 0.669 | 0.723 / 0.862 |
| Upper arm | 0.374 / 0.387 | 0.317 | 0.846 / 0.819 |
| Forearm | 0.427 / 0.369 | 0.203 | 0.475 / 0.549 |
| Hand | 0.245 / 0.227 | 0.298 | 1.217 / 1.313 |
| Neck | 1.296 | 1.111 | 0.893 |
| Tail | 5.779 | 6.947 | 1.234 |
| Head | 2.064 long | 1.297 long | 0.720, every way |

The toes and hands are scaled evenly, so their claws keep their shape. The other segments keep their girth. Snout to tail tip the copy is 11.18 m in its stored pose, in which the neck and tail curve. The artist's is 10.78 m.

**Skin** — The skin is worked out again from the artist's own weights: each point follows every bone that holds it, by its share. The rig's rest bones are then moved to the new pivots without being turned. Drawn by the rig at rest, the new skin is within 0.00000006 file units of the skin that was stored.

**Head** — The head, jaw, tongue and eyes are scaled evenly about the joint with the neck. Matching the box round the head to the box round the skull's hull gives 0.65, and leaves the hull standing out of both cheeks. So the head is made the smallest whose convex outline still holds the hull, with the skull's length laid along the head bone and no allowance for skin. That gives 0.72. Tipping the skull was tried and rejected: left free, the fit tipped it 48°, which is not a way a skull sits in a head. The head bone points within 1.1° of the snout tip.

**Neck** — The neck's bones are shortened, and their skin is narrowed step by step from the trunk towards the head: 0.97, 0.90, 0.83 and 0.76 of the artist's girth. Without this the smaller head sits on a neck wider than itself. This is a choice of this study and rests on no measurement.

**Ground** — Each clip is copied for the refitted animal. The copy's pelvis is keyed on every whole frame and moved up or down by the gap between the two animals' lowest points, so the lower foot of the copy always touches the ground the artist's touches.

| Clip | Pelvis moved, m | Lowest points apart after, m | A planted foot left hanging, cm |
| --- | --- | --- | --- |
| Idle | −0.143 to −0.141 | 0.0000005 | 4.5 |
| Walk | −0.171 to −0.019 | 0.0000004 | 16.2 |
| Run | −0.182 to +0.017 | 0.0000005 | 19.7 |
| Attack | −0.192 to −0.142 | 0.0000006 | 4.5 |

## The bones inside the skin

The published hulls are set on each rig at rest: the trunk's between the hip and shoulder pivots, the neck's and tail's along the back, each limb hull along its bone, the right side as published and the left mirrored. The skull is laid along the head bone and slid to where the least of it stands outside the skin.

| Region | Artist's: corners outside | farthest, m | Refit: corners outside | farthest, m |
| --- | --- | --- | --- | --- |
| Tail | 82% | 1.17 | 46% | 0.07 |
| Head | 31% | 0.16 | 57% | 0.22 |
| Trunk | 16% | 0.13 | 16% | 0.13 |
| Feet | 66% | 0.09 | 79% | 0.14 |
| Hands | 100% | 0.10 | 100% | 0.08 |
| Forearm | 0% | 0.00 | 25% | 0.03 |
| Metatarsus | 4% | 0.02 | 6% | 0.03 |
| Shank | under 1% | 0.05 | 4% | 0.01 |
| Neck, upper arm | 0% | 0.00 | under 1% | 0.00 |
| Thigh | 0% | 0.00 | 0% | 0.00 |

The tail is where the refit helps most. The artist's tail is 1.17 m too short to hold its bones, and the refitted tail holds them to within 7 cm. The head got worse by this measure: the artist's large head has room round the skull, and the smaller head does not. The mouth is open in the stored pose and the hull is one convex solid round the whole head, so part of it always spans the gap between the jaws.

This table was worked out again when the [second refit](../refit-v2/README.md#the-bones-inside-the-skin) corrected the test for a corner being inside the skin. The first test called corners outside where the skin overlaps itself, and a ray that grazed an edge could miscount. The cells for the feet, forearm, shank, neck, thigh and upper arm changed, none by more than 5 cm or by a whole point. No other number on this page changed.

## Limits

- **Lengths only.** Girth, the distance between the hips and between the shoulders, the depth of the chest and the shape of the head are the artist's. The pictures from above show the thigh hulls well outside the trunk hull for that reason.
- **Pivots are not joints.** The rig's 84 bones were placed to animate a skin. This study treats their pivots as joint centres because nothing else is available. The trunk's hull stands 13 cm outside the skin at those pivots in both animals.
- **One skeleton.** The lengths come from one composite model. Another specimen would give other factors. The hulls are convex and overstate every bone.
- **The feet.** A planted foot is left up to 16 cm off the ground in the walk and 20 cm in the run. The joint angles were made for other proportions.
- **Left and right.** The rig's joints are not mirror images of each other and the artist's skin is. Fitting each side's joints exactly made the left toes 0.72 and the right 0.86 of the artist's, so the skin of the left foot is 0.88 times the right's and of the left hand 0.79 times, where the artist's are 1.02 and 0.90. The [second refit](../refit-v2/README.md) uses one factor for both sides.
- **Choices of this study.** The neck's taper, sizing the head by its outline, no allowance for skin over the skull, even scaling of hands and toes, and fitting left and right separately.
- **Sixteen other skeletons have since been given to this tool.** The [other-skeletons study](../../../../docs/second-skeleton/v1/README.md) ran it as it is on the other theropods of the same archive. Fourteen reach it. It passes on five. It refuses four whose arm would be scaled more than four times, as it says it will. On five its own check of the neck fails: the neck comes out 2.5% to 4.0% long where 0.5% is allowed. This tool solves the neck's factor as if the place on the back's line nearest the shoulders kept its distance along the neck's bones. On the artist's animal that place is on the second neck bone. Once the bones are stretched 1.20 times or more the first bone is the nearer, the place is 0.0061 file units farther back, and the neck reads long by that. Stretched 0.89 times, as here, the place moves by 0.00002 file units, and that is the 0.02% by which this page's neck is off. It is not corrected.
- **The rule for joints has since been set beside published ones.** The [bones study](../../../../docs/bones/v1/README.md) applied it to the bones of a published model of this animal's leg, whose joint file gives each joint's centre. On those bones the rule puts the hip 9.5 cm above the published centre and the knee 5.9 cm below, so the thigh comes out 12.7% longer and the shank 3.9% shorter than between the centres. The lengths this refit read from the hulls keep the rule's proportion. Nothing here was changed for it.
- **Not checked.** No specialist has seen this. It has not been viewed on a phone. The copy has not been exported to the web format, and HistEclipse is unchanged.

## Reproduce

The archive is the one the [body estimate](../../../../docs/body-volume/tyrannosaurus/README.md#reproduce) uses.

```bash
just rex-refit build/sources/dempsey-figshare-27283401-v2/Theropods.zip --film
```

```bash
just refit-check
```

The first reads the skeleton, builds `build/tyrannosaurus-rex/refit-v1/adult-refit.blend` with both animals, their clips and the bone hulls, reopens it, and writes the numbers and pictures here. `--film` needs ffmpeg. The second refits the adult again from the saved lengths and compares every number with [`refit.json`](refit.json). It needs no download and draws nothing. CI is set to run it and has not yet done so.

The arithmetic is in [`refit_maths.py`](../../../../tools/refit_maths.py) and [`bodyvolume/lengths.py`](../../../../tools/bodyvolume/lengths.py), with tests on made-up shapes in [`test_refit.py`](../../../../tests/test_refit.py) and [`test_lengths.py`](../../../../tests/test_lengths.py). [`rex_refit.py`](../../../../tools/rex_refit.py) is the Blender step. `lengths.py` also read Allosaurus and Velociraptor from the same archive without a change. The Blender step names this model's bones and would need a table of names for another rig.
