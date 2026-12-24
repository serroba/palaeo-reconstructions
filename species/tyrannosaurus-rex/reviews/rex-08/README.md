# REX-08 · Landmarks on the adult head

24 December 2026 · Adult T. rex · Blender 5.2.3 LTS · Baseline `dd65f25` · **Specialist review pending** · [Landmark table](landmarks.json) · [Evidence](../../evidence.json)

**Question** — What on the current adult can a documented skull and lower jaw be compared against? The rig turns the lower jaw about one fixed line through a single point on the midline. The [table](landmarks.json) records that hinge, 20 landmarks, 38 painted crowns in four rows and the clearance between the rows at frames 67, 92 and 151, all in file units. The adult was not changed. Every point is read from the rig or measured on painted skin. None of it is bone, the model has no calibrated scale and no specialist has reviewed these choices.

| Frame | Left | Front | Right |
| --- | --- | --- | --- |
| 67 · Parting | ![Left view at frame 67](views/67-left.webp) | ![Front view at frame 67](views/67-front.webp) | ![Right view at frame 67](views/67-right.webp) |
| 92 · Open jaw | ![Left view at frame 92](views/92-left.webp) | ![Front view at frame 92](views/92-front.webp) | ![Right view at frame 92](views/92-right.webp) |
| 151 · Rest | ![Left view at frame 151](views/151-left.webp) | ![Front view at frame 151](views/151-front.webp) | ![Right view at frame 151](views/151-right.webp) |

Magenta marks are read from the rig. Yellow marks are measured on the skin and stand in for bone. Orange and cyan lines join the tips of the upper and lower crowns. The white dashed line in the front view is the mirror plane fitted to the head skin. The camera, scale and light are fixed to the head, so the head stays still from frame to frame and the body moves behind it. The marks are drawn on a sheet in front of the camera. They show through the skin, which is how the pivot can be seen.

## Axes and units

Lengths are file units of `source/adult.blend`. The animal is about one unit long. In the file +Z is up, the body faces −Y and the animal’s left is +X.

The stored pose is not a neutral one. The head is turned 23.39° to the animal’s right and pitched up 5.71°, and the jaw hangs 39.28° open from the study rest. The table therefore uses the head frame of the lip tools. Its origin is the jaw pivot. +x points to the animal’s right, +y forward along `DEF-head` and +z up. It moves with the head. Points on the lower jaw are given in the same axes fixed to `DEF-jaw`, which is where they sit at the study rest of +11.2°. The table holds the matrix from the head frame to file axes for the stored pose and for each measured frame.

## The jaw in the rig

One bone, `DEF-jaw`, moves the lower jaw. It is a child of `DEF-head`. Its three tongue bones deform the tongue mesh only.

| Value | Head frame | File axes, stored pose | Found |
| --- | --- | --- | --- |
| Pivot | (0, 0, 0) | (−0.0249, −0.3503, 0.2846) | Rig. Head of `DEF-jaw` |
| Axis | (1, 0, 0) | (−0.9179, 0.3969, 0.0000) | Rig. The bone’s own x axis |
| Where the hinge line leaves the skin | 0.0524 to the right, 0.0546 to the left, 0.1070 apart | | Rig line cast onto the skin |

A positive turn about the axis closes the jaw. Through all four source clips the pivot stays where it is against the head bone, to the sixth decimal place, and the rotation leaves this axis by less than 0.00001°. The jaw is a plain hinge. It does not slide.

| Pose | Jaw angle | Opening from the study rest |
| --- | ---: | ---: |
| Face loop frame 67 · Parting | +1.14° | 10.06° |
| Face loop frame 92 · Open jaw | −9.65° | 20.85° |
| Face loop frame 151 · Rest | +11.20° | 0.00° |
| Face loop at its widest, frame 96 | −9.70° | 20.90° |
| Face loop frame 0 and jaw study Rest reference, `01_Idle` frame 0 | +7.92° | 3.28° |
| Jaw study Bite sample, `04_Attack` frame 48 | +14.42° | 3.22° past the rest |
| Jaw study Wide gape, `04_Attack` frame 34 | −47.58° | 58.78° |
| Lip study Parted | 0.00° | 11.20° |
| Face studio jaw dial at its limit | −12.80° | 24.00° |
| Stored pose | −28.08° | 39.28° |

The jaw angle is the one the lip tools use: the x rotation of `DEF-jaw` against `DEF-head`, larger when more closed. The face loop is `lip_motion.opening` laid over `01_Idle`, as the face studio builds it. Across the source clips the angle runs from +7.92° to +9.42° in `01_Idle`, +5.52° to +7.32° in `02_Walk`, −1.08° to +1.91° in `03_Run` and −47.58° to +14.42° in `04_Attack`.

## Landmarks

| Landmark | x | y | z | Found | Stands in for |
| --- | ---: | ---: | ---: | --- | --- |
| Jaw pivot | 0.0000 | 0.0000 | 0.0000 | Rig | The two jaw joints. The rig has one point on the midline |
| Hinge line leaves the skin, right | 0.0524 | 0.0000 | 0.0000 | Rig line on the skin | A right jaw joint, if this hinge line were kept |
| Hinge line leaves the skin, left | −0.0546 | 0.0000 | 0.0000 | Rig line on the skin | A left jaw joint, if this hinge line were kept |
| Head and neck joint | 0.0000 | −0.0244 | 0.0577 | Rig. Head of `DEF-head` | The back of the skull where it meets the neck |
| Snout tip | −0.0007 | 0.1668 | 0.0541 | Skin. Foremost point that moves only with the head | The front of the upper jaw bone |
| Lower jaw front | −0.0003 | 0.1421 | 0.0065 | Skin. Foremost point that moves only with the jaw | The front of the join between the two halves of the lower jaw |
| Eye, left | −0.0307 | 0.0544 | 0.0898 | Centre of the eyeball mesh, radius 0.0081 | The left eye socket |
| Eye, right | 0.0306 | 0.0544 | 0.0901 | Centre of the eyeball mesh, radius 0.0081 | The right eye socket |

The lower jaw front is in the jaw frame. In the head frame it sits at (−0.0003, 0.1411, −0.0184) at frame 67, (−0.0003, 0.1352, −0.0445) at frame 92 and (−0.0003, 0.1421, 0.0065) at frame 151. The snout and chin are blunt, 0.016 and 0.013 wide just behind their foremost points, so only their fore and aft position means anything.

Five straight distances between these points may help a later choice of scale. Snout tip to head and neck joint is 0.1912. Snout tip to pivot is 0.1754. Lower jaw front to pivot is 0.1423. The hinge line crosses 0.1070 of head. The eye centres are 0.0613 apart. Each is a distance between stand-ins, not a skull measurement.

## Tooth rows

The model has no separate teeth. The skin is one welded surface of 14,680 vertices, and the crowns are sculpted into it and painted in the head material. The tool counts a crown where a tip stands at least 0.001 clear of the dip to its neighbour, the tip is ivory in the base colour and the ivory patch is ringed by gum. Close renders of the upper left row, the lower right row and the lower front were compared with the count by eye and agreed. The crowns are numbered from the front: UR, UL, LR and LL for upper and lower, right and left.

| Row | Crowns | First tip | Middle tip | Last tip | Along the tips | Fore and aft |
| --- | ---: | --- | --- | --- | ---: | ---: |
| Upper right | 10 | UR1 (0.0082, 0.1593, 0.0347) | UR5 (0.0295, 0.1271, 0.0157) | UR10 (0.0244, 0.0755, 0.0360) | 0.1083 | 0.0838 |
| Upper left | 9 | UL1 (−0.0032, 0.1589, 0.0391) | UL5 (−0.0279, 0.1198, 0.0153) | UL9 (−0.0239, 0.0770, 0.0364) | 0.1080 | 0.0819 |
| Lower right | 10 | LR1 (0.0035, 0.1299, 0.0237) | LR5 (0.0182, 0.1052, 0.0215) | LR10 (0.0217, 0.0560, 0.0270) | 0.0877 | 0.0739 |
| Lower left | 9 | LL1 (−0.0076, 0.1314, 0.0234) | LL5 (−0.0204, 0.0955, 0.0280) | LL9 (−0.0237, 0.0569, 0.0263) | 0.0880 | 0.0746 |

Upper tips are in the head frame and lower tips in the jaw frame. The table lists every crown with its tip, the centre of its gum line, its height from 0.0026 to 0.0182 and its tip at each frame.

Three things limit how well the crowns can be told apart.

- Touching crowns share one patch of ivory: LR1 to LR4, LL3 to LL5, UL8 with UL9 and LR9 with LR10. The tool gives each face of a shared patch to the nearest tip, so their gum lines are less certain than their tips.
- One tooth-shaped peak on the upper left, at (−0.0241, 0.0931, 0.0277), is painted as gum. It stands 0.0045 clear, and the right row has UR8 at the matching place. It is listed in the table and not counted. Counting it would give ten on each side above.
- The lower right has three small crowns at the front where the lower left has two. That leaves ten against nine below.

## Clearance between the rows

The stations are the ones in the [lips-v1](../lips-v1/README.md) contact table: rear from 0.055 to 0.080 forward of the pivot, middle from 0.080 to 0.130 and front beyond 0.130. A crown belongs to the station it sits in within its own frame, so the same crowns are compared at every pose.

| Frame | Station | Tip gap, right | Tip gap, left | Nearest tip to the other jaw, right | Nearest tip to the other jaw, left | Crossing pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 67 | Rear | 0.0218 | 0.0212 | 0.0224 | 0.0215 | 0 |
| 67 | Middle | 0.0070 | 0.0044 | 0.0151 | 0.0141 | 0 |
| 67 | Front | no lower crown | 0.0167 | 0.0307 | 0.0207 | 0 |
| 92 | Rear | 0.0324 | 0.0326 | 0.0316 | 0.0313 | 0 |
| 92 | Middle | 0.0256 | 0.0232 | 0.0334 | 0.0319 | 0 |
| 92 | Front | no lower crown | 0.0417 | 0.0483 | 0.0388 | 0 |
| 151 | Rear | 0.0119 | 0.0112 | 0.0136 | 0.0126 | 0 |
| 151 | Middle | −0.0133 | −0.0127 | 0.0083 | 0.0003 | 0 |
| 151 | Front | no lower crown | −0.0066 | 0.0179 | 0.0104 | 0 |

The tip gap is the height of the lowest upper tip above the highest lower tip in that station. A negative gap means the tips pass each other. The nearest tip column is the shortest distance from any crown tip in the station to the skin of the other jaw, its crowns included. Crossing pairs repeat the lips-v1 count of intersecting triangles for both sides together.

At rest the middle crowns pass each other by 0.013 without touching, because the lower row sits inside the upper one. No crown passes through the other jaw at any of the three frames. On the left the margin is thin: at rest the tip of UL7 is 0.0003 from the side of the crown LL5. Closing the jaw in steps of 0.1° with the body held at idle, the first crossing appears at +11.9° in the middle station. At the Bite sample of +14.42° UL7 passes through the lower jaw and the count is 0, 21 and 0, the same as the lips-v1 table.

## Left and right

The tool mirrors the skin across a plane, measures from each mirrored vertex to the nearest skin and moves the plane until the fit stops improving.

| Skin | Vertices | Yaw of its mirror plane to the right | Typical mismatch | 95% within | Largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head only | 4,145 | 1.55° | 0.0007 | 0.0039 | 0.0206 |
| Head only, snout forward of 0.08 | 1,971 | 2.15° | 0.0006 | 0.0033 | 0.0070 |
| Head only, behind 0.08 | 2,174 | 0.83° | 0.0007 | 0.0048 | 0.0194 |
| Lower jaw only | 1,422 | 0.37° | 0.0006 | 0.0028 | 0.0098 |

The yaw is measured from the rig’s fore and aft axis. The head skin is close to symmetric, but not about the rig’s own plane. Its midline swings to the animal’s right toward the snout. At 0.15 forward of the pivot it lies 0.0035 to the right of the rig’s. Mirrored about the rig’s plane the typical mismatch of the head doubles to 0.0015. The snout and the back of the head disagree by 1.3°, so the head is slightly bent as well as turned. The lower jaw skin follows the rig more closely. Its plane is 1.25° from the head’s.

- The hinge axis is square to the rig’s plane. It is 1.55° from square to the head skin’s mirror plane.
- The eyeballs follow the rig. Mirrored about the rig’s plane their centres agree to 0.0003. About the head skin’s plane they are 0.0024 apart.
- In the middle station the lower row sits 0.0134 inside the upper row on the right and 0.0059 on the left. The lower teeth are set about 0.004 toward the animal’s left of the upper teeth, which is why the left side nearly touches at rest and the right side has 0.0083 to spare.
- Each crown’s mirror image lands 0.0010 to 0.0097 from the nearest crown on the other side.

## Proxies and unknowns

Every landmark above is a proxy. The pivot, axis and head and neck joint are an animator’s rig. The snout tip, lower jaw front and tooth tips are painted skin. The eyes are the centres of two eyeball meshes.

These cannot be located on this model and are listed as unknown in the table.

| Unknown | Why |
| --- | --- |
| The two jaw joints | No bone is modelled. The rig turns the jaw about one line through a point on the midline |
| The back of the skull | The skin runs unbroken into the neck. Only the rig’s head and neck joint can be given |
| The rims of the eye sockets | The skin shows eyelids around an eyeball. No bony rim can be told from them |
| The join between the two halves of the lower jaw | The chin is one continuous skin. Only its foremost point is given |
| Tooth sockets and the bone edge that holds them | Crowns rise from painted gum. Where gum ends and bone begins is not modelled |
| Tooth positions with no visible crown | Only crowns that stand clear and are painted ivory can be counted |
| The corner of the mouth | The cheek is a band of blended weights with no marked corner. It was not measured |
| Scale | File units only. No cited measurement has calibrated the model |

## What a fit should expect

- The pivot is a single point on the hinge line, 0.0006 to the right of the head skin’s midline. The last lower crowns are about 0.056 ahead of it and the last upper crowns about 0.076. The crown tips lie 0.015 to 0.039 above its level. The eyes are 0.054 ahead and 0.090 above.
- The upper rows reach 0.159 forward and the lower rows stop at 0.130 to 0.131. The four front upper crowns on each side have no lower crown beneath them. LR1 falls 0.0001 short of the front station, so the right front station holds upper crowns only.
- The crowns are part of the skin and move with its weights. The upper crowns follow the head alone. The last lower crowns do not follow the jaw alone: LR9, LR10 and LL9 have jaw weights as low as 0.91 to 0.95 and lag the hinge by up to 0.0035 at the three frames. Every other lower crown follows the hinge to 0.00001.
- 1,857 skin vertices between the jaws share their weight with other bones. The cheeks and throat stretch as the jaw turns. They are not a second joint.

## Reproduction

`blender` is Blender 5.2.3 LTS, the version in `.blender-version`. Run from the repository root.

```sh
# Measure. Writes build/tyrannosaurus-rex/rex-08/landmarks.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/rex_landmarks.py --

# Measure and fail if the table in this folder differs
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/rex_landmarks.py -- --verify

# Measure, render the nine views and replace the table and views in this folder
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/rex_landmarks.py -- --views --publish

# Check the arithmetic and the table without Blender
python3 -m unittest tests.test_rex_landmarks
```

- The tool copies `source/adult.blend` to `build/tyrannosaurus-rex/rex-08/adult-copy.blend`, opens the copy with scripts disabled and saves no Blender file. It stops if the adult’s checksum changes while it runs. The adult’s SHA-256 is `6ba7a12547f0fd99d21e18154994bd48978d835668b02e8a9b52a4e49c224994`.
- The table is rounded to six decimal places and carries no date. Repeated runs on one machine wrote the same bytes. `--verify` allows 0.000002 for other machines.
- The views are 1400 × 1000, orthographic, rendered with Cycles on the CPU at 24 samples and denoised. The centre is (0, 0.075, 0.03) in the head frame. The side views are 0.36 wide, 3,889 pixels to a file unit. The front view is 0.26 wide, 5,385 pixels to a file unit. One sun follows the camera. The table records each camera. Two renders of a view differ by render noise, at most 28 of 255 levels and under 1.1 on average, so the pictures are not identical byte for byte. The marks are placed from the table and do not move.
- [`tools/rex_landmark_maths.py`](../../../../tools/rex_landmark_maths.py) holds the arithmetic and [`tests/test_rex_landmarks.py`](../../../../tests/test_rex_landmarks.py) tests it.

## Limits

- File units. Nothing here is a length of a real animal, and no measurement in this folder should be read as one.
- The jaw is an artist’s. One hinge on the midline was chosen for animation. A real lower jaw meets the skull at two joints, and this model does not show where.
- There is no bone. Skin thickness is unknown at every landmark, so none of them can be moved onto a bone surface from this model alone.
- The crowns are found by shape and paint. The thresholds were set by looking at this model. A crown lower than 0.001, hidden by gum or painted another colour is not counted. A gum line is the edge of the paint.
- The mirror planes describe the skin. They cannot say which side is the better one, and they depend on which part of the head is fitted.
- Clearances were measured at three frames of the face loop and six held poses. The idle and walk loops were not swept here.
- The views are aids for finding the landmarks. They are not evidence of anatomy.
- No specialist has reviewed the landmarks, their names or what they stand in for.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Marks, labels, lighting and framing added for this study. The model is unchanged. [Credits](../../../../CREDITS.md).
