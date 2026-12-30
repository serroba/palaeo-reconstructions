# Bones V18 · The walking adult's skin with its corners rounded: the belly's line is smooth and as deep as it was, and the leg bones that came through the skin come a little farther through

30 December 2026 · The adult's skin on another animal's published leg bones · One slow walk · Specialist review pending

[The table](round.json) · [Bones V17: the hide used here](../v17/README.md) · [Bones V16: the skin and the walk](../v16/README.md)

The walk here is the one this project's Tyrannosaurus had until 30 December 2026. [Bones V22](../v22/README.md) moved it over to a leg let out at the hip, hangs this skin on both walks and keeps this one as the control.

**Question** — Close up, the walking adult's belly is a row of straight lines with corners between them. Can the corners be rounded without changing the animal, and do the leg bones still fit the skin?

**Result** — Yes to the first. On a copy of the skin, sharp bends fell from 8.3% to 0.4% of the belly's sides at the worst of the walk. The belly's lowest line went up by 8 mm in the middle and by 26 mm at most, and the skin holds 0.53% less. The second is a little worse than it was. Both thigh bones stay inside the skin at every frame, and the shanks and feet, which came through it before, come up to 8 mm farther through.

![Three pairs of close views, the skin as it was on the left and rounded on the right. The belly's outline has corners on the left and runs smoothly on the right. In plain green from lower down the same corners show at the belly, the knee and the hand. The ankles and toes, angular on the left, are round on the right.](corners.webp)

![The whole adult walking, above as it was and below rounded. From this far off the two look nearly alike, but for the belly's line and the ankles.](walk.webp)

## Where the corners come from

They are the artist's. The model's triangles are small on the head and large on the body, and the middle one of the belly's sides is 11.8 cm long. The skin is shaded smoothly, so no triangle shows on its face. But an outline is made of the sides themselves, and those are straight.

## How it was rounded

By Loop's subdivision, a standard scheme in computer graphics. Every triangle is cut into four, and the points are drawn towards their neighbours by fixed weights. Two rounds were run.

- **The head and jaw were left alone.** Their triangles are small already, and the teeth and lips are fine work.
- **Sharp tips stay where they are.** The scheme would shorten claws. 14 points have less than 180° of skin about them: the tips of the four fingers, of the eight toes and of the tail, and one in a fold at the left hip. These did not move.
- **The colours and the bones' hold on the skin** were carried to the new points by the same weights.

| | As it was | Rounded |
|---|---:|---:|
| Triangles | 29,356 | 241,498 |
| The middle one of the belly's sides | 11.8 cm | 2.8 cm |
| Belly bent by more than 30°, at rest | 7.8% | 0.2% |
| Belly bent by more than 30°, most in the walk | 8.3% | 0.4% |
| Whole skin bent by more than 30°, at rest | 16.4% | 1.9% |
| What the skin holds, at rest | 9.42 m³ | 9.37 m³ |

The shares are of the sides' length. The points that were there before moved by 8 mm in the middle and by 21 mm or less for nine tenths of them. One on the tail, where the triangles are largest, moved 85 mm.

Three other ways were tried and not kept. Cutting the long sides alone left small dents where large and small triangles meet. Holding the neck as well as the head left ripples behind the shoulder. Phong tessellation, which keeps every point and swells the skin between them, made the thigh lumpy.

## Whether the bones still fit

How far each bone comes out of the skin at the worst of the 319 frames, with each leg set 0.12 m farther out as in Bones V16:

| Bone | As it was | Rounded |
|---|---:|---:|
| Thighs | inside | inside |
| Right shank | 5.4 cm | 5.6 cm |
| Right metatarsus | 4.4 cm | 5.2 cm |
| Right toes | 1.6 cm | 2.2 cm |
| Left shank | 5.4 cm | 5.5 cm |
| Left metatarsus | 3.3 cm | 3.7 cm |
| Left toes | 2.5 cm | 2.9 cm |
| Hip bones | 10.7 cm | 10.9 cm |

Rounding draws a skin in, so a bone that was out comes out farther. The skin of one leg passes through the other's in 158 frames and not 160, still at the feet alone.

## In Blender

The scene holds one animal with two skins, as it was and rounded, in the leathery hide of Bones V17 and on the same bones. It was saved, opened again and held against the arrays at four frames, and no corner was off by more than a thousandth of a millimetre. A film of the walk, one skin above the other, was drawn and is not in the repository.

The skin and the scene of Bones V16 and V17 are unchanged. The rounded skin is a copy beside them.

## What this does not show

- **Whether the belly was round.** Nothing here comes from a fossil. A smooth line looks more like an animal, and that is all it is.
- **A new shape.** The slight wave at the lowest part of the belly is the artist's and is still there.
- **That nothing small was lost.** The fingers and the edges of the claws are rounder than the artist made them, though their tips stayed.
- **A better fit at the ankle.** The bones there are of another animal and still come through.
- **The leg against the belly.** Whether their skins meet was not asked, as in Bones V16.
- **The source of the scheme was not read.** Its weights were taken from the program library [trimesh](https://trimesh.org/trimesh.remesh.html), and what it is from [Wikipedia's page](https://en.wikipedia.org/wiki/Loop_subdivision_surface).

## How it was checked

- **The sums** have 27 tests, on nets small enough to work out by hand and on a made-up leg. One holds a full rounding against trimesh's own. Nine more hold this page, the README and the roadmap to the saved table.
- **The table** was found twice over from the arrays and came out the same.
- **The scene** is saved, opened again and held against the arrays. On a made-up animal the check notices nine spoiled scenes.
- **69 planned breaks** were made in copies, 54 in the sums and the table and 15 in the scene. Of the first set 17 went unnoticed. One of them lay in code that could never run, which was taken out. The scene's check had also compared the rounded skin with itself, and now asks by another way. All 69 are noticed.
- **The pictures and the film** were looked at. That the belly looks better is a matter of the eye.

## Files and commands

```bash
just bones-skin-read
just bones-skin
just bones-round
just bones-round-view --publish docs/bones/v18 --film
```

The adult is by [AnimalAnimator.com](https://animalanimator.com), CC BY 4.0, changed here as the refits' pages say. The leg bones are those of Hutchinson and others (2017), whose DOI record gives CC BY 4.0 and whose figshare record states no licence. [All credits](../../../CREDITS.md).
