# Bones V22 · The Tyrannosaurus walks with its hip let out from here on: its skin fits the leg bones as it did, and the skins of its two shanks pass through each other in far fewer frames

30 December 2026 · The adult's skin on another animal's published leg bones · A walk made by a rule, not a recording · Specialist review pending

[The table](new_walk.json) · [Bones V21: the leg let out at the hip](../v21/README.md) · [Bones V18: the skin used here](../v18/README.md) · [Bones V11: the walk until now](../v11/README.md)

The walk here is the one this project's Tyrannosaurus had for part of 30 December 2026. [Bones V26](../v26/README.md) moved it over again, to a body that keeps going, and keeps this one as the control.

**Question** — [Bones V21](../v21/README.md) let the leg out at the hip and its bones passed through the hip bones less often. That was bone alone. If the project's Tyrannosaurus goes over to that walk, does its skin still fit, and does anything found on the old walk turn over?

**Result** — It fits as it did, so the walk was moved over. Both thigh bones stay inside the skin at all 319 frames, and the bones that came through it at the ankles come through by the same few centimetres. With the hips as the scan has them, the skins of the two shanks pass through each other in 131 frames where it was 236. The thighs and the feet are no better than they were. What swinging the tail can do is unchanged.

![Above, the adult from in front on both walks, one foot passing the other. The two look nearly alike, but there is more room between the legs on the right. Below, the whole adult from the side on the new walk.](walk.webp)

![Four pairs of leg skins from in front, the animal's right leg green and its left sand. With the hips as scanned the thighs touch on both walks, and the shanks touch on the old one and are just apart on the new. With each leg 12 cm farther out only the feet touch.](legs.webp)

## What moved and what stayed

The rule that poses the leg now leans the hip out by 22.5°, the middle of what the leg's own file allows, where it leaned to no side. The steps, the ground under each foot, the width of the hips and the 319 frames are the same. So are the skin, its hide and its rounding.

**Of the four amounts Bones V21 tried, this one comes from the Tyrannosaurus's own file.** The alligator's amount clears the pubis altogether, but it is another animal's. Nothing here says that this is how the leg stood.

**The old walk is kept as the control.** One small file, `tools/bones/walks.py`, now says which walk is in use and which was. Bones V11 to V18 were made on the old walk and still are, and their tables have not changed.

## Whether the skin still fits

How far each bone comes out of the skin at the worst of the 319 frames:

| Bone | Old walk | New walk |
|---|---:|---:|
| Thighs | inside | inside |
| Right shank | 5.6 cm | 5.6 cm |
| Right metatarsus | 5.2 cm | 5.2 cm |
| Right toes | 2.2 cm | 2.2 cm |
| Left shank | 5.5 cm | 5.5 cm |
| Left metatarsus | 3.7 cm | 3.7 cm |
| Left toes | 2.9 cm | 2.9 cm |
| Hip bones, hips as scanned | 7.8 cm | 8.6 cm |
| Hip bones, each leg 12 cm farther out | 10.9 cm | 10.9 cm |

The hip bones come out between the legs, where the pubis points down. With the hips as scanned they come 8 mm farther out than before, which is the one number that got worse.

The skin moves with the knees. The animal is 4 to 12 cm wider across them than it was, most of all while both feet are down.

## Where the legs' skins meet

In how many of the 319 frames the skin of one leg passes through the other's:

| | Old walk | New walk |
|---|---:|---:|
| Hips as scanned: thighs | 319 | 319 |
| Hips as scanned: shanks | 236 | 131 |
| Hips as scanned: feet | 160 | 160 |
| Each leg 12 cm farther out: thighs | 0 | 0 |
| Each leg 12 cm farther out: shanks | 0 | 0 |
| Each leg 12 cm farther out: feet | 158 | 158 |

The 12 cm is how much farther out the artist's own hips are. It takes the thigh bones out of their sockets, so it is a test of the skin and not a pose.

Set out little by little, the shanks come clear with each leg 2 cm farther out where it took 8 cm, asked of every sixth frame. For the whole leg nothing changes: each still has to go 0.35 m out before no skin meets, because the feet are as wide as they were and land in the same places.

## Whether the tail's answer holds

[Bones V15](../v15/README.md) asked how far swinging the tail carries the animal's weight. Asked again of the animal as the new walk stands it, a tail of middle weight carries it 0.13 m to the right or 0.14 m to the left, where one foot is 0.17 m away. With no tail the weight falls 0.21 m ahead of the feet. Each is what it was. No swing meets a leg.

## What this does not show

- **That a Tyrannosaurus walked so.** Nobody has recorded one. The walk is a rule's, and the amount the hip is let out is a choice. [Bones V23](../v23/README.md) finds that a living bird does not keep its weight over its feet as this walk does, and [Bones V24](../v24/README.md) walks the same leg with a body that keeps going. [Bones V25](../v25/README.md) hangs this skin on that walk.
- **That the skin is right between the thighs.** It is an artist's, made for hips 0.72 m apart, and by the same rule the published thigh bones hang 0.48 m apart. The thighs' skins meet in every frame on both walks.
- **What the knee makes of it.** The new walk holds the knee at least 3° sideways in every frame, as Bones V21 found. The skin does not show it and nobody who knows these joints has looked.
- **The skin of a leg against the belly or the tail.** That was not asked.
- **The tail in any frame but the first.** It was swung on a standing animal.

## What was expected

It was written down before anything was measured what would speak against moving: a thigh bone out of the skin, any leg bone more than a centimetre farther out, skin through skin in more frames, or the tail's answer turned over. None of these was found. It was also expected that the ankles would fit as before, that the shanks would meet far less, and that the thighs and feet would not, and that held.

## How it was checked

- **The control.** The old walk goes through the same sums, and has to come out as Bones V18 saved it. Otherwise the tool writes nothing.
- **The two walks** have to share their bones, the pelvis at rest, the number of frames and when each foot is down, and each has to carry the mark its bones were handed over with.
- **The studies on the old walk** were found again after their files were made to read it from the one place, and agree with their saved tables: Bones V15, V16 and V18.
- **The scene** is saved, opened again and held against the arrays, by the code of Bones V16 and V18. Both animals have to wear one and the same skin, and the width across their knees has to be what the table's tool found. On a made-up animal the check notices seven spoiled scenes.
- **The table** was found twice over from the arrays and came out the same.
- **The sums** have 21 tests on a made-up animal whose second walk has its shanks a set way farther out, so that the answers can be written out by hand. Ten more hold this page, the README and the roadmap to the saved table.
- **102 planned breaks** were made in copies, 89 in the sums and the table and 13 in the picture tool. An unbroken copy was tried first and passed. Eleven went unnoticed at first, among them that the tail could have been swung on the old walk's pose in place of the new one's. All are noticed now.
- **The pictures and the film** were looked at.

## Files and commands

```bash
just bones-new-walk
just bones-new-walk --verify
just bones-new-walk-view --publish docs/bones/v22 --film
```

The first takes six to eight minutes on eight cores and needs what Bones V11, V15, V16, V18 and V21 write under `build/`. A film of both walks was drawn and is not in the repository.

The adult is by [AnimalAnimator.com](https://animalanimator.com), CC BY 4.0, changed here as the refits' pages say. The leg bones are those of Hutchinson and others (2017), whose DOI record gives CC BY 4.0 and whose figshare record states no licence. [All credits](../../../CREDITS.md).
