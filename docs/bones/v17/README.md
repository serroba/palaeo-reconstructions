# Bones V17 · A hide for the walking adult: the artist's own made drier and creased, and a leathery one after the fossils, whose scales are under 1 mm where the artist's are about 3 cm

30 December 2026 · The adult's skin on another animal's published leg bones · One slow walk · Specialist review pending

[The table](hide.json) · [Bones V16: the skin and the walk used here](../v16/README.md) · [Thirteenth refit](../../../species/tyrannosaurus-rex/reviews/refit-v13/README.md)

The walk here is the one this project's Tyrannosaurus had until 30 December 2026. [Bones V22](../v22/README.md) moved it over to a leg let out at the hip and keeps this one as the control.

**Question** — The film of Bones V16 drew the skin in one plain colour, and it looked like plastic. What makes it look so, and what would a hide look like that keeps to what the fossils show?

**Result** — The plain colour made it so. The adult came with pictures for its colour, its shine and its relief, and that film used none of them. Two hides are made from them here, on the same skin, bones and walk.

- **Drier and creased.** The artist's own hide with less shine, no metal in it, the painted dark lines sunk and a fine grain over it.
- **Leathery.** The same, with the painted scales taken out of the body, neck and legs. The fossils' scales would be too small to see from here, so what is left is colour, folds and grain.

The leathery one keeps closer to the fossils. The other keeps what the artist made. Neither says what colour the animal was.

![The adult walking, three times over in one pose and one light. Above it is one plain green and shines like a toy. In the middle it is brown with dark bars along the back and tail, creased and scaly. Below it is an even brown, matt and leathery behind the neck, with the same scaly head.](walk.webp)

![The adult's flank, head and foot from near by, in three rows. In the first the artist's hide as it came, with a grey patch behind the arm. In the second the same hide, darker in its creases and with no patch. In the third the flank is smooth and folded like an elephant's, and the head, hand and foot are scaly as before.](near.webp)

## How large the scales are

| | Skin | One texel | Painted scales, middle and range | Roughness | Metal |
|---|---:|---:|---:|---:|---:|
| Body, legs and tail | 38.0 m² | 2.5 mm | 32 mm, 26 to 42 | 0.72 | 0.02 |
| Head and neck | 9.5 m² | 1.1 mm | 19 mm, 16 to 24 | 0.84 | 0.09 |

The painted scales were measured in squares of the colour picture 128 texels wide, at 347 places on the body and 768 on the head. The range is from a tenth to nine tenths of the places. It is how far apart the marks lie on average, so wrinkles count with the scales.

The Tyrannosaurus skin that Bell and others (2017) described comes in small patches from the neck, over the hip bones and the base of the tail. All of it has scales under 1 mm across. That is some thirty times smaller than the artist's, and smaller than one texel of the artist's picture, so no change to that picture could show them.

## How each hide is made

**Drier and creased.** The roughness is raised to between 0.62 and 1, unevenly, and the metal is taken out. The colour picture's dark lines are sunk, and a grain is laid over them. The artist's relief picture points into the skin over 1.4% of the body, which drew the grey patch behind the arm. It is left out there.

**Leathery.** The colour round each point of the skin is averaged on the skin itself, because the pictures are cut into hundreds of pieces and averaging in the picture mixes pieces that are nowhere near each other. A mottle and a finer grain stand in for the scales. The artist's folds stay. The painted scales are gone from 73% of the skin. They come back over 0.45 m at the neck, and at the hands and feet, from which the fossil patches do not come.

The eye's clear film came white and clouded the eye. It is clear here in all four skins.

## In Blender

The scene holds one animal with four skins of one shape: plain, the artist's, drier and leathery. Whoever turns a bone turns all four, and one is shown at a time. It was saved, opened again and held against the arrays of Bones V16 at four frames, and no corner was off by more than a thousandth of a millimetre. The legs are set 0.12 m out each, as far apart as the artist's own hips. A film of the walk in three skins was drawn and is not in the repository.

## What this does not show

- **The colours are a guess.** They are the artist's in both hides. No colour is known from this animal.
- **The paper was not read.** The size of the fossil scales comes from [Mark Witton's account of it](https://markwitton-com.blogspot.com/2017/06), as the paper itself could not be opened here.
- **The patches are small.** The largest is about 30 cm². That the rest of the body was the same is a guess.
- **The mottle and the grain are made up.** They follow no fossil and were set by eye.
- **The neck is half and half.** One of the patches is from the neck, yet the painted scales come back over it, so that the head can stay the artist's.
- **The shape is unchanged.** The belly's outline still has corners, where the artist's triangles are large, and the skin passes through itself at the feet, as Bones V16 found. [Bones V18](../v18/README.md), added later on 30 December 2026, rounds the corners on a copy. The mouth stays open because the head does not move.

## How it was checked

- **The sums** have 13 tests on pictures and triangles small enough to work out by hand. Seven more hold this page, the README and the roadmap to the saved table.
- **The scene** is saved, opened again and held against the arrays. The check follows the wiring of both hides, so a hide whose metal, creases, grain or baring is cut off is refused. On a made-up animal it notices eight spoiled scenes.
- **45 planned breaks** were made in copies, 36 in the sums and 9 in the scene. Thirteen went unnoticed at first, seven for want of a sharper test and six because the check did not follow the wiring. All 45 are noticed now.
- **The two pictures** were looked at. Whether they look like skin is a matter of the eye, and no test says so.

## Files and commands

```bash
just bones-skin-read
just bones-skin
just bones-hide-view --publish docs/bones/v17 --film
```

The adult is by [AnimalAnimator.com](https://animalanimator.com), CC BY 4.0, changed here as the refits' pages say. The leg bones are those of Hutchinson and others (2017), whose DOI record gives CC BY 4.0 and whose figshare record states no licence. [All credits](../../../CREDITS.md).
