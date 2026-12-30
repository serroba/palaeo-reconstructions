# Bones V26 · The Tyrannosaurus goes over to the walk that keeps going, with the longer step, and the skin of its knees cuts into its belly as it did before, now up to 3 cm deeper

30 December 2026 · The adult's skin on another animal's published leg bones · A rule's walk, not a recorded one · This study changed the walk in use · Specialist review pending

[The table](go_over.json) · [Bones V24: the walk that keeps going](../v24/README.md) · [Bones V25: the skin on that walk](../v25/README.md) · [Bones V22: the last time the walk was moved over](../v22/README.md)

**Question** — [Bones V25](../v25/README.md) found that the adult's skin fits the legs on the walk that keeps going. It left open whether a leg's skin runs into the belly or the tail, which a longer step swings it farther toward. If the project's Tyrannosaurus goes over to that walk, is anything there made worse?

**Result** — The walk was moved over, and one thing is worse. The skin of the knees is inside the belly on both walks. With each leg set 12 cm out, as the animal is drawn, that is so in 153 of a stride's 157 frames on the old walk and in 146 on the new one, but the deepest is 7.3 cm where it was 4.4. The step did not cause this. It is there with the leg hanging straight, and never in the artist's own walk. The likely reason is that the published bones put the knees 38 cm apart and this skin was made for knees 113 cm apart. What swinging the tail can do is unchanged.

![The Tyrannosaurus at four moments of one step on the new walk, from the front and side: both feet down and far apart, the hind foot lifting, the feet passing, and the foot reaching ahead.](stride.webp)

![Three level cuts through the animal seen from above with the head up the page. The long body lies between the two legs. On the old walk one leg overlaps the body in a thin red sliver. On the new one the other leg overlaps it in a thicker one. In the artist's own pose both legs stand well clear.](belly.webp)

## What changed

| | Until now | From here on |
|---|---:|---:|
| Made in | [Bones V21](../v21/README.md) | [Bones V24](../v24/README.md) |
| A step | 1.01 m | 1.94 m |
| Steps in a second | 0.31 | 0.66 |
| Speed | 0.31 m/s | 1.25 m/s |
| The body's sway from side to side | 34 cm | 19 cm |
| Frames of a stride's 157 in which the ground would have to press outside the feet | 44 | 1 |
| Frames of 157 in which a leg bone passes through the pubis | 63 | 0 |

These numbers are Bones V24's. The step of 1.94 m is the published one for a tyrannosaurid's trackway. It was taken over the project's own 1.01 m because with it the skins of the shanks meet less often, as Bones V25 found.

`tools/bones/walks.py` says which walk is in use. **The old walk is kept as the control,** and every study made on a walk now names that walk itself, so none of them moves when the walk in use does. The new walk's frames are not a film's 24 to the second, and that file now gives each frame's time as well.

## The knees and the belly

The skin of both knees, shanks and feet was asked, over one stride of each walk, how much of it is inside the body's skin:

| | Old walk | New walk | Leg hanging straight | The artist's own walk |
|---|---:|---:|---:|---:|
| Hips as scanned: frames | 157 of 157 | 157 of 157 | yes | 0 of 73 |
| Hips as scanned: deepest | 11.4 cm | 17.3 cm | 7.9 cm | none |
| Hips as scanned: most skin inside | 0.37 m² | 0.37 m² | 0.12 m² | none |
| Each leg 12 cm out: frames | 153 of 157 | 146 of 157 | yes | 0 of 73 |
| Each leg 12 cm out: deepest | 4.4 cm | 7.3 cm | 3.6 cm | none |
| Each leg 12 cm out: most skin inside | 0.07 m² | 0.15 m² | 0.04 m² | none |

- **Why it is there.** The belly hangs lower than the knee joints, by 12 cm on these bones, so the knees have to pass beside it. The published bones have each knee 0.19 m from the animal's middle. The artist's own rig has it at 0.56 m.
- **Where it is.** On the two sides of the belly's lowest part, from 0.7 m behind the hips to 0.8 m ahead of them with the legs set out.
- **The tail is clear as the animal is drawn.** With the hips as scanned the shank reaches the root of the tail in 13 frames of the new walk and in none of the old.

The thighs' skin is joined to the body's, so it folds rather than cuts. At the worst frame 4.4% of it is inside the animal on the new walk, where it was 3.4%, and 0.5% in the artist's own walk.

This was not mended here. It asks for a narrower belly, knees farther apart or both, and which of them is right is a question about the animal and not about the walk. [Bones V27](../v27/README.md) tries the narrower belly on a copy of the skin, and no knee is then in it.

## The tail

[Bones V15](../v15/README.md) asked how far swinging the tail carries the animal's weight. The two walks start from one standing pose, their bones 3 mm apart at the most, and the answer is the same: a tail of middle weight carries it 0.13 m to the right or 0.14 m to the left, where one foot is 0.17 m away. What the tail could do while the animal keeps going was not asked.

## What this does not show

- **That a Tyrannosaurus walked so.** Nobody has recorded one. The walk is a rule's, and the longer step comes from one published reading of a trackway.
- **How deep a belly was.** This one is an artist's. No belly ribs or flesh were measured here.
- **What would give way.** Skin inside skin is counted, and nothing is pressed.
- **How wide the knees were.** The leg is one published model of one animal, and its hips are drawn here 12 cm farther out on each side than that model has them.

## What was expected

This was written down before anything was measured:

| Expected | Found |
|---|---|
| No shank or foot goes through the belly or the tail on either walk | Wrong. The knees' skin is in the belly on both, in nearly every frame |
| The thigh's skin is folded in more with the longer step, mostly behind, and no more than in the artist's own walk | More, yes. But it is ahead of the hip, and many times what the artist's walk folds, on both walks |
| The tail study's answer is the same to within 3 mm | Yes |
| The tables of Bones V22, V23 and V24 come out as saved | Yes |

A shank or foot in the belly in any frame was to speak against going over. It speaks as much against the walk the animal had, so it did not decide between the two. That the new one goes 3 cm deeper is its price, beside the pubis that Bones V25 found 2.1 cm farther out.

## How it was checked

- **The skin** is carried by the matrices Bones V25 saved, and the poses, the skin and both tables have to carry the same marks. Otherwise the tool writes nothing.
- **The body's own skin** is open where the legs join it. A lid is put over each hip, and the tool stops unless the whole is then closed.
- **The studies made on the old walk** were run again after they were made to name it, and Bones V22, V23 and V24 came out as saved.
- **The table** was found twice over from the arrays and came out the same.
- **The sums** have 24 tests on boxes whose answers can be written out by hand. Ten more hold this page, the README and the roadmap to the saved table.
- **The checks themselves** were tried on 131 deliberate breaks, made one at a time in copies. That is 117 in the sums, the table and the file that names the walk in use, and 14 in the tool that draws. Fourteen got by at first. Twelve of them showed gaps in the tests, which were closed until none got by. One showed a line of code that did nothing, which was taken out, and one changes no number and was dropped.
- **The pictures and the film** were looked at. They are put together from the frames Bones V25 drew, so no new scene was made.

## Files and commands

```bash
just bones-go-over
just bones-go-over --verify
just bones-go-over-view --publish docs/bones/v26 --film
```

The first takes about a minute on eight cores and needs what Bones V16, V18, V24 and V25 write under `build/`. The film, with the old walk above the new one and each at its own pace, is not in the repository.

The adult is by [AnimalAnimator.com](https://animalanimator.com), CC BY 4.0, changed here as the refits' pages say. The leg bones are those of Hutchinson and others (2017), whose DOI record gives CC BY 4.0 and whose figshare record states no licence. The longer step and the pace are numbers from van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441). [All credits](../../../CREDITS.md).
