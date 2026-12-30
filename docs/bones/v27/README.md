# Bones V27 · The belly makes room for the knees: drawn in by up to 5.4 cm on a copy of the skin, it has no knee in it in any frame of either walk

30 December 2026 · The adult's skin on another animal's published leg bones · A rule's walk, not a recorded one · No bone was moved and the skin in use is unchanged · Specialist review pending

[The table](room.json) · [Bones V26: the knees found in the belly](../v26/README.md) · [Bones V25: the skin on this walk](../v25/README.md) · [Bones V16: the skin hung on these bones](../v16/README.md)

**Question** — [Bones V26](../v26/README.md) found the skin of the knees inside the belly on both of the Tyrannosaurus's walks, in 146 of a stride's 157 frames on the one it has now. The bones are published ones and the belly is an artist's, so the belly has the weaker evidence. How little does the skin have to give for the knees to pass, and what does that cost?

**Result** — Little. With each leg set 12 cm out, as the animal is drawn, no knee, shank or foot is in the belly in any of the 157 frames of either walk. Two things were done to a copy of the skin. The two legs were made alike, as the artist had drawn the right knee thicker on its inner side than the left. Then the belly was drawn in beside the knees, by 5.4 cm on each side at the most, where it was 31 cm wide and is now 21. The animal loses 0.6% of its volume. With the hips where the scan has them the knees are still in the belly, up to 9.7 cm deep, and this does not mend that.

![Three level cuts through the animal seen from above with the head up the page. In the first the right leg overlaps the long body in a red sliver. In the second, with the legs made alike, only a thin one is left on the other side. In the third the body is narrower between the legs and nothing overlaps.](belly.webp)

![The animal from in front and low at one moment of its walk, before and after. It looks nearly the same. After, there is a gap between the right leg and the belly where there was none.](front.webp)

## Why one knee was worse than the other

The artist drew the animal in mid-step, with its two legs in two poses. Hung on the same bones, both straight, the right leg's skin reaches 28 cm inward of the knee joint and the left one's 19 to 23. That is a trace of the pose and says nothing of the animal. So the inner side of each leg was drawn in to the thinner of the two about the knee, by 9.3 cm on the right at the most and by less than a millimetre on the left, fading out about half a metre up and down.

| Knees, shanks and feet in the belly, each leg 12 cm out | As it was | Legs made alike | Belly drawn in as well |
|---|---:|---:|---:|
| Old walk: frames | 153 of 157 | 84 of 157 | 0 of 157 |
| Old walk: deepest | 4.4 cm | 4.4 cm | none |
| New walk: frames | 146 of 157 | 126 of 157 | 0 of 157 |
| New walk: deepest | 7.3 cm | 3.0 cm | none |
| How far the belly is past the right leg | 8.7 cm | 3.2 cm | clear by 0.6 cm |
| How far the belly is past the left leg | 4.5 cm | 4.5 cm | clear by 0.6 cm |

## How the belly was drawn in

What a moving part needs is every place it is in at any moment. A body that keeps out of all of those is never touched. So each point of the belly was asked, over every third frame of both walks, how far it is past the inner side of the leg beside it, and the most of that is what it has to give. A round-topped hollow half a metre wide was laid over every place that needs one, and the highest counts. It runs out smoothly to nothing, both sides give alike, and what hangs lowest stays where it is. `tools/bones/hollow.py` does this and knows of no animal, so it can be used on another one.

The most it gives is 0.32 m ahead of the hips and 1.24 m below them, on the two sides of the belly's lowest part. The belly there is a rounded keel and not a fin.

## What it costs

| On the walk in use, each leg 12 cm out | Before | After |
|---|---:|---:|
| Frames of 157 with a hip bone in a knee's or shank's skin, right leg | 37 | 0 |
| The same, left leg | 0 | 0 |
| Thighs' skin folded into the animal, at the worst frame | 4.4% | 3.0% |
| Points of the right shin outside the skin, at the most | 4.8% | 6.7% |
| Points of the hip bones outside the skin, at the most | 4.0% | 4.7% |
| The farthest hip bone outside the skin | 10.9 cm | 11.2 cm |
| Frames of 157 in which the feet's skins meet | 33 | 33 |
| What the closed skin holds | 9.37 m³ | 9.31 m³ |

- **The bones come out no farther** than they did, but for the pubis, by 3 mm. A little more of the right shin is bare, as the skin over it is thinner. No other bone changed.
- **The skin** was moved by more than a millimetre over 4.0 of its 46.1 m². Of all of it, 0.4% is pulled and 1.3% squeezed by more than a tenth. The longest triangle is 1.37 times as long as it was.
- **On the artist's own bones** the mended skin has no knee in the belly either, idle or walking, as before.
- **The feet** still pass through each other, as this moves nothing below the knee. [Bones V28](../v28/README.md) carries the lifted one around.
- **A small step is left** on each flank where the belly's skin goes over into the thigh's. It shows in the film's cuts and not in the pictures.

## What this does not show

- **How wide the belly was.** It shows how narrow this one has to be, if the bones, the walk and the 12 cm are right. No belly ribs or flesh were measured. One published model of this animal's trunk, by Hutchinson and others (2011), [doi:10.1371/journal.pone.0026037](https://doi.org/10.1371/journal.pone.0026037), was also made with a narrower waist between chest and hips in one of its versions. It gives no width between the knees.
- **That the hips belong 12 cm farther out.** With them as scanned the knees are in the belly in all 157 frames of both walks, 7.4 cm deep at the most on the old and 9.7 on the new, where it was 11.4 and 17.3.
- **That the belly and not the legs should give.** Setting the knees farther apart by leaning the hips or swinging the foot out was tried roughly, on every third frame, and no trial cleared the belly by itself. Those trials are not in the table.
- **What is inside.** Nothing is known here of the gut, and nothing is pressed. Skin that is clear by half a centimetre may still touch in life.

## What was expected

This was written down after rough trials had shown that a hollow can work, and before the tool was written:

| Expected | Found |
|---|---|
| No knee, shank or foot in the belly in any of the 157 frames of either walk, though only every third is asked | Yes |
| With the hips as scanned the knees are still in it in most frames, several centimetres deep | Yes, in all |
| A hip bone is in the right leg's skin in fewer frames, perhaps in none | Yes, in none |
| No bone comes out more than 1 cm farther, and at most 3 points more of the right shin | Yes: 0.3 cm, and 1.9 points |
| The legs' skins meet in as many frames, to within 5 | Yes, in as many |
| On the artist's own bones still no knee in the belly | Yes |
| Less than 1% of the volume is lost | Yes, 0.6% |

The tool was changed once after its first result was seen. The first hollow cleared the belly in every frame too, but went by where the skin is at rest, and the cut showed a step in the belly's side. It now goes by where the walk has the skin on the average, and gives 5.4 cm where it gave 6.9.

## How it was checked

- **Every frame** of both walks was asked with the functions Bones V26 used, over the whole surface and not only its points.
- **The skin, the bones, the poses and Bones V26's table** have to carry the same marks. Otherwise the tool writes nothing.
- **The table** was found twice over and came out the same, and so did Bones V26's, whose tool now shares two of its parts.
- **The sums** have 51 tests on boxes whose answers can be written out by hand, and 11 more hold this page, the README and the roadmap to the saved table.
- **The checks themselves** were tried on 148 deliberate breaks, made one at a time in copies. That is 131 in the sums and the table, and 17 in the tool that draws. Twenty-five of those in the sums got by at first. They showed gaps in the tests, which were closed until none got by. Most had one cause: the made-up animal was alike on both sides, so that one skin could be taken for another. Two more changed no number, and the code they were in did nothing and was taken out.
- **The scene** was saved, opened again and held against the arrays at four frames, and six spoiled ones were noticed.
- **The pictures and the film** were looked at.

## Files and commands

```bash
just bones-room
just bones-room --verify
just bones-room-view --publish docs/bones/v27 --film
```

The first takes about a minute and a half on eight cores and needs what Bones V16, V18, V24, V25 and V26 write under `build/`. It writes the mended skin to `build/bones/v27/mended.npz`. The film, with the same walk before and after and the cuts below, is not in the repository.

The adult is by [AnimalAnimator.com](https://animalanimator.com), CC BY 4.0, changed here as the refits' pages say and as told above. The leg bones are those of Hutchinson and others (2017), whose DOI record gives CC BY 4.0 and whose figshare record states no licence. The step and the pace of the walk are numbers from van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441). [All credits](../../../CREDITS.md).
