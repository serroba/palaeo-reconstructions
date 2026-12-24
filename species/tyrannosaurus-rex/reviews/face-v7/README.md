# Face V7 · Keep the artist's shading on the head

24 December 2026 · Adult T. rex · Blender 5.2.3 LTS · Built on `dd00b7f` · [Baseline V6](../face-v6/README.md) · [Where the fault was found](../export-v1/README.md) · [Evidence](../../evidence.json) · **Specialist review pending**

**Question** — Can the lips be joined to the head without changing how the rest of the head is lit? Yes. V7 has the same shape as V6 and lights the original skin as the artist did, except along the seam where the lips join it. The lips themselves are unchanged, and so are their known faults.

| Frame | Original | V6 | V7 |
| --- | --- | --- | --- |
| 67 · Parting | ![Original](frames/67-152-reference.webp) | ![V6](../face-v6/frames/67-152-integrated.webp) | ![V7](frames/67-152-integrated.webp) |
| 92 · Open | ![Original](frames/92-145-reference.webp) | ![V6](../face-v6/frames/92-145-integrated.webp) | ![V7](frames/92-145-integrated.webp) |
| 151 · Closing | ![Original](frames/151-178-reference.webp) | ![V6](../face-v6/frames/151-178-integrated.webp) | ![V7](frames/151-178-integrated.webp) |
| 151 · Front | ![Original](frames/151-90-reference.webp) | ![V6](../face-v6/frames/151-90-integrated.webp) | ![V7](frames/151-90-integrated.webp) |
| 92 · Other side | ![Original](frames/92-34-reference.webp) | ![V6](../face-v6/frames/92-34-integrated.webp) | ![V7](frames/92-34-integrated.webp) |
| 0 · Idle | ![Original](frames/0-150-reference.webp) | ![V6](../face-v6/frames/0-150-integrated.webp) | ![V7](frames/0-150-integrated.webp) |

Each row holds the jaw curve, lighting, lens, frame and view angle constant. The difference between V6 and V7 is small at this size. Look along the folds of the neck and under the eye, where V6 shows thin pale lines that the original does not.

## What was wrong

The artist stored a direction for every corner of every face, so that light falls smoothly across the folds of the skin. The study joins duplicate vertices on the head before it cuts the mouth. Blender stores each direction relative to its neighbours, so after the join the stored values read as different directions. Since V4 the study has drawn most of the head with altered shading, and nobody noticed until the model was exported and [compared with the reference](../export-v1/README.md).

## What changed

`tools/face_studio.py` now copies every corner's direction and every vertex's place before the join. After the mouth is built it puts each direction back, unless the vertex moved or a new lip face touches it. Those corners keep Blender's own smooth shading so the lips blend into the skin. The build then reads the directions back and stops if any restored corner is more than 1° from the original.

`just candidate-check` gained a matching rule. It fails if more than 5% of the head's unmoved vertices turn by more than a degree against the reference, or if any of the body's do.

## Measurements

| Measure | V6, candidate 0.2.0 | V7, candidate 0.3.0 |
| --- | ---: | ---: |
| Head vertices that kept their place, compared with the reference | 13,730 | 13,730 |
| Mean change in direction | 16.7° | 0.07° |
| 99th percentile | 69.8° | 0.04° |
| Largest | 130.3° | 34.7° |
| Share turned by more than 1° | 83.4% | 0.5% |
| Body, mean change | 0.001° | 0.004° |
| File size in bytes | 6,947,996 | 6,951,840 |

- **In the study** — 80,358 of 100,676 corners carry the artist's direction again. The largest error on reading them back is 0.35°. The other corners belong to the lips or touch them.
- **The 70 vertices that still turn** kept their place and texture coordinate but did not get their direction back. The restore skips only vertices that moved or that a lip face touches, so they lie along the lips. Their positions were not plotted.
- **Shape** — The exported head, body and scale-transition parts of the two candidates hold the same triangles, with the same place, texture coordinate, bone weights and lip offsets at every corner. The contact sweep over all 192 frames gives the same counts as the [saved V6 sweep](../face-v6/README.md#tests-and-caveats) on every frame.
- **Control** — The six views of the original skin match V6's own, with no pixel more than 24 levels of 255 apart. The V7 views differ from V6's in 0.5% to 1.4% of pixels.
- **In the exported stills** — Along the neck, the candidate's difference from the reference fell from 5.5 to 3.5 levels of 255. The body, which never had the fault, sits at 3.4 to 3.8, so what remains is the texture conversion.

## Tests and caveats

Run `just face-review` for the six pairs, `just face-sweep` for all 192 frames, then `just candidate` and `just candidate-check`. `ruff`, the unit tests, `mypy`, `reuse lint` and `just blender-check study` pass.

- V4 and V5 were not rebuilt. Their saved views were made with the same join and are left as they were reviewed.
- The lips are V6's. The upper lip still folds through itself, the rear corner still ends in a point, and in the walk clip the lower lip still reads as a flat band.
- The fixed candidate was not looked at in the HistEclipse viewer, on a phone or in motion. The stills above and the export check's stills were inspected by eye at frames 92 and 151 and in idle.
- No specialist has reviewed this study.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Geometry, corrective shapes, colour, rig controls, lighting, animation and framing modified for this study. [Credits](../../../../CREDITS.md).
