# REX-03 · Fit the lower lip to the chin

23 December 2026 · Adult T. rex · Blender 5.2.3 · Local branch `rex/face-studio` · [Baseline v5 at 54007e1](../face-v5/README.md) · [Evidence](../../evidence.json)

**Question** — Can the outer lower lip stay clear of the cheek for a full opening and closing motion? The outer wall now clears the surrounding head in the sampled loop. In the open view, more of the gum shows toward the back. In the closing profile a pointed edge and a triangular gap remain. At that angle the change in scale size under the new edge is more obvious than in v5. Keep both studies for review.

| Frame | Original | V5 | V6 |
| --- | --- | --- | --- |
| 67 · Parting | ![Original](frames/67-152-reference.webp) | ![V5](../face-v5/frames/67-152-integrated.webp) | ![V6](frames/67-152-integrated.webp) |
| 92 · Open | ![Original](frames/92-145-reference.webp) | ![V5](../face-v5/frames/92-145-integrated.webp) | ![V6](frames/92-145-integrated.webp) |
| 151 · Closing | ![Original](frames/151-178-reference.webp) | ![V5](../face-v5/frames/151-178-integrated.webp) | ![V6](frames/151-178-integrated.webp) |
| 151 · Front | ![Original](frames/151-90-reference.webp) | ![V5](../face-v5/frames/151-90-integrated.webp) | ![V6](frames/151-90-integrated.webp) |
| 92 · Other side | ![Original](frames/92-34-reference.webp) | ![V5](../face-v5/frames/92-34-integrated.webp) | ![V6](frames/92-34-integrated.webp) |
| 0 · Idle | ![Original](frames/0-150-reference.webp) | ![V5](../face-v5/frames/0-150-integrated.webp) | ![V6](frames/0-150-integrated.webp) |

The comparison holds the jaw curve, lighting, lens, frame and view angle constant within each row. The original skin remains selectable. The upper lip geometry is unchanged from v5.

## Working in Blender

Open the local `build/tyrannosaurus-rex/face-v6/face-studio.blend` or run `make face-studio` at this revision to regenerate a copy one directory higher. Use Save As for edits. See the [controls and colour maps](../face-v4/README.md#work-on-the-face). In **02 | Integrated face** select the following vertex groups individually in Edit Mode.

- **Mouth | Chin** selects 369 original vertices affected by the new corrective shapes. **Mouth | Lower** selects 1,050 inserted vertices. **Mouth | Snout** and **Mouth | Upper** still isolate the upper regions.
- The **Mouth row** integer attribute on faces labels the outside from 1 to 9, the inner return from 10 to 16 and the rest of the mesh with 0. Use the Spreadsheet in Blender to inspect individual faces.
- The generator raises the cut where it approaches the cheek, moves the original chin partway up the outer arc and curves the inner wall around the gum. The front moves less to protect thin triangles. At small openings the lip draws back toward the cheek. These are artistic choices for this rig.

## Tests and caveats

Run `make face-review` for the six pairs, `make face-contacts` for the colour maps and `make face-sweep` for all 192 frames. They rebuild the working file. The sweep writes `build/tyrannosaurus-rex/face-sweep.json` with counts per frame. The local v6 folder contains a copy. For the v5 baseline, the same test used its existing 16-row face order to label a temporary copy in memory.

| Frame | V5 lower against head | V6 lower against head | V5 outer subset | V6 outer subset |
| --- | ---: | ---: | ---: | ---: |
| 67 | 609 | 35 | 221 | 0 |
| 92 | 634 | 45 | 184 | 0 |
| 151 | 677 | 105 | 228 | 0 |
| Range over all frames | 576–677 | 34–105 | 166–229 | 0 |

The test counts pairs of intersecting polygons that share no vertex. Face density changed, so counts are inspection aids. There were no detected outer lower wall crossings with the head, lower self-crossings or crossings between lips on any sampled frame. For each of the three shape keys, the two pre-existing head-only crossing pairs were unchanged. Contacts on the inner return remain. The head material includes teeth, gums and skin. These checks cannot establish a complete seal or identify every tooth contact. Other actions, physical phone playback and specialist review remain pending. No new evidence or HistEclipse assets were introduced.

**Next pass** — Isolate the upper folds. The full sweep found 11–12 upper self-crossings and 2–10 outer upper contacts with the existing head per frame. Use the matched views to protect the snout silhouette. The rear corner needs its own pass to blend the scale transition and soften the pointed end at frame 151. Preserve the lower wall clearance while doing this.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Geometry, corrective shapes, colour, rig controls, lighting, animation and framing modified for this study. [Credits](../../../../CREDITS.md).
