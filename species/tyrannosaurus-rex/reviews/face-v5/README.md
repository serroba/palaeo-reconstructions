# REX-03 · Carry the scales over the upper lip

23 December 2026 · Adult T. rex · Blender 5.2.3 · Artistic study on `rex/face-studio` · [Baseline v4 at d70e921](../face-v4/README.md) · [Evidence](../../evidence.json)

The broad, pale band below the nose in v4 has narrowed to a thin rim. Compare the dark scales immediately above the front teeth at frame 92. The lower jaw and cheek corner still need work. Both reconstructions use the same jaw controls, locked head camera, studio lights and framing. The first column shows the original geometry with that same setup.

| Frame | Original | V4 | V5 |
| --- | --- | --- | --- |
| 67 · Parting | ![Original](frames/67-152-reference.webp) | ![V4](../face-v4/frames/67-152-integrated.webp) | ![V5](frames/67-152-integrated.webp) |
| 92 · Open | ![Original](frames/92-145-reference.webp) | ![V4](../face-v4/frames/92-145-integrated.webp) | ![V5](frames/92-145-integrated.webp) |
| 151 · Closing | ![Original](frames/151-178-reference.webp) | ![V4](../face-v4/frames/151-178-integrated.webp) | ![V5](frames/151-178-integrated.webp) |
| 151 · Front | ![Original](frames/151-90-reference.webp) | ![V4](../face-v4/frames/151-90-integrated.webp) | ![V5](frames/151-90-integrated.webp) |
| 92 · Other side | ![Original](frames/92-34-reference.webp) | ![V4](../face-v4/frames/92-34-integrated.webp) | ![V5](frames/92-34-integrated.webp) |
| 0 · Idle | ![Original](frames/0-150-reference.webp) | ![V4](../face-v4/frames/0-150-integrated.webp) | ![V5](frames/0-150-integrated.webp) |

## Edit the existing snout

Open the saved local copy at `build/tyrannosaurus-rex/face-v5/face-studio.blend` and use Save As for edits. From this revision, `make face-studio` regenerates the working file one level up. For the matched stills use `make face-review`. For the inspection copy use `make face-contacts`. [Original switch, jaw controls and contact map colours](../face-v4/README.md#work-on-the-face) still apply.

Select **02 | Integrated face**. In Edit Mode, deselect everything and select **Mouth | Snout** from Vertex Groups. The 1,006 selected vertices belong to the existing outer skin. Compare **Rest**, **Small movement** and **Open jaw**. The adjacent **Mouth | Upper** group selects the inserted rows separately.

The generator now moves the original edge around 60% of the way along the outer arc, tapering toward the cheek. It spreads that movement over neighbouring vertices along the skin, keeping the original UV coordinates. A narrower, darker section of the atlas supplies the remaining edge. The upper crest sits farther out near the nose to clear the lower lip. The first attempt pulled the cheek into itself. Giving each side of the cheek its own offset and pinning the corners removed those new crossings in the three shapes tested.

## Checks and limits

- In the 192-frame opening study the two inserted margins crossed at 127 frames in v4 and zero in v5. This triangle test uses the same triangulation through the loop. The generator now checks it through frame 192, the repeated first pose. Absence of crossings alone cannot establish a seal.
- On the three individual shapes, comparison with v4 found no newly intersecting pairs among the original head triangles. The generator checks for overturned snout triangles and limits area change. Some faces still expand to 2.67 times their original area. Look for elongated scales and a pink line on the tip in the front view.
- The nine-pose diagnostic still flags the inner surfaces. Counts below are candidate polygon pairs. The head category includes oral tissue and teeth. Clearances through the artist’s other animations and anatomical accuracy remain unverified. This study adds no fossil evidence and has no web release.

| Frame | Upper with head | Lower with head | Upper with lower | Upper self | Lower self |
| --- | ---: | ---: | ---: | ---: | ---: |
| 67 | 349 | 609 | 0 | 12 | 0 |
| 92 | 440 | 634 | 0 | 11 | 0 |
| 151 | 314 | 677 | 0 | 12 | 0 |

**Next pass** — Inspect the lower jaw from inside and outside. At frame 92 the outer rear wall still passes through the cheek. At 151 a triangular space remains. Try carrying the existing chin into the lip while fitting the inner wall around the original gums. Keep the matched camera and use the full-loop test to protect the clearance gained at the nose.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include geometry, UVs, corrective shapes, materials, controls, motion, lighting and framing. [Credits](../../../../CREDITS.md).
