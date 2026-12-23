# REX-03 · A connected mouth in Blender

[Watch the eight-second comparison](comparison.mp4) · [Earlier lip studies](../lips-v3/README.md) · [Evidence and limits](../../evidence.json) · [HistEclipse handoff](../../../../docs/histeclipse.md)

**Original geometry on the left, integrated face on the right.** Turn the phone sideways for the movie. Both animals share the same head movement, jaw curve, cornea material, lighting and camera. At 2.8 seconds look at the tooth tips. At 3.8 seconds follow the edge back to the cheek. At 6.3 seconds check the seal. This is a visual study, pending anatomical review.

## Work on the face

1. From the repository root run `make face-studio` with Blender 5.2.3 on PATH. Open `build/tyrannosaurus-rex/face-studio.blend`. **Use Save As before sculpting.** All four commands below regenerate the file. Store your working copy outside `build/` and keep `source/adult.blend` intact.
2. The camera starts at frame 92. Press Space for playback, Numpad 0 to leave or return to the camera, and F12 for a Cycles render. The camera and lights follow the head. Use the timeline markers to return to a specific pose.
3. Select **01 | Face controls** in the Outliner and open Object Properties → Custom Properties. Switch **Original** to compare the same pose. **View angle** goes from one profile to the other through 90° head-on. **Frame width** adjusts the crop. Turn on **Manual jaw** to move **Jaw opening** from 0° to 24°. Turn it off to rejoin the motion. These angles are relative to our chosen closure pose.
4. For editing, switch **Original** off and select **02 | Integrated face**. The vertex groups **Mouth | Upper** and **Mouth | Lower** select the new interior rows in Edit Mode. Inspect **Rest**, **Small movement** and **Open jaw** under Mesh Data → Shape Keys. The last two values follow the jaw. Keep the same vertex order across shapes. Before changing topology, preserve a copy with the corrective shapes.
5. Inspect **04 | Scale transition** in the Shader Editor. **Mouth tone** is a face corner colour attribute. The texture comes from the artist’s packed head atlas. The Text Editor has a **START HERE | Face studio** note.

## Matched frames

| Frame and camera | Original | Integrated |
| --- | --- | --- |
| 0 · Idle | ![Idle reference](frames/0-150-reference.webp) | ![Idle study](frames/0-150-integrated.webp) |
| 67 · Parting | ![Parting reference](frames/67-152-reference.webp) | ![Parting study](frames/67-152-integrated.webp) |
| 92 · Open | ![Open reference](frames/92-145-reference.webp) | ![Open study](frames/92-145-integrated.webp) |
| 92 · Opposite side | ![Far side reference](frames/92-34-reference.webp) | ![Far side study](frames/92-34-integrated.webp) |
| 151 · Closing profile | ![Profile reference](frames/151-178-reference.webp) | ![Profile study](frames/151-178-integrated.webp) |
| 151 · Straight on | ![Front reference](frames/151-90-reference.webp) | ![Front study](frames/151-90-integrated.webp) |

The chin follows the jaw and the visible tooth row disappears in the closing profile. A sharp change in scale size still outlines the upper margin. The rear corner pinches and leaves a triangular gap. Inspect both sides before deciding what to keep.

## How the model is built

The generator duplicates the reference skin, welds coincident vertices on the working head while preserving UVs per face corner, then traces two paths along existing edges using head and jaw coordinates. It opens each path and connects the skin to the oral surface with 16 rows of faces. The v3 outline guides the crest. The new margins share edges with the original head. They add 3,072 polygons and 2,850 interior control vertices. The remaining head, jaw rig and teeth still come from the original artist. Path guides, proportions and texture coordinates are specific to this asset.

| From the repository root | Output under `build/tyrannosaurus-rex/` |
| --- | --- |
| `make face-studio` | Rebuild, reopen with auto-execution disabled, test controls and sample the 192-frame loop including its wrap |
| `make face-review` | Also render six pairs of PNGs to `face-study/`. The review copies here use `cwebp -q 90` |
| `make face-motion` | Render both takes and encode `face-motion/comparison.mp4` using FFmpeg with libx264. Allow space for 384 PNGs |
| `make face-contacts` | Measure the generated study at nine poses and write candidate polygon pairs to `face-contacts.json` |

### Next geometry pass

Edge continuity and collision clearance are separate checks. The diagnostic compares triangles on the posed mesh, skips polygons sharing a vertex and records unique polygon pairs. It groups all other head material together, including existing oral surfaces. It cannot attribute each crossing to a tooth or establish safe clearance. The numbers depend on topology and include hidden surfaces.

| Frame | Upper with existing head | Lower with existing head | Upper with lower | Upper self | Lower self |
| --- | ---: | ---: | ---: | ---: | ---: |
| 67 | 376 | 609 | 0 | 12 | 0 |
| 92 | 457 | 634 | 0 | 11 | 0 |
| 151 | 345 | 677 | 26 | 12 | 0 |

Start by isolating the upper folds in a section view and inspecting the inner return to the gum. Check whether the underlying rim needs to be reshaped or removed. Then extend the scale pattern out of the snout across the upper margin. Compare the same angles again before changing colour or lighting. Keep the reference switch in every pass. No site asset has changed.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Geometry, animation, UVs, shading, controls, lighting and framing modified for this study. [Credits](../../../../CREDITS.md).
