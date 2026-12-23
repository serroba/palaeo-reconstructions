# T. rex · Lip study 03

23 December 2026 · Local visual study · Specialist and physical phone reviews pending

[Open jaw at frame 92](index.html?frame=92) · [Play the comparison](index.html) · [All four versions](open.mp4) · [V2 notes](../lips-v2/README.md) · [Evidence](../../evidence.json)

The open jaw in v2 showed a second ridge below the lower lip. Start at **Open jaw**, choose **Zoom** and follow the chin back to the cheek. The visible step is smaller in v3. Texture scale and shading still change near the corner and the upper attachment is visible in close-up. This is a useful comparison point for the next edit.

## Keep the comparisons useful

The controls change the left or top animal. The right or bottom animal stays on v3. Each frame uses one camera, light setup and rig pose. Original shows the exposed teeth with the same study motion. V1 adds scaly margins. V2 adds small-angle flexion. V3 changes the attachment and skin mapping. The original model, teeth, Blender master and previous studies are retained.

| Frame at 24 fps | Inspect | Watch for |
| --- | --- | --- |
| [67 · Parting](index.html?frame=67) | Gum and inner cheek | Gum showing through the outer skin, pinching or a sudden change in thickness |
| [92 · Open jaw](index.html?frame=92) | Three-quarter view from the reported issue | Double ridge beneath the chin and a hard line at the snout |
| [151 · At rest](index.html?frame=151) | Snout and contact line | Exposed tooth tips or a floating lower edge |

For another revision, keep these three frame numbers and the opening curve fixed. Record which issue prompted the change, which view improved, what got worse and what remains open. Keep earlier review directories intact. Add the next review to the [species guide](../../README.md). The quadrants in this movie are a compact review format. Each revision can be regenerated separately.

## What changed

- The lower edge follows sections measured on both sides of the existing adult mesh. At frame 149, the Blender check casts rays at two heights across 11 stations and verifies the 44 radii stored in [rex_v3.py](../../../../tools/rex_v3.py). The coordinate system follows the v1 rail in thousandths of a model unit. These are measurements of an artistic model.
- The lower root stays anchored under the chin. The open shape retracts away from the front teeth. A vertex alpha gradient softens the join near the roots, with an opaque free edge. The upper and lower strips sample different areas of the existing head atlas. The surfaces remain separate and editable.
- The [closed-mouth inference](../../evidence.json) is unchanged. Root positions, colouring, transparency and deformation are artistic choices. The limited intersection test excludes the added lips. Check the opposite side, translucent material sorting and the full walk and idle before a site trial. If the seam persists, test a continuous skin surface across the join.

## Rebuild locally

1. Run `make test blender-check study lips-v3`. Open `build/tyrannosaurus-rex/lips-v3.blend`. Press Space or step to frame 92. Toggle the REX-03 collection to inspect the underlying teeth. Save edits to a new file before rebuilding.
2. Run `python3 tools/review/preview.py 127.0.0.1 --v3` to view the retained movie. For trusted Wi-Fi use the Mac’s local IPv4 address instead. The server uses port 5258 and accepts hosts on the same /24 for four hours. Append `?frame=92` to the printed URL to pause at the open jaw.
3. To regenerate the movie, follow the [v2 renderer setup](../lips-v2/README.md#reproduce) and run `node tools/review/render.mjs --v3`. Review `build/tyrannosaurus-rex/motion-v3/open.mp4` before replacing anything. The 1600 × 1088 H.264 stream holds four synchronized 800 × 544 views in reading order, original through v3. The 192 frames span eight seconds. The renderer checks the loop endpoint before encoding.

The Blender 5.2.3 study was reopened and checked. Chrome mobile emulation covered fixed-frame switching, zoom, playback, seeking, half speed, reduced motion and portrait and landscape layouts. These pre-rendered views do not measure live 3D performance. No changes were sent to [HistEclipse](../../../../docs/histeclipse.md). The reference is 0.1.0 and the previous reconstruction commit is `db9031e`.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Changes and credits](../../../../CREDITS.md).
