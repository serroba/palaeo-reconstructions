# T. rex · Lip study 01

**23 December 2026 · Visual review pending** · [Open comparison](index.html) · [Evidence](../../evidence.json) · [First iteration](../../../../docs/first-iteration.md)

| Current geometry | With scaly lips |
| --- | --- |
| ![Exposed teeth](frames/profile-rest-base.webp) | ![Proposed resting mouth](frames/profile-rest-new.webp) |
| ![Three-quarter view](frames/angle-rest-base.webp) | ![Three-quarter view with lips](frames/angle-rest-new.webp) |

**Question.** Could a thin scaly margin cover the marginal teeth when this animal closes its jaws? The candidate covers the row at the proposed resting angle. Some tooth tips remain visible with the original idle jaw rotation. The two sides always use the same pose. Select **Site idle** to see the source pose from the viewer.

[AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Changes and credit](../../../../CREDITS.md). General adult for comparison. The [Cullen et al. study](https://doi.org/10.1126/science.abo7877) motivates the closed-mouth hypothesis. The outline, thickness, flex and colour of these tissues are interpretations.

## Matched views

| Jaw pose | Profile | Front | Three-quarter |
| --- | --- | --- | --- |
| Source idle | [Current](frames/profile-idle-base.webp) · [v1](frames/profile-idle-new.webp) | [Current](frames/front-idle-base.webp) · [v1](frames/front-idle-new.webp) | [Current](frames/angle-idle-base.webp) · [v1](frames/angle-idle-new.webp) |
| Source bite, diagnostic only | [Current](frames/profile-bite-base.webp) | [Current](frames/front-bite-base.webp) | [Current](frames/angle-bite-base.webp) |
| Wide gape | [Current](frames/profile-gape-base.webp) · [v1](frames/profile-gape-new.webp) | [Current](frames/front-gape-base.webp) · [v1](frames/front-gape-new.webp) | [Current](frames/angle-gape-base.webp) · [v1](frames/angle-gape-new.webp) |

The artist’s bite sample goes beyond initial contact. The proposed rest stops about 3.2° earlier. Both meshes and all teeth from the reference are retained. Each new margin follows its respective bone, with a corrective shape that retracts as the jaw opens. A portion of the existing head texture supplies the scales.

### How the resting position was selected

The proxy test compares triangles in the original head material with jaw weights below 0.1 against those above 0.9. Only triangles entirely more than 55 thousandths of a file unit forward of the jaw pivot are included. The table counts intersecting triangle pairs grouped by the upper triangle’s centre. These counts are technical checks on this mesh. They cannot establish biological occlusion or exclude all intersections with lips, gums or tongue.

| GLB local jaw angle | Rear 55–80 | Middle 80–130 | Front 130+ |
| --- | ---: | ---: | ---: |
| Attack bite, +14.42° | 0 | 21 | 0 |
| Proposed rest, +11.2° | 0 | 0 | 0 |

**Known issues.** Texture repetition, uneven shading at the chin and pinching at the mouth corners remain visible. The retraction is an exploratory movement. The study isolates the jaw with the rest of the animal fixed at idle, so the tongue and neck do not perform a coordinated bite. The source attack pose is kept as a diagnostic. No full idle or walking loop has been approved. No specialist review has occurred.

**Decision.** Keep the original in HistEclipse. Refine the lower transition and cheek attachment, then check both animation loops with a coordinated tongue before a site trial.

## Reproduction

- Baseline 0.1.0 at reconstruction commit `7ae0599`. Branch `rex/resting-mouth`. Original web model and poster unchanged. No new HistEclipse bundle.
- Run `make lips` with Blender 5.2.3. The generator reopens the saved file, checks the jaw test, verifies the corrective values and compares sampled posed vertices against the preview coordinates.
- Blender study frames 1–4 use +11.2°, original idle frame zero, 0° and the attack gape at frame 34 (24 fps). The diagnostic bite uses attack frame 48. The orthographic review camera has no focal length. Profile, oblique, front and reverse azimuths are 180°, 144°, 90° and 0°. The vertical offset is 23 over a horizontal distance of 460. Field width is 285 thousandths of a file unit, widened to 380 for gape. Lighting and camera are fixed within each matched pair.
- Browser renders use the same generated surface data with the web model. They are rendered independently from the Blender viewport. The phone review contains 16 pre-rendered pairs and a draggable split. All pairs and the split were exercised in Chromium at 390 × 844 over the local network. Physical phone review is pending.
- To regenerate the optional WebP stills, make Three.js 0.187.0 and @playwright/test 1.65.1 available to Node.js, install its Chromium browser and have `cwebp` on PATH. Run `node tools/review/render.mjs` from the project root. `CHROMIUM_PATH` can select a local Chromium executable. Review new output under `build/tyrannosaurus-rex/frames/` before replacing any retained views.
