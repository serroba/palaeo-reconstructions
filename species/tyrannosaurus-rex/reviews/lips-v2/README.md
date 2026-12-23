# T. rex · Lip study 02 in motion

23 December 2026 · Visual study, specialist and physical phone reviews pending

[Watch v1 and v2](index.html) · [Original still comparison](../lips-v1/README.md) · [Evidence](../../evidence.json) · [Parent handoff](../../../../docs/histeclipse.md)

**Review question** — Can the lips stay together through the slight jaw movement in the existing idle clip, then part without a sudden jump? Watch the front teeth at half speed and scrub through the opening. On the phone, rotate to landscape for side by side. In portrait the larger views stack. V1 is on the left or top.

| Paired movie | Timing at 24 fps | What moves |
| --- | --- | --- |
| [Jaw opening](open.mp4) | 8 s · 192 frames | Idle with a new jaw curve. Camera moves from profile to oblique and back. Watch the separation around 2.5 s and the return to rest around 6.2 s. |
| [Site idle](idle.mp4) | 8 s · 192 frames | Unmodified 01_Idle. V1 exposes tooth tips. The new margin covers the row in the sampled profile views. |
| [Walk](walk.mp4) | 3 s · 72 frames | Unmodified 02_Walk. Teeth can show as the jaw parts. Watch the rear attachment and the fold below the lip. |

Each frame pairs the same head, jaw, light, orthographic camera and animation time. Both views come from one H.264 stream, 1792 × 608, split into two 896 × 608 images. The player uses only the selected movie. These are offline renders of the reference GLB plus generated geometry. They do not measure live 3D performance.

## Interpretation and decision

The [closed-mouth inference](https://doi.org/10.1126/science.abo7877) motivates this study. The tissue outline, skin colour, timing, compliance and ability to maintain contact during small movements are artistic choices. No new anatomical evidence is claimed. The reference is a general adult for the Hell Creek story.

V2 raises the mouth line, tapers the chin, reshapes the cheek attachment, remaps the head scales and adds a warm inner edge. The new **Flex at idle** shape compensates for small rotations relative to the proposed 11.2° rest. It peaks at 3.36° of opening and fades out by 10°. The wide correction starts at 5°. The jaw-opening study adds up to 19° of opening to idle and eases back to the proposed rest. All teeth remain in place. No independent tongue performance was authored.

**Keep as a study.** Some scales still stretch near the cheek. Inspect the lower join, gum clearance, opposite profile, tongue and a full gape before considering export. The original-surface intersection check at frame 149 found zero pairs in the limited v1 test region. This excludes the added margins and does not certify contact elsewhere. No new HistEclipse bundle was built. Retain the original web reference. V1 is reproducible at reconstruction commit `cff9918`.

## Reproduce

- Run `make test blender-check study lips-v2` from the repository root with Blender 5.2.3. Open `build/tyrannosaurus-rex/lips-v2.blend`. Press Space to play frames 0–191. Select the original idle or walk in the Action Editor to inspect the same corrective shapes with untouched source motion. Save edits under another name before regenerating.
- Run `python3 tools/review/preview.py 127.0.0.1` for a local browser. For phone review on trusted Wi-Fi, substitute the Mac's Wi-Fi IPv4 address. Open the printed URL. Only the viewer and three videos are served to the same /24 for up to four hours. Ctrl+C stops the preview.
- To rebuild movies, make Three.js 0.187.0 and @playwright/test 1.65.1 available to Node, install Chromium and place FFmpeg with libx264 on PATH. Run `node tools/review/render.mjs --motion`. Set CHROMIUM_PATH if needed. Review output under `build/tyrannosaurus-rex/motion/` before replacing retained videos. Omitting the flag rebuilds the v1 stills with cwebp.
- All three unencoded endpoint frames matched the start of their loop. Blender reopened the study and checked the jaw, corrective weights and sampled vertices. Chrome mobile emulation at 390 × 844 and 844 × 390 covered playback, seeking, half speed, reduced motion and layout changes over the LAN. A phone browser still needs a physical check.
- Parent worktree at `6cc57d8e` had local changes including the untracked dinosaur viewer and model files. This study uses the preserved 0.1.0 reference from the reconstruction repository. See the [parent navigation principle](https://github.com/serroba/histeclipse/blob/main/docs/navigation.md#guiding-principle) for a future globe trial.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Changes and credits](../../../../CREDITS.md).
