# T. rex · Compare four Blender reconstructions in motion

[Play the comparison](index.html) · [Open the direct movie](comparison.mp4) · [V6 geometry checks](../face-v6/README.md) · [Evidence](../../evidence.json)

24 December 2026 · Adult T. rex for Hell Creek · Blender 5.2.3 · Reconstruction branch `rex/face-studio` at `a08b64e`

Start with **Original** and **V6**. Turn the phone sideways for side-by-side views. In portrait the earlier animal appears above V6. Choose **Wipe** and drag the gold handle across the face to see the difference at one angle. Tap **Wipe** again to return. Changing the earlier version, rotating the screen and switching layouts preserve the pose. **Zoom** crops both views to the mouth. Tap the paired views or use the play button to pause. The playback speed button toggles half speed.

| Pause on | What to examine |
| --- | --- |
| [Parting · 67](index.html?frame=67) | The front teeth appear as the jaw opens. Look at the far side of the lower lip. |
| [Open jaw · 92, V4 wipe](index.html?frame=92&compare=v4&wipe=1) | The pale strip below the snout in V4 is much thinner in V6. The scales stretch at the nose. |
| [Closing · 151, V5 comparison](index.html?frame=151&compare=v5) | V6 clears the cheek more cleanly but leaves a pointed rear corner and a triangular gap. |

The same eight-second opening curve, camera orbit and lights run at 24 fps in all four views. Each tile is 720 × 480. The movie camera moves, so the numbered poses have the same timing as the still studies but the angles can differ slightly. The original geometry retains exposed teeth. All views share the studio eye shader. V4 uses a connected mouth, V5 reshapes the snout and V6 also reshapes the chin. The exact lip outline and motion are artistic interpretations. The inner gum and upper folds still need inspection. V6 is a study, pending specialist and physical phone review.

## On the same Wi-Fi

From the repository root on the Mac, run the following command. Substitute the active Wi-Fi interface if it differs from `en0`.

```sh
python3 tools/review/preview.py "$(ipconfig getifaddr en0)" --face
```

Open the printed address on the phone. The preview uses port 5259 and accepts clients on the same local /24. Only six files are served, comprising the page, CSS, JavaScript, cover and two MP4s. The session ends after four hours or when stopped with Control-C. Keep the Mac awake. If inline playback is unavailable, open `comparison.mp4` at the same address. Original geometry is on the left and V6 on the right. Neither file needs an external player service.

## Reproduce the comparison

Use the revision that introduced this review, Blender, FFmpeg with libx264 and cwebp. Run the commands in a disposable checkout. The V5 input is the saved study from `54007e1`. If missing, generate it with `make face-studio` in a separate copy of that revision and supply its absolute path. Keep manual working files outside generated output folders.

```sh
make test blender-check study face-motion
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
  --python tools/review/face_motion.py -- build/tyrannosaurus-rex/face-v5/face-studio.blend
```

The first command renders the original and V6, creating the direct movie. The second renders V5 and includes the right half of [the V4 comparison](../face-v4/comparison.mp4). A single video supplies all four views to prevent drift during scrubbing. The top row holds the original and V6, the bottom row V4 and V5. The V4 tile has an additional generation of H.264 compression. `--pack-only` in place of the V5 path reuses existing PNGs. Outputs are in `build/tyrannosaurus-rex/face-motion/`. Retain `comparison.mp4`, `studies.mp4` and `cover.webp` alongside the viewer when saving a review.

## Verification

Blender reopened the generated study with scripts disabled. The 192-frame loop, reference switch, jaw dial and tracked camera passed. The three reference poses were also reopened in the original jaw study. Both encoded files contain 192 frames. The paired and four-view renders were checked at the opening poses.

With Chrome and `@playwright/test` available, run `node tools/review/check_face.cjs http://127.0.0.1:5259/` against `python3 tools/review/preview.py 127.0.0.1 --face`. The smoke test exercises eight viewport sizes, scrubbing, reduced motion, the pose buttons, half speed, version changes and the divider. Screenshots go to `build/tyrannosaurus-rex/phone-check/`. Short byte ranges and out-of-range requests were tested separately on both movies. Emulation does not confirm iPhone Safari playback or router reachability.

The parent viewer was located in the HistEclipse worktree `1678a495-b4ed-4f6d-ac3a-15f5cfe5a938/histeclipse`, at `6cc57d8e253f9cf4148aa712a2ca0cd7576781ef`. It has local edits in the dinosaur view, marks, body and tests plus untracked living-animal controls, styling and model files. This standalone review leaves the parent and globe unchanged. See the [parent integration guide](../../../../docs/histeclipse.md).

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Geometry, motion, shading, lighting and framing modified. [Credits](../../../../CREDITS.md).
