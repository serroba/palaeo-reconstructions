# American alligator V5 · Moving the femur

24 December 2026 · Codex · `work/alligator-body` · [V4 baseline](../alligator-v4/README.md) at `f0f03f4` · Local movement study, specialist review pending

[Side-by-side video](side-by-side.mp4) · [Portrait video](hip.mp4) · [Interactive viewer](../../build/alligator-v5/alligator.html) · [Blender study](../../build/alligator-v5/alligator-v5.blend)

**Watch the right caudofemoralis brevis.** In V4 the femur stays still and the short muscle barely changes. In V5 its insertion follows the thigh. As the right femur swings back, the belly shortens by 9.8 mm and the area of the marked section increases by 36%. The left muscle lengthens during the same movement. Both views have the same tail bend, pelvis position, scale, camera and lighting.

![V4 above V5 at frame 41, seen from below with the right femur swept back](comparison.png)

## Inspect the change

Rotate the phone sideways for adjacent panels. Portrait stacks V4 over V5. Choose **Brevis** for the short muscle at the right hip. Pause and scrub from frame 1 to 41, then on to 81 for the return. **Section** shows a magnified outline at the marked ring. The dashed outline in V5 shows V4 at the same instant. **Longus** follows the long muscle into the tail. Drag either view to rotate both. **Reset** returns to frame 41. **Video** plays the longus comparison in the current orientation.

| Right muscle | Version | Belly length, mm (1 → 41) | Section area, mm² (1 → 41) | Area vs V4 at frame 41 |
| --- | --- | ---: | ---: | ---: |
| Brevis | V4 | 42.0 → 42.0 | 158.7 → 158.7 | reference |
| Brevis | V5 | 46.9 → 37.1 | 136.7 → 186.4 | +17.4% |
| Longus | V4 | 272.9 → 270.9 | 245.4 → 245.4 | reference |
| Longus | V5 | 278.5 → 264.7 | 220.5 → 276.4 | +12.7% |

The 36% compares two V5 poses. The viewer compares V5 against V4 at the same frame. Length sums distances between section centres, excluding the connecting spans. The outlined area belongs to one mesh ring (zero-based 12 for brevis and 11 for longus). It measures local shape, with no inference about fibre length, activation or force. [Deformation samples](deformation.json) give the 41 outward poses for each side. Their stored `area_change_pct` uses V4 frame 1. The viewer recomputes its comparison from both areas.

## Evidence and assumptions

- *Alligator mississippiensis*, same source and scale as [V1](../alligator/README.md). Life stage unverified. The CT-derived skeleton anchors the study. There is no measured muscle segmentation, recorded stride for this specimen or new external CT fit score. The four muscle surfaces and their [14 attachments](anchors.json) carry forward the hypotheses in V3 and V4.
- [Gatesy's high-walk study](https://doi.org/10.1111/j.1469-7998.1991.tb03786.x) motivates the thigh sweep. [Contrast-enhanced XROMM](https://pubmed.ncbi.nlm.nih.gov/31691966/) shows the femoral head moving relative to the socket. The following parameters are illustrative choices. This loop isolates the hips with a fixed pelvis and omits the lower leg, foot contact, neighbouring thigh muscles, cartilage and outer skin.
- [Hip transforms](hip.json) use estimated centres (−44, ±29, −2) mm, with negative Y on the right and positive X toward the tail. Each side sweeps ±22° about Z, with 2–8° adduction and ±1 mm fore–aft glide. The sides move in opposition. The mirrored left femur crossed the asymmetric pelvis in V4. V5 moves that copy 3.6 mm laterally throughout the loop to clear it. This placement needs anatomical review. V4 is preserved.
- [hip.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v5/tools/alligator_v5/hip.py) transfers displacement from each femoral insertion to the proximal rings with distance-dependent weights. It scales radii by the inverse square root of smoothed local axial stretch, limits expansion near sampled bone and brevis surfaces, then iterates to recover each belly's V4 rest volume. The connectors follow their original bone and muscle vertices. Near-constant volume is a modelling assumption.

## Edit and verify

In Blender enable viewport overlays, select **Hip controls** and enter Pose Mode for **Femur.R** and **Femur.L**. Each bone drives its own rigid femur. Muscle and link surfaces use absolute shape keys baked for this sequence. Editing a pose manually will separate those surfaces from the new movement. Change the sweep and glide in `hip.py` and regenerate for a consistent comparison. Save any manual edits separately.

[studio.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v5/tools/alligator_v5/studio.py) reopened the saved scene with scripts disabled and evaluated all 81 frames. [Frame audit](motion.json) records triangle overlaps on the reduced meshes. Counts depend on mesh density and do not measure penetration depth.

| Peak across the loop | V4 | V5 |
| --- | ---: | ---: |
| Femur–torso triangle pairs including the pelvis | 148 | 0 |
| Muscle belly–bone or belly–belly pairs | 0 | 0 |
| Connector–bone pairs away from bone-end faces | 0 | 0 |
| Absolute volume drift from each V4 resting belly | 0.000441% | 0.000075% |

All 14 links stayed connected within 0.000031 mm. Eleven V5 links showed contact at the bone-end faces. Maximum discrepancy between the Blender vertices and reference samples was 0.000123 mm. These checks cover the prescribed loop only.

## Rebuild and handoff

[Rebuild V4 first](../alligator-v4/README.md#rebuild-and-handoff) and keep the earlier build folders. Use the V1 Python environment with NumPy and SciPy, Blender 5.2.3, macOS Arial Bold, FFmpeg with libx264, and V4's Node dependencies. Run from the repository root. The HTML and Blender links above resolve after this build.

The scripts for this version are no longer on the main branch. They are kept at the tag [`alligator-v5`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v5), together with every earlier version's. Check the tag out beside your working copy with `git worktree add ../palaeo-alligator-v5 alligator-v5` and run the commands there.

```sh
mkdir -p build/alligator-v5
cd build/alligator-v5
tool=../../tools/alligator_v5
py=../alligator/.venv/bin/python
"$py" "$tool/hip.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$tool/studio.py"
blender -b --factory-startup --disable-autoexec alligator-v5.blend --python-exit-code 1 -P "$tool/movie.py"
modules="$PWD/../alligator/node_modules"
THREE_DIR="$modules/three" ROLLDOWN="$modules/rolldown/bin/cli.mjs" "$py" "$tool/pack.py"
python3 "$tool/serve.py" "$(ipconfig getifaddr en0)"
```

The server prints a private Wi-Fi URL on port 5264 and exits after four hours. It serves four viewer files to the local /24. To repeat the browser checks from a second terminal in the same output directory, use Chrome and Playwright.

```sh
export NODE_PATH="$PWD/../alligator/node_modules"
node ../../tools/alligator_v5/check.cjs "http://$(ipconfig getifaddr en0):5264/"
node ../../tools/alligator_v5/check.cjs "file://$PWD/alligator.html"
```

- The rebuilt deformation and attachment files matched the originals byte for byte. Both videos decoded fully, 102 frames each including the hold and return. Chrome 159.0.8154.113 passed Wi-Fi and offline checks at 320×568, 568×320, 844×390, 1280×760 and 390×844, including both video orientations. Compressed HTML, geometry and JS total 3.21 MiB. No physical phone or Safari performance testing.
- A disposable checkout passed 11 existing tests and Blender check, seed and study builds. Ruff 0.17.8 passed on V5. Across tools and tests it reported the same 39 existing findings with and without V5. No hosted CI run.
- [HistEclipse](https://github.com/serroba/histeclipse) at `6cc57d8e` had pre-existing local changes and supplied web dependencies. The parent site, its navigation and all earlier studies are unchanged. No external upload or release.
- **Next experiment for the anatomy team.** Register a measured femoral trajectory, review the left socket offset and test the short muscle against adjacent thigh muscles. Recheck skin clearance before carrying any bulge to the body surface.

**Attribution.** Adapted from Macaulay et al. (2023), [Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [paper](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include alignment, simplification, mirroring, fitted motion, wrapping, deformation, section measurements and rendering. Three.js retains its MIT notice.
