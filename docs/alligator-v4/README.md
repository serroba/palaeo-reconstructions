# American alligator V4 · Muscle wrapping in motion

24 December 2026 · `work/alligator-body` · [V3 baseline](../alligator-v3/README.md) at `8547f93` · Technical review complete, anatomical review pending

[Side-by-side video](side-by-side.mp4) · [Portrait video](wrap.mp4) · [Local interactive viewer](../../build/alligator-v4/alligator.html) · [Local Blender file](../../build/alligator-v4/alligator-v4.blend) · [Per-frame audit](motion.json) · [Deformation](deformation.json) · [Attachment paths](anchors.json)

![Paired caudofemoral muscles in V3 and V4 at maximum bend, viewed from below](comparison.png)

## Result

The two versions share the same skeleton, guided bend, camera and lighting. V4 reroutes both the long and short caudofemoral muscles on each side of the tail. The revised bellies clear the sampled skeletal surfaces throughout this bend while retaining each V3 muscle's estimated rest volume. The most visible change is the resting path. The outer skin has not been sculpted again.

| Check over 81 frames | V3 | V4 |
| --- | ---: | ---: |
| Muscle–bone triangle pairs, peak | 2,327 | 0 |
| Triangle pairs between the four bellies, peak | 540 | 0 |
| Link–bone triangle pairs outside bone-end faces, peak | 185 | 0 |
| Largest absolute individual volume drift from V3 rest | 1.391% | 0.00074% |

These are geometry checks on the reduced torso, mirrored femur and tail meshes. Each pair means two intersecting triangles. The counts depend on tessellation and do not measure penetration volume. Blender's BVH overlap test is independent of the point samples used for wrapping. The four V4 links with detected bone contact (01, 05, 10, 13) only register on faces sharing the intended endpoint. All 14 links remained connected to their target vertices. The Crossings display counts only muscle–bone pairs for the selected bellies. Yellow overlays project affected V3 faces through the mesh.

**How much motion is new?** At peak bend, applying only the old weights to V4's new rest mesh produces a maximum difference of 0.45 mm on the left longus and 0.09 mm on the right compared with the wrapped result. Across the 21 solved poses, individual left longus ring areas change by −5.92% to +2.07% from their own rest areas. The short muscle crosses the fixed hip and tail root and stays stationary. The tail follows the [three CT guides in V3](../alligator-v3/README.md#skeleton-and-fit). There is no new CT accuracy score. The source gives an external segmented body without measured muscle borders, activation or forces.

## Inspect and edit

- Open the viewer and rotate the phone for horizontal panels. Portrait stacks them. Play, pause or scrub the shared timeline. It starts automatically unless the browser requests reduced motion. Drag to rotate, pinch to zoom and press Reset to return to peak bend. Choose **Longus** and **Tail close-up** for the moving section. **Brevis** opens the hip. **Video** plays the matched render in the current orientation.
- The Blender study opens at frame 41. Frames 1, 41 and 81 are rest, maximum bend and return. V3 is above V4 in the camera view. They share skeletal mesh data, with absolute shape keys for the same sampled motion. This is a review file for a specified bend. Change the underlying controls in V3 for another pose, then regenerate V4 with the updated joint transforms. Blender hand edits are not read back by the numerical solver.
- [wrap.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v4/tools/alligator_v4/wrap.py) holds both rest profiles, the clearance settings and the path solver. [bake.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v4/tools/alligator_v4/bake.py) produces the shared frames. [studio.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v4/tools/alligator_v4/studio.py) reopens Blender and checks every frame. Save manual edits separately before regenerating.

## Method and limits

1. Reuse V3's four belly topologies, 14 bone landmarks, rest volumes and 31 rotation controls. Pull back the proximal ends that passed through the femur. The provisional longus route runs ventral to the pelvis and the brevis route lateral to it. Hand-selected path controls and relative widths are explicit in the solver. The [saltwater crocodile dissection](https://doi.org/10.1371/journal.pone.0175079) provided comparative attachment guidance. These sites are hypotheses for *Alligator mississippiensis*.
2. Subdivide skeletal triangles to sample obstacles. Cast 32 radial directions on every section. Limit them using the V3 skin's 1 mm distance field and 1.8 mm neighbourhoods around the skeletal samples. Solve brevis first, then include its surface when solving longus. The longus clearance uses the tightest limit across seven bend samples. Smoothing reduces abrupt changes. An early centre-shift method cleared bones but exceeded the resting skin by up to about 6.5 mm and was discarded.
3. Solve 21 poses from rest to maximum bend. Scale section radii inversely with the square root of local centreline stretch, apply the radial limits and iteratively correct enclosed triangle volume. We assumed near-constant volume for this study. Its applicability to this animal remains unverified. [An in vivo study of human muscle](https://pmc.ncbi.nlm.nih.gov/articles/PMC13823394/) illustrates why volume and local shape need separate checks.
4. Choose the nearest muscle vertex on the V3 attachment ring. Optimise a sampled connector from there to the original bone vertex using length, curvature, spacing and skeletal clearance. Transport the path with the bone and blend the residual to the moving muscle. These links are schematic. Remaining V3 muscle groups, tendon sheaths, sliding fascia, internal self-contact and forces are outside this test.
5. Both versions use the same interpolated pose samples in the review. V3 is resampled from the original weights. The numerical volume and crossing checks use the evaluated Blender geometry, before web quantisation to 1/60 mm. At the two extreme poses, every tested V4 belly vertex was within 1.25 mm of an occupied skin voxel. This does not prove exact containment between samples or in untested poses.

## Rebuild and handoff

First [reproduce V3](../alligator-v3/README.md#reproduce-and-verify) and retain the V1 and V3 build folders. Use the V1 Python environment, Blender 5.2.3, macOS Arial Bold, FFmpeg with H.264 and the same Three.js and Rolldown versions. Run from a fresh output directory.

The scripts for this version are no longer on the main branch. They are kept at the tag [`alligator-v4`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v4), together with every earlier version's. Check the tag out beside your working copy with `git worktree add ../palaeo-alligator-v4 alligator-v4` and run the commands there.

```sh
mkdir -p build/alligator-v4
cd build/alligator-v4
tool=../../tools/alligator_v4
py=../alligator/.venv/bin/python
"$py" "$tool/wrap.py"
"$py" "$tool/bake.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$tool/studio.py"
blender -b --factory-startup --disable-autoexec alligator-v4.blend --python-exit-code 1 -P "$tool/movie.py"
modules="$PWD/../alligator/node_modules"
THREE_DIR="$modules/three" ROLLDOWN="$modules/rolldown/bin/cli.mjs" "$py" "$tool/pack.py"
python3 "$tool/serve.py" "$(ipconfig getifaddr en0)"
```

The server restricts access to four viewer files on the private /24 for four hours. From the output directory run `NODE_PATH="$PWD/../alligator/node_modules" node ../../tools/alligator_v4/check.cjs "http://$(ipconfig getifaddr en0):5263/"`. Adjust the interface and dependency paths as needed. Both clips are embedded in the viewer. The offline HTML includes the geometry. Git stores the scripts, two videos, plate and audit files. Generated authoring files remain local.

- Blender reopened with scripts disabled. Original and repeated attachment route files matched byte for byte. Both MP4 files decoded completely. Each is 102 frames including the hold and return.
- Chrome 159.0.8154.113 passed Wi-Fi and offline controls at 320×568, 568×320, 844×390, 1280×760 and 390×844. Compressed initial files total 4.01 MiB. Video playback checked in both orientations. No physical phone, timing or device memory measurements.
- All 11 existing tests, catalogue, Blender check, seed and study passed in a disposable checkout. Ruff 0.17.8 passes on V4. The full branch has 39 pre-existing findings with or without V4. No hosted CI run.
- No changes to [HistEclipse](https://github.com/serroba/histeclipse). Its checkout at `6cc57d8e` had pre-existing local changes and supplied the web dependencies. No site release or external upload. Open V3 for the previous study.
- **Next experiment.** Add a measured hip rotation so the femoral insertions move relative to the pelvis. Check the two muscle groups against the neighbouring thigh and tail muscles before transferring displacement to the skin. Have a comparative anatomist inspect the paths first.

**Attribution.** Adapted from Macaulay et al. (2023), [Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [paper](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include alignment, mirroring, simplification, fitted motion, wrapping, measurements and rendering. Three.js retains its MIT notice.
