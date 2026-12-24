# American alligator V3 · Articulated tail and muscle attachments

24 December 2026 · `work/alligator-body` · [V2 baseline](../alligator-v2/README.md) at `7e5e7a5` · Anatomical review pending

[Watch the bend](tail.mp4) · [Matched comparison](comparison.png) · [Attachment detail](attachments.png) · [Measurements](metrics.json) · [Landmark register](attachments.json) · [Local interactive viewer](../../build/alligator-v3/alligator.html) · [Local Blender scene](../../build/alligator-v3/alligator-v3.blend)

![V2 straight tail, V3 pose and CT body from above and from the side](comparison.png)

## What changed

Can a different posture account for the large outer-tail error without sculpting the body again? **Yes, for this specimen.** The model retains V2's skin at rest. A chain of 31 mobile controls bends the tail in two directions. Three points taken from the CT body guide the rotations. The rest of the body stays fixed. The total enclosed mesh volume changes by less than 0.01%.

The 26 muscle links are a separate anatomical experiment. They attach the existing muscle envelopes to estimated skeletal landmarks. They exert no forces on the skin or rig. The resulting comparison isolates pose. Neither the scanned animal's muscle borders nor its joint angles were supplied as ground truth.

| Fixed spatial band | V2 distance | V3 distance | V2 Dice | V3 Dice |
| --- | ---: | ---: | ---: | ---: |
| Outer tail | 21.32 mm | 2.83 mm | 24.1% | 83.5% |
| Tail base | 4.14 mm | 2.77 mm | 86.4% | 90.9% |
| Pelvis | 2.58 mm | 2.58 mm | 95.3% | 95.3% |
| Upper thighs | 3.01 mm | 3.01 mm | 84.7% | 84.7% |
| Hindquarters | 8.52 mm | 2.77 mm | 76.1% | 88.7% |
| Whole body | 5.76 mm | 3.09 mm | 85.2% | 89.9% |

The [V2 definitions](../alligator-v2/README.md#measurements) are unchanged. Each occupied 1 mm voxel is counted once. Distance is the average of both directed means between nearest surface samples. Dice is twice the intersection divided by the sum of occupied volumes. The fixed outer-tail window starts at X = 175 mm. Both versions are measured against the original full-resolution segmented body. Display meshes are lighter. All V2 region results are rechecked against its saved report.

**Control for shape.** After independently translating each outer-tail cross-section to the corresponding CT centre, Dice was 86.10% for V2 and 86.01% for V3. Cross-sectional agreement is essentially unchanged. The tip falls short once bent. Occupied volume within the fixed outer window goes from 1.65% low to 2.37% low. These small differences can reflect how the bent tail crosses fixed planes. Surface armour, fine taper and pose at the tip still need work. These scores describe a fit to the same animal used during modelling.

## Review the study

- **Phone.** Start on V2 / V3. Turn sideways for horizontal panels. Drag either animal to rotate both. V3 / CT and Wipe let you move the split across corresponding surfaces. Press Play or scrub from rest to 100%. Scores always describe the endpoints. Muscles starts underneath the animal. Choose a group to isolate its landmarks. Cyan marks origins and gold marks insertions projected through the tissue. Reset returns to the outer-tail comparison.
- **Blender.** Open the local file with scripts disabled. The Bodies view layer shows V2 above V3 above CT. The Attachments layer replaces V3 with the live skeleton, muscle envelopes and landmark markers. Scrub to frames 1, 41 and 81 for rest, fitted pose and return. Enable overlays, select Tail • FK and enter Pose Mode to edit an individual rotation. Save manual edits separately. Collection 06 contains spans and 07 contains markers with the corresponding surface vertex IDs. Change seeds in [attach.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v3/tools/alligator_v3/attach.py) and rebuild to revise the assignments.
- **Motion.** The clip plays the approach, holds the pose and reverses. The phone uses the same chain with a smooth time curve. This is an inspection movement. No swimming kinematics, physiological limits or active contraction were measured.

## Skeleton and fit

The [input archive](https://datacat.liverpool.ac.uk/2164/) contains a single straightened WholeTail OBJ with many disconnected components. See [V1](../alligator/README.md#method-and-limitations) for alignment and the MuSkeMo baseline. [pose.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v3/tools/alligator_v3/pose.py) uses the reduced skeletal mesh, selects larger midline components by area and location, and estimates pivots between their longitudinal centroids. The first pivot is at X = 61 mm, beyond the folded ankles. The last small fragments share a control. Pivots lie on the rest X axis. The count describes the rig only. It does not establish an anatomical vertebral count or precise joint centres.

Bone components use rigid assignments. Skin and axial muscle vertices blend neighbouring transforms. The torso, thighs and folded feet are protected. Rest lengths are fixed. The optimiser matches Y and Z offsets between the V2 and CT occupied centres within 9 mm slabs at X = 145, 295 and 485 mm. It penalises large rotations and abrupt changes between neighbours. Each rotation component is bounded at 0.05 radians as a numerical choice. The saved guides, angles and pivots are in [metrics.json](metrics.json). The tip can shorten in X. No independent scan was held out. A fossil-only reconstruction could not use these CT targets.

## Attachment hypotheses

![Paired caudofemoralis envelopes and attachment sites projected onto the skeleton](attachments.png)

| Bilateral group | Estimated landmarks per side |
| --- | --- |
| Caudofemoralis longus | Three haemal arch samples and the proximal ventral femur near the fourth trochanter |
| Caudofemoralis brevis | Posterior ilium, proximal caudal region and fourth trochanter region |
| Iliotibialis | Lateral ilium and anterior proximal tibia |
| Femorotibialis | Dorsal femur and proximal tibia near the cnemial crest |
| Adductors | Ischium and ventral femur |

The comparative basis is the [saltwater crocodile digital dissection by Klinkhamer et al.](https://doi.org/10.1371/journal.pone.0175079). This is a related species. The [original-tail discussion in the alligator dissection](https://pmc.ncbi.nlm.nih.gov/articles/PMC7674433/) informed the earlier axial grouping. No published coordinates were transferred. Five other paired envelopes remain visible in All groups without explicit attachments.

For each proposed site the generator finds the nearest skeletal vertex to a manual seed, picks a surface vertex on a specified muscle ring or region and builds a tapered connector between them. Endpoints inherit the host weights. The [register](attachments.json) records the seeds, indices, posed coordinates and distances. Use those indices with this specific mesh build only. Right limb geometry is mirrored. Some left caudal sites fall just across the centreline on asymmetric fragments. In particular, the long brevis connections span about 24–27 mm and need review for routing through bone. The spans represent landmark relationships. They omit accessory tendons and wrapping and do not establish tendon lengths. No collision or force validation is claimed.

## Reproduce and verify

First [reproduce V2](../alligator-v2/README.md#reproduce-locally), including V1's two archives and tools. The commands assume V1's Python dependencies, macOS fonts, Blender 5.2.3 and installed Node dependencies. Use a fresh folder for manual experiments. Generated files are ignored by Git.

The scripts for this version are no longer on the main branch. They are kept at the tag [`alligator-v3`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v3), together with every earlier version's. Check the tag out beside your working copy with `git worktree add ../palaeo-alligator-v3 alligator-v3` and run the commands there.

```sh
mkdir -p build/alligator-v3
cd build/alligator-v3
tool=../../tools/alligator_v3
py=../alligator/.venv/bin/python
"$py" "$tool/pose.py"
"$py" "$tool/attach.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python "$tool/studio.py"
# Optional H.264 clip, requires FFmpeg
blender -b --factory-startup --disable-autoexec alligator-v3.blend --python-exit-code 1 --python "$tool/movie.py"
modules="$PWD/../alligator/node_modules"
THREE_DIR="$modules/three" ROLLDOWN="$modules/rolldown/bin/cli.mjs" "$py" "$tool/pack.py"
python3 "$tool/serve.py" "$(ipconfig getifaddr en0)"
```

The local /24 server exposes four viewer assets on port 5262 for four hours. From the output directory use `NODE_PATH="$PWD/../alligator/node_modules" node ../../tools/alligator_v3/check.cjs "http://$(ipconfig getifaddr en0):5262/"`. Substitute the correct interface or installed package paths as needed. Three.js retains its MIT notice.

- The second build reproduced the metrics and attachment JSON byte for byte. Eleven sampled bends checked volume and face normals. Blender reopened the generated scene with scripts disabled. All 26 link endpoints followed their assigned surface vertices over all 81 frames. At frames 1, 41 and 81 the largest difference between the Blender skin and the scoring geometry was below 0.001 mm. This checks the implementation, without implying submillimetre anatomical accuracy.
- Chrome 159.0.8154.113 passed Wi-Fi and offline tests at 320×568, 568×320, 844×390, 1280×760 and 390×844. Compressed initial files total 3.69 MiB. Physical phones, device memory and load time are untested.
- Local CI equivalents passed catalogue, 11 tests, Blender check, seed and study. Ruff 0.17.8 passes on V3. The full branch still has 39 pre-existing findings. No hosted run. Use the study-specific checks above in addition to the T. rex pipeline.
- The [HistEclipse parent](https://github.com/serroba/histeclipse) checkout at `6cc57d8e` supplied installed dependencies and had existing changes. Its site, return journey and assets remain untouched. Roll back by opening V2. No release or external upload.

**Next decision.** Have a comparative anatomist check the proximal caudal and femoral sites, especially the brevis paths. Then test a pose derived from vertebral landmarks alone on a second animal before opening its skin reference. Keep that test separate from guided fits.

**Credit.** Adapted from Macaulay et al. (2023), [Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164) and [Nature Communications](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include alignment, mirroring, mesh reduction, pose fitting, attachment estimates, animation, colouring and rendering. No dissection figures are reproduced.
