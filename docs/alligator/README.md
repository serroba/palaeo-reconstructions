# American alligator · Predicting body volume from skeletal envelopes

24 December 2026 · First whole-animal comparison · Base `5a33eea` · Branch `work/alligator-body`

[Matched views](comparison.png) · [Measurements](metrics.json) · [Local Blender file](../../build/alligator/alligator.blend) · [Local interactive comparison](../../build/alligator/alligator.html) · [Tool evaluation](../animal-reconstruction-tools.md)

![Estimated and CT-derived alligator bodies, overhead and oblique](comparison.png)

**Result** — The raw segment estimates total **3.77 L** against **4.34 L** from the CT body surfaces. That is 13.1% low. The torso looks plausible in volume but differs in contour. The tail alone accounts for over half of the shortfall.

| Region | Model, mL | CT, mL | Relative error |
| --- | ---: | ---: | ---: |
| Head | 304.1 | 348.9 | −12.8% |
| Neck | 235.5 | 329.2 | −28.5% |
| Torso | 2,211.8 | 2,235.4 | −1.1% |
| Tail | 694.5 | 1,001.8 | −30.7% |
| One thigh | 51.2 | 74.8 | −31.6% |
| One shank | 31.6 | 36.6 | −13.8% |
| All regions including paired limbs | 3,772.5 | 4,343.2 | −13.1% |

The totals include all eleven region groups in the measurements file. Each segmented solid is counted separately. The estimates measure bulk before the joins are blended. They do not measure accuracy of individual muscles, surface shape or motion.

## Open the comparison

In the local HTML, drag either view to rotate both. Use **Wipe** for an aligned split, **Segments** to inspect MuSkeMo output and **Bones** to see what the reconstruction starts from. On a narrow screen the two views stack. Turn the phone sideways for a horizontal pair. The CT view retains the same scale and camera. The original authoring inputs stay outside the web server.

Blender opens in a matched orthographic view. Collection 01 is the smooth estimate. Switch its monitor off and enable 03 for bones or 04 for the raw estimates. Keep 02 on for the CT comparison. Use a separate file for manual edits. The display meshes are reduced and editable. Original full-resolution OBJ data remains in the input ZIP.

## Method and limitations

- [Macaulay et al. (2023)](https://doi.org/10.1038/s41467-023-37317-y) supplied the CT-derived morphology and comparative volume data. [Liverpool DataCat](https://datacat.liverpool.ac.uk/2164/) has the [Alligator archive](https://datacat.liverpool.ac.uk/2164/33/Alligator.zip). The [supplementary code archive](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-023-37317-y/MediaObjects/41467_2023_37317_MOESM4_ESM.zip) includes `SupplementaryCode3/CoM_part2crocslizards.csv`. Only the CSV is read. No downloaded research scripts run.
- The American alligator is present in the study underlying MuSkeMo’s non-avian preset. For this case we excluded it. Each expansion is the median body-to-hull volume ratio across the six remaining crocodilians, using the five complete pairs for hand volume. A factor below one was raised to one for the head. The estimator reads the alligator’s 44 published skeletal envelopes and tail bones. It never reads the animal’s CT skin surfaces. The resulting prediction is saved before comparison. This is a retrospective test of a single animal. The reference data were already accessible during development.
- [MuSkeMo 0.9.86](https://github.com/PashavanBijlert/MuSkeMo/releases/tag/v0.9.86---Blender-5.2-support-and-new-features) performs arithmetic volume expansion transverse to each hull’s principal axis. Neutral group names prevent automatic mirroring in the wrong anatomical frame. Hull winding is corrected before expansion. Each segment volume is checked against its requested factor. PCA axes and convex hulls simplify real anatomy.
- Tail skeleton coordinates differ from the rest of the file. We used a factor of 1,000 and an approximate translation of (0, 500, 2273) in the original millimetre frame to align the base. The two published tail hulls sum to 183.6 mL. The paper uses a single whole-tail hull, reproduced from WholeTail.obj at 229.2 mL. The expansion correction distributes the whole-tail estimate across the two sections in proportion to their original volumes. The remaining visible taper discontinuity and the straightened skeletal posture limit local comparisons. The transform affects placement, not the volume ratio. *Note, 1 January 2027: [Bones V44](../bones/v44/README.md) found from the scan's own grid that the tail begins 8.0 mm from there, 7.8 mm of it higher.*
- Both displays reflect the right limbs across the midline. The gold model uses the published segmented CT body surfaces with display simplification. The green body is an illustrative union sampled on a 1 mm grid with smoothing and small wrist and digit bridges. Its visible volume differs from the sum reported above. No anatomy is inferred from the surface colour. No CT details were sculpted back into the prediction.
- The next useful check is to repeat the procedure on another excluded animal and report per-region contour differences before changing the estimator. Inspect transverse sections at the tail base and hip. Avoid tuning the ratios to this specimen.

## Reproduce from a fresh worktree

Use [Blender 5.2.3](https://www.blender.org/) with MuSkeMo 0.9.86 installed in user add-ons. The files in `build/` are local and ignored by Git. The two archives must be saved as `Alligator.zip` and `scripts.zip` in the working directory below. The predictor checks both SHA-256 hashes. Use a new output directory for a new iteration.

The scripts for this version are no longer on the main branch. They are kept at the tag [`alligator-v1`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v1), together with every earlier version's. Check the tag out beside your working copy with `git worktree add ../palaeo-alligator-v1 alligator-v1` and run the commands there.

```sh
mkdir -p build/alligator
cd build/alligator
tool=../../tools/alligator
uv venv --python 3.12 .venv
uv pip install -r "$tool/requirements.txt"
blender -b --factory-startup --disable-autoexec --addons MuSkeMo --python-exit-code 1 --python "$tool/predict.py"
.venv/bin/python "$tool/compare.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python "$tool/studio.py"
npm install --no-save three@0.187.0 rolldown@1.2.19 @playwright/test
THREE_DIR="$PWD/node_modules/three" ROLLDOWN="$PWD/node_modules/rolldown/bin/cli.mjs" .venv/bin/python "$tool/pack.py"
python3 "$tool/serve.py" "$(ipconfig getifaddr en0)"
```

The server accepts only the four review files from clients on the local /24 for up to four hours on port 5260. Replace en0 if necessary. To test with Chrome from this directory in a second terminal, run `NODE_PATH="$PWD/node_modules" node ../../tools/alligator/check.cjs "http://$(ipconfig getifaddr en0):5260/"`.

**Checks** — The installed add-on loaded in a fresh background session. All 44 segment checks passed, the smooth display was one connected mesh, and the reopened Blender study contained the estimate, 13 CT meshes, 43 skeletal meshes and 44 raw estimates. The local and Wi-Fi viewer checks passed in Chrome emulation at five viewport sizes. Physical phone testing and specialist review remain pending. The original T. rex and HistEclipse worktrees were unchanged.

**Credit** — Derived from Macaulay et al., 2023, [University of Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164) and [Nature Communications](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include volume estimation, alignment, bilateral reflection, display smoothing, mesh reduction, colours, rendering and interactive comparison. Three.js includes its MIT notice in the viewer.
