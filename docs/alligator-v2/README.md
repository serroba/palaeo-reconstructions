# American alligator V2 · Pelvis, thighs and tail

24 December 2026 · Worktree `work/alligator-body` · Baseline [V1](../alligator/README.md) at `31edbbf` · Static research study · Anatomical review pending

[Matched detail](comparison.png) · [Whole animal](whole.png) · [Measurements](metrics.json) · [Local interactive comparison](../../build/alligator-v2/alligator.html) · [Local Blender study](../../build/alligator-v2/alligator-v2.blend)

![V1 and V2 above paired muscle estimates and the CT body](comparison.png)

**Keep V2 as a working hypothesis.** Around the hips, V1 has a narrow pinch. Its replacement has fuller thighs and a broader, continuous tail base. The distal tail still misses the position of the scanned animal. This is a retrospective fit to one American alligator (*Alligator mississippiensis*). We did not infer age or sex. Muscle thickness and taper were revised after looking at this individual's CT comparison. This is unsuitable as an independent test of accuracy on another animal.

## Compare the versions

Drag either model to rotate both. The pair stacks on a narrow portrait screen. Turn the phone sideways to see them next to each other. **V1 / V2** opens at the pelvis. **V1 / CT** and **V2 / CT** preserve the camera. **Muscles** shows the estimated muscle groups over the skeleton opposite the gold CT surface. **Wipe** aligns the models behind a movable divider. Use **Outer tail** to see the posture problem and **Reset** to return to the initial comparison. The numbers always refer to the two skin estimates against CT.

The editable Blender 5.2.3 file opens with the same four groups as the detail plate. Select individual right and left muscles in collection 03. Toggle them to inspect deeper layers. Set the locations of two collections' mesh objects to the same XYZ to superimpose them. All objects share local coordinates, with display offsets in metres. Save edits separately. The skin is a snapshot. To regenerate it, change control points or radii in [model.py](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v2/tools/alligator_v2/model.py) and rebuild in a fresh output folder. Blender sculpt edits do not propagate automatically.

## Measurements

| Spatial band | V1 mean distance | V2 mean distance | V1 Dice overlap | V2 Dice overlap |
| --- | ---: | ---: | ---: | ---: |
| Pelvis | 3.95 mm | 2.58 mm | 91.5% | 95.3% |
| Upper thighs | 5.05 mm | 3.01 mm | 69.8% | 84.7% |
| Tail base | 8.40 mm | 4.14 mm | 69.3% | 86.4% |
| Outer tail | 21.97 mm | 21.32 mm | 18.4% | 24.1% |
| All hindquarters | 10.78 mm | 8.52 mm | 65.1% | 76.1% |
| Whole body | 6.78 mm | 5.76 mm | 81.9% | 85.2% |

![Whole animal in V1, V2 and the CT reference](whole.png)

The whole-body unions measure **3.83 L, 4.18 L and 4.32 L** in the order shown. These differ from V1's original 3.77 L and 4.34 L because that report summed raw segments. Here both estimates use their final smooth shells. The reference uses the original full-resolution CT-derived body segments from [Macaulay et al. 2023](https://datacat.liverpool.ac.uk/2164/), before display reduction. Each occupied 1 mm cube counts once, even at joints. Right limbs are mirrored in all comparisons. The source is a segmented body surface, with no individual muscle labels.

[Scoring](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v2/tools/alligator_v2/score.py) uses the [same grid](https://github.com/serroba/palaeo-reconstructions/blob/alligator-v2/tools/alligator_v2/grid.py) for all three. Vertical rays accumulate oriented crossings. The audit records rejected unbalanced rays and compares voxel volume with mesh volume per part. One ray near a foredigit was rejected. Surface samples are occupied voxels with a free face. We average nearest surface distances in each direction and then average those two means. Each query uses the complete opposite surface to avoid artificial cut faces. Dice is twice shared occupancy divided by the sum of occupancies. Smaller distance and higher Dice indicate better agreement. Decimal places aid reproducibility and do not imply submillimetre anatomical precision.

The fixed windows below use V1 millimetres. X increases from snout to tail, Y is lateral, and Z is dorsal. Windows can overlap and include adjacent tissues. They are neither independent samples nor isolated anatomical volumes.

| Window | X | Absolute Y |
| --- | --- | --- |
| Pelvis | [−80, −20) | below 36 |
| Upper thighs | [−80, −12) | at least 36 |
| Tail base | [−20, 175) | below 50 |
| Outer tail | 175 onward | all |
| Hindquarters | −80 onward | all |

The straight skeletal tail and curved CT tail have different poses. At X near 520 mm their lateral centres differ by about 50 mm. For a separate shape check, translate the occupied centre of each outer-tail section to the CT centre, rounded to the nearest grid cell. Keep the same X, size and orientation. This gives **75.0% versus 86.1% Dice**. It uses the answer to remove displacement, so it is excluded from the primary results and never changes the meshes.

## Evidence and modelling choices

- **Body and bones.** The [V1 procedure](../alligator/README.md#method-and-limitations) describes MuSkeMo 0.9.86, the six comparative crocodilians, 44 expanded envelopes, coordinate transforms and straight tail. V2 retains this baseline. It does not run a muscle solver. The input archive is identified by SHA-256 in the scorer.
- **Tail.** The [American alligator dissection, figure 3 and original tail section](https://pmc.ncbi.nlm.nih.gov/articles/PMC7674433/) informs the epaxial longissimus and transversospinalis and the ventrolateral ilioischiocaudalis. The paper also studies regrowth. We use the original anatomy discussion only. The specimens had lost distal tissue and do not establish the dimensions of this animal's caudofemoralis.
- **Hips and thighs.** [Klinkhamer et al. 2017](https://doi.org/10.1371/journal.pone.0175079) describe *Crocodylus porosus*. This related species informed the paths of caudofemoralis longus and brevis toward the proximal femur and the arrangement of iliotibialis, femorotibialis, adductors, flexor tibialis externus and puboischiofemoralis internus. We group subdivisions, approximate attachments and omit long tendons. The muscle meshes can intersect one another and bones. Their volumes cannot be summed as muscle masses.
- **Reconstruction.** Ten pairs of swept sections follow manually chosen paths in this skeleton's coordinates. Shape-preserving cubic interpolation controls centres and radii. The first pass overshot hindquarter volume by 24%. We reduced thigh radii, tapered lateral tail bulk and replaced the axial estimate with one continuous contour around the bundles. Skin allowances, smoothing and the medial ankle clearance are modelling choices. A 1 mm resampling of V1 also slightly changes the surface elsewhere. The generator reads no CT skin coordinates, but these decisions used observed discrepancies. This comparison cannot isolate the effect of muscles alone.
- **Credit.** Adapted from Macaulay et al. (2023), [Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [paper](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include alignment, reflection, muscle estimates, rebuilt contours, reduction, colours and rendering. No paper illustrations are reused. The interactive bundle retains the Three.js MIT notice.

## Reproduce locally

First [build V1](../alligator/README.md#reproduce-from-a-fresh-worktree) with both archives. The commands assume its Python environment, Node packages and macOS system fonts. Set BASELINE to a different V1 output directory if needed. Use a fresh destination for each experiment.

The scripts for this version are no longer on the main branch. They are kept at the tag [`alligator-v2`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v2), together with every earlier version's. Check the tag out beside your working copy with `git worktree add ../palaeo-alligator-v2 alligator-v2` and run the commands there.

```sh
mkdir -p build/alligator-v2
cd build/alligator-v2
tool=../../tools/alligator_v2
py=../alligator/.venv/bin/python
"$py" "$tool/model.py"
"$py" "$tool/verify.py"
"$py" "$tool/score.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python "$tool/studio.py"
modules="$PWD/../alligator/node_modules"
THREE_DIR="$modules/three" ROLLDOWN="$modules/rolldown/bin/cli.mjs" "$py" "$tool/pack.py"
python3 "$tool/serve.py" "$(ipconfig getifaddr en0)"
```

The private /24 server exposes four review files on port 5261 for four hours. In a second terminal from the same output directory run `NODE_PATH="$PWD/../alligator/node_modules" node ../../tools/alligator_v2/check.cjs "http://$(ipconfig getifaddr en0):5261/"`. The single offline HTML contains all 3D assets. Git keeps the scripts, measurements and plates. The Blender file, raw assets and HTML stay local under build.

## Checks and handoff

- The second build reproduced metrics byte for byte. Synthetic boxes checked raster orientation, union and recentering. The finished body is one closed solid. Cross-sections checked that the bent ankles stayed separate from the tail. Muscle vertices and selected hindquarter bone vertices were within 2.5 mm of an occupied voxel. These checks do not establish physiological plausibility.
- Blender reopened the saved scene with scripts disabled and checked the two envelopes, 20 muscle objects, 43 skeletal objects and 13 CT objects. Matched dorsal cameras, scale and lights. Static pose only. Motion, muscle forces and deformation remain untested.
- Chrome 159.0.8154.113 passed Wi-Fi and offline checks at 320×568, 568×320, 844×390, 1280×760 and 390×844. The compressed initial files total about 3.45 MiB. Physical device, load time and memory checks remain pending.
- Local checks followed the workflow on origin/main at `fde97ce`. All 11 unit tests, catalogue, Blender check, seed and study passed in a disposable checkout. Ruff 0.17.8 passes on the new tools. The branch has 39 existing findings with or without these tools. No hosted run or changes to CI. The existing workflow exercises the T. rex master. Run the alligator checks above separately.
- No changes to [HistEclipse](https://github.com/serroba/histeclipse) or its globe journey. The parent checkout at `6cc57d8e` had local changes and supplied installed web dependencies. No release candidate or external upload. Roll back by opening V1, which remains independently available.
- **Next experiment.** Freeze this revision. Use skeletal landmarks to pose the tail before comparing a second crocodilian, reserve its skin until scoring and report the unaligned result alongside any posture correction. Ask a comparative anatomist to review attachments before introducing joint motion.
