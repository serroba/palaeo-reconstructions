# Alligator V6 · state and how to resume

This file records what V6 left behind and how to pick it up. Next steps are tracked as [GitHub issues](https://github.com/serroba/palaeo-reconstructions/issues), not here.

## What exists

- [V1](../alligator/README.md) to [V5](../alligator-v5/README.md) are unchanged. [V6](../alligator-v6/README.md) keeps V5's hip swing and deformation and changes one thing: the copied left femur is mirrored across a plane fitted to the pelvis instead of the file's Y = 0. [Watch V5 and V6](../alligator-v6/side-by-side.mp4).
- Three facts from V6 apply to every later study. The specimen lies rolled 5° to 10° in its file, so the file's midline is not the animal's. V1's axis mapping flips one axis, so study coordinates are a mirror image of the animal. The scanned limb pose is a resting sprawl with the knee folded back. Use [frames.py](../../tools/gator/frames.py) for symmetry planes and joint coordinates. Use the `display` matrix in [frames.json](../alligator-v6/frames.json) to show any study-frame mesh upright and unmirrored.
- Mesh data, anchors and all measurements remain in the study's mirrored millimetre frame so that V1 to V5 scripts keep working. Only the viewer and the Blender parent empties apply the correction. Do not mix the two frames inside one calculation.
- The hip swing is still invented. [Sensitivity](../alligator-v6/sensitivity.json) shows that its size, the fore and aft glide and the sideways position of the hip centre dominate the muscle results.

## What the research found

- No processed, bone-level alligator hip trajectory is openly deposited. The Gatesy laboratory's X-ray studies deposit raw video on XMAPortal, which did not respond on 24 December 2026.
- The best open numbers are skin-marker hip angles through stance: Iijima et al. 2021, [Figshare 16669747](https://doi.org/10.6084/m9.figshare.16669747), CC BY 4.0, `Tables A3-12_limb joint angles.xlsx`, 195,032 bytes. The user approved this one download on 24 December 2026. On the original Mac it is in the V6 worktree's ignored `build/sources/iijima-2021-figshare-16669747/`, MD5 `892d12fe3a817a72dbe74d699c6f01a7`. Summarise it with `python3 -I tools/alligator_v6/measured_v6.py <file>`. The measured femur sweeps about 91° to 97° in stance against V5's 44°, and sits 45° to 59° below horizontal at mid-stance. Nothing from it has been applied to the model. Iijima et al. 2025, [Figshare 28485011](https://doi.org/10.6084/m9.figshare.28485011), CC BY 4.0, `osim_analysis.zip`, 42,861,305 bytes, may hold an OpenSim alligator hindlimb with inverse kinematics. The 2025 archive and the 2021 dataset's other three tables have not been downloaded. Each further download needs the user's permission.
- [frames.json](../alligator-v6/frames.json) reports V5's invented swing in the [Gatesy et al. 2022](https://doi.org/10.1111/joa.13635) hip convention. The scanned femur points 19° above horizontal. Walking alligators hold it 51° to 60° below. At the scan pose the convention's extension and rotation angles are close to their singularity, so use the `right_femur_direction` rows there.
- Lowering the femur by 20°, 40° and 60° shrinks V5's muscle effect steadily. At 69° V5's deformation raises an error because the long muscle's centre line comes within 1.22 mm of bone. The model cannot yet play a measured stride.
- The [review's evidence table](../alligator-v6/README.md#evidence-and-assumptions) lists every source, its licence and what was left unverified.

## Resume and verify

1. On the original Mac the ignored builds are in `$HOME/projects/palaeo-alligator/build/alligator*` for V1 to V5 and in the V6 worktree's `build/alligator-v6`. V6 was built with symlinks from its own `build/` to the older folders and never wrote into them. A fresh clone needs the [V1 inputs](../alligator/README.md#reproduce-from-a-fresh-worktree) and every rebuild through [V6](../alligator-v6/README.md#rebuild-and-handoff).
2. Run `build_v6.py` and compare `frames.json`, `hip.json` and `deformation.json` with the copies in `docs/alligator-v6`. It asserts that the right side is bit-identical to V5. Run the shared `scene.py` with V6's `scene.json`. It asserts that V5's 81 audit rows equal `docs/alligator-v5/motion.json` before applying the display frame.
3. Run `ruff check tools tests` and `make test blender-check seed study`. `tests/test_frames.py` needs NumPy, SciPy and trimesh. It skips in the catalogue CI, which installs none of them, so run it with the alligator environment: `build/env/.venv/bin/python -m unittest tests.test_frames`.
4. Match tail, lighting, camera and timeline when comparing. Keep the head-on cutaway and upright display for any hip question. Distinguish browser emulation from a physical phone.

## Known limits to carry forward

- The left limb and both left muscles are copies. V6 assumes the two hips were posed alike in the scanner.
- The hip centre is an estimate on a head that is not spherical, with no cartilage in the CT surface.
- Left muscle origins were snapped to the real left bones in V3 from seeds mirrored across the file's Y = 0. V6 did not reseed them across the pelvic plane. Near the midline the difference is small. At the left ilium it is not checked.
- V1 and V2 also copied the right limbs' bones, hulls and CT surfaces to the left across Y = 0. Volumes are unaffected. The copies' placement, and any contour comparison near the left limbs, carry the same roll error.
- The hip convention uses stand-ins for the paper's fitted spheres and cylinders: one estimated hip centre, the body's long axis in the pelvic plane, and a knee axis from the distal femur's shape. Published angles come from fitted shapes, so close comparison is not yet justified. MuSkeMo's shape fitters could supply them. MuSkeMo states no licence.
- The viewer ships both versions' surfaces in full, although the right side is identical. The offline HTML is 20 MB.
