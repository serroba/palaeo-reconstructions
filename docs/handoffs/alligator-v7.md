# Alligator V7 · state and how to resume

This file records what V7 left behind and how to pick it up. Next steps are tracked as [GitHub issues](https://github.com/serroba/palaeo-reconstructions/issues), not here. The [V6 handoff](alligator-v6.md) still applies for everything about frames, mirroring and the earlier versions.

## What exists

- [V1](../alligator/README.md) to [V6](../alligator-v6/README.md) are unchanged. [V7](../alligator-v7/README.md) plays the mean measured stance of one size class of walking alligators on the hip and carries the two tail muscles through it. [Watch V6 and V7](../alligator-v7/side-by-side.mp4).
- Hip landmarks are now fitted shapes. Use [landmarks.py](../../tools/gator/landmarks.py) and [shapes.py](../../tools/gator/shapes.py) for joint centres and axes. [landmarks.json](../alligator-v7/landmarks.json) holds the fits, how far each moves when its selection rule changes, and V5's swing in both the old and the fitted frames.
- [stance.py](../../tools/gator/stance.py) converts the paper's three angles to and from a pose. Its docstring lists every assumption. [signs_v7.py](../../tools/alligator_v7/signs_v7.py) tests the sign reading against the foot's path.
- [carry.py](../../tools/gator/carry.py) replaces V5's `reshape` for walking poses. `reshape` is now in [sections.py](../../tools/gator/sections.py) and V6 still builds with it.
- [build_v7.py](../../tools/alligator_v7/build_v7.py) builds V7. It also moves both right insertions, reseats the left muscles near the hip and reseeds five left origins. V7's anchors are in [anchors.json](../alligator-v7/anchors.json) beside V6's.
- [pack.py](../../tools/gator/pack.py) and its viewer store a repeated surface once and read the two version names from a version's `page.json`. They pack any pair of versions.
- Shared code is one package, [tools/gator](../../tools/gator): the maths, one Blender scene script, one video script, one packer, one viewer and one browser check. A version's folder holds only its build scripts, its page, its settings and its expected readouts. The scripts of V1 to V5 are no longer on the main branch. Each version's scripts as published are at the tags `alligator-v1` to `alligator-v7`.

## What is measured

Only the right hip's three angles from foot-down to foot-off, as the mean of 20 strides of one animal. Everything else in the motion is copied, mirrored, replayed backward or illustrative. The [review's first table](../alligator-v7/README.md#what-is-measured-and-what-is-not) lists each part. Do not describe the loop as a stride.

## Evidence state

- The angle table is `Tables A3-12_limb joint angles.xlsx` from [Figshare 16669747](https://doi.org/10.6084/m9.figshare.16669747), CC BY 4.0, 195,032 bytes, MD5 `892d12fe3a817a72dbe74d699c6f01a7`. It is in the ignored `build/sources/iijima-2021-figshare-16669747/` on the original Mac and is not in the repository. Its ten sheets cover the humerus, elbow, wrist, femur, knee and ankle. V7 uses the three femur sheets and, for the sign test only, the knee sheet.
- The paper states its axes, rotation order and right-hand rule. It does not state positive directions, moving or fixed axes, or the reference body. V7's reading is an assumption with three supports, set out in the [review](../alligator-v7/README.md#how-the-papers-angles-become-a-pose). It was found wrong on 31 December 2026: see [Bones V35](../bones/v35/README.md). [Bones V38](../bones/v38/README.md) plays a recorded stride on the same bones instead, and is the one to build on. [Bones V39](../bones/v39/README.md) hangs the scan's own skin on all of its bones and walks it. [Bones V40](../bones/v40/README.md) cuts that skin to another crocodilian's bones: the trunk comes out right, and how lean the rest is has to be chosen. [Bones V41](../bones/v41/README.md) gives the base one number for that. [Bones V42](../bones/v42/README.md) puts a scanned chicken back as it lay, which gives the bird base a body. [Bones V43](../bones/v43/README.md) walks it in its own skin, by a tinamou's stride brought to published chickens' angles. [Bones V47](../bones/v47/README.md) levels its back, bends its neck and holds its head still as a filmed chicken does. [Bones V48](../bones/v48/README.md) folds its wings as a photographed chicken's are, and is the bird's rig to build on. [Bones V49](../bones/v49/README.md) lays its skin on a tinamou's bones: the back and the limbs come out right and the breast too thin, so it gives the base one number for how full the breast is. [Bones V50](../bones/v50/README.md) lays it over the published outlines of a Velociraptor's bones, as a first draft without feathers, and marks what is the chicken's, what is an outline and what is guessed. [Bones V51](../bones/v51/README.md) does the same for a Microraptor from one list of settings, holds its shin and tail to two fossils that kept their flesh, and is the one to start the next animal from. [Bones V52](../bones/v52/README.md) gives the Velociraptor a wider neck and a curved root to its tail, and is the version of it to go on from. [Bones V44](../bones/v44/README.md) puts the alligator's tail bones back where the scan had them. [Bones V45](../bones/v45/README.md) lays its neck straight and lets its back and tail bend as it walks. [Bones V46](../bones/v46/README.md) lets the tail down to the ground, and is the rig to build on in place of V39's, V44's and V45's. The tail had begun 8.0 mm from its place in every version here, so the tail muscles' anchors on it are too low. Bones V39 found that the scan's tail bones are straight where its tail skin is bent and leaning, so the two must be laid together before either is posed. The paper's supplement and Sullivan 2007, which it follows, have not been read.
- The insertion sites rest on geometry and on one description of another species read through an automated summary. No figure or dissection has been checked.
- The scanned animal's mass is not recorded here, so the choice of the Large class is not matched to the specimen.
- No further dataset has been downloaded. Each download needs the user's permission.

## Resume and verify

1. On the original Mac the ignored builds are in `$HOME/projects/palaeo-alligator/build/alligator*` for V1 to V5 and in this worktree's `build/alligator-v6` and `build/alligator-v7`. V7 reads the earlier folders and never writes into them.
2. Follow the [rebuild commands](../alligator-v7/README.md#rebuild). `build_v7.py` takes about ten minutes and stops if a section cannot be placed. `scene.py` asserts that V6's 81 audit rows equal `docs/alligator-v6/motion.json`, that nothing crosses in either version, and that volume holds.
3. Compare `frames.json`, `stance.json`, `deformation.json` and `motion.json` with the copies in `docs/alligator-v7`.
4. Run `ruff check tools tests` and `make test blender-check seed study`. `tests/test_frames.py`, `test_shapes.py`, `test_stance.py` and `test_carry.py` need NumPy, SciPy and trimesh. CI installs them and fails if a test skips. Locally run `build/env/.venv/bin/python -m unittest tests.test_frames tests.test_shapes tests.test_stance tests.test_carry`.
5. A new version adds a folder with its build script, `scene.json`, `page.html`, `page.json` and `expect.cjs`, and imports from `gator`. Change a shared module only if the earlier versions still rebuild to the committed JSON, byte for byte.

## Known limits to carry forward

- The return half of each limb's loop is the stance played backward. Swing was not recorded.
- The femur comes within 0.36 mm of the pelvis on the left and 0.78 mm on the right at the Large class's extremes. Nothing crosses.
- The short muscle lengthens by up to 42 % along its centre line. That depends on the insertion site and on blending lengths inherited from V5.
- Medium and Small were checked for femur clearance only. No muscles were built for them.
- The left limb, both left muscles near the hip and the left stroke are mirrored from the right. The left origins sit on real left bones.
- The haemal arches are about as thick as the mirror planes' fitting error. The facing rule, not the plane, decides which face a mirrored origin lands on.
- The knee, shin and foot are absent. The sign test assumes a shin length.
- V6 and V7 share three surfaces, so their offline viewer is still 20 MB.
- Blender sometimes draws the bones black for a run of frames and reports no error. It happened in 3 of 9 video renders on a busy machine. The cause is not known. `film.py` now stops at the first such frame. Render again if it does. The stills that `scene.py` renders are not checked.
- No physical phone or specialist has checked V7.
