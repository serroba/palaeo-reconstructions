# American alligator V6 · Seating the left hip

24 December 2026 · Claude · `claude/palaeo-reconstructions-v6-5d6b41` · [V5 control](../alligator-v5/README.md) at `75fb0bf` · Local frame study, specialist review pending

[Side-by-side video](side-by-side.mp4) · [Portrait video](front.mp4) · [Interactive viewer](../../build/alligator-v6/alligator.html) · [Blender study](../../build/alligator-v6/alligator-v6.blend) · [Handoff](../handoffs/alligator-v6.md)

**Look at the femur on your right.** It is the animal's left, a copy of the one real limb in the scan. In V5 it hangs low and crooked beside an upright pelvis. In V6 it matches the right femur across the pelvis's own midline. The swing, tail bend, scale, camera and lighting are the same in both. The right side is identical to V5 to the last bit.

![V5 above V6 at frame 41, seen from the head with the trunk cut away](comparison.png)

## What V6 answers

The [V5 handoff](../handoffs/alligator-v5.md) asked whether a measured hip trajectory could replace the invented sweep, and said to check frames, scale, phase and the left socket offset first. Those checks changed the plan.

| Check | Result | Consequence |
| --- | --- | --- |
| Reproduce V5 | Deformation, attachments, hip transforms and all 40 motion caches rebuilt byte for byte | V5 is a sound control |
| Left socket offset | The pelvis's plane of symmetry is rolled 8.1° from the file's Y = 0. V5's left hip centre sat 9.0 mm from the mirrored position of the right one | V6 mirrors across the fitted plane and drops the 3.6 mm push |
| Handedness | V1's `world()` flips one axis. Every study since V1 is a mirror image of the animal | V6 displays upright and unmirrored. Lengths, areas and volumes are unaffected |
| Scan pose | The scanned femur points 19° above horizontal and 10° behind straight sideways. Its condylar axis stands 21° from vertical, so the knee folds back along the tail | A measured stride cannot be applied as offsets from this pose |
| Measured trajectory | No bone-level alligator hip trajectory is openly deposited in processed form. Skin-marker hip angles for the stance phase are, under CC BY 4.0. One table was downloaded and summarised after the build, with the user's permission | V6 fits nothing. It reports the invented swing in the published hip convention, tests how much each invented number matters and sets the measured ranges beside it |

## Inspect the change

Open the viewer on a phone. **Head-on** is the default. It looks from the head toward the tail with the trunk hidden in front of the hips, so the animal's left is on your right. Rotate the phone sideways for adjacent panels. Portrait stacks V5 over V6. Scrub from frame 1 to 41, then on to 81 for the return. **Left hip** with **Angle** shows the short muscle from below and outside. **Section** shows a magnified outline of the left muscle. The dashed outline in V6 is V5 at the same instant. Drag either view to rotate both. **Reset** returns to frame 41, head-on. **Video** plays the comparison in the current orientation.

| Left side | V5 | V6 |
| --- | ---: | ---: |
| Hip centre from the right one mirrored in the pelvis, mm | 9.0 | 0.0 |
| Femur to pelvis, nearest through the loop, mm | 1.21 to 1.45 | 2.14 to 3.17 |
| Sideways push applied by hand, mm | 3.6 | 0 |
| Brevis belly length, frame 1 → 41, mm | 38.6 → 48.2 | 38.2 → 48.2 |
| Brevis section area, frame 1 → 41, mm² | 196.3 → 144.6 | 182.9 → 137.1 |
| Longus belly length, frame 1 → 41, mm | 267.9 → 281.1 | 270.1 → 283.2 |
| Longus section area, frame 1 → 41, mm² | 281.6 → 223.9 | 256.0 → 217.1 |

The right femur keeps 2.02 to 2.89 mm from the pelvis in both versions, so V6's left side now sits in the same range as the real one. Lengths and areas are measured as in [V5](../alligator-v5/README.md#inspect-the-change). They describe the model's shape. They say nothing about fibre length, activation or force. [Frames and joint coordinates](frames.json) hold the fitted plane, both hip centres, the upright display matrix and the clearance for every frame. [Deformation samples](deformation.json) give all 41 outward poses for both versions.

## How the plane was found

[frames.py](../../tools/gator/frames.py) mirrors a bilateral bone across a first guess, registers the copy back onto the original with [trimesh](https://trimesh.org/)'s rigid ICP, and reads the plane from the combined transform. It names no species or bone. For the pelvis it used the 6,881 torso vertices behind x = −75 mm. The mismatch between the bone and its mirror image fell from 2.60 to 0.82 mm RMS. The remaining 0.82 mm is real asymmetry plus mesh sampling.

The roll is not confined to the pelvis. About the long axis the same fit gives 5.2° at the chest, 7.3° at the lumbar spine, 7.9° at the pelvis and 9.9° at the tail base. The pelvis's 8.1° total includes 1.7° of yaw. The animal lay rolled in the scanner with a slight twist along its length. Mirroring across the file's Y = 0, as every version since V1 has done, therefore misplaces a copied limb more the further back it sits.

## The swing in the published hip convention

[Gatesy et al. 2022](https://doi.org/10.1111/joa.13635) define the archosaur hip's three angles from frames fixed to the pelvis and the femur. Measured alligator and crocodile hips are reported this way, so V6 reports its invented swing the same way. Every number below describes V5's invented motion of the right femur. None is a measurement.

| Right hip | Frame 1, forward | Frame 21 | Frame 41, back | Walking at mid-stance, measured |
| --- | ---: | ---: | ---: | ---: |
| Abduction from the midline plane | 69.0° | 73.4° | 57.0° | about 30° to 39° |
| Femur below horizontal | −16.6° | −13.7° | −9.6° | 51° to 60° |
| Femur behind straight sideways | −13.0° | 9.5° | 31.7° | near 0° |
| Extension | −53.0° | −124.2° | −162.2° | not compared |
| External rotation | −132.9° | 155.3° | 118.0° | not compared |

The walking column is from [Reilly et al. 2005](https://doi.org/10.1242/jeb.01473): five alligators of 247 to 333 g on a treadmill, with the femur 51° to 60° below horizontal and roughly square to the body at mid-stance. With the femur square to the body that equals 30° to 39° of abduction in the standard. A Nile crocodile in a high walk gives 27° to 38° ([Wiseman et al. 2021](https://doi.org/10.1111/joa.13431), another species, bones posed from markers in the pelvis and shin). The model's femur points above horizontal through the whole loop and stands 57° to 75° out from the midline plane. The same crocodile reaches 72° to 99° in a sprawl. The loop is therefore the swing of a resting, sprawled limb. It is not a stride.

The standard's first and third angles trade off against each other as abduction nears 90°. Here a 45° swing reads as 109° of extension with the rotation wrapping through 180°. Those two rows are correct and are not useful for this pose. The second and third rows give the same information in a form that stays steady. With the femur lowered to walking height all three standard angles behave.

V6's left hip gives the right hip's numbers half a cycle later, as a mirrored pair should. V5's left hip gives different angles, and its centre sits 8.9 to 9.3 mm from the mirror image of the right one. [All 41 poses for both sides and versions](frames.json).

Three stand-ins replace the paper's fitted shapes. The hip centre is V5's estimate and serves for both the socket and the femoral head. The body's long axis, laid in the fitted pelvic plane, replaces a cylinder through the sacral vertebrae. The knee centre and condylar axis come from the shape of the distal 9 mm of the femur. The side of the femur the shin folds toward fixes the sign of that axis.

## First look at measured stance angles

These numbers are measured, by [Iijima et al. 2021](https://doi.org/10.1242/jeb.242990). The summary is this study's. [measured.py](../../tools/gator/measured.py) checks the downloaded table against Figshare's checksum and averages its 63 hindlimb trials by size class. Each trial has 21 points from touchdown to toe-off. Zero is the limb pointing straight sideways.

| Femur, mean of trials | Small, 22 trials, 3 animals | Medium, 21 trials, 3 animals | Large, 20 trials, 1 animal |
| --- | ---: | ---: | ---: |
| Retraction at touchdown | −58.5° | −57.0° | −62.7° |
| Retraction, range of the mean curve | −58.5° to 34.3° | −57.0° to 32.3° | −62.7° to 31.4° |
| Retraction, excursion within a trial | 96.8° | 90.9° | 95.7° |
| Abduction at touchdown | −17.7° | −26.6° | −26.8° |
| Abduction at mid-stance | −45.1° | −58.0° | −58.5° |
| Long-axis rotation, range of the mean curve | −44.6° to −22.0° | −45.4° to −3.5° | −42.6° to −11.5° |

Read with the paper's axes, negative retraction is the femur reaching forward and negative abduction is the femur below horizontal. On that reading three things follow for the model.

- The measured femur sweeps through about 91° to 97° in stance. V5's invented swing is 44°. The sensitivity table below says a larger swing enlarges the muscle effect.
- The measured femur is 18° to 27° below horizontal at touchdown and 45° to 59° below at mid-stance. The model's is 10° to 17° above. The sensitivity table says a lower femur shrinks the muscle effect.
- The two corrections pull in opposite directions, so V5's 36% cannot be adjusted by rule of thumb.

The positive directions are inferred from the paper's stated axes and from agreement with Reilly et al.'s mid-stance height. The paper does not state them outright. The angles come from skin markers and a trunk frame built from midline markers, so they are not bone angles and include no movement of the femoral head in its socket. Fifteen late-stance retraction values are missing in the table. No angle from this table has been applied to the model.

## Sensitivity of the right hip to the invented numbers

No row here is a measurement. Each changes one of V5's assumed values and reruns V5's own deformation on the right side, the only CT limb. It compares frame 1, femur forward, with frame 41, femur back. [All rows and parameters](sensitivity.json).

| One change from V5 | Brevis shortens, mm | Brevis section grows | Longus shortens, mm | Longus section grows |
| --- | ---: | ---: | ---: | ---: |
| V5 values | 9.8 | 36.4% | 13.8 | 25.3% |
| Half the swing, ±11° | 5.6 | 19.8% | 8.7 | 13.8% |
| Half again as much swing, ±33° | 13.7 | 53.6% | 18.5 | 36.8% |
| No fore and aft glide | 8.3 | 29.6% | 12.2 | 21.4% |
| Twice the glide, ±2 mm | 11.3 | 44.0% | 15.3 | 29.4% |
| Hip centre 2 mm toward the midline | 10.9 | 42.0% | 15.0 | 28.3% |
| Hip centre 2 mm away from the midline | 8.7 | 31.2% | 12.6 | 22.4% |
| Hip centre 2 mm toward the head or tail | 10.3 or 9.2 | 36.2% or 36.6% | 14.3 or 13.3 | 25.3% or 25.4% |
| Femur twists 10° with the swing, either way | 9.5 to 10.1 | 34.7% to 38.3% | 13.5 to 14.1 | 24.7% to 26.0% |
| No drop toward the midline, or twice the drop | 10.0 or 9.5 | 37.0% or 35.7% | 13.7 or 13.8 | 24.3% or 25.2% |
| Swing about the pelvis's own axes | 9.7 | 36.1% | 13.6 | 25.0% |
| Hip centre 2 mm higher or lower | 9.8 | 35.9% or 36.8% | 13.7 or 13.8 | 25.1% or 25.6% |
| Femur 20° lower throughout | 9.2 | 33.6% | 13.4 | 24.1% |
| Femur 40° lower throughout | 7.8 | 27.9% | 11.9 | 20.2% |
| Femur 60° lower throughout | 5.8 | 20.0% | 9.5 | 14.4% |
| Femur 69° lower, at walking height | no result | no result | no result | no result |

Three inputs dominate. The size of the swing moves the headline 36% between 20% and 54%. A millimetre of glide is worth about 7 points. Two millimetres of sideways error in the hip centre is worth about 5. The 8° roll matters for where the copied limb sits and hardly at all for the right side's numbers. The first two are exactly what a measured trajectory would supply. The third needs the joint centre located with its cartilage, which the CT surface does not show.

The last four rows lower the femur toward the height measured in walking and change nothing else. The effect shrinks steadily, to about half of V5's by 60°. At 69° V5's deformation stops with an error because the long muscle's centre line would pass within 1.22 mm of bone. The model cannot yet hold a walking pose, and V5's 36% belongs to the resting sprawl only.

## Evidence and assumptions

A research agent read the sources below on the web on 24 December 2026. One file was then downloaded with the user's permission: Iijima et al. 2021's joint-angle table, MD5 `892d12fe3a817a72dbe74d699c6f01a7` as Figshare publishes it. It is kept in the ignored `build/sources/iijima-2021-figshare-16669747/` and is not part of the repository. Items that could not be opened are listed as unverified.

| Source | What it offers | Reuse | Status |
| --- | --- | --- | --- |
| Gatesy et al. 2022, [J Anat 241: 101–118](https://doi.org/10.1111/joa.13635) | The hip convention used above | CC BY 4.0 | Read in full |
| Iijima et al. 2021, [J Exp Biol 224: jeb242990](https://doi.org/10.1242/jeb.242990), data on [Figshare](https://doi.org/10.6084/m9.figshare.16669747) | Three hip angles through stance for alligators of 0.23 to 5.64 kg walking over ground. Skin markers, two cameras at 100 Hz, 21 points per stance. `Tables A3-12_limb joint angles.xlsx`, 195,032 bytes | CC BY 4.0 per the DataCite record | Paper read. This table downloaded and summarised above. The other three tables not opened |
| Iijima et al. 2025, [Sci Adv 11: eadx3811](https://doi.org/10.1126/sciadv.adx3811), data on [Figshare](https://doi.org/10.6084/m9.figshare.28485011) | An OpenSim 4.4 alligator hindlimb and inverse kinematics in a Gatesy-style convention. `osim_analysis.zip`, 42,861,305 bytes | CC BY 4.0 per the DataCite record | Paper read. Archive not opened, contents unverified |
| Reilly et al. 2005, [J Exp Biol 208: 993–1009](https://doi.org/10.1242/jeb.01473) | Femur height and retraction in small alligators on a treadmill | Quoted values only | Methods and captions read |
| Wiseman et al. 2021, [J Anat 239: 424–444](https://doi.org/10.1111/joa.13431) | Hip angle ranges for a Nile crocodile in five postures, Table 5 | CC BY 4.0 | Read. Sign conventions not stated |
| Tsai et al. 2020, [J Anat 236: 288–304](https://doi.org/10.1111/joa.13101), and Manafzadeh et al. 2021, [PNAS 118: e2023513118](https://doi.org/10.1073/pnas.2023513118) | Bone-level X-ray hip motion in living alligators. Only X-ray video, calibration and CT are deposited, on XMAPortal | PNAS text CC BY-NC-ND 4.0. Data terms unknown | XMAPortal did not respond. Tsai read as abstract only |

- The two Iijima datasets measure the limb from the skin and cover stance only. Their zero pose has the limb pointing sideways, so a constant offset must be worked out before comparing with the convention above. They give no movement of the femoral head in its socket.
- Tsai et al. report that the femoral head travels beyond the front of the bony socket. That supports some glide. No magnitude was verified, so V5's 1 mm remains a guess.
- [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) 0.9.86 builds anatomical frames from landmarks and fitted shapes and imports `.sto`, `.mot` and `.csv` trajectories. It has no joint-angle read-out and states no licence. [XROMM_BlenderTools](https://github.com/pfalkingham/XROMM_BlenderTools) has a `jcsRel.py` with the same rotation order under GPL-3.0-or-later. V6 copies neither. It uses [SciPy](https://scipy.org/)'s rotation decomposition in [frames.py](../../tools/gator/frames.py).
- Unverified: the full texts of Tsai et al. 2020 and Manafzadeh & Gatesy 2021, the supplements to both Iijima papers, anything on XMAPortal or MorphoSource, and the positive directions in Iijima's tables, which are inferred above.


- *Alligator mississippiensis*, same source and scale as [V1](../alligator/README.md). Life stage unverified. The femur is 75 mm long. The CT skeleton anchors the study. The four muscle surfaces and their [14 attachments](anchors.json) are unchanged hypotheses from V3 and V4.
- The left limb is still a copy of the right. V6 changes which plane it is copied across. It assumes the animal's two hips were posed alike, which the scan cannot confirm because the dataset supplies only the right limb. The left muscles keep their V4 shapes and are dragged to the new insertion by V5's deformation. Their origins stay where V3 snapped them to the real left bones.
- The right hip centre is still V5's estimate at (−44, −29, −2) mm, close to the centroid of the proximal 9 mm of the femur at (−44.5, −28.4, −2.2). A crocodylian femoral head is not a sphere. A least-squares sphere on the proximal femur lands within 0.5 mm of that estimate but misses the surface by 1.7 mm RMS on a 5.2 mm radius, so it supports the location only loosely.
- The unmirrored display assumes the published file is true to life. Its own labels agree with that: with the head at +Z and the back at +Y in the file, the bones named right sit at −X, as a right-handed frame requires. Bones alone cannot prove it.
- The swing is V5's and remains an illustration with a fixed pelvis and no lower leg, foot contact, neighbouring thigh muscles, cartilage or skin.

## Edit and verify

In Blender each version hangs from one empty named **anatomical frame**. Mesh data stays in the study's millimetre coordinates, so earlier scripts and measurements still apply. The empty stands the pelvis upright and undoes the mirror. Select **Hip controls V6** and enter Pose Mode for **Femur.R** and **Femur.L**. Muscle and link surfaces are absolute shape keys baked for this loop. Change the motion in [swing.py](../../tools/gator/swing.py) and regenerate with [build_v6.py](../../tools/alligator_v6/build_v6.py).

[scene.py](../../tools/gator/scene.py) reopened the saved scene with scripts disabled and evaluated all 81 frames for both versions before applying the display frame. It then asserted that V5's rows equal [V5's own audit](../alligator-v5/motion.json), applied the display frame, reopened the file again and rechecked five frames against the caches. [Frame audit](motion.json).

| Peak across the loop | V5 | V6 |
| --- | ---: | ---: |
| Femur–torso triangle pairs including the pelvis | 0 | 0 |
| Muscle belly–bone or belly–belly pairs | 0 | 0 |
| Connector–bone pairs away from bone-end faces | 0 | 0 |
| Absolute volume drift from each V4 resting belly | 0.000075% | 0.000078% |
| Right-side difference from V5, mm | reference | 0 |

All 14 links stayed connected within 0.000031 mm. Eleven links touch at the bone-end faces in both versions. Blender vertices matched the reference samples within 0.000123 mm before the display frame and 0.000042 mm after. Counts depend on mesh density and cover this loop only. A clean audit does not validate the anatomy.

## Rebuild and handoff

V6 reads the V4 and V5 build folders, so [rebuild through V5 first](../alligator-v5/README.md#rebuild-and-handoff) from the tag `alligator-v5` and keep them. V6's own scripts are a few files in [tools/alligator_v6](../../tools/alligator_v6) on top of the shared package [tools/gator](../../tools/gator). The scripts as first published are at the tag [`alligator-v6`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v6). Use a Python 3.12 environment with [the pinned requirements](../../tools/gator/requirements.txt), Blender 5.2.3, macOS Arial Bold, FFmpeg with libx264, and Node with three 0.187.0, rolldown 1.2.19 and Playwright. Run from the repository root. The paths below assume the environment and Node modules live in `build/env`.

```sh
mkdir -p build/alligator-v6
cd build/alligator-v6
tool=../../tools/alligator_v6
shared=../../tools/gator
py=../env/.venv/bin/python
"$py" "$tool/build_v6.py"
"$py" "$tool/sensitivity_v6.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$shared/scene.py" -- "$tool/scene.json"
blender -b --factory-startup --disable-autoexec alligator-v6.blend --python-exit-code 1 -P "$shared/film.py" -- "$tool/scene.json"
node="$PWD/../env/node_modules"
THREE_DIR="$node/three" ROLLDOWN="$node/rolldown/bin/cli.mjs" "$py" "$shared/pack.py" "$tool"
NODE_PATH="$node" node "$shared/web/check.cjs" "$tool/expect.cjs" "file://$PWD/alligator.html"
python3 -I "$shared/serve.py" "$(ipconfig getifaddr en0)"
```

The server prints a private Wi-Fi URL on port 5265 and exits after four hours. `--port` chooses another port.

The packer now stores a surface once when V5 and V6 share it, so the offline file is 17.9 MB. V6's first packer wrote every surface in full, 20.4 MB. Add `--repeat` to the pack command for that layout. [The sizes](../alligator-v7/viewer-size.json).

The summary of the measured angles needs only the standard library. From the repository root run `python3 -I tools/alligator_v6/measured_v6.py "path/to/Tables A3-12_limb joint angles.xlsx"`.

## Checks run

The table names the scripts as first published, at the tag `alligator-v6`. On 24 December 2026 the build moved to the shared tools in [tools/gator](../../tools/gator). A full rebuild from them, with the scripts of V1 to V5 removed, reproduced every JSON file in this folder, both videos, both stills and all 41 mesh caches exactly. The viewer passed the same checks with the same readouts. In 3 of 9 renders made on a busy machine during this move, Blender drew the bones black for a run of frames, reported no error and still wrote both videos. A repeat render of the same scene file was clean and matched the committed videos byte for byte. The cause is not known. [film.py](../../tools/gator/film.py) now reads each frame it writes at 190 to 260 points that lie on bone and stops at the first frame where most of them are black ([issue 22](https://github.com/serroba/palaeo-reconstructions/issues/22)). If it stops, render again.

Base `75fb0bf`, equal to `origin/main` on 24 December 2026. macOS, Blender 5.2.3 LTS, Python 3.12.12 for the study and 3.15.2 for the catalogue, Ruff 0.17.8, REUSE 6.3.0, Node 22.15.0, Chrome 159.0.8154.113.

| Check | Result |
| --- | --- |
| V5's `hip.py` rerun in a fresh folder | Deformation, attachments, hip transforms, manifest and 40 caches byte-identical to the V5 build and review |
| `motion.py` | Passed. Right side differs from V5 by exactly 0 mm |
| `sensitivity.py` | Passed. Its V5 row equals V5's review. One synthetic row has no result, as reported above |
| `studio.py`, 81 frames, both versions | Passed, including V5's rows equal to V5's own audit |
| `movie.py` | Two videos of 102 frames, 960 × 1024 and 1920 × 512, both decode fully |
| `check.cjs` on the offline viewer file | Passed at 320 × 568, 390 × 844, 568 × 320, 844 × 390 and 1280 × 760 |
| `measured.py` on the downloaded table | Checksum matches Figshare. 63 hindlimb trials read for each of three femur angles |
| `ruff check tools tests` | Passed |
| `make test` | 18 tests ran: 12 passed and the 6 frame tests skipped for want of NumPy |
| `tests.test_frames` in the study environment | 6 tests passed |
| `reuse lint` | 243 of 243 files compliant |
| `make blender-check seed study` | Passed |

Not done: no physical phone, only browser emulation. The Wi-Fi server was not started. Hosted CI had not run when this review was written. No specialist has reviewed the anatomy. HistEclipse is untouched.


**Attribution.** Adapted from Macaulay et al. (2023), [Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [paper](https://doi.org/10.1038/s41467-023-37317-y), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include alignment, simplification, mirroring across a fitted plane, fitted motion, wrapping, deformation, section measurements and rendering. Measured femur angles summarised from Iijima, Munteanu, Elsey & Blob (2021), [Figshare](https://doi.org/10.6084/m9.figshare.16669747), [paper](https://doi.org/10.1242/jeb.242990), CC BY 4.0. Changes are averaging by size class and the ranges derived from those averages. Three.js retains its MIT notice.
