# American alligator V7 · Walking height at the hip

24 December 2026 · Claude · `claude/alligator-v7-walking-pose` · [V6 control](../alligator-v6/README.md) at `bbf62aa` · Local study, specialist review pending

[Side-by-side video](side-by-side.mp4) · [Portrait video](front.mp4) · [Interactive viewer](../../build/alligator-v7/alligator.html) · [Blender study](../../build/alligator-v7/alligator-v7.blend) · [State and how to resume](../handoffs/alligator-v7.md) · [Open questions](https://github.com/serroba/palaeo-reconstructions/issues)

> **Correction, 31 December 2026.** V7 reads the paper's three hip angles as turns made one after another. [Bones V35](../bones/v35/README.md) held them against the same authors' full recordings of 50 of the same steps, and they fit as tilts of the bone's axes instead. How far V7's thigh hangs below level stands. Which way it points is up to 13° off, and how it is turned about its own length is off by much more late in the step. The figures below for muscle lengths, for the pull on the insertions and for the gap to the pelvis were taken in those poses. V7 is kept as it was. [Bones V38](../bones/v38/README.md) plays a recorded stride on the same bones: V7's thigh is turned up to 96° wrong late in the step, and the short muscle, 19% to 42% longer than in the scan here, goes from 29% longer to 13% shorter there.

**Look at the thigh bone.** In V6 it stays level with the hip and points out to the side, so from the animal's right you see it end on. In V7 it hangs 59° below level at the middle of the stroke, as a walking alligator carries it. The V7 hip follows three angles recorded from walking alligators. The tail bend, scale, camera and lighting are the same in both rows.

![V6 above V7 at the middle of the stroke, seen from the animal's right](comparison.png)

## What is measured and what is not

| Part of V7 | Status |
| --- | --- |
| The three hip angles from foot-down to foot-off, frames 1 to 41 on the right hip | Measured. Mean of 20 strides by one alligator, the Large class of Iijima et al. 2021, from skin markers |
| The same stroke on the left hip, frames 41 to 81 | The right limb's measurement, mirrored. The left limb was not recorded |
| The other half of each limb's loop | Not measured. It replays the stroke backward. The swing through the air was not recorded |
| Bones | CT surfaces from Macaulay et al. 2023. The left femur is a mirrored copy of the right |
| Joint centres and axes | Fitted to the bone surfaces by this project. No cartilage is in the scan |
| Muscle shapes, their attachment points, the links to bone | Estimates by this project. Nothing about them is measured |
| Tail bend | V4's illustrative bend, unchanged |
| Forces, muscle activation | None |

## What V7 answers

Each row is one of the [issues](https://github.com/serroba/palaeo-reconstructions/issues) opened after V6.

| Question | Result |
| --- | --- |
| [#6](https://github.com/serroba/palaeo-reconstructions/issues/6) Can the model hold a walking hip pose? | Yes. V5's deformation stopped once the femur was lowered 69°. V7's holds every pose of the measured stroke on both sides, with no surface passing through another and volume kept within 0.0001 % |
| [#7](https://github.com/serroba/palaeo-reconstructions/issues/7) Can the measured stance angles be played on the hip? | Yes, under a stated reading of the paper's axes. The reading is tested against the foot's path and against two other papers |
| [#8](https://github.com/serroba/palaeo-reconstructions/issues/8) Replace the stand-in hip landmarks with fitted shapes | Done. Spheres on both sockets and the femoral head, cylinders on the sacrum and the knee. The left socket lands 0.33 mm from the mirror image of the right one |
| [#10](https://github.com/serroba/palaeo-reconstructions/issues/10) Left-side copies still carried the file-midline error | The left muscles near the hip are now the right ones mirrored in the pelvis's plane. Five left origins moved 2.6 to 5.0 mm |
| [#11](https://github.com/serroba/palaeo-reconstructions/issues/11) Ship unchanged surfaces once | Done in the packer. The V5 and V6 file drops from 20.4 MB to 17.9 MB and passes V6's own check |
| [#9](https://github.com/serroba/palaeo-reconstructions/issues/9) Which further hip data to obtain | Not decided here. It is the maintainer's choice and needs permission for each download |

## Inspect the change

Open the viewer on a phone. **Right side** is the default and stands on the animal's right. Portrait stacks V6 over V7. Rotate the phone for adjacent panels. Scrub from frame 1, where the right foot lands, to 41, where it lifts. Frames 41 to 81 play the same stroke on the left hip while the right returns. **Head-on** shows how far under the body the knee comes. **Underside** shows the muscles. **Section** shows a magnified outline of the left muscle near the hip. The dashed outline in V7 is V6 at the same frame. **Video** plays the right-side comparison.

| Right hip through the loop | V6 | V7 |
| --- | ---: | ---: |
| Femur below horizontal, degrees | −14 to −13 | 27 at foot-down, 59 at mid-stroke, 45 at foot-off |
| Fore and aft sweep of the femur, degrees | 44 | 94 in the paper's retraction angle |
| Femur to pelvis, nearest, mm, right | 2.02 to 2.89 | 0.78 to 2.63 |
| Femur to pelvis, nearest, mm, left | 2.14 to 3.17 | 0.36 to 2.89 |

A negative value means the femur points above horizontal. Both columns use the fitted head and knee centres and the pelvis's fitted axes.

## How the paper's angles become a pose

[Iijima et al. 2021](https://doi.org/10.1242/jeb.242990) recorded alligators of 0.23 to 5.64 kg walking over ground and give each hip angle at 21 points of stance. The paper's Methods define the zero pose as the limb straight out to the side, with x along the femur, y pointing backward and z pointing down in the plane of the hip, knee and ankle markers. Rotations are taken in the order z, y, x with right-hand signs.

The paper does not state which direction of each angle is positive, whether the angles are taken against the trunk or the ground, or whether the order is about moving axes. [stance.py](../../tools/gator/stance.py) reads it as follows.

| Angle | Reading | Follows from |
| --- | --- | --- |
| Retraction | Positive swings the knee toward the tail | Right-hand turn about an axis pointing down |
| Abduction | Negative lowers the knee | Right-hand turn about an axis pointing backward |
| Long-axis rotation | Zero folds the shin straight down. Negative swings it backward | Right-hand turn about the femur |
| Knee | Zero is a straight leg | The zero pose is "fully extended" |
| Order | About moving axes | The usual meaning of a joint coordinate system. An assumption |
| Reference | The pelvis | An assumption. The paper does not say |

Three things support the reading. None proves it.

1. **The foot's path.** A stance foot rests on the ground while the hip passes over it. Seen from the hip, the ankle should travel backward along a level, straight line. [signs_v7.py](../../tools/alligator_v7/signs_v7.py) places the ankle from the mean femur and knee angles under all eight possible readings and scores each by its departure from a straight, steady path per unit of backward travel. The reading used scores best in all three size classes: 0.09, 0.11 and 0.17 against 0.18, 0.65 and 1.05 for the next best. The ankle sits 1.2 to 1.6 femur lengths below the hip and 86 % to 98 % of its travel is backward. The shin's length is assumed at 0.8, 0.9 and 1.0 femur lengths. The ranking is the same for all three. [signs.json](signs.json) has every reading.
2. **An independent posture.** [Reilly et al. 2005](https://doi.org/10.1242/jeb.01473) report the femur 51° to 60° below horizontal at mid-stance in a high walk. The Large and Medium means here give 59° and 58°. The Small mean gives 45°. Reilly's animals weighed 247 to 333 g, at the small end of Iijima's range, so the agreement is with the larger animals and not with those nearest in size.
3. **An independent convention.** In the [Gatesy et al. 2022](https://doi.org/10.1111/joa.13635) hip convention the played stroke has 24° to 44° of abduction. [Wiseman et al. 2021](https://doi.org/10.1111/joa.13431) report 27° to 38° for a Nile crocodile in a high walk and 72° to 99° in a sprawl.

The paper's femur axis joins skin markers. V7's joins the fitted head and knee centres. The plane of hip, knee and ankle is taken as the plane the knee folds in, square to the fitted knee axis. The measured angles carry no sliding of the head in the socket, so the head's centre stays on the socket's centre.

**Size class.** The scanned animal's mass is not recorded in this repository. V7 plays the Large class. Large and Medium agree closely at mid-stance and both differ from Small. The femur clears the pelvis in all three: nearest approach 1.09 mm (Small), 0.88 mm (Medium) and 0.36 mm (Large). Change `SIZE` in [build_v7.py](../../tools/alligator_v7/build_v7.py) to play another.

The scan pose itself, in the paper's angles, is 7° retracted, 19° above horizontal and 92° rotated, so the shin points along the tail. The stroke starts 63° protracted and 27° below.

## Fitted joint centres and axes

[landmarks.py](../../tools/gator/landmarks.py) fits the shapes that the Gatesy convention asks for, with [trimesh](https://trimesh.org/)'s sphere fit and a robust cylinder fit in [SciPy](https://scipy.org/). [shapes.py](../../tools/gator/shapes.py) holds the fitters and has no alligator in it.

| Shape | Fit | Surface points | RMS miss, mm | Moves by, when the selection rule changes |
| --- | --- | ---: | ---: | --- |
| Right socket | Sphere, radius 9.91 mm | 94 | 0.56 | 1.13 mm |
| Left socket | Sphere, radius 9.97 mm | 98 | 0.52 | |
| Femoral head | Sphere, radius 4.59 mm | 289 | 1.68 | 1.25 mm |
| Sacrum, two vertebrae | Cylinder, radius 5.29 mm | 1022 | 1.73 | 2.8° in axis. 20° if one vertebra is used alone |
| Knee | Cylinder, radius 2.99 mm | 325 | 1.33 | 2.05 mm in centre, 4.8° in axis |

The femoral head is a poor sphere, as V6 found. Its RMS miss is a third of its radius. The socket fits three times better and sets the hip centre. The fitted left socket is an independent check on V6: it lies 0.33 mm from the mirror image of the right socket, 0.78 mm from V6's left hip centre and 9.34 mm from V5's.

Against V6's stand-ins the socket centre moved 0.54 mm, the knee axis turned 5.0° and the sacral axis pitched 8.5°. Reported in the fitted frames, V5's invented swing changes by less than 1° in abduction, 6° to 10° in extension and 3° to 7° in rotation. [landmarks.json](landmarks.json) has both sets.

[MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) 0.9.86 has the same fitters inside Blender. Its repository states no licence, so V7 does not copy or depend on it.

## Carrying the muscles

V5 moved each belly's sections by the displacement of the muscle's insertion. The femur also turns. At a walking height the belly's end arrived inside the bone it attaches to, and V5 stopped. [carry.py](../../tools/gator/carry.py) changes three things and keeps V5's outline trimming and volume step.

- The belly's end rides rigidly with the femur. The sections between it and the tail follow in proportion, over V5's lengths.
- A section squeezed to less than half its outline on one side is pushed sideways before trimming. The largest push was 4.7 mm.
- The same 1.22 mm margin from sampled bone and from the neighbouring muscle applies.

**The insertions moved.** V3 placed both insertions on the side of the femur that faces away from the muscles. Through the measured stroke the bone's surface there points 119° to 173° away from the pull toward the tail, so each link had to pass round the shaft. V7 puts each insertion on the femur's surface nearest the belly's end.

| Right insertion | Share of femur length | Round the shaft from the knee's folding side toward the midline | Surface against the pull, through the stroke | Link length, mm |
| --- | ---: | ---: | ---: | ---: |
| Longus, V6 | 0.26 | 139° | 119° to 167° | 11.4 |
| Longus, V7 | 0.24 | 47° | 87° to 127° | 7.5 |
| Brevis, V6 | 0.22 | 130° | 119° to 173° | 9.5 |
| Brevis, V7 | 0.19 | 22° | 67° to 103° | 4.4 |

Each moved about 7 mm. [Klinkhamer et al. 2017](https://doi.org/10.1371/journal.pone.0175079) describe both muscles inserting on the proximo-ventral femur at the fourth trochanter in *Crocodylus porosus*. That passage was read through an automated summary of the page and not checked against the paper's figures, and it is another species. The trochanter is not distinct on this mesh. Treat the new points as a geometric choice that awaits an anatomist.

| Through the measured stroke | Right brevis | Right longus | Left brevis | Left longus |
| --- | ---: | ---: | ---: | ---: |
| Length against the scan pose, % | +19 to +42 | +2 to +6 | +14 to +35 | +2 to +6 |
| Tracked section near the hip against the scan pose, % | −27 to −15 | −33 to −19 | −29 to −18 | −33 to −19 |
| Volume drift, % | 0.00007 | 0.00007 | 0.00008 | 0.00008 |

The lengths are measured along each belly's centre line. They are an outcome of the rules above and not a prediction of fibre strain. The short muscle's 42 % at foot-down is large because its whole belly lies within the stretch that follows the femur.

## The left side

Every left part is a copy, and V6 corrected only the femur.

- **Muscles near the hip.** Ahead of X = −20 mm each left section is now the right one mirrored in the pelvis's plane. Behind that it fades into V4's own left solution, which was fitted to the real left tail bones. The left belly's end is carried by the left femur exactly as the right one is.
- **Origins.** Each right origin is mirrored in a plane fitted to the bone it sits on: the pelvis's plane for the ilium, and a plane fitted to 50 mm of tail around each tail origin. The mirrored point then settles on a vertex of the real left bone. Of the vertices within 0.75 mm of the nearest, it takes the one whose surface faces most nearly as the right origin's does in the mirror. Each moved link is laid afresh by V4's own path planner so that it clears bone.

| Left origin | Bone | Local plane's tilt from the file's Y | Mirrored point to bone, mm | Moved from V6, mm |
| --- | --- | ---: | ---: | ---: |
| 06 Longus | Haemal arch A | 2.9° | 1.15 | 2.83 |
| 07 Longus | Haemal arch B | 1.9° | 0.90 | 3.24 |
| 08 Longus | Haemal arch C | 4.5° | 0.63 | 4.48 |
| 13 Brevis | Posterior ilium | 8.1° | 0.84 | 2.62 |
| 14 Brevis | Proximal tail | 9.8° | 0.52 | 4.99 |

Each tail plane fits its bone to about 0.8 mm RMS. The haemal arches are about a millimetre thick, so the plane cannot say which face of an arch a mirrored point belongs on. The facing rule decides that. V1 to V6 are unchanged.

## Viewer file size

[pack.py](../../tools/gator/pack.py) writes a surface once when its samples and faces equal an earlier one's, and the viewer draws it in both rows.

| Offline file | Every surface in full | Shared surfaces once | Surfaces stored once |
| --- | ---: | ---: | ---: |
| V5 and V6, repacked | 20,432,065 bytes | 17,948,863 bytes | 12 of 40 |
| V6 and V7 | | 20,094,575 bytes | 3 of 40 |

The repacked V5 and V6 file opens from `file://` and passes V6's unchanged [assertions](../../tools/alligator_v6/expect.cjs) at all five sizes, with the same readouts. The saving is 12 %. Most of the file is the femur and the left side, which differ between versions. V6 and V7 share only three tail links. [viewer-size.json](viewer-size.json) has the numbers.

## Checks

The table names the scripts as first published, at the tag `alligator-v7`. On 24 December 2026 the build moved to the shared tools in [tools/gator](../../tools/gator). A full rebuild from them, with the scripts of V1 to V5 removed, reproduced every JSON file in this folder, both videos, both stills, all 41 mesh caches and the offline viewer file exactly. In 3 of 9 renders made on a busy machine during this move, Blender drew the bones black for a run of frames, reported no error and still wrote both videos. A repeat render of the same scene file was clean and matched the committed videos byte for byte. The cause is not known. [film.py](../../tools/gator/film.py) now reads each frame it writes at 190 to 260 points that lie on bone and stops at the first frame where most of them are black ([issue 22](https://github.com/serroba/palaeo-reconstructions/issues/22)). If it stops, render again.

Base `bbf62aa`. macOS, Blender 5.2.3 LTS, Python 3.12.12 for the study and 3.15.2 for the catalogue, Ruff 0.17.8, REUSE 6.3.0, Node 22.15.0, Chrome 159.0.8154.113.

| Check | Result |
| --- | --- |
| V6 control | `studio.py` rebuilt V6's row from V6's assets. Its 81 audit rows equal [V6's own](../alligator-v6/motion.json) |
| Muscle against bone, 81 frames | 0 crossing face pairs in V6 and V7 |
| Muscle against muscle | 0 in both |
| Femur against pelvis | 0 in both |
| Links against bone away from their bone ends | 0 in both. Ten V7 links touch at their bone-end faces |
| Links joined to muscle and bone | Within 0.00004 mm |
| Volume | Peak drift 0.000078 % in V7 |
| Blender against the reference samples | Within 0.00014 mm before the display frame and after it |
| Sign reading | `signs.py` asserts that the reading used scores best in all three size classes |
| Videos | 960 × 1024 and 1920 × 512, 102 frames |
| Viewer in Chrome, phone emulation | `check.cjs` passed at 320 × 568, 390 × 844, 568 × 320, 844 × 390 and 1280 × 760 |
| `ruff check tools tests` | Passed |
| `make test` | 29 tests passed. 17 skipped because the catalogue Python has no NumPy |
| `tests.test_frames`, `test_shapes`, `test_stance` in the study environment | 17 tests passed |
| `reuse lint` | 274 of 274 files compliant |
| `make blender-check seed study` | Exit 0 |

Counts depend on mesh density and cover this loop only. A clean audit does not validate the anatomy. No physical phone was used. Hosted CI had not run when this review was written.

## Limits

- One animal's mean stroke is played on another animal's bones. Skin markers slide over the bone. The paper warns that its long-axis rotation is affected by knee movement it did not measure.
- The sign reading is supported, not confirmed. The authors' own definition would settle it.
- The femur comes within 0.36 mm of the left pelvis and 0.78 mm of the right. The scan has no cartilage, and the measured angles include no sliding of the head.
- The return half of each limb's loop is the stroke played backward. A real swing lifts and folds the limb.
- The left limb repeats the right one half a loop later. The two halves of the loop are not a stride: stance in these alligators lasts longer than swing.
- The tail bend is illustrative and is not timed to the stroke.
- The insertions are a geometric choice. The short muscle's lengthening depends on it and on the blending lengths inherited from V5.
- The knee, shin and foot are not modelled. The foot test uses an assumed shin length.
- Only the Large class was built and audited. Medium and Small were checked for femur clearance alone.

## Sources and rights

| Source | Used for | Terms | Verified here |
| --- | --- | --- | --- |
| Macaulay et al. 2023, [Liverpool DataCat 2164](https://datacat.liverpool.ac.uk/2164/) | Bone surfaces | CC BY 4.0 | As in V1 to V6 |
| Iijima, Munteanu, Elsey & Blob 2021, [J Exp Biol 224: jeb242990](https://doi.org/10.1242/jeb.242990), data on [Figshare](https://doi.org/10.6084/m9.figshare.16669747) | Hip and knee angles through stance. `Tables A3-12_limb joint angles.xlsx`, 195,032 bytes, MD5 `892d12fe3a817a72dbe74d699c6f01a7` | CC BY 4.0 per the DataCite record | Methods and results read. Table read by [measured.py](../../tools/gator/measured.py). The supplement, the appendix and Sullivan 2007, which the paper follows for its axes, were not read. The file is not in this repository. [stance.json](stance.json) holds the three classes' mean curves |
| Gatesy et al. 2022, [J Anat 241: 101](https://doi.org/10.1111/joa.13635) | Hip convention | Paper | As in V6 |
| Reilly et al. 2005, [J Exp Biol 208: 993](https://doi.org/10.1242/jeb.01473) | Femur height at mid-stance | Paper | As in V6 |
| Wiseman et al. 2021, [J Anat 239: 424](https://doi.org/10.1111/joa.13431) | Abduction ranges | Paper | As in V6 |
| Klinkhamer et al. 2017, [PLoS ONE 12: e0175079](https://doi.org/10.1371/journal.pone.0175079) | Where the two muscles insert | CC BY 4.0 | Read through an automated summary. Figures not checked. *Crocodylus porosus* |
| Iijima, Blob & Hutchinson 2025, [Sci Adv 11: eadx3811](https://doi.org/10.1126/sciadv.adx3811) | Background only | Paper | Methods read. Its model archive was not downloaded |

## Rebuild

V7 reads the V4 and V6 build folders, so [rebuild through V6 first](../alligator-v6/README.md#rebuild-and-handoff) and keep them. V7's own scripts are a few files in [tools/alligator_v7](../../tools/alligator_v7) on top of the shared package [tools/gator](../../tools/gator). The scripts as first published are at the tag [`alligator-v7`](https://github.com/serroba/palaeo-reconstructions/tree/alligator-v7). The environment is V6's. The angle table needs the maintainer's permission to download again and goes in an ignored folder of its own. Run from the repository root.

```sh
mkdir -p build/alligator-v7
cd build/alligator-v7
tool=../../tools/alligator_v7
shared=../../tools/gator
py=../env/.venv/bin/python
table="../sources/iijima-2021-figshare-16669747/Tables A3-12_limb joint angles.xlsx"
"$py" -I "$tool/signs_v7.py" "$table" signs.json
"$py" "$tool/landmarks_v7.py"
"$py" "$tool/build_v7.py" "$table"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$shared/scene.py" -- "$tool/scene.json"
blender -b --factory-startup --disable-autoexec alligator-v7.blend --python-exit-code 1 -P "$shared/film.py" -- "$tool/scene.json"
node="$PWD/../env/node_modules"
THREE_DIR="$node/three" ROLLDOWN="$node/rolldown/bin/cli.mjs" "$py" "$shared/pack.py" "$tool"
NODE_PATH="$node" node "$shared/web/check.cjs" "$tool/expect.cjs" "file://$PWD/alligator.html"
python3 -I "$shared/serve.py" "$(ipconfig getifaddr en0)"
```

`build_v7.py` takes about ten minutes. The same pack command with V6's folder, run from `build/alligator-v6`, packs V5 and V6 with shared surfaces stored once. Add `--repeat` to write every surface in full and `--out` to write somewhere else.
