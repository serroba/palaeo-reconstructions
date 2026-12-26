# Export V1 · Face V6 as a web candidate

24 December 2026 · Adult T. rex · Blender 5.2.3 · Candidate 0.2.0, local only · [Baseline reference 0.1.0](../../manifest.json) · [Face V6](../face-v6/README.md) · [Evidence](../../evidence.json) · [Second export: the refitted adult](../refit-export-v1/README.md)

**Question** — Can face study V6 leave Blender as one file the HistEclipse viewer could load in place of the reference, and how do its lips look in the two clips the site plays? The export works. The file is 6,947,996 bytes, loads in Three.js 0.187 with the stock loader, and reopens in Blender within 0.0000006 units of the study at every thirtieth of a second of idle and walk. The lips do not hold up in those clips. In idle they seal the mouth and read as a closed mouth, with a pointed flap at the corner. In walk they part into a straight slot above a flat lower lip. The study's head also shades differently from the original over the whole head and neck, and the web renderer shows that as bright lines along the neck folds. This is a local candidate. Nothing was published and nothing was copied into HistEclipse.

Drawn by Three.js 0.187 in headless Chromium, with the cameras, lights, turn and scale read from the site's viewer. The whole-animal and head-detail rows use the site's own starting cameras. The near rows keep the head camera and move it in from 3.25 to 1.7, inside the range a reader can zoom.

| Moment | Reference 0.1.0 | Candidate 0.2.0 |
| --- | --- | --- |
| Idle 0 s · whole animal · jaw 3.3° | ![Reference](frames/browser-01_Idle-widest-site-whole-reference.webp) | ![Candidate](frames/browser-01_Idle-widest-site-whole-candidate.webp) |
| Idle 0 s · head detail · jaw 3.3° | ![Reference](frames/browser-01_Idle-widest-site-head-reference.webp) | ![Candidate](frames/browser-01_Idle-widest-site-head-candidate.webp) |
| Idle 3.37 s · near · jaw 1.8° | ![Reference](frames/browser-01_Idle-closest-site-head-near-reference.webp) | ![Candidate](frames/browser-01_Idle-closest-site-head-near-candidate.webp) |
| Walk 0 s · whole animal | ![Reference](frames/browser-02_Walk-start-site-whole-reference.webp) | ![Candidate](frames/browser-02_Walk-start-site-whole-candidate.webp) |
| Walk 2.23 s · near · jaw 3.9° | ![Reference](frames/browser-02_Walk-closest-site-head-near-reference.webp) | ![Candidate](frames/browser-02_Walk-closest-site-head-near-candidate.webp) |
| Walk 0.73 s · near · jaw 5.7° | ![Reference](frames/browser-02_Walk-widest-site-head-near-reference.webp) | ![Candidate](frames/browser-02_Walk-widest-site-head-near-candidate.webp) |

Rendered in Blender from each GLB after reopening it, Cycles at 32 samples, with one camera and two suns placed like the site's. These views follow the jaw joint and sit closer than the site starts.

| Moment | Reference 0.1.0 | Candidate 0.2.0 |
| --- | --- | --- |
| Idle 3.37 s · front · jaw 1.8° | ![Reference](frames/blender-01_Idle-closest-mouth-front-reference.webp) | ![Candidate](frames/blender-01_Idle-closest-mouth-front-candidate.webp) |
| Walk 0.73 s · front · jaw 5.7° | ![Reference](frames/blender-02_Walk-widest-mouth-front-reference.webp) | ![Candidate](frames/blender-02_Walk-widest-mouth-front-candidate.webp) |
| Walk 0.73 s · side · jaw 5.7° | ![Reference](frames/blender-02_Walk-widest-mouth-side-reference.webp) | ![Candidate](frames/blender-02_Walk-widest-mouth-side-candidate.webp) |
| Idle 0 s · plain grey surface, no textures | ![Reference](frames/blender-01_Idle-widest-plain-reference.webp) | ![Candidate](frames/blender-01_Idle-widest-plain-candidate.webp) |
| Attack 1.4 s · side · jaw 58.8° · not a site clip | ![Reference](frames/blender-04_Attack-widest-mouth-side-reference.webp) | ![Candidate](frames/blender-04_Attack-widest-mouth-side-candidate.webp) |

Each row holds the clip, the moment, the camera, the lights and the frame size constant. The jaw angle is the opening of the jaw joint from the study's closed pose.

## Identity

| Record | Value |
| --- | --- |
| Animal, life stage and specimen scope | *Tyrannosaurus rex*, adult. A generic comparison for two Hell Creek juveniles. Neither fossil is modelled |
| Question and intended visible change | Carry face V6 to a GLB without changing anything else. The only intended visible change is the lips |
| Baseline version and source commit | Reference 0.1.0, 6,047,200 bytes, SHA-256 `21afbc9d740fe74a40e9e886b638371b2347d433e11814d1dbeede7462292d21`. The source is the V6 study exactly as `tools/face_studio.py` builds it |
| Candidate branch, commit and Blender version | Built on `dd65f25` from branch `claude/first-release-path`. The exporter is first committed together with this review. Blender 5.2.3 LTS, glTF add-on 5.2.41. Candidate 0.2.0 |
| Evidence claim IDs, source locations and limits | `closed-mouth` in [evidence.json](../../evidence.json), copied unchanged into the bundle. No new evidence. The seal at small angles, the retraction, the colour and the thickness remain artistic choices |
| Attribution, rights and modification notice | `asset.copyright` is the reference's credit to AnimalAnimator.com under CC BY 4.0, character for character. `asset.extras` keeps its source and licence, and adds that the lips are this project's modification and not the original artist's work. The bundle's `CREDITS.txt` says the same |
| Reviewer, expertise, date and status | Pending. No specialist has looked at this candidate |

## Size

The proposed ceiling is 10,000,000 bytes. The candidate uses 69.5% of it.

| Bytes | Reference 0.1.0 | Candidate 0.2.0 | Change |
| --- | ---: | ---: | ---: |
| Whole file | 6,047,200 | 6,947,996 | +900,796 (+14.9%) |
| Textures, 12 WebP images | 3,023,640 | 2,995,868 | −27,772 |
| Geometry and skin weights | 2,395,000 | 2,840,936 | +445,936 |
| Lip shapes, two morph targets | 0 | 467,942 | +467,942 |
| Animation | 404,332 | 408,900 | +4,568 |
| Triangles | 38,356 | 44,628 | +6,272 |

The exporter first wrote 7,294,840 bytes. It adds a white vertex colour to every surface of a mesh when one surface uses a colour. Removing those from the body and the head brought the file to 6,947,996 bytes and changed nothing a viewer draws.

## What survived

- **Place, direction and size** — The same three scene roots as the reference. The head joint sits at (−0.0172, 0.3343, 0.3235) in both files, with Y up and the animal facing +Z. Over idle and walk the animal reaches 0.0031 units further forward and 0.0045 further to one side than the reference, at the mouth. It is about one unit long.
- **Rig** — 84 joints with the reference's names and parents.
- **Clips** — `01_Idle` 8 s, `02_Walk` 3 s, `03_Run` 1.2 s and `04_Attack` 4 s, with 241, 91, 37 and 121 keys. Joint motion equals the reference's within 0.0002° of rotation, 0.0000002 units of position and 0.000003 of scale. Key times are identical.
- **Lip shape** — The study drives two shape keys from the jaw joint. The file carries them as two morph targets, with their weights keyed inside each of the four clips. Against the study's live drivers the weights differ by 0 at all 332 moments of idle and walk. The 6,644 reopened mouth vertices stay within 0.00000057 units of the study in idle, largest at 3.23 s, and 0.00000055 in walk. The rest of the face stays within 0.00000054, the tongue within 0.00000062 and the eyes within 0.00000041. No vertex went unmatched.
- **Everything outside the mouth** — All 26,338 face vertices outside the mouth sit on a reference vertex at rest and follow it within 0.00000054 units through both clips.
- **Mouth tone** — A vertex colour on the lip surface alone, multiplied with the head's colour texture. The lips use the head's three textures and add none.
- **Textures and materials** — Twelve embedded WebP images at the reference's pixel sizes, encoded again from the master at quality 88. The five materials the reference has keep its settings. The lips add a sixth.
- **Shading as the study holds it** — The stored normals equal the study's on all 100,676 face corners, within 0.005°.
- **File class** — One GLB with no outside files. `EXT_texture_webp` is the only extension, as in the reference. No mesh or texture compression.
- **Catalogue checks** — `tools/catalogue.py` passes unchanged for the reference. The candidate passes the same `check_model` with one expectation replaced, the triangle count, taken from the study.

## Lost, approximated or left out

- **Drivers became keys.** The jaw no longer drives the lips at run time. Each clip holds the driver's value at its 30 keys a second, and a player blends linearly between them. During the site's 0.35 s change between idle and walk the lips follow the blend of the two clips' weights, not the jaw angle of the blended pose. Two drawings in Three.js, halfway through the change in each direction, look like the poses on either side. The rest of the change was not sampled.
- **One file, one mouth.** `03 | Original skin` is not in the candidate. The exposed-teeth original remains reference 0.1.0, which is untouched.
- **Head shading changed, and the change is the study's.** Where a head vertex kept its place and texture coordinate, its normal differs from the reference's by 16.7° on average, 69.8° at the 99th percentile and 130.3° at most, over 13,730 vertices. The body differs by 0.001° on average. The cause is one step of the study: it merges duplicate head vertices, and the stored normals then decode to other directions. Merging those vertices on the untouched original skin, and changing nothing else, turns 66% of the head's corner normals by more than 1°, by 12° on average and by the same 130.3° at most. The body does not change. The plain grey pair shows the result as blotches over the head and neck. The export carries it and does not correct it. **Fixed afterwards in [face V7](../face-v7/README.md)**, which this review did not test.
- **Left in Blender.** The manual jaw control and its constraint, the five custom controls, the `05 | Opening study` loop used to judge V4 to V6, the camera, lights, markers and notes, the `Mouth | …` vertex groups and the `Mouth row` face labels. glTF has no place for them, or they are studio equipment. `export.json` in the bundle lists each one.
- **Frame rate.** The master holds 30 fps clips in a 24 fps scene. The export sets 30 fps first, so every key lands on a whole frame. The largest rounding was 0.000015 of a frame.
- **Cornea.** The study alters the cornea material for its own renders. The export puts the master's cornea back, so the eyes match the reference.
- **Poster.** Rendered in Blender at the site's head camera on flat grey, 512 × 219 like the reference's. The reference poster has a dark teal background.

## Anatomy and motion

- **Idle** — The jaw stays between 1.8° and 3.3°. The reference holds the mouth a little open with every tooth showing. The candidate's lips meet for the whole clip, so at the site's whole-animal and head distances it reads as a closed mouth. The lower jaw looks deeper. Closer in, the seam is nearly straight, the lower lip is a band of smaller, stretched scales that does not match the chin below it, and at the corner a pointed flap stands in front of an open pink wedge.
- **Walk** — The jaw cycles between 3.9° and 5.7°. Near 3.9° it looks as it does in idle. Near 5.7° the lips part into a narrow straight slot. Upper tooth tips show in the slot and at the front. The lower lip reads as a flat-topped slab with a straight edge and a sharp front corner. From the front three-quarter view it looks artificial.
- **Whole animal** — The body is unchanged. At that size the lips read as a closed mouth and the defects above are not visible.
- **Head and neck** — In the Three.js stills the candidate shows thin bright lines along the neck folds, at the mouth corner and under the eye. The reference shows them faintly or not at all. They follow from the changed normals, not from the textures.
- **Interpretation** — Nothing here adds support for the lip's outline, thickness or motion. They remain this project's artistic choices on an artistic model.
- **Motion checked** — Vertex positions and lip weights at all 241 moments of idle and 91 of walk. The upper and lower lip do not cross each other at any of them. Stills were looked at for the moments in the tables and for the two mid-change drawings. Nobody watched the clips as moving pictures.
- **Outside the site's clips** — The jaw reaches 9.3° to 12.3° in run and −3.2° to 58.8° in attack. The study shaped the lips for 0° to 24°. One attack pair is shown and was not judged.
- **Review** — A specialist can judge the seal at rest, the lip line and the corner from the stills above. Specialist review is pending.

## What the viewer needs

Read from the HistEclipse worktree at `6cc57d8e` with its uncommitted viewer, without running or changing it. [Finding that worktree](../../../../docs/histeclipse.md#find-the-right-version).

| The viewer | The candidate |
| --- | --- |
| Finds `01_Idle` and `02_Walk` by name and fails with "Missing movement" otherwise. Idle plays first. Walk has a button and a 0.35 s cross-fade | Both present with the reference's lengths. `03_Run` and `04_Attack` are in the file and have no button, as before |
| Plays whatever tracks a clip holds through one `AnimationMixer` | Three.js finds three lip tracks in each clip, one for each surface of the skin. At every key of idle and walk it holds exactly the stored weights |
| Loads with the stock `GLTFLoader` of Three.js 0.187 and no Draco, KTX2 or Meshopt decoder. Embedded images go through `TextureLoader` | Plain accessors, sparse accessors for the lip shapes, embedded WebP. Loaded and drawn here with that loader and that image route |
| Turns the model a quarter turn, scales it by 6 and aims fixed cameras at the head and the body | Same origin, direction and size, so both cameras frame it like the reference |
| Shows a fixed label, "Adult reconstruction · 6 MB" | Would be wrong. The candidate is 6.9 MB |
| Shows a fixed credit, "AnimalAnimator.com · CC BY 4.0 · Adapted for the web" | Does not say that the lips are a later modification by this project |
| Fetches `models/dinosaurs/tyrannosaurus.glb` and `.webp` and describes them in a README beside them | A trial means replacing those files in the parent. Not done |

Nothing in the file is beyond what the viewer can load. It cannot show the opening loop, the manual jaw or a switch between the original and the lips, because the file does not hold them.

## Web handoff

| Record | Value |
| --- | --- |
| Reconstruction bundle version and SHA-256 inventory | Candidate 0.2.0 in `build/tyrannosaurus-rex/candidate-0.2.0/`, ignored by Git. `bundle.json` lists a digest and a size for the GLB, the poster, `CREDITS.txt`, `evidence.json`, `export.json` and `check.json`. This build's GLB is `02b2ea951c0c6ff7990eef9e342c1db55cec54898a7e8b7084f9ce65e62975ce` |
| HistEclipse commit, local differences and find ID | Worktree at `6cc57d8e` with the viewer uncommitted. Find `tyrannosaurus-hell-creek-juveniles`. Its model is still reference 0.1.0 by digest. Read only |
| Entry URL, selected layer, starting time and camera | `?ma=69.1&scale=all&layers=dinosaurs&cam=52,-79,2.4`, in a scratch copy of the viewer as built on 23 December 2026, served locally with its content security policy. The parent's own checkout was not run. See the [trial](../../../../docs/histeclipse.md#deliver-or-roll-back-a-candidate) |
| Model, poster, size label, credits and caveat checked | Model and poster checked here only. The size label and the credit were read in the parent's source and would both need changing. Pending in the parent |
| Previous version and rollback procedure | Reference 0.1.0 is unchanged here and in the parent. The candidate was never copied, so there is nothing to roll back |

The Three.js page used for the stills is a desk check. It is not the site, not phone emulation and not a phone.

| Device and browser | Orientation | Load and memory observations | Controls and return journey | Result |
| --- | --- | --- | --- | --- |
| Desktop browser pane, then the same pane as a 375 × 812 touch phone, in the scratch copy | Landscape, then portrait | No model request before the tap and one after it, 6,947,996 bytes. No console errors. Load time and memory not measured | Pause, Walk and Stand, Head detail and Whole animal all respond. Back to globe returns to the same address | Loads and plays. The label still reads 6 MB and the credit does not name the change |
| Physical phone | | | | Pending |

## Reproduce

From the repository root. Give `just` the path to Blender 5.2.

```sh
just BLENDER=/Applications/Blender.app/Contents/MacOS/Blender candidate        # about 10 s
just BLENDER=/Applications/Blender.app/Contents/MacOS/Blender candidate-check  # about 90 s
python3 -m unittest tests.test_candidate -v
NODE_PATH=build/env/node_modules node tools/review/candidate_view.mjs          # optional, about 6 s
```

`candidate` builds the study under `build/tyrannosaurus-rex/candidate-0.2.0/work/`, exports it and writes `tyrannosaurus.glb` and `work/export.json`. `candidate-check` opens the study and the GLB in a fresh Blender, compares them with each other and with the reference, renders 46 stills and the poster, and writes the bundle only if every comparison passes. The last command needs Three.js, Playwright with its Chromium and `cwebp` already on the machine. It writes 40 stills and `browser/browser.json`. Set `CHROMIUM_PATH` if Playwright asks for a browser build that is not installed.

## Tests and caveats

- **Not run in HistEclipse.** Load time, memory, the controls, the return journey and the cross-fade between idle and walk are untested. Phone emulation and a physical phone are pending. Morph targets cost a phone more than a plain skin, and that cost was not measured.
- **Two renderers, neither the site.** The Three.js page copies the viewer's settings by hand and uses a plain grey background. The Blender stills use Cycles with lights placed like the site's.
- **The first browser run stalled.** It stopped after 22 stills with no processor use and was ended by hand. Three later runs each finished in about 6 seconds. The cause was not found. The script now gives up after 120 seconds on any one drawing and says which.
- **The file is not identical from one export to the next.** Two exports from the same code differed in six bytes: two tangent vectors on the head changed in the fourth decimal. The digest above belongs to this build only. The poster and `check.json` also change with each check, because the renders carry noise.
- **Lip contact was tested narrowly.** The check counts crossings between the upper and the lower lip in idle and walk and found none. The contact tests of face V6 against the teeth, gums and head were not repeated for these clips.
- **Three comparisons were done once by hand** and are not part of the commands above. Decoded, the candidate's textures differ from the reference's by 1 to 2 levels of 255 on average and 23 at most. The material settings were compared field by field. The vertex merge was tried alone on the study's copy of the original skin, whose normals match the reference within 0.42°. The earlier studies V4 and V5 were not checked for the same change in head shading.
- **Run and attack** go beyond the range the lips were shaped for and were not inspected.
- **No anatomical claim is made.** Specialist review is pending.

## Decision

- **Outcome** — Pending. Reference 0.1.0 remains the handoff model.
- **Reason and remaining limits** — The export route is measured and repeatable, and the file fits the viewer and the size ceiling. The V6 face is not ready to show: the lips look wrong in walk, the corner is unfinished in idle, and the head's shading is visibly altered. Nothing has been tried on a phone or in the site.
- **Next action and owner** — Kept in the project's issues, not in this record.

Adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Lip geometry, corrective shapes and mouth tone added by Palaeo Reconstructions. Lighting and framing set for this review. [Credits](../../../../CREDITS.md).
