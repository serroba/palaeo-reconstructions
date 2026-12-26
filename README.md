# Palaeo Reconstructions

Palaeo Reconstructions is the companion project to [HistEclipse](https://github.com/serroba/histeclipse), the interactive [Earth and deep-time explorer](https://histeclipse.limits.world/). We build editable prehistoric animals and document the evidence behind their appearance. The HistEclipse prototype places them beside the fossil record on the globe.

Our first animal is an adult *Tyrannosaurus rex* for comparison with the Hell Creek finds. The first revision asks how much of the teeth a scaly lip would cover at rest. The existing animal remains available as a visual reference.

| I want to… | Start here |
| --- | --- |
| Look around on my laptop, new to Blender | [Run `just explore` and pick from the menu](#look-around-first) |
| Pick up the whole-body study | [State, limits and how to resume](docs/handoffs/alligator-v7.md) |
| Start a fresh session or assign another agent | [Start here](AGENTS.md) · [Parallel work and example prompt](docs/parallel-work.md) |
| See how well bones predict a body's volume | [Test on living birds and reptiles, each held out of the fit](docs/body-volume/README.md) |
| See a Tyrannosaurus body estimated from published bone hulls | [Estimate, its range and the licensed adult beside it](docs/body-volume/tyrannosaurus/README.md) |
| Reshape a Tyrannosaurus body round its bones in Blender | [Solids round the bone hulls, with their volume shown as they change](docs/body-volume/tyrannosaurus/envelope-v1/README.md) |
| See the licensed adult with a published skeleton's lengths | [Original and refitted copy at the same pose, with the bones inside](species/tyrannosaurus-rex/reviews/refit-v1/README.md) |
| See that copy narrowed towards its bones with its feet replanted | [Three animals at the same camera, and what the bones would not allow](species/tyrannosaurus-rex/reviews/refit-v2/README.md) |
| See its skin brought towards its bones until it holds the estimated volume | [Shrinkwrap kept as shape keys, and where the shape is not yet right](species/tyrannosaurus-rex/reviews/refit-v3/README.md) |
| See its neck, tail and hips each fitted to its own published volume | [Where the volume lies along the body, and what the hips still lack](species/tyrannosaurus-rex/reviews/refit-v4/README.md) |
| See its thighs seated on its hips | [The skin beside a thigh goes with the thigh, and what that choice costs](species/tyrannosaurus-rex/reviews/refit-v5/README.md) |
| See whether that refit holds in motion | [Every frame of four clips: where the skin passes through itself, and how little that is](species/tyrannosaurus-rex/reviews/refit-motion-v1/README.md) |
| See the folds beside its limbs parted | [No part of the body passes through another at rest: each fold is moved with the space round it](species/tyrannosaurus-rex/reviews/refit-v6/README.md) |
| See its weights shared across the folds its poses make | [Two sheets of a fold held alike cross in 860 pairs over 389 frames where they crossed in 3,601, and a knee against the flank is left](species/tyrannosaurus-rex/reviews/refit-v7/README.md) |
| See its knees turned out beside its body | [In the attack a leg meets the body in 19 pairs a frame where it met it in 44 and the artist's in 24, with a knee turned outward by 16° at most and its foot where it was](species/tyrannosaurus-rex/reviews/refit-v8/README.md) |
| See its belly brought down over its bones | [The belly lay 17 cm above where three living animals put a skin under a trunk's bones. Brought down, it covers the lowest bone by 4.5 cm with the back and the width unchanged, the skin holds 2% more than the body estimated from the bones, and in the attack a leg meets it more](species/tyrannosaurus-rex/reviews/refit-v9/README.md) |
| See its knees found again for the deeper belly | [Knees turned for the shallower belly do not serve the deeper one. Found again by the same search, the right knee turns 22° at most where 16° served and the left is not turned at all. In the attack a leg meets the body in 17 pairs a frame where it met it in 21 and the artist's in 24, and in the run the gain is mixed](species/tyrannosaurus-rex/reviews/refit-v10/README.md) |
| See it written as a file for the web | [One glTF file the size of the reference draws the refitted animal to 0.08 mm at every key, strays up to 22 mm between keys in the run, and loads in a copy of the site's viewer](species/tyrannosaurus-rex/reviews/refit-export-v1/README.md) |
| See its newest shape written the same way, and whether a second run writes the same file | [The tenth refit's animal is drawn to 0.08 mm at every key. On all of a machine's threads Blender's exporter wrote another file in 20 of 25 runs, a tangent's last decimal apart. On one thread 26 runs wrote one file, and the export now runs on one](species/tyrannosaurus-rex/reviews/refit-export-v2/README.md) |
| See how few keys that file needs | [Keyed where its motion needs a key, the file keeps 17,943 keys where thirty a second are 26,231. It is 68 kB smaller and never more than 0.25 mm from the study, where thirty keys a second stray by 20.7 mm](species/tyrannosaurus-rex/reviews/export-keys-v1/README.md) |
| See the newest animal written with such keys | [The twelfth refit's animal, wider flanks and all, is one file 20 kB smaller than the reference and never more than 0.25 mm from its study. With thirty keys a second the same animal strays by 20.7 mm in the run and 12.2 mm in the attack](species/tyrannosaurus-rex/reviews/refit-export-v3/README.md) |
| See why a file and its study never crossed alike | [Blender's search has two triangles on one corner as a pair, or not, by the order their corners are listed in, and has 58% of them. Counted by the length each pair shares, with a floor of a tenth of a millimetre, the file has the study's pairs in 387 of 389 frames](species/tyrannosaurus-rex/reviews/crossing-depth-v1/README.md) |
| See whether the knee searches' gains hold when every pair is counted | [They hold, to the pair: two triangles on one corner are never a leg meeting the body, so the count that steered the three searches is the same by Blender's search and by the length each pair shares, in every frame of nine skins. Every pair counted, each skin crosses itself a fifth more than its refit said](species/tyrannosaurus-rex/reviews/crossing-recount-v1/README.md) |
| See what a knee turned out beside the body asks of each joint | [All of it is asked of the hip and the ankle and nothing of the knee: at most 22.6° of rotation of the thigh about its own length and 15.4° more abduction, to 40.5° out from the body where the artist's animal never passes 29.8°, and an ankle 18.4° off a hinge. No figure for a Tyrannosaurus was found](species/tyrannosaurus-rex/reviews/knee-turn-v1/README.md) |
| See its flanks brought out over the bones of its chest | [Over the fore half of the trunk the skin stood 2% to 12% beyond the hull of the bones to each side, where three living animals' stand 18%. Brought out to that, the hull stands 2.9 cm outside the skin at most where it stood 6.0 cm, and the back and belly are where they were. Skin beside an arm or a thigh stays with it, or the chest goes out through the arm. In the attack the right thigh meets the wider flank more](species/tyrannosaurus-rex/reviews/refit-v11/README.md) |
| See its knees turned a third time, for those flanks | [The search that found the knees twice is run again on the wider body. The right knee turns 24° at most where 22° served, which is as far as the search lets it, and in the attack a leg then meets the body no more than the artist's own animal's does in any frame. The run gains nothing, and the wider body still crosses itself more than the narrower one did with its own knees](species/tyrannosaurus-rex/reviews/refit-v12/README.md) |
| See those knees turned with its thighs held to the artist's reach | [The same search with one limit: no thigh farther out from the body than the artist's own animal ever holds one, 29.8°. It keeps 96% of what turning the knee freely took away, a limb meeting the body in 1,938 pairs over the frames where 1,824 were left, and the run pays for it with 139 for 66. The right thigh then stands 29.8° out at most where it stood 40.5°. The limit is the artist's keying and not anatomy](species/tyrannosaurus-rex/reviews/refit-v13/README.md) |
| See what those held knees ask of each joint, and what a knee that took its share would leave | [Holding the thigh's reach takes little from the rest: the hip is still asked for 19.4° of rotation in the run and 20.4° in the attack, and the ankle is 19.4° and 22.9° from having turned as a hinge. A knee that rotated the shank by up to 19° would bring the run's ankle within 5.9° of a hinge in every frame. In the attack no rotation at the knee brings it nearer than 14.9°. Nothing was built with a knee rotated, and no figure for a Tyrannosaurus was found](species/tyrannosaurus-rex/reviews/knee-turn-v2/README.md) |
| See where flesh sits round bones, by direction | [A scanned alligator's trunk follows its bones evenly at 1.1 times their hull. The refitted adult's is 1.0 times as tall and 1.2 to 1.4 times as wide, and its tail is narrower against its bones than the alligator's](docs/body-volume/direction-v1/README.md) |
| See whether other living animals say the same | [A caiman's trunk and a chicken's agree with the alligator's to within a tenth: the skin reaches 1.02 to 1.09 times as far below the hull's middle as the hull does. The refitted adult's reaches 0.91, the one figure outside what all three show. Two crocodilian tails agree with each other](docs/body-volume/direction-v2/README.md) |
| Predict a trunk's skin from its bones, and know the error | [Three numbers learned from two living animals place a third's trunk skin to within about 7% of its reach. By that rule the refitted adult's back is where it should be, and the lowest bone of its trunk stands 11 cm outside its belly](docs/body-volume/direction-v3/README.md) |
| Compare a whole-body reconstruction with CT | [American alligator · MuSkeMo study, measurements and phone viewer](docs/alligator/README.md) |
| Compare V1, V2 and the CT body | [Alligator pelvis, thighs and tail · muscle estimates and matched views](docs/alligator-v2/README.md) |
| Compare V2, articulated V3 and the CT body | [Alligator tail motion, muscle attachments and phone viewer](docs/alligator-v3/README.md) |
| Watch V3 and V4 together | [Alligator muscle wrapping, deformation and phone comparison](docs/alligator-v4/README.md) |
| Compare V4 and V5 in motion | [Alligator hip motion, muscle sections and phone viewer](docs/alligator-v5/README.md) |
| Compare V5 and V6 | [Alligator hip in a published convention, with the left side seated in the midline](docs/alligator-v6/README.md) |
| Compare V6 and V7 | [Alligator hip at walking height with measured stance angles](docs/alligator-v7/README.md) |
| Understand the project and priorities | [Roadmap](ROADMAP.md) · [Open issues and dependencies](ISSUES.md) |
| Open the animal and examine the jaw | [T. rex guide](species/tyrannosaurus-rex/README.md) · [First iteration](docs/first-iteration.md) |
| See what a skull would be compared against | [Jaw hinge, landmarks and tooth rows on the adult head](species/tyrannosaurus-rex/reviews/rex-08/README.md) |
| See what survives the trip to the web format | [First export of the lips, with what was lost and how they look in idle and walk](species/tyrannosaurus-rex/reviews/export-v1/README.md) |
| Change a model or add a species | [Contributor workflow](CONTRIBUTING.md) · [Credits and provenance](CREDITS.md) |
| Find the parent code or try the phone journey | [HistEclipse integration](docs/histeclipse.md) |
| Review a candidate and record a decision | [Review template](docs/review-template.md) |
| Ask a specialist to check a study | [Request for review](docs/review-request.md) |

![Head of the reference adult Tyrannosaurus rex](species/tyrannosaurus-rex/reference/tyrannosaurus.webp)

Reference by [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted for the web and rendered as a head detail. [Asset provenance and changes](CREDITS.md). Project code is under the [MIT licence](LICENSE). Our writing, evidence records and model changes are under [CC BY 4.0](LICENSE-CC-BY-4.0). [What each licence covers](CREDITS.md#licences).

## Current experiment · Scaly lips

[24 December morning review · Phone comparison and Blender fold map](docs/2026-12-24-morning.md)

**[Compare the original, V4, V5 and V6 in motion](species/tyrannosaurus-rex/reviews/face-motion/index.html)** · [Phone setup](species/tyrannosaurus-rex/reviews/face-motion/README.md) · [Original and V6 movie](species/tyrannosaurus-rex/reviews/face-motion/comparison.mp4)

**[V7 · The artist's shading kept on the head](species/tyrannosaurus-rex/reviews/face-v7/README.md)** · same lips as V6

**[V6 · Lower jaw comparison and full-loop checks](species/tyrannosaurus-rex/reviews/face-v6/README.md)**

**[V5 · Compare the original, v4 and reshaped snout](species/tyrannosaurus-rex/reviews/face-v5/README.md)**

**[V4 · Original and integrated face in motion](species/tyrannosaurus-rex/reviews/face-v4/comparison.mp4)** · [Blender controls, matched stills and current issues](species/tyrannosaurus-rex/reviews/face-v4/README.md)

Run `just face-studio` to open up the mouth geometry for editing. The generated file at `build/tyrannosaurus-rex/face-studio.blend` has both interpretations on the same rig. Select **01 | Face controls** and toggle **Original** in Object Properties → Custom Properties.

**[Compare the original and three lip studies](species/tyrannosaurus-rex/reviews/lips-v3/index.html?frame=92)** · [V3 notes and phone setup](species/tyrannosaurus-rex/reviews/lips-v3/README.md)

Run `just lips-v3` to rebuild the editable chin and snout study. Select Open jaw in the viewer to compare each version at the same point in the motion.

**[Watch v1 and v2 in motion](species/tyrannosaurus-rex/reviews/lips-v2/index.html)** · [Motion notes and phone setup](species/tyrannosaurus-rex/reviews/lips-v2/README.md)

Run `just lips-v2` to create `build/tyrannosaurus-rex/lips-v2.blend` with jaw-driven corrective shapes and an eight-second opening study.

[Compare the current model and v1](species/tyrannosaurus-rex/reviews/lips-v1/index.html) · [Findings and matched renders](species/tyrannosaurus-rex/reviews/lips-v1/README.md)

Open the comparison in a browser. It works from disk with the accompanying frames. To inspect the editable geometry, run `just lips` and open `build/tyrannosaurus-rex/lips-v1.blend`. The master and the HistEclipse model remain unchanged.

## Look around first

Run `just explore` from the repository root, or `python3 tools/explore.py` without [just](https://just.systems/). A numbered menu lists the comparison pages, movies and Blender studies. Type a number to open one. The pages, movies and pictures need only Python 3.10+ and a browser.

For a Blender entry the script finds Blender, including a Mac install in Applications that is absent from PATH. It builds a missing study in a few seconds, opens it and prints the keys for looking around and playing the animation. Without Blender it explains how to install it. The adult opens as a copy under `build/`, so saving by accident leaves the master unchanged. Open one entry directly with `just explore face`. `python3 tools/explore.py --help` lists the names and options.

## Run locally

Open [the Blender master](species/tyrannosaurus-rex/source/adult.blend) and press Space to play the idle. The file includes the original textures, a deformation rig and baked animations. The lip studies are separate. The anatomical skeleton and individual muscles are planned.

The [first iteration](docs/first-iteration.md) is in the mouth study phase. The next step is to review the moving comparison on a physical phone and refine the cheek attachment. Use a branch for each revision and treat files in `build/` as disposable.

From the repository root, use Python 3.10+ and [just](https://just.systems/man/en/packages.html), for example `brew install just`. Run `just` alone to list every command. `make <command>` forwards to just, so earlier notes still work. Blender tasks were tested with Blender 5.2.3, the version pinned in `.blender-version` and used by [the CI workflow](.github/workflows/ci.yml). No Python packages, network access or HistEclipse checkout are required.

| Command | Result |
| --- | --- |
| `just explore` | Open pages, movies and Blender studies from a menu |
| `just test` | Verify every species reference, then exercise the evidence and bundle checks |
| `just blender-check` | Open the T. rex master in background Blender and check the rig, clips and packed images |
| `just study` | Write `build/tyrannosaurus-rex/study.blend` for jaw inspection |
| `just seed` | Recreate a starting file from the upstream GLB at `build/tyrannosaurus-rex/seed.blend` |
| `just package` | Assemble a review copy of each existing web reference with credits, evidence and checksums |
| `just candidate` | Export the face study as a web candidate under `build/`, then `just candidate-check` to reopen and compare it |
| `just rex-landmarks` | Measure the adult head's jaw hinge, landmarks and tooth rows |
| `just body-volume` | Test body volumes predicted from bone hulls on held-out animals. Needs NumPy and the two files named in the [study](docs/body-volume/README.md#reproduce) |
| `just body-fossil` | Estimate a fossil's body from published bone hulls and compare it with the licensed adult. Needs NumPy, SciPy, trimesh and the two files named in the [study](docs/body-volume/tyrannosaurus/README.md#reproduce) |
| `just body-study` | Build the editable Blender body study from the same two files. Needs NumPy, SciPy, trimesh and Blender. See the [study](docs/body-volume/tyrannosaurus/envelope-v1/README.md#reproduce) |
| `just rex-refit` | Refit a copy of the licensed adult to one published skeleton's lengths and draw both with the bones inside. Needs NumPy, SciPy, Blender and the archive named in the [study](species/tyrannosaurus-rex/reviews/refit-v1/README.md#reproduce) |
| `just refit-check` | Refit the adult again from the saved lengths and compare every number. Needs only Blender |
| `just rex-body` | Narrow the refitted copy towards its bones, replant its feet in every clip and draw it beside the other two. Needs Blender and the hulls `just rex-refit` writes under `build/`. See the [study](species/tyrannosaurus-rex/reviews/refit-v2/README.md#reproduce) |
| `just rex-body-check` | Build the narrowed copy again from the saved numbers and compare them. Needs only Blender |
| `just rex-wrap` | Bring the narrowed copy's skin towards its bones with Blender's Shrinkwrap, kept as shape keys, until it holds the estimated volumes. Needs Blender and the study `just rex-body` builds with its hulls. See the [study](species/tyrannosaurus-rex/reviews/refit-v3/README.md#reproduce) |
| `just rex-wrap-check` | Wrap a made-up ball round a made-up box and check each step that study leaves to Blender. Needs only Blender |
| `just rex-parts` | Fit the wrapped copy's neck, tail and hips one by one, each to its own published volume, and draw it beside the wrapped copy. Needs Blender and the study `just rex-wrap` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v4/README.md#reproduce) |
| `just rex-parts-check` | Join and cut made-up solids and check each step that study leaves to Blender. Needs only Blender |
| `just rex-seat` | Seat that copy's thighs on its hips: the skin beside a thigh goes with the thigh's shape key, and the moves near the hips are evened. Draws it beside the copy before. Needs Blender and the study `just rex-parts` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v5/README.md#reproduce) |
| `just rex-seat-check` | Check that study's arithmetic against Blender's own Smooth and Vertex Weight Proximity modifiers on made-up solids. Needs only Blender |
| `just rex-motion` | Play the artist's adult and three refits of it through every frame of four clips and measure what was fitted at rest: where each skin passes through itself, how much space it holds twice, whether its bones stay inside. Changes no animal and writes no study. Needs Blender and the study `just rex-seat` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-motion-v1/README.md#reproduce) |
| `just rex-motion-check` | Check that study's crossing test on made-up solids, and its space held twice against Blender's own Boolean modifier. Needs only Blender |
| `just rex-motion-chart` | Draw that study's chart again from its saved numbers. Needs only Python |
| `just rex-folds` | Part that copy's skin where narrowing it passed it through itself: near each such fold the skin takes the mean move of the skin round it, over the shortest reach that parts the fold, and every shape key is fitted again. Measures it in every frame of four clips and draws it beside the copy before. Needs Blender and the study `just rex-seat` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v6/README.md#reproduce) |
| `just rex-folds-check` | Push one made-up solid into another, part them, and check that study's arithmetic against Blender's own search, areas, cuts and Boolean modifier. Needs only Blender |
| `just rex-weights` | Share that copy's bone weights across the folds its poses make: every frame of four clips is played, the crossings between a limb and skin of the body that lies beside it at rest are found, and near them each point takes the mean of the weights of the skin round it and keeps four bones. No shape key and no clip is changed. Measures it in every frame and draws it beside the copy before. Needs Blender and the study `just rex-folds` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v7/README.md#reproduce) |
| `just rex-weights-check` | Swing a made-up limb into a made-up body, share their weights, and check that study's arithmetic against Blender's own rig, Boolean modifier, weight tools and rays. Needs only Blender |
| `just rex-knees` | Turn that copy's knees out beside its body where a clip draws a knee up into the flank: in each frame a knee is turned about the line from its hip to its ankle by the least angle that leaves its leg crossing the body no more than the artist's own animal's does, and its foot stays where it was. Only the clips are changed. Measures it in every frame and draws it beside the copy before. Needs Blender and the study `just rex-weights` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v8/README.md#reproduce) |
| `just rex-knees-check` | Turn a made-up leg's knee out and check that study's arithmetic against Blender's own rig, keys and tree of triangles. Needs only Blender |
| `just rex-belly` | Bring that copy's belly down over the bones of its trunk: the trunk is cut into twenty slabs, and in each the heights below the middle of the hull's outline are multiplied by the number that takes the skin's lowest point to where the rule from three scanned animals puts it. The back and the width are not moved. Measures it at rest and in every frame of four clips beside the copy before. Needs Blender and the study `just rex-knees` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v9/README.md#reproduce) |
| `just rex-belly-check` | Bring a made-up belly down over made-up bones and check that study's arithmetic against Blender's own knife and shape keys. Needs only Blender |
| `just rex-knees-again` | Find that copy's knees again for its deeper belly: the search `just rex-knees` runs is given the ninth refit's animal and the clips in which no knee is turned, with every setting as it was. Only the clips are changed. Measures it in every frame beside the artist's animal, the ninth refit's and the same skin with no knee turned. Needs Blender and the study `just rex-belly` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v10/README.md#reproduce) |
| `just rex-knees-again-check` | Check that the knee search's second job names everything a run will ask it for and would write over nothing of the first's, then check the search's arithmetic as `just rex-knees-check` does. Needs only Blender |
| `just rex-flank` | Bring that animal's flanks out over the bones of its trunk: each side of each slab of the fore trunk whose skin falls short of the rule `just body-direction-rule` chose is widened to it, tapered by direction, with skin beside a limb left with the limb. Kept as one more shape key on a copy. Measures it at rest and in every frame beside the tenth refit's animal and the artist's, and tries seven other settings. `--film` draws the two side by side. Needs Blender and the study `just rex-knees-again` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v11/README.md#reproduce) |
| `just rex-flank-check` | Check that arithmetic on a made-up trunk with made-up bones and a limb beneath: Blender's own knife and shape keys against the tool's sums, the fitted flank against the rule, and that skin beside a limb stays. Needs only Blender |
| `just rex-knees-flank` | Find that animal's knees a third time, for its wider flanks: the search `just rex-knees` runs is given the eleventh refit's animal and the clips in which no knee is turned, with every setting as it was. Only the clips are changed. Measures it in every frame beside the artist's animal, the eleventh refit's and the same skin with no knee turned. `--film` draws the eleventh refit's and this one, one above the other. Needs Blender and the study `just rex-flank` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v12/README.md#reproduce) |
| `just rex-knees-flank-check` | Check that the knee search's third job names everything a run will ask it for and would write over nothing of the first two's, then check the search's arithmetic as `just rex-knees-check` does. Needs only Blender |
| `just rex-knees-held` | Find that animal's knees once more with its thighs held: the same search with every setting as it was, and no thigh may stand farther out from the body than the artist's own animal ever holds one, which the run reads from the artist's animal itself. Only the clips are changed. Measures it in every frame beside the artist's animal, the twelfth refit's and the same skin with no knee turned, and tries the search with no thigh held, which must leave what the twelfth refit's left, with eight other limits and with each clip held to its own. `--film` draws the twelfth refit's and this one, one above the other. Needs Blender and the study `just rex-knees-flank` builds. See the [study](species/tyrannosaurus-rex/reviews/refit-v13/README.md#reproduce) |
| `just rex-knees-held-check` | Check that the knee search's fourth job names everything a run will ask it for and would write over nothing of the first three's, then check the search's arithmetic as `just rex-knees-check` does and the limit's with it: a made-up thigh is foretold to stand where it then stands, and the largest turn a limit leaves brings it to the limit. Needs only Blender |
| `just refit-export` | Write a refit's last animal as one glTF file the way the reference was written, play the file by the glTF specification's rules and set it beside the study at every key and between keys. The eighth refit's animal by default, the tenth's with `--of refit-v10`, and the twelfth's with `--of refit-v12`, which is keyed where its motion needs a key and compared at each 120th of a second too. Runs Blender on one thread, so that a second run writes the same bytes. `--film` plays both files through the four clips. `--verify` exports again, compares with the saved numbers and sets its file beside the kept one byte for byte. `--again 25` writes the model 25 times more on one thread and 25 on all, and saves where the files part. Needs that refit's study |
| `just refit-export-check` | Check that each export's job is sound, have Blender export a made-up tube twice and require one file, thin the tube's keys and require it drawn where it was, and check the player of glTF files against Blender's own rig and importer. Needs only Blender |
| `just export-keys` | Write the tenth refit's animal with 30, 60, 120 and 240 keys a second, thin the keys of the 120 file two ways at six tolerances, check every file's keys against the glTF specification's rules, play each file by those rules and set it beside the study at its keys, between them and at moments that are keys at no rate. Keeps one thinned file under `build/`. Runs Blender on one thread. `--film` plays the file of thirty keys and the kept one four times slower, each coloured by how far it is from the study. `--verify` runs the study again, compares every number and sets its file beside the kept one byte for byte. Needs the tenth refit's study |
| `just export-keys-check` | Have Blender write a made-up rig with a key on every frame, thin its keys both ways, and check the thinned file against the whole one and against Blender's importer. Needs only Blender |
| `just crossing-depth` | Count the twelfth refit's crossings by Blender's search and by the length each pair shares: in the study, on its stand, in the third export's two files and in the study jostled, with every pair on a corner listed eighteen ways. Changes no animal. `--verify` counts again and compares with the saved numbers. About nine minutes. Needs the twelfth refit's study and the third export's files under `build/` |
| `just crossing-depth-check` | Read the lengths made-up triangles share, check them against the pairs Blender's own tree names, and check that the tree answers each of 3,600 listings of 200 pairs on a corner as the arithmetic foretells. Needs only Blender |
| `just crossing-recount` | Count the three knee searches' animals again in every frame: by Blender's search as the refits counted them, by the length each pair shares, and by that with a floor of a tenth of a millimetre, each sorted as the searches sort theirs. Changes no animal. `--verify` counts again and compares with the saved numbers. About ten minutes. Needs the twelfth refit's study under `build/` |
| `just crossing-recount-check` | Count a made-up limb through a made-up body three ways, and check that a pair on a corner which Blender's search has not is counted by the lengths as skin beside skin and never as a leg meeting the body. Needs only Blender |
| `just knee-turn` | Say what each knee the three searches turned out asks of the hip, the knee and the ankle, as flexion, abduction and rotation about a bone's own length, and whether the knee and the ankle are keyed as hinges. Reads leg bones only and changes no animal. `--verify` measures again and compares with the saved numbers. Under a minute. Needs the twelfth refit's study under `build/` |
| `just knee-turn-check` | Set a made-up thigh by three known angles and read them back, bend a made-up knee and foot about their hinges, and turn a made-up knee as the searches do and check each angle against the arithmetic. Needs only Blender |
| `just knee-turn-held` | Say what the knees turned with the thighs held ask of the hip, the knee and the ankle, beside the knees turned freely, and how near a hinge the ankle could be left if the knee rotated the shank about its own length. Reads leg bones only and changes no animal. Fails unless the twelfth refit's animal measures as the first knee-turn study saved it. `--verify` measures again and compares with the saved numbers. Under a minute. Needs the thirteenth refit's study under `build/` |
| `just knee-turn-held-check` | Turn a made-up knee as the searches do, spin its shank in Blender by the spin found, and check that the ankle is then as near a hinge as was foretold, that a degree either side leaves it farther, and that the knee reads the spin as rotation about the shank's length and nothing else. Needs only Blender |
| `just body-direction` | Measure by direction how far skin stands off the hull of its bones: a neck, a trunk and a tail in twenty slabs each, on a CT-scanned alligator and on the adult and every refit of it. Changes no animal. `--verify` measures again and compares with the saved numbers. Needs Blender, NumPy, SciPy, the eighth refit's study and the two archives named in the [study](docs/body-volume/direction-v1/README.md#reproduce) |
| `just body-direction-scans` | Measure the same on three scanned animals of one published record, an alligator, a caiman and a chicken, and set them beside the refit. Each is also measured in finer slabs and stood upright. `--verify` measures again and compares with the saved numbers. Needs NumPy, SciPy and the four archives named in the [study](docs/body-volume/direction-v2/README.md#reproduce). No Blender |
| `just body-direction-rule` | Test five rules that predict a trunk's skin from the hull of its bones on three scanned animals, each held out in turn, and set the adult and its eighth refit beside the best. `--verify` does it again and compares with the saved numbers. Needs NumPy, SciPy, the three archives and the arrays `just body-direction` wrote, as the [study](docs/body-volume/direction-v3/README.md#reproduce) says. No Blender |
| `just body-direction-belly` | Set the adult with its belly brought down beside the rule `just body-direction-rule` chose, by that study's own code. `--verify` does it again and compares with the saved numbers. Needs Blender, NumPy, SciPy, the three archives, the study `just rex-belly` builds and the work `just body-direction-rule` left under `build/` |
| `just body-direction-flank` | Set the adult with its flanks brought out beside the same rule, by that study's own code, with the tenth refit's animal beside it. `--verify` does it again and compares with the saved numbers. Needs Blender, NumPy, SciPy, the three archives, the study `just rex-flank` builds and the work `just body-direction-rule` left under `build/` |
| `just body-direction-check` | Have Blender read a made-up animal's skin, weights and bone hulls and check each against what was put in. Needs only Blender |
| `just body-check` | Build the body study from a made-up skeleton, check its volumes and set up its film without drawing it. Needs only Blender |
| `just body-film` | Film the built body study as an MP4 for a phone: each shape in turn, one solid widened by hand and a turn round the animal. Needs Blender and ffmpeg |

For macOS without a Blender command on PATH, run `just BLENDER=/Applications/Blender.app/Contents/MacOS/Blender study`. Without just, run `python3 tools/catalogue.py` and `python3 -m unittest discover -s tests`.

The Blender tools generate disposable studies. Packaging copies the existing web reference. Editing the master and running `just package` leaves the model on the globe unchanged. `just candidate` exports the face study as a web candidate under `build/` for local review. It publishes nothing.

## What belongs where

- **upstream/** holds the unmodified download. Preserve the original bytes and record rights before use.
- **source/** holds the editable Blender master. Save changes deliberately. Git cannot merge competing sculpt edits.
- **reference/** holds the immutable comparison that the viewer already knows how to display.
- **manifest.json** records identity, scope, attribution, provenance, scale, expected rig and delivery constraints.
- **evidence.json** connects each interpretation to its basis, limits, decision and review state.
- **build/** contains generated studies and review bundles. The tools never deploy to HistEclipse.

## Working with HistEclipse

The repositories have separate histories. HistEclipse consumes reviewed files and owns the reader experience. This project can be used independently. The [integration guide](docs/histeclipse.md) connects the two checkouts and identifies which viewer files currently exist only in the local prototype.

Use the [parent navigation principle](https://github.com/serroba/histeclipse/blob/main/docs/navigation.md#guiding-principle) for every handoff. A reader should be able to leave Earth, examine the animal and return to the same place and time.
