# Roadmap · From one T. rex to a second species

**Long-term goal** — Build a reusable workflow for reconstructing whole animals from evidence. T. rex is the first case study. The mouth gives us one way to test how well an interpretation can be revised and compared. See [existing tools, tested datasets and a proposed whole-body experiment](docs/animal-reconstruction-tools.md) before building anatomy software.

**First result on the site** — On a phone, a reader can open the existing Hell Creek animal, compare two interpretations of its mouth at the same angle, see the evidence for the change and return to the same place and time.

**Current state · 24 December 2026** — We have a working adult reference, full-resolution Blender master and a way to isolate the jaw. The current model is a licensed artistic reconstruction. The [first lip comparison](species/tyrannosaurus-rex/reviews/lips-v1/README.md) and the [v1 versus v2 motion study](species/tyrannosaurus-rex/reviews/lips-v2/README.md) are ready for visual review. The [v3 join study](species/tyrannosaurus-rex/reviews/lips-v3/README.md) led to an [integrated mouth in Blender](species/tyrannosaurus-rex/reviews/face-v4/README.md). The [reshaped snout](species/tyrannosaurus-rex/reviews/face-v5/README.md) reduces the visible upper band. The [lower jaw study](species/tyrannosaurus-rex/reviews/face-v6/README.md) clears the outer lower lip through the opening loop. Upper folds, gum contact and the cheek corner need further work. The [jaw hinge, landmarks and tooth rows of the head](species/tyrannosaurus-rex/reviews/rex-08/README.md) are measured for a skull to be compared against. A [first export](species/tyrannosaurus-rex/reviews/export-v1/README.md) carries the lips into the web format and plays in a copy of the viewer. It shows the face is not ready for a reader: the lips look artificial in walk, the mouth corner is unfinished in idle, and the study alters the shading of the head. A production lip revision, anatomical bones, muscles and feather layers remain future work.

[Parent project](https://github.com/serroba/histeclipse) · [Start in Blender](species/tyrannosaurus-rex/README.md) · [First work package](docs/first-iteration.md) · [Delivery to HistEclipse](docs/histeclipse.md)

**Whole-animal study** — The American alligator is a living animal with a CT-scanned body. It is here to test methods on an animal whose answer is known before they are used on a fossil. [V1](docs/alligator/README.md) predicted its body volume from other crocodilians, and a [test on living birds and reptiles](docs/body-volume/README.md) has since shown how far that method can be trusted. [V2](docs/alligator-v2/README.md) to [V7](docs/alligator-v7/README.md) then followed its tail, one hip and two thigh muscles in detail. That detailed study stops at V7, and its [handoff](docs/handoffs/alligator-v7.md) records the state. It resumes only when a question about a dinosaur needs it. The whole-body work that continues is [milestone W](#w--estimate-a-body-from-its-bones). Next steps are [GitHub issues](https://github.com/serroba/palaeo-reconstructions/issues).

## What to do next

Use [open issues](ISSUES.md) to pick work and [parallel work](docs/parallel-work.md) to divide it. The milestones describe outcomes. Work on the skull and mouth can overlap. Begin the anatomy investigation now so it can inform the closing pose before a production lip revision. The [motion comparison](species/tyrannosaurus-rex/reviews/face-motion/README.md) is a local review. The export route is tested. A site release still needs a face that is fit to show, the parent's viewer changes and a physical phone check.

**Order of work, revised 24 December 2026** — Put the foundations for building an animal from evidence first. That means milestone W, a body from its bones, and then the skull fit when its file can be downloaded. The mouth went through export once, which was enough to test the route and to find a shading fault. Getting the newest lips onto the parent site is not essential. The site keeps the reference adult, and the phone journey and the viewer changes wait until there is a face worth showing. Fit a skull before a production lip revision. An [outside reader](docs/review-request.md) is sought for each study.

**First decision** — Can one documented upper skull and lower jaw articulate inside this head? Measure the current face while seeking a usable pair. Compare the teeth and both joints in motion before reshaping the exterior around the bones. If the fit fails, record the discrepancy and revisit the pivot, tooth placement or head proportions. Keep all previous interpretations available.

**What carries across species** — Reuse the evidence format, Blender controls, measurement tools, matched views and export checks where they work. Establish proportions, motion limits, tissue coverage and muscle attachments from evidence for each animal. Use Tarbosaurus to test transfer to a close relative, then Psittacosaurus to expose assumptions specific to theropods.

## Sequence

| Milestone | Result to review | Depends on | Initial effort |
| --- | --- | --- | --- |
| 0 · Baseline | Reopen the master and reproduce the three jaw poses | Original download | Baseline ready |
| 1 · Mouth | One convincing resting face, one moving comparison | 0 | 1–3 weeks |
| 2 · First release | An attributed revision that works on a phone | 1 | 1–2 weeks |
| 3 · Skin | Evidence map and one optional covering | 2 | 1–3 weeks |
| 4 · Anatomy | Skull, jaw and one muscle group aligned with the exterior | Start from 0, review the fit alongside 1 with usable references | 3–6 weeks |
| 5 · Close relative | Independently proportioned Tarbosaurus head and movement test | 2 and skull references | 2–4 weeks |
| 6 · Different body plan | Psittacosaurus study and a second family of rigs | Review of 5 | Re-estimate after 5 |
| W · Body from bones | A Tyrannosaurus body estimate with an error measured on living animals | Published volume tables and bone envelopes | Held-out test, first estimate and editable body study done. Stop condition met: the range is recorded and is not evidence for a body shape |

These are planning ranges for one contributor working full time, with access to Blender and suitable references. Milestones 1–5 total roughly 8–18 contributor-weeks if sequential. Specialist review, rights clearance and finding usable scans can add calendar time. Re-estimate after the first phone comparison. A full musculoskeletal reconstruction or a catalogue of finished species would be a larger programme.

## 0 · Keep the working animal reproducible

- [x] Preserve the downloaded GLB, original credit, checksum, web model and poster.
- [x] Create a full-resolution editable starting file with packed images and the original animation clips.
- [x] Separate the jaw poses for controlled comparisons.
- [x] Capture the initial evidence, assumptions and web delivery checks.
- [x] Record the [comparison views and initial collision measurements](species/tyrannosaurus-rex/reviews/lips-v1/README.md).

**Decision** — Keep this repository responsible for reconstruction assets, evidence and production tools. HistEclipse owns the globe, navigation, publishing and measurement on devices. Imports into the site are deliberate and reversible.

## 1 · Give the adult a credible resting mouth

The [current viewer](species/tyrannosaurus-rex/reviews/face-motion/README.md) compares the original with V4, V5 and V6 in one opening sequence. Use frames 67, 92 and 151 for future reviews. The chin join has improved. Cheek texture, full motion and device review remain open.

Study the existing head from both sides, in front and underneath. Establish a defensible closed position before shaping a thin, scaly margin. Preserve teeth and the tongue. Test a small patch or a local resculpt before committing to a new head mesh. Use the existing jaw rig and introduce corrective shapes only where motion demands them.

**Review** — Compare the reference and candidate in identical lighting at rest, bite and wide gape. Check idle and walk frame by frame for intersections, stretched scales, exposed seams and mouth corners that slide. Confirm the entry for the proposed tissue coverage distinguishes evidence from artistic choices. Seek palaeoart or anatomical review before describing the change as scientifically reviewed.

**Stop condition** — If opposing teeth collide before a convincing rest pose, revisit jaw alignment and tooth placement. Do not hide the failure by thickening the tissue or deleting visible teeth.

## 2 · Ship one change through the full workflow

- Build an export preset for the first edited master. Preserve the joint hierarchy, UV maps and named clips. Bake any Blender-only drivers that the viewer cannot reproduce.
- Inspect the exported GLB after reimport. Record hashes, sizes, viewer clips, sources, changes and preview images. Keep the baseline bundle available for rollback.
- Try a full replacement first. Evaluate a separate head asset only if measurements show an important saving and the seam stays invisible.
- In HistEclipse, compare the two versions with the same camera and playback phase. Describe why they differ. Never download both on opening the fossil.

**First export, 24 December 2026** — [Result](species/tyrannosaurus-rex/reviews/export-v1/README.md). Face V6 exports to a 6.9 MB file, 15% larger than the reference and within the 10 MB ceiling. The jaw-driven lip shapes became two morph targets keyed in each clip, and the mouth stays within a millionth of the animal's length of the study through idle and walk. The joints, clips, textures and credit match the reference. The candidate loads and plays in a scratch copy of the viewer at desktop and phone size. The viewer has no way to switch between two mouths, and its size label and credit are fixed in its source. No phone has been used. The export showed that the study had altered the shading of the whole head. [Face V7](species/tyrannosaurus-rex/reviews/face-v7/README.md) puts the artist's shading back and leaves the lips as they were.

**Pass** — Complete the [phone journey](docs/histeclipse.md) with a versioned candidate. No background model request, broken navigation, uncredited assets or silent fallback to the wrong revision. Record measurements on a physical phone before approving the release.

## 3 · Map skin evidence and test one alternative

Mark the areas constrained by published skin impressions, keeping specimen identities and scale visible. Document uncertain areas separately. Retain the predominantly scaly adult. Prototype a sparse filament layer with a controllable coverage mask only if the evidence review supports the comparison. Test silhouette, motion, transparency and cost on the phone.

**Pass** — Turning the layer off restores the same animal. The evidence panel tells readers which patches are preserved, which pattern was extrapolated and which detail is hypothetical. Defer dense plumage and juvenile coats until separately justified.

## 4 · Reconstruct one anatomical region

Start with the [T. rex skull and lower jaw sources](docs/tyrannosaurus-skull-sources.md). Find a reusable specimen or a documented set of measurements and record its scale, missing portions, reconstruction history and permissions. Align landmarks independently of the animation armature. Reconstruct one jaw adductor group from a cited anatomical interpretation. Keep attachments and uncertain boundaries visible for review.

**Pass** — In a single camera view, exterior, muscle and bone align throughout a bounded opening movement. Record landmark deviations against the source and explain discrepancies. A reviewer can distinguish a scanned surface from an inferred element. If no suitable source is available, retain the exterior and publish the gap in the research notes.

**Decision** — Expand to neck, trunk, limbs and tail only after this example demonstrates the value and cost. A visual muscle layer alone cannot establish bite force or validate gait.

## 5 · Test reuse on Tarbosaurus

Begin with an independently sourced skull, measurements and silhouette. Fit shared controls where anatomical landmarks correspond. Reuse materials, evidence records, packaging and viewer tests. Keep proportions, tissue decisions, ranges of motion and biological scale specific to this animal.

**Pass** — Add a second species directory, validate both references with the same command, and run the idle and jaw test without changing T. rex. Record time spent on research, sculpting, rigging, export and review. Extract only the parts that actually worked twice. A resized T. rex is insufficient.

## 6 · Test the limits with Psittacosaurus

Use specimen SMF R 4970 as the research starting point for an animal with a different jaw, body plan and preserved covering. Investigate pigmentation and tail filaments against the primary literature. Develop an independent rig where needed. Reuse the evidence format, web package and navigation.

**Pass** — No shared tool requires a tyrannosaur bone name, tooth layout or gait. Both species can be inspected with their own scale and evidence. Decide whether enough work is reusable to expand the catalogue.

## W · Estimate a body from its bones

This milestone runs beside the others and gives the alligator study its purpose. Test on living animals how well the soft tissue round a body region can be predicted from the convex hull of its bones, with the test animal held out. Report the error for each region against the plain hull and against the published presets. Then apply the tested factors to the published Tyrannosaurus bone envelopes and compare the result with the artistic adult at one scale. See [existing tools and datasets](docs/animal-reconstruction-tools.md).

**Pass** — The error on held-out living animals is recorded for each region, within a group and across groups. The Tyrannosaurus estimate appears as a range that carries that error, beside the existing animal. The reader is told that a volume leaves the outline open.

**Stop condition** — If the error across groups is too wide to tell a lean body from a bulky one, record that result and do not present a range as evidence.

**Held-out test, 24 December 2026** — [Result](docs/body-volume/README.md). Within a group the middle animal's whole body, tail left out, comes within 10% for 31 birds and 7% for 6 crocodilians. The plain hull is 33% and 40% too small. Across groups the method is weaker and lopsided. Bird factors leave crocodilians 15% too small, and crocodilian factors make birds 31% too large. Torso and head carry over between the two groups. Neck, hand and metatarsus do not. The project's own factors do no better than the presets published with MuSkeMo. The table's largest animal is an ostrich of 118 litres, so nothing here tests the method at a dinosaur's size. The estimate and the judgement of the stop condition follow.

**First estimate, 24 December 2026** — [Result](docs/body-volume/tyrannosaurus/README.md). The published hulls of one composite Tyrannosaurus skeleton, 11.5 m long, hold 5.3 m³. Bird factors give a body of 8.6 m³ and crocodilian factors 10.1 m³. The same code reproduces three masses published for this skeleton within one kilogram each, which checks the reading of the hulls and the factors and nothing more. Every large hull is 45 to 660 times the largest of its kind among the living animals.

**Stop condition met** — Carrying the cross-group errors of the held-out test, the body without its tail lies between 4.6 and 10.8 m³, a spread of 2.4 times. Published lean and bulky models of one specimen differ by 1.3 to 2.0 times. The method cannot tell them apart, so the range is recorded and is not presented as evidence for a lean or a bulky animal. Narrowing it needs evidence this method does not have: a second skeleton, muscle reconstructed region by region, or a living sample closer in size.

**The licensed adult beside it** — No single scale fits the artistic model to this skeleton. By whole length, trunk, thigh or shank it holds 17 to 24 m³, about twice the estimate. By its head or metatarsus it holds 4.6 to 7.4 m³. Its head is about 1.65 times as long for its body as the skeleton's. A body length or volume read from it is not a Tyrannosaurus measurement. A body built outward from bones is the reusable alternative, and the hull pieces and widened shapes written by `just body-fossil` are a first stage of one.

**Editable body study, 25 December 2026** — [Result](docs/body-volume/tyrannosaurus/envelope-v1/README.md). `just body-study` writes a Blender file with the published hulls and one closed solid of rings round each body region. A board shows every solid's volume and the whole body's, worked out again whenever a solid is reshaped. Three starting shapes hold 5.31, 8.64 and 10.12 m³: the bones alone and the two estimates. The solids round the bones are 0.6% larger than the published hulls. Merged into one body the widened shapes hold 4.9% and 5.5% less than their sums, because the regions cross. The same command built Allosaurus and Velociraptor from the same archive without a change. This is a tool for shaping a body outward from bones. It adds no evidence for a lean or a bulky animal, and published work sets the rings by judgement.

**Adult refitted to the skeleton's lengths, 25 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v1/README.md). `just rex-refit` stretches each segment of a copy of the licensed adult to the lengths of the same published skeleton and keeps the artist's joint angles and skin weights. Sixteen lengths come within 0.02%. The tail grows by 1.23 times and then holds its bones to within 7 cm, where the artist's was 1.17 m short. The forearms halve and the head is 0.72 of the artist's. What lengths cannot fix is recorded: the hips and shoulders are 1.7 and 2.3 times as far apart as the skeleton's, the copy still holds 15.1 m³ against 8.6 to 10.1 m³ estimated from the bones, the skull's hull still stands out of the smaller head, and a planted foot hangs up to 16 cm off the ground in the walk. It is a measured comparison, not a corrected animal.

**Refitted adult narrowed towards its bones, 25 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v2/README.md). `just rex-body` starts from those lengths with one factor for both sides, brings the hips and shoulders to the skeleton's spacing, narrows the trunk and fits each limb segment's girth to the volume estimated from its bones, but never so far that the skin covers the published bone hulls worse than before. Each clip's legs are then solved again. Both feet stay on the ground in all four clips, with the thigh and shank turned by up to 10°. The thigh reaches its estimate. The trunk stops at 0.87 of the artist's width, and the shank, metatarsus, upper arm and forearm can hardly be narrowed at all, because their hulls lie against the skin on one side and an even thinning takes as much from that side as from the other. The copy holds 13.2 m³ against 8.7 to 10.1 m³ estimated. The study also corrected the test for a bone being inside the skin and worked the first refit's table out again. It is a measured comparison, not a corrected animal.

**Refitted adult's skin brought towards its bones, 25 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v3/README.md). `just rex-wrap` uses a standard tool where the second refit used a rule of its own: Blender's Shrinkwrap moves each point of the skin to the nearest point of a solid round its bones, never outward, and each region's move is kept as a shape key whose value is fitted to a published volume. The copy holds 9.05 m³ from 13.2 m³, the mixed factors' estimate, and the shank, metatarsus, upper arm and forearm each hold their own estimates where they held 1.5 to 4.7 times them. The feet meet the ground as before in all four clips. To get there the skin of the trunk and neck goes 97% of the way to an envelope round the bones of the spine, which is about as lean as a body can be drawn round these bones, and the bird factors' 8.66 m³ cannot be reached at all. The thighs are left standing off the narrowed trunk, creases stand behind them, and no published rule says which way skin should move, only how much volume to hold. It is a measured comparison, not a corrected animal.

**Refitted adult's neck, tail and hips fitted one by one, 25 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v4/README.md). `just rex-parts` cuts the closed skin across where one published region's bones end and the next one's begin, and measures each stretch. The third refit's tail held 1.76 m³ against 1.26 m³ estimated and its neck 0.51 m³ against 0.77 m³: the whole was right only because the neck and trunk gave up what the tail kept. Three keys along the spine replace one, each giving way to the next over 0.6 m, and the neck and the tail each hold their own estimate while the whole still holds 9.05 m³. A thigh is counted with its hip, as Bates et al. 2009 describe, and by that count held 11% more than its estimate. The hump at the root of the tail and most of the creases behind the thigh are gone, the trunk's skin is 87% of the way to its bones where it was 97%, the move has 213 sharp steps where it had 397, and the bird factors' 8.66 m³ is reached. The thighs still stand off the trunk, because nothing here moves skin sideways, and the head, which cannot be fitted this way, holds a quarter more than its estimate. It is a measured comparison, not a corrected animal.

**Refitted adult's thighs seated on its hips, 25 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v5/README.md). The fourth refit's ledge lay where skin held by the spine's bones, taken nearly nine tenths of the way to them, met skin held by a thigh's bones, taken a tenth. `just rex-seat` gives each thigh's key the spine's skin within 0.6 m of that thigh's own, less and less with distance, and evens the moves of the thighs' keys and the keys along the spine near the hips with the arithmetic of Blender's Smooth modifier. A thigh then holds its estimate with its skin 37% of the way in. Each thigh stands 10 cm proud of the trunk beside it, where it stood 24 cm and the artist's stood 6 cm. No edge across a hip's seam has the move change by more than 10 cm, where 67 did. Every stretch of the body, every other limb segment and the feet on the ground are as they were. Measured between its two joints alone a thigh now holds 0.43 m³ against 0.55 m³ estimated, because skin beside it is counted as thigh and no published rule says how much should be. Half the reach leaves the thighs 7 cm farther apart and twice the reach brings them 7 cm closer. It is a measured comparison, not a corrected animal.

**Refitted adult played through every frame of its four clips, 26 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-motion-v1/README.md). Every refit was fitted with the rig at rest, and none was tested for the skin passing through itself. `just rex-motion` opens the fifth refit's study, changes nothing, and measures the artist's animal and the second, fourth and fifth refits in all 389 frames, with the test Blender's 3D Print Toolbox uses for a mesh that crosses itself and the winding number for the space a skin holds twice. At rest 45 pairs of the artist's triangles cross, 349 of the second refit's, 238 of the fourth's and 283 of the fifth's. The narrowing made it: the first refit, with lengths only, has 48, and since the second the left thigh's inner face lies just inside the belly and each upper arm in the skin of the chest. The space is small, 3.7 litres of the fifth refit's 9,047 at rest and 31.5 at most in the attack, so no fitted volume is thrown off. The fifth refit crosses itself a little more than the fourth at the hips and less than the second in every frame. No limb passes through its fellow. The skin holds from 3.7% less than at rest to 2.8% more as the rig moves it, the feet stay planted, and a thigh's bones come 4.2 cm out of the skin in the attack and in no other clip. Nothing is mended. The clips are the artist's animation and not measured motion.

**Folds beside the refitted adult's limbs parted, 26 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v6/README.md). The narrowing had taken the left thigh's inner face through the belly and each upper arm through the chest. Near each such fold the skin now takes the mean move of the skin round it, over the shortest reach that parts the fold, and every shape key is fitted again. At rest the skin crosses itself in 32 pairs of triangles, down from 283, with the artist's own at 45, and holds 0.02 litres twice, down from 3.68. Every fitted volume is reached again, and 822 of 28,633 points move more than a centimetre, the farthest 78 mm. In motion it averages 83 pairs over 389 frames, with the fifth refit at 284 and the artist's animal at 80. The run and the attack still take a thigh into the belly, because there the pose itself folds the skin: up to 30.1 litres held twice in the attack.

**The refitted adult's weights shared across the folds its poses make, 26 December 2026** — [Result](species/tyrannosaurus-rex/reviews/refit-v7/README.md). A limb through the body is one of two things. Two sheets of one fold lie within 0.15 m of each other at rest and are held by different bones: 3,601 such pairs over the 389 frames. A knee drawn up against the flank lies most of a metre from it at rest: 4,841. Near each fold every point now takes the mean of the bone weights of the skin round it, so both sheets are held nearly alike. The fold pairs fall to 860, with none standing idle and 0.1 a frame walking for 17.1, and the animal averages 68 pairs a frame for 83, with the artist's at 80. At rest it is the sixth refit's skin point for point, the feet stay planted and the bones are covered as they were. The knee against the flank is left: 44 pairs a frame in the attack and up to 24.8 litres held twice. Its settled remedy, a corrective shape driven by the pose, is not built. The ray test for bones outside the skin miscounts where this copy stands, 36 m from the file's origin, and each reading is checked here by the winding number.

## Review record for every candidate

Use the [review template](docs/review-template.md) to record the revision, source files, reviewer and date, anatomical question, evidence added or revised, matching before and after views, known artefacts, phone results, package size and rollback revision. Mark review as pending when no specialist has evaluated the claim. Keep rejected approaches in notes with the reason for rejection.

## Reading list

- [Cullen et al. (2023), theropod facial tissues](https://doi.org/10.1126/science.abo7877)
- [Bell et al. (2017), tyrannosauroid integument](https://doi.org/10.1098/rsbl.2017.0092)
- [Vinther et al. (2016), Psittacosaurus camouflage](https://doi.org/10.1016/j.cub.2016.06.065)
- [Macaulay et al. (2023), body shape and mass in living birds and reptiles](https://doi.org/10.1038/s41467-023-37317-y)
