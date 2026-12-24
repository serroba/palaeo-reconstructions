# Roadmap · From one T. rex to a second species

**Long-term goal** — Build a reusable workflow for reconstructing whole animals from evidence. T. rex is the first case study. The mouth gives us one way to test how well an interpretation can be revised and compared. See [existing tools, tested datasets and a proposed whole-body experiment](docs/animal-reconstruction-tools.md) before building anatomy software.

**First result on the site** — On a phone, a reader can open the existing Hell Creek animal, compare two interpretations of its mouth at the same angle, see the evidence for the change and return to the same place and time.

**Current state · 24 December 2026** — We have a working adult reference, full-resolution Blender master and a way to isolate the jaw. The current model is a licensed artistic reconstruction. The [first lip comparison](species/tyrannosaurus-rex/reviews/lips-v1/README.md) and the [v1 versus v2 motion study](species/tyrannosaurus-rex/reviews/lips-v2/README.md) are ready for visual review. The [v3 join study](species/tyrannosaurus-rex/reviews/lips-v3/README.md) led to an [integrated mouth in Blender](species/tyrannosaurus-rex/reviews/face-v4/README.md). The [reshaped snout](species/tyrannosaurus-rex/reviews/face-v5/README.md) reduces the visible upper band. The [lower jaw study](species/tyrannosaurus-rex/reviews/face-v6/README.md) clears the outer lower lip through the opening loop. Upper folds, gum contact and the cheek corner need further work. A production lip revision, anatomical bones, muscles and feather layers remain future work.

[Parent project](https://github.com/serroba/histeclipse) · [Start in Blender](species/tyrannosaurus-rex/README.md) · [First work package](docs/first-iteration.md) · [Delivery to HistEclipse](docs/histeclipse.md)

**Whole-animal study** — [Alligator V5](docs/alligator-v5/README.md) compares fixed and moving hips in motion. [Alligator V6](docs/alligator-v6/README.md) seats the copied left hip in the pelvis's own midline, reports the swing in a published hip convention and shows that the scanned limb is a resting sprawl. [Alligator V7](docs/alligator-v7/README.md) lowers the hip to walking height with stance angles measured from walking alligators and fits the hip's joint centres and axes to the bones. Its [handoff](docs/handoffs/alligator-v7.md) records the state. Next steps are [GitHub issues](https://github.com/serroba/palaeo-reconstructions/issues).

## What to do next

Use [open issues](ISSUES.md) to pick work and [parallel work](docs/parallel-work.md) to divide it. The milestones describe outcomes. Work on the skull and mouth can overlap. Begin the anatomy investigation now so it can inform the closing pose before a production lip revision. The [motion comparison](species/tyrannosaurus-rex/reviews/face-motion/README.md) is a local review. A site release still needs a tested export and a physical phone check.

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

## Review record for every candidate

Use the [review template](docs/review-template.md) to record the revision, source files, reviewer and date, anatomical question, evidence added or revised, matching before and after views, known artefacts, phone results, package size and rollback revision. Mark review as pending when no specialist has evaluated the claim. Keep rejected approaches in notes with the reason for rejection.

## Reading list

- [Cullen et al. (2023), theropod facial tissues](https://doi.org/10.1126/science.abo7877)
- [Bell et al. (2017), tyrannosauroid integument](https://doi.org/10.1098/rsbl.2017.0092)
- [Vinther et al. (2016), Psittacosaurus camouflage](https://doi.org/10.1016/j.cub.2016.06.065)
