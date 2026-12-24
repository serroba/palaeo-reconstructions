# Open work · T. rex

[Start here](AGENTS.md) · [Roadmap](ROADMAP.md) · [Mouth tasks](docs/first-iteration.md) · [Skull sources](docs/tyrannosaurus-skull-sources.md) · [Parallel work and handoffs](docs/parallel-work.md)

**24 December 2026 · Baseline `c54a38d` on `rex/face-studio`.** Our next decision is whether a documented skull and mandible can fit the adult while the jaw moves. Keep V6 available as a comparison. Preserve the exposed-teeth original throughout.

**Ready now** — REX-08 prepares the measurements. REX-09 tests an independent source. REX-03 can proceed separately on the upper fold. Pick one issue. Check active worktrees before starting. The order below reflects dependencies rather than the order of issue numbers.

## Skull and mandible

| ID | State | Work and completion evidence |
| --- | --- | --- |
| REX-07 | Waiting for S4 | Dryad imposed a three-week wait on 24 December 2026, so the earliest date is 14 January 2027. Inspect the STAN cast study when the Dryad download finishes. Record a checksum, rights, Blender version, object inventory, missing data, units, restoration and articulation. Verify the teeth and both joints are present and the jaw can move separately. Save a verdict in `docs/inspections/REX-07.md`. A documented rejection also resolves the inspection. |
| REX-08 | Done | [Jaw hinge, 20 landmarks, four tooth rows and nine marked views](species/tyrannosaurus-rex/reviews/rex-08/README.md), with a landmark table in file units. Every point is read from the rig or measured on painted skin. None is bone. |
| REX-09 | Ready | Investigate SUE and Wankel access independently of S4. Record each specimen’s acquisition method, restoration, permitted use, units and a tested surface extraction route or specific blocker in `docs/inspections/REX-09.md`. Preserve the distinction between the research projects and the museum cast. |
| REX-10 | Needs a usable pair from 07 or 09 | Fit one specimen in a separate Blender study. Calibrate a uniform scale from a cited measurement. Keep bones, simulated hinge and skin separately visible. Record both joint gaps and tooth clearance at matched views and through motion. Report the worst frames and a fit or revise decision. |
| REX-11 | Needs a reviewed fit from 10 | Reconstruct one cited jaw adductor group. Show proposed attachments, uncertain boundaries and change in length through the tested movement. Keep muscle paths and inferred volume distinguishable. |

**Dryad handoff** — The user reported “preparing download” for [S4](docs/tyrannosaurus-skull-sources.md). Check for a completed file before starting REX-07. The listed size is 28,708,284 bytes. Inspect a copy with script execution disabled. Do not overwrite the download, assume the study contains the full skull or commit the file automatically. If unsuitable, carry the reason into REX-09. If neither source works, document the missing measurements and keep the fit pending.

## Face and delivery

| ID | State | Work and completion evidence |
| --- | --- | --- |
| REX-01 | Done | [Nine matched baseline views and camera settings](species/tyrannosaurus-rex/reviews/lips-v1/README.md). |
| REX-02 | Provisional | The [resting angle](species/tyrannosaurus-rex/reviews/lips-v1/README.md) uses an animation proxy. Front, middle and rear clearances are [recorded](species/tyrannosaurus-rex/reviews/rex-08/README.md#clearance-between-the-rows). The teeth first cross 0.7° past the resting angle. Reassess against REX-10 before claiming anatomical alignment. |
| REX-03 | Ready | [V6](species/tyrannosaurus-rex/reviews/face-v6/README.md) clears the outer lower margin. Use `just face-folds` to isolate the [16 upper faces](docs/2026-12-24-morning.md). Repair that strip, compare the same poses and rerun all 192 frames. Target zero upper self-crossings while preserving lower clearance. Leave a new review alongside V6. Start from [V7](species/tyrannosaurus-rex/reviews/face-v7/README.md), which has V6's lips and the artist's shading. |
| REX-04 | Needs 03 | Resolve the rear corner and scale transition. Check both sides, inner gum, tongue and teeth during opening and closing. Separate skin contact from tooth collision and document remaining uncertainty. |
| REX-05 | Needs 02 and 04 | Check full idle and walk, including loop boundaries. Record any corrected poses separately from the source clips. |
| REX-06 | Needs 05 | Update the [evidence record](species/tyrannosaurus-rex/evidence.json) and [review](docs/review-template.md). Record what changed, why and whether to retain the reference or propose an export. |
| REX-12 | Export route ready, phone pending | `just candidate` and `just candidate-check` export the face, reopen the GLB and check attribution and clips. The [first export](species/tyrannosaurus-rex/reviews/export-v1/README.md) loads and plays in a scratch copy of the viewer at desktop and phone size. It also shows the face is not ready: the lips look artificial in walk. The study altered the head's shading, which [face V7](species/tyrannosaurus-rex/reviews/face-v7/README.md) puts back. Still to do: test the [HistEclipse phone journey](docs/histeclipse.md) in an authorised parent checkout. Preserve the return position and rollback bundle. Record physical phone results separately from browser emulation. |

When work is integrated, update the relevant row with the result, revision and link to evidence. Keep IDs stable. A completed experiment can conclude that the existing version is preferable.
