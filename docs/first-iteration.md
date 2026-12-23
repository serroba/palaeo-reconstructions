# First iteration · The resting mouth

**Question** — Can we cover the marginal teeth when the adult closes its jaws while retaining the character of the existing model and a convincing open bite?

**Baseline** — The existing idle and walk leave the jaw slightly open. The bite sample still exposes teeth. The [Cullen et al. study](https://doi.org/10.1126/science.abo7877) concerns coverage when closed. A bite key in an artist’s animation cannot define an anatomical resting position.

## Work in order

| Task | Work | Review output |
| --- | --- | --- |
| REX-01 | Run `make study`. Check the original mesh, opposing tooth rows, gum lines and hinge. | Left profile, front and three-quarter views of each of the three poses. Name the camera, focal length and frame. |
| REX-02 | Establish a plausible closed pose and measure remaining gaps and collisions at the front, mid-row and corner. | An annotated side view, pose settings and unresolved anatomy questions. Use file units until specimen scale is calibrated. |
| REX-03 | On a branch, sculpt one side with a slim scaly margin. Match the existing skin at the join. | A matched pair of close-ups. Decide whether a separate patch or local retopology gives the cleaner result. |
| REX-04 | Finish both sides, transfer weights and test the original jaw range. Add corrective shapes only if necessary. | A short motion review of both sides, teeth, gums and tongue at rest and through opening. |
| REX-05 | Revise idle and walk at rest where needed. Keep the original clips available for comparison. | One complete eight-second idle and three-second walk with no visible intersections, including loop boundaries. |
| REX-06 | Record interpretation, citations, artistic choices and review status in the evidence file. | A candidate for export and a decision to proceed, revise or retain the reference. |

## Guardrails

- Change the master on a dedicated branch. Keep upstream files and the shipped reference unchanged.
- Study frames isolate the jaw. They intentionally omit the coordinated tongue and neck motion. Evaluate final intersections on the full animations.
- Avoid copying illustrations or third-party geometry without recording rights. A citation supports a claim, independent of permission to reuse the underlying media.
- Do not start feather work or a generic anatomy generator during this iteration.

## Candidate review template

- Candidate commit, source and baseline revision
- Question, supporting sources and remaining uncertainty
- Matched views and any departures from the original rig
- Motion defects, severity and proposed resolution
- Reviewer, scope, date and decision
- Next action and rollback path
