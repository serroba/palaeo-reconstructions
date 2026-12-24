# Start here · Palaeo Reconstructions

Build editable, evidence-based reconstructions for [HistEclipse](https://github.com/serroba/histeclipse). A reader should be able to leave the globe, examine a living animal, compare interpretations at the same pose and return to the same place and time. Make it possible to revise a hypothesis without losing earlier work. Start with the adult T. rex head. Test the workflow on another species once it works here.

## First five minutes

1. Confirm you are in `palaeo-reconstructions`. Run `git status --short --branch`, `git rev-parse HEAD` and `git worktree list`. Start from current `origin/main` unless assigned a specific revision. For whole-body work, read the [alligator handoff](docs/handoffs/alligator-v6.md). Check that your checkout contains the assigned work before editing.
2. Read the [roadmap](ROADMAP.md) for goals, the [local issue list](ISSUES.md) for current status and [parallel work guide](docs/parallel-work.md) for ownership and handoffs. Keep this project local unless the user asks otherwise.
3. Read the [contributor workflow](CONTRIBUTING.md), [species notes](species/tyrannosaurus-rex/README.md) and the latest review linked from the issue. For anatomy, read the [specimen and rights guide](docs/tyrannosaurus-skull-sources.md). Verify local files before assuming access.
4. Choose one question. Identify the baseline, files you own, evidence needed to decide and what must stay unchanged. Leave a usable [handoff](docs/parallel-work.md#handoff-to-the-next-agent) when you finish or encounter a blocker.

## Decisions to preserve

- The adult is a general comparison for two juvenile fossil finds. Its 84 rig bones control animation. The model has no verified anatomical skeleton. The original exposed-teeth adult and the integrated lip studies must remain independently accessible.
- Preserve `upstream/`, `reference/` and previous reviews. Generate experiments under `build/`. Use a separate copy for anatomical work. Keep scans, restorations and artistic choices identifiable. Record sources, rights, scale and uncertainty. Treat a paper citation and permission to distribute an asset as separate questions.
- Compare anatomy at matched angles and in motion. Use face loop frames 67, 92 and 151 and inspect all 192 frames. The separate three-pose jaw study uses frames 1–3. Inspect idle and walk before proposing a release.
- Run `just test` after catalogue or tool changes. For Blender changes also run `just blender-check study`, rebuild the affected study and reopen the generated file. A clean collision test alone cannot validate the anatomy.
- HistEclipse owns the site and publication. Follow the [handoff guide](docs/histeclipse.md) and [parent navigation principle](https://github.com/serroba/histeclipse/blob/main/docs/navigation.md#guiding-principle). Check which parent worktree contains the viewer and record its commit and local changes. Preserve the original return journey.
