# Working across agents

Use the [issue list](../ISSUES.md) for scope, the [roadmap](../ROADMAP.md) for intent and the [contributor guide](../CONTRIBUTING.md) for evidence and tests. The reconstruction checkout is separate from HistEclipse. Generated studies in `build/` are local to each checkout. An agent in a different checkout needs the same starting revision and access to the relevant files.

## Give a new agent a starting point

Copy this prompt and substitute the assigned ID.

> Work on REX-08 in `$HOME/projects/palaeo-reconstructions` on the Mac, or in the dedicated worktree assigned to you. Read AGENTS.md, ROADMAP.md and ISSUES.md first. Confirm the base commit and active worktrees. Follow the issue’s completion criteria and linked evidence. Keep the original and previous reviews intact. Work locally on this issue only. Record results, limitations, files and the next decision in a handoff. Do not publish or change HistEclipse.

If agents have independent clones, local branch names cannot prevent duplicate work. Give each agent a different ID and the same base hash. Have them report any missing inputs. Share the repository revision and document local inputs separately.

## Split work without overwriting it

1. Choose one agent to integrate results. Start from the agreed integration branch, normally `origin/main`. Record the exact base hash. Check `git status --short --branch` and `git worktree list`. Uncommitted changes and ignored generated studies do not follow a branch into another worktree.
2. Assign one issue per worker. On the same Mac a shared local branch named `work/REX-08` records the assignment. If it already exists, check the handoff or coordinate with its owner. Never force-replace a branch or assume an old checkout is disposable.
3. From the root of the reconstruction checkout, a worker starting REX-08 can use the following commands. Substitute the assigned ID in both names. The worktree is created in `.worktrees/` inside the checkout, which Git ignores, so the project stays in one folder. Skip creation if already given a dedicated worktree.

```sh
git worktree list
git branch --list 'work/*'
git fetch origin main
git rev-parse origin/main
git worktree add -b work/REX-08 .worktrees/REX-08 origin/main
cd .worktrees/REX-08
git status --short --branch
git rev-parse HEAD
```

4. Keep generated files in that worktree’s `build/`. Rebuild from source when needed. Save deliberate sculpt edits separately before rerunning generators. One editor owns a given Blender binary. For REX-03 use the face generator. For REX-08 use a separate measurement script. REX-07 and REX-09 can write independent inspection notes. Coordinate shared edits to generators, the justfile, catalogue, master and evidence files.
5. Each worker commits only their own files locally. Use an issue-specific review or inspection note for the handoff. If neither applies, use `docs/handoffs/REX-XX.md`. Return the branch and final commit in chat. Give the integrator a reproducible build command or a path to any local-only artifact. A commit alone cannot transfer ignored files.
6. The integrator checks the diff and evidence, incorporates one branch at a time and reruns the combined tests. Only the integrator edits shared issue status and roadmap decisions during a parallel run. Keep conflicting Blender studies separate until a reviewer chooses one. Retain unresolved issues and rollback references.

## Handoff to the next agent

Use the [full review template](review-template.md) for a changed animal. For an investigation, these fields suffice.

- **Issue, date, owner and branch** — Include the base hash and relevant result commit if already available.
- **Question and result** — State the decision, including a negative result or a blocker.
- **Inputs and changes** — Include source IDs, rights, files touched and any local-only paths.
- **Reproduction** — Give commands, versions, expected output and links to measurements or matched views.
- **Verification** — Separate checks run, failures and checks still pending.
- **Next step** — Name the issue that can proceed and what would change the decision.

Do not rely on a chat transcript, private sign-in, temporary Wi-Fi URL or generated file as the sole record of progress.
