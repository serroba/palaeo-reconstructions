# Working on a reconstruction

[Project overview](README.md) · [Roadmap](ROADMAP.md) · [Open issues](ISSUES.md) · [Parallel work](docs/parallel-work.md) · [Mouth tasks](docs/first-iteration.md) · [HistEclipse integration](docs/histeclipse.md)

## Choose a single question

Write down what a reader should be able to see or compare. For example, **when the jaw closes, which teeth remain visible?** A smaller question makes it possible to distinguish a change in the lip margin from a different pose, lighting or camera angle.

Start from the species notes and identify the reference revision. For T. rex the web reference and the Blender master both descend from the original download.

| File | Use | What changes it |
| --- | --- | --- |
| [Original GLB](species/tyrannosaurus-rex/upstream/animalanimator.glb) | Preserve the artist’s source bytes | Keep immutable |
| [Adult master](species/tyrannosaurus-rex/source/adult.blend) | Sculpt, texture and animate | Deliberate edits on a working branch |
| [Reference GLB](species/tyrannosaurus-rex/reference/tyrannosaurus.glb) | Compare with the existing phone experience | Keep immutable for this revision |
| `build/tyrannosaurus-rex/seed.blend` | Recreate the starting import from the original GLB | `make seed` |
| `build/tyrannosaurus-rex/study.blend` | Inspect three controlled jaw poses from the current master | `make study` |
| `build/tyrannosaurus-rex/reference-0.1.0/` | Inspect the packaged web baseline | `make package` |

### Before editing

1. From the repository root, check `git status --short --branch` and run `make test`. Record the base commit with `git rev-parse HEAD`.
2. Use a dedicated branch for the question. For concurrent work use the [worktree procedure](docs/parallel-work.md). Agree who is editing the master. Git cannot combine simultaneous sculpt edits in a binary Blender file.
3. Run `make blender-check study` and follow the [T. rex pose guide](species/tyrannosaurus-rex/README.md#inspect-the-jaw). Save matched baseline views before changing the master.
4. Save a copy of the [review template](docs/review-template.md) under `species/<id>/reviews/<revision>.md`. Keep temporary renders in `build/`. Retain selected comparison views with the review if their rights permit sharing.

### Keep evidence separate from presentation

Read the cited work and identify the specimen, figure or measurement supporting the proposed change. Update [evidence.json](species/tyrannosaurus-rex/evidence.json) in the same revision as the corresponding model decision. Use a stable claim ID so the review can refer to it.

| Field | How to use it |
| --- | --- |
| `sources` at the file root | Give each reference a short key, full citation and HTTPS URL. Add the page, figure or specimen to the citation when useful. |
| `id` and `basis` | Use a unique ID and one of `observation`, `inference`, `hypothesis` or `artistic`. |
| `sources` on a claim | List keys from the root. Only an artistic choice may have no supporting source. |
| `claim` and `limit` | Say what the evidence supports and where it stops. |
| `decision` and `state` | Describe the modelling consequence and whether it is present, proposed or deferred. Record specialist review separately. |

For example, the `closed-mouth` claim concerns soft tissue covering teeth at rest. The chosen thickness of the margin remains a modelling decision. A successful animation test cannot resolve that uncertainty.

Track media rights separately in [CREDITS.md](CREDITS.md) and the species manifest. A study may support an interpretation without granting rights to redistribute its illustrations, scans or meshes.

### Review the change

Use the same pose, orientation, focal length, lighting and scale for each matched view. Run the full animations as well as the isolated study. Check the loop boundary, the tongue, contact points, seams and silhouette. Document unresolved defects even when a still image looks convincing.

Run `make test` after changing metadata or tools. For Blender work, also run `make blender-check study` and reopen the generated file. The [catalogue checks](tools/catalogue.py) verify file identity, embedded credits, model structure and citation references. The [Blender checks](tools/blender_rex.py) inspect packed images, named actions and the T. rex rig. Neither test establishes scientific accuracy.

Before sending a candidate to [HistEclipse](https://github.com/serroba/histeclipse), follow the [handoff procedure](docs/histeclipse.md). Record the reconstruction revision and parent viewer revision together. Keep the review notes with the source files.

## Add a species when its sources are ready

1. Start with the anatomical question, specimen list, rights, measurements, unknowns and a possible parent find. Keep early research under `docs/`. The catalogue attempts to validate every visible directory under `species/`.
2. Once an editable source and licensed reference are available, create `species/<genus-species>/` with the same layout as [T. rex](species/tyrannosaurus-rex/). Use a distinct species ID. Record the parent fossil ID separately because a single species can occur at multiple sites.
3. Use [manifest.json](species/tyrannosaurus-rex/manifest.json) as a structural example. Replace provenance, checksums, filenames, roles, scale, counts, motion names and viewer clips with observed values for this animal. Include a species README, evidence and attribution. Add the new asset paths, their author and licence to [REUSE.toml](REUSE.toml). CI rejects a source licence outside the [allow-list](CREDITS.md#licences) and any file without a declared licence.
4. The current checker expects a self-contained GLB with indexed triangles, embedded attribution, joint roles, the declared clips and a WebP poster. Extend the checker and tests for a different asset type. Keep animal-specific assumptions out of the shared checks.
5. Run `make test package` for the whole catalogue. Verify that the first animal’s reference bytes remain unchanged. Give a different rig its own Blender checks. The current Blender targets exercise T. rex only.

The initial assets fit ordinary Git. Revisit storage and backups before accumulating high-resolution scans and many binary versions. A local commit preserves history on this machine and provides no off-device backup.
