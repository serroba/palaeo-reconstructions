# Working on Palaeo Reconstructions

Read [the roadmap](ROADMAP.md), [contributor workflow](CONTRIBUTING.md) and the active species notes first. Keep the current comparison reproducible.

- Preserve files in upstream/ and reference/. Generate experiments and bundles under build/.
- Keep research claims, artistic choices, licence details and changes traceable. State uncertainty in terms a visitor can understand.
- Compare anatomical changes in matched views and in motion. Treat rig bones as animation controls.
- Run make test after catalogue or tool changes. For Blender changes also run make blender-check and make study. Open the resulting study and confirm the intended change.
- Keep site-specific code in the parent [HistEclipse repository](https://github.com/serroba/histeclipse). Follow [the handoff guide](docs/histeclipse.md) and the [parent navigation principle](https://github.com/serroba/histeclipse/blob/main/docs/navigation.md#guiding-principle) when preparing a candidate for phone review.
- Check which parent worktree contains the viewer before testing. Record local changes alongside the commit so another contributor can identify the build.
