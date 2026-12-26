# HistEclipse integration

[Parent repository](https://github.com/serroba/histeclipse) · [Site](https://histeclipse.limits.world/) · [Navigation principle](https://github.com/serroba/histeclipse/blob/main/docs/navigation.md#guiding-principle) · [Find stories and pictures](https://github.com/serroba/histeclipse/blob/main/docs/find-stories.md) · [T. rex master](../species/tyrannosaurus-rex/README.md)

**The connection is a reviewed file handoff.** Palaeo Reconstructions keeps the master, original assets, interpretation history and review bundles. HistEclipse controls what readers see, where a fossil appears, the camera, accessibility, loading and publication. The browser loads static assets from HistEclipse. It has no runtime dependency on this checkout.

## Find the right version

As of 23 December 2026, the Hell Creek record is present in the parent’s tracked sources. The 3D viewer we tested lives in a local HistEclipse worktree based on `6cc57d8e` with uncommitted changes. That commit alone cannot reproduce the viewer. A fresh checkout or the public site may only show the fossil.

**Snapshot, 24 December 2026** — That worktree's uncommitted work, viewer included, is also recorded in the parent repository as one commit under `refs/snapshots/codex-1678a495-2026-12-24`. The commit sits on no branch. It has not been pushed or reviewed. The worktree, its index and its HEAD were left as they were, and the snapshot matched every working file when it was taken. It leaves out `.codex-attachments` and `.pnpm-store`. A proper commit of the viewer is still the parent project's to make.

These parent links pin the recorded fossil context to [the inspected revision](https://github.com/serroba/histeclipse/tree/902efc2217daaed83dd9f368f62db7cd8033ed52).

- [Growing up Tyrannosaurus](https://github.com/serroba/histeclipse/blob/902efc2217daaed83dd9f368f62db7cd8033ed52/src/features/dinosaurs/cretaceousFinds.ts#L184-L214) describes the two juvenile specimens and the limits of the age and location data. The 69.1 Ma point represents the stage midpoint. Carter County, Montana is an approximate locality.
- [Fossil figure and credit](https://github.com/serroba/histeclipse/blob/902efc2217daaed83dd9f368f62db7cd8033ed52/src/features/dinosaurs/figures.ts#L148-L155) identifies the thin section of BMRP 2002.4.1. Its figure credit and licence are separate from [the adult model’s attribution](../CREDITS.md).

To locate a local viewer, run this from any directory. Adjust the parent checkout path if necessary.

```sh
git -C "$HOME/projects/histeclipse" worktree list --porcelain |
  sed -n 's/^worktree //p' |
  while IFS= read -r tree; do
    if test -f "$tree/src/features/dinosaurs/tyrannosaurus.ts"; then
      printf '%s\n' "$tree"
    fi
  done
```

Set `HISTECLIPSE` to the matching path printed above. If there are several matches, check the model and the branch before choosing one. No matches means the listed worktrees lack this viewer entry point. Copying the GLB alone cannot create the marker or controls.

```sh
export HISTECLIPSE="/absolute/path/to/the/viewer/worktree"
git -C "$HISTECLIPSE" rev-parse HEAD
git -C "$HISTECLIPSE" status --short --branch
```

## Follow one tap through the parent code

All paths below are relative to the HistEclipse worktree. The stable find ID is `tyrannosaurus-hell-creek-juveniles`. The globe pick adds the prefix `dinosaur:`. Our species ID `tyrannosaurus-rex` describes the model and can be associated with more than one find in future.

| Reader action | Parent files | What to inspect |
| --- | --- | --- |
| Locate the find | `public/data/dinosaurs.json`, `src/features/dinosaurs/cretaceousFinds.ts` | Plotted age, location, evidence and specimen identity |
| Tap **Tyrannosaurus · 3D** | `src/features/dinosaurs/marksLayer.ts`, `view.ts` in the same folder | Marker text and which card gets a reconstruction |
| Open the fossil | `src/features/findStory.ts`, `src/ui/markerCard.ts`, `src/ui/fossilReader.ts` | Pause deep time, preserve the reading position and keep the same sheet |
| Tap **See T. rex in 3D** | `src/features/dinosaurs/tyrannosaurus.ts` | Poster, 6 MB label, credit, asset URL, lazy load, cancellation and retry |
| Rotate, walk or zoom | `src/features/dinosaurs/livingAnimal.ts`, `tyrannosaurus.css` in the same folder | Three.js scene, framing, clips, touch, reduced motion and cleanup |
| Return to evidence or Earth | `src/ui/fossilReader.ts`, `src/ui/markerCard.css` | Focus, scroll offset, sheet layout, escape and close |
| Check regression coverage | `e2e/dinosaurs.spec.ts`, `src/ui/markerCard.dom.test.ts` | Entry, retry, reduced motion, keyboard use and return journey |

## Verify the current handoff

Run from the Palaeo Reconstructions root after setting `HISTECLIPSE`. The following reads the parent files without changing them. Both comparisons should be silent for reference 0.1.0. A difference merits investigation before replacing anything.

```sh
just test package
bundle="build/tyrannosaurus-rex/reference-0.1.0"
assets="${HISTECLIPSE:?Set HISTECLIPSE to the viewer worktree}/public/models/dinosaurs"
cmp "$bundle/tyrannosaurus.glb" "$assets/tyrannosaurus.glb"
cmp "$bundle/tyrannosaurus.webp" "$assets/tyrannosaurus.webp"
```

The two files above are the assets used by the prototype. The generated `bundle.json` lists the viewer clips and SHA-256 digests. Keep `CREDITS.txt` and `evidence.json` with the review. The viewer currently defines its own credit and specimen caveat in TypeScript. Updating the JSON here does not update the visible wording there.

### What must survive a new export

- **Coordinates.** The reference GLB faces +Z and is about one unit long. The viewer rotates it −90° about Y and multiplies the display scale by six. Its head and whole-body camera targets are fixed. A change in origin, axis, jaw position or size can put the face outside the close-up. Recheck both angles and ground contact. This display transform cannot establish body length in metres.
- **Motion.** Keep `01_Idle` and `02_Walk` or update the parent mapping and tests together. The public controls omit run and attack. Test an entire loop and the transition in both directions.
- **Textures and cost.** Keep the GLB self-contained. The reference uses `EXT_texture_webp` and the parent’s image-element loader under `vite.csp.ts`. Test with the parent preview policy. The reference is 6,047,200 bytes. The proposed default ceiling is 10,000,000 bytes. Refresh the poster and visible size if they change.
- **Interpretation.** Display the author, licence link, changes and scope. Keep the adult comparison distinct from the two debated juveniles. Explain which anatomical feature changed and what remains uncertain.

## Preview and test

Use the [parent setup instructions](https://github.com/serroba/histeclipse#development) for dependencies. From a prepared checkout, run the local production preview in one terminal.

```sh
cd "${HISTECLIPSE:?Set HISTECLIPSE first}"
pnpm build && pnpm preview --host 127.0.0.1 --port 5254 --strictPort
```

Open [Hell Creek on this computer](http://127.0.0.1:5254/?ma=69.1&scale=all&layers=dinosaurs&cam=52,-79,2.4). If port 5254 is already serving the intended build, use that server. Run the browser tests in a second terminal with the same checkout and Playwright browsers installed.

```sh
cd "${HISTECLIPSE:?Set HISTECLIPSE first}"
BASE_URL=http://127.0.0.1:5254/ pnpm exec playwright test e2e/dinosaurs.spec.ts --project=desktop --project=mobile
```

**Physical phone.** The loopback address above points to the device opening the URL. For a local review on trusted Wi-Fi, bind the built preview to the computer’s Wi-Fi IPv4 address for the session. On macOS, if Wi-Fi is on `en0`, use the following from the prepared parent checkout.

```sh
wifi_ip=$(ipconfig getifaddr en0) &&
  test -n "$wifi_ip" &&
  printf 'http://%s:5255/?ma=69.1&scale=all&layers=dinosaurs&cam=52,-79,2.4\n' "$wifi_ip" &&
  pnpm preview --host "$wifi_ip" --port 5255 --strictPort
```

Open the printed URL on the phone. Other devices that can reach that address may also access this build, including any generated source maps. Stop the server with Ctrl+C after review. If Wi-Fi uses another interface, substitute its name. If the page fails to load, check the network, device isolation and firewall before diagnosing the model.

### Acceptance on a phone

1. Open **Tyrannosaurus · 3D**. Check the location, time, fossil image and credit. Opening the fossil alone should make zero GLB requests.
2. Open the animal. Record transfer size, time to the first usable frame and interaction responsiveness. Try one-finger rotation, pinch, head detail, pause, idle and walk.
3. Choose **Fossil evidence**. Check focus and reading position. Try **Back to globe** from the evidence and directly from the animal. Compare camera, layers and time with the starting state.
4. Repeat in portrait and landscape. Check reduced motion, retry after a failed request, leaving during loading and several reopenings. Record device results separately from emulation.
5. Once revision comparison exists, switch at a fixed camera angle and playback phase. Load the alternative only on request.

## Deliver or roll back a candidate

`just candidate` exports the face V6 study as a web candidate under `build/`. `just candidate-check` reopens it and compares it with the study and the reference. The [first export](../species/tyrannosaurus-rex/reviews/export-v1/README.md) records what survived and what did not. `just package` still copies the original reference. Never use that output as proof that Blender edits reached the browser.

**Trial in a scratch copy, 24 December 2026** — A candidate can be tried without writing to the parent. Export the snapshot named above with `git archive` into a scratch folder and copy the worktree's built `dist/` beside it. Replace `dist/models/dinosaurs/tyrannosaurus.glb` with the candidate and serve the folder with `vite preview`. Do not build or run the development server there, because the parent's build step downloads a file from the network. Candidate 0.2.0 was tried this way at desktop size and as a 375 × 812 touch phone. It made no model request before the tap and one after it. It played idle and walk, switched between the whole animal and the head, and returned to the globe at the same address, with no console errors. The size label still read 6 MB and the credit did not name the change, because both are fixed in the parent's source. This was not the parent's own checkout and not a phone.

**Second trial, 26 December 2026** — The [refitted adult's export](../species/tyrannosaurus-rex/reviews/refit-export-v1/README.md) was tried in the same scratch copy. The copy's `node_modules` pointed into the worktree it was made from and no longer resolved, so its built `dist/` was served with Python's `http.server` on 127.0.0.1 in place of `vite preview`. At desktop size and as a 375 × 812 touch phone the viewer made one model request after the tap, played idle and walk and switched between the whole animal and the head, with nothing in the console. The head view shows the refitted head whole and off-centre, because that camera is fixed where the artist's head is. The reference was put back afterwards. This was not the parent's own checkout and not a phone.

**Third trial, 27 December 2026** — The [tenth refit's export](../species/tyrannosaurus-rex/reviews/refit-export-v2/README.md) was tried the same way, its `dist/` served with Python's `http.server`. At desktop size and as a 375 × 812 touch phone the viewer showed the animal after the tap, played idle and walk and showed the head, with nothing in the console, and the file it was served was the candidate by its SHA-256. How many times it asked for the model was not counted and the way back to the globe was not walked. The reference was put back afterwards and checked by its SHA-256. This was not the parent's own checkout and not a phone.

**Fourth trial, 27 December 2026** — The [file keyed where its motion needs a key](../species/tyrannosaurus-rex/reviews/export-keys-v1/README.md) was tried the same way. It is the tenth refit's animal with 17,943 keys where the third trial's file had 26,231, and each of its moving values keeps moments of its own. At desktop size and as a 375 × 812 touch phone the viewer made no model request before the tap and one after it, showed the animal, played idle and walk, showed the head and returned to the globe at the same address, with nothing in the console. The file it was served was the candidate by its SHA-256. The reference was put back afterwards and checked by its SHA-256. How far the viewer's drawing is from the study's was not measured. This was not the parent's own checkout and not a phone.

**Fifth trial, 27 December 2026** — The [twelfth refit's export](../species/tyrannosaurus-rex/reviews/refit-export-v3/README.md) was tried the same way. It is the animal with the wider flanks, written by the export itself with 17,938 keys in 6,027,084 bytes, each moving value with moments of its own. At desktop size and as a 375 × 812 touch phone the viewer made no model request before the tap and one after it, showed the animal, played the walk, went back to standing when asked, showed the head and returned to the globe at the same address, with nothing in the console. The file it was served was the candidate by its SHA-256, taken at desktop size. The reference was put back afterwards and checked by its SHA-256. How far the viewer's drawing is from the study's was not measured. This was not the parent's own checkout and not a phone.

1. Give the candidate a distinct version and file paths. Record its source commit, evidence, scale, attribution, checksums and deviations in a [review record](review-template.md).
2. In a separate parent change, add the candidate and matching poster beside the prior pair. Update the asset selection, caption, size and credits together. Retain the old pair for rollback.
3. Record the parent commit and any local differences, then run the browser and phone checks. A candidate under review stays local until release is approved.
4. If the candidate fails, point the parent back to the previous pair and restore that revision’s labels and credits. Rebuild, verify both served files and repeat the journey. Preserve the failed revision and reason in the review notes.
