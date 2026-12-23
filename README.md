# Palaeo Reconstructions

Build evidence-led, editable reconstructions of prehistoric animals for interactive viewing. Start with one adult *Tyrannosaurus rex*. Keep the existing HistEclipse animal available for comparison as we change its anatomy, materials and motion.

[Roadmap](ROADMAP.md) · [T. rex project](species/tyrannosaurus-rex/README.md) · [First iteration](docs/first-iteration.md) · [HistEclipse handoff](docs/histeclipse.md)

![Head of the reference adult Tyrannosaurus rex](species/tyrannosaurus-rex/reference/tyrannosaurus.webp)

Reference by [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted for the web and rendered as a head detail. [Asset provenance and changes](CREDITS.md).

## Start here

Open [the Blender master](species/tyrannosaurus-rex/source/adult.blend) and press Space to play the idle. The file includes the original textures, a deformation rig and baked animations. The anatomical skeleton, individual muscles and revised lips are planned.

The first task is [REX-01](docs/first-iteration.md). Inspect the jaw in three matched poses before changing its shape. Use a branch for each revision and treat files in `build/` as disposable.

From the repository root, use Python 3.10+ and Make. Blender tasks were tested with Blender 5.2.3. No Python packages, network access or HistEclipse checkout are required.

| Command | Result |
| --- | --- |
| `make test` | Verify every species reference, then exercise the evidence and bundle checks |
| `make blender-check` | Open the T. rex master in background Blender and check the rig, clips and packed images |
| `make study` | Write `build/tyrannosaurus-rex/study.blend` for jaw inspection |
| `make seed` | Recreate a starting file from the upstream GLB at `build/tyrannosaurus-rex/seed.blend` |
| `make package` | Assemble a review copy of each existing web reference with credits, evidence and checksums |

For macOS without a Blender command on PATH, run `make study BLENDER=/Applications/Blender.app/Contents/MacOS/Blender`. Without Make, run `python3 tools/catalogue.py` and `python3 -m unittest discover -s tests`.

## What belongs where

- **upstream/** holds the unmodified download. Preserve the original bytes and record rights before use.
- **source/** holds the editable Blender master. Save changes deliberately. Git cannot merge competing sculpt edits.
- **reference/** holds the immutable comparison that the viewer already knows how to display.
- **manifest.json** records identity, scope, attribution, provenance, scale, expected rig and delivery constraints.
- **evidence.json** connects each interpretation to its basis, limits, decision and review state.
- **build/** contains generated studies and review bundles. The tools never deploy to HistEclipse.

## Adding a species

Start a directory under `species/<genus-species>/` when there is a licensed source and a research question. Use the T. rex manifest and evidence records as examples, replacing all specimen details, filenames, hashes, dimensions, roles and clips. The current catalogue checker supports self-contained indexed triangle GLBs with embedded credits, named animations and a WebP poster. Extend its contract with tests for a different asset type.

Keep species-specific Blender assumptions in their own scripts until a second animal needs the same behaviour. Reuse tools and evidence structure. Independently verify each animal’s proportions, joint ranges and covering.

The initial files fit ordinary Git. Before adding large scans, many binary revisions or multiple contributors, choose a storage and backup strategy for the masters. Keep generated files and incidental Blender backups out of history.
