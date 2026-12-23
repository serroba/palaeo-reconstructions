# T. rex skull and mandible sources

24 December 2026 · [Active issues](../ISSUES.md#skull-and-mandible) · [Anatomy milestone](../ROADMAP.md#4--reconstruct-one-anatomical-region) · [Adult reference](../species/tyrannosaurus-rex/README.md) · [HistEclipse handoff](histeclipse.md)

**First question** — Can the upper and lower teeth pass each other while both jaw joints stay seated inside the current head? The adult’s 84 animation controls cannot answer that. Keep the lipless adult and each face study available for comparison.

**Recommendation** — Inspect STAN first for a working Blender articulation. Pursue SUE for a fossil-based reference, with Wankel as an independent check. Choose one paired cranium and mandible for the first fit. No complete, openly reusable pair of original-fossil meshes has yet been verified in Blender. No new geometry has been incorporated into the project.

## STAN · BHI 3033 · first Blender candidate

Stephan Lautenschlager’s [2015 methods and figures](https://pmc.ncbi.nlm.nih.gov/articles/PMC4680622/) describe photogrammetry of a cast at the Sauriermuseum Aathal. The study imported separate cranium and mandible meshes into Blender 2.71, rotated the mandible at the jaw joint and tracked muscle lengths with cylinders. The geometry inherits choices made in preparing the cast. The cylinders represent paths, and the sweep tests possible gapes. Neither supplies complete muscle volumes or an observed range of motion.

- [Dryad archive](https://doi.org/10.5061/dryad.c75j9) · [S4 Blender setup example for Tyrannosaurus rex.blend](https://datadryad.org/downloads/file_stream/9096) · 28,708,284 bytes. The same archive has Allosaurus and Erlikosaurus examples for future comparison.
- [Dataset rights record](https://api.datacite.org/dois/10.5061/dryad.c75j9) lists [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Retain the citation and cast history. Check for any asset-specific notices before distribution.
- Verified the listing. [Dryad requires sign-in through ORCID](https://blog.datadryad.org/2026/12/18/bots-force-dryad-to-require-log-in-to-download-open-data/). The file was not opened. Check whether S4 actually includes the teeth, both joint surfaces and the separate meshes described in the paper. Open a copy with script auto-execution disabled.

## SUE and Wankel · paired research models

Andre Rowe’s [2024 Mendeley Data archive, version 1](https://doi.org/10.17632/7sshbwc6ms.1) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Rowe, link the source and licence and describe modifications when sharing derivatives. This licence covers the deposited material. Check terms separately for any earlier files obtained from researchers or museums.

| Adult | Recorded origin | Cranium and mandible in the [file list](https://data.mendeley.com/public-api/datasets/7sshbwc6ms/files?folder_id=root&version=1) |
| --- | --- | --- |
| SUE, FMNH PR 2081 | [Rowe & Rayfield, 2024, methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387897/) describe 748 CT slices, each 2 mm thick. | `Sue cranium.cae` and `Sue mandible.cae` |
| Wankel, MOR 555 | [Rowe’s thesis, chapter 3, fig. 3.4](https://research-information.bris.ac.uk/ws/portalfiles/portal/381361872/Final_Copy_2023_10_03_Rowe_A_PhD.pdf) identifies a surface scan and shows muscle attachment locations. | `WankelrexcraniumCAE.cae` and `Wankel mandible.cae` |

The archive contains Abaqus engineering projects prepared for stress analysis. Raw CT slices and Blender-ready surface meshes are absent from the listing. The public file list was accessible. Requests to sample the four binaries returned HTTP 403 here, so their contents remain unverified.

For SUE, seek the surfaces from before finite-element meshing, ideally STL or PLY in a shared coordinate system. Ask for units, scan and restoration notes, missing or substituted teeth, any scaling for the experiment and reuse terms. Alternatively, open the deposited projects in compatible Abaqus software and export exterior surfaces. Check for capped openings, smoothed teeth and artificial joins before measuring. [SUE’s skull was distorted during fossilisation](https://www.fieldmuseum.org/blog/how-well-do-you-know-sue). Keep corrections identifiable.

## Other useful references

- **Tooth rows** — Schwarz and Sattler’s [Berlin MB.R.91216 CT record](https://doi.org/10.7479/bkz4-3b42) covers both premaxillae, maxillae and dentaries, including functional and replacement teeth. Useful for distinguishing erupted crowns from teeth inside the bone. The jaw joints lie outside that set. The [metadata](https://api.datacite.org/dois/10.7479/bkz4-3b42) gives no licence and file access remains unverified.
- **Body proportions** — The Field Museum’s [SUE viewer](https://www.fieldmuseum.org/page/3d-model-tyrannosaurus-rex) uses a [scan of a full cast under CC BY-NC 4.0](https://fm-digital-assets.fieldmuseum.org/2609/561/2450144_sue_iiif_manifest.json). The mounted skull is a corrected cast. The [4.69 MB GLB](https://fm-digital-assets.fieldmuseum.org/2450/144/sue_3d_v4_color.glb) imported in Blender 5.2.3 with 11 generically named meshes and 93,701 triangles across the body. No labelled jaw. Keep it out of a general-purpose distribution unless the intended use is covered.
- **Visual comparison** — Naturalis provides a [low-resolution view of Trix](https://sketchfab.com/3d-models/schedel-van-t-rex-trix-skull-of-t-rex-trix-402a79a76d904c58aed004a3cded9173). The [model record](https://api.sketchfab.com/v3/models/402a79a76d904c58aed004a3cded9173) did not offer a download. Check the [Smithsonian usage conditions](https://www.si.edu/object/3d/tyrannosaurus-rex%3Ad8c62d28-4ebc-11ea-b77f-2e728ce88125) separately from Rowe’s Wankel files.

## First fit and acceptance checks

1. Preserve the original download separately. Record specimen, source, version, licence, file hash, units, repairs and which surfaces were measured, restored or inferred. Keep all unreviewed work in a separate Blender study under `build/`.
2. Check scale with an independent measurement between named landmarks on the same specimen. The current adult spans about one metre in file units. Record a single uniform scale and rigid transform for the pair. Avoid stretching the bones to match the skin.
3. Mark the paired quadrate and articular contacts, snout tip, mandibular symphysis, tooth rows and orbit margins. Test a hinge through the contacts as a first approximation. Record mismatches with the animation pivot and tooth positions before changing the exterior.
4. Compare front and side overlays at [face study frames 67, 92 and 151](../species/tyrannosaurus-rex/reviews/face-v6/README.md), then scrub the full opening. Check joint separation and tooth intersections between poses. Keep the original, bone overlay and revised face switchable. Record discrepancies in millimetres once calibrated.
5. Review the fit before sculpting. Bone constrains available space for gums and lips. Lip coverage, thickness and movement remain hypotheses. Keep both alternatives and label their evidence in the [review record](review-template.md).
