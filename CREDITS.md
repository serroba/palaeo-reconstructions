# Asset provenance

Tyrannosaurus rex 3D model by [AnimalAnimator.com](https://animalanimator.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Artist and model page](https://animalanimator.com/free-3d-animated-t-rex-reference/) · [Original GLB](https://media.animalanimator.com/free-3d-animated-t-rex-reference/model/tyrannosaurus-rex-rigged-animated.glb) · [Checksums and source record](species/tyrannosaurus-rex/manifest.json)

The artist describes a combination of AI-assisted and manual work. The download was retrieved on 23 December 2026. Keep the author, links, licence and a notice of changes with copies and adaptations. No endorsement by the original artist is implied.

| Asset | Origin and modifications |
| --- | --- |
| `upstream/animalanimator.glb` | Original download, unchanged |
| `source/adult.blend` | Reimported from the original GLB with packed textures, preserved actions, idle timeline, framed viewport and credit note. This is our editable starting file. |
| `reference/tyrannosaurus.glb` | HistEclipse comparison asset. Resized WebP textures, added tangents and two skinned meshes reparented from an identity transform. Geometry, weights and animation keys retained. |
| `reference/tyrannosaurus.webp` | Lit head detail rendered from the web model |
| REX-03 lip study and review frames | Original model with paired scaly margins, reused skin textures, corrective shapes and isolated jaw poses. Same attribution and CC BY 4.0 licence as the source. |
| REX-03 v2 geometry and paired movies | Modified margins, head texture sampling and jaw-driven flex. Original idle and walk plus a custom opening sequence, matched lighting and camera. Same artist and CC BY 4.0 licence. |
| REX-08 marked views | Original model at three frames of the face loop with landmark marks drawn over it. Fixed camera and light. Same artist and CC BY 4.0 licence. |
| Export V1 candidate and stills | Face V6 exported to GLB. The jaw-driven lip shapes are stored as two morph targets keyed in each clip, and the textures are encoded again as WebP at the reference's sizes. The stills pair the reference with the candidate in Blender and in three.js. Same artist and CC BY 4.0 licence. |
| Generated jaw study | Isolated jaw rotations from idle and attack applied to a fixed pose in Blender |
| REX-03 v3 geometry and four-view movie | Fitted lip roots, vertex alpha, updated texture sampling and matching views of the original and three lip studies on the shared opening curve. Same artist and CC BY 4.0 licence. |
| REX-03 v4 Blender studio, stills and paired movie | Reconnected head geometry, integrated mouth, animated shape keys, new UVs, tone, camera and lights. Both views use the same modified eye shader and jaw study. Same artist and CC BY 4.0 licence. |
| REX-03 v5 studio and stills | Reshaped the existing snout and upper lip across three poses, narrowed the UV sample and revised the edge colour. Same artist and CC BY 4.0 licence. |
| REX-03 v6 studio and stills | Moved the lower attachment, reshaped the chin and gum return, and adjusted the edge tone and motion. Same artist and CC BY 4.0 licence. |
| REX-03 v7 studio and stills | Same geometry as v6. The original artist's surface normals are put back on the head wherever the skin was not reshaped. Same artist and CC BY 4.0 licence. |
| REX-03 Blender motion viewer | Paired movie, four-view movie and cover from the original geometry and V4–V6 studies. Shared lighting and opening motion, reframed and encoded for phone review. Same artist and CC BY 4.0 licence. |

The attribution above applies to the animal and its derivatives. Research articles are cited for evidence. No rights to reuse their illustrations, scans or data are claimed.

## Comparative anatomy research

[Alligator thigh comparison](docs/alligator-thigh.png) adapted from the bones, convex hull and body volume in Macaulay et al. (2023), [University of Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Blender rendering, hull face orientation, colours, lighting, labels and layout by this project. [Sources and measurements](docs/animal-reconstruction-tools.md).

The [alligator studies](docs/alligator-v7/README.md) use the same Macaulay et al. data under CC BY 4.0. Changes include alignment, mirroring, simplification, muscle reconstruction, animation, measurements and rendering. Each review records the methods and limitations.

The [Tyrannosaurus body estimate](docs/body-volume/tyrannosaurus/README.md) and its two drawings are adapted from the convex hulls in Dempsey (2025), Dinosaur Convex Hull Volumes, [Figshare 27283401, version 2](https://doi.org/10.6084/m9.figshare.27283401.v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as stated in the DataCite record for that DOI. The hulls belong to Dempsey, Cross, Maidment, Hutchinson & Bates (2025), [Biological Reviews](https://doi.org/10.1111/brv.70026). Changes include grouping the parts into body regions, taking multi-part regions apart, widening each hull to an estimated volume with ratios computed from the Macaulay et al. tables, projection to side and top views, slicing, and layout. The drawings also show contour lines and a volume profile of the AnimalAnimator.com adult, uniformly scaled. No hull file is redistributed. No endorsement by the authors is implied.

The [editable Tyrannosaurus body study](docs/body-volume/tyrannosaurus/envelope-v1/README.md) and its pictures are adapted from the same convex hulls in Dempsey (2025), [Figshare 27283401, version 2](https://doi.org/10.6084/m9.figshare.27283401.v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with ratios computed from the Macaulay et al. tables. Changes include grouping the parts into body regions, drawing a closed solid of rings round each region, widening each solid to an estimated volume, merging, measuring and rendering. The rule that widens the hulls of the hands and feet follows [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) by Pasha van Bijlert. No hull file is redistributed. No endorsement by the authors is implied.

The [refitted adult](species/tyrannosaurus-rex/reviews/refit-v1/README.md), its numbers and its pictures adapt two works. The model is the AnimalAnimator.com Tyrannosaurus credited above. Changes include stretching each segment of a copy along its bones to another skeleton's lengths, scaling the head, hands and toes, narrowing the neck, and moving the pelvis in copies of the clips. The lengths and the drawn bone solids are adapted from the convex hulls in Dempsey (2025), [Figshare 27283401, version 2](https://doi.org/10.6084/m9.figshare.27283401.v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as stated in the DataCite record for that DOI. Changes include measuring segments between hulls, placing each hull on the model's rig, mirroring the right limbs to the left and rendering. No hull file is redistributed. No endorsement by either author is implied.

The [second refit](species/tyrannosaurus-rex/reviews/refit-v2/README.md), its numbers and its pictures adapt the same two works in the same ways. Further changes to the model include one length factor for both sides, moving the hip and shoulder joints sideways, narrowing the trunk, neck and tail, thickening the thighs, narrowing the other limb segments, and turning the thigh and shank in copies of the clips. The volumes it is fitted towards use ratios computed from the Macaulay et al. tables, in the mix that [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) by Pasha van Bijlert ships as a preset. MuSkeMo was not run and none of its code is used. No endorsement by any of these authors is implied.

The [third refit](species/tyrannosaurus-rex/reviews/refit-v3/README.md), its numbers and its pictures adapt the same works in the same ways. Further changes to the model include moving the skin of the trunk, neck and limbs towards the published hulls of their bones and keeping each move as a shape key. Further changes to the hulls include joining those of the head, neck, trunk and tail into one closed surface. No hull file and no surface made from one is redistributed. No endorsement by any of these authors is implied.

The [fourth refit](species/tyrannosaurus-rex/reviews/refit-v4/README.md), its numbers and its pictures adapt the same works in the same ways. Further changes to the model include separate shape keys for the neck's, the trunk's and the tail's stretches of the body and for each thigh. Further changes to the hulls include joining both thigh bones' hulls to that closed surface. Counting a thigh with its hip follows the description in Bates, Manning, Hodgetts and Sellers (2009), [Estimating mass properties of dinosaurs using laser imaging and 3D computer modelling](https://doi.org/10.1371/journal.pone.0004532), *PLoS ONE* 4, e4532, read as text. None of their models, figures or tables is used. No hull file and no surface made from one is redistributed. No endorsement by any of these authors is implied.

The [fifth refit](species/tyrannosaurus-rex/reviews/refit-v5/README.md), its numbers and its pictures adapt the same works in the same ways. Further changes to the model include giving each thigh's shape key the skin beside that thigh and evening the moves of the thighs' keys and of the keys along the spine near the hips. The hulls and the surfaces made from them are the fourth refit's. It follows the same description in Bates et al. (2009), read as text, and notes the remark on where a thigh ends in Coatham, Sellers and Püschel (2021), [Convex hull estimation of mammalian body segment parameters](https://doi.org/10.1098/rsos.210836), *Royal Society Open Science* 8, 210836, also read as text. None of their models, figures or tables is used. No hull file and no surface made from one is redistributed. No endorsement by any of these authors is implied.

[Alligator V7](docs/alligator-v7/README.md) also uses hip and knee angles from Iijima, Munteanu, Elsey & Blob (2021), [Figshare 16669747](https://doi.org/10.6084/m9.figshare.16669747), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include averaging the trials of each size class, an interpretation of the angles' signs, conversion to another hip convention and application to a different animal's bones. The published table is not in this repository.

## Licences

| Material | Licence | Credit to keep |
| --- | --- | --- |
| Code in `tools/`, `tests/`, `.github/`, the `justfile` and the `Makefile`, plus review viewer HTML, CSS and JavaScript | [MIT](LICENSE) | The copyright notice in the licence file |
| Our writing, `manifest.json` and `evidence.json` records | [CC BY 4.0](LICENSE-CC-BY-4.0) | Palaeo Reconstructions, with a link to this repository |
| Our changes to a model, such as sculpting, rigging, studies and exports | [CC BY 4.0](LICENSE-CC-BY-4.0) | Palaeo Reconstructions, together with the original artist's credit above |
| Third-party models and media | The licence recorded for each asset above and in its manifest | The original author, source link, licence and a notice of changes |

A model we have edited therefore carries two credits: the original artist's and ours. Our licence covers only what we added. It does not replace or relax the terms of the source.

New source material must allow adaptation and redistribution. CC0 and CC BY sources fit this catalogue. Keep ShareAlike material as a separate asset, because anything built from it must take the same licence. Do not build on NonCommercial or NoDerivatives material. Record scans with other terms by specimen and link, without adding the files.

CI enforces both halves. The [catalogue check](tools/catalogue.py) rejects a species whose source licence is not on its allow-list. [REUSE.toml](REUSE.toml) maps every file to a licence and copyright holder, and `reuse lint` fails when a file has none. `LICENSES/` holds the copies that tool reads.
