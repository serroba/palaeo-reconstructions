# Reusing whole-animal reconstruction tools

24 December 2026 · [Roadmap](../ROADMAP.md) · [Skull sources](tyrannosaurus-skull-sources.md) · [Evidence workflow](../CONTRIBUTING.md)

**Recommendation for evaluation** — Start with MuSkeMo in Blender and test it against known animals. Keep reconstruction, simulation and the phone viewer separate. We found demonstrated workflows for bones, movement and bulk. None of the reviewed projects established a single reproducible route from incomplete fossil evidence to a validated, lifelike, textured animal across body plans.

## Where to start

[Bishop et al., How to build a dinosaur](https://doi.org/10.1017/pab.2020.46) is the closest scientific blueprint. The authors worked through fossil capture, digital articulation, soft tissue volume, muscle reconstruction and a running stance simulation for Coelophysis. Their [Dryad deposit](https://doi.org/10.5061/dryad.73n5tb2v9) lists OpenSim models and MATLAB code. Borrow the reasoning and checks. The original workflow uses Maya and MATLAB in places. The downloadable contents were not tested here.

| Job | Existing work to evaluate | Boundary |
| --- | --- | --- |
| CT data and landmarks | [3D Slicer and SlicerMorph](https://github.com/SlicerMorph/SlicerMorph) for segmentation, measurement and transfer of landmarks | Inspect every transferred landmark against the specimen, particularly damaged or absent bones. |
| Articulation, muscle paths, joint mechanics, segment volume and inertia | [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) in Blender, then [OpenSim](https://github.com/opensim-org/opensim-core) when a mechanics question warrants it | [Release 0.9.86](https://github.com/PashavanBijlert/MuSkeMo/releases/tag/v0.9.86---Blender-5.2-support-and-new-features) supports Blender 5.2 LTS. Its included manual has bird, non-avian sauropsid and mixed volume presets from Macaulay et al. Segment naming, axes and symmetry matter. Estimated volume leaves many possible contours. |
| Detailed muscle form | [Herbst et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9399692/) and [MyoGenerator](https://github.com/evaherbst/MyoGenerator) turn painted attachments into muscle meshes | The artist supplies the attachments. The original lists Blender 2.91–2.93. [Remix](https://github.com/MiguelDLM/MyoGeneratorRemix) reports testing on 4.4.3. Verify in isolation before adopting either. |
| T. rex locomotion | [Sellers et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5518979/) supply simulation inputs in supplements 4 and 5. They used a laser scan of BHI 3033, the individual also represented by the Dryad skull cast. | Fifteen rigid segments include an aggregated trunk and hinge joints. The study shows GaitSym2016. MuSkeMo targets GaitSym 2019 and loads geometry separately. XML access returned 403 here. Verify compatibility and mesh availability before reuse. |
| Comparative movement and presentation | [Mesozoic Labs](https://github.com/kuds/mesozoic-labs) has MuJoCo animals and Blender skin tooling. [Houdini](https://www.sidefx.com/docs/houdini/muscles/overview) offers commercial muscle and tissue simulation. | [Mesozoic Labs’ T. rex](https://mesozoiclabs.com/docs/models/tyrannosaurus_rex/anatomical) is a scaled simulation with estimated proportions. Neither proves a particular fossil reconstruction. |

Other approaches answer different questions. [SAM 3D Animal](https://georgehux.com/SAM3D-Animal-project-page/) reconstructs visible animals from photographs using a learned shape model. [Axiom-Dinosaur](https://github.com/Zierax/Axiom-Dinosaur) proposes genus-based estimates and explicitly describes its calculations as experimental and unreviewed. Neither is a suitable reference for missing soft tissues on its own.

## What actually opened in Blender

### Living anatomy

[Macaulay et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10033513/) provide [bones, convex hulls and segmented body volumes for 50 living taxa](https://datacat.liverpool.ac.uk/2164/). A convex hull is the smallest convex solid enclosing the selected bones. Think of a taut wrapping around the femur. Its volume gives a starting measurement for the thigh.

![CT-derived alligator femur, convex hull and measured thigh at a common scale](alligator-thigh.png)

Adapted from Macaulay et al. (2023), [University of Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rendered in Blender with new materials, labels, lighting and a shared orthographic view. The hull winding was reversed for display. The cuts at the joint are segment boundaries.

I imported six OBJ files in Blender 5.2.3 using the default OBJ axes and no rescaling. Each archive path below starts inside the species folder. In Blender, import each file as one mesh, inspect its local bounding box and use BMesh to count non-manifold edges and compute signed volumes of the closed surfaces.

- [Alligator](https://datacat.liverpool.ac.uk/2164/33/Alligator.zip) — `Bones/RFemur.obj`, `ConvexHulls/RFemur_hull.obj`, `BodyVolumes/RFemur_Skin_C.obj`. The absolute hull and thigh volumes were 11,161.39 and 74,838.59 cubic file units. This individual’s segmented thigh occupied about **6.71 times** the hull volume. This ratio is descriptive for the supplied files. Never use it as a T. rex multiplier.
- [Chicken](https://datacat.liverpool.ac.uk/2164/6/Chicken.zip) — `Bones/Femur.obj`, `ConvexHulls/RFemur_hull.obj`, `BodyVolumes/RFemur_Skin.obj`. The hull lies far outside the bone’s coordinate range. Establish the original transform and laterality before overlay. In both species the hull had negative signed volume and the body segment positive. The bone meshes had 55 and 46 non-manifold edges respectively. Preserve the originals and investigate before repairing.
- [Emu](https://datacat.liverpool.ac.uk/2164/10/Emu.zip) — the archive index lists femur and hull files, but I could not identify a corresponding thigh surface. Verify completeness per region.

### Extinct anatomy

[Dempsey et al.](https://doi.org/10.1111/brv.70026) share [Dinosaur Convex Hull Volumes, version 2](https://doi.org/10.6084/m9.figshare.27283401.v2). The [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.27283401.v2) specifies CC BY 4.0. Check the [published correction](https://doi.org/10.1002/brv.70118) when comparing versions. The [theropod ZIP](https://ndownloader.figshare.com/files/60447527) matched the archive checksum. These OBJ files imported with missing material library warnings. Geometry was readable.

| File | Mesh objects | What a reusable importer must handle |
| --- | ---: | --- |
| Tyrannosaurus.obj | 16 | A head hull, two neck and four tail segments, trunk and one set of limb segments. No separate mandible. |
| Allosaurus.obj | 16 | Same segment names as Tyrannosaurus. Confirm scales independently. |
| Velociraptor.obj | 15 | Three neck and two tail segments. The file spells Forearm as Forearn. |

These are envelopes of skeletal regions. They cannot supply individual bones, detailed skin or a joint rig. Count paired parts explicitly before estimating whole-body volume. Check any visual asset licence separately from the software. No add-ons were installed, simulation files executed or source meshes incorporated into the project.

## Proposed first experiment

1. Reproduce the published hull volumes for a bird and a crocodilian. Record scale, sides, orientation, missing parts and any repairs. Check MuSkeMo’s presets against a hand calculation.
2. Test prediction separately. Exclude the test species from the data used to fit any equation, or obtain independent scans. Hide the outer surfaces until estimates are frozen. An animal used to derive a preset can test reproduction but cannot independently validate that preset.
3. Compare volume error, centre displacement and surface distances for thigh, trunk and tail separately. Include a plain hull baseline. Record which contours remain unconstrained even if volume agrees.
4. Transfer the tested workflow to Tyrannosaurus and a second theropod. Show more than one plausible body contour. Keep the skeleton, muscle paths, body estimates and visible skin independently switchable in Blender. Deliver lightweight, attributed alternatives to HistEclipse only after review.

Our contribution should be a repeatable link between species-specific evidence, reversible anatomical choices, checked motion and a viewer that makes uncertainty easy to see. Defer a custom biomechanics solver, generic anatomy generator and new simulation engine.
