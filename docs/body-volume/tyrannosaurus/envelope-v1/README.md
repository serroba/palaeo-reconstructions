# Tyrannosaurus · A body that can be reshaped round its bones

25 December 2026 · First editable body study · Base `263f710` · Roadmap milestone W · Specialist review pending

[Bones only](side-1-bones.png) · [Bird factors](side-2-bird.png) · [Crocodilian factors](side-3-crocodilian.png) · [The plan's numbers](envelope.json) · [What Blender measured](checked.json) · [The estimate this builds on](../README.md) · [Roadmap](../../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Result** — This study is a tool. It adds no evidence about how lean or bulky the animal was.

1. **A Blender file in which a body can be shaped outward from the bones.** It holds the published bone hulls of one Tyrannosaurus skeleton and one closed solid round each of the eleven body regions. A board under the animal shows the volume of every solid and of the whole body. Blender works the numbers out again whenever a solid changes.
2. **Three shapes to start from, at one camera.** Frame 1 is the solids drawn tight round the bones, 5.31 m³. Frames 2 and 3 widen each region to the estimate from bird factors, 8.64 m³, and from crocodilian factors, 10.12 m³. These are the figures of the [first estimate](../README.md), reached exactly.
3. **The solids follow the published hulls closely.** Round the bones alone they hold 0.6% more than the hulls. No corner of a hull lies more than 1.6 mm outside them.
4. **One new measurement.** The published method adds the regions up, and the widened regions pass through one another. Merged into one body the three shapes hold 5.23, 8.22 and 9.56 m³. That is 1.5%, 4.9% and 5.5% less than the sums.

The first estimate met the roadmap's stop condition: the method cannot tell a lean Tyrannosaurus from a bulky one. That still stands. A shape made in this file shows what a volume looks like on this skeleton. It is not a finding.

![Side view, bones only: grey bone hulls inside green solids, with the board of volumes underneath](side-1-bones.png)

![The same view with each region widened to the estimate from bird factors](side-2-bird.png)

![The same view with each region widened to the estimate from crocodilian factors](side-3-crocodilian.png)

The camera, scale and board are the same in all three. The grey shapes are the published hulls. Where grey shows on the outside, the solid is smaller than the bone inside it. That happens to the metatarsus with bird factors and slightly to the head with crocodilian factors, because those factors are below one.

Other views, without the board: from above at frames [1](above-1-bones.png), [2](above-2-bird.png) and [3](above-3-crocodilian.png), and three-quarter at frames [1](quarter-1-bones.png), [2](quarter-2-bird.png) and [3](quarter-3-crocodilian.png).

## Try it

Build the file with the command under [Reproduce](#reproduce), then run `just explore body`, or open `build/body-volume/tyrannosaurus/envelope-v1/tyrannosaurus-body-study.blend` in Blender 5.2.

- **Step through the shapes** — Press the Left and Right arrow keys to move between frames 1, 2 and 3. The row marked Now on the board follows.
- **Try a shape in between** — Click a solid. In the Properties panel open Object Data, the green triangle, and find Shape Keys. Drag the slider of Bird factors or Crocodilian factors.
- **Scale a whole solid** — Click a solid, press S, move the mouse and click. This is the simplest change and works on any frame.
- **Reshape by hand** — Click a solid. In the Shape Keys list click the shape of the frame you are on, so that the edit goes into the shape you are looking at. Press Tab. Hold Alt, or Option on a Mac, and click an edge that runs round the solid to pick one ring. Press S, move the mouse to make the ring wider or narrower, and click. Press Tab again to leave.

The rows under Now are fixed. They are the plan's own numbers, so a change can be read against the published hulls and the three starting shapes.

The two sides of a limb share one mesh, so a reshaped ring changes both. Scaling a whole solid changes that side alone. A limb column on the board is the solid of one side. Whole body adds every solid of both sides.

Changing the frame sets the sliders again. Save a shape of your own under another file name, because building the study again writes this file afresh. The file holds notes with the same instructions: open the Scripting tab and choose Study notes.

## What is in the file

| Collection | Holds |
| --- | --- |
| Bones · published hulls | The 20 published convex hulls in grey, with the limbs on both sides |
| Solids · one for each region | Eleven solids and seven mirrored copies for the limbs. Each has the shape keys Bones only, Bird factors and Crocodilian factors |
| Readout · worked out again whenever a solid changes | The board. The row Now is made of geometry nodes. The other rows are text |
| Published rule · bird factors, and · crocodilian factors | Hidden. The hulls widened one by one as the first estimate drew them, for comparison |
| Studio | Three cameras: side with the board, from above and three-quarter |

The readout needs no script. It works in a file opened with scripts switched off, which is how the build checks it.

## How a solid is made

**One solid for each region** — Each region is lofted on its own. A loft is a skin stretched through a row of rings. The head, neck, torso and tail are lofted along the body. Each limb segment is lofted down its length, since the skeleton stands with its legs straight under the hips. The solids are not joined into one skin. The factors of the published method relate one hull to one region, so one solid for each region keeps every number comparable with it.

**Rings that touch the bones** — At each station along a region, the ring is a polygon of 48 sides drawn round everything the bones reach there, each side touching the bones. The 48 directions are fixed for the whole region, so one ring joins to the next side by side. The directions are taken from the bones. A full turn is split into 48 equal parts, and in each part the side turns to face the way most of the hulls' face area in that part looks.

The turning matters. With 32 evenly turned sides the solids held 2.6% more than the hulls, and the tail 9.2% more. With 48 sides turned to the bones the excess is 0.6%, and 1.9% for the tail.

**Where the rings sit** — A ring sits at each end of every hull, then about 40 evenly spaced along the region, then wherever the straight skin between two rings would leave the bones by more than 0.02% of the region's length. Two rings are never closer than 0.01% of that length. A region ends up with 118 to 215 rings, 1,447 in all. Where two hulls of a region leave a gap along the body, the rings across the gap run straight from one to the other.

**Hands and feet** — The three hulls of the hand and the four of the foot spread apart, and one skin round them would hold mostly air. They stay separate hulls. Each is widened about its own centre, across the length of the hand or foot and not along it, which is the rule MuSkeMo publishes for widening a hull.

| Region | Lofted | Hulls | Rings | Published hulls, m³ | Solid round the bones, m³ | Larger by | Hull corners outside, mm at most |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | Along the body | 1 | 174 | 0.4604 | 0.4634 | 0.6% | 0.3 |
| Neck | Along the body | 2 | 179 | 0.2020 | 0.2033 | 0.7% | 0.4 |
| Torso | Along the body | 1 | 139 | 3.7420 | 3.7594 | 0.5% | 0.6 |
| Tail | Along the body | 4 | 118 | 0.3731 | 0.3801 | 1.9% | 1.6 |
| Upper arm | Down the limb | 1 | 170 | 0.0015 | 0.0015 | 0.3% | 0.1 |
| Forearm | Down the limb | 1 | 165 | 0.0007 | 0.0007 | 0.3% | 0.1 |
| Hand | Not lofted | 3 | | 0.0004 | 0.0004 | none | |
| Thigh | Down the limb | 1 | 150 | 0.1135 | 0.1141 | 0.5% | 0.2 |
| Shank | Down the limb | 1 | 137 | 0.0842 | 0.0846 | 0.5% | 0.2 |
| Metatarsus | Down the limb | 1 | 215 | 0.0371 | 0.0373 | 0.5% | 0.2 |
| Foot | Not lofted | 4 | | 0.0153 | 0.0153 | none | |
| Whole body, limbs twice | | 20 | 1,447 | 5.2830 | 5.3138 | 0.6% | 1.6 |

A limb row is one side.

## How a starting shape is made

Each region gets one number. Every ring of its solid is scaled by that number about the ring's own centre, and the solid keeps its length. The volume of such a solid goes with the square of the scale, so the scale is the square root of the wanted volume over the volume round the bones. Each solid then holds its region's estimate exactly.

| Region | Bird factors, m³ | Rings wider by | Crocodilian factors, m³ | Rings wider by |
| --- | ---: | ---: | ---: | ---: |
| Head | 0.4643 | 1.00× | 0.4506 | 0.99× |
| Neck | 0.6694 | 1.81× | 1.4659 | 2.69× |
| Torso | 5.1718 | 1.17× | 5.0804 | 1.16× |
| Tail | 1.0915 | 1.69× | 1.1694 | 1.75× |
| Upper arm | 0.0025 | 1.31× | 0.0052 | 1.89× |
| Forearm | 0.0011 | 1.26× | 0.0019 | 1.68× |
| Hand | 0.0004 | 1.05× | 0.0019 | 2.28× |
| Thigh | 0.4290 | 1.94× | 0.5444 | 2.18× |
| Shank | 0.1374 | 1.27× | 0.2586 | 1.75× |
| Metatarsus | 0.0282 | 0.87× | 0.1159 | 1.76× |
| Foot | 0.0241 | 1.25× | 0.0479 | 1.77× |
| Whole body, limbs twice | 8.6420 | | 10.1179 | |

The volumes are those of the [first estimate](../README.md#the-estimate), median ratio, with the factor applied to each published hull. Birds have no tail in the factor table, so the bird tail is borrowed from the crocodilians and lepidosaurs, as there.

Two scales are below one. With bird factors the metatarsus is narrower than its own bones, which then stand up to 26 mm outside the solid. With crocodilian factors the same happens to the head, by up to 7 mm. Both come from a factor below one, not from the drawing. The first estimate read them as signs of a factor used outside the animals it describes.

Scaling every ring about its own centre is a choice made here to reach a volume. It puts the added tissue evenly round the bones. A living animal does not: the muscles of a tail lie beside and below the bones, and those of a thigh mostly behind it. The file exists so that this choice can be changed by hand. It does not say how to change it.

## Counted twice where the regions cross

The readout adds the solids up. That is what the published method does, and its factors were fitted that way: each one relates a hull to the volume of one region of a scanned animal, and the regions of a living animal meet without crossing. The widened solids do cross, at the hips, the shoulders and along the neck and tail.

To measure how much, the build merges all 18 solids into one in the reopened file and measures that.

| Shape | Solids added up, m³ | Merged into one, m³ | Counted twice |
| --- | ---: | ---: | ---: |
| Bones only | 5.314 | 5.233 | 1.5% |
| Bird factors | 8.642 | 8.223 | 4.9% |
| Crocodilian factors | 10.118 | 9.562 | 5.5% |

The estimate is still the sum. The merged figure does not correct it. It says how far these drawn shapes are from a body that holds the estimate: about a twentieth of the volume sits where two solids overlap. A skin that held the whole estimate would have to be larger somewhere else. The merged figure is not on the board, because merging takes seconds and the board is meant to follow the hand.

## What was read before building

The project's rule is to look for an existing tool first.

| Source | What it does | Read here |
| --- | --- | --- |
| [Bates et al. 2009](https://doi.org/10.1371/journal.pone.0004532) | Lofts a skin in Maya through circles placed round a scanned skeleton. The authors set the outlines by judgement, with no geometric rule. They test the effect by changing circle diameters by −7.5%, +7.5% and +15% in the neck, chest, hips, tail and hind limb | Text |
| [Hutchinson et al. 2011](https://doi.org/10.1371/journal.pone.0026037) | Lofts hoops round skeletal landmarks, and makes a minimal and a maximal model by changing the radii of body segments by 20%. The maximal models are about 1.9 times as massive as the minimal ones. The authors write that "Subjectivity is unavoidable" in such models | Text |
| [Macaulay et al. 2023](https://doi.org/10.1038/s41467-023-37317-y) | One convex hull for each body segment and a factor for its volume. Nothing on the shape of a widened segment or on joining segments. A supplementary figure on where the segments are cut was not read | Text, through Europe PMC |
| [Allen et al. 2009](https://doi.org/10.1002/ar.20973), *The Anatomical Record* 292, 1442–1461, and Allen et al. 2013, *Nature* 497, 104–107 | Cited by the papers above for their modelling method | Not read. The publishers' pages refused automated reading |

No released program was found for the hoop-and-loft method of either Tyrannosaurus paper. This study puts two published ideas together: the hulls and factors of the volume method, and rings lofted round a skeleton. It adds one rule the papers leave to judgement, which is where a ring goes and how it is turned so that it touches the bones. That rule decides nothing about soft tissue.

## Checks

- **The plan** — [`test_envelope.py`](../../../../tests/test_envelope.py) has 40 tests on made-up shapes. They cover the volume and closure of a surface, a ring round a set of points, a cut through a hull, the turning of the sides, the loft round one hull and round several, scaling to a wanted volume, the made-up sample and the command itself.
- **The file** — The build saves the file, opens it again with scripts switched off and measures it. Every solid is a closed surface on every frame. Each holds the plan's volume to within 3 parts in 100 million. The readout shows the plan's numbers to within 6 parts in 10 million. Blender keeps coordinates in single precision, which is why they are not equal.
- **Changes by hand** — In the reopened file the build changes the thigh three ways and reads the board each time. Scaled as a whole solid by 1.1 one way and 1.2 another, it reads 0.1505 m³, and the whole body rises by that one side's share. With the bird slider half way it reads 0.2463 m³. With every point moved a tenth further from the solid's middle it reads 0.1518 m³. In those two the whole body moves by both sides' share. Put back, it reads 0.1141 m³ again. The largest difference from the expected figure is 5 parts in 10 million.
- **The merged volume** — Two of Blender's ways of merging solids, Exact and Manifold, are both run. A merged figure is kept only where they agree within 0.5%. Here they agree within 0.03%.
- **On every change to the repository** — `just body-check` builds the same file from a made-up skeleton that needs no download, and runs the same measurements. It is part of the Blender job in CI.

## The same command on two other skeletons

The project's aim is a workflow that carries to another animal. The command was run unchanged on the two other theropods of the same archive that were looked at earlier. Nothing from these runs is kept in the repository.

| Skeleton | Published hulls, m³ | Solids round the bones | Bird factors, added up and merged, m³ | Crocodilian factors, added up and merged, m³ |
| --- | ---: | ---: | ---: | ---: |
| Tyrannosaurus | 5.283 | 0.6% larger | 8.642 and 8.223 | 10.118 and 9.562 |
| Allosaurus | 0.760 | 0.6% larger | 1.257 and 1.204 | 1.455 and 1.386 |
| Velociraptor | 0.0081 | 0.1% larger | 0.0135 and 0.0131 | 0.0167 and 0.0162 |

Both files passed every check listed above. The Velociraptor file has three neck hulls and two tail hulls and spells one part differently, and it needed no change to the code. The worst region was again the tail of the Allosaurus, 2.2% larger than its hulls.

This tests the tool. The volumes for these two animals were not compared with any published figure and are not offered as estimates.


## What this does not show

- No specialist has reviewed any of it.
- A solid is not an outline of the animal. Every ring is convex and the skin runs straight between rings. There is no belly, throat, muscle bulge or skin fold, and the regions are not joined.
- It carries every limit of the [first estimate](../README.md#what-this-does-not-show): one composite skeleton, factors from animals of at most about 100 kg, and a range too wide to tell a lean body from a bulky one.
- The skeleton stands in the dataset's neutral pose, legs straight down. A walking or resting pose would move the solids and change how much they cross.
- The solids round the bones are 0.6% larger than the published hulls, and the tail 1.9%. The widened shapes are scaled to the estimates, so the excess does not reach them. It shows only in the row Bones only, beside the row Published hulls.
- The readout is right for a closed solid. Deleting a face or tearing a ring open makes the number meaningless, and the board does not warn of it.
- The board adds solids up. It does not show the merged volume, and it does not know when two solids cross.
- It shows volume, not mass. The densities and masses are in the first estimate.
- Hands and feet are not lofted.
- The published models compared here were not rebuilt. Their hoops and outlines are not in this file.
- Only Blender 5.2.3 was used.

## Reproduce

```bash
just body-study path/to/Theropods.zip path/to/scripts.zip
```

The two files are those named in the [first estimate](../README.md#what-was-used), and the command refuses either if its checksum differs. Planning needs NumPy, SciPy and trimesh. Building needs Blender 5.2 and takes about a minute. The command writes `plan.json`, `plan.npz` and the Blender file under `build/body-volume/tyrannosaurus/envelope-v1/`, which is not tracked, and `envelope.json`, `checked.json` and the nine pictures beside this page. No hull file is copied into the repository.

```bash
just body-check
```

This builds the made-up sample, sets up its film without drawing it, and needs only Blender.

```bash
just body-film
```

This films the built study as an MP4 a phone can play, under `build/body-volume/tyrannosaurus/envelope-v1/film/`. It holds each starting shape and blends from one to the next, widens the largest solid as a hand would, and turns the camera once round the animal. The two numbers on screen are the file's own live readout, and the command stops if they differ from the plan. A blend between two shapes is an illustration, and its caption says so. It needs ffmpeg and takes about eight minutes.

The code is [`envelope.py`](../../../../tools/bodyvolume/envelope.py) for the rings and lofts, [`surface.py`](../../../../tools/bodyvolume/surface.py) for volume and closure, [`study.py`](../../../../tools/bodyvolume/study.py) for the plan, [`sample.py`](../../../../tools/bodyvolume/sample.py) for the made-up skeleton, [`body_study.py`](../../../../tools/body_study.py) for the Blender file and [`body_film.py`](../../../../tools/body_film.py) for the film.

## Sources

- Bates, Manning, Hodgetts and Sellers (2009). [Estimating mass properties of dinosaurs using laser imaging and 3D computer modelling](https://doi.org/10.1371/journal.pone.0004532). *PLoS ONE* 4, e4532.
- Dempsey (2025). [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2). Figshare, version 2.
- Dempsey, Cross, Maidment, Hutchinson and Bates (2025). [New perspectives on body size and shape evolution in dinosaurs](https://doi.org/10.1111/brv.70026). *Biological Reviews* 100, 1829–1860.
- Hutchinson, Bates, Molnar, Allen and Makovicky (2011). [A computational analysis of limb and body dimensions in Tyrannosaurus rex with implications for locomotion, ontogeny, and growth](https://doi.org/10.1371/journal.pone.0026037). *PLoS ONE* 6, e26037.
- Macaulay et al. (2023). [Decoupling body shape and mass distribution in birds and their dinosaurian ancestors](https://doi.org/10.1038/s41467-023-37317-y). *Nature Communications* 14, 1575.
- van Bijlert. [MuSkeMo](https://github.com/PashavanBijlert/MuSkeMo) 0.9.86, for the rule that widens a hull. Described in the [MuSkeMo preprint](https://doi.org/10.1101/2024.12.10.627828).

Bone hulls adapted from Dempsey (2025), CC BY 4.0. Factors computed from Macaulay et al. (2023), CC BY 4.0. Rings, solids, readout, measurements, pictures and text by this project.
