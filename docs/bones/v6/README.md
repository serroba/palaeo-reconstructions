# Bones V6 · The scanned tail now has 41 joints, one in front of each vertebra, measured from its bones and put midway between the centrum ends that face each other; built as an armature of 42 bones, the saved file agrees with those joints within 3.2 micrometres at 799 poses, and how far any joint could turn is not measured

28 December 2026 · One published scan of a hip and tail · Blender 5.2.3 LTS · Built under `build/`, no bone moved, nothing fitted, nothing published · Specialist review pending

[The joints](tail.json) · [The armature](rig.json) · [Bones V1: what the scan holds](../v1/README.md) · [Bones V2: the leg's armature, whose builder this uses](../v2/README.md) · [Tools others have published for this work](../../animal-reconstruction-tools.md)

**Question** — [Bones V1](../v1/README.md) counted the scanned hip and tail of one Tyrannosaurus: a hip part, 41 vertebrae and 37 chevrons, each a surface of its own. It ended by saying the tail has no joints, because nothing in the scan says where one vertebra turns on the next. Where does each tail vertebra turn on the one in front of it, and can the tail then be moved by the same reader and the same armature builder as the published leg?

**Result** — The tail has 41 joints, one in front of each of its 41 vertebrae. The first is between the hip part and the first vertebra behind it. Each joint is midway between the middles of the two centrum ends that face each other, which is the midpoint of the space between the centra: the place bone-only studies of vertebral joints put the centre a vertebra turns about when its ends are flat or hollow. Each joint has three axes of its own: along the tail there, up, and across.

The joints run 6.24 m along the joints from the first to the last, and the last vertebra reaches 3.4 cm more. The steps from one joint to the next shrink from 22.7 cm at the base to 4.6 cm near the tip. No bone is moved from where its authors articulated it, so the joints are where the scan's own articulation puts them.

Built as a Blender armature the tail has 42 bones turned by 123 numbers, three to a joint. The file was saved, opened again with scripts off and set to 799 poses. At each, every one of the 154,485 corners of its 79 meshes lay within 3.2 micrometres of where the joints put it.

What this does not give is how far a joint could turn. Each number is allowed 10° either way so that the armature can be tried. That allowance is not a range of motion, and the bends in the third picture and the film are not one either.

![The hip part and tail from the right side and from above, with a red ball at each of the 41 joints. The balls lie in the gaps between the centra, from under the hip part to the tip. In the view from above, joints 1 and 41 and every fifth between are numbered from the hip.](joints.webp)

![Eight vertebrae, numbers 1, 3, 6, 10, 16, 24, 32 and 41, each drawn alone twice: from in front with a red patch on the front end of its centrum, and from behind with a blue patch on the back end. The patches cover the round ends under the neural arch and not the processes. The front ends of vertebrae 6 and 10 have grey holes in the red where the hollow is steep.](ends.webp)

![The tail from above and from the right side, as it lies in grey, with every joint turned 1° one way in orange and the other way in blue. From above the tip swings 1.77 m to each side. From the side it drops 1.77 m and rises 1.78 m.](bent.webp)

## How the ends of a centrum are found

A scanned vertebra is one closed surface. Nothing in it says which part is the centrum. Its two ends are found by what they are: the largest patch of the bone's surface that faces along the tail, one towards the hip and one towards the tip. A triangle faces along the tail when its normal lies within 45° of the tail's direction, and a patch is triangles joined through shared corners. Processes that reach past an end face the same way but are smaller patches, and the sides of the bone face elsewhere.

Each end is found twice: first with the tail's direction taken from the bones on either side, then with it taken from the bone's own two ends as first found. The middle of an end is the middle of its patch with each triangle counted by its area. An end's radius is that of the disc that covers as much as its patch does seen along the way it faces: 11.1 cm at the front of the first vertebra, and 11.0 cm on the hip part where it faces that vertebra. On a vertebra the patch is never less than 55% of all that faces its way on the bone. On the hip part it is 13% of what faces the tail, because that part is one surface with the whole pelvis.

The second picture shows the patches on eight vertebrae. They were looked at on 24, the first twenty among them, and on each they cover the round ends of the centrum under the neural arch. A deeply hollow front end is not covered whole: where the hollow is steeper than 45° the patch has holes, as on vertebrae 6, 7, 10 and 11.

## The joints

Fourteen of the 41. The rest are in [the table](tail.json). Places are in metres, forward, up and to the animal's right, from the scan's own origin.

| Joint | Between | Centre | Gap between the middles | Nearest corners | Between the two ends | End behind lies aside | Bent down | Bent to the right |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | the hip part and vertebra 1 | 0.134, 0.175, 0.006 | 4.9 cm | 1.9 cm | 8.5° | 1.9 cm | none | none |
| 2 | vertebrae 1 and 2 | -0.065, 0.205, 0.018 | 5.9 cm | 3.3 cm | 2.9° | 2.8 cm | 6.2° | −3.8° |
| 3 | vertebrae 2 and 3 | -0.282, 0.222, 0.012 | 5.7 cm | 2.7 cm | 3.7° | 1.6 cm | 7.9° | −12.4° |
| 4 | vertebrae 3 and 4 | -0.497, 0.212, -0.013 | 5.2 cm | 2.5 cm | 6.3° | 1.4 cm | 3.3° | 7.5° |
| 5 | vertebrae 4 and 5 | -0.723, 0.196, -0.010 | 5.0 cm | 2.6 cm | 4.5° | 0.7 cm | −4.0° | −1.2° |
| 10 | vertebrae 9 and 10 | -1.730, 0.182, -0.023 | 4.4 cm | 1.1 cm | 0.1° | 1.1 cm | 1.1° | 6.1° |
| 12 | vertebrae 11 and 12 | -2.085, 0.168, -0.019 | 3.9 cm | 0.8 cm | 16.3° | 0.3 cm | −8.0° | −3.8° |
| 15 | vertebrae 14 and 15 | -2.681, 0.142, -0.028 | 3.3 cm | 1.4 cm | 2.4° | 1.4 cm | 4.4° | 2.2° |
| 20 | vertebrae 19 and 20 | -3.637, 0.082, -0.003 | 3.7 cm | 1.9 cm | 5.4° | 0.3 cm | −2.2° | 0.0° |
| 25 | vertebrae 24 and 25 | -4.481, 0.095, -0.005 | 2.2 cm | 1.1 cm | 5.8° | 0.4 cm | 1.6° | 1.3° |
| 30 | vertebrae 29 and 30 | -5.190, 0.123, -0.008 | 2.2 cm | 1.4 cm | 6.9° | 0.1 cm | 0.5° | 0.5° |
| 35 | vertebrae 34 and 35 | -5.724, 0.094, -0.011 | 1.4 cm | 0.9 cm | 7.1° | 0.5 cm | −1.1° | −3.0° |
| 40 | vertebrae 39 and 40 | -6.044, 0.076, -0.010 | 1.0 cm | 0.8 cm | 5.8° | 0.4 cm | −1.7° | −2.6° |
| 41 | vertebrae 40 and 41 | -6.090, 0.072, -0.012 | 1.0 cm | 0.7 cm | 9.4° | 0.5 cm | −1.1° | −2.1° |

**The gaps.** Behind the first vertebra the tail is 5.09 m of centra and 1.21 m of gaps, measured between the middles of ends, so the gaps are 19% of the tail. The widest is 5.9 cm at joint 2 and the narrowest 0.9 cm at joint 39, and the middle of the first vertebra's front end is 4.9 cm from the hip part's end. A gap is not a thickness of cartilage. The middle of a hollow end lies inside the hollow, so the middles of two ends are farther apart than the bones are. The nearest corners of two facing ends are from 0.6 cm to 3.3 cm apart. For comparison only: Taylor and Wedel (2013) give cartilage between the centra of necks as from 2.6% to 24% of the length of a centrum.

**How far the ends are from parallel and from in line.** The published rule this follows first sets each pair of vertebrae with their centra parallel and their zygapophyses overlapping as far as they go. Here nothing is moved, and the two ends at a joint are as the scan's authors articulated them: at most 16.3° at joint 12 from parallel and in the middle 5.8°. The table also gives how far the middle of the end behind lies to the side of the end in front, seen along the tail.

**How the tail is bent as it lies.** The bend at a joint is the turn from the line through the centrum in front to the line through the centrum behind. The largest are 8.0° at joint 12 up or down and 12.4° at joint 3 to a side, and in the middle 2.3° up or down and 1.2° to a side. These are read from lines through the middles of ends a few centimetres across, and a single bend is good to a few degrees at best: see the next section.

**The axes.** A joint's first axis runs along the tail towards the hip: as the first centrum runs for the first joint, and for each other as the lines through the two centra either side run, taken together. Its second is the scan's up made square to the first, and its third is square to both. A turn about the second swings the tip to a side, about the third drops or lifts it, and about the first twists the tail.

## How steady the answer is

One setting decides what counts as facing along the tail: 45°. Well outside it the ends change. With 30°, 11 of the 82 ends come out narrower by more than a fifth of their radius, and the front end of vertebra 10, which is hollow, comes out 0.38 as wide: a narrow angle leaves out the steep parts of a hollow. With 60°, 5 come out wider by more than a fifth, and the front end of vertebra 1 comes out 1.49 as wide: a wide angle lets a patch run on to what is beside the end. With 40° and with 50° no end is narrower or wider by a fifth. The answer was found again with those two and set beside the one used.

| Setting | A joint's centre moves at most | In the middle, of the radius | A joint's axis along the tail turns at most | In the middle | A bend changes at most | In the middle |
| --- | --- | --- | --- | --- | --- | --- |
| 40° | 0.3 cm, 9% of the radius, at joint 34 | 1.0% | 2.7° at joint 11 | 0.7° | 2.7° at joint 12 | 0.7° |
| 50° | 1.0 cm, 18% of the radius, at joint 37 | 1.5% | 4.9° at joint 6 | 0.6° | 6.1° at joint 36 | 0.7° |

No joint's centre moves by more than 18% of the radius of the smaller end at it, no axis turns by more than 4.9°, and no bend changes by more than 6.1°. The radius is that of the smaller of the two ends at the joint.

## The chevrons

Each of the 37 chevrons hangs under the joint whose centre its highest corner is nearest to: joints 2 to 38, one chevron to a joint and in order. In the armature a chevron is drawn with the vertebra behind its joint and moves with it. That is the vertebra Díez Díaz et al. (2025) fix a haemal arch to in their study of a sauropod's tail, in the model in which they hold it fixed. They note that in life a haemal arch is not fixed to a centrum, so which vertebra it follows as a joint turns is a choice.

## The armature

The joints were put in the form of the published leg's joint file: a segment to a bone, and a joint in front of each that carries its segment to the joint's centre and then turns it three ways about the joint's own axes. The reader of [Bones V1](../v1/README.md) poses it, and the planner and the builder of [Bones V2](../v2/README.md) make the armature. Until now the planner refused a joint whose axes are not its frame's own. A tail's joints follow the tail, so their axes are tilted. The planner now also takes a joint whose three axes are square to one another, and gives its bone those axes. The leg's plan is as it was: its four saved studies were built again and agree with their tables.

The armature is named `Tail`. It has 42 bones, the hip part and one to a vertebra, each hung from the one in front with its head at its joint. It carries 123 numbers, named `joint_<n>_side`, `joint_<n>_down` and `joint_<n>_twist`, in degrees, and 123 drivers hold the bones to them. With every number at nought the reader puts each corner where the scan has it, to the nanometre: giving the tail joints moved no bone. The last bone has no joint behind it. It runs back along its own joint's axis and ends 0.3 cm from the middle of the last vertebra's back end. Each number is held to 10° either way. Turning joint 1 alone by that much carries the tip 1.05 m to the animal's right, or 1.07 m down.

| Kind of pose | Poses | Farthest corner from the reader, micrometres |
| --- | --- | --- |
| At rest | 1 | 0.38 |
| One number at a time, at four values across its allowance | 492 | 3.2 |
| Every number at once, each drawn from its allowance | 60 | 2.6 |
| One number pushed 20° past an end of its allowance | 246 | 3.1 |

The saved file was opened again with scripts off for these 799 poses. Its 79 meshes are the hip part, 41 vertebrae and 37 chevrons.

## How it was checked

- **On a made-up tail.** A hip, seven vertebrae with hollow front ends and six chevrons were made with known ends, joined into one soup of triangles as a scan gives one, and read back through every step. The ends come back where they were made, a hollow end's middle a third of its depth inside, and the joints midway between them. The tests also see the largest patch taken and a process left, a straight row of bones read as not bent, a made bend read back in degrees, each turn carry the tip the way it is named, each joint turn its bone about its own centre and its own tilted axes, and the planned armature stand where the reader puts the model at 40 poses.
- **Where the bones are handed to the armature's tool.** The tests write the made-up tail's bones and joints as the study hands them over, read them back, and see that at rest no corner has moved, that a bone left unshifted is noticed, and that joints or an allowance other than the table's are refused. They also plan a chain that runs steeply to one side and see its bones square.
- **In Blender, on the made-up tail.** `just bones-tail-check` builds it, checks it, then spoils the saved file three ways and fails unless each fault shows where it should: a driver that turns a tenth too little, a chevron hung on the vertebra in front of its joint but still in place at rest, and a joint that does not stop at the end of its allowance.
- **On the scan.** `--verify` reads the archive again, only if it is the one of 7,402,316 bytes with sha256 `42c24966ad713bacccb65a9da64bd9ef5496c3654ecdaeada331725ba61fc645`, and fails unless the tables are the saved ones. The armature tool refuses bones and joints that are not the ones the joints' table holds.
- **By eye.** The three pictures and eight frames of the film were looked at, and the patches on 24 vertebrae.
- **The saved tables.** The tests read both tables and check that each joint is midway between the two ends its rows give, that every axis is square and follows the centra, that the sums are of the rows, that the armature has a bone at every joint, and that every row and figure on this page is what the tables hold.

## The technique and where it comes from

Three published studies of how vertebrae turn on one another, working from bones alone, put the centre of a joint between flat or hollow ends at the midpoint of the space between the centra. All three were read in full text.

- Jones, Brocklehurst and Pierce (2021), [doi:10.1093/iob/obab026](https://doi.org/10.1093/iob/obab026), describe a method for estimating how far a joint between two vertebrae can turn from digital bones. They set each pair with its zygapophyses overlapping as far as they go. For a cat, whose joints have a disc between flat ends, they put the centre of rotation at the middle of the space between the two centra, and they compared the method's answers with bending experiments on a cat and a tegu.
- Jones, Angielczyk and Pierce (2024), [doi:10.1098/rspb.2024.0820](https://doi.org/10.1098/rspb.2024.0820), apply it to fossils and state the rule for hollow and flat ends: the midpoint of the space between the adjacent centra.
- Díez Díaz and others (2025), [doi:10.1098/rsos.250851](https://doi.org/10.1098/rsos.250851), study the tail of a sauropod. They put the centre at the midpoint of the space between the vertebrae, saying they follow van Bijlert et al. in it, and fix each haemal arch to the vertebra behind it.

The scan's own paper, van Bijlert, van Soest and Schulp (2021), [doi:10.1098/rsos.201441](https://doi.org/10.1098/rsos.201441), was read for how its authors placed their axes. They used landmarks on the bones and the physical articulation of printed copies, and they say that past about the thirteenth tail vertebra the joints between the zygapophyses are no longer pronounced, which moves the axes down towards the centra by an amount that depends on whether the tail is bent up or down. Their supplementary figures, which show those axes, were not read. Taylor and Wedel (2013), [doi:10.1371/journal.pone.0078214](https://doi.org/10.1371/journal.pone.0078214), was read for the thickness of cartilage, which it gives for the necks of living and extinct animals.

What is this project's own and not from those studies: finding the ends as the largest patch that faces along the tail, taking the scan's articulation as it is and not setting the centra parallel first, and the choice of up.

## What was used

- The scan of van Bijlert, van Soest and Schulp (2021), [doi:10.6084/m9.figshare.14387081.v1](https://doi.org/10.6084/m9.figshare.14387081.v1): the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and figshare's record of the deposit. The archive is not in this repository.
- [Bones V1](../v1/README.md) for the sorting of the scan's surfaces into a hip part, vertebrae and chevrons, and for the reader of joint files.
- [Bones V2](../v2/README.md) for the planner and the builder of the armature and the check of the saved file.
- Blender 5.2.3 LTS, NumPy and SciPy.

## What was done

- `tools/bones/tail.py` finds the ends of a centrum, and `tools/bones/chain.py` puts a joint between them, reads a bend, and writes a chain of bones as a model for the reader.
- `tools/bones_tail.py` reads the scan and writes [the joints](tail.json).
- `tools/bones/rig.py` now plans a bone for a joint with tilted axes that are square to one another, and lets a bone with nothing hung from it be told which way to run. `tools/bones_rig.py` takes the armature's name and its notes as arguments.
- `tools/bones_tail_rig.py` builds the armature under `build/`, checks the saved file and writes [the armature's table](rig.json).
- `tools/bones_tail_view.py` draws the three pictures and a film of the bends, which is under `build/` and not in the repository.

## Limits

- **How far a joint could turn is not measured.** Nothing here tests where bones meet as a joint turns, and nothing stands for ligament, muscle or cartilage. The 10° allowance is for trying the armature. A twist is given to every joint because a joint has three axes, not because a tail is known to twist.
- **How far a joint turns before its bones stop it has since been measured.** [Bones V7](../v7/README.md) bends each of these joints by a published experiment. Its figures are not how far a tail bent either: see its limits.
- **A joint between flat or hollow ends has no one fixed centre.** The midpoint of the space is the published convention for a single one. The scan's own authors placed their axes from landmarks and printed bones. They say the near part of the tail has pronounced joints between its zygapophyses, and that past about the thirteenth vertebra the axes shift down towards the centra and move with the bend. Where their axes lie was not compared with the joints here, because their figures were not read.
- **No bone is moved.** The joints are those of the articulation the scan's authors chose, with ends up to 16.3° from parallel. Another articulation of the same bones would put them elsewhere.
- **An end is a patch chosen by one angle.** A joint's centre moves by up to 18% of the radius of an end with that angle, and a bend by up to 6.1°. Deeply hollow front ends are covered with holes. The last vertebrae have few triangles: the last has 39 corners in all.
- **The first joint is the least sure.** The hip part is one surface with the whole pelvis, and its end is a small part of what faces the tail on it. Which vertebra is the first of the tail is not known.
- **Up is the scan's up.** If the scan's articulation is rolled about its length, every joint's up and across are rolled with it.
- **Two specimens in one mesh.** Which bones are from BHI 3033 is not marked, so a joint may lie between bones of two animals.
- **The tail is not joined to the leg.** The leg of Bones V2 is of another specimen, and no scale between the two has been established.
- **Not reviewed by a specialist.**

## Reproduce

The archive is not in the repository. With `rsos201441_si_008.zip` as downloaded from the deposit:

```bash
just bones-tail rsos201441_si_008.zip --build build/bones/v6
```

```bash
just bones-tail-rig
```

```bash
just bones-tail-view --publish docs/bones/v6 --film
```

Each of the first two takes `--verify`, which writes nothing and fails unless the table is the saved one. With no archive:

```bash
just bones-tail-check
```

**Checks** — `just test` passes with nothing skipped, 1,943 tests, 62 of them new. 38 work on a made-up tail: they find its ends, put its joints, read its bends, pose its model, plan its armature, hand its bones over and run the whole study with each refusal. 22 read the two saved tables and assert every row and every figure that this page, its title, the readme, the roadmap and the first bones page state, that every link on this page leads to a file, and that the credits and the second bones page point here. 2 plan a made-up leg with a tilted joint. `just bones-tail` and `just bones-tail-rig` with `--verify` agree with the saved tables, and `just bones-tail-check` passes. After the planner was widened the leg's four saved studies were built again: `just bones-rig`, `just bones-stand-play`, `just bones-balance-play` and `just bones-step-play` with `--verify` agree with their tables, and `just bones-rig-check` and `just bones-stand-check` pass. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. Drawn again from the saved file, the three pictures are the saved ones pixel for pixel.

The study was then broken on purpose 122 ways, one at a time, in the tools, the tables and the pages. A first run missed 8, seven in the tools and one in this page's title. One was a real gap: nothing compared the armature at rest with the scan itself, so a bone left unshifted in its segment went unnoticed. The moving of bones into their segments and the reading of the handed-over file now sit where the tests reach them, the armature's table says how far the rest pose lies from the scan and where the last bone ends, a count that only repeated another figure was taken out of the joints' table, and a test was added for each of the rest. Of the 122 breaks 118 still apply, and the checks now fail on every one, and on 21 more made in the code that was moved or added. Continuous integration cannot run the `--verify` checks, because the archive is not in the repository. It is set to run `just bones-tail-check`. The saved file was opened only by scripts: nobody has yet played it in Blender's window.

Hip and tail adapted from the scan deposited by van Bijlert, van Soest and Schulp (2021), CC BY 4.0. The joints are measured by this project and are not its authors' axes. No endorsement by its authors, or by the authors of any work or program named on this page, is implied.
