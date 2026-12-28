# Bones V10 · Laid on the scanned hip with no change of size, the two ilia of the published leg model end 0.79 cm and 0.89 cm from it at the median, and the model's two hip joint centres land 0.378 m apart where the model has them 0.200 m apart

28 December 2026 · Two published deposits, of two animals · Bones laid on one another by a rule, nothing reshaped, nothing published · Specialist review pending

[The table](join.json) · [Bones V1: the two deposits](../v1/README.md) · [Bones V6: the scanned tail's joints](../v6/README.md) · [Bones V9: the tail set straight by a rule](../v9/README.md)

**Question** — [Bones V1](../v1/README.md) found that the two deposits each hold a hip, of two animals, and took no width from either. The leg model's two hip joint centres are 0.200 m apart and its femora pass through each other. The scan's hip has no joint marked on it. Do the model's hip bones fit the scanned hip, and where do the model's hip joints then fall on it?

**Result** — They fit closely at their own size, and the hip joints land almost twice as far apart as the model has them. Each of the model's two ilia was turned and shifted, and not changed in size, until it lay closest to its side of the scanned hip. Half of the right ilium's points end within 0.79 cm of the scanned hip and nine in ten within 2.95 cm. For the left ilium it is 0.89 cm and 2.92 cm. Carried along with their ilia, the model's two hip joint centres land 0.378 m apart, 17.2 cm to the right of the scanned hip's middle and 19.9 cm to its left, and neither of the model's femora then touches the scanned bone.

How far apart is better known than how far along. The left centre lands 7.0 cm further forward than the right one and 1.4 cm higher. On the right, 12 of the 135 startings end at the closest placing and 54 end at another, 3.1 cm away by where the hip centre goes, that is almost as close. So this gives a hip width to within a few centimetres, and a place along the hip that is no better known than those 7.0 cm.

These are the bones of two animals. A hip joint centre of one, carried to the hip of the other, is a place on that hip and not its joint.

![The scanned hip from the right side, from the front and from above, with the model's right ilium in blue and its left ilium in red laid on it, and a dark dot at each hip joint centre](laid.webp)

![The scanned hip and tail from the right side with the model's two legs hanging from it, the same from the front, and the model's own pelvis and legs from the front, with the distance between the hip joint centres marked on both: 0.38 m and 0.20 m](joined.webp)

A film of the joined bones turning once around is drawn under `build/` and is not in the repository.

## How one bone is laid on another

No point of the model's ilium is known to answer a point of the scanned hip, so the method is the one in general use where that is so, iterative closest point. 6,000 points are spread over the ilium, as many on each part as its area asks for. Each is matched to the nearest point of the scanned hip. The turn and shift that bring the matched pairs closest are found in one step, the points are matched again, and this is repeated until nothing moves at all. Only the closest eight tenths of the points are counted at each step, so that a part of the ilium that the scan lacks does not pull the fit. The ilium is never changed in size and never mirrored.

The scanned hip is taken as its 46,009 corners and 400,000 points spread over its surface. A point of the scan's own surface lies 0.15 cm from the nearest of them at the median, so nothing here can come closer than that.

The method ends near where it starts, which need not be the closest placing there is. Each ilium is therefore started from 135 placings: its middle set on the middle of its side of the hip, shifted by −20, −10, 0, 10 and 20 cm along the body, by −10, 0 and 10 cm up and by −10, 0 and 10 cm across, and rolled by −20°, 0° and 20° about the length of the body. The closest ending is taken. Two endings are counted as the same when they carry the hip joint centre to within 1 cm of each other.

## How close they lie

| | Right ilium | Left ilium |
| --- | --- | --- |
| Turned, from the frame the first study placed the model in | 5.7° | 8.4° |
| The eight tenths counted, root mean square | 0.80 cm | 0.91 cm |
| All the points, at the median | 0.79 cm | 0.89 cm |
| Nine in ten within | 2.95 cm | 2.92 cm |
| The farthest point | 12 cm | 11 cm |
| Startings that end at the closest placing, of 135 | 12 | 86 |

Every one of the 270 startings settled. The model's left ilium is its right one mirrored: laid on each other, no corner is more than 0.0002 mm off.

## Where the hip joints land

In the scan's frame, with x forward, y up and z to the animal's right, the right hip centre lands at (0.657, 0.120, 0.174) m and the left one at (0.727, 0.134, −0.197) m. They are 0.378 m apart. The scanned hip part is 0.626 m wide.

Neither centre lies inside the scanned bone. The right one is 7.9 cm from the nearest point of the scanned hip and the left one 14.0 cm. In the model each is 13.0 cm and 13.7 cm from its own ilium. The two pairs are not of the same thing, since the scanned hip holds the vertebrae of the hip as well as the ilia and the model has none.

Each femur was carried with its ilium. None of the 2,502 corners of either lies inside the scanned hip. The right femur comes within 2.2 cm of it and the left within 6.3 cm, where in the model each comes within 5.7 cm and 7.3 cm of its own ilium.

The two sides do not agree. The left centre is 7.0 cm further forward than the right one, 1.4 cm higher and 2.8 cm further from the middle. Part of this is the model's: its left hip centre is 2.4 cm from where its right one would be if the centres were mirrored as the ilia are. Whether the rest is the scanned hip, whose two sides need not be alike after burial and restoration, or the fit, is not known.

## How sure the placing is

**Where the startings end.** On the left, 86 of the 135 startings end at the closest placing, and the next ending is more than twice as far from the scanned hip, 1.9 cm for the points counted. On the right only 12 end at the closest placing, where 0.80 cm is left for the points counted. 54 end at a second placing where 0.83 cm is left, which carries the hip centre 3.1 cm from the first. Nothing here chooses between the two but that small difference.

**With one thing changed.** Each fit was started again from its ending with one thing changed.

| Changed | The right centre moves | The left centre moves |
| --- | --- | --- |
| Six tenths of the points counted | 0.4 cm | 0.1 cm |
| All of the points counted | 3.9 cm | 2.5 cm |
| Other points spread over the ilium | 0.2 cm | 0.1 cm |
| The size left free | 1.8 cm | 2.3 cm |

**The size.** Left free, the size comes to 0.94 on the right and 0.89 on the left. These are no measures of the bones. A smaller bone can always lie closer when only the closest share of its points is counted, and the two sides give two sizes for one bone and its mirror.

## The legs hung on the scanned hip

The ilia are turned 14° from each other when each is laid on its own side, since the model's two ilia lean in towards each other until they cross. Carried whole with its own ilium, each leg would lean out with it, and the two feet would stand 1.15 m apart where the model has them 0.160 m apart. That is the lean of the model's ilia and no way a leg was held.

So the joined bones are written another way. Both legs are turned alike, by the turn midway between the two ilia's, which is 1.5°, and each is then shifted to put its hip joint centre where its ilium carried it. The feet are then 0.34 m apart, and the two femora, which pass through each other in the model, are 8.2 cm apart at the nearest. The legs hang as the model has them with every coordinate at zero, which is no stance.

With `--build` the tool writes every bone in the scan's frame under `build/`: the scan's hip and tail as they are, each ilium as it was laid, and each leg hung this way. The scan holds no pubis and no ischium, and the model's are left out.

## How it was checked

- **The arithmetic.** `tools/bones/fit.py` holds the placing, the points spread over a surface, the turn and shift that bring matched points closest, the fit, the many startings and their endings, and the test of whether a point is inside a surface. It is tried on a made-up lump with no two sides alike: a patch of the lump's own surface is put out by a known turn and shift, and the fit must bring it back.
- **The tool.** `tools/bones_hip_join.py` is tried on a made-up hip whose two sides are each the other mirrored. Each made-up ilium is one side of it, moved into a frame of its own with a joint centre, a femur and a foot fixed to it, and the tool must carry each centre back to where it belongs.
- **Against the first study.** On the deposits the tool stops unless the hip and the two ilia have the numbers of corners [Bones V1](../v1/README.md)'s table holds.
- **By eye.** The two pictures, four frames of the film, and six slices across the scanned hip with the laid ilia drawn in them, outside the tools.
- **The saved table.** The tests read it and check it against the first study's table and against every figure this page states.

## The technique and where it comes from

- Besl and McKay (1992), [doi:10.1109/34.121791](https://doi.org/10.1109/34.121791), for iterative closest point.
- Umeyama (1991), [doi:10.1109/34.88573](https://doi.org/10.1109/34.88573), for the turn, shift and size that bring matched points closest.
- Chetverikov, Stepanov and Krsek (2005), [doi:10.1016/j.imavis.2004.05.007](https://doi.org/10.1016/j.imavis.2004.05.007), for counting only the closest share of the points.
- Jacobson, Kavan and Sorkine-Hornung (2013), [doi:10.1145/2461912.2461916](https://doi.org/10.1145/2461912.2461916), for the winding number that says whether a point is inside a surface.
- None of the four was read for this study. The record of each was found, and the methods are followed as they are generally stated.
- No published way of joining the bones of two specimens at a hip was read, and how the model's authors placed its hip joint centres was not read either: the record of their paper could not be fetched.

## What was used

- The model of Hutchinson, Delp, Anderson and Blemker (2017), [doi:10.6084/m9.figshare.4982492.v1](https://doi.org/10.6084/m9.figshare.4982492.v1): the pelvis and hind legs of MOR 555, with a joint file. CC BY 4.0 by the record of its DOI. Its figshare record and its readme state no licence.
- The scan of van Bijlert, van Soest and Schulp (2021), [doi:10.6084/m9.figshare.14387081.v1](https://doi.org/10.6084/m9.figshare.14387081.v1): the hip and tail of RGM.792000, in which its readme says missing elements were supplemented with scans of BHI 3033. The mesh does not mark which. CC BY 4.0 by both the record of its DOI and its figshare record.
- [Bones V1](../v1/README.md) for the bones of both deposits placed in one frame, and for the model's joint centres.
- NumPy and SciPy, and Blender 5.2.3 LTS for the pictures.

## What was done

- `tools/bones/fit.py` holds the arithmetic of laying one bone on another.
- `tools/bones_hip_join.py` lays the two ilia, carries the centres and writes [the table](join.json). With `--build` it also writes every bone in the scan's frame. It needs no Blender.
- `tools/bones_hip_join_view.py` draws the two pictures, and with `--film` films the joined bones turning once around. The film is under `build/` and not in the repository.

## Limits

- **Two animals.** The legs are of MOR 555 and the hip and tail of RGM.792000, with elements of BHI 3033 that the mesh does not mark. Nothing here says that the two were alike beyond how close the two ilia lie.
- **Close is not the same.** How far a point is from the nearest point of another bone is small for any sheet laid on a sheet. It does not say that the outlines of the two ilia agree, and the farthest points are 12 cm and 11 cm off.
- **Nothing checks a centre against a socket.** The scanned hip has no joint marked, the scan holds no femur, and no shape was fitted to the socket's roof. The centres are the model's, and how its authors placed them was not read. [Bones V13](../v13/README.md) has since fitted spheres to the roofs of the scanned hip's sockets and set the carried centres against them.
- **The two sides disagree by 7.0 cm along the body**, and on the right two placings 3.1 cm apart are almost equally close.
- **The share counted is a choice.** With all the points counted the centres move 3.9 cm and 2.5 cm.
- **The scanned hip is one surface.** Its ilia are not parted from its vertebrae, so each ilium is laid on the whole of it.
- **How the legs hang is no stance.** Turning both legs alike is this study's own choice, made so that the lean of the model's ilia is not taken for a pose.
- **No pubis and no ischium** in the joined bones.
- **The leg deposit's licence.** The record of its DOI gives CC BY 4.0 and its figshare record states none, as [Bones V1](../v1/README.md) found.
- **Found by a rule, and nobody who knows these bones has looked.**
- **Not reviewed by a specialist.**

## Reproduce

Neither archive is in the repository. With the bones written by `just bones "path/to/Hutchinson Trex SIMM 2005-2013.zip" path/to/rsos201441_si_008.zip --build build/bones/v1`, as [Bones V1](../v1/README.md) gives it:

```bash
just bones-hip-join --build build/bones/v10
```

```bash
just bones-hip-join-view --publish docs/bones/v10 --film
```

The first took seven minutes on the machine it was written on and needs no Blender. `just bones-hip-join --verify` writes nothing and fails unless the table is the saved one.

**Checks** — `just test` passes with nothing skipped, 2,265 tests, 65 of them new. 25 try the arithmetic on a made-up lump: a patch of its surface put out by a known turn and shift and laid back, a tenth of a patch lifted off and not allowed to pull, the size left free, the startings, the endings and the test of what is inside. 17 run the tool on a made-up hip whose ilia, centres, femora and feet are placed by known turns and shifts. 23 read the saved table and assert it against the first study's table and against every row and figure that this page, its title, the readme, the roadmap and the credits state. `just bones-hip-join --verify` laid both ilia on the deposits again from all 270 startings and agrees with the saved table. To see what these checks would miss, the two tools, the table, the page and the lists were spoiled 188 ways, one at a time. 180 were noticed by the tests at first and eight were not: two refusals that were still made but for another reason, the distance that tells two endings apart, the order of the shifts and the rolls of the startings, a femur's nearest corner taken for its farthest against each of the two bones, and the feet taken for the hip centres. Tests were added for those, and all 188 are noticed now. Then each of the 131 numbers above this paragraph was changed in turn. 123 were noticed at first and eight were not: the model's own distance where the question states it, the two figures in a picture's description, two specimen numbers and the licence in the limits, and the years in an archive's name. Tests were added for those, and all 131 are noticed now. Outside the tools, from the saved turn and shift alone and with other points, 40,000 on each ilium and 2,000,000 on the scanned hip, the ilia lie 0.79 cm and 0.90 cm from the hip at the median, nine in ten of their points within 3.00 cm and 2.88 cm, and the centres are 0.378 m apart. The two pictures were drawn again by `just bones-hip-join-view` and came out the same to the byte. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass, and `just blender-check study` passes. The new tests were read for the two things that have failed on the Linux machine that runs the checks: none asks for two sums made in different orders to be identical, or for which of two tied values is taken. The bounds the tests on the made-up hip ask for were compared with the figures the code gives there, and none that was looked at is past six tenths of its bound. They have not run on that machine. Of the four works the method follows only the records were found, and the leg model's paper could not be fetched. Nobody has opened the joined bones in Blender's window, and nobody who knows these bones has looked at any of this.
