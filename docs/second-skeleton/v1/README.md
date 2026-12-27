# Other skeletons V1 · Given another theropod's hulls and nothing else changed, the refit chain stops within its first four steps on all sixteen, for six reasons, and two of them are faults the Tyrannosaurus has too, small enough there to pass

27 December 2026 · The licensed adult and seventeen published skeletons · Blender 5.2.3 · Run under `build/`, nothing published · Specialist review pending

[The control's table](tyrannosaurus.json) · [Gorgosaurus's table](gorgosaurus.json) · [Why the first refit's neck comes out long on Suchomimus](neck-suchomimus.json) · [Why the second refit stops on Gorgosaurus](why-gorgosaurus.json) · [The same two readings of the Tyrannosaurus](neck-tyrannosaurus.json), [and](why-tyrannosaurus.json) · [First refit: lengths](../../../species/tyrannosaurus-rex/reviews/refit-v1/README.md) · [Second refit: widths and feet](../../../species/tyrannosaurus-rex/reviews/refit-v2/README.md) · [Ninth refit, where the control stops](../../../species/tyrannosaurus-rex/reviews/refit-v9/README.md) · [The by-direction rule it reads](../../body-volume/direction-v3/README.md) · [The Tyrannosaurus's body from its hulls](../../body-volume/tyrannosaurus/README.md) · [Roadmap](../../../ROADMAP.md#w--estimate-a-body-from-its-bones)

**Question** — Thirteen refits fitted a copy of the licensed adult to one published skeleton, the Tyrannosaurus of Dempsey (2025). Each tool was written for that animal and checked on it alone. The project means the work to be a foundation that another species can stand on, and no other animal had been tried. The archive the Tyrannosaurus's hulls came from holds sixteen other theropods. Given another animal's hulls and nothing else changed, with no tool edited and no setting touched, how far down the chain does it get, and what stops it?

**Result** — None of the sixteen gets past the fourth of the chain's sixteen steps. Five pass the first refit and stop in the second. Nine stop in the first refit. One stops where its lengths are read and one where its body is estimated. The Tyrannosaurus, passed down the same way as a control, passes eleven steps and after each comes out with every number its review saved. At the twelfth it stops as well: the ninth refit reads a measurement that an earlier study made of one study file, and takes no other file, though the one built again has every number of the first. Six different things stop the others. Two are animals the readers do not know. One is the first refit's stated limit. Three are checks the tools make of their own work, which held on the Tyrannosaurus and do not hold on another animal. Two of those three were looked into, and each is a fault of one kind: the tool takes as fixed something its own refit moves. The first refit solves the neck as if the shoulder kept its place along the neck's bones. The second lays the trunk's bones towards a middle of the shoulders which it then moves. The Tyrannosaurus has both. Its neck is 0.02% off for the first. For the second its trunk's hull is set 6.3 mm from where the fit held it, and it passed because the one distance the check compares changed by 0.2 mm.

1. **Sixteen animals, none past the fourth step.** The chain is two readers and fourteen Blender tools: the body estimated from the hulls, the lengths read from them, the thirteen refits and the motion check. Each step was run as its own process with the flags its `just` recipe gives it, reading what the step before left for that animal. The estimate ran on 15 of the 16 animals, the lengths on 14, the first refit on 5 and the second refit on none. The twelve steps after it were never reached.
2. **The control comes out as saved for eleven steps.** The Tyrannosaurus was passed down the same driver. The first eleven steps pass, from the estimate to the eighth refit, and after each the table the step left is the table saved beside that step's review page: 36,113 numbers, words and truths, each the same as written, with no number let off for being close. So the driver hands each tool the files its recipe hands it, and the stops in the first four steps are the animals' and not the driver's. What is left out of that comparison is named under [the control](#the-control-step-by-step).
3. **Two animals the readers do not know.** The sailbacked Acrocanthosaurus has three sails, `NeckSail`, `TorsoSail` and `TailSail`, and the estimate has no body region for a part of those names. It says so of the first and stops. Yixianornis has ten parts and no tail among them, and the reader of lengths stops with a bare `KeyError: 'Tail'` and no words of its own.
4. **Four animals are beyond the first refit's stated limit.** The first refit will not make a segment more than four times as long or less than a quarter as long. Anzu's hand would be scaled 7.26 times, Velociraptor's 6.29, Microraptor's 5.59 and Archaeopteryx's upper arm 4.2. The adult's arms are a tyrannosaur's, and these are long-armed animals. The tool says which segment and by how much. This is the limit doing what it is for.
5. **Five necks come out 2.5% to 4.0% long, all by one fixed length.** After its refit the first refit measures every length again and stops if one is more than 0.5% from the skeleton's. On Suchomimus the neck is 4.02% long, on Staurikosaurus 3.45%, on Coelophysis 3.35%, on Struthiomimus 2.97% and on Nothronychus 2.50%. The tool's own `measure` was watched to see why. It reads the neck along the line of the back's joints, from the place on that line nearest the shoulders' middle to the head, and it solves one factor for the neck's bones as if that place kept its distance along them. On the artist's animal that place lies 0.04045 file units along the neck's bones, on the second of them. The two bones are almost equally near: it is 0.0664 file units from the second on the artist's animal, and 0.0668 from the first in the five that stop. As the bones are stretched the second moves away, and somewhere between 1.09 and 1.20 times the first becomes the nearer. In the five that stop the bones are stretched 1.20 to 1.78 times, and the place is on the first neck bone, 0.03435 file units along, in all five alike. The bones themselves come out as long as solved, so the neck reads long by the 0.0061 file units between the two places: 1.0 cm to 6.9 cm in these animals' own metres. One fixed length is a smaller share of a longer neck, which is why the longest of the five misses least. The six that pass are stretched 0.89 to 1.09 times. There the place stays on the second bone and moves by 0.00002 file units at most, and that is the whole of the 0.02% by which the Tyrannosaurus's own neck is off.
6. **Two stop where a bone is turned by a hundred-thousandth.** The second refit replants the feet in each clip and then checks that no bone outside the legs has been turned. It allows a difference of 1e-05 in any entry of a bone's axes. In the run clip the humpbacked Acrocanthosaurus differs by 1.0e-05 and Dilophosaurus by 1.1e-05. This one was not looked into.
7. **Three stop where the trunk's bones are not where the fit held them.** The second refit narrows the trunk until its skin holds the published hull of its bones no worse than before. At the end it sets that hull on the fitted rig and checks one number against the fit: how far the hull's farthest corner stands out of the skin, which must agree within 1 mm. On Gorgosaurus the two differ by 3.6 mm, on Sinraptor by 2.6 mm and on Allosaurus by 1.2 mm.
8. **The cause is in the artist's rig: its shoulders do not mirror each other.** The middle of the two shoulder joints lies one thousandth of a file unit to one side of the rig's own mid-plane, which is 10.8 mm at the Tyrannosaurus's size. The middle of the hips lies on the plane. The second refit brings the shoulders to between 0.41 and 0.55 times as far apart, about the mid-plane, so their middle moves towards the plane by 2.8 mm to 6.1 mm. The trunk's hull is laid from the hips' middle towards the shoulders' middle. It therefore turns about the hip, by 0.12° to 0.16°, and its corners move by up to 3.0 mm to 7.8 mm. The fit holds the trunk's width by the hull as it lay before the shoulders moved. The rig carries it as it lies after. In all six animals that reach this check the middle moved by what that arithmetic foretells, to within a thousandth of a millimetre.
9. **The Tyrannosaurus has the fault and passed by where its farthest corner lies.** Its hull moves 6.3 mm, more than Gorgosaurus's 5.8 mm. But the check compares one corner's distance and not the hull's place, and for the Tyrannosaurus that distance is 127.8 mm as fitted and 127.6 mm as set: 0.2 mm apart. The humpbacked Acrocanthosaurus passes the same way with a hull moved 7.8 mm, and Dilophosaurus with 0.8 mm of the 1 mm used. The second refit's own note says the two middles "stay where they are". That holds for the hips. So every refit from the second on stands on a trunk whose width was held by a hull up to 6.3 mm from where the page shows it. That is under one per cent of the 0.67 m the trunk's bones are wide to one side at their widest. It is small, and it is not fixed here.
10. **The Tyrannosaurus itself stops at the twelfth step, and the chain is a step short.** The ninth refit brings the belly down to a rule learned from three living animals. It reads the rule from the third by-direction study's numbers, and from the same file that study's measurement of the trunk in the eighth refit's study. It then checks by checksum that the study it is given is the very file that was measured. The control's eighth refit has every one of the saved table's 12,661 entries, and its file is not the file that was measured: the ninth refit takes its checksum, finds it is not the one the by-direction numbers record, and stops in about a second. The measurement is made by `rex_skins.py`, which reads the skins out of a study, and `bodyvolume/direction_rule.py`, which learns the rule from the scans of three living animals and sets the study beside it. Neither is among the sixteen, and this study did not run them. So the last five steps were not run again, and what was drawn here as a chain of sixteen has a measuring study between the eighth refit and the ninth.
11. **What carries, and what has not been tried.** The estimate and the reader of lengths take any animal whose parts they have names for. The first refit takes an animal whose arms are near a tyrannosaur's in proportion and whose neck's bones need stretching less than about 1.1 times: five of sixteen. Nothing after the second refit has run on any animal but the one it was written for, and the last five steps have not run a second time on that one. One thing there is known from reading and not from running: the last tool's last check opens the twelfth refit's saved table of the Tyrannosaurus whatever animal it is given, so it would compare another animal with that one.

![The licensed adult above, and below a copy with Gorgosaurus's lengths: the artist's Tyrannosaurus skin, widths and joint angles on another animal's lengths](gorgosaurus-side.webp)

![The same with the skin a ghost and Gorgosaurus's published bone hulls set on each rig](gorgosaurus-side-bones.webp)

The lower animal is what the first refit makes of Gorgosaurus. For the same trunk as the artist's animal the skeleton asks for shanks 1.09 and 1.10 times as long and metatarsi 0.77 and 0.76 times, so legs 0.95 and 0.96 times as long from hip to ankle, a tail 1.08 times as long, forearms 0.50 and 0.58 times and hands 1.48 and 1.60 times. The two sides differ because the artist's do. The head is scaled until it is as small as still holds the skull's hull. Everything else is the artist's Tyrannosaurus. It is a test of the tool and not a reconstruction of Gorgosaurus.

## Where each animal stops

Sorted by how far each got. The words are the tool's own last line.

| Animal | Snout to tail tip | Steps passed, of 16 | Stops in | What the tool says |
| --- | ---: | ---: | --- | --- |
| Tyrannosaurus, the control | 11.52 m | 11 | the ninth refit | `docs/body-volume/direction-v3/results.json measured another study than adult-knees.blend` |
| Acrocanthosaurus (humpbacked) | 11.51 m | 3 | the second refit | `in 03_Run a bone outside the legs is turned 1.0e-05 from the original's` |
| Allosaurus | 7.27 m | 3 | the second refit | `the Torso's bones stand 0.0050 m out as fitted and 0.0062 m as set on the rig` |
| Dilophosaurus | 5.75 m | 3 | the second refit | `in 03_Run a bone outside the legs is turned 1.1e-05 from the original's` |
| Gorgosaurus | 9.35 m | 3 | the second refit | `the Torso's bones stand 0.0933 m out as fitted and 0.0897 m as set on the rig` |
| Sinraptor | 8.71 m | 3 | the second refit | `the Torso's bones stand 0.0712 m out as fitted and 0.0686 m as set on the rig` |
| Anzu | 3.27 m | 2 | the first refit | `the hand.L would be scaled 7.26 times` |
| Archaeopteryx | 0.42 m | 2 | the first refit | `the upper_arm.L would be scaled 4.2 times` |
| Coelophysis | 2.52 m | 2 | the first refit | `the neck is +3.35% off the skeleton's after the refit` |
| Microraptor | 0.75 m | 2 | the first refit | `the hand.L would be scaled 5.59 times` |
| Nothronychus | 4.45 m | 2 | the first refit | `the neck is +2.50% off the skeleton's after the refit` |
| Staurikosaurus | 2.18 m | 2 | the first refit | `the neck is +3.45% off the skeleton's after the refit` |
| Struthiomimus | 5.23 m | 2 | the first refit | `the neck is +2.97% off the skeleton's after the refit` |
| Suchomimus | 12.25 m | 2 | the first refit | `the neck is +4.02% off the skeleton's after the refit` |
| Velociraptor | 1.78 m | 2 | the first refit | `the hand.L would be scaled 6.29 times` |
| Yixianornis | not read | 1 | the reader of lengths | `KeyError: 'Tail'` |
| Acrocanthosaurus (sailbacked) | not read | 0 | the estimate | `no region is known for the part 'NeckSail'` |

A length is the one `bodyvolume/lengths.py` reads from the hulls, which err long by a few per cent. Each animal's whole record is beside this page under its own name, as [`gorgosaurus.json`](gorgosaurus.json).

## The six reasons

| What stops the chain | Where | Animals | Kind |
| --- | --- | ---: | --- |
| A part the estimate has no region for | the estimate | 1 | an animal the reader does not know |
| No tail hull | the reader of lengths | 1 | an animal the reader does not know |
| A segment scaled more than four times | the first refit | 4 | the tool's stated limit |
| The neck more than 0.5% from the skeleton's after the refit | the first refit | 5 | a check of the tool's own work |
| A bone outside the legs turned by more than 1e-05 | the second refit | 2 | a check of the tool's own work |
| The trunk's hull more than 1 mm from where the fit held it, by its farthest corner | the second refit | 3 | a check of the tool's own work |

An animal stopped by one check never reached the checks after it. The three stopped at the trunk's hull were not tested for a turned bone, which comes later in the same tool. What stops the control is a seventh thing and is not the animal's: it is the chain's, and is set out under [the control](#the-control-step-by-step).

## The neck, solved and read

Read by `second_skeleton_why.py --neck` on the eleven animals the first refit refits and measures again: the first refit run as it is, with its own `measure` watched on the artist's animal and on the copy. In order of how far the neck's bones are stretched.

| Animal | Neck asked for | Bones stretched | Shoulder's place along them before, file units | After | Nearest neck bone after | Neck reads long by | Off the skeleton's, 0.5% allowed | The check |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Gorgosaurus | 0.963 m | 0.886 | 0.04045 | 0.04043 | the second | +0.2 mm | +0.02% | passes |
| Tyrannosaurus | 1.111 m | 0.893 | 0.04045 | 0.04043 | the second | +0.2 mm | +0.02% | passes |
| Sinraptor | 0.971 m | 0.970 | 0.04045 | 0.04045 | the second | +0.0 mm | +0.00% | passes |
| Acrocanthosaurus (humpbacked) | 1.347 m | 1.053 | 0.04045 | 0.04046 | the second | -0.1 mm | -0.01% | passes |
| Dilophosaurus | 0.789 m | 1.065 | 0.04045 | 0.04046 | the second | -0.1 mm | -0.01% | passes |
| Allosaurus | 0.849 m | 1.088 | 0.04045 | 0.04046 | the second | -0.1 mm | -0.01% | passes |
| Suchomimus | 1.703 m | 1.197 | 0.04045 | 0.03435 | the first | +68.5 mm | +4.02% | stops |
| Staurikosaurus | 0.294 m | 1.355 | 0.04045 | 0.03435 | the first | +10.1 mm | +3.45% | stops |
| Coelophysis | 0.373 m | 1.386 | 0.04045 | 0.03435 | the first | +12.5 mm | +3.35% | stops |
| Struthiomimus | 0.977 m | 1.531 | 0.04045 | 0.03435 | the first | +29.0 mm | +2.97% | stops |
| Nothronychus | 1.365 m | 1.775 | 0.04045 | 0.03435 | the first | +34.1 mm | +2.50% | stops |

The place before is the same in every row because it is read on the artist's animal, which is one. The four animals the first refit refuses for a segment scaled more than four times are refused before anything is refitted, so there is nothing to read. A length in millimetres is in that animal's own metres.

## The trunk's hull, fitted and set

Read by `second_skeleton_why.py` on the six animals that reach the check: the second refit run as it is, with the two functions that place a hull and measure it watched as it calls them.

| Animal | One file unit | Shoulders' middle off the mid-plane | Shoulders brought | Their middle moved | Hull's corners moved, at most | Out of the skin as fitted | As set on the rig | Apart, 1 mm allowed | The check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tyrannosaurus | 10.80 m | 10.8 mm | 0.44 times as far apart | 6.0 mm | 6.3 mm | 127.8 mm | 127.6 mm | 0.2 mm | passes |
| Acrocanthosaurus (humpbacked) | 10.47 m | 10.5 mm | 0.41 | 6.1 mm | 7.8 mm | 210.8 mm | 210.6 mm | 0.2 mm | passes |
| Dilophosaurus | 6.05 m | 6.0 mm | 0.43 | 3.5 mm | 3.9 mm | 25.0 mm | 25.8 mm | 0.8 mm | passes |
| Allosaurus | 6.32 m | 6.3 mm | 0.55 | 2.8 mm | 3.0 mm | 5.0 mm | 6.2 mm | 1.2 mm | stops |
| Sinraptor | 8.42 m | 8.4 mm | 0.42 | 4.9 mm | 5.3 mm | 71.2 mm | 68.6 mm | 2.6 mm | stops |
| Gorgosaurus | 9.46 m | 9.5 mm | 0.42 | 5.5 mm | 5.8 mm | 93.3 mm | 89.7 mm | 3.6 mm | stops |

The offset is the same thousandth of a file unit in every row, because it is the rig's and the rig is one. In metres it grows with the animal. The hips' middle lies within a tenth of a micron of the plane in every row and does not move.

## The control, step by step

The Tyrannosaurus passed down the chain by the same driver. Each step's table is compared with the one saved beside that step's page. Eleven steps pass and the twelfth stops the run, so the last four were not run.

| Step | Tool | Passes | As saved | Entries compared | The saved table |
| --- | --- | --- | --- | ---: | --- |
| The body estimated from the hulls | `bodyvolume/fossil.py` | yes | yes | 844 | [the body study](../../body-volume/tyrannosaurus/results.json) |
| The skeleton's lengths | `bodyvolume/lengths.py` | yes | yes | 71 | [refit-v1](../../../species/tyrannosaurus-rex/reviews/refit-v1/skeleton.json) |
| First refit: lengths | `rex_refit.py` | yes | yes | 305 | [refit-v1](../../../species/tyrannosaurus-rex/reviews/refit-v1/refit.json) |
| Second refit: widths and feet | `rex_body.py` | yes | yes | 726 | [refit-v2](../../../species/tyrannosaurus-rex/reviews/refit-v2/refit.json) |
| Third refit: skin towards the bones | `rex_wrap.py` | yes | yes | 144 | [refit-v3](../../../species/tyrannosaurus-rex/reviews/refit-v3/refit.json) |
| Fourth refit: neck, tail and hips | `rex_parts.py` | yes | yes | 325 | [refit-v4](../../../species/tyrannosaurus-rex/reviews/refit-v4/refit.json) |
| Fifth refit: thighs seated | `rex_seat.py` | yes | yes | 361 | [refit-v5](../../../species/tyrannosaurus-rex/reviews/refit-v5/refit.json) |
| The motion check | `rex_motion.py` | yes | yes | 8,319 | [refit-motion-v1](../../../species/tyrannosaurus-rex/reviews/refit-motion-v1/motion.json) |
| Sixth refit: folds parted | `rex_folds.py` | yes | yes | 4,475 | [refit-v6](../../../species/tyrannosaurus-rex/reviews/refit-v6/refit.json) |
| Seventh refit: weights shared | `rex_weights.py` | yes | yes | 7,882 | [refit-v7](../../../species/tyrannosaurus-rex/reviews/refit-v7/refit.json) |
| Eighth refit: knees turned out | `rex_knees.py` | yes | yes | 12,661 | [refit-v8](../../../species/tyrannosaurus-rex/reviews/refit-v8/refit.json) |
| Ninth refit: belly to the rule | `rex_belly.py` | no | |  | [refit-v9](../../../species/tyrannosaurus-rex/reviews/refit-v9/refit.json) |
| Tenth refit: knees again | `rex_knees_again.py` | not run | |  | [refit-v10](../../../species/tyrannosaurus-rex/reviews/refit-v10/refit.json) |
| Eleventh refit: flanks to the rule | `rex_flank.py` | not run | |  | [refit-v11](../../../species/tyrannosaurus-rex/reviews/refit-v11/refit.json) |
| Twelfth refit: knees a third time | `rex_knees_flank.py` | not run | |  | [refit-v12](../../../species/tyrannosaurus-rex/reviews/refit-v12/refit.json) |
| Thirteenth refit: thighs held | `rex_knees_held.py` | not run | |  | [refit-v13](../../../species/tyrannosaurus-rex/reviews/refit-v13/refit.json) |

Two things are left out of the comparison. A refit's table names, under `source`, the tables and studies of earlier steps it was made from, with a checksum of each. A control run reads those from other folders, and a table that names its folder has another checksum, so those ten entries are not compared. The model, its checksum, the skeleton and the living animals' rule under `source` are. The saved estimate was also run with the licensed model beside it, to compare, and the chain has no use for that part. Every other entry of the eleven tables is compared, 36,113 in all, and each must be the same as written: no number is let off for being close. The studies themselves, the `.blend` files, are not compared, and the twelfth step shows that a study built again is not the same bytes.

The ninth refit stops with `docs/body-volume/direction-v3/results.json measured another study than adult-knees.blend`. That file records the checksum of the study it measured, `f1f99c1a…`. The control's eighth refit left a study with another checksum, and a table the same as the saved one in all 12,661 entries compared. Whether a study can be built twice to the same bytes was not looked into.

## The technique and where it comes from

| Step | Technique | How it is used here |
| --- | --- | --- |
| A method tried on cases it was not made on | External validation, as statistics names it: a method fitted and checked on one case is run unchanged on others. No source was read for it | Sixteen animals the tools were not written for, with no tool or setting changed for any |
| The control | A regression test against saved output, which software testing also calls a characterisation or golden-master test. The first name is from Feathers, *Working Effectively with Legacy Code* (2004), named and not read here | The Tyrannosaurus goes down the same driver and each step's table is compared with the saved one |
| Watching a function without changing it | A test spy, as Meszaros names it in *xUnit Test Patterns* (2007), named and not read here | `measure` in the first refit, and `placements` and `outside` in the second, are wrapped: each is called as it is, what it was given or returned is kept, and its answer is passed on |
| Which stretch of a bent line a point is nearest | The first refit's own `beside`: the nearest of the feet on each stretch, clipped to the stretch | Used as it is to name the neck bone the shoulders' middle is nearest, before and after |
| How far a hull stands out of a skin | The first refit's own `proud`: the nearest point on Blender's BVH tree for a corner that rays find outside | Used as it is, on the hull as the fit held it and as it is set |

## What was used

| Source | What is used | Rights |
| --- | --- | --- |
| Dempsey (2025), [Dinosaur Convex Hull Volumes](https://doi.org/10.6084/m9.figshare.27283401.v2), version 2: `Theropods.zip`, 5,784,142 bytes, SHA-256 `6f9b606b…46302a` | The hulls of all seventeen animals it holds. No file was downloaded for this study: it is the copy the body study obtained | CC BY 4.0 in the [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.27283401.v2), as the [body study](../../body-volume/tyrannosaurus/README.md) records |
| Macaulay et al. (2023), supplementary code | The table of living animals the estimate's rules are learned from, as in the body study | CC BY 4.0, as the body study records |
| The licensed adult, `species/tyrannosaurus-rex/source/adult.blend` | Opened by the first refit and never saved over | CC BY 4.0, AnimalAnimator.com |
| The project's own sixteen tools and the saved tables of thirteen refits | Run as they are; the tables are the control's yardstick | This project's |

## What was done

1. **A plan of the chain.** `second_skeleton.py` lists the sixteen steps with, for each, the tool, the files it reads from earlier steps and the study it leaves. A step is given only flags that name a file, the two folders it writes to and the switch that draws no pictures. The tests check that every tool takes every flag it is given, that every study a step reads is the name the earlier tool saves, and that no command names a folder of the Tyrannosaurus.
2. **Files a tool reads that the chain did not make.** The second refit reads the published factors of living animals, and the ninth and eleventh read the rule learned from three living animals. Those belong to no one fossil and are read as they are. The file the ninth reads its rule from also holds a measurement of the eighth refit's study, which the ninth uses, and it takes no study but the one measured. That was taken here for the rule alone, and it is where the control stops. Every other saved file a tool names is only what a flag falls back on, and each such flag is given, with one exception. The thirteenth refit ends by comparing one search with the twelfth's, and reads the twelfth's saved table from its review folder with no flag to say otherwise. No animal reached it, the control included.
3. **Each animal passed down.** Every step is one process. What it printed is kept under `build/`, and its last lines, its exit and a few numbers go in the animal's table. The chain stops at the first step that fails.
4. **The control.** For the Tyrannosaurus each step's table is compared with the saved one as soon as the step ends. Every entry must be the same as written. The first comparison allowed one part in a million; it found no difference in the first nine steps, so the allowance was taken out and the record counted again.
5. **Two stops looked into.** `second_skeleton_why.py` runs a refit in its own process from what the chain left, with functions of the first refit watched. With `--neck` it runs the first refit and watches `measure`. It solves the neck's factor again by the two lines of `refit_maths.py` that solve it, and fails unless the bones come out that many times as long, unless the neck is off by exactly what the shoulder's place moved, and unless that is the figure in the first refit's own message. Without it, it runs the second refit and watches `placements` and `outside`. It fails unless the two distances it reads are the ones the second refit's message gives, to the four places the message has, and unless the shoulders' middle moved by what bringing two joints together about the mid-plane foretells.
6. **Pictures.** With `--views` the driver has a step draw its own pictures. The two above are the first refit's of Gorgosaurus.

## Limits

- **Twelve steps have run on one animal only, and five of them once.** Nothing after the second refit was reached by any other animal, so this says nothing of whether the wrap, the seating, the folds, the weights, the knees, the belly or the flanks carry. The control ran seven of the twelve a second time. The last five, from the ninth refit on, have only their first run.
- **The control was not carried past its stop.** The ninth refit has a flag for the by-direction numbers. Measuring the control's own eighth refit by the by-direction study's tools and handing the ninth those numbers would let the last five steps run. That was not done here.
- **One of the six reasons was not looked into.** For the bones turned by a hundred-thousandth the page gives the tool's words and no cause. Both animals it stops had passed the check of the trunk's hull.
- **Neither fault is fixed.** A first refit that solved the neck again after it had measured was not tried, so what would stop these five necks next is not known. Setting the hull where the fitted rig will carry it would change the second refit's trunk and every refit after it. By how much is not known. The 6.3 mm is how far the hull is from where the fit held it, not how far the skin would move.
- **A stop hides what comes after it.** An animal stopped by one check was not tested by later ones. More than six reasons may wait.
- **One model.** Every animal is fitted from the Tyrannosaurus model. Four are refused for their arms, and a long neck fails. A model of another build was not tried, and none is in the project.
- **What comes out is not the other animal.** A copy with Gorgosaurus's lengths keeps the Tyrannosaurus's skin, head shape, widths and joint angles. It tests a tool.
- **Lengths are read from hulls.** A hull is a little larger than its bone, so they err long by a few per cent, as the first refit records.
- **The two Acrocanthosaurus are counted as two animals,** as the archive names them. They share most of a skeleton.
- **The control compares tables, for eleven steps.** It shows the driver hands each of those tools the right files. It does not compare the studies' bytes, and it leaves out the entries named above. For the five steps it did not reach it shows nothing.
- **Not checked.** No specialist has seen this. The pictures were looked at as saved, not on a phone. The film of the copy with Gorgosaurus's lengths was looked at as two frames.

## Reproduce

Both archives are the ones the [body study](../../body-volume/tyrannosaurus/README.md#reproduce) obtains.

```bash
just second-skeleton path/to/Theropods.zip path/to/scripts.zip --every-animal
```

```bash
just second-skeleton-why --animal Gorgosaurus
```

```bash
just second-skeleton path/to/Theropods.zip path/to/scripts.zip --every-animal --verify
```

```bash
just second-skeleton-check
```

The first passes all seventeen animals down the chain and writes a table for each here. The sixteen others take about four minutes together. The Tyrannosaurus takes about an hour to reach its stop. `--animal Gorgosaurus` takes one animal, and may be given again; an animal may be named as its table is here, `--animal acrocanthosaurus-humpbacked`, which a shell takes more kindly than brackets. `--until body` stops after a step, `--plan` prints the commands and runs nothing, and `--views` has each step draw its pictures under `build/`. The second runs the second refit under watch and writes `why-gorgosaurus.json`. With `--neck` it runs the first refit under watch instead and writes `neck-gorgosaurus.json`. It needs what the first left for that animal, and takes `--verify`. The third runs no step and compares what the first left under `build/` with the tables here. The fourth needs no study and no hulls and runs in CI. The others need the hulls and the licensed model's studies, which are not in this repository, so they do not.

**Checks** — `just test` passes twice with nothing skipped, 1,614 tests, 64 of them new: 33 run the driver's loop with a stand-in for every tool, and 31 rebuild every row of the tables of stops, necks, trunk hulls and the control from the saved tables and assert each figure this page states. `--verify` agrees for all seventeen records. The probe's seventeen tables, six of the trunk and eleven of the neck, were each read a second time from what the chain left, the sixteen others' after their chains had been run again, and each agrees exactly. `ruff check tools tests`, mypy, `reuse lint` and `git diff --check` pass. `just second-skeleton-check` and `just blender-check study` pass. The work was broken on purpose one way at a time and put back: the driver 16 ways, the probe 34 ways and the saved tables and this page 35 ways. All are caught now. At first the driver's tests missed one of twelve, the probe's self-test three of fourteen and later one of thirty-four, and the saved tests one of thirty-five; a test or a made-up case was added for each. The sixteen other animals were first run with the chain cut after its fourth step. They were run again with no stop asked for, and each ended as before. The control's first comparison allowed one part in a million. It found nothing in nine steps, so the allowance was taken out and the record counted again. Three things written before the runs bore them out were wrong and are corrected: that the control would pass all sixteen steps, that the by-direction numbers were a rule alone, and a caption that gave the copy longer legs for its trunk where the tables give shorter. The control ran once and was not repeated. No animal was changed and no tool of the chain was edited. Every link on this page and on the nine pages changed with it leads somewhere. The two pictures were looked at as they are saved here.

Model by AnimalAnimator.com, CC BY 4.0, with lengths changed here. Bone hulls adapted from Dempsey (2025), CC BY 4.0. Living animals' table from Macaulay et al. (2023), CC BY 4.0. No endorsement by any of these authors, or by the authors of any work named on this page, is implied.
