# Request for a specialist's eye

24 December 2026 · [Project overview](../README.md) · [Roadmap](../ROADMAP.md) · [How we record a review](review-template.md)

**What we ask** — Thirty to forty-five minutes with one of the sets of pictures below, and a short reply telling us where it is wrong. Notes in an email or a GitHub issue are enough. You do not need Blender.

**What this is** — Palaeo Reconstructions builds editable animal reconstructions for [HistEclipse](https://histeclipse.limits.world/), a free interactive atlas of Earth and deep time. Each visible choice is labelled as an observation, an inference, a hypothesis or an artistic choice. The studies below were built with scripts and with AI assistance. No specialist has checked any of them, and each one says so.

**What happens to your reply** — We file it with the study it concerns and correct the study or record the disagreement. We name you only if you agree, and only for what you looked at. A comment on one study is never presented as approval of the project. We quote your words only with your permission.

## 1 · Lips on an adult *Tyrannosaurus*

For a palaeoartist or someone who works on theropod skulls.

The animal is a licensed artistic model by [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We added a scaly lip margin after [Cullen et al. 2023](https://doi.org/10.1126/science.abo7877). The jaw turns on the artist's animation rig. No skull or lower jaw has been fitted inside the head. [Full study](../species/tyrannosaurus-rex/reviews/face-v6/README.md) · [Latest views](../species/tyrannosaurus-rex/reviews/face-v7/README.md) · [All versions in motion](../species/tyrannosaurus-rex/reviews/face-motion/comparison.mp4)

| Moment | Original | With lips |
| --- | --- | --- |
| Parting | ![Original, jaws parting](../species/tyrannosaurus-rex/reviews/face-v7/frames/67-152-reference.webp) | ![With lips, jaws parting](../species/tyrannosaurus-rex/reviews/face-v7/frames/67-152-integrated.webp) |
| Open | ![Original, open](../species/tyrannosaurus-rex/reviews/face-v7/frames/92-145-reference.webp) | ![With lips, open](../species/tyrannosaurus-rex/reviews/face-v7/frames/92-145-integrated.webp) |
| Closing | ![Original, closing](../species/tyrannosaurus-rex/reviews/face-v7/frames/151-178-reference.webp) | ![With lips, closing](../species/tyrannosaurus-rex/reviews/face-v7/frames/151-178-integrated.webp) |
| Closing, from the front | ![Original, front](../species/tyrannosaurus-rex/reviews/face-v7/frames/151-90-reference.webp) | ![With lips, front](../species/tyrannosaurus-rex/reviews/face-v7/frames/151-90-integrated.webp) |

1. Is the lip margin too thick, too thin or in the wrong place against the upper teeth?
2. With the jaws open, how much tooth and gum should show toward the back of the row?
3. Where should the upper and lower lips meet at the corner of the mouth, and what should the skin do there as the jaw opens?
4. Is anything in the original head so far from a real skull that lips cannot rescue it? We mean tooth size, how far the teeth stand out, and where the jaw sits when closed.
5. Given one skull and lower jaw to fit inside this head, what would you measure first?

We already know of four faults. The upper lip folds through itself in places. The rear corner ends in a point with a small gap as the jaw closes. The scales change size abruptly under the new lower edge. In the [walk clip](../species/tyrannosaurus-rex/reviews/export-v1/README.md) the lower lip reads as a flat band with a straight edge.

We have also [measured the head as it stands](../species/tyrannosaurus-rex/reviews/rex-08/README.md). The rig turns the lower jaw about a single point on the midline, where a skull has two joints. The model shows ten crowns on the right and nine on the left in each jaw. The teeth first pass through each other 0.7° past the resting angle.

## 2 · Hip and thigh muscles of an American alligator

For someone who works on crocodilian anatomy or locomotion.

The bones are CT surfaces of one *Alligator mississippiensis* from [Macaulay et al. 2023](https://doi.org/10.1038/s41467-023-37317-y), CC BY 4.0. The hip angles are the mean stance of the Large class in [Iijima et al. 2021](https://doi.org/10.1242/jeb.242990), played on those bones. The two caudofemoral muscles are drawn as volumes that follow the femur. The motion is an illustration of measured angles and is not a simulation. The angles were read wrongly in part: the thigh hangs as low as it should but is turned wrongly about its own length ([what was found](bones/v35/README.md)). [Full study](alligator-v7/README.md) · [Side-by-side video](alligator-v7/side-by-side.mp4)

![The alligator's hip seen from below, before and after lowering it to walking height](alligator-v7/comparison.png)

1. **Signs of the angles.** The paper gives its axes and rotation order but not which direction is positive. We read retraction as positive toward the tail, negative abduction as lowering the knee, and long-axis rotation as zero with the shin folded straight down. We take the rotations about moving axes and against the pelvis. [Our reasoning](alligator-v7/README.md#how-the-papers-angles-become-a-pose) rests on the foot's path and two independent postures. Is the reading right?
2. **Insertions.** We placed the caudofemoralis longus at 0.24 of the femur's length from the head and the brevis at 0.19, on the surface nearest each belly. The fourth trochanter is not distinct on this mesh. Are these sites plausible, and how would you find them on the bone?
3. **The joint.** The fitted femoral head passes within 0.36 mm of the pelvis on one side and 0.78 mm on the other, with no cartilage in the scan. How much space should cartilage take in an animal this size?
4. **Borrowed motion.** One group's mean stroke is played on another animal's bones, and the swing phase is the stance played backward. What should a reader be told so that this is not mistaken for a measured gait?

The study lists its other limits [here](alligator-v7/README.md#limits). The knee, shin and foot are not modelled.

## 3 · Body volume from the hulls of the bones

For someone who estimates the mass or volume of fossil animals.

The numbers are the skin and convex hull volumes of 33 birds, 7 crocodilians and 10 lepidosaurs from the supplementary code of [Macaulay et al. 2023](https://doi.org/10.1038/s41467-023-37317-y), CC BY 4.0. Each region's hull is multiplied by a factor learned from the other animals, with the test animal held out. Within a group the middle animal's whole body, tail left out, comes within 10% for birds and 7% for crocodilians. Between the groups it does not: bird factors leave crocodilians 15% too small, and crocodilian factors make birds 31% too large. We have made no estimate for a dinosaur. [Full study](body-volume/README.md)

![Estimated volume as a multiple of measured volume, by body region, for crocodilians and birds](body-volume/error-by-region.svg)

1. **The hold-out.** Each animal is left out in turn while its relatives stay among the donors. Three of the seven crocodilians are species of *Crocodylus*. Is that a fair test, and what would you hold out in its place?
2. **An animal outside both groups.** For a non-avian theropod we would report the estimate from bird factors and the one from crocodilian factors as two ends of a range. Is that defensible, and for which regions? Birds have no tail region in the table.
3. **Size.** The largest animal is an ostrich of 118 litres, and the largest crocodilian is 90 litres. The table shows no clear change in the ratio with size and cannot rule one out. Is there a reason to expect one, and data that would test it?
4. **How the body is divided.** Each factor belongs to the way its hull was cut. What do you do when a fossil's published envelopes divide the neck, torso and tail differently?

The study lists its other limits [here](body-volume/README.md#limits), with what the table leaves unclear.

## How to reply

Reply to whoever sent you this page, or open an issue at [github.com/serroba/palaeo-reconstructions](https://github.com/serroba/palaeo-reconstructions/issues). Tell us whether we may name you. A reply that says a study is not worth correcting is as useful to us as a list of corrections.

Pictures of the *Tyrannosaurus* are adapted from [AnimalAnimator.com](https://animalanimator.com/free-3d-animated-t-rex-reference/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pictures of the alligator and the body-volume chart are derived from Macaulay et al. 2023, [University of Liverpool DataCat 2164](https://doi.org/10.17638/datacat.liverpool.ac.uk/2164), under CC BY 4.0. [Credits](../CREDITS.md).
