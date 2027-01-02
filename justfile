# Commands for checking, building and looking at the reconstructions.
# Run `just` for the list. Choose programs with `just BLENDER=/path/to/blender study`.

PYTHON := env("PYTHON", "python3")
BLENDER := env("BLENDER", "blender")
# A .blend from a contributor can carry code, so nothing in it runs by itself.
HEADLESS := quote(BLENDER) + " -b --factory-startup --disable-autoexec --python-exit-code 1 --python"
# The same on one thread, for a run whose file must be the same bytes each time. With more, Blender's exporter writes a tangent's last decimal either way
ONE_THREAD := quote(BLENDER) + " -b --factory-startup --disable-autoexec --threads 1 --python-exit-code 1 --python"

# List the commands
[private]
default:
    @just --list --unsorted

# Open pages, movies and Blender studies from a menu, or one entry: just explore face
explore *ENTRY:
    @{{ PYTHON }} tools/explore.py {{ if BLENDER == "blender" { "" } else { "--blender " + quote(BLENDER) } }} {{ ENTRY }}

# Verify every species reference
check:
    {{ PYTHON }} tools/catalogue.py

# Run the catalogue checks and every unit test, the test files side by side
test: check
    {{ PYTHON }} tools/run_tests.py

# Assemble a review copy of each web reference under build/
package:
    {{ PYTHON }} tools/catalogue.py --package

# Check the T. rex master's rig, clips and packed images
blender-check: check
    {{ HEADLESS }} tools/blender_rex.py -- check

# Recreate the starting file from the upstream GLB
seed: check
    {{ HEADLESS }} tools/blender_rex.py -- seed

# Write the three-pose jaw study
study: check
    {{ HEADLESS }} tools/blender_rex.py -- study

# Write lip study v1
lips: check
    {{ HEADLESS }} tools/lip_study.py

# Write lip study v2
lips-v2: check
    {{ HEADLESS }} tools/lip_motion.py

# Write lip study v3
lips-v3: check
    {{ HEADLESS }} tools/lip_motion.py -- --v3

# Write the face studio with the original and the lips on one rig
face-studio: check
    {{ HEADLESS }} tools/face_studio.py --

# Rebuild the face studio and render its matched review views
face-review: check
    {{ HEADLESS }} tools/face_studio.py -- --review

# Rebuild the face studio and render the motion comparison
face-motion: check
    {{ HEADLESS }} tools/face_studio.py -- --motion

# Report candidate crossings of the lips at the review poses
face-contacts: face-studio
    {{ HEADLESS }} tools/face_contacts.py

# Report candidate crossings over the whole opening loop
face-sweep: face-studio
    {{ HEADLESS }} tools/face_contacts.py -- --sweep

# Mark where the upper lip folds through itself
face-folds: face-studio
    {{ HEADLESS }} tools/face_contacts.py -- --folds

# Export the face study as a web candidate under build/. Local only, nothing is published
candidate: check
    {{ HEADLESS }} tools/export_candidate.py -- export

# Reopen the candidate, compare it with the study and the reference, render matched stills
candidate-check: check
    {{ HEADLESS }} tools/export_candidate.py -- check

# Measure the adult head's jaw hinge, landmarks and tooth rows
rex-landmarks: check
    {{ HEADLESS }} tools/rex_landmarks.py --

# Measure again and fail if the saved landmark table differs
rex-landmarks-verify: check
    {{ HEADLESS }} tools/rex_landmarks.py -- --verify

# Measure, render the marked views and replace the saved table and views
rex-landmarks-review: check
    {{ HEADLESS }} tools/rex_landmarks.py -- --views --publish

# Test hull-times-factor body volumes on held-out animals: just body-volume scripts.zip path/to/MuSkeMo
body-volume ARCHIVE MUSKEMO *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/holdout.py {{ quote(ARCHIVE) }} --muskemo {{ quote(MUSKEMO) }} {{ FLAGS }}

# Estimate a fossil's body from published bone hulls: just body-fossil Theropods.zip scripts.zip --model adult.glb
body-fossil HULLS ARCHIVE *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/fossil.py {{ quote(HULLS) }} {{ quote(ARCHIVE) }} {{ FLAGS }}

# Plan and build the editable Blender body study: just body-study Theropods.zip scripts.zip --animal Allosaurus
body-study HULLS ARCHIVE *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/study.py {{ quote(HULLS) }} {{ quote(ARCHIVE) }} {{ FLAGS }}
    {{ HEADLESS }} tools/body_study.py -- {{ FLAGS }}

# Build the body study from a made-up skeleton, check its volumes and set up its film, with no download
body-check:
    {{ HEADLESS }} tools/body_study.py -- --sample --no-views
    {{ HEADLESS }} tools/body_film.py -- --sample --no-frames

# Read one skeleton's lengths and refit a copy of the licensed adult to them: just rex-refit Theropods.zip --film
rex-refit HULLS *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/lengths.py {{ quote(HULLS) }} --animal Tyrannosaurus --build build/tyrannosaurus-rex/refit-v1 --out species/tyrannosaurus-rex/reviews/refit-v1/skeleton.json
    {{ HEADLESS }} tools/rex_refit.py -- --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz {{ FLAGS }}

# Refit the adult again from the saved lengths and compare every number, with no download and no pictures
refit-check:
    {{ HEADLESS }} tools/rex_refit.py -- --verify --no-views

# Narrow the refitted adult towards its bones and replant its feet, from the hulls rex-refit wrote: just rex-body --film
rex-body *FLAGS:
    {{ HEADLESS }} tools/rex_body.py -- --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz {{ FLAGS }}

# Build the narrowed adult again from the saved numbers and compare them, with no download and no pictures
rex-body-check:
    {{ HEADLESS }} tools/rex_body.py -- --verify --no-views

# Bring the narrowed adult's skin towards its bones with Shrinkwrap, from the study rex-body built with its hulls: just rex-wrap --film
rex-wrap *FLAGS:
    {{ HEADLESS }} tools/rex_wrap.py -- {{ FLAGS }}

# Wrap a made-up ball round a made-up box and check every step rex-wrap leaves to Blender, with no study and no hulls
rex-wrap-check:
    {{ HEADLESS }} tools/rex_wrap.py -- --self-test

# Fit the wrapped adult's neck, tail and hips one by one to their own volumes, from the study rex-wrap built: just rex-parts --film
rex-parts *FLAGS:
    {{ HEADLESS }} tools/rex_parts.py -- {{ FLAGS }}

# Join and cut made-up solids and check every step rex-parts leaves to Blender, with no study and no hulls
rex-parts-check:
    {{ HEADLESS }} tools/rex_parts.py -- --self-test

# Seat that adult's thighs on its hips: the skin beside a thigh goes with the thigh, from the study rex-parts built: just rex-seat --film
rex-seat *FLAGS:
    {{ HEADLESS }} tools/rex_seat.py -- {{ FLAGS }}

# Check rex-seat's arithmetic against Blender's own Smooth and Vertex Weight Proximity modifiers, with no study and no hulls
rex-seat-check:
    {{ HEADLESS }} tools/rex_seat.py -- --self-test

# Play that adult through its four clips and measure what was only fitted at rest: where its skin passes through itself, what it holds twice, whether its bones stay inside. From the study rex-seat built: just rex-motion --film
rex-motion *FLAGS:
    {{ HEADLESS }} tools/rex_motion.py -- {{ FLAGS }}

# Check rex-motion's crossing test on made-up solids, and its space held twice against Blender's own Boolean modifier, with no study and no hulls
rex-motion-check:
    {{ HEADLESS }} tools/rex_motion.py -- --self-test

# Draw rex-motion's chart again from its saved numbers. Needs no Blender
rex-motion-chart:
    {{ PYTHON }} tools/refit_motion_chart.py

# Part that adult's skin where narrowing it passed it through itself, beside the left thigh and the upper arms, and measure it in every frame of four clips. From the study rex-seat built: just rex-folds --film
rex-folds *FLAGS:
    {{ HEADLESS }} tools/rex_folds.py -- {{ FLAGS }}

# Push one made-up solid into another, part them, and check rex-folds's arithmetic against Blender's own search, areas, cuts and Boolean modifier, with no study and no hulls
rex-folds-check:
    {{ HEADLESS }} tools/rex_folds.py -- --self-test

# Share that adult's skin weights across the folds its clips make, where a limb's skin goes through skin of the body beside it, and measure it in every frame of four clips. From the study rex-folds built: just rex-weights --film
rex-weights *FLAGS:
    {{ HEADLESS }} tools/rex_weights.py -- {{ FLAGS }}

# Swing a made-up limb into a made-up body, share their weights, and check rex-weights's arithmetic against Blender's own rig, Boolean modifier and weight tools, with no study and no hulls
rex-weights-check:
    {{ HEADLESS }} tools/rex_weights.py -- --self-test

# Turn that adult's knees out beside its body where a clip draws a knee up into the flank, feet where they are, and measure it in every frame of four clips. From the study rex-weights built: just rex-knees --film
rex-knees *FLAGS:
    {{ HEADLESS }} tools/rex_knees.py -- {{ FLAGS }}

# Turn a made-up leg's knee out and check rex-knees's arithmetic against Blender's own rig, keys and tree of triangles, with no study and no hulls
rex-knees-check:
    {{ HEADLESS }} tools/rex_knees.py -- --self-test

# Bring that adult's belly down over the bones of its trunk, to where three living animals put a skin, and measure it in every frame of four clips. From the study rex-knees built: just rex-belly --film
rex-belly *FLAGS:
    {{ HEADLESS }} tools/rex_belly.py -- {{ FLAGS }}

# Bring a made-up belly down over made-up bones and check rex-belly's arithmetic against Blender's own knife and shape keys, with no study and no hulls
rex-belly-check:
    {{ HEADLESS }} tools/rex_belly.py -- --self-test

# Turn that adult's knees out again for the body whose belly was brought down, by rex-knees's own search from the clips with no knee turned, and measure it in every frame of four clips. From the study rex-belly built: just rex-knees-again --film
rex-knees-again *FLAGS:
    {{ HEADLESS }} tools/rex_knees_again.py -- {{ FLAGS }}

# Check that rex-knees-again's job names everything a run asks it for, and rex-knees's arithmetic against Blender's own, with no study and no hulls
rex-knees-again-check:
    {{ HEADLESS }} tools/rex_knees_again.py -- --self-test

# Bring that adult's flanks out over the bones of its trunk, to where three living animals put a skin, leaving the skin beside a limb with the limb, and measure it in every frame of four clips. From the study rex-knees-again built: just rex-flank --film
rex-flank *FLAGS:
    {{ HEADLESS }} tools/rex_flank.py -- {{ FLAGS }}

# Bring a made-up flank out over made-up bones and check rex-flank's arithmetic against Blender's own knife and shape keys, with no study and no hulls
rex-flank-check:
    {{ HEADLESS }} tools/rex_flank.py -- --self-test

# Turn that adult's knees out a third time, for the body whose flanks were brought out, by rex-knees's own search from the clips with no knee turned, and measure it in every frame of four clips. From the study rex-flank built: just rex-knees-flank --film
rex-knees-flank *FLAGS:
    {{ HEADLESS }} tools/rex_knees_flank.py -- {{ FLAGS }}

# Check that rex-knees-flank's job names everything a run asks it for and would write over nothing the first two made, and rex-knees's arithmetic against Blender's own, with no study and no hulls
rex-knees-flank-check:
    {{ HEADLESS }} tools/rex_knees_flank.py -- --self-test

# Turn that adult's knees out once more by the same search, with no thigh let farther out sideways from the body than the artist's own animal ever holds one, and measure it in every frame of four clips beside the twelfth refit's. From the study rex-knees-flank built: just rex-knees-held --film
rex-knees-held *FLAGS:
    {{ HEADLESS }} tools/rex_knees_held.py -- {{ FLAGS }}

# Check that rex-knees-held's job names everything a run asks it for and would write over nothing the first three made, and rex-knees's arithmetic against Blender's own, the limit's with it, with no study and no hulls
rex-knees-held-check:
    {{ HEADLESS }} tools/rex_knees_held.py -- --self-test

# Write that adult as one glTF file under build/, on one thread so that a second run writes the same bytes, play the file by its specification's rules at every key of four clips and between them, and compare each point with the study's. --again 25 writes it 25 times more on one thread and 25 on all, and says where the files part. From the study rex-knees built, with --of refit-v10 from the one rex-knees-again built, or with --of refit-v12 from the one rex-knees-flank built, which is keyed where its motion needs a key and compared at each 120th of a second too. Each under names of its own. Local only, nothing is published: just refit-export --film
refit-export *FLAGS:
    {{ ONE_THREAD }} tools/export_refit.py -- {{ FLAGS }}

# Check that each refit's export is told all a run asks, write a made-up bent tube as glTF twice and require one file, thin its keys and require it drawn where it was, and check the player against Blender's own rig and importer, with no study
refit-export-check:
    {{ ONE_THREAD }} tools/export_refit.py -- --self-test

# Ask how that file should be keyed: write the tenth refit's adult with 30, 60, 120 and 240 keys a second, thin the keys of the 120 two ways at six tolerances, and compare every file with the study at each thirtieth and 120th of a second and between them. One thinned file is kept under build/. Local only, nothing is published: just export-keys --film
export-keys *FLAGS:
    {{ ONE_THREAD }} tools/export_keys.py -- {{ FLAGS }}

# Write a made-up rig with a key on every frame, thin its keys both ways, and check the thinned file against the whole one and against Blender's importer, with no study
export-keys-check:
    {{ ONE_THREAD }} tools/export_keys.py -- --self-test

# Ask which of a skin's crossing pairs a file and its study disagree on: find the twelfth refit's pairs by Blender's tree and by a search that asks no tree, in the study, on its stand, in the third export's file, in its thirty-key file and with every point jostled, and read the length each pair shares. Needs the third export's file under build/. One thread
crossing-depth *FLAGS:
    {{ ONE_THREAD }} tools/crossing_depth.py -- {{ FLAGS }}

# Read the lengths made-up triangles share, check them against the pairs Blender's tree names, and ask the tree for one pair on a corner with its corners listed eighteen ways, with no study
crossing-depth-check:
    {{ ONE_THREAD }} tools/crossing_depth.py -- --self-test

# Count the three knee searches' animals again in every frame, by Blender's search as the refits counted them and by the length each crossing pair shares, and ask whether the searches' gains hold. Changes no animal. `--verify` counts again and compares
crossing-recount *FLAGS:
    {{ HEADLESS }} tools/crossing_recount.py -- {{ FLAGS }}

# Count a made-up limb through a made-up body both ways and check how the pairs are sorted, and that a pair on a corner is never a meeting, with no study
crossing-recount-check:
    {{ HEADLESS }} tools/crossing_recount.py -- --self-test

# Say what each knee the three searches turned out asks of the hip, the knee and the ankle, as flexion, abduction and rotation about a bone's own length. Reads the leg bones of the twelfth refit's study and changes no animal. `--verify` measures again and compares
knee-turn *FLAGS:
    {{ HEADLESS }} tools/knee_turn.py -- {{ FLAGS }}

# Set a made-up thigh by three known angles and read them back, turn a made-up knee as the searches do and check each angle against the arithmetic, with no study
knee-turn-check:
    {{ HEADLESS }} tools/knee_turn.py -- --self-test

# Say what the knees turned with the thighs held ask of each joint, beside the knees turned freely, and the least a turn would leave the ankle off a hinge were the knee to take what it can of it. Reads the leg bones of the thirteenth refit's study and changes no animal. `--verify` measures again and compares
knee-turn-held *FLAGS:
    {{ HEADLESS }} tools/knee_turn_held.py -- {{ FLAGS }}

# Turn a made-up knee as the searches do, spin its shank in Blender by the spin found and check the ankle and the knee against the arithmetic, with no study
knee-turn-held-check:
    {{ HEADLESS }} tools/knee_turn_held.py -- --self-test

# Pass other published skeletons down the refit chain with every tool as it is, and record where each stops: just second-skeleton Theropods.zip scripts.zip --every-animal
second-skeleton HULLS ARCHIVE *FLAGS:
    {{ PYTHON }} -I tools/second_skeleton.py {{ quote(HULLS) }} {{ quote(ARCHIVE) }} --python {{ quote(PYTHON) }} --blender {{ quote(BLENDER) }} {{ FLAGS }}

# Say why a refit stops on another skeleton. The second: where the trunk's hull is held while its width is fitted and where it is set afterwards. With --neck the first: where the shoulder lies along the neck's bones before and after they are stretched. From what second-skeleton left: just second-skeleton-why --animal Gorgosaurus
second-skeleton-why *FLAGS:
    {{ HEADLESS }} tools/second_skeleton_why.py -- {{ FLAGS }}

# Read a made-up rig whose shoulders do not mirror each other, a hull moved out of a made-up skin and a made-up neck stretched past its shoulder, and check each against what was set, with no study
second-skeleton-check:
    {{ HEADLESS }} tools/second_skeleton_why.py -- --self-test

# Say what two published deposits of Tyrannosaurus bones hold and where the leg's joint file puts its joints: just bones "Hutchinson Trex SIMM 2005-2013.zip" rsos201441_si_008.zip --build build/bones/v1
bones LEG TAIL *FLAGS:
    {{ PYTHON }} -I tools/bones_inventory.py --leg {{ quote(LEG) }} --tail {{ quote(TAIL) }} {{ FLAGS }}

# Draw those bones: just bones-view --bones build/bones/v1/bones.npz --hulls build/tyrannosaurus-rex/refit-v1/hulls.npz --publish docs/bones/v1
bones-view *FLAGS:
    {{ HEADLESS }} tools/bones_view.py -- {{ FLAGS }}

# Build the published leg as an armature, save it, open the saved file again and check where Blender puts every bone against the reader: just bones-rig "Hutchinson Trex SIMM 2005-2013.zip"
bones-rig LEG *FLAGS:
    {{ HEADLESS }} tools/bones_rig.py -- --leg {{ quote(LEG) }} {{ FLAGS }}

# Build a made-up leg as an armature and check it the same way, spoil the saved file four ways and see each noticed, and see a wrong archive refused, with no archive of bones
bones-rig-check:
    {{ HEADLESS }} tools/bones_rig.py -- --self-test

# Draw that armature at rest and at the ends of each joint's range and, with --film, film each joint turning: just bones-rig-view --publish docs/bones/v2 --film
bones-rig-view *FLAGS:
    {{ HEADLESS }} tools/bones_rig_view.py -- {{ FLAGS }}

# Stand the published leg on two planted feet with its pelvis free, and say where the hips can then go: just bones-stand "Hutchinson Trex SIMM 2005-2013.zip"
bones-stand LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_stand.py --leg {{ quote(LEG) }} {{ FLAGS }}

# Play those poses on the armature, save it, open the saved file again and check that both feet stay planted: just bones-stand-play "Hutchinson Trex SIMM 2005-2013.zip"
bones-stand-play LEG *FLAGS:
    {{ HEADLESS }} tools/bones_stand_play.py -- --leg {{ quote(LEG) }} {{ FLAGS }}

# Play a made-up pair of legs the same way, spoil the saved file five ways and see each noticed and three more and see each refused, with no archive of bones and no solver
bones-stand-check:
    {{ HEADLESS }} tools/bones_stand_play.py -- --self-test

# Draw the standing poses and the map of where the hips can go and, with --film, film the pelvis moving over the planted feet: just bones-stand-view --publish docs/bones/v3 --film
bones-stand-view *FLAGS:
    {{ HEADLESS }} tools/bones_stand_view.py -- {{ FLAGS }}

# Weigh the published leg by the masses its joint file gives, and say where the hips can be with the weight over the feet: just bones-balance "Hutchinson Trex SIMM 2005-2013.zip"
bones-balance LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_balance.py --leg {{ quote(LEG) }} {{ FLAGS }}

# Play the weighed poses on the armature, save it, open the saved file again and check that both feet stay planted: just bones-balance-play "Hutchinson Trex SIMM 2005-2013.zip"
bones-balance-play LEG *FLAGS:
    {{ HEADLESS }} tools/bones_stand_play.py -- --leg {{ quote(LEG) }} --stood docs/bones/v4/balance.json --film build/bones/v4/film.json --blend build/bones/v4/balance.blend --out docs/bones/v4/played.json {{ FLAGS }}

# Draw where the weight falls in those poses and the map of where the hips can be with it over the feet and, with --film, film the weight leaving the feet and coming back: just bones-balance-view --publish docs/bones/v4 --film
bones-balance-view *FLAGS:
    {{ HEADLESS }} tools/bones_balance_view.py -- {{ FLAGS }}

# Walk the published leg a few steps with its weight over the feet that are down at every frame, and find the longest step it can take so: just bones-step "Hutchinson Trex SIMM 2005-2013.zip"
bones-step LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_step.py --leg {{ quote(LEG) }} {{ FLAGS }}

# Play that walk on the armature, save it, open the saved file again and check that each foot is where its frame says: just bones-step-play "Hutchinson Trex SIMM 2005-2013.zip"
bones-step-play LEG *FLAGS:
    {{ HEADLESS }} tools/bones_stand_play.py -- --leg {{ quote(LEG) }} --stood docs/bones/v5/step.json --film build/bones/v5/film.json --blend build/bones/v5/step.blend --out docs/bones/v5/played.json {{ FLAGS }}

# Draw six moments of the walk and the whole of it from above and, with --film, film it: just bones-step-view --publish docs/bones/v5 --film
bones-step-view *FLAGS:
    {{ HEADLESS }} tools/bones_step_view.py -- {{ FLAGS }}

# Say where each vertebra of the scanned tail turns on the one in front of it, from the ends of its centra: just bones-tail rsos201441_si_008.zip --build build/bones/v6
bones-tail TAIL *FLAGS:
    {{ PYTHON }} -I tools/bones_tail.py --tail {{ quote(TAIL) }} {{ FLAGS }}

# Build the scanned tail as an armature that turns at those joints, save it, open the saved file again and check where Blender puts every bone against the reader. From the bones and joints bones-tail wrote with --build: just bones-tail-rig
bones-tail-rig *FLAGS:
    {{ HEADLESS }} tools/bones_tail_rig.py -- {{ FLAGS }}

# Build a made-up tail as an armature and check it the same way, then spoil the saved file three ways and see each noticed, with no scan
bones-tail-check:
    {{ HEADLESS }} tools/bones_tail_rig.py -- --self-test

# Draw the tail's joints, the ends they were measured from and the armature bent at them and, with --film, film the bends: just bones-tail-view --publish docs/bones/v6 --film
bones-tail-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_view.py -- {{ FLAGS }}

# Say how far each joint of the scanned tail turns before its bones stop it, by the published bending experiment of Jones et al. (2021): overlap of the two vertebrae and squeezed or stretched centrum rims, eight runs a joint. From the bones and joints bones-tail wrote with --build: just bones-tail-range --verify
bones-tail-range *FLAGS:
    {{ HEADLESS }} tools/bones_tail_range.py -- {{ FLAGS }}

# Bend a made-up joint between two blocks, whose answers have closed forms, then measure three ways wrongly and see each noticed, with no scan
bones-tail-range-check:
    {{ HEADLESS }} tools/bones_tail_range.py -- --self-test

# Draw how far each joint of the tail turns, where its bones already overlap at rest, and the tail bent to those angles and, with --film, film the bends: just bones-tail-range-view --publish docs/bones/v7 --film
bones-tail-range-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_range_view.py -- {{ FLAGS }}

# Say how far each joint of the scanned tail bends down and up once the experiment's third limit, on the zygapophyses, is applied, on marks found from the bones. Bends nothing: reads the turns that just bones-tail-range --verify --sweeps build/bones/v7/sweeps.npz saved: just bones-tail-facets --verify
bones-tail-facets *FLAGS:
    {{ PYTHON }} -I tools/bones_tail_facets.py {{ FLAGS }}

# Draw the marks found on the tail's joints, how far each joint bends with them counted, and the tail bent to those angles beside the range study's and, with --film, film the two: just bones-tail-facets-view --publish docs/bones/v8 --film
bones-tail-facets-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_facets_view.py -- {{ FLAGS }}

# Set the scanned tail's joints straight by a rule, each vertebra's front end parallel to the end in front of it and in line with it, and say what that does to the tail by two measures of an end. With --build, also write the tail posed half of the way and all of the way for the tools that bend a tail. From the bones and joints bones-tail wrote with --build: just bones-tail-straight --verify
bones-tail-straight *FLAGS:
    {{ PYTHON }} -I tools/bones_tail_straight.py {{ FLAGS }}

# Bend one of the two posed tails that bones-tail-straight --build wrote, as bones-tail-range bent the scan, and apply the limit on the zygapophyses to it, as bones-tail-facets did. About fifteen minutes: just bones-tail-straight-bent half, or with --verify after it
bones-tail-straight-bent POSE *FLAGS:
    {{ HEADLESS }} tools/bones_tail_range.py -- --shapes build/bones/v9/{{ POSE }}.npz --table docs/bones/v9/{{ POSE }}.json --out docs/bones/v9/{{ POSE }}-range.json --sweeps build/bones/v9/{{ POSE }}-sweeps.npz {{ FLAGS }}
    {{ PYTHON }} -I tools/bones_tail_facets.py --shapes build/bones/v9/{{ POSE }}.npz --sweeps build/bones/v9/{{ POSE }}-sweeps.npz --joints docs/bones/v9/{{ POSE }}.json --range docs/bones/v9/{{ POSE }}-range.json --out docs/bones/v9/{{ POSE }}-facets.json {{ FLAGS }}

# Draw the tail as the scan has it and set half of the way and all of the way, how well the ends at each joint are known, and how far the joints bend from each pose and, with --film, film the tail going there and back: just bones-tail-straight-view --publish docs/bones/v9 --film
bones-tail-straight-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_straight_view.py -- {{ FLAGS }}

# Lay each ilium of the published leg model on the scanned hip, with no change of size, and say where the model's hip joint centres fall on it and how far apart. With --build, also write every bone of both deposits in the scan's frame. About ten minutes: just bones-hip-join --build build/bones/v10, or just bones-hip-join --verify
bones-hip-join *FLAGS:
    {{ PYTHON }} -I tools/bones_hip_join.py {{ FLAGS }}

# Draw the two ilia as they were laid on the scanned hip and the published legs hung on the scanned hip and tail and, with --film, film the joined bones turning once around: just bones-hip-join-view --publish docs/bones/v10 --film
bones-hip-join-view *FLAGS:
    {{ HEADLESS }} tools/bones_hip_join_view.py -- {{ FLAGS }}

# Walk the published leg with its hips as far apart as the scanned hip puts them, and with its feet set towards one line. A few minutes: just bones-hip-walk "Hutchinson Trex SIMM 2005-2013.zip", or with --verify after it to check the saved table and write nothing
bones-hip-walk LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_hip_walk.py --leg {{ quote(LEG) }} {{ FLAGS }}

# Draw those walks side by side from in front, and one from the side under the scanned hip and tail, and, with --film, film them: just bones-hip-walk-view --publish docs/bones/v11 --film
bones-hip-walk-view *FLAGS:
    {{ HEADLESS }} tools/bones_hip_walk_view.py -- {{ FLAGS }}

# Measure, in every frame of those walks, whether a bone of one leg passes through a bone of the other leg or of the pelvis, and by how much. Needs the bones and the walks' poses under build/. About six minutes: just bones-clear --jobs 8, or just bones-clear --jobs 8 --verify
bones-clear *FLAGS:
    {{ PYTHON }} -I tools/bones_clear.py {{ FLAGS }}

# Draw four of those walks from in front with every bone that passes through another marked and, with --film, film them: just bones-clear-view --publish docs/bones/v12 --film
bones-clear-view *FLAGS:
    {{ HEADLESS }} tools/bones_clear_view.py -- {{ FLAGS }}

# Move made-up blocks through each other, hold their measures against Blender's own search for triangles that overlap in the saved scene, and see three spoiled scenes noticed, with no deposit
bones-clear-check:
    {{ HEADLESS }} tools/bones_clear_view.py -- --self-test

# Fit a sphere to each socket of the published leg model and to each socket's roof on the scanned hip, and say how far each hip joint centre lies from its sphere's centre and how far apart the scan's own sockets put the joints. Needs the bones and the laid ilia under build/. About two minutes: just bones-socket, or just bones-socket --verify
bones-socket *FLAGS:
    {{ PYTHON }} -I tools/bones_socket.py {{ FLAGS }}

# Draw the scanned hip with the sphere fitted to each socket's roof and the centres carried there, and the leg model's own sockets and, with --film, film the hip turning once around: just bones-socket-view --publish docs/bones/v13 --film
bones-socket-view *FLAGS:
    {{ HEADLESS }} tools/bones_socket_view.py -- {{ FLAGS }}

# Stage a made-up hip with a sphere on each socket, open the saved file again, hold every mark against its table, and see eleven spoiled scenes noticed, with no deposit
bones-socket-check:
    {{ HEADLESS }} tools/bones_socket_view.py -- --self-test

# Swing the scanned tail with every joint turned together, each by the same share of its own limit from the two bending studies, and say where the tip goes, at which share two parts that are not neighbours first cross, and at which a corner lies below the ground. Needs the tail's bones under build/. About a minute: just bones-tail-sweep, or just bones-tail-sweep --verify
bones-tail-sweep *FLAGS:
    {{ PYTHON }} -I tools/bones_tail_sweep.py {{ FLAGS }}

# Draw the tail swung to each side and down and up with each tip's path, and where it first passes through itself and, with --film, film the four swings: just bones-tail-sweep-view --publish docs/bones/v14 --film
bones-tail-sweep-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_sweep_view.py -- {{ FLAGS }}

# Swing a made-up chain of bars, open the saved file again, hold every part, mark, dot and line against its table, and see twelve spoiled scenes noticed, with no deposit
bones-tail-sweep-check:
    {{ HEADLESS }} tools/bones_tail_sweep_view.py -- --self-test

# Take a tail's published share out of the leg model's pelvis, swing it on the standing legs, and say how far it carries the whole animal's weight, whether the feet still hold it and where the weight would fall with no tail. Needs the tail's and the legs' bones and the walks' poses under build/. Half a minute: just bones-tail-weight, or just bones-tail-weight --verify
bones-tail-weight *FLAGS:
    {{ PYTHON }} -I tools/bones_tail_weight.py {{ FLAGS }}

# Draw where the standing animal's weight falls, the tail swung to each side and the way the weight goes over the feet and, with --film, film the two swings: just bones-tail-weight-view --publish docs/bones/v15 --film
bones-tail-weight-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_weight_view.py -- {{ FLAGS }}

# Stand a made-up animal on two posts, swing its tail, open the saved file again, hold every bone, dot, path and line against its table, and see nineteen spoiled scenes noticed, with no deposit
bones-tail-weight-check:
    {{ HEADLESS }} tools/bones_tail_weight_view.py -- --self-test

# Write the thirteenth refit's skin, its shares and its rig's joints as arrays and hold them against the skin Blender shows. Needs the study rex-knees-held built, and changes nothing in it: just bones-skin-read
bones-skin-read *FLAGS:
    {{ HEADLESS }} tools/bones_skin_read.py -- {{ FLAGS }}

# Hang the adult's skin on the published leg bones, take it through the walk at the scanned hip's width, and say which bones come out of it, whether one leg's skin passes through the other's and how far apart the legs would have to be. Needs what bones-skin-read, bones-hip-walk and bones-clear write. Twenty seconds: just bones-skin, or just bones-skin --verify
bones-skin *FLAGS:
    {{ PYTHON }} -I tools/bones_skin.py {{ FLAGS }}

# Draw the adult's skin moved by the published bones, where they come out of it and how far apart its legs need to be and, with --film, film the walk: just bones-skin-view --publish docs/bones/v16 --film
bones-skin-view *FLAGS:
    {{ HEADLESS }} tools/bones_skin_view.py -- {{ FLAGS }}

# Read a made-up animal's skin into arrays and hang a made-up skin on made-up bones, open the saved files again, hold every corner against the arrays, and see three spoiled readings and nine spoiled scenes noticed, with no deposit and no study
bones-skin-check:
    {{ HEADLESS }} tools/bones_skin_read.py -- --self-test
    {{ HEADLESS }} tools/bones_skin_view.py -- --self-test

# Draw the walking adult in one plain colour, in the artist's hide made drier and in a leathery hide after the fossils and, with --film, film the walk in all three. Needs the study rex-knees-held built and what bones-skin-read, bones-skin and bones-hip-walk write: just bones-hide-view --publish docs/bones/v17 --film
bones-hide-view *FLAGS:
    {{ HEADLESS }} tools/bones_hide_view.py -- {{ FLAGS }}

# Dress a made-up animal in four hides, open the saved scene again, hold every corner against the arrays, and see eight spoiled scenes noticed, with no study
bones-hide-check:
    {{ HEADLESS }} tools/bones_hide_view.py -- --self-test

# Round the corners of the walking adult's skin on a copy, and say what that takes from its shape and whether the leg bones still fit it at every frame. Needs what bones-skin-read, bones-hip-walk and bones-clear wrote. No Blender: just bones-round --verify
bones-round *FLAGS:
    {{ PYTHON }} -I tools/bones_round.py {{ FLAGS }}

# Draw the skin before and after its corners were rounded and, with --film, film the walk in both. Needs the study rex-knees-held built and what bones-round wrote
bones-round-view *FLAGS:
    {{ HEADLESS }} tools/bones_round_view.py -- {{ FLAGS }}

# Round a made-up animal's skin, open the saved scene again, hold every corner of both skins against the arrays, and see nine spoiled scenes noticed, with no study
bones-round-check:
    {{ HEADLESS }} tools/bones_round_view.py -- --self-test

# Give the rule that poses the Tyrannosaurus leg the hips and feet of living alligators, and say how far its leg lands from the recorded one. No Blender, about a minute on eight cores: just bones-gator osim_analysis.zip "Hutchinson Trex SIMM 2005-2013.zip" --verify
bones-gator STEPS LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_gator.py --steps "{{ STEPS }}" --leg "{{ LEG }}" {{ FLAGS }}

# Draw the recorded leg with the rule's leg over it and, with --film, film the step. Needs what bones-gator wrote
bones-gator-view *FLAGS:
    {{ HEADLESS }} tools/bones_gator_view.py -- {{ FLAGS }}

# Stage a made-up leg, open the saved scene again, hold every bone against the arrays at every moment, and see nine spoiled scenes noticed, with no deposit
bones-gator-check:
    {{ HEADLESS }} tools/bones_gator_view.py -- --self-test

# Give the same rule the hips and feet of a walking and a running tinamou, and say how far its leg lands from the filmed one. No Blender, about a minute on eight cores: just bones-bird pcbi.1008843.s006.zip --verify
bones-bird FILE *FLAGS:
    {{ PYTHON }} -I tools/bones_bird.py --bird "{{ FILE }}" {{ FLAGS }}

# Draw the bird's filmed leg with the rule's leg over it and, with --film, film the walk. Needs what bones-bird wrote
bones-bird-view *FLAGS:
    {{ HEADLESS }} tools/bones_bird_view.py -- {{ FLAGS }}

# Stage a made-up leg on the bird's page, open the saved scene again, hold every bone against the arrays at every moment, and see nine spoiled scenes noticed, with no deposit
bones-bird-check:
    {{ HEADLESS }} tools/bones_bird_view.py -- --self-test

# Walk the published Tyrannosaurus leg let out at the hip by four amounts, and count the frames in which its bones pass through each other. Needs the bones under build/. No Blender, about three minutes: just bones-let-out "Hutchinson Trex SIMM 2005-2013.zip" --jobs 8 --verify
bones-let-out LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_let_out.py --leg "{{ LEG }}" {{ FLAGS }}

# Draw those walks from in front with every bone that passes through another marked and, with --film, film them. bones-clear-check covers the staging. Needs what bones-let-out wrote: just bones-let-out-view --publish docs/bones/v21 --film
bones-let-out-view *FLAGS:
    {{ HEADLESS }} tools/bones_let_out_view.py -- {{ FLAGS }}

# Hang the adult's rounded skin on the walk it had and on the one let out at the hip, and say how the bones fit it, where the legs' skins meet and what the tail's weight does on each. Needs what bones-skin-read, bones-round, bones-tail and bones-let-out wrote. No Blender, six to eight minutes on eight cores: just bones-new-walk --verify
bones-new-walk *FLAGS:
    {{ PYTHON }} tools/bones_new_walk.py {{ FLAGS }}

# Draw the adult on both walks in its hide and, with --film, film it. Needs what bones-new-walk wrote and the thirteenth refit's study: just bones-new-walk-view --publish docs/bones/v22 --film
bones-new-walk-view *FLAGS:
    {{ HEADLESS }} tools/bones_new_walk_view.py -- {{ FLAGS }}

# Hang a made-up animal on two walks, open the saved scene again, hold both against the arrays, and see seven spoiled scenes noticed, with no study
bones-new-walk-check:
    {{ HEADLESS }} tools/bones_new_walk_view.py -- --self-test

# Ask one stride of a walking tinamou how far its weight goes toward each foot, ask the Tyrannosaurus's walk the same, and hold both to a pendulum. Needs what bones-let-out wrote. No Blender, a few seconds: just bones-sway pcbi.1008843.s006.zip --verify
bones-sway FILE *FLAGS:
    {{ PYTHON }} -I tools/bones_sway.py --bird "{{ FILE }}" {{ FLAGS }}

# Draw both walks over the paths of their weight and, with --film, film them. Needs what bones-sway wrote: just bones-sway-view --publish docs/bones/v23 --film
bones-sway-view *FLAGS:
    {{ HEADLESS }} tools/bones_sway_view.py -- {{ FLAGS }}

# Walk two made-up animals on that page, open the saved scene again, hold every bone, footprint and weight against the arrays, and see seventeen spoiled scenes noticed, with no deposit
bones-sway-check:
    {{ HEADLESS }} tools/bones_sway_view.py -- --self-test

# Try a rule that keeps the body going over each foot on a walking tinamou, then walk the Tyrannosaurus leg by it at four paces and with longer steps, beside the walk in use. Needs what bones-inventory and bones-let-out wrote. No Blender, about three minutes on eight cores: just bones-fall "Hutchinson Trex SIMM 2005-2013.zip" pcbi.1008843.s006.zip --verify
bones-fall LEG BIRD *FLAGS:
    {{ PYTHON }} -I tools/bones_fall.py --leg "{{ LEG }}" --bird "{{ BIRD }}" {{ FLAGS }}

# Draw the walk in use above the new one and, with --film, film them, first in step and then each at its own pace. Needs what bones-fall wrote: just bones-fall-view --walk strides --publish docs/bones/v24 --film
bones-fall-view *FLAGS:
    {{ HEADLESS }} tools/bones_fall_view.py -- {{ FLAGS }}

# Walk two made-up walks on that page, open the saved scenes again, hold them and the bird's picture against the arrays, and see ten spoiled scenes noticed, with nothing built
bones-fall-check:
    {{ HEADLESS }} tools/bones_fall_view.py -- --self-test

# Hang the adult's rounded skin on one stride of the walk in use and of the walk that keeps going, with both of its steps, and say how the bones fit it, where the legs' skins meet and how far it is pulled. Needs what bones-skin-read, bones-round, bones-new-walk and bones-fall wrote. No Blender, about three minutes on eight cores: just bones-fall-skin --verify
bones-fall-skin *FLAGS:
    {{ PYTHON }} tools/bones_fall_skin.py {{ FLAGS }}

# Draw the adult on the three walks in its hide and, with --film, film it, first in step and then each at its own pace. Needs what bones-fall-skin wrote and the thirteenth refit's study: just bones-fall-skin-view --publish docs/bones/v25 --film
bones-fall-skin-view *FLAGS:
    {{ HEADLESS }} tools/bones_fall_skin_view.py -- {{ FLAGS }}

# Hang a made-up animal on three walks, open the saved scene again, hold it and the film's order against the arrays, and see six spoiled scenes noticed, with no study
bones-fall-skin-check:
    {{ HEADLESS }} tools/bones_fall_skin_view.py -- --self-test

# Say how much of the legs' skin is inside the belly and the tail on the walk the Tyrannosaurus had and on the one it goes over to, and ask the tail's study again from there. Needs what bones-skin-read, bones-round, bones-fall and bones-fall-skin wrote. No Blender, about a minute on eight cores: just bones-go-over --verify
bones-go-over *FLAGS:
    {{ PYTHON }} tools/bones_go_over.py {{ FLAGS }}

# Draw three level slices through the animal and four moments of its new step and, with --film, film the old walk above the new. Needs what bones-go-over wrote and the frames of bones-fall-skin-view --film: just bones-go-over-view --publish docs/bones/v26 --film
bones-go-over-view *FLAGS:
    {{ HEADLESS }} tools/bones_go_over_view.py -- {{ FLAGS }}

# Paint a made-up slice and put two made-up walks in order at their own paces, with no study
bones-go-over-check:
    {{ HEADLESS }} tools/bones_go_over_view.py -- --self-test

# Make room for the knees beside the belly on a copy of the adult's skin, and ask it what bones-go-over asked. Needs what bones-skin-read, bones-round, bones-fall, bones-fall-skin and bones-go-over wrote. No Blender, about a minute and a half on eight cores: just bones-room --verify
bones-room *FLAGS:
    {{ PYTHON }} tools/bones_room.py {{ FLAGS }}

# Draw three level cuts and one moment before and after and, with --film, film the walk with both skins. Needs what bones-room wrote and the thirteenth refit's study: just bones-room-view --publish docs/bones/v27 --film
bones-room-view *FLAGS:
    {{ HEADLESS }} tools/bones_room_view.py -- {{ FLAGS }}

# Hang a made-up tube in two shapes, open the saved scene again, hold it and the film's order against the arrays, and see six spoiled scenes noticed, with no study
bones-room-check:
    {{ HEADLESS }} tools/bones_room_view.py -- --self-test

# Carry the walking Tyrannosaurus's lifted foot past the one it stands on, by the way that is least longer than the one it goes now, and say how three living animals carry theirs. Needs the leg's, the tinamou's and the alligator's deposits, and what bones-skin-read, bones-round, bones-fall and bones-room wrote. No Blender, about four minutes on eight cores: just bones-pass "Hutchinson Trex SIMM 2005-2013.zip" pcbi.1008843.s006.zip osim_analysis.zip --verify
bones-pass LEG BIRD STEPS *FLAGS:
    {{ PYTHON }} -I tools/bones_pass.py --leg "{{ LEG }}" --bird "{{ BIRD }}" --steps "{{ STEPS }}" {{ FLAGS }}

# Chart how high and how far out each foot goes, draw one moment on both walks and, with --film, film them beside each other. Needs what bones-pass wrote and the thirteenth refit's study: just bones-pass-view --publish docs/bones/v28 --film
bones-pass-view *FLAGS:
    {{ HEADLESS }} tools/bones_pass_view.py -- {{ FLAGS }}

# Hang a made-up tube on two walks, open the saved scene again, hold it and a made-up chart against their numbers, and see nine spoiled ones noticed, with no study
bones-pass-check:
    {{ HEADLESS }} tools/bones_pass_view.py -- --self-test

# Tell the rule that poses the leg eight numbers about a living bird's or alligator's walk in place of the recording, and say how far its knee then lands from the recorded one. Needs both deposits and what bones-fall wrote. No Blender, about two minutes on eight cores: just bones-few pcbi.1008843.s006.zip osim_analysis.zip --verify
bones-few BIRD STEPS *FLAGS:
    {{ PYTHON }} -I tools/bones_few.py --bird "{{ BIRD }}" --steps "{{ STEPS }}" {{ FLAGS }}

# Draw both animals' legs with the rule's over them, told everything and told eight numbers, chart what that costs and, with --film, film both strides. Needs what bones-few wrote: just bones-few-view --publish docs/bones/v29 --film
bones-few-view *FLAGS:
    {{ HEADLESS }} tools/bones_few_view.py -- {{ FLAGS }}

# Stage made-up boxes for both animals' pages, open each saved scene again, hold it and a made-up chart against their numbers, and see twenty-four spoiled ones noticed, with no deposit
bones-few-check:
    {{ HEADLESS }} tools/bones_few_view.py -- --self-test

# Set a living bird's feet under its weight, by what its parts weigh, and walk the Tyrannosaurus with its weight at each place others have worked out for it. Needs both deposits and what bones-fall wrote. No Blender, about a minute on eight cores: just bones-under pcbi.1008843.s006.zip "Hutchinson Trex SIMM 2005-2013.zip" --verify
bones-under BIRD LEG *FLAGS:
    {{ PYTHON }} -I tools/bones_under.py --bird "{{ BIRD }}" --leg "{{ LEG }}" {{ FLAGS }}

# Draw the Tyrannosaurus's legs under four of those weights, chart where the bird's feet are set and how far the knee goes and, with --film, film the four walks. Needs what bones-under wrote: just bones-under-view --publish docs/bones/v30 --film
bones-under-view *FLAGS:
    {{ HEADLESS }} tools/bones_under_view.py -- {{ FLAGS }}

# Stage four made-up walks and two made-up charts, open the saved scene again, hold them to their numbers, and see sixteen spoiled ones noticed, with no deposit
bones-under-check:
    {{ HEADLESS }} tools/bones_under_view.py -- --self-test

# Move a living bird's hips over its feet as a falling body goes, as a standing one does and at an even pace, and say which puts its knee nearest to where it was. Needs the deposit and what bones-fall wrote. No Blender, under a minute on eight cores: just bones-over pcbi.1008843.s006.zip --verify
bones-over BIRD *FLAGS:
    {{ PYTHON }} -I tools/bones_over.py --bird "{{ BIRD }}" {{ FLAGS }}

# Draw the walking bird's leg with the rule's over it, falling and standing, chart how far off the knee is and, with --film, film the stride. Needs what bones-over wrote: just bones-over-view --publish docs/bones/v31 --film
bones-over-view *FLAGS:
    {{ HEADLESS }} tools/bones_over_view.py -- {{ FLAGS }}

# Stage a made-up leg both ways and a made-up chart, open the saved scene again, hold them to their numbers, and see fifteen spoiled ones noticed, with no deposit
bones-over-check:
    {{ HEADLESS }} tools/bones_over_view.py -- --self-test

# Tell every alligator only how the others walk, and then how a bird does, and say how far off its knee is. Needs both deposits. No Blender, about two minutes on eight cores: just bones-kin pcbi.1008843.s006.zip osim_analysis.zip --verify
bones-kin BIRD GATOR *FLAGS:
    {{ PYTHON }} -I tools/bones_kin.py --bird "{{ BIRD }}" --steps "{{ GATOR }}" {{ FLAGS }}

# Draw an alligator's leg told its relatives' walks and told a bird's, chart every animal's knee and hip and, with --film, film the step. Needs what bones-kin wrote: just bones-kin-view --publish docs/bones/v32 --film
bones-kin-view *FLAGS:
    {{ HEADLESS }} tools/bones_kin_view.py -- {{ FLAGS }}

# Stage a made-up leg both ways and two made-up charts, open the saved scene again, hold them to their numbers, and see twenty-one spoiled ones noticed, with no deposit
bones-kin-check:
    {{ HEADLESS }} tools/bones_kin_view.py -- --self-test

# Find how far each living leg reaches, hold guessed walks to it, and walk an alligator's leg enlarged to a Deinosuchus's size at two heights. Needs both deposits. No Blender, about two minutes on eight cores: just bones-far pcbi.1008843.s006.zip osim_analysis.zip --verify
bones-far BIRD GATOR *FLAGS:
    {{ PYTHON }} -I tools/bones_far.py --bird "{{ BIRD }}" --steps "{{ GATOR }}" {{ FLAGS }}

# Draw the enlarged leg walking with its hips low and high, chart stride over hip height and, with --film, film both. Needs what bones-far wrote: just bones-far-view --publish docs/bones/v33 --film
bones-far-view *FLAGS:
    {{ HEADLESS }} tools/bones_far_view.py -- {{ FLAGS }}

# Stage a made-up animal walking at two heights and a made-up chart, open the saved scene again, hold them to their numbers, and see eighteen spoiled ones noticed, with no deposit
bones-far-check:
    {{ HEADLESS }} tools/bones_far_view.py -- --self-test

# Find about which point living feet turn while they stand, and hold alligators' and a bird's knees to the rule with its foot turning there. Needs both deposits. No Blender, about four minutes on eight cores: just bones-roll pcbi.1008843.s006.zip osim_analysis.zip --verify
bones-roll BIRD GATOR *FLAGS:
    {{ PYTHON }} -I tools/bones_roll.py --bird "{{ BIRD }}" --steps "{{ GATOR }}" {{ FLAGS }}

# Draw a living alligator's leg with the rule's over it with either foot, chart the knee over the point the foot turns about and, with --film, film the step. Needs what bones-roll wrote: just bones-roll-view --publish docs/bones/v34 --film
bones-roll-view *FLAGS:
    {{ HEADLESS }} tools/bones_roll_view.py -- {{ FLAGS }}

# Stage a made-up leg with two feet and a made-up chart, open the saved scene again, hold them to their numbers, and see nineteen spoiled ones noticed, with no deposit
bones-roll-check:
    {{ HEADLESS }} tools/bones_roll_view.py -- --self-test

# Hold the published angles of living alligators' limbs, read two ways, against the same steps recorded in full. Needs both tables and the alligator deposit. No Blender, a few seconds: just bones-tipped "Tables A3-12_limb joint angles.xlsx" "Tables A1-2_body size speed and stride parameters.xlsx" osim_analysis.zip --verify
bones-tipped ANGLES SIZES GATOR *FLAGS:
    {{ PYTHON }} -I tools/bones_tipped.py --angles "{{ ANGLES }}" --sizes "{{ SIZES }}" --steps "{{ GATOR }}" {{ FLAGS }}

# Draw a recorded step with the same leg set by its published angles read two ways, chart how far off each is and, with --film, film the step. Needs what bones-tipped wrote: just bones-tipped-view --publish docs/bones/v35 --film
bones-tipped-view *FLAGS:
    {{ HEADLESS }} tools/bones_tipped_view.py -- {{ FLAGS }}

# Stage a made-up leg read two ways and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty spoiled ones noticed, with no deposit
bones-tipped-check:
    {{ HEADLESS }} tools/bones_tipped_view.py -- --self-test

# Ask where an alligator's elbow goes, told only where its wrist was, and set a scanned front leg by one living step. Needs both tables, the alligator deposit and the scan. No Blender, half a minute: just bones-fore "Tables A3-12_limb joint angles.xlsx" "Tables A1-2_body size speed and stride parameters.xlsx" osim_analysis.zip Alligator.zip --verify
bones-fore ANGLES SIZES GATOR SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_fore.py --angles "{{ ANGLES }}" --sizes "{{ SIZES }}" --steps "{{ GATOR }}" --scan "{{ SCAN }}" {{ FLAGS }}

# Draw a scanned front leg in a living step with the elbow put two ways, chart how far off each animal's elbow and knee are and, with --film, film the step. Needs what bones-fore wrote: just bones-fore-view --publish docs/bones/v36 --film
bones-fore-view *FLAGS:
    {{ HEADLESS }} tools/bones_fore_view.py -- {{ FLAGS }}

# Stage a made-up front leg and a made-up chart, open the saved scene again, hold them to their numbers, and see seventeen spoiled ones noticed, with no deposit
bones-fore-check:
    {{ HEADLESS }} tools/bones_fore_view.py -- --self-test

# Ask how much of an alligator's front step its shoulder and elbow make, and walk a scanned one on four legs with its shoulders sliding and still. Needs what bones-fore needs. No Blender, ten seconds: just bones-four "Tables A3-12_limb joint angles.xlsx" "Tables A1-2_body size speed and stride parameters.xlsx" osim_analysis.zip Alligator.zip --verify
bones-four ANGLES SIZES GATOR SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_four.py --angles "{{ ANGLES }}" --sizes "{{ SIZES }}" --steps "{{ GATOR }}" --scan "{{ SCAN }}" {{ FLAGS }}

# Draw the scanned alligator walking on four legs both ways, chart how much of the step the arm makes and, with --film, film the walk. Needs what bones-four wrote: just bones-four-view --publish docs/bones/v37 --film
bones-four-view *FLAGS:
    {{ HEADLESS }} tools/bones_four_view.py -- {{ FLAGS }}

# Stage a made-up animal on four legs and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty spoiled ones noticed, with no deposit
bones-four-check:
    {{ HEADLESS }} tools/bones_four_view.py -- --self-test

# Join the scanned alligator's pieces of skin, with its right limbs again as its left ones, into one closed skin. Ten seconds: just bones-coat-join Alligator.zip
bones-coat-join SCAN *FLAGS:
    {{ HEADLESS }} tools/bones_coat_join.py -- --scan "{{ SCAN }}" {{ FLAGS }}

# Hang that skin on the scanned alligator's bones, walk it, and say how well it keeps its shape. Needs what bones-coat-join and bones-four wrote. No Blender, twenty seconds on eight cores: just bones-coat Alligator.zip --verify
bones-coat SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_coat.py --scan "{{ SCAN }}" {{ FLAGS }}

# Draw the scanned alligator walking in its skin, with its bones inside, chart how thick its joints stay and, with --film, film the walk. Needs what bones-coat wrote: just bones-coat-view --publish docs/bones/v39 --film
bones-coat-view *FLAGS:
    {{ HEADLESS }} tools/bones_coat_view.py -- {{ FLAGS }}

# Join made-up boxes into a skin, read a made-up scan of every animal, stage a made-up limb in its skin and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-one spoiled ones noticed, with no scan
bones-coat-check:
    {{ HEADLESS }} tools/bones_coat_join.py -- --self-test
    {{ HEADLESS }} tools/bones_coat_view.py -- --self-test

# Lay the scanned alligator's bones on the scanned caiman's and write where the caiman's mirrors stand. Ten seconds: just bones-tailor-fit Alligator.zip Caiman.zip
bones-tailor-fit BASE OTHER *FLAGS:
    {{ PYTHON }} -I tools/bones_tailor.py --base "{{ BASE }}" --other "{{ OTHER }}" --fit {{ FLAGS }}

# Join the scanned caiman's pieces of skin into one closed skin, its left limbs again as its right ones. Needs what bones-tailor-fit wrote: just bones-tailor-join Caiman.zip
bones-tailor-join OTHER *FLAGS:
    {{ HEADLESS }} tools/bones_coat_join.py -- --animal caiman --scan "{{ OTHER }}" --mirrors build/bones/v40/fit.npz --out build/bones/v40/caiman.npz {{ FLAGS }}

# Cut the alligator's skin to the caiman's bones and hold it to the caiman's own. Needs what bones-coat-join and bones-tailor-join wrote. No Blender, forty seconds on ten cores: just bones-tailor Alligator.zip Caiman.zip scripts.zip --verify
bones-tailor BASE OTHER VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_tailor.py --base "{{ BASE }}" --other "{{ OTHER }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Draw the alligator, its skin on the caiman's bones and the caiman, chart how much room each part takes and, with --film, film the three. Needs what bones-tailor wrote: just bones-tailor-view --publish docs/bones/v40 --film
bones-tailor-view *FLAGS:
    {{ HEADLESS }} tools/bones_tailor_view.py -- {{ FLAGS }}

# Stage three made-up animals and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-six spoiled ones noticed, with no scan
bones-tailor-check:
    {{ HEADLESS }} tools/bones_tailor_view.py -- --self-test

# Ask whether one number tells how lean an animal is, and draw the alligator's skin in and let it out over the caiman's bones by it. Needs what bones-coat-join and bones-tailor-join wrote. No Blender, a minute on ten cores: just bones-lean Alligator.zip Caiman.zip scripts.zip --verify
bones-lean BASE OTHER VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_lean.py --base "{{ BASE }}" --other "{{ OTHER }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Draw the three settings over the caiman in its own skin, chart them and, with --film, film the number being turned. Needs what bones-lean wrote: just bones-lean-view --publish docs/bones/v41 --film
bones-lean-view *FLAGS:
    {{ HEADLESS }} tools/bones_lean_view.py -- {{ FLAGS }}

# Stage a made-up animal at three settings and a made-up chart, open the saved scene again, hold them to their numbers, and see forty-six spoiled ones noticed, with no scan
bones-lean-check:
    {{ HEADLESS }} tools/bones_lean_view.py -- --self-test

# Find where each piece of the scanned chicken lay before its authors set it straight, and write it down. No Blender, a minute on ten cores: just bones-mend-fit Chicken.zip
bones-mend-fit SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_mend.py --scan "{{ SCAN }}" --fit {{ FLAGS }}

# Join the scanned chicken's pieces of skin, as they lay, into one closed skin, its right limbs again as its left ones. Needs what bones-mend-fit wrote: just bones-mend-join Chicken.zip
bones-mend-join SCAN *FLAGS:
    {{ HEADLESS }} tools/bones_coat_join.py -- --animal chicken --scan "{{ SCAN }}" --mirrors build/bones/v42/fit.npz --out build/bones/v42/chicken.npz {{ FLAGS }}

# Put the scanned chicken back as it lay, and ask its bones whether they agree. Needs what bones-mend-fit and bones-mend-join wrote. No Blender, a minute and a quarter on ten cores: just bones-mend Chicken.zip --verify
bones-mend SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_mend.py --scan "{{ SCAN }}" {{ FLAGS }}

# Draw the chicken as published, as it lay and in one skin, chart how its cuts match and, with --film, film the pieces going back. Needs what bones-mend wrote: just bones-mend-view --publish docs/bones/v42 --film
bones-mend-view *FLAGS:
    {{ HEADLESS }} tools/bones_mend_view.py -- {{ FLAGS }}

# Stage a made-up animal in pieces and a made-up chart, open the saved scene again, hold them to their numbers, and see forty-one spoiled ones noticed, with no scan
bones-mend-check:
    {{ HEADLESS }} tools/bones_mend_view.py -- --self-test

# Join the scanned chicken's skin again with its toes apart, so that they can spread. Needs what bones-mend-fit wrote: just bones-chicken-join Chicken.zip
bones-chicken-join SCAN *FLAGS:
    {{ HEADLESS }} tools/bones_coat_join.py -- --animal chicken-toes-apart --scan "{{ SCAN }}" --mirrors build/bones/v42/fit.npz --out build/bones/v43/apart.npz {{ FLAGS }}

# Walk the scanned chicken in that skin by a tinamou's stride, brought to published chickens' angles, and say how well the skin keeps its shape. Needs what bones-mend-join, bones-mend and bones-chicken-join wrote. No Blender, half a minute on ten cores: just bones-chicken pcbi.1008843.s006.zip --verify
bones-chicken BIRD *FLAGS:
    {{ PYTHON }} -I tools/bones_chicken.py --bird "{{ BIRD }}" {{ FLAGS }}

# Draw the chicken walking in its skin, with its bones inside, chart how thick its joints stay and, with --film, film the walk. Needs what bones-chicken wrote: just bones-chicken-view --publish docs/bones/v43 --film
bones-chicken-view *FLAGS:
    {{ HEADLESS }} tools/bones_chicken_view.py -- {{ FLAGS }}

# Stage a made-up limb in its skin and a made-up chart, open the saved scene again, hold them to their numbers, and see fifteen spoiled ones noticed, with no scan
bones-chicken-check:
    {{ HEADLESS }} tools/bones_chicken_view.py -- --self-test

# Put the scanned alligator's tail bones, published straight, back where the scan had them, and see what that changes. Needs what bones-coat-join, bones-coat and bones-tailor-join wrote. No Blender, a minute and a quarter on ten cores: just bones-tail-back Alligator.zip Caiman.zip --verify
bones-tail-back SCAN OTHER *FLAGS:
    {{ PYTHON }} -I tools/bones_tail_back.py --scan "{{ SCAN }}" --other "{{ OTHER }}" {{ FLAGS }}

# Draw the tail as published, as Bones V39 had it and as it lay, chart how each length stands out and, with --film, film the lengths going back and the two walks. Needs what bones-tail-back wrote: just bones-tail-back-view --publish docs/bones/v44 --film
bones-tail-back-view *FLAGS:
    {{ HEADLESS }} tools/bones_tail_back_view.py -- {{ FLAGS }}

# Stage a made-up tail in three states and a made-up chart, open the saved scene again, hold them to their numbers, and see forty-five spoiled ones noticed, with no scan
bones-tail-back-check:
    {{ HEADLESS }} tools/bones_tail_back_view.py -- --self-test

# Let the scanned alligator's back and tail swing as it walks, by what living alligators' hips do. Needs what bones-coat-join, bones-four and bones-tail-back wrote. No Blender, half a minute: just bones-wave osim_analysis.zip Alligator.zip --verify
bones-wave STEPS SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_wave.py --steps "{{ STEPS }}" --scan "{{ SCAN }}" {{ FLAGS }}

# Draw the walk from above, straight and bent, chart how the hips swing in every recorded step and, with --film, film the two walks. Needs what bones-wave and bones-tail-back wrote: just bones-wave-view --publish docs/bones/v45 --film
bones-wave-view *FLAGS:
    {{ HEADLESS }} tools/bones_wave_view.py -- {{ FLAGS }}

# Stage a made-up walk from above and a made-up chart, open the saved scenes again, hold them to their numbers, and see twenty-nine spoiled ones noticed, with no scan
bones-wave-check:
    {{ HEADLESS }} tools/bones_wave_view.py -- --self-test

# Let the scanned alligator's tail down to the ground by its own weight, as stiff as a photographed alligator's, and trail it behind the walk. Needs what bones-tail-back and bones-wave wrote. No Blender, half a minute: just bones-droop --verify
bones-droop *FLAGS:
    {{ PYTHON }} -I tools/bones_droop.py {{ FLAGS }}

# Draw the walk with its tail level and let down, chart the tail against the photographed one and, with --film, film the two walks. Needs what bones-droop and bones-wave wrote: just bones-droop-view --publish docs/bones/v46 --film
bones-droop-view *FLAGS:
    {{ HEADLESS }} tools/bones_droop_view.py -- {{ FLAGS }}

# Stage a made-up walk and a made-up chart of tails, open the saved scenes again, hold them to their numbers, and see twenty-seven spoiled ones noticed, with no scan
bones-droop-check:
    {{ HEADLESS }} tools/bones_droop_view.py -- --self-test

# Bend the scanned chicken's neck at its joints and hold its head still over the ground as a filmed chicken does, on a level back, and say how well the skin follows. Needs what bones-mend and bones-chicken-join wrote. No Blender, a minute and a half: just bones-steady pcbi.1008843.s006.zip --verify
bones-steady BIRD *FLAGS:
    {{ PYTHON }} -I tools/bones_steady.py --bird "{{ BIRD }}" {{ FLAGS }}

# Draw the chicken walking with its neck stiff and with its head held still, chart its eye against a filmed chicken's and, with --film, film the two walks past a camera that stands still. Needs what bones-steady and bones-chicken wrote: just bones-steady-view --publish docs/bones/v47 --film
bones-steady-view *FLAGS:
    {{ HEADLESS }} tools/bones_steady_view.py -- {{ FLAGS }}

# Stage a made-up walk and a made-up chart of an eye, open the saved scenes again, hold them to their numbers, and see twenty-eight spoiled ones noticed, with no scan
bones-steady-check:
    {{ HEADLESS }} tools/bones_steady_view.py -- --self-test

# Fold the walking chicken's wings on the hinges the scan has, as a photographed living chicken's lie, and say how well the skin follows. Needs what bones-mend, bones-chicken-join and bones-steady wrote. No Blender, half a minute: just bones-wing --verify
bones-wing *FLAGS:
    {{ PYTHON }} -I tools/bones_wing.py {{ FLAGS }}

# Draw the chicken walking with its wings half open and folded, chart the folded wing against the photograph, fossil birds and two skeletons and, with --film, film the folding and the two walks. Needs what bones-wing wrote: just bones-wing-view --publish docs/bones/v48 --film
bones-wing-view *FLAGS:
    {{ HEADLESS }} tools/bones_wing_view.py -- {{ FLAGS }}

# Stage a made-up wing half open, folded and folding and a made-up chart, open the saved scenes again, hold them to their numbers, and see forty spoiled ones noticed, with no scan
bones-wing-check:
    {{ HEADLESS }} tools/bones_wing_view.py -- --self-test

# Put the scanned tinamou's bones back where they lay, and write where its missing leg and wing are seen. No Blender, half a minute on ten cores: just bones-tinamou-fit Tinamou.zip
bones-tinamou-fit SCAN *FLAGS:
    {{ PYTHON }} -I tools/bones_tinamou.py --scan "{{ SCAN }}" --fit {{ FLAGS }}

# Join the scanned tinamou's pieces of skin into one closed skin, its other leg and wing seen in a mirror. Needs what bones-tinamou-fit wrote: just bones-tinamou-join Tinamou.zip
bones-tinamou-join SCAN *FLAGS:
    {{ HEADLESS }} tools/bones_coat_join.py -- --animal tinamou --scan "{{ SCAN }}" --mirrors build/bones/v49/fit.npz --out build/bones/v49/own.npz {{ FLAGS }}

# Cut the chicken's skin to the tinamou's bones and hold it to the tinamou's own. Needs what bones-mend, bones-wing, bones-tinamou-fit and bones-tinamou-join wrote. No Blender, half a minute on ten cores: just bones-tinamou Tinamou.zip scripts.zip --verify
bones-tinamou SCAN VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_tinamou.py --scan "{{ SCAN }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Draw the chicken, its skin on the tinamou's bones and the tinamou, paint and chart how far the two skins are apart and, with --film, film the one becoming the other. Needs what bones-tinamou wrote: just bones-tinamou-view --publish docs/bones/v49 --film
bones-tinamou-view *FLAGS:
    {{ HEADLESS }} tools/bones_tinamou_view.py -- {{ FLAGS }}

# Stage three made-up birds, slices and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-nine spoiled ones noticed, with no scan
bones-tinamou-check:
    {{ HEADLESS }} tools/bones_tinamou_view.py -- --self-test

# Lay the chicken's skin over the published outlines of a Velociraptor's bones and make the parts a chicken does not have. Needs what bones-mend and bones-wing wrote. No Blender, ten seconds on ten cores: just bones-velociraptor-lay Chicken.zip Theropods.zip scripts.zip
bones-velociraptor-lay CHICKEN THEROPODS VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_velociraptor.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" --lay {{ FLAGS }}

# Join those parts into one closed skin, take the edges off and let it out over the bones. Needs what bones-velociraptor-lay wrote
bones-velociraptor-join *FLAGS:
    {{ HEADLESS }} tools/bones_velociraptor_view.py -- --join {{ FLAGS }}

# Measure the joined skin, and try the way it was laid on the tinamou. Needs what bones-velociraptor-join, bones-tinamou-fit and bones-tinamou-join wrote. No Blender, half a minute on ten cores: just bones-velociraptor Chicken.zip Theropods.zip scripts.zip Tinamou.zip --verify
bones-velociraptor CHICKEN THEROPODS VOLUMES TINAMOU *FLAGS:
    {{ PYTHON }} -I tools/bones_velociraptor.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" --tinamou "{{ TINAMOU }}" {{ FLAGS }}

# Draw the Velociraptor beside the chicken, what of its skin is known and guessed, and the trial and, with --film, film it growing. Needs what bones-velociraptor wrote: just bones-velociraptor-view --publish docs/bones/v50 --film
bones-velociraptor-view *FLAGS:
    {{ HEADLESS }} tools/bones_velociraptor_view.py -- {{ FLAGS }}

# Join made-up boxes, stage them and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-two spoiled ones noticed, with no scan
bones-velociraptor-check:
    {{ HEADLESS }} tools/bones_velociraptor_view.py -- --self-test

# Lay the chicken's skin over the published outlines of a Microraptor's bones and make the parts a chicken does not have. Needs what bones-mend and bones-wing wrote. No Blender, ten seconds on ten cores: just bones-microraptor-lay Chicken.zip Theropods.zip scripts.zip
bones-microraptor-lay CHICKEN THEROPODS VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_microraptor.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" --lay {{ FLAGS }}

# Join those parts into one closed skin, take the edges off and let it out over the bones. Needs what bones-microraptor-lay wrote
bones-microraptor-join *FLAGS:
    {{ HEADLESS }} tools/bones_microraptor_view.py -- --join {{ FLAGS }}

# Measure the joined skin and hold its shin and its tail to two fossils. Needs what bones-microraptor-join wrote. No Blender, ten seconds on ten cores: just bones-microraptor Chicken.zip Theropods.zip scripts.zip --verify
bones-microraptor CHICKEN THEROPODS VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_microraptor.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Draw the Microraptor beside the chicken, what of its skin is known and guessed, and the fossils' chart and, with --film, film it growing. Needs what bones-microraptor wrote: just bones-microraptor-view --publish docs/bones/v51 --film
bones-microraptor-view *FLAGS:
    {{ HEADLESS }} tools/bones_microraptor_view.py -- {{ FLAGS }}

# Stage made-up boxes at this animal's size and a made-up chart of fossils, hold them to their numbers, and see twelve spoiled ones noticed, with no scan
bones-microraptor-check:
    {{ HEADLESS }} tools/bones_microraptor_view.py -- --self-test

# Lay the Velociraptor again with the chicken's neck straightened first and the root of its tail in the curve of a fossil. Needs what bones-mend and bones-wing wrote. No Blender, ten seconds on ten cores: just bones-velociraptor-neck-lay Chicken.zip Theropods.zip scripts.zip
bones-velociraptor-neck-lay CHICKEN THEROPODS VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_velociraptor_neck.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" --lay {{ FLAGS }}

# Join those parts as Bones V50's were joined. Needs what bones-velociraptor-neck-lay wrote
bones-velociraptor-neck-join *FLAGS:
    {{ HEADLESS }} tools/bones_velociraptor_view.py -- --join --pieces build/bones/v52/pieces.npz --skin build/bones/v52/skin.npz {{ FLAGS }}

# Measure the joined skin beside Bones V50's, its neck beside the chicken's and its tail beside a fossil's. Needs what the two above, bones-velociraptor-join and bones-microraptor-join wrote: just bones-velociraptor-neck Chicken.zip Theropods.zip scripts.zip --verify
bones-velociraptor-neck CHICKEN THEROPODS VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/bones_velociraptor_neck.py --chicken "{{ CHICKEN }}" --theropods "{{ THEROPODS }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Draw both drafts side by side and the tail's chart and, with --film, film them turning together. Needs what bones-velociraptor-neck wrote: just bones-velociraptor-neck-view --publish docs/bones/v52 --film
bones-velociraptor-neck-view *FLAGS:
    {{ HEADLESS }} tools/bones_velociraptor_neck_view.py -- {{ FLAGS }}

# Stage two made-up animals and a made-up chart of their tails, hold them to their numbers, and see eighteen spoiled ones noticed, with no scan
bones-velociraptor-neck-check:
    {{ HEADLESS }} tools/bones_velociraptor_neck_view.py -- --self-test

# Pose the published outlines of a Triceratops, lay the alligator's flesh over them and make the parts an alligator does not have. Needs the coat.npz bones-droop wrote. No Blender, ten seconds: just triceratops-lay Ornithischians.zip skull.glb Alligator.zip build/bones/v46/coat.npz scripts.zip
triceratops-lay OUTLINES SKULL ALLIGATOR RIG VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/triceratops.py --outlines "{{ OUTLINES }}" --skull "{{ SKULL }}" --alligator "{{ ALLIGATOR }}" --rig "{{ RIG }}" --volumes "{{ VOLUMES }}" --lay {{ FLAGS }}

# Join those parts into one closed skin, take the edges off and let it out over the outlines. Needs what triceratops-lay wrote. Half a minute
triceratops-join *FLAGS:
    {{ HEADLESS }} tools/triceratops_view.py -- --join {{ FLAGS }}

# Measure the joined skin, and try the flesh on a caiman. Needs what triceratops-join wrote. No Blender, ten seconds: just triceratops Ornithischians.zip skull.glb Alligator.zip build/bones/v46/coat.npz scripts.zip Caiman.zip --verify
triceratops OUTLINES SKULL ALLIGATOR RIG VOLUMES CAIMAN *FLAGS:
    {{ PYTHON }} -I tools/triceratops.py --outlines "{{ OUTLINES }}" --skull "{{ SKULL }}" --alligator "{{ ALLIGATOR }}" --rig "{{ RIG }}" --volumes "{{ VOLUMES }}" --caiman "{{ CAIMAN }}" {{ FLAGS }}

# Draw the Triceratops beside a person, what each part of its skin comes from, and the trial and, with --film, film it. Needs what triceratops wrote: just triceratops-view --publish docs/triceratops/v1 --film
triceratops-view *FLAGS:
    {{ HEADLESS }} tools/triceratops_view.py -- {{ FLAGS }}

# Join a made-up animal from boxes, stage it and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-seven spoiled ones noticed, with no scan
triceratops-check:
    {{ HEADLESS }} tools/triceratops_view.py -- --self-test

# Give the Triceratops new lower legs: with --lay make its parts, and once they are joined measure them beside V1. Needs what triceratops-join wrote. No Blender, ten seconds: just triceratops-legs Ornithischians.zip skull.glb Alligator.zip build/bones/v46/coat.npz scripts.zip --lay
triceratops-legs OUTLINES SKULL ALLIGATOR RIG VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/triceratops_legs.py --outlines "{{ OUTLINES }}" --skull "{{ SKULL }}" --alligator "{{ ALLIGATOR }}" --rig "{{ RIG }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Join the parts of the Triceratops with new lower legs. Needs what triceratops-legs --lay wrote. Half a minute
triceratops-legs-join:
    {{ HEADLESS }} tools/triceratops_view.py -- --join --pieces build/triceratops/v2/pieces.npz --skin build/triceratops/v2/skin.npz

# Draw the two Triceratops at the same angles, their legs close to and why V1's calf bulged and, with --film, film them. Needs both versions joined: just triceratops-legs-view --publish docs/triceratops/v2 --film
triceratops-legs-view *FLAGS:
    {{ HEADLESS }} tools/triceratops_legs_view.py -- {{ FLAGS }}

# Stage two made-up animals of boxes and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-five spoiled ones noticed, with no scan
triceratops-legs-check:
    {{ HEADLESS }} tools/triceratops_legs_view.py -- --self-test

# Give the Triceratops new upper arms and feet: with --lay make its parts, and once they are joined measure them beside V2. Needs what triceratops-legs-join wrote. No Blender, ten seconds: just triceratops-feet Ornithischians.zip skull.glb Alligator.zip build/bones/v46/coat.npz scripts.zip --lay
triceratops-feet OUTLINES SKULL ALLIGATOR RIG VOLUMES *FLAGS:
    {{ PYTHON }} -I tools/triceratops_feet.py --outlines "{{ OUTLINES }}" --skull "{{ SKULL }}" --alligator "{{ ALLIGATOR }}" --rig "{{ RIG }}" --volumes "{{ VOLUMES }}" {{ FLAGS }}

# Join the parts of the Triceratops with new upper arms and feet. Needs what triceratops-feet --lay wrote. Half a minute
triceratops-feet-join:
    {{ HEADLESS }} tools/triceratops_view.py -- --join --pieces build/triceratops/v3/pieces.npz --skin build/triceratops/v3/skin.npz

# Draw V2 and V3 of the Triceratops at the same angles, their feet and front legs close to and how full an upper arm could be and, with --film, film them. Needs both versions joined: just triceratops-feet-view --publish docs/triceratops/v3 --film
triceratops-feet-view *FLAGS:
    {{ HEADLESS }} tools/triceratops_feet_view.py -- {{ FLAGS }}

# Stage two made-up animals of boxes with a hoof and a made-up chart, open the saved scene again, hold them to their numbers, and see thirty-seven spoiled ones noticed, with no scan
triceratops-feet-check:
    {{ HEADLESS }} tools/triceratops_feet_view.py -- --self-test

# Play a living alligator's recorded stride on the scanned alligator's hip, and ask which of Alligator V7's figures stand. Needs the deposit, and the builds of Alligator V4 and V7. No Blender, half a minute on eight cores: just bones-thigh osim_analysis.zip --verify
bones-thigh GATOR *FLAGS:
    {{ PYTHON }} -I tools/bones_thigh.py --steps "{{ GATOR }}" --built build {{ FLAGS }}

# Draw the recorded thigh under Alligator V7's, chart how it is turned and how long the short muscle is and, with --film, film the stride. Needs what bones-thigh wrote: just bones-thigh-view --publish docs/bones/v38 --film
bones-thigh-view *FLAGS:
    {{ HEADLESS }} tools/bones_thigh_view.py -- {{ FLAGS }}

# Stage a made-up hip through a stride and a made-up chart, open the saved scene again, hold them to their numbers, and see twenty-two spoiled ones noticed, with no scan
bones-thigh-check:
    {{ HEADLESS }} tools/bones_thigh_view.py -- --self-test

# Measure by direction how far skin stands off the hulls of its bones, on a scanned alligator and on the adult and each refit of it. From the study rex-knees built: just body-direction Alligator.zip scripts.zip --verify
body-direction ARCHIVE TABLES *FLAGS:
    {{ HEADLESS }} tools/rex_skins.py
    {{ PYTHON }} -I tools/bodyvolume/direction.py {{ quote(ARCHIVE) }} --tables {{ quote(TABLES) }} --skins build/body-volume/direction-v1 --work build/body-volume/direction-v1/work --out docs/body-volume/direction-v1 {{ FLAGS }}

# Measure by direction three scanned animals of one record, an alligator, a caiman and a chicken, beside the refit the first study measured. No Blender: just body-direction-scans Alligator.zip Caiman.zip Chicken.zip scripts.zip --verify
body-direction-scans ALLIGATOR CAIMAN CHICKEN TABLES *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/direction_scans.py --scan alligator={{ quote(ALLIGATOR) }} --scan caiman={{ quote(CAIMAN) }} --scan chicken={{ quote(CHICKEN) }} --tables {{ quote(TABLES) }} --first docs/body-volume/direction-v1/results.json --work build/body-volume/direction-v2/work --out docs/body-volume/direction-v2 {{ FLAGS }}

# Predict a trunk's skin from the hull of its bones: test five rules on three scanned animals, each held out in turn, then set the refit beside the best. From the arrays body-direction wrote. No Blender: just body-direction-rule Alligator.zip Caiman.zip Chicken.zip --verify
body-direction-rule ALLIGATOR CAIMAN CHICKEN *FLAGS:
    {{ PYTHON }} -I tools/bodyvolume/direction_rule.py --scan alligator={{ quote(ALLIGATOR) }} --scan caiman={{ quote(CAIMAN) }} --scan chicken={{ quote(CHICKEN) }} --skins build/body-volume/direction-v1 --work build/body-volume/direction-v3/work --out docs/body-volume/direction-v3 {{ FLAGS }}

# Set the adult with its belly brought down beside the rule body-direction-rule chose, by that study's own code. From the study rex-belly built: just body-direction-belly Alligator.zip Caiman.zip Chicken.zip --verify
body-direction-belly ALLIGATOR CAIMAN CHICKEN *FLAGS:
    {{ HEADLESS }} tools/rex_skins.py -- --study build/tyrannosaurus-rex/refit-v9/adult-belly.blend --numbers species/tyrannosaurus-rex/reviews/refit-v9/refit.json --out build/body-volume/direction-v4
    {{ PYTHON }} -I tools/bodyvolume/direction_rule.py --scan alligator={{ quote(ALLIGATOR) }} --scan caiman={{ quote(CAIMAN) }} --scan chicken={{ quote(CHICKEN) }} --skins build/body-volume/direction-v4 --work build/body-volume/direction-v3/work --animal knees --animal belly --animal belly=0.98 --out species/tyrannosaurus-rex/reviews/refit-v9 {{ FLAGS }}

# Set the adult with its flanks brought out beside the rule body-direction-rule chose, by that study's own code. From the study rex-flank built: just body-direction-flank Alligator.zip Caiman.zip Chicken.zip --verify
body-direction-flank ALLIGATOR CAIMAN CHICKEN *FLAGS:
    {{ HEADLESS }} tools/rex_skins.py -- --study build/tyrannosaurus-rex/refit-v11/adult-flank.blend --numbers species/tyrannosaurus-rex/reviews/refit-v11/refit.json --out build/body-volume/direction-v5
    {{ PYTHON }} -I tools/bodyvolume/direction_rule.py --scan alligator={{ quote(ALLIGATOR) }} --scan caiman={{ quote(CAIMAN) }} --scan chicken={{ quote(CHICKEN) }} --skins build/body-volume/direction-v5 --work build/body-volume/direction-v3/work --animal belly --animal flank --animal belly=0.98 --animal flank=0.98 --out species/tyrannosaurus-rex/reviews/refit-v11 {{ FLAGS }}

# Read a made-up animal's skin, weights and bone hulls out of Blender and check each against what was put in, with no study
body-direction-check:
    {{ HEADLESS }} tools/rex_skins.py -- --self-test

# Film the built body study for a phone: each shape, one solid widened by hand, a turn round the animal. Needs ffmpeg
body-film *FLAGS:
    {{ HEADLESS }} tools/body_film.py -- {{ FLAGS }}
