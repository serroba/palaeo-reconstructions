PYTHON ?= python3
BLENDER ?= blender
REX = "$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/blender_rex.py --

.PHONY: check test package blender-check seed study explore
# A menu of pages, movies and Blender studies. One entry: make explore SHOW=face
explore:
	@$(PYTHON) tools/explore.py $(SHOW)

check:
	$(PYTHON) tools/catalogue.py

test: check
	$(PYTHON) -m unittest discover -s tests -v

package:
	$(PYTHON) tools/catalogue.py --package

blender-check: check
	$(REX) check

seed: check
	$(REX) seed

study: check
	$(REX) study

.PHONY: lips
lips: check
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/lip_study.py

.PHONY: lips-v2
lips-v2: check
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/lip_motion.py

.PHONY: lips-v3
lips-v3: check
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/lip_motion.py -- --v3

FACE = "$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/face_studio.py --

.PHONY: face-studio face-review face-motion face-contacts
face-studio: check
	$(FACE)

face-review: check
	$(FACE) --review

face-motion: check
	$(FACE) --motion

face-contacts: face-studio
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/face_contacts.py

.PHONY: face-sweep
face-sweep: face-studio
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/face_contacts.py -- --sweep

.PHONY: face-folds
face-folds: face-studio
	"$(BLENDER)" -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/face_contacts.py -- --folds
