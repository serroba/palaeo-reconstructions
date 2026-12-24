# The commands live in the justfile. Run `just` for the list.
# `make <command>` forwards there, so older notes and branches keep working.
# BLENDER=... and PYTHON=... on the make command line reach just through the environment.
default: FORCE
	@just
%: FORCE
	@just $@
FORCE Makefile: ;
