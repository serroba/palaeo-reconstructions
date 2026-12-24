"""Soft tissue volume from skeletal convex hulls, tested on animals held out.

`estimate` holds the rules that turn a hull volume into a body volume, the
held-out scoring and the size trends. It reads no files. `source` reads the
published table of Macaulay et al. (2023) out of its checksummed archive and
MuSkeMo's presets as text. `chart` draws the result and `report` prints the
review's tables. `holdout.py` is the command that runs them and writes
`docs/body-volume/`.

The archive and the add-on are never unpacked, imported or run.
"""
