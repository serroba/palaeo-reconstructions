"""The alligator studies' shared maths: frames, sections, hips and caches.

V6 and V7 are thin build scripts in `tools/alligator_v6` and
`tools/alligator_v7` on top of this package. It holds the parts of V4, V5,
V6 and V7 that those two builds run. The earlier studies are kept whole
under the tags `alligator-v1` to `alligator-v7`.

Nothing is read from disk when a module loads. Only `caches` and `deform`
read a build folder, by paths relative to the working folder. `measured`
and `stance.curves` read the workbook whose path they are given.
"""
