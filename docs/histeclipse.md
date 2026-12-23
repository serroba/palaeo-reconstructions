# Delivering a reconstruction to HistEclipse

## Boundary

This repository owns original downloads, editable masters, evidence and review bundles. HistEclipse owns site code, responsive controls, features, content and deployment. There is no dependency on a particular checkout path. Nothing here writes to the site or publishes it.

`make package` assembles the **unchanged reference** into `build/tyrannosaurus-rex/reference-0.1.0/`. The model and poster match the files under `public/models/dinosaurs/` in the original working site. The bundle also includes a credit file, evidence and an inventory of checksums. The command does not export Blender edits. That exporter belongs to milestone 2.

## First candidate contract

- Give the candidate its own version and paths. Never change the meaning of an existing bundle. Record the source commit, modifications, attribution, biological scale status and review state.
- Ship a self-contained GLB and a small WebP poster. Keep the default model within the proposed 10,000,000-byte ceiling. The baseline is 6,047,200 bytes. Measure GPU memory and load time independently of transfer size.
- Support `01_Idle` and `02_Walk`. Keep run and attack out of the public controls. Test with the site’s actual texture loader, lighting and security policy.
- Keep the existing orientation and scale for a drop-in comparison or supply a documented transform. Calibrate scale independently before any life-size view or cross-species comparison.
- Show credit, licence link, adaptation notice and the adult comparison caveat. The find concerns two debated juveniles. Treat 69.1 Ma as a plotting convention, never a precise date for the model.
- Review the candidate in a separate HistEclipse change. Retain the previous bundle and test switching back before publication.

## Phone acceptance

Start at `/?ma=69.1&scale=all&layers=dinosaurs&cam=52,-79,2.4`. Record the build, phone, OS, browser, orientation, network and whether the cache was cold.

1. Tap **Tyrannosaurus · 3D**. See the fossil, time and place before any GLB request.
2. Open the animal. Record bytes, time to first usable frame and responsiveness while dragging. Check rotation, pinch, head detail, pause, idle and walk.
3. When comparison is available, switch versions at a fixed camera angle. Preserve zoom, pose and playback state. Load the alternative only on request.
4. Return to evidence at its previous scroll position, then to Earth with camera, layer and time preserved. Also try the direct exit.
5. Repeat in landscape and portrait, with reduced motion, failed model fetch, retry, close during loading and repeated open/close cycles. Confirm cleanup and usable fallbacks.
6. Record physical-device results separately from browser emulation. Ask for a fix if controls overlap, a claim lacks support or a new asset silently replaces a reviewed reference.
