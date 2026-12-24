#!/usr/bin/env python3
"""Look at the project on this computer without learning Blender first.

    python3 tools/explore.py          a numbered menu (also: just explore)
    python3 tools/explore.py face     open one entry by name (also: just explore face)
    python3 tools/explore.py --list   print the menu and exit

Pages, movies and pictures open in the usual apps. A Blender entry opens a study
generated under build/, or a disposable copy of the master. Nothing tracked is changed.
"""

import argparse
import functools
import os
import re
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = (ROOT / ".blender-version").read_text().strip()
REX = "species/tyrannosaurus-rex"
OUT = "build/tyrannosaurus-rex"
# The same switches as the justfile. A .blend from a contributor can carry code.
HEADLESS = ("-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1")
PLAY = "Press Space to play and again to stop."


@dataclass(frozen=True)
class Entry:
    key: str
    title: str
    path: str
    tip: str = ""
    command: str = ""  # the just command that writes the same file
    recipe: tuple = ()  # generator script, then its arguments
    copy_of: str = ""  # tracked file to copy, so the original stays untouched
    guide: str = ""  # instructions for a longer build. Listed only once that is done

    @property
    def blender(self):
        return self.path.endswith(".blend")

    @property
    def optional(self):
        return bool(self.guide)


SECTIONS = (
    (
        "In your browser · nothing to install",
        (
            Entry(
                "mouth",
                "T. rex mouth in motion: the original beside lip studies V4, V5 and V6",
                f"{REX}/reviews/face-motion/index.html",
                "Press Play, or choose Wipe and drag the divider across the same pose.",
            ),
            Entry(
                "lips3",
                "Earlier lip studies compared with v3, frame by frame",
                f"{REX}/reviews/lips-v3/index.html",
            ),
            Entry(
                "lips2",
                "Lip studies v1 and v2 opening the jaw, idling and walking",
                f"{REX}/reviews/lips-v2/index.html",
            ),
            Entry(
                "lips1",
                "The first lips beside the original in still poses",
                f"{REX}/reviews/lips-v1/index.html",
                "Choose a jaw pose and a view, then drag the slider to compare.",
            ),
            Entry(
                "alligator",
                "Alligator hip and tail muscles in 3D",
                "build/alligator-v5/alligator.html",
                "Drag to rotate both views. Choose Brevis or Longus and scrub the frames.",
                guide="docs/alligator-v5/README.md",
            ),
        ),
    ),
    (
        "Movies and pictures · nothing to install",
        (
            Entry(
                "rex-movie",
                "T. rex: the original and the V6 lips, eight seconds",
                f"{REX}/reviews/face-motion/comparison.mp4",
            ),
            Entry(
                "hip-movie",
                "Alligator: thigh muscles as the femur swings, V4 above V5",
                "docs/alligator-v5/side-by-side.mp4",
            ),
            Entry(
                "wrap-movie",
                "Alligator: tail muscles wrapping around the bones",
                "docs/alligator-v4/wrap.mp4",
            ),
            Entry(
                "tail-movie",
                "Alligator: the tail bending with its muscle attachments",
                "docs/alligator-v3/tail.mp4",
            ),
            Entry(
                "ct-picture",
                "Alligator: the reconstruction beside the CT body",
                "docs/alligator/comparison.png",
            ),
        ),
    ),
    (
        "In Blender · live, animated and safe to poke at",
        (
            Entry(
                "rex",
                "The whole animated adult T. rex",
                f"{OUT}/explore/adult.blend",
                PLAY + " This is a copy. The master stays as it was.",
                copy_of=f"{REX}/source/adult.blend",
            ),
            Entry(
                "face",
                "The current mouth study, original and lips on the same animal",
                f"{OUT}/face-studio.blend",
                PLAY + " To see the original teeth, click 01 | Face controls in the list"
                " at the top right, then Object Properties (the orange square lower"
                " down) and tick Original under Custom Properties.",
                command="face-studio",
                recipe=("tools/face_studio.py",),
            ),
            Entry(
                "jaw",
                "Three jaw poses of the original: rest, bite and wide gape",
                f"{OUT}/study.blend",
                "Step through frames 1 to 3 with the Left and Right arrow keys.",
                command="study",
                recipe=("tools/blender_rex.py", "study"),
            ),
            Entry(
                "lips3-blend",
                "Lip study v3, with the fitted chin and softened edges",
                f"{OUT}/lips-v3.blend",
                PLAY,
                command="lips-v3",
                recipe=("tools/lip_motion.py", "--v3"),
            ),
            Entry(
                "lips2-blend",
                "Lip study v2, lips that flex as the jaw opens",
                f"{OUT}/lips-v2.blend",
                PLAY,
                command="lips-v2",
                recipe=("tools/lip_motion.py",),
            ),
            Entry(
                "lips1-blend",
                "Lip study v1, the first scaly margins",
                f"{OUT}/lips-v1.blend",
                "Step through frames 1 to 4 with the arrow keys: proposed rest,"
                " original idle, parted jaws and gape.",
                command="lips",
                recipe=("tools/lip_study.py",),
            ),
            Entry(
                "body",
                "Tyrannosaurus body solids round the bone hulls, with live volumes",
                "build/body-volume/tyrannosaurus/envelope-v1/tyrannosaurus-body-study.blend",
                "Step through frames 1 to 3 with the Left and Right arrow keys. To"
                " reshape, click a solid, press Tab, hold Alt and click an edge that"
                " runs round it, then press S. The row marked Now follows.",
                guide="docs/body-volume/tyrannosaurus/envelope-v1/README.md",
            ),
            Entry(
                "alligator-blend",
                "Alligator skeleton with moving hip muscles",
                "build/alligator-v5/alligator-v5.blend",
                PLAY,
                guide="docs/alligator-v5/README.md",
            ),
        ),
    ),
)
ENTRIES = tuple(entry for _, entries in SECTIONS for entry in entries)

NAVIGATION = """
  Finding your way in Blender
    Look around    drag with two fingers on a Mac trackpad, hold the middle mouse
                   button, or drag the coloured X Y Z ball at the top right
    Zoom           pinch or scroll          Move sideways   Shift and the same drag
    Play or stop   Space                    One frame       Left or Right arrow
    Lost?          put the pointer over the animal and press Home
  Blender may ask to save when you close it. Either answer is fine for these files."""

INSTALL = f"""
  Blender is free. To install it:
    1. Download it from https://www.blender.org/download/
       (on a Mac with Homebrew: brew install --cask blender).
       This project was made with {PIN}, kept at
       https://download.blender.org/release/Blender{PIN.rpartition(".")[0]}/
    2. On a Mac, drag Blender into Applications.
    3. Run this again. If Blender lives somewhere unusual, add --blender /path/to/blender
  The browser, movie and picture entries work without it."""


def find_blender(explicit=None):
    """Return the Blender program as a path, or None. A named one must exist."""
    named = explicit or os.environ.get("BLENDER")
    if named:
        found = shutil.which(named)
        if not found:
            raise SystemExit(f"No Blender program at {named}")
        return found
    programs = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    for candidate in (
        "blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
        "/snap/bin/blender",
        *sorted(programs.glob("Blender Foundation/Blender*/blender.exe"), reverse=True),
    ):
        found = shutil.which(str(candidate))
        if found:
            return found
    return None


@functools.cache
def blender_version(blender):
    try:
        out = subprocess.run(
            [blender, "--version"], capture_output=True, text=True, timeout=60, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"Blender (\d+\.\d+\.\d+)", out)
    return match[1] if match else None


def status(blender):
    if not blender:
        return "Blender not found. Choose a Blender entry for how to install it."
    version = blender_version(blender)
    if not version:
        return f"{blender} did not report a version. Blender entries may fail."
    line = f"Blender {version} found at {blender}"
    if version.split(".")[:2] != PIN.split(".")[:2]:
        line += f"\nThe studies were made with {PIN}. If one fails, install that version."
    return line


def visible():
    return [e for e in ENTRIES if not e.optional or (ROOT / e.path).is_file()]


def build_command(blender, entry):
    script, *arguments = entry.recipe
    return [blender, *HEADLESS, "--python", script, *(["--", *arguments] if arguments else [])]


def prepare(entry, blender, rebuild=False, root=ROOT):
    """Make sure the entry's file exists and return its path."""
    target = root / entry.path
    if entry.copy_of:
        source = root / entry.copy_of
        # Keep a copy someone has been editing. Replace one older than its source.
        if rebuild or not target.is_file() or target.stat().st_mtime < source.stat().st_mtime:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    elif entry.recipe and (rebuild or not target.is_file()):
        print(f"  Building {entry.path} (a few seconds, same as just {entry.command}) ...")
        done = subprocess.run(
            build_command(blender, entry),
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode or not target.is_file():
            print((done.stdout + done.stderr)[-3000:])
            raise SystemExit(f"Blender could not build {entry.path}")
    if not target.is_file():
        how = f". It needs the longer build in {entry.guide}" if entry.guide else ""
        raise SystemExit(f"{entry.path} is not in this checkout{how}")
    return target


def show(path, blender=None):
    if path.suffix == ".blend":
        subprocess.Popen(
            [blender, "--disable-autoexec", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    elif path.suffix == ".html":
        webbrowser.open(path.as_uri())
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=True)
    elif os.name == "nt":
        os.startfile(path)
    else:
        subprocess.run(["xdg-open", str(path)], check=True)


def open_entry(entry, options, first_blender=True):
    blender = find_blender(options.blender) if entry.blender else None
    if entry.blender and not blender:
        print(INSTALL)
        return 1
    path = prepare(entry, blender, options.rebuild)
    if options.path:
        print(path)
        return 0
    show(path, blender)
    print(f"  Opened {entry.path}")
    if entry.blender and first_blender:
        print(NAVIGATION)
    if entry.tip:
        print(f"\n  {entry.tip}")
    return 0


def print_menu(blender_line):
    print("\nPalaeo Reconstructions · things to look at\n" + blender_line)
    listed = visible()
    for heading, entries in SECTIONS:
        print(f"\n{heading}")
        for entry in entries:
            if entry in listed:
                print(f"  {listed.index(entry) + 1:>2}  {entry.key:<16}{entry.title}")
    print("\nThe guides behind each study are linked from README.md.")


def choose(answer):
    listed = visible()
    if answer.isdigit() and 0 < int(answer) <= len(listed):
        return listed[int(answer) - 1]
    return next((e for e in ENTRIES if e.key == answer), None)


def menu(options):
    line = status(find_blender(options.blender))
    print_menu(line)
    first_blender = True
    while True:
        try:
            answer = input("\nNumber or name to open, Enter for the list, q to quit: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        answer = answer.strip().lower()
        if answer in ("q", "quit", "exit"):
            return 0
        if not answer:
            print_menu(line)
            continue
        entry = choose(answer)
        if not entry:
            print(f"  Nothing called {answer}. Enter shows the list.")
            continue
        try:
            failed = open_entry(entry, options, first_blender)
        except SystemExit as problem:
            print(f"  {problem}")
            continue
        if entry.blender and not failed:
            first_blender = False


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Look at the project on this computer without learning Blender first.",
        epilog="With no entry, a menu opens. Names: " + ", ".join(e.key for e in ENTRIES),
    )
    parser.add_argument("entry", nargs="?", help="name of one thing to open")
    parser.add_argument("--list", action="store_true", help="print the menu and exit")
    parser.add_argument("--blender", metavar="PATH", help="Blender program to use")
    parser.add_argument(
        "--rebuild", action="store_true", help="regenerate the study or copy first"
    )
    parser.add_argument(
        "--path", action="store_true", help="print the file's path without opening it"
    )
    options = parser.parse_args(argv)
    if options.entry:
        entry = choose(options.entry.lower())
        if not entry:
            parser.error(f"nothing called {options.entry}. Try --list")
        return open_entry(entry, options)
    if options.list or not sys.stdin.isatty():
        print_menu(status(find_blender(options.blender)))
        return 0
    return menu(options)


if __name__ == "__main__":
    sys.exit(main())
