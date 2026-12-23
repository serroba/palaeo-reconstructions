"""Verify the reference catalogue and assemble local copies for review."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Source licences that allow adaptation and redistribution with attribution at most.
# CREDITS.md explains why ShareAlike, NonCommercial and NoDerivatives are excluded.
SOURCE_LICENCES = {
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/licenses/by/4.0/",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(folder, path, expected):
    file = folder / path
    require(file.resolve().is_relative_to(folder.resolve()), f"Outside species folder: {path}")
    data = file.read_bytes()
    require(digest(data) == expected, f"Checksum mismatch: {file}")
    return data


def read_glb(data):
    require(len(data) >= 28, "Truncated GLB")
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    require((magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON"), "Bad GLB header")
    end = 20 + length
    require(end + 8 <= size, "Truncated JSON chunk")
    count, chunk = struct.unpack_from("<I4s", data, end)
    require(chunk == b"BIN\0" and end + 8 + count == size, "Bad binary chunk")
    doc = json.loads(data[20:end])
    for asset in doc["buffers"] + doc["images"]:
        require("uri" not in asset, "Expected a self-contained model")
    return doc


def check_claims(evidence):
    ids = set()
    for claim in evidence["claims"]:
        key = claim["id"]
        require(key and key not in ids, f"Duplicate or empty claim: {key}")
        ids.add(key)
        require(claim["basis"] in {"observation", "inference", "hypothesis", "artistic"},
                f"Unknown evidence basis: {key}")
        for field in ("claim", "limit", "decision", "state"):
            require(claim[field].strip(), f"Missing {field}: {key}")
        require(claim["basis"] == "artistic" or claim["sources"], f"Uncited claim: {key}")
        for name in claim["sources"]:
            source = evidence["sources"].get(name)
            require(source and source["citation"] and source["url"].startswith("https://"),
                    f"Unknown or incomplete source: {name}")
    require(ids, "Missing evidence records")


def check_licence(provenance):
    require(provenance["licence"] in SOURCE_LICENCES,
            f'Source licence not on the allow-list: {provenance["licence"]}')


def check_model(doc, ref, provenance):
    asset = doc["asset"]
    require(asset["copyright"] == provenance["credit"], "Credit changed")
    require(asset["extras"]["license"] == provenance["licence"], "Licence changed")
    require(asset["extras"]["source"] == provenance["page"], "Attribution URL changed")
    require(len(doc["images"]) == ref["images"], "Texture count changed")
    joints = {n for skin in doc["skins"] for n in skin["joints"]}
    names = {doc["nodes"][n].get("name") for n in joints}
    require(len(joints) == ref["joints"], "Joint count changed")
    require(set(ref["roles"].values()) <= names, "Missing required joint")
    triangles = 0
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            require(part.get("mode", 4) == 4, "Expected triangles")
            triangles += doc["accessors"][part["indices"]]["count"] // 3
    require(triangles == ref["triangles"], "Triangle count changed")
    clips = {}
    for anim in doc["animations"]:
        inputs = [doc["accessors"][s["input"]] for s in anim["samplers"]]
        clips[anim["name"]] = max(a["max"][0] for a in inputs) - min(a["min"][0] for a in inputs)
    require(set(clips) == set(ref["clips_seconds"]), "Animation list changed")
    for name, seconds in ref["clips_seconds"].items():
        require(abs(clips[name] - seconds) < 0.001, f"Clip duration changed: {name}")
    require(set(ref["viewer_clips"]) <= set(clips), "Viewer requests missing clip")


def verify(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["schema"] == 1 and meta["id"] == folder.name, "Invalid species identity")
    require((folder / meta["source"]).is_file(), "Missing Blender master")
    evidence = json.loads((folder / "evidence.json").read_text())
    check_claims(evidence)
    origin, ref = meta["provenance"], meta["reference"]
    check_licence(origin)
    checked(folder, origin["file"], origin["sha256"])
    model = checked(folder, ref["model"], ref["sha256"])
    require(len(model) <= ref["budget_bytes"], "Reference exceeds budget")
    check_model(read_glb(model), ref, origin)
    poster = checked(folder, ref["poster"], ref["poster_sha256"])
    require(poster[:4] == b"RIFF" and poster[8:12] == b"WEBP", "Expected WebP poster")
    print(f'{meta["name"]}: {len(model):,} bytes, {ref["triangles"]:,} triangles, '
          f'{ref["joints"]} joints, {len(evidence["claims"])} evidence records')
    return meta, model, poster


def package(folder, meta, model, poster):
    origin, ref = meta["provenance"], meta["reference"]
    version = ref["version"]
    require(all(i.isdigit() for i in version.split(".")), "Invalid reference version")
    target = ROOT / "build" / folder.name / f"reference-{version}"
    target.mkdir(parents=True, exist_ok=True)
    credit = "\n".join([origin["credit"], origin["page"], origin["licence"], ref["changes"],
                        meta["scope"], ref["scale"], ""])
    files = {Path(ref["model"]).name: model, Path(ref["poster"]).name: poster,
             "CREDITS.txt": credit.encode(), "evidence.json": (folder / "evidence.json").read_bytes()}
    inventory = {
        "species": meta["id"], "stage": meta["stage"], "status": meta["status"],
        "version": version, "model": Path(ref["model"]).name, "poster": Path(ref["poster"]).name,
        "viewer_clips": ref["viewer_clips"], "sha256": {n: digest(d) for n, d in files.items()},
    }
    files["bundle.json"] = (json.dumps(inventory, indent=2) + "\n").encode()
    for name, data in files.items():
        (target / name).write_bytes(data)
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    folders = sorted(p for p in (ROOT / "species").iterdir() if p.is_dir() and not p.name.startswith("."))
    require(folders, "Empty catalogue")
    for directory in folders:
        result = verify(directory)
        if args.package:
            package(directory, *result)
