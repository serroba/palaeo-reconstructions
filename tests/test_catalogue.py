import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import catalogue as cat

REX = cat.ROOT / "species/tyrannosaurus-rex"


class ReferenceTests(unittest.TestCase):
    def test_exact_delivery(self):
        with TemporaryDirectory() as tmp, patch.object(cat, "ROOT", Path(tmp)):
            meta, model, poster = cat.verify(REX)
            cat.package(REX, meta, model, poster)
            folder = Path(tmp) / "build" / REX.name / "reference-0.1.0"
            bundle = json.loads((folder / "bundle.json").read_text())
            self.assertEqual(bundle["viewer_clips"], ["01_Idle", "02_Walk"])
            self.assertEqual((folder / bundle["model"]).read_bytes(), model)
            for name, checksum in bundle["sha256"].items():
                self.assertEqual(cat.digest((folder / name).read_bytes()), checksum)
            self.assertIn(meta["provenance"]["credit"], (folder / "CREDITS.txt").read_text())

    def test_missing_citation(self):
        evidence = json.loads((REX / "evidence.json").read_text())
        evidence["sources"].clear()
        with self.assertRaisesRegex(ValueError, "source"):
            cat.check_claims(evidence)

    def test_duplicate_claim(self):
        evidence = json.loads((REX / "evidence.json").read_text())
        evidence["claims"].append(evidence["claims"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cat.check_claims(evidence)

    def test_source_licence_allow_list(self):
        cat.check_licence({"licence": "https://creativecommons.org/publicdomain/zero/1.0/"})
        for blocked in ("by-sa", "by-nc", "by-nd"):
            with self.assertRaisesRegex(ValueError, "allow-list"):
                cat.check_licence({"licence": f"https://creativecommons.org/licenses/{blocked}/4.0/"})

    def test_corrupt_or_unexpected_bytes(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            cat.read_glb(b"glTF")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            cat.checked(REX, "manifest.json", "0" * 64)

    def test_broken_animation_contract(self):
        meta = json.loads((REX / "manifest.json").read_text())
        ref = meta["reference"]
        doc = cat.read_glb((REX / ref["model"]).read_bytes())
        ref["viewer_clips"].append("Missing")
        with self.assertRaisesRegex(ValueError, "missing clip"):
            cat.check_model(doc, ref, meta["provenance"])
