import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import reproduce as release


class ReleaseTests(unittest.TestCase):
    def test_numbering_is_not_pipeline_slot_order(self):
        m = copy.deepcopy(release.load_manifest())
        m["figures"][5], m["figures"][6] = m["figures"][6], m["figures"][5]
        with self.assertRaisesRegex(ValueError, "figure order"):
            release.check_registry(m)

    def test_corrupt_asset_rejected(self):
        record = release.load_manifest()["figures"][2]
        data = (release.HERE / record["file"]).read_bytes()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            release.validate_one(record, data + b"\n")

    def test_reject_other_archive_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "foreign.zip"
            path.write_bytes(b"wrong source")
            out = Path(tmp) / "export"
            with self.assertRaisesRegex(ValueError, "Wrong source ZIP"):
                release.main(["from-archive", "--archive", str(path), "--out", str(out)])
            self.assertFalse(out.exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "final-output"
            release.main(["export", "--out", str(out)])
            self.assertEqual(14, len(list((out / "figures").glob("*.pdf"))))
            self.assertEqual(5, len(list((out / "tables").glob("*.csv"))))
            asset = out / "figures/Figure_3.pdf"
            asset.write_bytes(b"user content")
            with self.assertRaisesRegex(ValueError, "new directory"):
                release.main(["export", "--out", str(out)])
            self.assertEqual(asset.read_bytes(), b"user content")

    def test_aggregate_acceptance_is_not_trusted_without_numeric_source(self):
        m = copy.deepcopy(release.load_manifest())
        m["acceptance"]["HUP060"]["contacts_improved"] = [35, 36]
        with self.assertRaisesRegex(ValueError, "aggregate"):
            release.scoring(m, (release.HERE / "tables" / release.TABLES[3]).read_bytes(), release.HERE.parent)


if __name__ == "__main__":
    unittest.main()
