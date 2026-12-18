import hashlib
import tempfile
import unittest
from pathlib import Path
from strict_h1_gate import validate_candidate, h1_eligible

def valid():
    return {
      "record_license_verified": True,
      "architecture_schema_verified": True,
      "lineage_mapping_verified": True,
      "source_target_split_verified": True,
      "archive_checksum_verified": True,
      "source_lineage_ids": [f"s{i}" for i in range(5)],
      "target_lineage_ids": [f"t{i}" for i in range(3)],
      "archive_filename": "sample.zip",
      "published_md5": hashlib.md5(b"archive").hexdigest()
    }

class StrictGateTests(unittest.TestCase):
    def test_valid_complete_disjoint_metadata_passes(self):
        self.assertEqual(validate_candidate(valid())[0], [])
    def test_missing_any_provenance_gate_fails(self):
        c = valid(); c["record_license_verified"] = False
        self.assertTrue(any("record_license_verified" in e for e in validate_candidate(c)[0]))
    def test_epoch_snapshot_count_cannot_substitute_for_five_lineages(self):
        c = valid(); c["source_lineage_ids"] = ["run-a"] * 5
        self.assertTrue(any("five unique source lineages" in e for e in validate_candidate(c)[0]))
    def test_source_target_overlap_fails(self):
        c = valid(); c["target_lineage_ids"] = ["s0", "t1", "t2"]
        self.assertTrue(any("overlap" in e for e in validate_candidate(c)[0]))
    def test_path_traversal_filename_fails(self):
        c = valid(); c["archive_filename"] = "../outside.zip"
        self.assertTrue(any("plain basename" in e for e in validate_candidate(c)[0]))
    def test_streaming_checksum_matches_and_mismatch_fails(self):
        c = valid()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "sample.zip").write_bytes(b"archive")
            self.assertTrue(h1_eligible(c, d))
            Path(d, "sample.zip").write_bytes(b"changed")
            self.assertTrue(any("mismatch" in e for e in validate_candidate(c, d)[0]))

if __name__ == "__main__":
    unittest.main()
