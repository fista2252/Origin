import unittest
from validate_manifest import validate

BASE = {
 "schema_version": 1,
 "candidates": [{
  "id":"x","dataset":"d","task_family":"t","architecture":"a","record_url":"https://example.org",
  "archive_filename":"x.zip","archive_size_bytes":10,"published_md5":"0"*32,
  "snapshot_epochs":[1,2],"license_status":"not verified","strict_h1_eligible":False,
  "blockers":["lineage unknown"],"lineage_ids_available":False
 }]
}
class ManifestTests(unittest.TestCase):
 def test_epoch_snapshots_warn_not_lineages(self):
  errors, warnings = validate(BASE)
  self.assertEqual(errors, [])
  self.assertTrue(any("not independent lineages" in w for w in warnings))
 def test_rejects_h1_eligibility_without_lineage(self):
  x = {**BASE, "candidates":[{**BASE["candidates"][0], "strict_h1_eligible":True}]}
  errors, _ = validate(x)
  self.assertTrue(any("lineage IDs" in e for e in errors))
 def test_rejects_bad_checksum_format(self):
  x = {**BASE, "candidates":[{**BASE["candidates"][0], "published_md5":"bad"}]}
  errors, _ = validate(x)
  self.assertTrue(any("MD5 format" in e for e in errors))
if __name__ == "__main__":
 unittest.main()
