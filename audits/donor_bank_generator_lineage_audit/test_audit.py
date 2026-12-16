import unittest

from audits.donor_bank_generator_lineage_audit.audit import inspect


class DonorBankLineageAuditTests(unittest.TestCase):
    def test_shared_procedural_population_is_explicit(self):
        findings = inspect()
        self.assertTrue(all(findings.values()), findings)

    def test_two_truth_generator_seeds_are_not_bank_replications(self):
        findings = inspect()
        self.assertTrue(findings["relevant_truth_seed"])
        self.assertTrue(findings["unrelated_truth_seed"])
        self.assertTrue(findings["truth_generator_jointly_samples_donors"])


if __name__ == "__main__":
    unittest.main()
