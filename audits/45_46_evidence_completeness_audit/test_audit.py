import hashlib
import tempfile
import unittest
from pathlib import Path

class ManifestCheckTests(unittest.TestCase):
    def test_sha256_known_vector(self):
        self.assertEqual(
            hashlib.sha256(b"abc").hexdigest(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_manifest_line_parsing_shape(self):
        line = "a" * 64 + "  circuit.py"
        digest, name = line.split(None, 1)
        self.assertEqual(len(digest), 64)
        self.assertEqual(name.strip(), "circuit.py")

if __name__ == "__main__":
    unittest.main()
