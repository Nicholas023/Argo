"""Offline format and rejection checks for the JSONL example in TRAINING.md."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pack_pt


class PackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.args = Namespace(input=folder / "rows.jsonl", output=folder / "rows.pt",
                              vocab=64, seq=12, tokenizer_id="toy64-v1", template_id="qa-v1")

    def test_example_and_no_clobber(self):
        self.args.input = Path(__file__).with_name("pt_rows.jsonl")
        pack_pt.pack(self.args)
        blob = self.args.output.read_bytes()
        self.assertEqual(struct.unpack_from("<8s4I", blob), (b"ARGOPT01", 0x01020304, 64, 12, 4))
        self.assertEqual(blob[24:56], hashlib.sha256(b"toy64-v1").digest())
        self.assertEqual(blob[56:88], hashlib.sha256(b"qa-v1").digest())
        self.assertEqual(struct.unpack_from("<5I5H5f", blob, 88),
                         (0, 1, 0, 0, 5, 1, 9, 4, 10, 2, 0, 0, 0, 1, 1))
        self.assertEqual(hashlib.sha256(blob[:-32]).digest(), blob[-32:])
        with self.assertRaises(FileExistsError):
            pack_pt.pack(self.args)
        self.assertEqual(blob, self.args.output.read_bytes())

    def test_roles(self):
        for role in range(1, 12):
            mask = [0, 0] if role >= 7 else [0, 1]
            family, _ = pack_pt.encode([0, role, 0, 0, [1, 2], mask], 64, 12)
            self.assertIn(role, family)

    def test_invalid_rows(self):
        for ids, weights, role in [([1, 64], [0, 1], 1), ([1, 2], [0, 1e-60], 1),
                                   ([1, 2], [1, 1], 1), ([1, 2], [0, -1], 1),
                                   ([1, 2], [0, 0], 2), ([1, 2], [0, .5], 3),
                                   ([1, 2], [0, 1], 11), ([1, 2], [0, float("inf")], 1)]:
            with self.assertRaises(ValueError):
                pack_pt.encode([0, role, 0, 0, ids, weights], 64, 12)

    def test_file_conflicts(self):
        first = [1, 3, 0, 2, [1, 2], [0, 1]]
        for sid, role in [(1, 3), (2, 3), (2, 1)]:
            other = [sid, role, *first[2:]]
            self.args.input.write_text(json.dumps(first) + "\n" + json.dumps(other), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2:"):
                pack_pt.pack(self.args)
            self.assertFalse(self.args.output.exists())


if __name__ == "__main__":
    unittest.main()
