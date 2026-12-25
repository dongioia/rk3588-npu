# SPDX-License-Identifier: MIT
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from plans import group_identity, inherit, load_fnv, move_plan
from test_checkpoint import NAMES, synthetic_matrices, write_model


def reference_fnv(h, data):
    for byte in data:
        h = (h ^ byte) * 1099511628211 % 2 ** 64
    return h


def plan_text(m, k_tile, h, mask):
    """The fields of a plan file that are read; the others are filler."""
    key = ["0"] * 22
    key[15], key[16], key[18] = str(k_tile), str(h), str(mask)
    line = ["0"] * 24
    line[0], line[1] = "fastest", str(m)
    line[5] = line[15] = line[16] = str(k_tile)
    line[19] = str(h)
    return "\n".join(["rk_npu_w4a8_tuning_cache_v2", " ".join(key), " ".join(line), " ".join(line), ""])


@unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
class Plans(unittest.TestCase):
    def test_fingerprint_function(self):
        fnv = load_fnv()
        data = bytes(range(256))
        self.assertEqual(fnv(1469598103934665603, data, len(data)), reference_fnv(1469598103934665603, data))

    def test_every_plan_follows_its_matrix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old, new = synthetic_matrices(10), synthetic_matrices(20)
            write_model(root / "base", old)
            write_model(root / "new", new)
            fnv = load_fnv()
            (root / "cache").mkdir()
            expected = {}
            for group in (NAMES[:3], NAMES[3:]):
                k, n, mask, h = group_identity(fnv, [(q, s.flatten()) for q, s in (old[x] for x in group)])
                new_h = group_identity(fnv, [(q, s.flatten()) for q, s in (new[x] for x in group)])[3]
                k_tile = mask.bit_length() * 32
                for m in (1, 2):
                    name = f"w4-m{m}-k{k}-n{n}-kt{k_tile}-fp{h:016x}.tune"
                    (root / "cache" / name).write_text(plan_text(m, k_tile, h, mask))
                    moved = f"w4-m{m}-k{k}-n{n}-kt{k_tile}-fp{new_h:016x}.tune"
                    expected[moved] = plan_text(m, k_tile, new_h, mask)
            (root / "cache/w8-test.tune").write_text("eight bit")
            expected["w8-test.tune"] = "eight bit"
            self.assertEqual(inherit(root / "base", root / "new", root / "cache", root / "out")[1:], (2, 4))
            self.assertEqual({p.name: p.read_text() for p in (root / "out").iterdir()}, expected)
            self.assertEqual(len(json.loads((root / "out-map.json").read_text())), 2)
            with self.assertRaises(AssertionError):  # the new cache must start empty
                inherit(root / "base", root / "new", root / "cache", root / "out")
            (root / "cache/w4-m1-k64-n99-kt64-fp0000000000000001.tune").write_text(plan_text(1, 64, 1, 3))
            with self.assertRaises(AssertionError):  # a base plan without a matrix
                inherit(root / "base", root / "new", root / "cache", root / "out2")

    def test_other_k_tile_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = synthetic_matrices(10, columns=2560)
            heavy = {name: (torch.full_like(q, 7), s) for name, (q, s) in old.items()}
            write_model(root / "base", old)
            write_model(root / "new", heavy)
            (root / "cache").mkdir()
            with self.assertRaises(AssertionError):
                inherit(root / "base", root / "new", root / "cache", root / "out")

    def test_unexpected_fields_are_refused(self):
        with self.assertRaises(AssertionError):
            move_plan(plan_text(1, 64, 5, 3), 64, (6, 3), 7, 3)


if __name__ == "__main__":
    unittest.main()
