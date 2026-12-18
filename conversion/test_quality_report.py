# SPDX-License-Identifier: MIT
import math
import unittest
from quality_report import compare


class Quality(unittest.TestCase):
    def setUp(self):
        self.data = {"runs": {k: dict(input_sha256="a"*64, gguf_sha256=str(i)*64,
                                      windows=[dict(index=j, nll=255*math.log(4), hits=5)
                                               for j in range(8)])
                              for i, k in enumerate(("source", "direct", "fit"))}}
        self.fit = self.data["runs"]["fit"]

    def test_pool_and_gate(self):
        for row in self.fit["windows"][:4]:
            row["nll"] = 0
        result = compare(self.data)
        self.assertAlmostEqual(result["relative_ppl_change"], -50)
        self.assertEqual(result["improved_windows"], 4)
        self.assertTrue(result["advance_to_next_test"])
        self.fit["windows"][0]["hits"] = 4
        self.assertFalse(compare(self.data)["advance_to_next_test"])

    def test_alignment(self):
        self.fit["input_sha256"] = "b"*64
        self.assertRaises(ValueError, compare, self.data)

    def test_invalid_result(self):
        self.fit["windows"][0]["nll"] = float("nan")
        self.assertRaises(ValueError, compare, self.data)
        self.fit["windows"].pop(0)
        self.assertRaises(ValueError, compare, self.data)
