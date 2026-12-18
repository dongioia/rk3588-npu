# SPDX-License-Identifier: MIT
from pathlib import Path
import tempfile
import unittest

from inkling_report import read


class InklingReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = "open 0 1 32 0\n" + "".join(
            f"timing {c} {i} 1 4 2 123\nids" + " 5"*17 +
            f"\nscore {c} {i} 128 25 456\n"
            for c in (2048, 4096) for i in (0, 1))
        self.samples = "1 50000 7000000 0\n2 55000 6000000 0\n"
        for name, value in [("data.log", self.log), ("samples", self.samples),
                            ("input.sha", "0"*64), ("exit", "0")]:
            (self.root/name).write_text(value)

    def test_summary(self):
        row = read(self.root)
        self.assertTrue(row["repeatable"])
        self.assertEqual(row["runs"][0]["tokens_per_s"], 4)
        self.assertEqual(row["runs"][0]["final_run"], 17)
        self.assertEqual(row["min_available_kib"], 6000000)

    def test_unstable(self):
        (self.root/"data.log").write_text(self.log.replace("128 25", "128 24", 1))
        self.assertFalse(read(self.root)["repeatable"])

    def test_stops(self):
        for name, bad in [
            ("exit", "1"), ("input.sha", "a"), ("data.log", self.log[:-20]),
            ("samples", self.samples.replace("6000000", "4000000")),
            ("samples", self.samples.replace("55000", "80000")),
            ("samples", self.samples.replace("6000000 0", "6000000 1")),
        ]:
            with self.subTest(name=name, bad=bad):
                path = self.root/name
                old = path.read_text()
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read(self.root)
                path.write_text(old)
