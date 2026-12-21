# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase
from decode import report, target


class Decode(TestCase):
    def test_rate(self):
        for name,ms,rate,g,share,save,speed,cpu in report():
            self.assertAlmostEqual(1000/(ms-g+g/speed),1.1*rate)
            self.assertAlmostEqual(save,ms/11)

    def test_scope(self):
        rows={r[0]:r[1:] for r in report()}
        self.assertEqual(len(rows),10)
        self.assertAlmostEqual(rows['lxask'][0],55.55,places=2)
        self.assertAlmostEqual(rows['Gemma 3'][-1],822.917,places=3)
        self.assertIsNone(rows['Inkling porto'][-1])

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            target(100,5)
