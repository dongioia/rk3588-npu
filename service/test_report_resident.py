# SPDX-License-Identifier: MIT
import json
import sys
import unittest
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from report_resident import summarize


class ResidentReport(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((here.parent / 'results/resident-http.json').read_bytes())

    def test_published_run(self):
        result = summarize(self.data)
        self.assertAlmostEqual(result['rocket']['request_s'][1], 24.479811327)
        self.assertFalse(result['same_text'])

    def test_warmup_excluded(self):
        self.data['cpu'][0]['seconds'] = 9999
        self.assertAlmostEqual(summarize(self.data)['cpu']['request_s'][1], 52.497696489)

    def test_reject_invalid_run(self):
        for key in ('cache', 'jobs', 'prompt', 'output', 'irq', 'text_sha256'):
            with self.subTest(key=key):
                row = self.data['rocket'][1]
                before = row[key]
                row[key] = -1
                with self.assertRaises(ValueError):
                    summarize(self.data)
                row[key] = before

    def test_incomplete(self):
        self.data['cpu'].pop()
        with self.assertRaises(ValueError):
            summarize(self.data)
