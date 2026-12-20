# SPDX-License-Identifier: AGPL-3.0-only
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from analyze_qkv9 import check

LOG = Path(__file__).with_name('qkv9.txt')

class AttentionSplit(unittest.TestCase):
    def test_records(self):
        with redirect_stdout(io.StringIO()):
            check(LOG)

    def test_incomplete_or_wrong_path(self):
        records = LOG.read_text()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'records.txt'
            for old,new in [('qkv 32 ', 'qkv 31 '), ('down 31 ', 'down 30 '),
                            ('qkv 0 ', 'qkv 32 '), ('copies 0', 'copies 1'),
                            ('qkvbank 4096', 'qkvbank 2048'), ('complete', 'partial')]:
                with self.subTest(old=old):
                    self.assertIn(old, records)
                    path.write_text(records.replace(old,new,1))
                    with redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
                        check(path)
