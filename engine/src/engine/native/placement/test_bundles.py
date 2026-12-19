# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import contextlib,io,unittest
from analyze_bundles import read

class Trials(unittest.TestCase):
    def setUp(self):
        self.data=Path('bundled.txt').read_text().splitlines()

    def test_trial(self):
        with contextlib.redirect_stdout(io.StringIO()):
            values=read(self.data)
        self.assertEqual(len(values['R']),12)

    def test_invalid(self):
        for line,value in [(0,'match 0 A nan'), (1,'match 0 G 1'), (2,'match 0 G 0'),
                           (-1,'ledger 3626 11232'),(-1,'ledger 3627 11231')]:
            data=self.data.copy()
            data[line]=value
            with self.assertRaises(ValueError):
                read(data)
        with self.assertRaises(ValueError):
            read(self.data[1:])

if __name__=='__main__':
    unittest.main()
