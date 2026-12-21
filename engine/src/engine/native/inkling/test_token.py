# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from analyze_token import read

root=Path(__file__).resolve().parent/'token_runs'


class Token(TestCase):
    def test_pilots(self):
        for i in range(1,5):
            data=read(root/f'p{i}.txt',8,'01233210',46 if i==4 else 17)
            self.assertEqual(len(data),8)
            self.assertEqual(sum(len(x) for x in data.values()),16)

    def test_sustained(self):
        runs=read(root/'long.txt',96,'01233210',46,True)
        self.assertEqual(sum(len(a[3]) for k in runs for a in runs[k]),1536)

    def test_corruption(self):
        data=(root/'p1.txt').read_text()
        for bad in [data.replace(' 68 0 ',' 0 0 ',1),data[:-10],
                    data.replace('enter 0 5 0 8','enter 0 5 1 8')]:
            self.assertNotEqual(data,bad)
            with patch.object(Path,'read_text',return_value=bad), self.assertRaises(ValueError):
                read(Path('sample'),8,'01233210')
