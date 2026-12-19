# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import contextlib,io,unittest
from report import report,control

class Tests(unittest.TestCase):
    def setUp(self):
        self.rows=Path("placement.txt").read_text().splitlines()
        self.controls=Path("controls.txt").read_text().splitlines()

    def reject(self,idx,col,value):
        fields=self.rows[idx].split()
        fields[col]=value
        self.rows[idx]=' '.join(fields)
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(AssertionError):
            report(self.rows)

    def test_bad_order(self):
        self.reject(1,2,"H")

    def test_invalid_time(self):
        self.reject(0,3,"nan")

    def test_bad_counter(self):
        self.reject(2,8,"0")

    def test_bad_reference(self):
        with self.assertRaises(AssertionError):
            control(self.controls[:-1])

if __name__=="__main__":
    unittest.main()
