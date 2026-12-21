# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse the pinned one-row raw INT32 gather with three smaller K sizes."""
from pathlib import Path
import runpy
import sys
runpy.run_path(str(Path(__file__).with_name('one_planes.py')))
p=Path('planes.c')
s=p.read_text()
a=s.index('// T5.16:')
s=s[:a]+s[s.index('int g1w8_planes(',a):].replace('rocket_i8_weights *w) {','rocket_i8_weights *w,int k) {\n    if(k!=576 && k!=960 && k!=896)return -1;').replace('4,2304,1152','4,k,1152').replace('.K=2304','.K=k')
p.write_text(s)
