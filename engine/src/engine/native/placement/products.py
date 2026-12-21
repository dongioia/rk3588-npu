# SPDX-License-Identifier: AGPL-3.0-only
"""After digit_chain.py, generate the product-only bank diagnostic."""
from pathlib import Path
p=Path('bundled.cpp')
s=p.read_text()
for old,new in [('Gate clock_probe(n);',''),('"ASLC","CLSA"','"C","C"'),
                ('(live?13:2)','(live?5:2)'),('submissions=198,tasks=2160','submissions=18,tasks=324')]:
    assert s.count(old)==1
    s=s.replace(old,new)
p.write_text(s)
