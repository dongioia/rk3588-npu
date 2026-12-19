# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
s=Path('stream.cpp').read_text()
s=s[s.index('struct Projection {'):s.index('#ifndef INKLING_TRIAD')].rstrip()
assert s.endswith('};\n}')
s=s[:-1].replace('Projection','Small').replace('struct Small {','struct Small {\n    static constexpr int M=50, P=52, plane=P*H;')
Path('stream50.inc').write_text('namespace {\n'+s+'}\n')
