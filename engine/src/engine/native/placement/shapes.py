# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import hashlib,sys
buf=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(buf).hexdigest()=='1f48a67ad4db44bbbb66e3f4a2c4b03d13cd5ef09bb44a30d7c0e435475e4c5f'
w=2304*9*98+4
row=2304*4
assert len(buf)==w+100*row
src=Path('stream.cpp').read_text()
s=src[src.index('struct Projection {'):src.index('#ifndef INKLING_TRIAD')].rstrip()
assert s.endswith('};\n}')
s=s[:-1].replace('Projection','Batch').replace('struct Batch {','template<int N> struct Batch {\n    static constexpr int M=N, P=(N+3)/4*4, plane=P*H;')
Path('batch.inc').write_text('namespace {\n'+s+'}\n')
for n in [1,4,32]:
    Path(str(n)+'.routed').write_bytes(buf[:w+row*n]+buf[w+50*row:w+(50+n)*row])
