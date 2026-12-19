# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path('reuse.cpp').read_text()
assert 'round<10' in src
Path('trials.cpp').write_text(src.replace('round<10','round<34'))
