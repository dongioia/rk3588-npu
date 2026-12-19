# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path('split.cpp').read_text()
s=src.replace('gpu.routed','cpu.routed').replace('50,4','48,4').replace('i<50','i<48').replace('g*50*8','g*48*8').replace('g*52*32','g*48*32').replace('50*32','48*32').replace('50*576','48*576').replace('50*585','48*585').replace('50-row','48-row')
s=s.replace('{1408,1024,1664}','{1024}').replace('for(char mode:std::string("DHDHHDDHHDHDDHHDDH"))','for(int i=0;i<17;i++)for(char mode:std::string("DHHDDHHD"))')
s=s.replace('DHHDDHHD','DHHDHDDH')
Path('hold.cpp').write_text(s)
s=Path('small.py').read_text().replace('M=50, P=52','M=48, P=48')
Path('small48.py').write_text(s)
