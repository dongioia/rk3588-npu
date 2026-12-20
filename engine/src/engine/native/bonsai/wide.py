# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize the same 64-row prefill experiment for Bonsai 27B, K=5120."""
from pathlib import Path
src=Path(__file__).resolve().parent

def edit(name,changes):
    text=(src/name).read_text()
    for old,new in changes:
        if old not in text:raise ValueError(old)
        text=text.replace(old,new)
    Path('wide_'+name).write_text(text)

edit('gate.comp',[('b<64','b<80'),('i*128','i*160')])
edit('joint.inc',[('cols,128,1','cols,160,1'),('64*5*cols','80*5*cols'),
                  ('b<64','b<80'),('w[j*64+b]','w[j*80+b]'),('u<64*128','u<64*160')])
edit('joint.py',[('joint.inc','wide_joint.inc'),('gate.comp','wide_gate.comp'),
                 ('ne00==4096','ne00==5120'),('ne10==4096','ne10==5120'),
                 ('stride=128','stride=160'),('tb_fast(4096','tb_fast(5120'),
                 ('w+ch*64','w+ch*80'),('GFPPFG','GP'),('PFGGFP','PG')])
