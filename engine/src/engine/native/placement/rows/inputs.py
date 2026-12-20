# SPDX-License-Identifier: AGPL-3.0-only
"""Stream pairs from the original local checkpoint without exporting weights."""
import json
from pathlib import Path
import struct
import sys
import numpy as np

def send(a,b):
    wa,sa=a
    wb,sb=b
    if wa.shape[1]!=wb.shape[1] or wa.shape[1] not in (320,640):
        raise ValueError('incompatible pair')
    out=sys.stdout.buffer
    out.write(struct.pack('<3i',len(wa),len(wb),wa.shape[1]//80))
    for v in (wa,wb,sa,sb):
        out.write(v.tobytes())

def qwen(root):
    weights=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    def read(key,dtype):
        file=(root/weights[key]).resolve()
        if file.parent!=root.resolve():
            raise ValueError('unexpected shard')
        with file.open('rb') as f:
            size=struct.unpack('<Q',f.read(8))[0]
            if size>64<<20:
                raise ValueError('header')
            entry=json.loads(f.read(size))[key]
        lo,hi=entry['data_offsets']
        if entry['dtype']!=dtype or hi-lo!=4*np.prod(entry['shape']):
            raise ValueError(key)
        return np.memmap(file,dtype='<i4' if dtype=='I32' else '<f4',mode='r',
                         offset=size+8+lo,shape=tuple(entry['shape']))
    for i in range(32):
        prefix=f'model.language_model.layers.{i}.'
        def matrix(name):
            w=read(prefix+name+'.weight_packed','I32')
            s=read(prefix+name+'.weight_scale','F32')
            if s.shape!=(len(w),1):
                raise ValueError(name)
            return w,s
        send(matrix('mlp.gate_proj'),matrix('mlp.up_proj'))
        if prefix+'linear_attn.in_proj_qkv.weight_packed' in weights:
            send(matrix('linear_attn.in_proj_qkv'),matrix('linear_attn.in_proj_z'))
            send(matrix('linear_attn.in_proj_a'),matrix('linear_attn.in_proj_b'))

def gemma(file):
    from gguf_source import GGUF
    from matrix_codec import blocks
    g=GGUF(file)
    if g.architecture!='gemma3':
        raise ValueError('Gemma 3 text weights required')
    for i in range(34):
        def matrix(name):
            w=g.matrix(f'blk.{i}.{name}.weight')
            if w.shape!=(10240,2560):
                raise ValueError(name)
            parts=list(blocks(w,4))
            return tuple(np.concatenate([p[j] for p in parts]) for j in (1,2))
        send(matrix('ffn_gate'),matrix('ffn_up'))

if __name__=='__main__':
    {'gemma':gemma,'qwen':qwen}[sys.argv[1]](Path(sys.argv[2]))
