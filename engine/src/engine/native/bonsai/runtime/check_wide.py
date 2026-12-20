# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the two stock 27B fixtures with the specialized resident engine."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

def cases(path):
    raw=Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='f360deb3227b8f8aba7d2dec355f087e811d49d8666e88a201a20c479b9e8e3e'
    pos=0
    for _ in range(2):
        ids=struct.unpack_from('<64i',raw,pos)
        pos+=256
        choices=[]
        digests=[]
        h=hashlib.sha256()
        for _ in range(17):
            choices.append(struct.unpack_from('<i',raw,pos)[0])
            pos+=4
            h.update(raw[pos:pos+248320*4])
            pos+=248320*4
            digests.append(h.hexdigest())
        yield ids,choices,digests
    assert pos==len(raw)

def run(binary,model,oracle,action):
    ref=list(cases(oracle))
    sampler=Path(__file__).resolve().parents[1]/'a76.py'
    cmd=[sys.executable,'-IB',str(sampler),'native.freq',binary,model,'auto']
    print('start',action,flush=True)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        def ask(i,m,steps=16,timed=False,fail=None):
            ids,choices,digests=ref[i]
            print('enter',i,m,steps,flush=True)
            p.stdin.write(json.dumps(dict(tokens=ids,decode=m,max_tokens=steps+1,
                                          audit=True,timing=timed))+'\n')
            p.stdin.flush()
            v=json.loads(p.stdout.readline())
            assert v['tokens']==choices[:steps+1] and v['logits_sha256']==digests[steps]
            assert v['path']==('cpu' if fail==1 else 'B')
            assert v['mali_calls']==([0]*5 if fail==1 else [126,63,64,48,48]),v['mali_calls']
            if fail is None:
                assert not v['mali_disabled']
                count={'mali':352,'paired':288,'joint':240,'joint-check':240,'cpu':0}[m]
                assert v['decode_calls']==([steps*n for n in (128,64,64,48,48)] if count else [0]*5)
                assert v['decode_pairs']==steps*({352:0,288:64,240:112,0:0}[count])
                assert v['decode_submissions']==steps*count
            else:
                assert v['mali_disabled'] and v['decode_path']==('cpu-recovery' if not fail else 'cpu')
                assert v['decode_calls']==[0]*5
            print('verified',i,m,steps,*v.get('forward_ns',[]),flush=True)
        if action=='wide-check':
            ask(0,'joint-check',1)
            ask(0,'joint')
        elif action=='wide-recovery':
            ask(0,'joint',1,fail=0)
            ask(0,'joint',1,fail=1)
        elif action=='wide-pairs':
            ask(0,'joint',1)
            for i in range(2):
                for m in (('paired','joint') if not i else ('joint','paired')):
                    ask(i,m,timed=True)
        else:
            raise ValueError(action)
        p.stdin.close()
        assert p.wait()==0

if __name__=='__main__':
    run(*sys.argv[1:])
