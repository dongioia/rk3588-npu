# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the two weight orders against the same full-logit oracle."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

def fixtures(path, wide):
    blob=Path(path).read_bytes()
    expected=('f360deb3227b8f8aba7d2dec355f087e811d49d8666e88a201a20c479b9e8e3e' if wide else
              '55ec895b8ad084ce0083b198f1f9640e681d0e64fe03f32db3273bf9d5c1a778')
    assert hashlib.sha256(blob).hexdigest()==expected
    pos=0
    for i in range(2 if wide else 12):
        n=64 if wide else (64,32,128)[(i%3+i//3)%3]
        tokens=struct.unpack_from(f'<{n}i',blob,pos)
        pos+=4*n
        choices,digests=[],[]
        h=hashlib.sha256()
        for _ in range(17):
            choices.append(struct.unpack_from('<i',blob,pos)[0])
            pos+=4
            h.update(blob[pos:pos+4*248320])
            pos+=4*248320
            digests.append(h.hexdigest())
        if n==64:yield tokens,choices,digests
    assert pos==len(blob)

def main(binary,model,oracle,size,mode,sampler):
    assert size in ('9','27') and mode in ('base','layout','recover')
    wide=size=='27'
    cases=list(fixtures(oracle,wide))
    assert len(cases)==(2 if wide else 4)
    cmd=[sys.executable,'-IB',sampler,'native.freq',binary,model,'auto']
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        def ask(i,steps,timed):
            ids,choices,digests=cases[i]
            print('enter',size,mode,i,steps,timed,flush=True)
            data=dict(tokens=ids,max_tokens=steps+1,decode='joint',audit=True,timing=timed)
            p.stdin.write(json.dumps(data)+'\n')
            p.stdin.flush()
            v=json.loads(p.stdout.readline())
            assert v['tokens']==choices[:steps+1] and v['logits_sha256']==digests[steps]
            if mode=='recover':
                assert v['path']==('B' if i==0 else 'cpu')
                assert v['mali_disabled'] and v['decode_path']==('cpu-recovery' if i==0 else 'cpu')
            else:
                assert v['path']=='B' and not v['mali_disabled']
                assert v['mali_calls']==([126,63,64,48,48] if wide else [62,31,32,24,24])
                assert v['decode_submissions']==steps*(240 if wide else 120)
                assert v['decode_pairs']==steps*(112 if wide else 56)
            print('layout',size,mode,i,steps,*v.get('forward_ns',[]),flush=True)
        if mode=='recover':
            ask(0,1,False)
            ask(1,1,False)
        else:
            ask(0,16,False)
            for i in range(len(cases)):ask(i,16,True)
        p.stdin.close()
        assert p.wait()==0
    print('identity')

if __name__=='__main__':main(*sys.argv[1:])
