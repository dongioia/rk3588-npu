# SPDX-License-Identifier: AGPL-3.0-only
"""Replay stock length_oracle vectors through the installed JSON Lines command."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

def reference(path):
    cases = []
    with open(path,'rb') as f:
        for i in range(12):
            n=(64,32,128)[(i%3+i//3)%3]
            tokens=list(struct.unpack(f'<{n}i',f.read(4*n)))
            digest=hashlib.sha256()
            choices=[]
            for _ in range(17):
                choices.append(struct.unpack('<i',f.read(4))[0])
                raw=f.read(4*248320)
                assert len(raw)==4*248320
                digest.update(raw)
            cases.append((tokens,choices,digest.hexdigest()))
        assert not f.read(1)
    return cases

def run(binary,model,oracle,mode):
    cases=reference(oracle)
    env=os.environ.copy()
    if mode=='no-device':
        env['VK_DRIVER_FILES']='/dev/null'
        env['VK_ICD_FILENAMES']='/dev/null'
    sampler=Path(__file__).resolve().parents[1]/'a76.py'
    command=[sys.executable,'-IB',str(sampler),mode+'.freq',binary,model,
             'cpu' if mode=='cpu' else 'auto']
    print('enter',mode,flush=True)
    with sp.Popen(command,stdin=sp.PIPE,stdout=sp.PIPE,text=True,env=env) as proc:
        def ask(req):
            proc.stdin.write(json.dumps(req)+'\n')
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())
        assert 'error' in ask({'tokens':[-1]})
        assert 'error' in ask({'prompt':'','max_tokens':0})
        if mode=='auto':
            smoke=ask({'prompt':'Hello','max_tokens':2})
            assert smoke['tokens'] and smoke['path']=='cpu' and isinstance(smoke['text'],str)
            print('text cpu ok',flush=True)
        for j,i in enumerate({'auto':[0,1,2,5,0,0],'cpu':[0],'no-device':[0,1],
                              'no-plugin':[0],'reject-output':[0,1]}[mode]):
            ids,choices,digest=cases[i]
            force=mode=='auto' and j==4
            path='cpu'
            if mode=='auto' and not force:
                path='B' if len(ids)==64 else 'R'
            elif mode in ('no-device','reject-output') and not j:
                path='cpu-recovery'
            print('enter',mode,j,i,path,flush=True)
            out=ask({'tokens':ids,'max_tokens':17,'cpu':force,'audit':True})
            assert out['tokens']==choices and out['logits_sha256']==digest
            assert out['prompt_tokens']==len(ids) and out['path']==path, out['path']
            expected={'B':[62,31,32,24,24],'R':[62,0,0,0,0]}.get(path,[0]*5)
            assert out['mali_calls']==expected and out['mali_disabled']==(mode!='auto')
            print('verified',mode,j,i,len(ids),path,*expected,flush=True)
        proc.stdin.close()
        assert proc.wait()==0
    print('complete',mode,flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
