# SPDX-License-Identifier: AGPL-3.0-only
"""Compare Mali M=1 and A76 on exactly the same resident B prefill."""
from pathlib import Path
import json
import subprocess as sp
import sys
from verify import reference

def run(binary,model,oracle,action):
    cases=reference(oracle)
    sampler=Path(__file__).resolve().parents[1]/'a76.py'
    command=[sys.executable,'-IB',str(sampler),'native.freq',binary,model,'auto']
    print('start',action,flush=True)
    with sp.Popen(command,stdin=sp.PIPE,stdout=sp.PIPE,text=True) as proc:
        def ask(i,r,mode,steps=16):
            tokens,choices,digest=cases[i]
            print('enter',i,r,mode,steps,flush=True)
            data={'tokens':tokens,'max_tokens':steps+1,'decode':mode,
                  'audit':True,'timing':r>0}
            proc.stdin.write(json.dumps(data)+'\n')
            proc.stdin.flush()
            result=json.loads(proc.stdout.readline())
            assert result['tokens']==choices[:steps+1]
            assert result['path']=='B' and result['mali_calls']==[62,31,32,24,24]
            if steps==16:
                assert result['logits_sha256']==digest
            joint=mode in ('joint','joint-check')
            paired=joint or mode in ('paired','paired-check')
            active=paired or mode in ('mali','check')
            if action.startswith(('group','joint')):
                assert result['decode_pairs']==(56 if joint else 32)*steps*paired, result['decode_pairs']
                assert result['decode_submissions']==(120 if joint else 144 if paired else 176)*steps
            assert result['decode_path']==('mali' if active else 'cpu'),result['decode_path']
            assert result['decode_calls']==[n*steps*active for n in (64,32,32,24,24)],result['decode_calls']
            print('verified',i,r,mode,steps,*result.get('forward_ns',[]),flush=True)
            return result['logits_sha256']
        if action in ('recovery','group-recovery','joint-recovery'):
            ids,choices,digest=cases[0]
            for j in (0,1):
                print('enter recovery',j,flush=True)
                data={'tokens':ids,'max_tokens':17,'decode':'joint' if action=='joint-recovery' else 'paired' if action=='group-recovery' else 'mali','audit':True}
                proc.stdin.write(json.dumps(data)+'\n')
                proc.stdin.flush()
                out=json.loads(proc.stdout.readline())
                assert out['tokens']==choices and out['logits_sha256']==digest
                assert out['path']==('B' if not j else 'cpu')
                assert out['mali_disabled']
                assert out['decode_path']==('cpu-recovery' if not j else 'cpu')
                assert out['decode_calls']==([0,0,1,1,1] if not j and action!='joint-recovery' else [0]*5)
                print('verified recovery',j,out['decode_path'],*out['decode_calls'],flush=True)
        elif action=='group-profile':
            ask(0,0,'paired')
            for j,i in enumerate((0,5,7,9)):
                for m in (('mali','paired') if j%2==0 else ('paired','mali')):
                    ask(i,0,m)
        elif action=='joint-check':
            assert ask(0,0,'paired',1)==ask(0,0,'joint-check',1)
            ask(0,0,'joint')
        elif action=='group-check':
            assert ask(0,0,'mali',1)==ask(0,0,'paired-check',1)
            ask(0,0,'paired')
        elif action=='pilot':
            assert ask(0,0,'cpu',1)==ask(0,0,'check',1)
            ask(0,0,'mali')
            for m in ['cpu','mali']:
                ask(0,1,m)
        elif action in ('pairs','group-pairs','joint-pairs','joint-chart'):
            for j,i in enumerate((0,5,7,9)):
                if action=="joint-chart" and i!=9: continue
                for r in range(3):
                    modes=['paired','joint'] if action in ('joint-pairs','joint-chart') else ['mali','paired'] if action=='group-pairs' else ['cpu','mali']
                    if (j+r)%2:
                        modes.reverse()
                    for m in modes:
                        ask(i,r,m)
        else:
            raise ValueError(action)
        proc.stdin.close()
        assert proc.wait()==0

if __name__=='__main__':
    run(*sys.argv[1:])
