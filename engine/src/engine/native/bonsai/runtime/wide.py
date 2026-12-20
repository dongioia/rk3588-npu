# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize a private copy of the resident engine for the pinned Bonsai 27B."""
from pathlib import Path
import shutil
import sys

def replace(s,*pairs):
    for old,new in pairs:
        if old not in s:
            raise ValueError(old)
        s=s.replace(old,new)
    return s

def specialize(src,dst):
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('*.txt','*.md','__pycache__'))
    def patch(name,*pairs):
        p=dst/name
        p.write_text(replace(p.read_text(),*pairs))

    patch('worker.cpp',('if (n==32 || n==128) policy=3;', '// Only B at 64 is qualified for this adapter.'),
          ('2556640128','7673194848'),('Bonsai 9B','Bonsai 27B'),
        ('1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d',
         '84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa'),
        ('else ++calls[group];','else ++calls[group==7?2:group];'))
    patch('route.inc',('12288','17408'),('4096','5120'),('8192','10240'),
          ('(strstr(name,".attn_qkv.weight") || strstr(name,".attn_q.weight"))',
           'strstr(name,".attn_qkv.weight")'),
          ('return 2;', 'return 2;\n    if (k==5120 && n==12288 && strstr(name,".attn_q.weight")) return 7;'),
          ('n==5120 && strstr(name,".attn_gate','n==6144 && strstr(name,".attn_gate'),
          ('k==5120 && n==5120','k==6144 && n==5120'))
    patch('pair.inc',('4096','5120'),('12288','17408'),('6144','8704'),
          ('1536','2176'),('128*sizeof','160*sizeof'),('1024','1280'),
          ('32*ith','40*ith'),('64*ch','80*ch'))
    patch('recurrent.inc',('tb_gate[4096]','tb_gate[6144]'),
          ('t*1024','t*1536'),('1024*sizeof','1536*sizeof'),
          ('4096>>j','j?3072:5120'),('x,4096','x,6144'),
          ('4096','5120'),('1024','1280'),('8192','10240'),
          ('32*t','40*t'),('64*c','80*c'))
    patch('prepare.py',('params.wsize>=128','params.wsize>=160'))
    patch('build.sh',('python3 -IB panel_build.py','python3 -IB "$src/runtime/wide.py" queues\npython3 -IB panel_build.py'),
          ('four down;','four down ssm;'),('64 192;','80 272 96;'))
    patch('single.comp',('6208','8256'),('index>=6144) return','index>=8192) return'),
          ('4096','5120'),('2048','3072'),('12288','17408'),('6144','8704'))
    patch('mali.cpp',('single64.h','single80.h'),('single192.h','single272.h'),
          ('#include "four_spv.h"','#include "four_spv.h"\n#include "ssm_spv.h"\n#include "single96.h"'),
          ('namespace square {','namespace query {\n#include "query_queue.inc"\n}\nnamespace ssm {\n#include "ssm_queue.inc"\n}\nnamespace square {'),
          ('Group==2?6144','Group==2?8192'),('2048','3072'),
          ('6144,64,0','8704,80,0'),('3072,192,1','2560,272,1'),
          ('4096,64,2','5120,80,2'),('3072,64,3','3072,80,3'),
          ('square::IntegerQueue,3072,64,4','ssm::IntegerQueue,2560,96,4'),
          ('        using Job','''        if (group==7 && (rows==1 || rows==64)) {
            project<query::IntegerQueue,6144,80,7>(rows,w,x,out);
            return 1;
        }
        using Job'''))

def queues():
    # Avoid a second full CPU bank on 27B. Keep the packed mmap blocks
    # and transpose their bits in registers with the existing NEON kernel.
    panel=Path('panel_kernel.inc')
    body=panel.read_text()
    start=body.index(Path('panels.inc').read_text())
    end=body.index('// Valid only during the two synchronous calls',start)
    panel.write_text(body[:start]+"""
static const block_q2_0 *tb_panels(const struct ggml_tensor *w) {
    return (const block_q2_0 *)w->data;
}
#define tb_fast tb_rows
"""+body[end:])
    # name, template, old and new slot counts, widths, pitch, blocks
    layouts=[
        ('four','four',65,129,6144,8704,6144,8704,64,80),
        ('down','down',33,65,2048,2560,2048,2560,192,272),
        ('qkv','qkv',33,49,4096,5120,6144,8192,64,80),
        ('square','square',25,49,2048,3072,2048,3072,64,80),
        ('query','square',25,17,2048,6144,2048,6144,64,80),
        ('ssm','square',25,49,2048,2560,2048,2560,64,96)]
    templates={p.stem:p.read_text() for p in Path('.').glob('*_queue.inc')}
    shader=Path('four.comp').read_text()
    for name,base,a,b,c,d,e,f,h,k in layouts:
        s=replace(templates[base+'_queue'],(f'slots={a}',f'slots={b}'),
            (f'cols=={c}',f'cols=={d}'),(f'{e}ULL*{h}',f'{f}ULL*{k}'),
            (f'groups=={2*h}',f'groups=={2*k}'),(f'single{h}',f'single{k}'))
        if name=='qkv':
            s=replace(s,('97u','129u'))
        if name=='ssm':
            s=replace(s,('four_spv','ssm_spv'))
        Path(name+'_queue.inc').write_text(s)
        if name in ('four','down','ssm'):
            Path(name+'.comp').write_text(replace(shader,('128*9',f'{2*k}*9'),('b<64',f'b<{k}')))

if __name__=='__main__':
    if sys.argv[1:]==['queues']:
        queues()
    else:
        specialize(Path(__file__).resolve().parent,Path(sys.argv[1]))
