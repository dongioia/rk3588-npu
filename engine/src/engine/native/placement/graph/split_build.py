# SPDX-License-Identifier: AGPL-3.0-only
"""Combine the existing ARM prefill, GGML pair hook and resident Vulkan queue."""
import sys
from pathlib import Path
src=Path(__file__).resolve().parent
def edit(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
hook=(src/'hook.inc').read_text()
hook=edit(hook,'(*shared_fn)(', '(*shared_fn)(int,')
hook=edit(hook,'static int joined;', 'static int joined,completed;')
hook=edit(hook,'joined=shared_run(', 'joined=shared_run(-1,')
hook=edit(hook,'if(!joined)return false;','''if(!joined)return false;
        int ok=shared_run(p->ith,d->src[0],next->src[0],x->data,d->data,future);
        if(!p->ith)completed=ok;
        ggml_barrier(p->threadpool);
        if(!completed)return false;''')
adapt=(src/'adapt.py').read_text()
fragment=adapt[adapt.index("key='static int ggml_cpu_try_fuse_ops"):adapt.index('if sys.argv[2:]')]
fragment=edit(fragment,"(root/'hook.inc').read_text()","hook").replace('change(', 'replace(')
build=(src/'arm_build.py').read_text()
key="target=Path('arm_mapped.c').resolve()"
exec(edit(build,key,fragment+key),dict(__file__=str(src/'arm_build.py'),hook=hook))

# The split shader always handles 80 Q8_0 blocks. Width 6144 is
# half of Qwen's QKV/gate pair, not an Inkling projection.
q=Path('dot_queue.inc').read_text()
resident=(src/'resident.py').read_text()
fragment=resident[resident.index('def replace'):resident.index("replace('sizes[2]")]
fragment=edit(fragment,'*4*(cols==17920?252:9*groups)','*34*groups')
scope=dict(s=q)
exec(fragment,scope)
Path('dot_queue.inc').write_text(scope['s'])
