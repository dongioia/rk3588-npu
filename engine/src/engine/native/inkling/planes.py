# SPDX-License-Identifier: AGPL-3.0-only
"""Generate a benchmark-only translation unit from the pinned rocket-userspace source."""
from pathlib import Path
import hashlib,sys
source=Path(sys.argv[1]).read_bytes()
if hashlib.sha256(source).hexdigest()!='5c587e85db47013ba8124bdc92eaf381656cb5def917d2fb084b4003a1617c72':
    raise ValueError('unexpected rocket_prepacked_int8.c')
s=source.decode()
s=s.replace('const int direct = !gw;', 'const int direct = !gw || t->C != NULL;')
s=s.replace('if (gw) memset(facc','if (gw && !direct) memset(facc')
s=s.replace('if (gw)                                   /* b_scale','if (gw && !direct)                        /* b_scale')
i=s.index('if (gw) {',s.index('int32_t *restrict slot = ob'))
s=s[:i]+'''if (gw && direct) {
                            if (Kt != 32 || w->bg[j] < 0 || w->bg[j] >= nG) {
                                t->ret = -1;
                                return NULL;
                            }
                            size_t offset = ((size_t)w->bg[j]*M + w->bm0[j])*N
                                            + w->n0 + w->bn0[j];
                            cube_gather_i32(t->C + offset, N, slot, w->bMtile[j], w->bNtile[j], 0);
                        } else '''+s[i:]
s+='''
// T5.13: group-wise jobs, separate raw output plane for each group of 32.
// The benchmark owns exactly 72 x 128 x 3072 signed output words.
int g1w8_planes(rocket_i8_ctx *ctx, const int8_t *x, int32_t *planes, rocket_i8_weights *w) {
    if (!ctx || !x || !planes || !w || w->group!=32) return -1;
    rki_scratch *sc;
    if (rki_resolve(ctx,"planes",128,2304,3072,w,&sc)) return -1;
    rki_arg arg = {.A=x,.C=planes,.M=128,.K=2304,.N=3072,.group=32};
    return rki_run(ctx,sc,w,&arg);
}
'''
Path('planes.c').write_text(s)
