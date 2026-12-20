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
i=s.index('for (int j = 0; j < nb; j++) {',s.index('int32_t *restrict ob = (int32_t *)w->out_all.ptr;'))
j=s.index('/* No FINI_BO',i)
s=s[:i]+'''if (gw && direct) {
                        extern void ink_reduce(int, int, int, const int32_t *);
                        extern int ink_native;
                        if (M!=112 || (Kt!=32 && Kt!=256) || Kt!=t->group || nsub!=768 || nb!=nG ||
                            w->out_slot!=112*768 || w->n0%768 || w->n0<0 || w->n0>=2304) {
                            t->ret=-1;return NULL;
                        }
                        for (int j=0;j<nb;j++) {
                            if (w->bg[j]!=j || w->boff[j]!=j*w->out_slot ||
                                w->bMtile[j]!=M || w->bNtile[j]!=nsub) {
                                t->ret=-1;return NULL;
                            }
                            if(!ink_native)
                                cube_gather_i32(t->C+(size_t)j*M*N+w->n0,N,ob+w->boff[j],M,nsub,0);
                        }
                        if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);
                    } else '''+s[i:]
s+='''
int ink_native;
int ink_fit(int groups,int span) {
    int m=0,k=0,n=0;
    int rows=rocket_hw_current()->max_tile;
    int cols=rki_nstep(2304,3);
    int tiles=rocket_matmul_plan_int8_gw(rows,span*groups,cols,span,&m,&k,&n);
    return cols==768 && tiles==groups && tiles<=I8_BATCH && m>=112 && k==span && n==cols;
}
int ink_plan(int groups) { return ink_fit(groups,32); }
int ink_planes(rocket_i8_ctx *ctx, int n, const int8_t *x, int32_t *planes, rocket_i8_weights *w,int native) {
    if (!ctx || !x || !planes || !w || n>I8_BATCH)return -1;
    const int span=w->group;
    if(span==256){
        if(!native || (n!=2 && n!=6 && n!=18))return -1;
    }else if(span!=32 || (n!=8 && n!=24))return -1;
    rki_scratch *sc;
    if(rki_resolve(ctx,"planes",112,span*n,2304,w,&sc)||sc->nt!=3)return -1;
    for(int j=0;j<3;j++)
        if(sc->w[j].nMt!=1 || sc->w[j].nNt!=1 || sc->w[j].nKt!=n ||
            sc->w[j].Nt!=768 || sc->w[j].Kt!=span)return -1;
    ink_native=native;
    rki_arg arg={.A=x,.C=planes,.M=112,.K=span*n,.N=2304,.group=span};
    return rki_run(ctx,sc,w,&arg);
}
'''
Path('planes.c').write_text(s)
