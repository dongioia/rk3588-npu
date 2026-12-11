// SPDX-License-Identifier: AGPL-3.0-or-later
#include <stdatomic.h>
#include <stdint.h>
static _Atomic uint64_t jobs,tasks;
extern int __real_g1gqa_rocket_submit_tasks(int,const void*,uint32_t,const uint32_t*,uint32_t,const uint32_t*,uint32_t);
int __wrap_g1gqa_rocket_submit_tasks(int fd,const void* desc,uint32_t count,
       const uint32_t* in,uint32_t ni,const uint32_t* out,uint32_t no) {
    int rc=__real_g1gqa_rocket_submit_tasks(fd,desc,count,in,ni,out,no);
    if(!rc){
        atomic_fetch_add_explicit(&jobs,1,memory_order_relaxed);
        atomic_fetch_add_explicit(&tasks,count,memory_order_relaxed);
    }
    return rc;
}
void g1gqa_ledger(uint64_t* out) {
    out[0]=atomic_load_explicit(&jobs,memory_order_relaxed);
    out[1]=atomic_load_explicit(&tasks,memory_order_relaxed);
}
