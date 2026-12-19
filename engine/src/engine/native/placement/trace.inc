// SPDX-License-Identifier: AGPL-3.0-only
#include <time.h>
#include <stdio.h>
#include <string.h>
struct h_event { long long begin, end, release; int token, layer, kind, type; };
static struct h_event h_events[65536];
static int h_count, h_token;
static long long h_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec*1000000000LL+t.tv_nsec;
}
__attribute__((visibility("default"))) void ink_mark(int);
void ink_mark(int token) {
    h_token=token;
    if(token>=0)return;
    for(int i=0;i<h_count;i++){
        struct h_event e=h_events[i];
        printf("node %d %d %d %d %lld %lld %lld\n",e.token,e.layer,e.kind,e.type,e.begin,e.end,e.release);
    }
    h_count=0;h_token=0;
}
