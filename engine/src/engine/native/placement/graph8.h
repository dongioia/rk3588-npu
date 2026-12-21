// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
struct Routed8 {
    const void *weights;
    float scale;
    const int *rows;
    int count;
    const float *result;
};
struct Bank8;
Bank8 *prepare8(Routed8 *,bool);
void release8(Bank8 *);
bool dispatch8(Bank8 *,Routed8 *,const float *);
extern "C" void g1w8_ledger(uint64_t *);
