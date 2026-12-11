// SPDX-License-Identifier: AGPL-3.0-or-later
// This file is included in the private bridge after its original GQA binder.
int s02_reject_unwired() {
    std::fprintf(stderr,"S02_STOP mode=T1 kind=%s ordinal=%d reason=direct-pack-or-consumer-not-wired fixture=%d\n",
                 row ? "linear" : (gqa_scope ? "gqa" : "unknown"), row ? row->ordinal : -1, int(is_fixture));
    return RK_NPU_ERR_SUBMIT;
}
