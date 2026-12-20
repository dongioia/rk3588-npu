// SPDX-License-Identifier: AGPL-3.0-only
// Valid only during the two synchronous calls around one paired projection.
struct tb_pair {
    const void *weight[2];
    float *output[2];
};
