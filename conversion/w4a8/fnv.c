// SPDX-License-Identifier: MIT
// 64-bit FNV-1a, continued from the hash h: the fingerprint the engine uses for its plan cache.
#include <stddef.h>
#include <stdint.h>

uint64_t fnv(uint64_t h, const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}
