// zerop_tm.h -- shared 3D helpers for the 0p kernels (MIT License, see LICENSE).
//
// The 0p kernels use TM-score only in the optional `--rescore3d` stage
// (score = (fwd - rev) * sqrt(lDDT * TM)). TM-score comes from zerop_tm_mit.h, an independent
// MIT implementation (Horn 1987 quaternion superposition; Zhang & Skolnick 2004/2005 TM-score
// search). Every build supports `--rescore3d`; no third-party TM-score code is compiled or linked.
#pragma once

#include "zerop_tm_mit.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

// `--has-tmalign` probe kept for compatibility with older Python wrappers: "1" means the binary
// supports 3D TM-score rescoring (always true now).
inline int zerop_print_has_tmalign() {
    std::puts("1");
    return 0;
}

inline float* zerop_alloc_aligned64_f32(size_t count) {
    size_t raw = count * sizeof(float);
    size_t padded = (raw + 63u) & ~size_t(63u);
    if (padded == 0) padded = 64u;
    void* p = std::aligned_alloc(64u, padded);
    if (!p) {
        std::fprintf(stderr, "error: aligned_alloc(64, %zu) failed\n", padded);
        std::exit(1);
    }
    return static_cast<float*>(p);
}
