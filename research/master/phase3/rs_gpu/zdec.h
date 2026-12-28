// GPU decoder of the compact store (zdec.cu)
#pragma once
#include <cstddef>
#include <cstdint>
void* zdec_pinned(size_t bytes);
void zdec_init(const zg::ModelView& model, size_t max_residues, size_t max_entries, size_t max_bytes);
// entries i < n: payload z[off[i], off[i+1]), length L[i], output at 3 * ro[i] of out as x[L] y[L] z[L]; order: decode order (longest first). Returns the number of corrupt entries.
int zdec_run(const uint8_t* z, const uint64_t* off, const uint32_t* L, const uint64_t* ro, const uint32_t* order, size_t n, bool aa, float* out);
