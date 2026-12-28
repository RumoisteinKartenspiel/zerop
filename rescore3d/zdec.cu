// zdec: decodes a batch of entries of the compact store on the GPU into float x[L] y[L] z[L] per entry (same integer decoder as the CPU, zgeom.h, so the coordinates are identical).
#include "../../h_codec/src/zgeom.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "zdec.h"
using namespace zg;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "zdec: CUDA error %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
__global__ void k_dec(ModelView m, const uint8_t* zcd, const uint64_t* off, const uint32_t* L, const uint64_t* ro, const uint32_t* order, uint32_t n, int32_t* xyz, float* out, uint8_t* isb, int16_t* cell, bool aa, int* bad) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return; const uint32_t e = order[t]; const uint64_t r = ro[e]; const int l = L[e];
    if (!decode_entry_v(m, zcd + off[e], off[e + 1] - off[e], l, xyz + 3 * r, nullptr, isb + r, cell + r, aa)) { atomicAdd(bad, 1); return; }
    const int32_t* I = xyz + 3 * r; float* o = out + 3 * r; for (int j = 0; j < l; ++j) { o[j] = I[3 * j] * (1.f / (1 << QC)); o[l + j] = I[3 * j + 1] * (1.f / (1 << QC)); o[2 * (size_t)l + j] = I[3 * j + 2] * (1.f / (1 << QC)); }
}
template <class T> static T* dev(size_t n) { void* p; CK(cudaMalloc(&p, n * sizeof(T) + 16)); return (T*)p; }
template <class T> static const T* up(const T* h, size_t n) { T* p = dev<T>(n); CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); return p; }
static ModelView M; static uint8_t *Z, *B; static uint64_t *O, *R; static uint32_t *LL, *OR; static int32_t* X; static float* F; static int16_t* C; static int* BAD;
void* zdec_pinned(size_t n) { void* p; CK(cudaHostAlloc(&p, n, cudaHostAllocDefault)); return p; }
void zdec_init(const ModelView& h, size_t res, size_t ent, size_t bytes) {
    M = h; M.nphi = up(h.nphi, h.nA); M.off = up(h.off, h.nA + 1); M.dir = up(h.dir, 3 * (size_t)h.ncell); M.rad = up(h.rad, h.nr); M.b1 = up(h.b1, h.ncell); M.c2 = up(h.c2, h.ncell);
    M.rcum = up(h.rcum, (size_t)h.n2 * (h.nA + 1)); M.pcum = up(h.pcum, (size_t)h.n2 * (h.ncell + h.nA)); M.bcum = up(h.bcum, h.nr + 1); M.aacum = up(h.aacum, (size_t)h.naactx * (NAA + 1));
    Z = dev<uint8_t>(bytes); B = dev<uint8_t>(res); O = dev<uint64_t>(ent + 1); R = dev<uint64_t>(ent + 1); LL = dev<uint32_t>(ent); OR = dev<uint32_t>(ent); X = dev<int32_t>(3 * res); F = dev<float>(3 * res); C = dev<int16_t>(res); BAD = dev<int>(1);
}
int zdec_run(const uint8_t* z, const uint64_t* off, const uint32_t* L, const uint64_t* ro, const uint32_t* order, size_t n, bool aa, float* out) {
    if (!n) return 0; CK(cudaMemcpy(Z, z, off[n], cudaMemcpyHostToDevice)); CK(cudaMemcpy(O, off, (n + 1) * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(R, ro, (n + 1) * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(LL, L, n * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(OR, order, n * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(BAD, 0, 4));
    k_dec<<<(unsigned)((n + 63) / 64), 64>>>(M, Z, O, LL, R, OR, (uint32_t)n, X, F, B, C, aa, BAD); CK(cudaGetLastError()); CK(cudaMemcpy(out, F, 12 * ro[n], cudaMemcpyDeviceToHost)); int b; CK(cudaMemcpy(&b, BAD, 4, cudaMemcpyDeviceToHost)); return b;
}
