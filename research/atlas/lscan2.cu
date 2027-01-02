// lscan2: best ungapped diagonal segment of every query against every entry, learned letters (256) plus, optionally, the pair (3Di, amino acid) in one pass.
//   lscan2 DB.u8 DB.off PROFILES K OUT [PAIR.u16] [--check] [--first N]     DB.u8: one learned letter per residue; PAIR.u16: 3Di * 21 + amino acid; DB.off: uint64 offsets [n + 1]
// PROFILES: int32 nq, int32 two (1: with pair profiles), then per query int32 L, int8 P[256][L], int8 P2[441][L]. OUT: per query K records {uint32 entry, float score / sqrt(max(Lq, Lt))}, best first.
// --first N: two steps. All entries are scored with the learned letters only; the best N are scored again with letters and pairs. The pairs then stay in host memory: the GPU holds and reads 1 byte per residue, plus the N entries.
// One warp per entry. Thread t holds cells t*C .. t*C+C-1 of the running diagonal scores as packed half precision pairs; a step is: shift by one cell, add the profile rows, maximum with 0, maximum with the best.
// Half precision is exact for whole numbers up to 2048 (a partial sum can pass it, so the check demands equality up to 1900); above that the score is rounded (relative error below 0.001 per step). The best K are selected on the GPU.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
using std::vector; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ half2 H2(uint32_t x) { return *reinterpret_cast<half2*>(&x); }   // raw bits
__device__ __forceinline__ uint32_t U2(half2 x) { return *reinterpret_cast<uint32_t*>(&x); }
template <int W> __device__ __forceinline__ void row(const uint32_t* p, uint32_t* v) { if constexpr (W % 4 == 0) { for (int k = 0; k < W; k += 4) { const uint4 a = *(const uint4*)(p + k); v[k] = a.x; v[k + 1] = a.y; v[k + 2] = a.z; v[k + 3] = a.w; } } else if constexpr (W % 2 == 0) { for (int k = 0; k < W; k += 2) { const uint2 a = *(const uint2*)(p + k); v[k] = a.x; v[k + 1] = a.y; } } else for (int k = 0; k < W; ++k) v[k] = p[k]; }
template <int W, bool TWO> __global__ void scan(const uint32_t* db, const uint32_t* db2, const uint64_t* off, const uint32_t* order, uint32_t n, const uint32_t* prof, const uint32_t* prof2, int Lq, uint32_t* next, float* out) {   // W = packed pairs per thread
  const int lane = threadIdx.x & 31; constexpr int R = 32 * W; const uint32_t zero = 0;
  for (;;) {
    uint32_t w = 0; if (lane == 0) w = atomicAdd(next, 32u); w = __shfl_sync(~0u, w, 0); if (w >= n) return; const uint32_t we = min(w + 32, n);
    for (; w < we; ++w) { const uint32_t e = order[w]; const uint64_t a = off[e], b = off[e + 1]; uint32_t h[W]; half2 best = H2(zero); for (int c = 0; c < W; ++c) h[c] = 0; uint32_t x = db[a >> 2], y = TWO ? db2[a >> 1] : 0;
      for (uint64_t j = a; j < b; ++j) { if ((j & 3) == 0) x = db[j >> 2]; if (TWO && (j & 1) == 0) y = db2[j >> 1];
        const uint32_t l = (x >> (8 * (j & 3))) & 255; uint32_t v[W], u[W]; row<W>(prof + (size_t)l * R + lane * W, v); if (TWO) row<W>(prof2 + (size_t)((y >> (16 * (j & 1))) & 65535) * R + lane * W, u);
        uint32_t in = __shfl_up_sync(~0u, h[W - 1], 1); if (lane == 0) in = 0;
        for (int c = W - 1; c >= 0; --c) { half2 s = H2(__funnelshift_l(c ? h[c - 1] : in, h[c], 16)); s = s + H2(v[c]); if (TWO) s = s + H2(u[c]); s = __hmax2(s, H2(zero)); h[c] = U2(s); best = __hmax2(best, s); } }
      float m = fmaxf(__half2float(__low2half(best)), __half2float(__high2half(best))); for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k)); if (lane == 0) out[e] = m / sqrtf((float)max((uint32_t)Lq, (uint32_t)(b - a))); } } }
__global__ void hist(const float* s, uint32_t n, uint32_t* H) { for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(H + min(65535, (int)(s[i] * 256.f)), 1u); }
__global__ void pick(const float* s, uint32_t n, int lo, uint32_t* cnt, uint32_t* id, float* v) { for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) if (min(65535, (int)(s[i] * 256.f)) >= lo) { const uint32_t p = atomicAdd(cnt, 1u); id[p] = i; v[p] = s[i]; } }
static vector<char> rd(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); vector<char> v(ftell(f)); rewind(f); if (fread(v.data(), 1, v.size(), f) != v.size()) exit(1); fclose(f); return v; }
template <class T> T* up(const void* p, size_t b) { T* d; CK(cudaMalloc(&d, b + 16)); CK(cudaMemcpy(d, p, b, cudaMemcpyHostToDevice)); return d; }
int main(int c, char** v) {
  if (c < 6) return 2; double t0 = now(); bool check = false; uint32_t first = 0; const char* pf = nullptr; for (int i = 6; i < c; ++i) if (!strcmp(v[i], "--check")) check = true; else if (!strcmp(v[i], "--first")) first = atoi(v[++i]); else pf = v[i]; if (first && (check || !pf)) return 2;
  auto D = rd(v[1]), O = rd(v[2]), P = rd(v[3]); vector<char> D2; if (pf) D2 = rd(pf); const uint32_t n = O.size() / 8 - 1; const uint64_t* off = (const uint64_t*)O.data(); const int K = std::min<int64_t>(atoi(v[4]), n); if (off[n] != D.size() || (pf && D2.size() != 2 * D.size())) { fprintf(stderr, "sizes differ\n"); return 1; }
  vector<uint32_t> ord(n); std::iota(ord.begin(), ord.end(), 0u); std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; });
  auto db = up<uint32_t>(D.data(), D.size()); auto db2 = pf && !first ? up<uint32_t>(D2.data(), D2.size()) : nullptr; auto doff = up<uint64_t>(off, O.size()); auto dord = up<uint32_t>(ord.data(), 4ull * n); uint32_t *next, *H, *did; float *ds, *dv; uint32_t* pr1; uint32_t* pr2; const int MX = 4096;
  CK(cudaMalloc(&next, 4)); CK(cudaMalloc(&H, 4 * 65536)); CK(cudaMalloc(&ds, 4ull * n)); CK(cudaMalloc(&did, 4ull * n)); CK(cudaMalloc(&dv, 4ull * n)); CK(cudaMalloc(&pr1, 2ull * 256 * MX)); CK(cudaMalloc(&pr2, 2ull * 441 * MX));
  const char* p = P.data(); int nq, two; memcpy(&nq, p, 4); memcpy(&two, p + 4, 4); p += 8; if (two && !pf) { fprintf(stderr, "pair letters missing\n"); return 1; } FILE* f = fopen(v[5], "wb"); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); const int B = pr.multiProcessorCount * 16; double ts = 0, t1 = now(), worst = 0; uint64_t cells = 0; vector<uint32_t> h(65536), id; vector<float> sc;
  vector<uint64_t> so; uint64_t cap = 0; char *h1, *h2, *s1, *s2; uint64_t* sof = nullptr; uint32_t* sod = nullptr; double t_first = 0; if (first) { CK(cudaMalloc(&sof, 8ull * (2ull * n + 1))); CK(cudaMalloc(&sod, 4ull * n)); CK(cudaFree(ds)); CK(cudaMalloc(&ds, 8ull * n)); CK(cudaFree(did)); CK(cudaMalloc(&did, 8ull * n)); CK(cudaFree(dv)); CK(cudaMalloc(&dv, 8ull * n)); }
  for (int q = 0; q < nq; ++q) { int L; memcpy(&L, p, 4); p += 4; const int8_t *P1 = (const int8_t*)p, *P2 = P1 + 256ull * L; p += (256ull + (two ? 441 : 0)) * L; const int W = (L + 63) / 64, Lp = 64 * W; if (Lp > MX) { fprintf(stderr, "query too long\n"); return 1; } const double a = now();
    auto conv = [&](const int8_t* S, int R, uint32_t* d) { vector<half> T((size_t)R * Lp); 
#pragma omp parallel for num_threads(4)
      for (int r = 0; r < R; ++r) for (int i = 0; i < Lp; ++i) T[(size_t)r * Lp + i] = __float2half(i < L ? (float)S[(size_t)r * L + i] : -1000.f); CK(cudaMemcpy(d, T.data(), 2 * T.size(), cudaMemcpyHostToDevice)); };
    auto scan_ = [&](bool tw, const uint32_t* d1, const uint32_t* d2, const uint64_t* of, const uint32_t* od, uint32_t n) { CK(cudaMemset(next, 0, 4));
#define R(z) case z: if (tw) scan<z, true><<<B, 128>>>(d1, d2, of, od, n, pr1, pr2, L, next, ds); else scan<z, false><<<B, 128>>>(d1, d2, of, od, n, pr1, pr2, L, next, ds); break;
      switch (W) { R(1) R(2) R(3) R(4) R(5) R(6) R(7) R(8) R(9) R(10) R(11) R(12) R(13) R(14) R(15) R(16) R(17) R(18) R(19) R(20) R(21) R(22) R(23) R(24) R(28) R(32) default: fprintf(stderr, "length class %d missing\n", W); exit(1); } };
    vector<uint32_t> o; auto best = [&](uint32_t n, uint32_t K) { CK(cudaMemset(H, 0, 4 * 65536)); hist<<<1024, 256>>>(ds, n, H); CK(cudaGetLastError()); CK(cudaMemcpy(h.data(), H, 4 * 65536, cudaMemcpyDeviceToHost)); int lo = 65536; uint64_t m = 0; while (lo > 0 && m < K) m += h[--lo];
      CK(cudaMemset(next, 0, 4)); pick<<<1024, 256>>>(ds, n, lo, next, did, dv); id.resize(m); sc.resize(m); CK(cudaMemcpy(id.data(), did, 4 * m, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sc.data(), dv, 4 * m, cudaMemcpyDeviceToHost)); return m; };
    conv(P1, 256, pr1); if (two) conv(P2, 441, pr2); uint64_t m;
    if (!first) { scan_(two, db, db2, doff, dord, n); m = best(n, K); }
    else { scan_(false, db, nullptr, doff, dord, n); m = best(n, std::min(first, n)); const double b = now(); t_first += b - a; vector<uint32_t> e(id); std::sort(e.begin(), e.end()); so.resize(m + 1); so[0] = 0; for (size_t k = 0; k < m; ++k) so[k + 1] = (so[k] + off[e[k] + 1] - off[e[k]] + 3) & ~3ull; const uint64_t T = so[m]; if (T > cap) { if (cap) { cudaFreeHost(h1); cudaFreeHost(h2); cudaFree(s1); cudaFree(s2); } cap = T * 3 / 2; CK(cudaMallocHost(&h1, cap)); CK(cudaMallocHost(&h2, 2 * cap)); CK(cudaMalloc(&s1, cap + 16)); CK(cudaMalloc(&s2, 2 * cap + 16)); }
      // offsets are padded to 4 residues; the ends must be exact, so the entries are laid out as [start, end) pairs: even slots = entries, odd slots = padding
      vector<uint64_t> of2(2 * m + 1); vector<uint32_t> od(m);
#pragma omp parallel for num_threads(8)
      for (size_t k = 0; k < m; ++k) { const uint64_t l = off[e[k] + 1] - off[e[k]]; memcpy(h1 + so[k], D.data() + off[e[k]], l); memcpy(h2 + 2 * so[k], D2.data() + 2 * off[e[k]], 2 * l); of2[2 * k] = so[k]; of2[2 * k + 1] = so[k] + l; od[k] = 2 * k; } of2[2 * m] = T;
      std::sort(od.begin(), od.end(), [&](uint32_t x, uint32_t y) { const uint64_t p = of2[x + 1] - of2[x], r = of2[y + 1] - of2[y]; return p != r ? p > r : x < y; });
      CK(cudaMemcpy(s1, h1, T, cudaMemcpyHostToDevice)); CK(cudaMemcpy(s2, h2, 2 * T, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sof, of2.data(), 8 * of2.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(sod, od.data(), 4 * m, cudaMemcpyHostToDevice)); CK(cudaMemset(ds, 0, 8 * m)); scan_(true, (uint32_t*)s1, (uint32_t*)s2, sof, sod, m); m = best(2 * m, K); for (auto& x : id) x = e[x / 2]; }
    o.resize(m); std::iota(o.begin(), o.end(), 0u);
    std::partial_sort(o.begin(), o.begin() + K, o.end(), [&](uint32_t x, uint32_t y) { return sc[x] != sc[y] ? sc[x] > sc[y] : id[x] < id[y]; }); ts += now() - a; cells += (uint64_t)L * off[n];
    for (int k = 0; k < K; ++k) { fwrite(&id[o[k]], 4, 1, f); fwrite(&sc[o[k]], 4, 1, f); }
    if (check) { vector<float> s(n); CK(cudaMemcpy(s.data(), ds, 4ull * n, cudaMemcpyDeviceToHost)); for (uint32_t z = 0; z < 2000; ++z) { const uint32_t e = (uint64_t)z * n / 2000; vector<int> g(L + 1, 0); int best = 0; for (uint64_t j = off[e]; j < off[e + 1]; ++j) for (int i = L - 1; i >= 0; --i) { const int t = P1[(size_t)(uint8_t)D[j] * L + i] + (two ? P2[(size_t)((uint16_t*)D2.data())[j] * L + i] : 0); g[i + 1] = std::max(0, (i ? g[i] : 0) + t); best = std::max(best, g[i + 1]); }
        const double r = best / sqrt((double)std::max<uint64_t>(L, off[e + 1] - off[e])), dd = fabs(s[e] - r) / std::max(r, 1e-9); if (r > 0 && best <= 1900 && dd > 1e-4) fprintf(stderr, "check: query %d length %d entry %u length %d score %d, GPU %.4f CPU %.4f\n", q, L, e, (int)(off[e + 1] - off[e]), best, s[e], r); if (r > 0) worst = std::max(worst, best <= 1900 ? (dd > 1e-4 ? 1. : 0.) : dd); } } }
  if (fclose(f)) return 1; printf("{\"queries\": %d, \"entries\": %u, \"residues\": %llu, \"pair\": %d, \"load_s\": %.2f, \"ms_per_query\": %.2f, \"ms_first_step\": %.2f, \"total_s\": %.2f, \"tcups\": %.2f, \"worst_relative_difference\": %s}\n", nq, n, (unsigned long long)off[n], two, t1 - t0, 1e3 * ts / nq, 1e3 * t_first / nq, now() - t0, cells / ts / 1e12, check ? std::to_string(worst).c_str() : "null"); return check && worst > .01; }
