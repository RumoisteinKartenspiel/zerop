// lscan: best ungapped diagonal segment of every query against every entry of a database written in up to 256 letters.
//   lscan DB.u8 DB.off PROFILES K OUT [--check]     DB.u8: one letter per residue; DB.off: uint64 offsets [n+1]
// PROFILES: int32 nq, then per query int32 L, int8 P[256][Lp] (Lp = L rounded up to 32 * ceil(L / 32); padding -128). OUT: per query K records {uint32 entry, float score / sqrt(max(Lq, Lt))}, best first.
// One warp per entry: thread t holds cells t*C .. t*C+C-1 of the running diagonal scores; the row of the profile for the residue's letter is read through the L1 cache. Entries are processed in order of length.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
using std::vector; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
template <int C> __global__ void scan(const uint8_t* db, const uint64_t* off, const uint32_t* order, uint32_t n, const int8_t* prof, int Lp, uint32_t* next, int16_t* out) {
  const int lane = threadIdx.x & 31; constexpr int W = (C + 3) / 4; 
  for (;;) {
    uint32_t w; if (lane == 0) w = atomicAdd(next, 64u); w = __shfl_sync(~0u, w, 0); if (w >= n) return; const uint32_t we = min(w + 64, n);
    for (; w < we; ++w) { const uint32_t e = order[w]; const uint64_t a = off[e], b = off[e + 1]; int h[C], best = 0; for (int c = 0; c < C; ++c) h[c] = 0;
      for (uint64_t j = a; j < b; ++j) { const int8_t* row = prof + (size_t)db[j] * Lp + lane * C; int in = __shfl_up_sync(~0u, h[C - 1], 1); if (lane == 0) in = 0;
        uint32_t v[W]; if (C % 4 == 0) for (int k = 0; k < W; ++k) v[k] = ((const uint32_t*)row)[k];
        for (int c = C - 1; c >= 0; --c) { const int s = C % 4 == 0 ? (int)(int8_t)(v[c >> 2] >> (8 * (c & 3))) : row[c]; const int x = max(0, (c ? h[c - 1] : in) + s); h[c] = x; best = max(best, x); } }
      for (int k = 16; k; k >>= 1) best = max(best, __shfl_xor_sync(~0u, best, k)); if (lane == 0) out[e] = (int16_t)min(best, 32767); } } }
static vector<char> rd(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); vector<char> v(ftell(f)); rewind(f); if (fread(v.data(), 1, v.size(), f) != v.size()) exit(1); fclose(f); return v; }
int main(int c, char** v) {
  if (c < 6) return 2; double t0 = now(); auto D = rd(v[1]), O = rd(v[2]), P = rd(v[3]); const uint32_t n = O.size() / 8 - 1; const uint64_t* off = (const uint64_t*)O.data(); const int K = std::min<int>(atoi(v[4]), n); vector<uint32_t> ord(n); std::iota(ord.begin(), ord.end(), 0u);
  std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; }); uint8_t* db; uint64_t* doff; uint32_t *dord, *next; int16_t* dout; int8_t* dp; CK(cudaMalloc(&db, D.size())); CK(cudaMemcpy(db, D.data(), D.size(), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&doff, O.size())); CK(cudaMemcpy(doff, off, O.size(), cudaMemcpyHostToDevice)); CK(cudaMalloc(&dord, 4ull * n)); CK(cudaMemcpy(dord, ord.data(), 4ull * n, cudaMemcpyHostToDevice)); CK(cudaMalloc(&next, 4)); CK(cudaMalloc(&dout, 2ull * n)); CK(cudaMalloc(&dp, 256 * 4096));
  const char* p = P.data(); int nq; memcpy(&nq, p, 4); p += 4; FILE* f = fopen(v[5], "wb"); vector<int16_t> s(n); vector<float> sc(n); vector<uint32_t> id(n); double ts = 0; double t1 = now(); const bool check = c > 6; uint64_t cells = 0; cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  for (int q = 0; q < nq; ++q) { int L; memcpy(&L, p, 4); p += 4; const int C = (L + 31) / 32, Lp = 32 * C; const int8_t* H = (const int8_t*)p; p += 256ull * Lp; CK(cudaMemcpy(dp, H, 256ull * Lp, cudaMemcpyHostToDevice)); CK(cudaMemset(next, 0, 4)); double a = now(); const int B = pr.multiProcessorCount * 16;
#define R(z) case z: scan<z><<<B, 128>>>(db, doff, dord, n, dp, Lp, next, dout); break;
    switch (C) { R(1) R(2) R(3) R(4) R(5) R(6) R(7) R(8) R(9) R(10) R(11) R(12) R(13) R(14) R(15) R(16) R(17) R(18) R(19) R(20) R(21) R(22) R(23) R(24) R(25) R(26) R(27) R(28) R(29) R(30) R(31) R(32) default: fprintf(stderr, "query longer than 1,024\n"); return 1; }
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); ts += now() - a; cells += (uint64_t)L * off[n]; CK(cudaMemcpy(s.data(), dout, 2ull * n, cudaMemcpyDeviceToHost));
    if (check) for (uint32_t z = 0; z < 2000; ++z) { uint32_t e = (uint64_t)z * n / 2000; vector<int> h(Lp + 1, 0); int best = 0; for (uint64_t j = off[e]; j < off[e + 1]; ++j) { const int8_t* row = H + (size_t)(uint8_t)D[j] * Lp; for (int i = Lp - 1; i >= 0; --i) { h[i + 1] = std::max(0, h[i] + row[i]); best = std::max(best, h[i + 1]); } } if (best != s[e]) { fprintf(stderr, "check failed: query %d entry %u: %d, GPU %d\n", q, e, best, s[e]); return 1; } }
#pragma omp parallel for
    for (uint32_t e = 0; e < n; ++e) sc[e] = s[e] / sqrtf((float)std::max<uint64_t>(L, off[e + 1] - off[e])); std::iota(id.begin(), id.end(), 0u);
    auto cmp = [&](uint32_t a, uint32_t b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; }; std::nth_element(id.begin(), id.begin() + K - 1, id.end(), cmp); std::sort(id.begin(), id.begin() + K, cmp); for (int k = 0; k < K; ++k) { fwrite(&id[k], 4, 1, f); fwrite(&sc[id[k]], 4, 1, f); } }
  if (fclose(f)) return 1; printf("{\"queries\": %d, \"entries\": %u, \"residues\": %llu, \"load_s\": %.2f, \"scan_ms_per_query\": %.2f, \"total_ms_per_query\": %.2f, \"tcups\": %.2f, \"checked\": %s}\n", nq, n, (unsigned long long)off[n], t1 - t0, 1e3 * ts / nq, 1e3 * (now() - t1) / nq, cells / ts / 1e12, check ? "true" : "false"); return 0; }
