// zcodec_gpu.cu: CUDA decoder for zcodec stores (one thread per entry, the shared integer-only zg::decode_entry_v),
// and a decode + featurize pipeline (decoded CA -> zerop 55-D descriptors + 512-D Stage-1 vectors with the copied
// zerop_compact GPU featurizer, zc_feat_gpu.cu) for throughput measurements.
#include "zgeom.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
using namespace zg;

#define CKZ(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "zcodec_gpu: CUDA error %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static double nowg() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void k_decode(ModelView m, const uint8_t* zcd, const uint64_t* off, const uint32_t* L, const uint64_t* roff, const uint32_t* order, size_t n,
                         int32_t* xyz, char* seq, uint8_t* isb, int16_t* cell, bool aa, int* nbad) {
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (t >= n) return;
    uint32_t e = order[t]; uint64_t r0 = roff[e];
    bool ok = decode_entry_v(m, zcd + off[e], off[e + 1] - off[e], (int)L[e], xyz + 3 * r0, seq ? seq + r0 : nullptr, isb + r0, cell + r0, aa);
    if (!ok) atomicAdd(nbad, 1);
}
__global__ void k_to_float(const int32_t* xyz, size_t n3, float* ca) { size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (t < n3) ca[t] = (float)xyz[t] / (float)(1 << QC); }

struct DevModel { ModelView v; std::vector<void*> bufs; };
template <class T> static const T* up(DevModel& d, const T* h, size_t n) { void* p; CKZ(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); CKZ(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); d.bufs.push_back(p); return (const T*)p; }
static DevModel upload_model(const ModelView& h) {
    DevModel d; d.v = h;
    d.v.nphi = up(d, h.nphi, h.nA); d.v.off = up(d, h.off, h.nA + 1); d.v.dir = up(d, h.dir, 3 * (size_t)h.ncell); d.v.rad = up(d, h.rad, h.nr);
    d.v.b1 = up(d, h.b1, h.ncell); d.v.c2 = up(d, h.c2, h.ncell);
    d.v.rcum = up(d, h.rcum, (size_t)h.n2 * (h.nA + 1)); d.v.pcum = up(d, h.pcum, (size_t)h.n2 * (h.ncell + h.nA)); d.v.bcum = up(d, h.bcum, h.nr + 1);
    d.v.aacum = up(d, h.aacum, (size_t)h.naactx * (NAA + 1));
    return d;
}
static void free_model(DevModel& d) { for (void* p : d.bufs) cudaFree(p); }

struct DevStore { uint8_t* zcd; uint64_t *off, *roff; uint32_t *L, *order; int32_t* xyz; char* seq; uint8_t* isb; int16_t* cell; int* nbad; size_t n, R; };
static DevStore upload_store(const uint8_t* zcd, size_t zb, const uint64_t* off, const uint32_t* L, size_t n) {
    DevStore s; s.n = n; std::vector<uint64_t> roff(n + 1, 0); for (size_t i = 0; i < n; ++i) roff[i + 1] = roff[i] + L[i]; s.R = roff[n];
    std::vector<uint32_t> order(n); std::iota(order.begin(), order.end(), 0); std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return L[a] > L[b]; });
    CKZ(cudaMalloc(&s.zcd, std::max<size_t>(zb, 1))); CKZ(cudaMemcpy(s.zcd, zcd, zb, cudaMemcpyHostToDevice));
    CKZ(cudaMalloc(&s.off, (n + 1) * 8)); CKZ(cudaMemcpy(s.off, off, (n + 1) * 8, cudaMemcpyHostToDevice));
    CKZ(cudaMalloc(&s.roff, (n + 1) * 8)); CKZ(cudaMemcpy(s.roff, roff.data(), (n + 1) * 8, cudaMemcpyHostToDevice));
    CKZ(cudaMalloc(&s.L, n * 4)); CKZ(cudaMemcpy(s.L, L, n * 4, cudaMemcpyHostToDevice));
    CKZ(cudaMalloc(&s.order, n * 4)); CKZ(cudaMemcpy(s.order, order.data(), n * 4, cudaMemcpyHostToDevice));
    CKZ(cudaMalloc(&s.xyz, 3 * s.R * 4 + 4)); CKZ(cudaMalloc(&s.seq, s.R + 1)); CKZ(cudaMalloc(&s.isb, s.R + 1)); CKZ(cudaMalloc(&s.cell, 2 * s.R + 2)); CKZ(cudaMalloc(&s.nbad, 4));
    return s;
}
static void free_store(DevStore& s) { for (void* p : {(void*)s.zcd, (void*)s.off, (void*)s.roff, (void*)s.L, (void*)s.order, (void*)s.xyz, (void*)s.seq, (void*)s.isb, (void*)s.cell, (void*)s.nbad}) cudaFree(p); }
static int run_decode(const DevModel& m, DevStore& s, bool aa) {
    CKZ(cudaMemset(s.nbad, 0, 4)); const int TB = 64; size_t nb = (s.n + TB - 1) / TB;
    if (s.n) k_decode<<<(unsigned)nb, TB>>>(m.v, s.zcd, s.off, s.L, s.roff, s.order, s.n, s.xyz, aa ? s.seq : nullptr, s.isb, s.cell, aa, s.nbad);
    CKZ(cudaGetLastError()); CKZ(cudaDeviceSynchronize()); int bad; CKZ(cudaMemcpy(&bad, s.nbad, 4, cudaMemcpyDeviceToHost)); return bad;
}

bool zc_gpu_decode(const ModelView& md, const uint8_t* zcd, size_t zb, const uint64_t* off, const uint32_t* L, size_t n, bool aa, int32_t* xyz_out, char* seq_out, double* sec_kernel, int reps) {
    DevModel m = upload_model(md); DevStore s = upload_store(zcd, zb, off, L, n);
    run_decode(m, s, aa);   // warm-up
    double best = 1e30; int bad = 0;
    for (int r = 0; r < std::max(reps, 3); ++r) { double t = nowg(); bad = run_decode(m, s, aa); best = std::min(best, nowg() - t); }
    *sec_kernel = best;
    CKZ(cudaMemcpy(xyz_out, s.xyz, 3 * s.R * 4, cudaMemcpyDeviceToHost)); if (aa) CKZ(cudaMemcpy(seq_out, s.seq, s.R, cudaMemcpyDeviceToHost));
    free_store(s); free_model(m);
    if (bad) fprintf(stderr, "zcodec_gpu: %d entries failed\n", bad);
    return bad == 0;
}

// ---------------------------------------------------------------- decode + featurize (zerop_compact GPU featurizer)
void zc_gpu_init(const float* P48, const float* Pq, const float* Pl, const float* Pf);
void zc_gpu_featurize_pool(int n, const int64_t* off, const float* ca, const int* seg, const double* null20, float* feat, float* vec);
// null moments / projections as zerop_compact.cpp (ZC_NULL_TABLE, tier0_proj.f32)
static std::vector<double> g_null; static int g_lmax = -1;
static void null20_of(int L, double* o) {
    if (L <= g_lmax) { for (int c = 0; c < 10; ++c) { o[c] = g_null[((size_t)L * 10 + c) * 2]; o[10 + c] = g_null[((size_t)L * 10 + c) * 2 + 1]; } return; }
    // beyond the table: zerop_compact's null_moments_calc (not needed for L <= table size)
    fprintf(stderr, "zcodec_gpu: L=%d beyond null table (%d)\n", L, g_lmax); exit(1);
}
bool zc_gpu_decode_feat(const ModelView& md, const uint8_t* zcd, size_t zb, const uint64_t* off, const uint32_t* L, size_t n, int reps, double* sec_total, double* sec_decode) {
    const char* np = getenv("ZC_NULL_TABLE"); const char* pp = getenv("ZC_PROJ"); if (!np || !pp) { fprintf(stderr, "set ZC_NULL_TABLE and ZC_PROJ\n"); return false; }
    { std::ifstream f(np, std::ios::binary); int32_t lm; f.read((char*)&lm, 4); g_null.resize((size_t)(lm + 1) * 20); f.read((char*)g_null.data(), g_null.size() * 8); g_lmax = lm; }
    std::vector<float> P48, Pq, Pl, Pf;
    { std::ifstream f(pp, std::ios::binary); auto rd = [&](std::vector<float>& v) { int32_t s[2]; f.read((char*)s, 8); v.resize((size_t)s[0] * s[1]); f.read((char*)v.data(), v.size() * 4); };
      rd(P48); rd(Pq); rd(Pl); rd(Pf); }
    zc_gpu_init(P48.data(), Pq.data(), Pl.data(), Pf.data());
    DevModel m = upload_model(md); DevStore s = upload_store(zcd, zb, off, L, n);
    std::vector<int64_t> roff(n + 1, 0); for (size_t i = 0; i < n; ++i) roff[i + 1] = roff[i] + L[i];
    std::vector<float> ca(3 * s.R); std::vector<uint8_t> isb(s.R); std::vector<int> seg(s.R); std::vector<double> nul(20 * n);
    for (size_t i = 0; i < n; ++i) null20_of((int)L[i], &nul[20 * i]);
    std::vector<float> feat(s.R * 55), vec(n * 512); float* d_ca; CKZ(cudaMalloc(&d_ca, 3 * s.R * 4 + 4));
    double bt = 1e30, bd = 1e30;
    for (int r = 0; r < std::max(reps, 2); ++r) {
        double t0 = nowg();
        if (run_decode(m, s, false)) return false;
        k_to_float<<<(unsigned)((3 * s.R + 255) / 256), 256>>>(s.xyz, 3 * s.R, d_ca); CKZ(cudaDeviceSynchronize());
        double t1 = nowg();
        CKZ(cudaMemcpy(ca.data(), d_ca, 3 * s.R * 4, cudaMemcpyDeviceToHost)); CKZ(cudaMemcpy(isb.data(), s.isb, s.R, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) { int sg = 0; for (int64_t g = roff[i]; g < roff[i + 1]; ++g) { if (isb[g]) ++sg; seg[g] = sg; } }
        zc_gpu_featurize_pool((int)n, roff.data(), ca.data(), seg.data(), nul.data(), feat.data(), vec.data());
        double t2 = nowg(); bt = std::min(bt, t2 - t0); bd = std::min(bd, t1 - t0);
    }
    *sec_total = bt; *sec_decode = bd;
    const char* vo = getenv("ZC_VEC_OUT"); if (vo) { FILE* f = fopen(vo, "wb"); fwrite(vec.data(), 4, vec.size(), f); fclose(f); }
    cudaFree(d_ca); free_store(s); free_model(m);
    return true;
}
