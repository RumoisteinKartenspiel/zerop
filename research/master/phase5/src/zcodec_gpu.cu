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

// ---------------------------------------------------------------- phase 5 (lead): shortlist decode + descriptors
// Simulates search straight from the store: per query, K random entries are decoded on the GPU and turned into the
// 55-D descriptors of Stage 2, all on the device (store resident in GPU memory). Reports ms per query split into
// decode and descriptors; with check, compares the descriptors of query 0 bitwise with the full featurize path.
size_t zc_gpu_res_bytes();
void zc_gpu_desc_dev(int R, const int* d_ent, const int64_t* d_off, const int* d_L, const float* d_ca, const int* d_seg, const double* d_null20,
                     float* d_feat, void* d_res, cudaStream_t st);
__global__ void k_decode_sub(ModelView m, const uint8_t* zcd, const uint64_t* off, const uint32_t* L, const uint32_t* ids, const int64_t* loff, int n,
                             int32_t* xyz, uint8_t* isb, int16_t* cell, int* nbad) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    uint32_t e = ids[t]; int64_t r0 = loff[t];
    if (!decode_entry_v(m, zcd + off[e], off[e + 1] - off[e], (int)L[e], xyz + 3 * r0, nullptr, isb + r0, cell + r0, false)) atomicAdd(nbad, 1);
}
__global__ void k_entry_meta(int n, const int64_t* loff, const uint8_t* isb, const double* nulltab, int* ent, int* seg, int* Ls, double* null20) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    int64_t a = loff[k], b = loff[k + 1]; int L = (int)(b - a); Ls[k] = L; int sg = 0;
    for (int64_t g = a; g < b; ++g) { if (isb[g]) ++sg; seg[g] = sg; ent[g] = k; }
    for (int c = 0; c < 10; ++c) { null20[k * 20 + c] = nulltab[((size_t)L * 10 + c) * 2]; null20[k * 20 + 10 + c] = nulltab[((size_t)L * 10 + c) * 2 + 1]; }
}
bool zc_gpu_shortlist_bench(const ModelView& md, const uint8_t* zcd, size_t zb, const uint64_t* off, const uint32_t* L, size_t n, int nq, int K, bool check) {
    const char* np = getenv("ZC_NULL_TABLE"); const char* pp = getenv("ZC_PROJ"); if (!np || !pp) { fprintf(stderr, "set ZC_NULL_TABLE and ZC_PROJ\n"); return false; }
    { std::ifstream f(np, std::ios::binary); int32_t lm; f.read((char*)&lm, 4); g_null.resize((size_t)(lm + 1) * 20); f.read((char*)g_null.data(), g_null.size() * 8); g_lmax = lm; }
    std::vector<float> P48, Pq, Pl, Pf;
    { std::ifstream f(pp, std::ios::binary); auto rd = [&](std::vector<float>& v) { int32_t s[2]; f.read((char*)s, 8); v.resize((size_t)s[0] * s[1]); f.read((char*)v.data(), v.size() * 4); };
      rd(P48); rd(Pq); rd(Pl); rd(Pf); }
    zc_gpu_init(P48.data(), Pq.data(), Pl.data(), Pf.data());
    for (size_t i = 0; i < n; ++i) if ((int)L[i] > g_lmax) { fprintf(stderr, "L beyond null table\n"); return false; }
    // ZC_SL_GROUP=G: decode the shortlists of G queries in one launch (K*G entries; batched search), times reported per query
    int G = 1; if (const char* g = getenv("ZC_SL_GROUP")) G = std::max(1, atoi(g));
    K = (int)std::min<size_t>((size_t)K * G, n); const double perq = (double)G;
    DevModel m = upload_model(md); DevStore s = upload_store(zcd, zb, off, L, n);
    std::vector<uint32_t> Ls(L, L + n); std::sort(Ls.begin(), Ls.end(), std::greater<uint32_t>());
    int64_t Rmax = 0; for (int k = 0; k < K; ++k) Rmax += Ls[k];
    double* d_tab; CKZ(cudaMalloc(&d_tab, g_null.size() * 8)); CKZ(cudaMemcpy(d_tab, g_null.data(), g_null.size() * 8, cudaMemcpyHostToDevice));
    uint32_t* d_ids; int64_t* d_loff; int32_t* d_xyz; uint8_t* d_isb; int16_t* d_cell; float *d_ca, *d_feat; int *d_ent, *d_seg, *d_L; double* d_n20; void* d_res;
    CKZ(cudaMalloc(&d_ids, K * 4)); CKZ(cudaMalloc(&d_loff, (K + 1) * 8)); CKZ(cudaMalloc(&d_xyz, 3 * Rmax * 4 + 4)); CKZ(cudaMalloc(&d_isb, Rmax + 1));
    CKZ(cudaMalloc(&d_cell, 2 * Rmax + 2)); CKZ(cudaMalloc(&d_ca, 3 * Rmax * 4 + 4)); CKZ(cudaMalloc(&d_feat, Rmax * 55 * 4 + 4)); CKZ(cudaMalloc(&d_ent, Rmax * 4 + 4));
    CKZ(cudaMalloc(&d_seg, Rmax * 4 + 4)); CKZ(cudaMalloc(&d_L, K * 4)); CKZ(cudaMalloc(&d_n20, (size_t)K * 160)); CKZ(cudaMalloc(&d_res, Rmax * zc_gpu_res_bytes() + 8));
    cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    std::vector<uint32_t> perm(n); std::iota(perm.begin(), perm.end(), 0); uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto nxt = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    double sd = 0, sf = 0, sres = 0; int bad_total = 0; std::vector<uint32_t> ids0; std::vector<int64_t> loff0; std::vector<float> feat0;
    for (int q = -1; q < nq; ++q) {   // q = -1: warm-up, not timed
        for (int k = 0; k < K; ++k) { size_t j = k + nxt() % (n - k); std::swap(perm[k], perm[j]); }
        std::vector<uint32_t> ids(perm.begin(), perm.begin() + K); std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return L[a] > L[b]; });
        std::vector<int64_t> loff(K + 1, 0); for (int k = 0; k < K; ++k) loff[k + 1] = loff[k] + L[ids[k]]; const int64_t R = loff[K];
        cudaEventRecord(e0);
        CKZ(cudaMemcpy(d_ids, ids.data(), K * 4, cudaMemcpyHostToDevice)); CKZ(cudaMemcpy(d_loff, loff.data(), (K + 1) * 8, cudaMemcpyHostToDevice));
        CKZ(cudaMemset(s.nbad, 0, 4));
        k_decode_sub<<<(K + 63) / 64, 64>>>(m.v, s.zcd, s.off, s.L, d_ids, d_loff, K, d_xyz, d_isb, d_cell, s.nbad);
        k_to_float<<<(unsigned)((3 * R + 255) / 256), 256>>>(d_xyz, 3 * R, d_ca);
        cudaEventRecord(e1);
        k_entry_meta<<<(K + 127) / 128, 128>>>(K, d_loff, d_isb, d_tab, d_ent, d_seg, d_L, d_n20);
        zc_gpu_desc_dev((int)R, d_ent, d_loff, d_L, d_ca, d_seg, d_n20, d_feat, d_res, 0);
        cudaEventRecord(e2); CKZ(cudaEventSynchronize(e2)); CKZ(cudaGetLastError());
        int bad; CKZ(cudaMemcpy(&bad, s.nbad, 4, cudaMemcpyDeviceToHost)); bad_total += bad;
        float a, b; cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&b, e1, e2);
        if (q >= 0) { sd += a; sf += b; sres += R; }
        if (q == 0 && check) { ids0 = ids; loff0 = loff; feat0.resize(R * 55); CKZ(cudaMemcpy(feat0.data(), d_feat, R * 55 * 4, cudaMemcpyDeviceToHost)); }
    }
    long long mism = -1;
    if (check) {   // full path: decode all, host round trip, zc_gpu_featurize_pool (as zc_gpu_decode_feat)
        run_decode(m, s, false); float* d_cf; CKZ(cudaMalloc(&d_cf, 3 * s.R * 4 + 4));
        k_to_float<<<(unsigned)((3 * s.R + 255) / 256), 256>>>(s.xyz, 3 * s.R, d_cf); CKZ(cudaDeviceSynchronize());
        std::vector<int64_t> roff(n + 1, 0); for (size_t i = 0; i < n; ++i) roff[i + 1] = roff[i] + L[i];
        std::vector<float> ca(3 * s.R); std::vector<uint8_t> isb(s.R); std::vector<int> seg(s.R); std::vector<double> nul(20 * n);
        CKZ(cudaMemcpy(ca.data(), d_cf, 3 * s.R * 4, cudaMemcpyDeviceToHost)); CKZ(cudaMemcpy(isb.data(), s.isb, s.R, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) { int sg = 0; for (int64_t g = roff[i]; g < roff[i + 1]; ++g) { if (isb[g]) ++sg; seg[g] = sg; } null20_of((int)L[i], &nul[20 * i]); }
        std::vector<float> feat(s.R * 55), vec(n * 512);
        zc_gpu_featurize_pool((int)n, roff.data(), ca.data(), seg.data(), nul.data(), feat.data(), vec.data());
        mism = 0;
        for (int k = 0; k < K; ++k) mism += memcmp(&feat0[loff0[k] * 55], &feat[roff[ids0[k]] * 55], (size_t)L[ids0[k]] * 55 * 4) != 0;
        cudaFree(d_cf);
    }
    printf("{\"mode\": \"gpu_shortlist_desc\", \"entries\": %zu, \"K\": %d, \"queries\": %d, \"res_per_query\": %.0f, \"decode_ms\": %.3f, \"desc_ms\": %.3f, "
           "\"total_ms\": %.3f, \"desc_res_per_s\": %.0f, \"total_res_per_s\": %.0f, \"bad\": %d, \"check_entries_differing\": %lld}\n",
           n, (int)(K / perq), nq, sres / nq / perq, sd / nq / perq, sf / nq / perq, (sd + sf) / nq / perq, sres / (sf / 1000), sres / ((sd + sf) / 1000), bad_total, mism);
    fprintf(stderr, "group %d: %d entries per launch\n", G, K);
    for (void* p : {(void*)d_tab, (void*)d_ids, (void*)d_loff, (void*)d_xyz, (void*)d_isb, (void*)d_cell, (void*)d_ca, (void*)d_feat, (void*)d_ent, (void*)d_seg, (void*)d_L, (void*)d_n20, d_res}) cudaFree(p);
    free_store(s); free_model(m);
    return bad_total == 0;
}
