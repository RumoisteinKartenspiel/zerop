// zerop_compact_gpu.cu: CUDA paths for zerop_compact (featurize + pool, SQ8 Stage-1 scan).
//
// The featurizer follows the CPU port in zerop_compact.cpp operation by operation in IEEE double/float
// (built with --fmad=false and IEEE div/sqrt), so the 55D descriptors match it bit for bit except where
// CUDA's exp() rounds differently from glibc (counted by the parity test). Pooling follows pool.py with
// the same accumulation order per element; the three large projections use cuBLAS SGEMM.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "zerop_compact: CUDA error %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "zerop_compact: cuBLAS error %d (%s:%d)\n", (int)s_, __FILE__, __LINE__); exit(1); } } while (0)

namespace {
constexpr int DIM = 55, IN88 = 88, T0 = 512, NQ_IN = 3916, NL_IN = 12936, NPAIR88 = 3828, NPAIR48 = 1128;
constexpr int POOL_THREADS = 256, TILE = 32, MAX_LAG = 8, QG = 16;

__constant__ unsigned char c_LP[45], c_CP[45];
__constant__ unsigned char c_R88[NPAIR88], c_C88[NPAIR88];
__constant__ unsigned char c_R48[NPAIR48], c_C48[NPAIR48];

// numpy float32 pairwise sum of squares (sq[i] = x[i]*x[i] rounded to float, then npy pairwise_sum)
__device__ float pw_sumsq(const float* a, int n) {
    if (n < 8) { float r = 0.0f; for (int i = 0; i < n; ++i) r += a[i] * a[i]; return r; }
    if (n <= 128) {
        float r[8]; for (int j = 0; j < 8; ++j) r[j] = a[j] * a[j];
        int i = 8; for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; ++j) r[j] += a[i + j] * a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i] * a[i];
        return res;
    }
    int n2 = n / 2; n2 -= n2 % 8; return pw_sumsq(a, n2) + pw_sumsq(a + n2, n - n2);
}
__device__ void l2n(float* x, int n) { float d = fmaxf(sqrtf(pw_sumsq(x, n)), 1e-8f); for (int i = 0; i < n; ++i) x[i] /= d; }
__device__ void l2n_scale(float* x, int n, float s) { l2n(x, n); if (s != 1.0f) for (int i = 0; i < n; ++i) x[i] *= s; }
__device__ __forceinline__ float ssqrt(float x) { return (x > 0) - (x < 0) ? ((x > 0) ? sqrtf(x) : -sqrtf(-x)) : 0.0f; }

// Compensated float accumulator for sum(a*b): exact products (TwoProd via fmaf) and TwoSum, so sums keep
// ~48 bits like the CPU's double accumulators while running at FP32 rate (FP64 is 1/64 rate on most GPUs).
struct DF {
    float hi = 0.0f, lo = 0.0f;
    __device__ __forceinline__ void add(float a, float b) {
        float p = a * b, e = fmaf(a, b, -p);
        float s = hi + p, bp = s - hi, err = (hi - (s - bp)) + (p - bp);
        hi = s; lo += err + e;
    }
    __device__ __forceinline__ double get() const { return (double)hi + (double)lo; }
};

__device__ __forceinline__ void unit3(const double* a, double* o) {
    double n = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); n = fmax(n, 1e-10);
    o[0] = a[0] / n; o[1] = a[1] / n; o[2] = a[2] / n;
}
__device__ __forceinline__ double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
__device__ __forceinline__ void cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}

// ---------------------------------------------------------------- featurize (features.py via the CPU port)
struct Res { double vc[3], u1[3], u2[3], ca[3]; int inside, fin; };

__global__ void k_prep(int R, const int* ent, const int64_t* off, const int* Ls, const float* ca, const int* seg, Res* out) {
    int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= R) return;
    int e = ent[g], L = Ls[e]; int64_t b = off[e]; int i = (int)(g - b);
    Res r; double c[3], p[3], n[3];
    for (int k = 0; k < 3; ++k) c[k] = (double)ca[3 * (size_t)g + k];
    r.inside = (i >= 1 && i < L - 1) ? (seg[g - 1] == seg[g] && seg[g] == seg[g + 1]) : 0;
    r.fin = isfinite(c[0]) && isfinite(c[1]) && isfinite(c[2]);
    for (int k = 0; k < 3; ++k) { r.vc[k] = c[k]; r.ca[k] = c[k]; }
    if (r.inside) {
        double o[3]; bool ok = true;
        for (int k = 0; k < 3; ++k) { o[k] = 2.0 * c[k] - 0.5 * ((double)ca[3 * (size_t)(g - 1) + k] + (double)ca[3 * (size_t)(g + 1) + k]); ok &= isfinite(o[k]); }
        if (ok) for (int k = 0; k < 3; ++k) r.vc[k] = o[k];
    }
    int ip = max(i - 1, 0), in = min(i + 1, L - 1);
    for (int k = 0; k < 3; ++k) { p[k] = (double)ca[3 * (size_t)(b + ip) + k]; n[k] = (double)ca[3 * (size_t)(b + in) + k]; }
    double a[3], bb[3]; for (int k = 0; k < 3; ++k) { a[k] = c[k] - p[k]; bb[k] = n[k] - c[k]; }
    unit3(a, r.u1); unit3(bb, r.u2);
    out[g] = r;
}

__global__ void k_feat(int R, const int* ent, const int64_t* off, const int* Ls, const int* seg, const Res* rs, const double* null20,
                       const double* lg1p, float* feat) {
    int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= R) return;
    int e = ent[g], L = Ls[e]; int64_t b = off[e]; int i = (int)(g - b);
    float* out = feat + (size_t)g * DIM;
    for (int c = 0; c < DIM; ++c) out[c] = 0.0f;
    if (L < 3) return;
    const int K = min(4, max(L - 1, 1));
    const Res& ri = rs[g]; const int si = seg[g];
    int nj[4]; double nd[4];
    for (int pass = 0; pass < 2; ++pass) {
        const bool fb = pass == 1; int cnt = 0;
        for (int a = 0; a < K; ++a) { nd[a] = INFINITY; nj[a] = -1; }
        for (int j = 0; j < L; ++j) {
            const Res& rj = rs[b + j];
            if (!rj.inside) continue;
            if (fb) { if (j == i) continue; } else if (seg[b + j] == si && abs(j - i) <= 1) continue;
            ++cnt;
            double dx = rj.vc[0] - ri.vc[0], dy = rj.vc[1] - ri.vc[1], dz = rj.vc[2] - ri.vc[2];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (!(d < nd[K - 1])) continue;
            int a = K - 1; while (a > 0 && d < nd[a - 1]) { nd[a] = nd[a - 1]; nj[a] = nj[a - 1]; --a; }
            nd[a] = d; nj[a] = j;
        }
        if (cnt > 0) break;
    }
    { int nxt = 0;   // missing partners: numpy argsort puts inf entries in index order
      for (int a = 0; a < K; ++a) if (nj[a] < 0) {
          for (;;) { bool used = false; for (int t = 0; t < K; ++t) used |= nj[t] == nxt; if (!used) break; ++nxt; }
          nj[a] = nxt;
      } }
    bool anyfin = false; for (int a = 0; a < K; ++a) anyfin |= isfinite(nd[a]);
    if (!(ri.fin && ri.inside && anyfin)) return;
    double w[4], ws = 0;
    for (int a = 0; a < K; ++a) { w[a] = exp(-(nd[a] * nd[a]) / (2.0 * 16.0)); ws += w[a]; }
    ws = fmax(ws, 1e-30); for (int a = 0; a < K; ++a) w[a] /= ws;
    double pbar[10] = {0}, prc[45] = {0};
    double c12[3]; cross3(ri.u1, ri.u2, c12); double uc12[3]; unit3(c12, uc12);
    for (int a = 0; a < K; ++a) {
        int sj = min(max(nj[a], 1), L - 2); const Res& rj = rs[b + sj];
        double dv[3] = {rj.ca[0] - ri.ca[0], rj.ca[1] - ri.ca[1], rj.ca[2] - ri.ca[2]};
        double u5[3]; unit3(dv, u5);
        double sep = (double)(sj - i), as = fabs(sep), sg = (sep > 0) - (sep < 0);
        double c13[3]; cross3(ri.u1, rj.u1, c13);
        double r[10] = {dot3(rj.u1, rj.u2), dot3(ri.u1, rj.u2), dot3(ri.u2, rj.u1), dot3(ri.u1, rj.u1),
                        sqrt(dot3(dv, dv)), sg * fmin(as, 4.0), sg * lg1p[(int)as], as / (double)L,
                        dot3(c13, u5), dot3(uc12, u5)};
        for (int c = 0; c < 10; ++c) pbar[c] += w[a] * r[c];
        for (int t = 0; t < 45; ++t) prc[t] += w[a] * (r[c_LP[t]] * r[c_CP[t]]);
    }
    const double* mu = null20 + 20 * (size_t)e; const double* sd = mu + 10;
    const double s10 = sqrt(10.0), s45 = sqrt(45.0);
    float f[DIM];
    for (int c = 0; c < DIM; ++c) {
        double v;
        if (c < 10) v = ((pbar[c] - mu[c]) / sd[c]) / s10;
        else {
            int t = c - 10; double mur = mu[c_LP[t]], muc = mu[c_CP[t]], sdr = sd[c_LP[t]], sdc = sd[c_CP[t]], pr = pbar[c_LP[t]], pc = pbar[c_CP[t]];
            v = ((prc[t] - mur * pc - muc * pr + mur * muc) / (sdr * sdc)) / s45;
        }
        if (!isfinite(v)) v = isnan(v) ? 0.0 : (v > 0 ? 3.4028234663852886e38 : -3.4028234663852886e38);
        f[c] = (float)v;
    }
    l2n(f, DIM);
    for (int c = 0; c < DIM; ++c) out[c] = f[c];
}

// ---------------------------------------------------------------- pooling (pool.py), one block per entry
__global__ void __launch_bounds__(POOL_THREADS) k_pool(const int64_t* off, const int* Ls, const int* seg, const float* feat, const float* P48,
        float* Xb, float* X1b, float* Xcb, float* Cb, float* zq, float* zl, int* okf) {
    const int e = blockIdx.x, tid = threadIdx.x, L = Ls[e]; const int64_t b = off[e];
    float* zqe = zq + (size_t)e * NQ_IN; float* zle = zl + (size_t)e * NL_IN;
    float* X = Xb + (size_t)b * IN88; float* X1 = X1b + (size_t)b * IN88; float* Xc = Xcb + (size_t)b * 48; float* C = Cb + (size_t)e * 5 * 2304;
    __shared__ float s_mean[IN88], s_mu[48];
    __shared__ float s_tile[(TILE + MAX_LAG) * IN88];
    __shared__ int s_seg[TILE + MAX_LAG];
    __shared__ int s_bad;
    if (tid == 0) s_bad = 0;
    __syncthreads();
    for (int t = tid; t < L * DIM; t += POOL_THREADS) if (!isfinite(feat[(size_t)b * DIM + t])) s_bad = 1;
    __syncthreads();
    const bool ok = L >= 5 && !s_bad;
    if (tid == 0) okf[e] = ok;
    if (!ok) { for (int t = tid; t < NQ_IN; t += POOL_THREADS) zqe[t] = 0.0f; for (int t = tid; t < NL_IN; t += POOL_THREADS) zle[t] = 0.0f; return; }
    // X = l2n(pad(feat, 88))
    for (int i = tid; i < L; i += POOL_THREADS) {
        float x[IN88]; for (int c = 0; c < IN88; ++c) x[c] = c < DIM ? feat[(size_t)(b + i) * DIM + c] : 0.0f;
        l2n(x, IN88); for (int c = 0; c < IN88; ++c) X[(size_t)i * IN88 + c] = x[c];
    }
    __syncthreads();
    if (tid < IN88) { double s = 0; for (int i = 0; i < L; ++i) s += X[(size_t)i * IN88 + tid]; s_mean[tid] = (float)(s / L); }
    __syncthreads();
    for (int i = tid; i < L; i += POOL_THREADS) {
        float x[IN88]; for (int c = 0; c < IN88; ++c) x[c] = X[(size_t)i * IN88 + c] - s_mean[c];
        l2n(x, IN88); for (int c = 0; c < IN88; ++c) X1[(size_t)i * IN88 + c] = x[c];
    }
    if (tid == 0) { float m[IN88]; for (int c = 0; c < IN88; ++c) m[c] = s_mean[c]; l2n(m, IN88); for (int c = 0; c < IN88; ++c) zqe[c] = 0.65f * m[c]; }
    __syncthreads();
    // 88x88 Gram of X1 (upper triangle), double accumulation in residue order
    {
        constexpr int PP = (NPAIR88 + POOL_THREADS - 1) / POOL_THREADS; DF acc[PP]; int rr[PP], cc[PP];
#pragma unroll
        for (int k = 0; k < PP; ++k) { int p = min(tid + k * POOL_THREADS, NPAIR88 - 1); rr[k] = c_R88[p]; cc[k] = c_C88[p]; }
        for (int i0 = 0; i0 < L; i0 += TILE) {
            const int nt = min(TILE, L - i0);
            for (int t = tid; t < nt * IN88; t += POOL_THREADS) s_tile[t] = X1[(size_t)i0 * IN88 + t];
            __syncthreads();
            for (int ii = 0; ii < nt; ++ii) {
                const float* row = s_tile + ii * IN88;
#pragma unroll
                for (int k = 0; k < PP; ++k) acc[k].add(row[rr[k]], row[cc[k]]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < PP; ++k) { int p = tid + k * POOL_THREADS; if (p < NPAIR88) zqe[IN88 + p] = ssqrt((float)(acc[k].get() / L)); }
    }
    // Xc = l2n(X @ P48) (double accumulation, zero inputs skipped as in the CPU port)
    for (int i = tid; i < L; i += POOL_THREADS) {
        DF acc[48];
        for (int r = 0; r < IN88; ++r) { float xr = X[(size_t)i * IN88 + r]; if (xr == 0.0f) continue; const float* pr = P48 + r * 48;
#pragma unroll
            for (int c = 0; c < 48; ++c) acc[c].add(xr, pr[c]); }
        float y[48];
#pragma unroll
        for (int c = 0; c < 48; ++c) y[c] = (float)acc[c].get();
        l2n(y, 48);
        for (int c = 0; c < 48; ++c) Xc[(size_t)i * 48 + c] = y[c];
    }
    __syncthreads();
    if (tid == 0) l2n(zqe + IN88, NPAIR88);
    if (tid < 48) { double s = 0; for (int i = 0; i < L; ++i) s += Xc[(size_t)i * 48 + tid]; s_mu[tid] = (float)(s / L); }
    __syncthreads();
    for (int t = tid; t < L * 48; t += POOL_THREADS) Xc[t] -= s_mu[t % 48];
    if (tid == 0) { float m[48]; for (int c = 0; c < 48; ++c) m[c] = s_mu[c]; l2n(m, 48); for (int c = 0; c < 48; ++c) zle[c] = 0.65f * m[c]; }
    __syncthreads();
    // lagged covariances C_lg = (Xc[:-lg] * valid).T @ Xc[lg:] / max(sum valid, 1)   (lg = 0: / L)
    const int lags[5] = {0, 1, 2, 4, 8};
    for (int li = 0; li < 5; ++li) {
        const int lg = lags[li];
        constexpr int PP = (2304 + POOL_THREADS - 1) / POOL_THREADS; DF acc[PP]; int rr[PP], cc[PP];
#pragma unroll
        for (int k = 0; k < PP; ++k) { int p = tid + k * POOL_THREADS; rr[k] = p / 48; cc[k] = p % 48; }
        int nv = 0;
        for (int i0 = 0; i0 < L; i0 += TILE) {
            const int nt = min(TILE, L - i0), nrow = min(nt + lg, L - i0);
            for (int t = tid; t < nrow * 48; t += POOL_THREADS) s_tile[t] = Xc[(size_t)i0 * 48 + t];
            for (int t = tid; t < nrow; t += POOL_THREADS) s_seg[t] = seg[b + i0 + t];
            __syncthreads();
            for (int ii = 0; ii < nt; ++ii) {
                if (i0 + ii + lg >= L) break;
                if (lg && s_seg[ii] != s_seg[ii + lg]) continue;
                ++nv;
                const float* ra = s_tile + ii * 48; const float* rb = s_tile + (ii + lg) * 48;
#pragma unroll
                for (int k = 0; k < PP; ++k) acc[k].add(ra[rr[k]], rb[cc[k]]);
            }
            __syncthreads();
        }
        const double den = lg == 0 ? (double)L : fmax((double)nv, 1.0);
#pragma unroll
        for (int k = 0; k < PP; ++k) C[li * 2304 + tid + k * POOL_THREADS] = (float)(acc[k].get() / den);
    }
    __syncthreads();
    // z layout: mu 48 | C0 upper 1128 | lags 1,2,4,8 full 2304 each | Fourier 288 | antisym lags 1,4 1128 each
    float* zC0 = zle + 48; float* zLag = zC0 + NPAIR48; float* zF = zLag + 4 * 2304; float* zA = zF + 288;
    for (int p = tid; p < NPAIR48; p += POOL_THREADS) {
        int r = c_R48[p], c = c_C48[p];
        zC0[p] = ssqrt(C[r * 48 + c]);
        zA[p] = ssqrt(C[1 * 2304 + r * 48 + c] - C[1 * 2304 + c * 48 + r]);
        zA[NPAIR48 + p] = ssqrt(C[3 * 2304 + r * 48 + c] - C[3 * 2304 + c * 48 + r]);
    }
    for (int t = tid; t < 4 * 2304; t += POOL_THREADS) zLag[t] = ssqrt(C[2304 + t]);
    float* fmt = X1;   // X1 is no longer needed: reuse it for the 6 x L Fourier table
    for (int t = tid; t < 6 * L; t += POOL_THREADS) {
        const int f = t / L, i = t % L;
        float tp = ((float)i + 0.5f) / (float)L; double ang = M_PI * (double)(f / 2 + 1) * (double)tp;
        fmt[t] = (float)((f % 2 == 0) ? cos(ang) : sin(ang));
    }
    __syncthreads();
    for (int t = tid; t < 288; t += POOL_THREADS) {
        const int f = t / 48, c = t % 48; DF acc;
        for (int i = 0; i < L; ++i) acc.add(fmt[f * L + i], Xc[(size_t)i * 48 + c]);
        zF[t] = ssqrt((float)(acc.get() / sqrt((double)L)));
    }
    __syncthreads();
    const float s_lag = 0.55f, s_anti = 0.7f * 0.55f;
    if (tid == 0) l2n(zC0, NPAIR48);
    else if (tid >= 1 && tid <= 4) l2n_scale(zLag + (tid - 1) * 2304, 2304, s_lag);
    else if (tid == 5) l2n_scale(zF, 288, s_lag);
    else if (tid == 6) l2n_scale(zA, NPAIR48, s_anti);
    else if (tid == 7) l2n_scale(zA + NPAIR48, NPAIR48, s_anti);
}

__global__ void k_rows_l2n(float* A, int n, int ld, float scale, float* dst, int ldd) {
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    float* a = A + (size_t)r * ld; l2n(a, T0);
    if (dst) for (int c = 0; c < T0; ++c) dst[(size_t)r * ldd + c] = scale * a[c];
}
__global__ void k_final(float* out, const int* ok, int n) {
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    float* a = out + (size_t)r * T0; if (ok[r]) l2n(a, T0); else for (int c = 0; c < T0; ++c) a[c] = 0.0f;
}

// ---------------------------------------------------------------- SQ8 Stage-1 scan (warp per entry)
struct Cand { float s; uint32_t q, id; };
__global__ void k_sq8(const uint8_t* codes, uint32_t n, uint64_t base, const float* qs, const float* qc, int nq, const float* thr,
                      Cand* out, uint32_t* cnt, uint32_t cap) {
    __shared__ float s_q[QG * T0];
    for (int t = threadIdx.x; t < nq * T0; t += blockDim.x) s_q[t] = qs[t];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t e = warp; e < n; e += nw) {
        uint4 v = reinterpret_cast<const uint4*>(codes + (size_t)e * T0)[lane];
        float x[16]; const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        for (int k = 0; k < 16; ++k) x[k] = (float)((w[k >> 2] >> (8 * (k & 3))) & 0xff);
        for (int q = 0; q < nq; ++q) {
            const float* sq = s_q + q * T0 + lane * 16; float s = 0.0f;
            for (int k = 0; k < 16; ++k) s += sq[k] * x[k];
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) { s += qc[q]; if (s >= thr[q]) { uint32_t k = atomicAdd(cnt, 1u); if (k < cap) out[k] = {s, (uint32_t)q, (uint32_t)(base + e)}; } }
        }
    }
}

struct Gpu {
    bool init = false; cublasHandle_t h; float *P48, *Pq, *Pl, *Pf; double* lg1p; int lg1p_n = 0;
};
Gpu G;
}  // namespace

// ---------------------------------------------------------------- host API (called from zerop_compact.cpp)
bool zc_gpu_available() { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess && n > 0; }

void zc_gpu_init(const float* P48, const float* Pq, const float* Pl, const float* Pf) {
    if (G.init) return;
    CB(cublasCreate(&G.h)); CB(cublasSetMathMode(G.h, CUBLAS_PEDANTIC_MATH));   // plain FP32, no TF32
    auto up = [](const float* h, size_t n) { float* d; CK(cudaMalloc(&d, n * 4)); CK(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice)); return d; };
    G.P48 = up(P48, 88 * 48); G.Pq = up(Pq, (size_t)NQ_IN * T0); G.Pl = up(Pl, (size_t)NL_IN * T0); G.Pf = up(Pf, 1024 * T0);
    unsigned char lp[45], cp[45]; int t = 0; for (int r = 0; r < 10; ++r) for (int c = r + 1; c < 10; ++c) { lp[t] = r; cp[t] = c; ++t; }
    CK(cudaMemcpyToSymbol(c_LP, lp, 45)); CK(cudaMemcpyToSymbol(c_CP, cp, 45));
    std::vector<unsigned char> r88, c88, r48, c48;
    for (int r = 0; r < 88; ++r) for (int c = r + 1; c < 88; ++c) { r88.push_back(r); c88.push_back(c); }
    for (int r = 0; r < 48; ++r) for (int c = r + 1; c < 48; ++c) { r48.push_back(r); c48.push_back(c); }
    CK(cudaMemcpyToSymbol(c_R88, r88.data(), NPAIR88)); CK(cudaMemcpyToSymbol(c_C88, c88.data(), NPAIR88));
    CK(cudaMemcpyToSymbol(c_R48, r48.data(), NPAIR48)); CK(cudaMemcpyToSymbol(c_C48, c48.data(), NPAIR48));
    const int LM = 65536; std::vector<double> lt(LM); for (int k = 0; k < LM; ++k) lt[k] = std::log1p((double)k);   // host libm, as the CPU path
    CK(cudaMalloc(&G.lg1p, LM * 8)); CK(cudaMemcpy(G.lg1p, lt.data(), LM * 8, cudaMemcpyHostToDevice)); G.lg1p_n = LM;
    G.init = true;
}

// n entries; off[n+1] residue offsets; ca: 3*R row-major; seg: R; null20: n*20 (mu[10], sd[10]).
// Outputs feat (R*55) and vec (n*512). Batches internally by residues.
void zc_gpu_featurize_pool(int n, const int64_t* off, const float* ca, const int* seg, const double* null20, float* feat, float* vec) {
    const bool tm = getenv("ZC_GPU_TIMING") != nullptr; double tt[6] = {0};
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    auto mark = [&](int k, double& t) { if (!tm) return; CK(cudaDeviceSynchronize()); double x = now(); tt[k] += x - t; t = x; };
    double t = now();
    const int64_t RB = 4000000; const int EB = 8192;
    int e0 = 0;
    while (e0 < n) {
        int e1 = e0 + 1; while (e1 < n && e1 - e0 < EB && off[e1 + 1] - off[e0] <= RB) ++e1;
        const int nb = e1 - e0; const int64_t r0 = off[e0], R = off[e1] - r0;
        std::vector<int64_t> lo(nb + 1); std::vector<int> Ls(nb), ent(R);
        for (int k = 0; k <= nb; ++k) lo[k] = off[e0 + k] - r0;
        for (int k = 0; k < nb; ++k) { Ls[k] = (int)(lo[k + 1] - lo[k]); for (int64_t g = lo[k]; g < lo[k + 1]; ++g) ent[g] = k; }
        int64_t *d_off; int *d_L, *d_ent, *d_seg, *d_ok; float *d_ca, *d_feat, *d_X, *d_X1, *d_Xc, *d_C, *d_zq, *d_zl, *d_A, *d_F, *d_out; double* d_null; Res* d_res;
        const size_t Rz = std::max<int64_t>(R, 1);
        CK(cudaMalloc(&d_off, (nb + 1) * 8)); CK(cudaMalloc(&d_L, nb * 4)); CK(cudaMalloc(&d_ent, Rz * 4)); CK(cudaMalloc(&d_seg, Rz * 4)); CK(cudaMalloc(&d_ok, nb * 4));
        CK(cudaMalloc(&d_ca, Rz * 12)); CK(cudaMalloc(&d_feat, Rz * DIM * 4)); CK(cudaMalloc(&d_null, (size_t)nb * 160)); CK(cudaMalloc(&d_res, Rz * sizeof(Res)));
        CK(cudaMalloc(&d_X, Rz * IN88 * 4)); CK(cudaMalloc(&d_X1, Rz * IN88 * 4)); CK(cudaMalloc(&d_Xc, Rz * 48 * 4)); CK(cudaMalloc(&d_C, (size_t)nb * 5 * 2304 * 4));
        CK(cudaMalloc(&d_zq, (size_t)nb * NQ_IN * 4)); CK(cudaMalloc(&d_zl, (size_t)nb * NL_IN * 4)); CK(cudaMalloc(&d_A, (size_t)nb * T0 * 4));
        CK(cudaMalloc(&d_F, (size_t)nb * 1024 * 4)); CK(cudaMalloc(&d_out, (size_t)nb * T0 * 4));
        CK(cudaMemcpy(d_off, lo.data(), (nb + 1) * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_L, Ls.data(), nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ent, ent.data(), R * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_seg, seg + r0, R * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ca, ca + 3 * r0, R * 12, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_null, null20 + 20 * (size_t)e0, (size_t)nb * 160, cudaMemcpyHostToDevice));
        mark(0, t);
        const int TB = 128, nblk = (int)((R + TB - 1) / TB);
        if (R) { k_prep<<<nblk, TB>>>((int)R, d_ent, d_off, d_L, d_ca, d_seg, d_res); k_feat<<<nblk, TB>>>((int)R, d_ent, d_off, d_L, d_seg, d_res, d_null, G.lg1p, d_feat); }
        CK(cudaGetLastError()); mark(1, t);
        k_pool<<<nb, POOL_THREADS>>>(d_off, d_L, d_seg, d_feat, G.P48, d_X, d_X1, d_Xc, d_C, d_zq, d_zl, d_ok); CK(cudaGetLastError()); mark(2, t);
        const float one = 1.0f, zero = 0.0f; const int rb = (nb + 127) / 128;
        // row-major C[nb x 512] = A[nb x K] @ P[K x 512]  ==  column-major C^T = P^T A^T
        CB(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_N, T0, nb, NQ_IN, &one, G.Pq, T0, d_zq, NQ_IN, &zero, d_A, T0));
        k_rows_l2n<<<rb, 128>>>(d_A, nb, T0, 0.70f, d_F + T0, 1024);
        CB(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_N, T0, nb, NL_IN, &one, G.Pl, T0, d_zl, NL_IN, &zero, d_A, T0));
        k_rows_l2n<<<rb, 128>>>(d_A, nb, T0, 1.0f, d_F, 1024);
        CB(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_N, T0, nb, 1024, &one, G.Pf, T0, d_F, 1024, &zero, d_out, T0));
        k_final<<<rb, 128>>>(d_out, d_ok, nb); CK(cudaGetLastError()); mark(3, t);
        CK(cudaMemcpy(feat + (size_t)r0 * DIM, d_feat, R * DIM * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(vec + (size_t)e0 * T0, d_out, (size_t)nb * T0 * 4, cudaMemcpyDeviceToHost));
        for (void* p : {(void*)d_off, (void*)d_L, (void*)d_ent, (void*)d_seg, (void*)d_ok, (void*)d_ca, (void*)d_feat, (void*)d_null, (void*)d_res, (void*)d_X, (void*)d_X1,
                        (void*)d_Xc, (void*)d_C, (void*)d_zq, (void*)d_zl, (void*)d_A, (void*)d_F, (void*)d_out}) CK(cudaFree(p));
        mark(4, t);
        e0 = e1;
    }
    if (tm) fprintf(stderr, "gpu timing: alloc+upload %.3fs featurize %.3fs pool %.3fs sgemm %.3fs download+free %.3fs\n", tt[0], tt[1], tt[2], tt[3], tt[4]);
}

// SQ8 scan of n codes for nq queries. qs: nq*512 scaled query weights, qc: nq offsets, margin: nq.
// Keeps, per query, every entry within margin of the running N-th best score; result unsorted in cand[q].
void zc_gpu_stage1(const uint8_t* codes, uint64_t n, int nq, const float* qs, const float* qc, const float* margin, size_t N,
                   std::vector<std::vector<std::pair<float, uint32_t>>>& cand) {
    cand.assign(nq, {});
    size_t freeb, totb; CK(cudaMemGetInfo(&freeb, &totb));
    const uint64_t CH = std::max<uint64_t>(65536, std::min<uint64_t>(4ull << 20, (freeb / 4) / T0));   // entries per chunk
    const uint32_t CAP = 1u << 23;
    uint8_t *d_codes[2], *h_stage[2]; Cand* d_out; uint32_t* d_cnt; float *d_qs, *d_qc, *d_thr;
    for (int k = 0; k < 2; ++k) { CK(cudaMalloc(&d_codes[k], CH * T0)); CK(cudaMallocHost(&h_stage[k], CH * T0)); }
    CK(cudaMalloc(&d_out, (size_t)CAP * sizeof(Cand))); CK(cudaMalloc(&d_cnt, 4)); CK(cudaMalloc(&d_qs, (size_t)nq * T0 * 4)); CK(cudaMalloc(&d_qc, nq * 4)); CK(cudaMalloc(&d_thr, nq * 4));
    CK(cudaMemcpy(d_qs, qs, (size_t)nq * T0 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_qc, qc, nq * 4, cudaMemcpyHostToDevice));
    std::vector<float> thr(nq, -INFINITY); std::vector<Cand> hc;
    cudaStream_t st[2]; CK(cudaStreamCreate(&st[0])); CK(cudaStreamCreate(&st[1]));
    const uint64_t nch = (n + CH - 1) / CH;
    auto stage = [&](uint64_t c) { uint64_t a = c * CH, m = std::min<uint64_t>(CH, n - a); int k = c & 1;
        memcpy(h_stage[k], codes + a * T0, m * T0); CK(cudaMemcpyAsync(d_codes[k], h_stage[k], m * T0, cudaMemcpyHostToDevice, st[k])); };
    if (nch) stage(0);
    for (uint64_t c = 0; c < nch; ++c) {
        const int k = c & 1; const uint64_t a = c * CH, m = std::min<uint64_t>(CH, n - a);
        CK(cudaStreamSynchronize(st[k]));
        if (c + 1 < nch) { CK(cudaStreamSynchronize(st[k ^ 1])); stage(c + 1); }
        for (int q0 = 0; q0 < nq; q0 += QG) {
            const int g = std::min(QG, nq - q0);
            // first pass over a chunk with no threshold yet would emit everything: score a prefix first
            uint64_t done = 0;
            while (done < m) {
                bool open = false; for (int q = q0; q < q0 + g; ++q) open |= !std::isfinite(thr[q]);
                const uint64_t step = open ? std::min<uint64_t>(m - done, std::max<uint64_t>(N, 4096)) : m - done;
                CK(cudaMemcpy(d_thr, thr.data() + q0, g * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(d_cnt, 0, 4));
                const int blocks = (int)std::min<uint64_t>((step + 7) / 8, 65535);
                k_sq8<<<blocks, 256, 0, st[k]>>>(d_codes[k] + done * T0, (uint32_t)step, a + done, d_qs + (size_t)q0 * T0, d_qc + q0, g, d_thr, d_out, d_cnt, CAP);
                CK(cudaGetLastError()); uint32_t got; CK(cudaMemcpyAsync(&got, d_cnt, 4, cudaMemcpyDeviceToHost, st[k])); CK(cudaStreamSynchronize(st[k]));
                if (got > CAP) { fprintf(stderr, "zerop_compact: stage1 candidate buffer overflow (%u); lower --cap/--margin\n", got); exit(1); }
                hc.resize(got); if (got) CK(cudaMemcpy(hc.data(), d_out, (size_t)got * sizeof(Cand), cudaMemcpyDeviceToHost));
                for (const Cand& x : hc) cand[q0 + x.q].push_back({x.s, x.id});
                for (int q = q0; q < q0 + g; ++q) {   // tighten: N-th best minus margin
                    auto& v = cand[q]; if (v.size() < N) continue;
                    std::nth_element(v.begin(), v.begin() + (N - 1), v.end(), [](const std::pair<float, uint32_t>& x, const std::pair<float, uint32_t>& y) { return x.first > y.first; });
                    float t = v[N - 1].first - margin[q]; thr[q] = std::max(thr[q], t);
                    v.erase(std::remove_if(v.begin(), v.end(), [&](const std::pair<float, uint32_t>& x) { return x.first < thr[q]; }), v.end());
                }
                done += step;
            }
        }
    }
    for (int k = 0; k < 2; ++k) { CK(cudaFree(d_codes[k])); CK(cudaFreeHost(h_stage[k])); CK(cudaStreamDestroy(st[k])); }
    for (void* p : {(void*)d_out, (void*)d_cnt, (void*)d_qs, (void*)d_qc, (void*)d_thr}) CK(cudaFree(p));
}
