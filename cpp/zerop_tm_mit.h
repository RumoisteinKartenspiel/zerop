// zerop_tm_mit.h -- TM-score for a fixed residue alignment (MIT License, see LICENSE).
//
// Independent implementation written for the 0p kernels from the published method descriptions:
//
//   * Superposition: B. K. P. Horn, "Closed-form solution of absolute orientation using unit
//     quaternions", J. Opt. Soc. Am. A 4:629-642 (1987). The optimal rotation is the unit
//     quaternion that is the dominant eigenvector of the symmetric 4x4 matrix N built from the
//     cross-covariance of the two centred point sets. We diagonalise N with cyclic Jacobi
//     rotations in double precision. A unit quaternion always maps to a proper rotation
//     (det R = +1), so mirror-image inputs can never be "fitted" by a reflection.
//   * Score: Y. Zhang & J. Skolnick, "Scoring function for automated assessment of protein
//     structure template quality", Proteins 57:702-710 (2004) (TM-score and its d0(L)), and
//     "TM-align: a protein structure alignment algorithm based on the TM-score", Nucleic Acids
//     Res. 33:2302-2309 (2005) (fragment-seeded rotation search with iterative distance-cutoff
//     refinement, search-time d0 and the d8 score cutoff).
//
// The pair set is fixed by the caller (the 0p Smith-Waterman path); only the rigid-body
// superposition is searched. Heuristic constants that the papers leave open (start stride 40,
// 20 refinement rounds, +/-1 A selection cutoffs, the 0.5 A widening step, d0 floors, the
// normalisation length) were chosen so that the scores match the TM-align conventions used by
// the paper's binaries; they were checked by black-box comparison of per-pair outputs, not by
// reading or translating TM-align or Foldseek source code.
//
// Usage (one TmFixedAln per thread):
//     zptm::TmFixedAln tm;
//     double s = tm.score_path(path, qx, qy, qz, tx, ty, tz, fast1);   // SoA coordinates
//     double s = tm.score_path_aos(path, q_xyz, t_xyz, fast1);         // xyzxyz... coordinates
// path is any container of std::pair<int,int> (query index, target index), increasing in both.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ZPTM_HAVE_AVX2 1
#endif

namespace zptm {

// ---------------------------------------------------------------------------------------------
// Score parameters
// ---------------------------------------------------------------------------------------------
// Parameters are evaluated in double and rounded once to float, so the CPU and CUDA builds use
// bit-identical values.
//
// Zhang & Skolnick (2004): d0(L) = 1.24 * (L - 15)^(1/3) - 1.8, floored at 0.5 A for short chains.
inline float d0_final(int L) {
    if (L <= 21) return 0.5f;
    float d = (float)(1.24 * std::cbrt((double)L - 15.0) - 1.8);
    return d < 0.5f ? 0.5f : d;
}

inline float d8_cutoff(int L) { return (float)(1.5 * std::pow((double)L, 0.3) + 3.5); }

struct SearchParams {
    float d0;        // d0 inside the TM sum
    float d_sel;     // centre of the pair-selection cutoffs (d_sel - 1 for seeds, d_sel + 1 after)
    float d8;        // pairs farther than d8 do not contribute during the search (TM-align 2005)
};

// Search-time parameters (TM-align 2005): a slightly larger d0 (+0.8 A), a selection radius clamped
// to [4.5, 8] A, and the d8 = 1.5 L^0.3 + 3.5 contribution cutoff.
inline SearchParams params_search(int L) {
    SearchParams p;
    double core = (L <= 19) ? 0.168 : 1.24 * std::cbrt((double)L - 15.0) - 1.8;
    p.d0 = (float)(core + 0.8);
    p.d_sel = std::min(8.0f, std::max(4.5f, p.d0));
    p.d8 = d8_cutoff(L);
    return p;
}

// Final-score parameters: the 2004 d0, used both in the sum and as the selection radius.
inline SearchParams params_final(int L) {
    SearchParams p;
    p.d0 = d0_final(L);
    p.d_sel = p.d0;
    p.d8 = d8_cutoff(L);
    return p;
}

// Normalisation length used by the 0p rescoring: the shorter of the two aligned spans.
inline int span_norm_len(int q_first, int q_last, int t_first, int t_last) {
    int n = std::min(q_last - q_first, t_last - t_first);
    return n < 1 ? 1 : n;
}

// ---------------------------------------------------------------------------------------------
// Horn (1987) quaternion superposition
// ---------------------------------------------------------------------------------------------
// One Jacobi plane rotation in the (p, r) plane: zeroes a[p][r] and accumulates the rotation into
// the eigenvector columns of v. Indices are template parameters so the whole 4x4 working set stays
// in registers.
template <int p, int r>
inline void jacobi_rotate(double (&a)[4][4], double (&v)[4][4], double tol) {
    const double apr = a[p][r];
    if (!(std::fabs(apr) > tol)) return;
    // Rotation angle phi with tan(2 phi) = 2 a_pr / (a_rr - a_pp), |phi| <= pi/4. With
    // D = |a_rr - a_pp| and rho = sqrt(D^2 + 4 a_pr^2):  tan(phi) = +-2 a_pr / (D + rho), and since
    // (D + rho)^2 + 4 a_pr^2 = 2 rho (rho + D), cos(phi) = (D + rho) / sqrt(2 rho (rho + D)) and
    // sin(phi) = +-2 a_pr / sqrt(2 rho (rho + D)). This keeps the dependent chain to one sqrt and
    // one reciprocal sqrt; tan(phi) (for the diagonal update) is computed off that chain.
    const double diff = a[r][r] - a[p][p];
    const double D = std::fabs(diff);
    const double two_apr = (diff >= 0.0) ? 2.0 * apr : -2.0 * apr;
    const double rho = std::sqrt(D * D + 4.0 * apr * apr);
    const double inv = 1.0 / std::sqrt(2.0 * rho * (rho + D));
    const double c = (D + rho) * inv;
    const double s = two_apr * inv;
    const double tn = two_apr / (D + rho);
    a[p][p] -= tn * apr;
    a[r][r] += tn * apr;
    a[p][r] = a[r][p] = 0.0;
    constexpr int o1 = (p != 0 && r != 0) ? 0 : (p != 1 && r != 1) ? 1 : 2;
    constexpr int o2 = (p != 3 && r != 3) ? 3 : (p != 2 && r != 2) ? 2 : 1;
    {
        const double gp = a[o1][p], gr = a[o1][r];
        a[o1][p] = a[p][o1] = c * gp - s * gr;
        a[o1][r] = a[r][o1] = s * gp + c * gr;
    }
    {
        const double gp = a[o2][p], gr = a[o2][r];
        a[o2][p] = a[p][o2] = c * gp - s * gr;
        a[o2][r] = a[r][o2] = s * gp + c * gr;
    }
    for (int k = 0; k < 4; k++) {
        const double gp = v[k][p], gr = v[k][r];
        v[k][p] = c * gp - s * gr;
        v[k][r] = s * gp + c * gr;
    }
}

// Dominant eigenvector of a symmetric 4x4 matrix by cyclic Jacobi sweeps (double precision).
// Sweeps stop once every off-diagonal entry is below 1e-12 of the largest entry (well beyond the
// float precision of the returned rotation). On ties the lowest index wins, so N == 0 yields the
// identity quaternion (1,0,0,0).
inline void dominant_eigvec4(const double Nin[4][4], double q[4]) {
    double a[4][4], v[4][4];
    double scale = 0.0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            a[i][j] = Nin[i][j];
            v[i][j] = (i == j) ? 1.0 : 0.0;
            scale = std::max(scale, std::fabs(a[i][j]));
        }
    if (!(scale > 0.0) || !std::isfinite(scale)) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    const double tol = scale * 1e-12;
    for (int sweep = 0; sweep < 32; sweep++) {
        const double off = std::max(std::max(std::max(std::fabs(a[0][1]), std::fabs(a[0][2])),
                                             std::max(std::fabs(a[0][3]), std::fabs(a[1][2]))),
                                    std::max(std::fabs(a[1][3]), std::fabs(a[2][3])));
        if (!(off > tol)) break;
        // Round-robin ordering: each step pairs two rotations on disjoint index planes, so their
        // sqrt/divide chains are independent and can overlap in the pipeline.
        jacobi_rotate<0, 1>(a, v, tol);
        jacobi_rotate<2, 3>(a, v, tol);
        jacobi_rotate<0, 2>(a, v, tol);
        jacobi_rotate<1, 3>(a, v, tol);
        jacobi_rotate<0, 3>(a, v, tol);
        jacobi_rotate<1, 2>(a, v, tol);
    }
    int best = 0;
    for (int i = 1; i < 4; i++) if (a[i][i] > a[best][best]) best = i;
    double n2 = 0.0;
    for (int i = 0; i < 4; i++) { q[i] = v[i][best]; n2 += q[i] * q[i]; }
    if (!(n2 > 0.0) || !std::isfinite(n2)) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    const double inv = 1.0 / std::sqrt(n2);
    for (int i = 0; i < 4; i++) q[i] *= inv;
}

// Rigid motion y ~= R x + t, stored in float for the scoring loops.
struct Pose {
    float R[9];
    float t[3];
};

// Rotation from the cross-covariance S (mobile x fixed, centred) and the two centroids.
inline Pose pose_from_moments(const double S[3][3], const double cm[3], const double cf[3]) {
    const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2];
    const double Syx = S[1][0], Syy = S[1][1], Syz = S[1][2];
    const double Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
    const double N[4][4] = {
        {Sxx + Syy + Szz, Syz - Szy,        Szx - Sxz,        Sxy - Syx},
        {Syz - Szy,       Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz},
        {Szx - Sxz,       Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy},
        {Sxy - Syx,       Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz}};
    double q[4];
    dominant_eigvec4(N, q);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double R[3][3] = {
        {w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z),         2.0 * (x * z + w * y)},
        {2.0 * (y * x + w * z),         w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)},
        {2.0 * (z * x - w * y),         2.0 * (z * y + w * x),         w * w - x * x - y * y + z * z}};
    Pose P;
    for (int i = 0; i < 3; i++) {
        P.t[i] = (float)(cf[i] - (R[i][0] * cm[0] + R[i][1] * cm[1] + R[i][2] * cm[2]));
        for (int j = 0; j < 3; j++) P.R[3 * i + j] = (float)R[i][j];
    }
    return P;
}

inline Pose identity_pose() {
    Pose P;
    for (int i = 0; i < 9; i++) P.R[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    P.t[0] = P.t[1] = P.t[2] = 0.0f;
    return P;
}

// Least-squares rotation of the "mobile" points onto the "fixed" points over n members, where
// member z is index (idx ? idx[z] : first + z). One pass accumulates first and second moments in
// double (inputs are pre-centred by the caller, so cancellation is negligible). If any input is
// non-finite, a second pass recomputes the moments over the finite pairs only.
inline Pose horn_fit(const float* mx, const float* my, const float* mz,
                     const float* fx, const float* fy, const float* fz,
                     const int* idx, int first, int n) {
    for (int filtered = 0; filtered < 2; filtered++) {
        double sm[3] = {0, 0, 0}, sf[3] = {0, 0, 0};
        double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        int used = 0;
        for (int zi = 0; zi < n; zi++) {
            const int k = idx ? idx[zi] : first + zi;
            const double m0 = mx[k], m1 = my[k], m2 = mz[k];
            const double f0 = fx[k], f1 = fy[k], f2 = fz[k];
            if (filtered && !std::isfinite(m0 + m1 + m2 + f0 + f1 + f2)) continue;
            sm[0] += m0; sm[1] += m1; sm[2] += m2;
            sf[0] += f0; sf[1] += f1; sf[2] += f2;
            M[0][0] += m0 * f0; M[0][1] += m0 * f1; M[0][2] += m0 * f2;
            M[1][0] += m1 * f0; M[1][1] += m1 * f1; M[1][2] += m1 * f2;
            M[2][0] += m2 * f0; M[2][1] += m2 * f1; M[2][2] += m2 * f2;
            used++;
        }
        if (used == 0) return identity_pose();
        double cm[3], cf[3], S[3][3];
        bool finite = true;
        for (int i = 0; i < 3; i++) { cm[i] = sm[i] / used; cf[i] = sf[i] / used; }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                S[i][j] = M[i][j] - used * cm[i] * cf[j];
                finite = finite && std::isfinite(S[i][j]);
            }
        if (finite) return pose_from_moments(S, cm, cf);
    }
    return identity_pose();
}

// ---------------------------------------------------------------------------------------------
// TM-score of a fixed alignment
// ---------------------------------------------------------------------------------------------
class TmFixedAln {
public:
    TmFixedAln() = default;
    explicit TmFixedAln(int cap) { reserve(cap); }

    void reserve(int cap) {
        if (cap <= cap_) return;
        cap_ = (cap + 15) & ~15;
        xyz_.assign((size_t)6 * cap_, 0.0f);
        pk_.reset(static_cast<float*>(std::aligned_alloc(32, (size_t)8 * cap_ * sizeof(float))));
        if (!pk_) { std::fprintf(stderr, "zptm: out of memory\n"); std::exit(1); }
        d2_.assign((size_t)cap_, 0.0f);
        mask_.assign((size_t)cap_ / 8 + 1, 0);
        selA_.assign((size_t)cap_, 0);
        selB_.assign((size_t)cap_, 0);
    }

    // Mobile set = target CA, fixed set = query CA; both centred (in double) on their own
    // centroids so the float scoring loops keep full precision for far-from-origin inputs.
    template <class PathT>
    double score_path(const PathT& p,
                      const float* qx, const float* qy, const float* qz,
                      const float* tx, const float* ty, const float* tz, bool fast1) {
        const int K = (int)p.size();
        if (K < 3) return 0.0;
        reserve(K);
        set_count(K);
        for (int k = 0; k < K; k++) {
            int qi = p[k].first, ti = p[k].second;
            mob(0)[k] = tx[ti]; mob(1)[k] = ty[ti]; mob(2)[k] = tz[ti];
            fix(0)[k] = qx[qi]; fix(1)[k] = qy[qi]; fix(2)[k] = qz[qi];
        }
        int L = span_norm_len(p[0].first, p[K - 1].first, p[0].second, p[K - 1].second);
        return score_loaded(L, fast1);
    }

    template <class PathT>
    double score_path_aos(const PathT& p, const float* q_xyz, const float* t_xyz, bool fast1) {
        const int K = (int)p.size();
        if (K < 3) return 0.0;
        reserve(K);
        set_count(K);
        for (int k = 0; k < K; k++) {
            const float* a = t_xyz + 3 * (size_t)p[k].second;
            const float* b = q_xyz + 3 * (size_t)p[k].first;
            mob(0)[k] = a[0]; mob(1)[k] = a[1]; mob(2)[k] = a[2];
            fix(0)[k] = b[0]; fix(1)[k] = b[1]; fix(2)[k] = b[2];
        }
        int L = span_norm_len(p[0].first, p[K - 1].first, p[0].second, p[K - 1].second);
        return score_loaded(L, fast1);
    }

    // Lower-level entry: caller fills mob(0..2)[0..K) and fix(0..2)[0..K) after set_count(K).
    void set_count(int K) { reserve(K); K_ = K; }
    float* mob(int axis) { return xyz_.data() + (size_t)axis * cap_; }
    float* fix(int axis) { return xyz_.data() + (size_t)(3 + axis) * cap_; }

    // fast1: one search with the search-time parameters. Otherwise also search with the final
    // 2004 d0 and keep the larger score. Returns sum / L (L = normalisation length).
    double score_loaded(int L, bool fast1) {
        const int K = K_;
        if (K < 3) return 0.0;
        recentre();
        const SearchParams ps = params_search(L);
        double best = best_sum(ps);
        if (!fast1) best = std::max(best, best_sum(params_final(L)));
        double tm = best / (double)L;
        return std::isfinite(tm) ? tm : 0.0;
    }

private:
    struct FreeDel { void operator()(float* p) const { std::free(p); } };
    int cap_ = 0, K_ = 0;
    std::vector<float> xyz_, d2_;                  // SoA coordinates (scoring) and squared distances
    std::unique_ptr<float[], FreeDel> pk_;         // per pair: mx my mz fx fy fz 0 0 (moments)
    std::vector<uint8_t> mask_;                    // bit k: d2[k] < (selection radius)^2, from apply()
    std::vector<int> selA_, selB_;

    void recentre() {
        for (int set = 0; set < 2; set++) {
            float* c[3] = {set ? fix(0) : mob(0), set ? fix(1) : mob(1), set ? fix(2) : mob(2)};
            double s[3] = {0, 0, 0};
            int n = 0;
            for (int k = 0; k < K_; k++) {
                double a = c[0][k], b = c[1][k], d = c[2][k];
                if (!std::isfinite(a + b + d)) continue;
                s[0] += a; s[1] += b; s[2] += d; n++;
            }
            if (!n) continue;
            for (int i = 0; i < 3; i++) {
                double m = s[i] / n;
                for (int k = 0; k < K_; k++) c[i][k] = (float)((double)c[i][k] - m);
            }
        }
        float* pk = pk_.get();
        for (int k = 0; k < K_; k++) {
            float* r = pk + 8 * (size_t)k;
            r[0] = mob(0)[k]; r[1] = mob(1)[k]; r[2] = mob(2)[k];
            r[3] = fix(0)[k]; r[4] = fix(1)[k]; r[5] = fix(2)[k];
            r[6] = 0.0f; r[7] = 0.0f;
        }
    }

    Pose fit(const int* idx, int first, int n) {
#ifdef ZPTM_HAVE_AVX2
        // Moments in double, 4 lanes: sums of (mx,my,mz,fx) and (fy,fz,0,0), and the three rows
        // m_i * (fx,fy,fz,0) of the cross-moment matrix. Two accumulator sets hide FMA latency.
        const float* pk = pk_.get();
        const __m256i to_f = _mm256_setr_epi32(3, 4, 5, 6, 0, 0, 0, 0);
        __m256d sa[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
        __m256d sb[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
        __m256d r0[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
        __m256d r1[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
        __m256d r2[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
        for (int zi = 0; zi < n; zi++) {
            const int k = idx ? idx[zi] : first + zi;
            const int u = zi & 1;
            const __m256 v = _mm256_load_ps(pk + 8 * (size_t)k);
            const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            const __m256d f = _mm256_cvtps_pd(_mm256_castps256_ps128(_mm256_permutevar8x32_ps(v, to_f)));
            sa[u] = _mm256_add_pd(sa[u], lo);
            sb[u] = _mm256_add_pd(sb[u], hi);
            r0[u] = _mm256_fmadd_pd(_mm256_permute4x64_pd(lo, 0x00), f, r0[u]);
            r1[u] = _mm256_fmadd_pd(_mm256_permute4x64_pd(lo, 0x55), f, r1[u]);
            r2[u] = _mm256_fmadd_pd(_mm256_permute4x64_pd(lo, 0xAA), f, r2[u]);
        }
        alignas(32) double A[4], B[4], M0[4], M1[4], M2[4];
        _mm256_store_pd(A, _mm256_add_pd(sa[0], sa[1]));
        _mm256_store_pd(B, _mm256_add_pd(sb[0], sb[1]));
        _mm256_store_pd(M0, _mm256_add_pd(r0[0], r0[1]));
        _mm256_store_pd(M1, _mm256_add_pd(r1[0], r1[1]));
        _mm256_store_pd(M2, _mm256_add_pd(r2[0], r2[1]));
        if (n > 0) {
            const double inv = 1.0 / n;
            const double cm[3] = {A[0] * inv, A[1] * inv, A[2] * inv};
            const double cf[3] = {A[3] * inv, B[0] * inv, B[1] * inv};
            const double* rows[3] = {M0, M1, M2};
            double S[3][3];
            bool finite = true;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    S[i][j] = rows[i][j] - n * cm[i] * cf[j];
                    finite = finite && std::isfinite(S[i][j]);
                }
            if (finite) return pose_from_moments(S, cm, cf);
        }
#endif
        return horn_fit(mob(0), mob(1), mob(2), fix(0), fix(1), fix(2), idx, first, n);
    }

    // Apply pose: store squared distances and the bitmask d2 < sel_r^2, and return the TM
    // numerator over pairs with d < d8.
    double apply(const Pose& P, float d8sq, float inv_d0sq, float sel_r) {
        const float sel2 = sel_r * sel_r;
        uint8_t* mask = mask_.data();
        const int K = K_;
        const float* ax = mob(0); const float* ay = mob(1); const float* az = mob(2);
        const float* bx = fix(0); const float* by = fix(1); const float* bz = fix(2);
        float* d2 = d2_.data();
        int k = 0;
        double total = 0.0;
#ifdef ZPTM_HAVE_AVX2
        {
            const __m256 r0 = _mm256_set1_ps(P.R[0]), r1 = _mm256_set1_ps(P.R[1]), r2 = _mm256_set1_ps(P.R[2]);
            const __m256 r3 = _mm256_set1_ps(P.R[3]), r4 = _mm256_set1_ps(P.R[4]), r5 = _mm256_set1_ps(P.R[5]);
            const __m256 r6 = _mm256_set1_ps(P.R[6]), r7 = _mm256_set1_ps(P.R[7]), r8 = _mm256_set1_ps(P.R[8]);
            const __m256 t0 = _mm256_set1_ps(P.t[0]), t1 = _mm256_set1_ps(P.t[1]), t2 = _mm256_set1_ps(P.t[2]);
            const __m256 vd8 = _mm256_set1_ps(d8sq), vinv = _mm256_set1_ps(inv_d0sq), one = _mm256_set1_ps(1.0f);
            const __m256 vsel = _mm256_set1_ps(sel2);
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m256 x = _mm256_loadu_ps(ax + k), y = _mm256_loadu_ps(ay + k), z = _mm256_loadu_ps(az + k);
                __m256 dx = _mm256_sub_ps(_mm256_fmadd_ps(r0, x, _mm256_fmadd_ps(r1, y, _mm256_fmadd_ps(r2, z, t0))),
                                          _mm256_loadu_ps(bx + k));
                __m256 dy = _mm256_sub_ps(_mm256_fmadd_ps(r3, x, _mm256_fmadd_ps(r4, y, _mm256_fmadd_ps(r5, z, t1))),
                                          _mm256_loadu_ps(by + k));
                __m256 dz = _mm256_sub_ps(_mm256_fmadd_ps(r6, x, _mm256_fmadd_ps(r7, y, _mm256_fmadd_ps(r8, z, t2))),
                                          _mm256_loadu_ps(bz + k));
                __m256 e = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
                _mm256_storeu_ps(d2 + k, e);
                mask[k >> 3] = (uint8_t)_mm256_movemask_ps(_mm256_cmp_ps(e, vsel, _CMP_LT_OQ));
                __m256 term = _mm256_div_ps(one, _mm256_fmadd_ps(e, vinv, one));
                __m256 in = _mm256_cmp_ps(e, vd8, _CMP_LT_OQ);   // false for NaN
                acc = _mm256_add_ps(acc, _mm256_and_ps(in, term));
            }
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, acc);
            for (int i = 0; i < 8; i++) total += lanes[i];
        }
#endif
        for (; k < K; k++) {
            if ((k & 7) == 0) mask[k >> 3] = 0;
            float x = ax[k], y = ay[k], z = az[k];
            float dx = P.R[0] * x + (P.R[1] * y + (P.R[2] * z + P.t[0])) - bx[k];
            float dy = P.R[3] * x + (P.R[4] * y + (P.R[5] * z + P.t[1])) - by[k];
            float dz = P.R[6] * x + (P.R[7] * y + (P.R[8] * z + P.t[2])) - bz[k];
            float e = dx * dx + (dy * dy + dz * dz);
            d2[k] = e;
            if (e < sel2) mask[k >> 3] |= (uint8_t)(1u << (k & 7));
            if (e < d8sq) total += 1.0f / (e * inv_d0sq + 1.0f);
        }
        return total;
    }

    // Indices k with d2[k] < r^2, in increasing order.
    int gather_within(float r, int* out) const {
        const int K = K_;
        const float* d2 = d2_.data();
        const float r2 = r * r;
        int n = 0;
        for (int k = 0; k < K; k++) { out[n] = k; n += (d2[k] < r2) ? 1 : 0; }
        return n;
    }

    // Same, for the radius passed to the last apply(), read from its bitmask.
    int gather_masked(int* out) const {
        const int K = K_;
        const uint8_t* mask = mask_.data();
        int n = 0;
        for (int b = 0; 8 * b < K; b++) {
            unsigned bits = mask[b];
            while (bits) {
                out[n++] = 8 * b + __builtin_ctz(bits);
                bits &= bits - 1;
            }
        }
        return n;
    }

    // Selection radius after `step` widening increments of 0.5 A.
    static float widened(float radius, int step) { return (float)((double)radius + 0.5 * step); }

    // Pairs within `radius` (must equal the sel_r of the last apply()). If fewer than 3 survive (and more than 3 pairs exist), the radius
    // grows in 0.5 A steps (at most 256) until 3 do; with fewer than 3 finite pairs it stays put.
    // The smallest sufficient step is computed from the third-smallest distance, so the widening
    // costs one extra scan instead of one scan per step.
    int pick(float radius, int* out) const {
        int n = gather_masked(out);
        const int K = K_;
        if (n >= 3 || K <= 3) return n;
        const float* d2 = d2_.data();
        float m0 = INFINITY, m1 = INFINITY, m2 = INFINITY;   // three smallest finite d2
        int finite = 0;
        for (int k = 0; k < K; k++) {
            float e = d2[k];
            if (!std::isfinite(e)) continue;
            finite++;
            if (e < m2) {
                if (e < m1) { m2 = m1; if (e < m0) { m1 = m0; m0 = e; } else m1 = e; }
                else m2 = e;
            }
        }
        if (finite < 3) return n;
        // Smallest step >= 1 with m2 < widened(radius, step)^2 (same float arithmetic as gather).
        auto ok = [&](int st) { float r = widened(radius, st); return m2 < r * r; };
        int step = (int)std::floor((std::sqrt((double)m2) - (double)radius) * 2.0) + 1;
        step = std::max(1, std::min(step, 256));
        while (step > 1 && ok(step - 1)) step--;
        while (step < 256 && !ok(step)) step++;
        return gather_within(widened(radius, step), out);
    }

    // Best TM numerator over all fragment seeds (lengths K, K/2, K/4, ... down to 4; at most six
    // lengths) and their refinement chains.
    double best_sum(const SearchParams& sp) {
        const int K = K_;
        const float d8sq = sp.d8 * sp.d8;
        const float inv_d0sq = 1.0f / (sp.d0 * sp.d0);
        const int min_len = std::min(K, 4);
        int lens[6], nlen = 0;
        for (int s = 0; s < 6; s++) {
            int f = K >> s;
            if (f <= min_len || s == 5) { lens[nlen++] = min_len; break; }
            lens[nlen++] = f;
        }
        double best = -1.0;
        int* cur = selA_.data();
        int* nxt = selB_.data();
        for (int li = 0; li < nlen; li++) {
            const int len = lens[li], last = K - len;
            for (int start = 0;; start = std::min(start + 40, last)) {
                // Seed: superpose one contiguous window, keep pairs within d_sel - 1.
                double s = apply(fit(nullptr, start, len), d8sq, inv_d0sq, sp.d_sel - 1.0f);
                best = std::max(best, s);
                int n = pick(sp.d_sel - 1.0f, cur);
                // Refine: re-fit on the kept pairs, keep pairs within d_sel + 1, until stable.
                for (int round = 0; round < 20; round++) {
                    s = apply(fit(cur, 0, n), d8sq, inv_d0sq, sp.d_sel + 1.0f);
                    best = std::max(best, s);
                    int m = pick(sp.d_sel + 1.0f, nxt);
                    bool stable = (m == n) && std::equal(nxt, nxt + m, cur);
                    std::swap(cur, nxt);
                    n = m;
                    if (stable) break;
                }
                if (start >= last) break;
            }
        }
        return best < 0.0 ? 0.0 : best;
    }
};

}  // namespace zptm
