// zgeom.h: integer-only frame construction / placement and rANS symbol decoding shared by the CPU and the CUDA
// decoder. Everything here is plain integer arithmetic (int64 multiply, shift, truncating division and an exact
// floor square root), so the host and the device produce identical coordinates bit for bit.
//
// Units: coordinates int64 in Q10 (1/1024 A); unit vectors / frame columns in Q14 (16384 = 1.0).
#pragma once
#include <cstdint>
#include <cmath>
#ifdef __CUDACC__
#define ZG_HD __host__ __device__ __forceinline__
#else
#define ZG_HD static inline
#endif

namespace zg {
static constexpr int QC = 10;          // coordinate fixed point
static constexpr int QU = 14;          // unit-vector fixed point
static constexpr int64_t ONE_U = 1 << QU;
static constexpr int SB = 16;          // rANS probability bits
static constexpr uint32_t RANS_L = 1u << 23;

ZG_HD int64_t iabs64(int64_t a) { return a < 0 ? -a : a; }
// exact floor(sqrt(n)) for 0 <= n < 2^62; the double estimate is only a starting point, the integer
// correction makes the result unique, so host and device agree regardless of sqrt rounding
ZG_HD int64_t isqrt64(int64_t n) {
    if (n <= 0) return 0;
    int64_t r = (int64_t)sqrt((double)n);
    while (r > 0 && r * r > n) --r;
    while ((r + 1) * (r + 1) <= n) ++r;
    return r;
}
// round(a / b) for b > 0, ties away from zero; C/C++/CUDA integer division truncates toward zero everywhere
ZG_HD int64_t rdiv(int64_t a, int64_t b) { return a >= 0 ? (a + b / 2) / b : -((-a + b / 2) / b); }
ZG_HD int64_t rshift(int64_t a, int s) { return a >= 0 ? (a + ((int64_t)1 << (s - 1))) >> s : -((-a + ((int64_t)1 << (s - 1))) >> s); }

// scale a vector down (by exact halving) until every component is below 2^30, so squares fit in int64
ZG_HD void shrink(int64_t v[3]) {
    while (iabs64(v[0]) >= ((int64_t)1 << 30) || iabs64(v[1]) >= ((int64_t)1 << 30) || iabs64(v[2]) >= ((int64_t)1 << 30)) {
        v[0] = v[0] / 2; v[1] = v[1] / 2; v[2] = v[2] / 2;
    }
}
// normalize to Q14; false if the vector is (numerically) zero
ZG_HD bool unitq(int64_t v[3], int64_t minnorm2, int64_t o[3]) {
    shrink(v);
    int64_t n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (n2 < minnorm2) return false;
    int64_t len = isqrt64(n2);
    for (int k = 0; k < 3; ++k) o[k] = rdiv(v[k] * ONE_U, len);
    return true;
}

// Local frame of the three previous decoded atoms (a, b, c): e1 = unit(c - b), n = unit((b - a) x e1), m = n x e1.
// F[k][j]: component k of axis j (j = 0 e1, 1 m, 2 n), Q14.
struct Frame { int64_t F[3][3]; };
ZG_HD void make_frame(const int64_t* a, const int64_t* b, const int64_t* c, Frame& fr) {
    int64_t u[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]}, e1[3];
    if (!unitq(u, 1, e1)) { e1[0] = ONE_U; e1[1] = 0; e1[2] = 0; }          // coincident atoms
    int64_t w[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    shrink(w);
    int64_t nv[3] = {w[1] * e1[2] - w[2] * e1[1], w[2] * e1[0] - w[0] * e1[2], w[0] * e1[1] - w[1] * e1[0]}, n[3];
    // collinear (|w x e1| below 2^10 in Q24, i.e. sin < 1e-5 for a 3.8 A bond) -> any perpendicular
    if (!unitq(nv, (int64_t)1 << 20, n)) {
        int64_t alt[3] = {0, 0, 0}; if (iabs64(e1[0]) < (ONE_U * 9) / 10) alt[0] = ONE_U; else alt[1] = ONE_U;
        int64_t nv2[3] = {alt[1] * e1[2] - alt[2] * e1[1], alt[2] * e1[0] - alt[0] * e1[2], alt[0] * e1[1] - alt[1] * e1[0]};
        if (!unitq(nv2, 1, n)) { n[0] = 0; n[1] = 0; n[2] = ONE_U; }
    }
    int64_t m[3] = {rshift(n[1] * e1[2] - n[2] * e1[1], QU), rshift(n[2] * e1[0] - n[0] * e1[2], QU), rshift(n[0] * e1[1] - n[1] * e1[0], QU)};
    for (int k = 0; k < 3; ++k) { fr.F[k][0] = e1[k]; fr.F[k][1] = m[k]; fr.F[k][2] = n[k]; }
}
// out = c + F * x  (x local, Q10)
ZG_HD void place(const int64_t* c, const Frame& fr, const int64_t* x, int64_t* out) {
    for (int k = 0; k < 3; ++k) out[k] = c[k] + rshift(fr.F[k][0] * x[0] + fr.F[k][1] * x[1] + fr.F[k][2] * x[2], QU);
}

// ----------------------------------------------------------------------------- rANS (ryg_rans byte-wise, 32-bit state)
// rans_dec_* follow ryg_rans (Fabian Giesen, public domain / CC0).
struct RDec { uint32_t x; const uint8_t* p; const uint8_t* e; bool bad; };
ZG_HD void rd_init(RDec& d, const uint8_t* p, const uint8_t* e) {
    d.bad = (e - p) < 4; d.x = 0; d.p = p; d.e = e;
    if (!d.bad) { d.x = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); d.p = p + 4; }
}
ZG_HD void rd_adv(RDec& d, uint32_t start, uint32_t freq) {
    d.x = freq * (d.x >> SB) + (d.x & ((1u << SB) - 1)) - start;
    while (d.x < RANS_L) { if (d.p >= d.e) { d.bad = true; d.x = RANS_L; break; } d.x = (d.x << 8) | *d.p++; }
}
// symbol from a cumulative table cum[0..n] (cum[0] = 0, cum[n] = 2^SB); binary search
ZG_HD int rd_sym(RDec& d, const uint32_t* cum, int n) {
    uint32_t s = d.x & ((1u << SB) - 1);
    int lo = 0, hi = n;   // cum[lo] <= s < cum[hi]
    while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (cum[mid] <= s) lo = mid; else hi = mid; }
    rd_adv(d, cum[lo], cum[lo + 1] - cum[lo]);
    return lo;
}
ZG_HD uint32_t rd_raw(RDec& d, int k) {   // k <= 16 uniform bits
    if (k == 0) return 0;
    uint32_t s = d.x & ((1u << SB) - 1); uint32_t v = s >> (SB - k);
    rd_adv(d, v << (SB - k), 1u << (SB - k));
    return v;
}
ZG_HD uint64_t rd_gamma_u(RDec& d) {   // Elias-gamma of v+1
    int nb = 0; while (rd_raw(d, 1) == 0) { if (++nb > 48) { d.bad = true; return 0; } }
    uint64_t n = 1;
    for (int k = nb; k > 0;) { int t = k > 16 ? 16 : k; n = (n << t) | rd_raw(d, t); k -= t; }
    return n - 1;
}
ZG_HD int64_t rd_gamma_s(RDec& d) { uint64_t a = rd_gamma_u(d); if (a == 0) return 0; return rd_raw(d, 1) ? -(int64_t)a : (int64_t)a; }
ZG_HD int bitlen(uint32_t L) { int k = 0; while ((1u << k) < L) ++k; return k; }   // ceil(log2 L)
// ----------------------------------------------------------------------------- the decoder (shared by CPU and CUDA)
// Plain view of a model's decoder tables (see zcodec.cpp / zmodel.py for the file layout).
struct ModelView {
    int nA, ncell, nr, M, n2, R0q, jstep, naactx;
    const int32_t *nphi, *off, *dir, *rad; const uint16_t* b1; const uint8_t* c2;
    const uint32_t *rcum, *pcum, *bcum, *aacum;
};
ZG_HD int ctx2v(const ModelView& m, int pc, int pc2) { int c1 = pc < 0 ? 324 : m.b1[pc]; int cl = pc2 < 0 ? 6 : m.c2[pc2]; return c1 * 7 + cl; }
ZG_HD int aa_pkv(const ModelView& m, const int16_t* cell, int j, int L) { return (j < L && j >= 3 && cell[j] >= 0) ? m.b1[cell[j]] % 18 : 18; }
ZG_HD int aa_ctxv(const ModelView& m, const int16_t* cell, int i, int L) { return aa_pkv(m, cell, i + 1, L) * 19 + aa_pkv(m, cell, i + 2, L); }
static constexpr int NAA = 21;
// Decodes one entry. xyz: L x 3 int32 (Q10, canonical frame); seq: L bytes or null; isb, cell: scratch of L elements
// (on return isb marks segment starts and cell holds the residue symbols, -1 where none). false: corrupt stream.
ZG_HD bool decode_entry_v(const ModelView& m, const uint8_t* p, size_t n, int L, int32_t* xyz, char* seq, uint8_t* isb, int16_t* cell, bool aa) {
    RDec d; rd_init(d, p, p + n); if (d.bad) return false;
    for (int i = 0; i < L; ++i) { isb[i] = 0; cell[i] = -1; }
    uint64_t nb = rd_gamma_u(d); if (nb >= (uint64_t)(L > 1 ? L : 1)) return false;
    const int bl = bitlen((uint32_t)L);
    for (uint64_t k = 0; k < nb; ++k) { uint32_t b = rd_raw(d, bl); if (b >= (uint32_t)L || b == 0) return false; isb[b] = 1; }
    int64_t A[3] = {0, 0, 0}, B[3] = {0, 0, 0}, Cc[3] = {0, 0, 0};   // atoms i-3, i-2, i-1
    if (L >= 1) { xyz[0] = xyz[1] = xyz[2] = 0; }
    if (L >= 2) { int64_t q1 = rd_gamma_s(d); B[0] = m.R0q + q1 * m.jstep; xyz[3] = (int32_t)B[0]; xyz[4] = xyz[5] = 0; }
    if (L >= 3) {
        int ia2 = (int)rd_raw(d, bitlen((uint32_t)m.nA)); if (ia2 >= m.nA) return false;
        int64_t qr = rd_gamma_s(d); int64_t rad = m.R0q + qr * m.jstep; int c0 = m.off[ia2];
        for (int k = 0; k < 3; ++k) { Cc[k] = B[k] + rshift((int64_t)m.dir[3 * c0 + k] * rad, QU); xyz[6 + k] = (int32_t)Cc[k]; }
    }
    int pc = -1, pc2 = -1;
    for (int i = 3; i < L; ++i) {
        Frame fr; make_frame(A, B, Cc, fr);
        int64_t x[3], Dn[3];
        if (isb[i]) { for (int j = 0; j < 3; ++j) x[j] = rd_gamma_s(d) * m.jstep; pc2 = pc; pc = -1; }
        else {
            int ctx = ctx2v(m, pc, pc2);
            int ia = rd_sym(d, m.rcum + (size_t)ctx * (m.nA + 1), m.nA);
            int ip = rd_sym(d, m.pcum + (size_t)ctx * (m.ncell + m.nA) + m.off[ia] + ia, m.nphi[ia]);
            int cl = m.off[ia] + ip; int ir = rd_sym(d, m.bcum, m.nr);
            for (int j = 0; j < 3; ++j) x[j] = rshift((int64_t)m.dir[3 * cl + j] * m.rad[ir], QU);
            cell[i] = (int16_t)cl; pc2 = pc; pc = cl;
        }
        place(Cc, fr, x, Dn);
        for (int k = 0; k < 3; ++k) { A[k] = B[k]; B[k] = Cc[k]; Cc[k] = Dn[k]; xyz[3 * i + k] = (int32_t)Dn[k]; }
        if (d.bad) return false;
    }
    if (aa && seq) {
        const char* AA20 = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < L; ++i) {
            int a = rd_sym(d, m.aacum + (size_t)aa_ctxv(m, cell, i, L) * (NAA + 1), NAA);
            seq[i] = a < 20 ? AA20[a] : (char)rd_raw(d, 8);
        }
    }
    return !d.bad;
}
}  // namespace zg
