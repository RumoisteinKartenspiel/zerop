// sphc: closed-loop sphere codec for protein C-alpha traces with a real rANS coder.
//
// Encoder: double precision decisions (acos/atan2, RDO, beam search). Decoder and the encoder's
// closed loop: integer only (int64 fixed point, exact integer sqrt, truncating division,
// rounding arithmetic right shift, table lookups, 32-bit rANS). See RESULTS.md for the format.
//
// Build: PATH=/usr/bin:/bin g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 -I../../../inc sphc.cpp
//        /usr/lib/x86_64-linux-gnu/libzstd.so.1 -o sphc
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>
#include "zstd.h"

using namespace std;
typedef int64_t i64; typedef uint64_t u64; typedef uint32_t u32; typedef int32_t i32;
typedef uint16_t u16; typedef int16_t i16; typedef uint8_t u8;

// ------------------------------------------------------------------ constants (format-defining)
static const double US = 1024.0;           // coordinate unit = 2^-10 A
static const int QF = 14;                  // frame axes in Q14
static const i64 Q1 = (i64)1 << QF;
#ifndef PBITS
#define PBITS 16
#endif
static const int PB = PBITS;               // probability precision of all model tables (<= 20)
static const u32 PT = 1u << PB;
static const double R0 = 3.8;
static const i64 CMAX = (i64)1 << 29;      // |coordinate| limit in units (~524,000 A)
static const int NB_A = 18, NB_P = 18, SPECIAL = NB_A * NB_P, MAXCTX = (SPECIAL + 1) * 65;
static const int GAMMA_MAXBITS = 24;
static const u32 RANS_L = 1u << 23;
static const u32 MAGIC = 0x43485053;       // "SPHC"
static const u32 VERSION = 1;

static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void die(const char* m) { fprintf(stderr, "error: %s\n", m); exit(1); }

// ------------------------------------------------------------------ integer geometry (decoder-critical)
static inline u64 isqrt_u64(u64 n) {            // exact floor(sqrt(n)), n < 2^63
    if (!n) return 0;
    u64 s = (u64)std::sqrt((double)n);
    while (s * s > n) --s;
    while ((s + 1) * (s + 1) <= n) ++s;
    return s;
}
static inline i64 rsr(i64 v, int s) { return (v + ((i64)1 << (s - 1))) >> s; }   // round, arithmetic shift
struct Frame { i64 e[3][3]; };                    // e[axis][xyz], axes e1, m, n in Q14

static inline bool unitq(const i64 d[3], i64 o[3]) {
    u64 n2 = (u64)(d[0] * d[0]) + (u64)(d[1] * d[1]) + (u64)(d[2] * d[2]);
    i64 l = (i64)isqrt_u64(n2);
    if (l == 0) return false;
    for (int k = 0; k < 3; k++) o[k] = (d[k] * Q1) / l;   // C++ / CUDA: truncation toward zero
    return true;
}
static inline void cross(const i64 a[3], const i64 b[3], i64 o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static void make_frame(const i64* a, const i64* b, const i64* c, Frame& F) {
    i64 d1[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]}, d0[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    i64 e1[3], u0[3], n[3], nn[3], m[3];
    if (!unitq(d1, e1)) { e1[0] = Q1; e1[1] = e1[2] = 0; }
    if (!unitq(d0, u0)) { u0[0] = 0; u0[1] = Q1; u0[2] = 0; }
    cross(u0, e1, n);                                         // Q28
    u64 n2 = (u64)(n[0] * n[0]) + (u64)(n[1] * n[1]) + (u64)(n[2] * n[2]);
    i64 ln = (i64)isqrt_u64(n2);
    if (ln < ((Q1 * Q1) >> 10)) {                             // nearly collinear: deterministic fallback
        i64 alt[3] = {0, 0, 0};
        if ((e1[0] < 0 ? -e1[0] : e1[0]) < (Q1 * 9) / 10) alt[0] = Q1; else alt[1] = Q1;
        cross(alt, e1, n);
        n2 = (u64)(n[0] * n[0]) + (u64)(n[1] * n[1]) + (u64)(n[2] * n[2]);
        ln = (i64)isqrt_u64(n2);
    }
    for (int k = 0; k < 3; k++) nn[k] = (n[k] * Q1) / ln;
    cross(nn, e1, m);
    for (int k = 0; k < 3; k++) m[k] = rsr(m[k], QF);
    for (int k = 0; k < 3; k++) { F.e[0][k] = e1[k]; F.e[1][k] = m[k]; F.e[2][k] = nn[k]; }
}
static inline void place(const Frame& F, const i64* c, const i64 l[3], i64* out) {
    for (int k = 0; k < 3; k++) out[k] = c[k] + rsr(F.e[0][k] * l[0] + F.e[1][k] * l[1] + F.e[2][k] * l[2], QF);
}
static inline bool inrange(const i64* p) {
    for (int k = 0; k < 3; k++) if (p[k] > CMAX || p[k] < -CMAX) return false;
    return true;
}

// ------------------------------------------------------------------ model
struct Model {
    // stored
    double delta = 0.3, kappa = 0.2;
    i32 R0_u = 0, dr_u = 0, dj_u = 0, nA = 0, M = 0, nr = 0, ncell = 0, nsym = 0, ntab = 0, nc2 = 6;   // nc2: phi classes of residue i-2
    int nb2() const { return nc2 + 1; }
    int nctx() const { return (SPECIAL + 1) * nb2(); }
    vector<u16> nphi;                 // nA
    vector<i16> U;                    // 3*ncell, unit directions Q14
    vector<u16> c1b; vector<u8> cls;  // per cell context bucket / 60-deg phi class
    vector<u16> tid;                  // nctx() -> table
    vector<u32> freq;                 // ntab*nsym (cells, BRK, ESC)
    vector<u32> bondf;                // nr
    vector<u32> startf;               // nA+1 (ia of atom 2, ESC)
    // derived
    vector<i32> off;                  // nA+1
    vector<u32> cum, bondcum, startcum;
    vector<float> bits, bondbits, startbits;
    vector<i32> LV;                   // (ncell*nr)*3 local vectors in units
    vector<double> LVd;               // same in A
    double dA = 0, dr = 0, dj = 0;
    int BRK() const { return ncell; }
    int ESC() const { return ncell + 1; }

    void geometry(double d) {         // encoder-side construction (floats only here, then stored)
        delta = d; dA = d / R0; dr = d; dj = d;
        nA = (int)floor(M_PI / dA) + 1;
        nphi.resize(nA);
        for (int ia = 0; ia < nA; ia++) {
            double al = min(ia * dA, M_PI);
            nphi[ia] = (u16)max(1L, lround(2 * M_PI * R0 * sin(al) / d));
        }
        R0_u = (i32)lround(R0 * US); dr_u = (i32)lround(d * US); dj_u = dr_u;
        M = (int)ceil(2.0 / d); nr = 2 * M + 1;
        off.assign(nA + 1, 0);
        for (int ia = 0; ia < nA; ia++) off[ia + 1] = off[ia] + nphi[ia];
        ncell = off[nA]; nsym = ncell + 2;
        U.resize(3 * ncell); c1b.resize(ncell); cls.resize(ncell);
        for (int ia = 0; ia < nA; ia++)
            for (int ip = 0; ip < nphi[ia]; ip++) {
                int c = off[ia] + ip; double al = min(ia * dA, M_PI), ph = ip * 2 * M_PI / nphi[ia];
                U[3 * c] = (i16)lround(Q1 * cos(al)); U[3 * c + 1] = (i16)lround(Q1 * sin(al) * cos(ph));
                U[3 * c + 2] = (i16)lround(Q1 * sin(al) * sin(ph));
                int a = min((int)(al / (M_PI / 18)), NB_A - 1);
                int p = ((int)((ph + M_PI) / (M_PI / 9))) % NB_P;
                c1b[c] = (u16)(a * NB_P + p);
                cls[c] = (u8)(((int)((ph + M_PI) / (2 * M_PI / nc2))) % nc2);
            }
    }
    static void mkcum(const u32* f, int n, u32* c) { c[0] = 0; for (int i = 0; i < n; i++) c[i + 1] = c[i] + f[i]; }
    void derive() {                   // everything here is integer and reproducible from stored fields
        off.assign(nA + 1, 0);
        for (int ia = 0; ia < nA; ia++) off[ia + 1] = off[ia] + nphi[ia];
        dA = delta / R0; dr = (double)dr_u / US; dj = (double)dj_u / US;
        cum.resize((size_t)ntab * (nsym + 1)); bits.resize((size_t)ntab * nsym);
        for (int t = 0; t < ntab; t++) {
            mkcum(&freq[(size_t)t * nsym], nsym, &cum[(size_t)t * (nsym + 1)]);
            for (int s = 0; s < nsym; s++) { u32 f = freq[(size_t)t * nsym + s]; bits[(size_t)t * nsym + s] = f ? (float)(PB - log2((double)f)) : 1e30f; }
        }
        bondcum.resize(nr + 1); mkcum(bondf.data(), nr, bondcum.data());
        bondbits.resize(nr); for (int i = 0; i < nr; i++) bondbits[i] = bondf[i] ? (float)(PB - log2((double)bondf[i])) : 1e30f;
        startcum.resize(nA + 2); mkcum(startf.data(), nA + 1, startcum.data());
        startbits.resize(nA + 1); for (int i = 0; i <= nA; i++) startbits[i] = startf[i] ? (float)(PB - log2((double)startf[i])) : 1e30f;
        LV.resize((size_t)ncell * nr * 3); LVd.resize(LV.size());
        for (int c = 0; c < ncell; c++)
            for (int ir = 0; ir < nr; ir++) {
                i64 r = R0_u + (i64)(ir - M) * dr_u;
                for (int k = 0; k < 3; k++) {
                    i64 v = rsr(r * U[3 * c + k], QF);
                    LV[((size_t)c * nr + ir) * 3 + k] = (i32)v; LVd[((size_t)c * nr + ir) * 3 + k] = v / US;
                }
            }
    }
    template <class T> static void put(vector<u8>& b, const T& v) { const u8* p = (const u8*)&v; b.insert(b.end(), p, p + sizeof(T)); }
    template <class T> static void putv(vector<u8>& b, const vector<T>& v) { const u8* p = (const u8*)v.data(); b.insert(b.end(), p, p + v.size() * sizeof(T)); }
    vector<u8> serialize() const {
        vector<u8> b;
        put(b, delta); put(b, kappa);
        for (i32 v : {R0_u, dr_u, dj_u, nA, M, nr, ncell, nsym, ntab, nc2}) put(b, v);
        putv(b, nphi); putv(b, U); putv(b, c1b); putv(b, cls); putv(b, tid); putv(b, freq); putv(b, bondf); putv(b, startf);
        return b;
    }
    bool deserialize(const u8* p, size_t n) {
        size_t pos = 0;
        auto get = [&](void* d, size_t k) { if (pos + k > n) return false; memcpy(d, p + pos, k); pos += k; return true; };
        if (!get(&delta, 8) || !get(&kappa, 8)) return false;
        i32* f[] = {&R0_u, &dr_u, &dj_u, &nA, &M, &nr, &ncell, &nsym, &ntab, &nc2};
        for (auto q : f) if (!get(q, 4)) return false;
        if (nA <= 0 || nA > 4096 || nr <= 0 || nr > 1024 || ncell <= 0 || ncell > 200000 || nsym != ncell + 2 || ntab <= 0 || ntab > 65535 || nc2 < 1 || nc2 > 64) return false;
        nphi.resize(nA); U.resize(3 * ncell); c1b.resize(ncell); cls.resize(ncell); tid.resize(nctx());
        freq.resize((size_t)ntab * nsym); bondf.resize(nr); startf.resize(nA + 1);
        if (!get(nphi.data(), 2 * nA) || !get(U.data(), 6 * ncell) || !get(c1b.data(), 2 * ncell) || !get(cls.data(), ncell) ||
            !get(tid.data(), 2 * (size_t)nctx()) || !get(freq.data(), 4 * freq.size()) || !get(bondf.data(), 4 * nr) || !get(startf.data(), 4 * (nA + 1)))
            return false;
        i64 s = 0; for (int ia = 0; ia < nA; ia++) s += nphi[ia];
        if (s != ncell) return false;
        for (int c = 0; c < ncell; c++) if (c1b[c] >= SPECIAL || cls[c] >= nc2) return false;
        for (int k = 0; k < nctx(); k++) if (tid[k] >= ntab) return false;
        auto sumok = [](const u32* q, int m) { u64 t = 0; for (int i = 0; i < m; i++) t += q[i]; return t == PT; };
        for (int t = 0; t < ntab; t++) if (!sumok(&freq[(size_t)t * nsym], nsym) || freq[(size_t)t * nsym + ncell + 1] == 0) return false;
        if (!sumok(bondf.data(), nr) || !sumok(startf.data(), nA + 1) || startf[nA] == 0) return false;
        derive();
        return true;
    }
    int ctx(int pc, int ppc) const {
        int c1 = pc < 0 ? SPECIAL : c1b[pc];
        int c2 = ppc < 0 ? nc2 : cls[ppc];
        return c1 * nb2() + c2;
    }
};

// quantize probabilities (n entries) to integer frequencies summing to `total`; tiny ones -> 0
static void quantize(const double* p, int n, u32 total, u32* f, double zero_thr = 0.3) {
    const i64 FMAX = (i64)total - 1;
    double s = 0; for (int i = 0; i < n; i++) s += p[i];
    i64 tot = 0; int imax = 0;
    for (int i = 0; i < n; i++) {
        double v = p[i] / s * total;
        i64 q = v < zero_thr ? 0 : max((i64)1, (i64)llround(v));
        f[i] = (u32)min<i64>(q, FMAX); tot += f[i];
        if (f[i] > f[imax]) imax = i;
    }
    i64 diff = (i64)total - tot;
    while (diff != 0) {                      // fix the sum on the largest symbols
        int j = 0; for (int i = 0; i < n; i++) if (f[i] > f[j]) j = i;
        i64 nv = (i64)f[j] + diff;
        if (nv >= 1 && nv <= FMAX) { f[j] = (u32)nv; diff = 0; }
        else { i64 st = diff > 0 ? (FMAX - f[j]) : -(i64)(f[j] - 1); f[j] = (u32)(f[j] + st); diff -= st; if (st == 0) break; }
    }
}

// ------------------------------------------------------------------ rANS (32-bit state, byte renorm)
struct Sym { u32 start, freq; u8 sb; u8 cat; };
static void rans_encode(const vector<Sym>& syms, vector<u8>& out) {
    vector<u8> buf; buf.reserve(syms.size() + 16);
    u32 x = RANS_L;
    for (size_t k = syms.size(); k-- > 0;) {
        const Sym& s = syms[k];
        u32 xmax = ((RANS_L >> s.sb) << 8) * s.freq;
        while (x >= xmax) { buf.push_back((u8)(x & 0xff)); x >>= 8; }
        x = ((x / s.freq) << s.sb) + (x % s.freq) + s.start;
    }
    out.clear();
    for (int k = 3; k >= 0; k--) out.push_back((u8)(x >> (8 * k)));
    for (size_t k = buf.size(); k-- > 0;) out.push_back(buf[k]);
}
struct RDec {
    const u8* p; const u8* end; u32 x; bool err = false;
    void init(const u8* b, size_t n) {
        p = b; end = b + n; x = 0;
        for (int k = 0; k < 4; k++) x = (x << 8) | rd();
    }
    inline u32 rd() { if (p < end) return *p++; err = true; return 0; }
    inline u32 peek(int sb) const { return x & ((1u << sb) - 1); }
    inline void adv(u32 start, u32 freq, int sb) {
        x = freq * (x >> sb) + (x & ((1u << sb) - 1)) - start;
        while (x < RANS_L) x = (x << 8) | rd();
    }
    inline int sym(const u32* cum, int n, int sb) {         // binary search: cum[s] <= v < cum[s+1]
        u32 v = peek(sb); int lo = 0, hi = n;                 // invariant cum[lo] <= v < cum[hi]
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (cum[mid] <= v) lo = mid; else hi = mid; }
        adv(cum[lo], cum[lo + 1] - cum[lo], sb);
        return lo;
    }
    inline u32 bit() { u32 b = peek(1); adv(b, 1, 1); return b; }
    bool gamma(i64& v) {                                      // signed Elias gamma
        int nb = 0;
        while (bit() == 0) { if (++nb > GAMMA_MAXBITS || err) return false; }
        u64 n = 1; for (int k = 0; k < nb; k++) n = (n << 1) | bit();
        i64 a = (i64)n - 1;
        if (a > 0 && bit()) a = -a;
        v = a; return !err;
    }
    bool done() const { return !err && x == RANS_L && p == end; }
};
static inline void emit_bit(vector<Sym>& s, u32 b, u8 cat) { s.push_back({b, 1, 1, cat}); }
static inline double gamma_len(i64 v) { u64 a = v < 0 ? -v : v; int nb = 63 - __builtin_clzll(a + 1); return 2 * nb + 1 + (a > 0); }
static void emit_gamma(vector<Sym>& s, i64 v, u8 cat) {
    u64 a = v < 0 ? -v : v, n = a + 1; int nb = 63 - __builtin_clzll(n);
    for (int k = 0; k < nb; k++) emit_bit(s, 0, cat);
    for (int k = nb; k >= 0; k--) emit_bit(s, (n >> k) & 1, cat);
    if (a > 0) emit_bit(s, v < 0, cat);
}

// ------------------------------------------------------------------ data set
struct Set {
    vector<string> names; vector<i32> L; vector<i64> off; vector<float> ca; vector<i32> seg;
};
static Set load_set(const string& prefix) {
    Set S;
    FILE* f = fopen((prefix + ".coords.bin").c_str(), "rb"); if (!f) die("cannot open coords.bin");
    i32 N; if (fread(&N, 4, 1, f) != 1) die("read");
    S.off.push_back(0);
    for (int i = 0; i < N; i++) {
        i32 k, L; if (fread(&k, 4, 1, f) != 1) die("read");
        string nm(k, ' '); if (fread(&nm[0], 1, k, f) != (size_t)k) die("read");
        if (fread(&L, 4, 1, f) != 1) die("read");
        vector<float> xyz(3 * (size_t)L); if (fread(xyz.data(), 4, 3 * L, f) != (size_t)(3 * L)) die("read");
        fseek(f, 2 * (long)L, SEEK_CUR);
        for (int j = 0; j < L; j++) for (int d = 0; d < 3; d++) S.ca.push_back(xyz[(size_t)d * L + j]);
        S.names.push_back(nm); S.L.push_back(L); S.off.push_back(S.off.back() + L);
    }
    fclose(f);
    FILE* g = fopen((prefix + ".seg.bin").c_str(), "rb");
    S.seg.resize(S.off.back());
    if (g) { if (fread(S.seg.data(), 4, S.seg.size(), g) != S.seg.size()) die("seg"); fclose(g); }
    else fill(S.seg.begin(), S.seg.end(), 1);
    return S;
}
static vector<int> select_half(const Set& S, int half) {
    vector<int> idx; for (int i = 0; i < (int)S.L.size(); i++) if (half < 0 || i % 2 == half) idx.push_back(i);
    return idx;
}
// rigid canonical frame: p0 -> 0, p1 on +x, p2 in xy plane (y >= 0)
static void canonicalize(const float* ca, int L, vector<double>& P) {
    P.assign(3 * (size_t)L, 0.0);
    double t[3] = {ca[0], ca[1], ca[2]};
    vector<double> X(3 * (size_t)L);
    for (int i = 0; i < L; i++) for (int k = 0; k < 3; k++) X[3 * i + k] = (double)ca[3 * i + k] - t[k];
    if (L < 3) { if (L == 2) P[3] = sqrt(X[3] * X[3] + X[4] * X[4] + X[5] * X[5]); return; }
    double e1[3] = {X[3], X[4], X[5]}, n1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    if (n1 < 1e-9) { e1[0] = 1; e1[1] = e1[2] = 0; } else for (int k = 0; k < 3; k++) e1[k] /= n1;
    double d = X[6] * e1[0] + X[7] * e1[1] + X[8] * e1[2], v[3];
    for (int k = 0; k < 3; k++) v[k] = X[6 + k] - e1[k] * d;
    double nv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (nv < 1e-6) {
        double a[3] = {0, 0, 1}; if (fabs(e1[2]) >= 0.9) { a[0] = 1; a[2] = 0; }
        v[0] = e1[1] * a[2] - e1[2] * a[1]; v[1] = e1[2] * a[0] - e1[0] * a[2]; v[2] = e1[0] * a[1] - e1[1] * a[0];
        nv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    for (int k = 0; k < 3; k++) v[k] /= nv;
    double e3[3] = {e1[1] * v[2] - e1[2] * v[1], e1[2] * v[0] - e1[0] * v[2], e1[0] * v[1] - e1[1] * v[0]};
    for (int i = 0; i < L; i++) {
        const double* x = &X[3 * i];
        P[3 * i] = x[0] * e1[0] + x[1] * e1[1] + x[2] * e1[2];
        P[3 * i + 1] = x[0] * v[0] + x[1] * v[1] + x[2] * v[2];
        P[3 * i + 2] = x[0] * e3[0] + x[1] * e3[1] + x[2] * e3[2];
    }
    P[4] = P[5] = 0; P[8] = 0;   // exact by construction
}

// ------------------------------------------------------------------ encoder
enum { CAT_CELL = 0, CAT_BOND, CAT_JUMP, CAT_START, NCAT, CNT_ESC = NCAT, CNT_BRK, NACC };
struct TrainStats {
    vector<i32> ctx; vector<float> al, ph; vector<i32> cell, tab; vector<u8> ir;
    vector<i64> startia; i64 nbrk = 0, nesc = 0, nres = 0;
    void merge(const TrainStats& o) {
        ctx.insert(ctx.end(), o.ctx.begin(), o.ctx.end()); al.insert(al.end(), o.al.begin(), o.al.end());
        ph.insert(ph.end(), o.ph.begin(), o.ph.end()); cell.insert(cell.end(), o.cell.begin(), o.cell.end());
        tab.insert(tab.end(), o.tab.begin(), o.tab.end()); ir.insert(ir.end(), o.ir.begin(), o.ir.end());
        startia.insert(startia.end(), o.startia.begin(), o.startia.end());
        nbrk += o.nbrk; nesc += o.nesc; nres += o.nres;
    }
};
struct Step { i32 q[3]; u16 sym; u8 ir; u8 parent; };
struct St { i64 a[3], b[3], c[3]; int pc, ppc; double J; };
struct Cand { double J; i32 q[3]; u16 sym; u8 ir; u8 parent; };

struct Encoder {
    const Model& m; double lam; int B;
    vector<Step> steps; vector<Cand> cand; vector<Sym> syms;
    Encoder(const Model& m_, double lam_, int B_) : m(m_), lam(lam_), B(B_) {}

    static void local(const Frame& F, const i64* c, const double* p, double x[3]) {
        double d[3] = {p[0] - c[0] / US, p[1] - c[1] / US, p[2] - c[2] / US};
        for (int j = 0; j < 3; j++) x[j] = (F.e[j][0] * d[0] + F.e[j][1] * d[1] + F.e[j][2] * d[2]) / (double)Q1;
    }
    // returns false if the entry cannot be represented (coordinates out of range)
    bool encode(const double* P, const i32* seg, int L, vector<u8>& out, vector<i32>& dec, double* catbits, TrainStats* ts) {
        syms.clear();
        vector<i64> D(3 * (size_t)max(L, 1), 0);
        auto addsym = [&](u32 st, u32 f, u8 cat) { syms.push_back({st, f, (u8)PB, cat}); };
        // atom 1
        if (L >= 2) {
            emit_bit(syms, seg[1] != seg[0], CAT_START);
            i64 q1 = llround((P[3] - R0) / m.dj);
            if (llabs(q1) >= (1LL << GAMMA_MAXBITS) - 1) return false;
            emit_gamma(syms, q1, CAT_START);
            D[3] = m.R0_u + q1 * m.dj_u;
        }
        if (L >= 3) {
            bool brk = seg[2] != seg[1];
            emit_bit(syms, brk, CAT_START);
            double v[3] = {P[6] - D[3] / US, P[7], P[8]}, r = sqrt(v[0] * v[0] + v[1] * v[1]);
            int ia = (int)lround(acos(max(-1.0, min(1.0, v[0] / max(r, 1e-9)))) / m.dA);
            int ir = (int)lround((r - R0) / m.dr) + m.M;
            bool ok = !brk && ia >= 0 && ia < m.nA && ir >= 0 && ir < m.nr && m.bondf[ir] && m.startf[ia];
            if (ok) {
                const i32* lv = &m.LV[((size_t)m.off[ia] * m.nr + ir) * 3];
                double e2 = 0; for (int k = 0; k < 2; k++) { double dd = D[3 + k] / US + lv[k] / US - P[6 + k]; e2 += dd * dd; }
                if (e2 > 4 * m.delta * m.delta) ok = false;
                else {
                    addsym(m.startcum[ia], m.startf[ia], CAT_START); addsym(m.bondcum[ir], m.bondf[ir], CAT_BOND);
                    for (int k = 0; k < 3; k++) D[6 + k] = D[3 + k] + lv[k];
                    if (ts) ts->startia.push_back(ia);
                }
            }
            if (!ok) {
                addsym(m.startcum[m.nA], m.startf[m.nA], CAT_START);
                i64 gx = llround(v[0] / m.dj), gy = llround(v[1] / m.dj);
                emit_gamma(syms, gx, CAT_START); emit_gamma(syms, gy, CAT_START);
                D[6] = D[3] + gx * m.dj_u; D[7] = gy * m.dj_u; D[8] = 0;
                if (ts) ts->startia.push_back(m.nA);
            }
        }
        if (L >= 4) {
            // ---- beam search over residues 3..L-1
            steps.resize((size_t)L * B);
            vector<St> cur(1), nxt; vector<Frame> Fs(B);
            for (int k = 0; k < 3; k++) { cur[0].a[k] = D[k]; cur[0].b[k] = D[3 + k]; cur[0].c[k] = D[6 + k]; }
            cur[0].pc = cur[0].ppc = -1; cur[0].J = 0;
            for (int i = 3; i < L; i++) {
                const double* p = &P[3 * (size_t)i];
                bool brk = seg[i] != seg[i - 1];
                cand.clear();
                for (int b = 0; b < (int)cur.size(); b++) {
                    const St& s = cur[b];
                    make_frame(s.a, s.b, s.c, Fs[b]);
                    double x[3]; local(Fs[b], s.c, p, x);
                    int t = m.tid[m.ctx(s.pc, s.ppc)];
                    const float* bt = &m.bits[(size_t)t * m.nsym];
                    // jump candidate (BRK forced at breaks, ESC otherwise)
                    {
                        Cand c; c.parent = b; c.ir = 0; c.sym = brk ? m.BRK() : m.ESC();
                        double d2 = 0, gb = 0;
                        for (int k = 0; k < 3; k++) { i64 q = llround(x[k] / m.dj); q = max<i64>(-(1 << 20), min<i64>(1 << 20, q)); c.q[k] = (i32)q; double dd = q * m.dj_u / US - x[k]; d2 += dd * dd; gb += gamma_len(q); }
                        c.J = s.J + d2 + lam * (bt[c.sym] + gb);
                        if (brk || bt[c.sym] < 1e29f) cand.push_back(c);
                    }
                    if (brk) continue;
                    double r = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                    double al = acos(max(-1.0, min(1.0, x[0] / max(r, 1e-9)))), ph = atan2(x[2], x[1]);
                    int ia0 = (int)lround(al / m.dA), ir0 = (int)lround((r - R0) / m.dr);
                    int seen[27]; int ns = 0;
                    for (int da = -1; da <= 1; da++) {
                        int ia = max(0, min(m.nA - 1, ia0 + da)); int npf = m.nphi[ia];
                        long ip0 = lround(ph / (2 * M_PI) * npf);
                        for (int dp = -1; dp <= 1; dp++) {
                            int ip = (int)(((ip0 + dp) % npf + npf) % npf), cell = m.off[ia] + ip;
                            if (bt[cell] > 1e29f) continue;
                            bool dup = false; for (int z = 0; z < ns; z++) if (seen[z] == cell) dup = true;
                            if (dup) continue; seen[ns++] = cell;
                            for (int dr = -1; dr <= 1; dr++) {
                                int irr = ir0 + dr; if (irr < -m.M || irr > m.M) continue;
                                int ir = irr + m.M; if (m.bondbits[ir] > 1e29f) continue;
                                const double* lv = &m.LVd[((size_t)cell * m.nr + ir) * 3];
                                double d2 = (lv[0] - x[0]) * (lv[0] - x[0]) + (lv[1] - x[1]) * (lv[1] - x[1]) + (lv[2] - x[2]) * (lv[2] - x[2]);
                                Cand c; c.J = s.J + d2 + lam * (bt[cell] + m.bondbits[ir]); c.sym = (u16)cell; c.ir = (u8)ir; c.parent = (u8)b;
                                cand.push_back(c);
                            }
                        }
                    }
                }
                int nk = min<int>(B, cand.size());
                if ((int)cand.size() > nk) nth_element(cand.begin(), cand.begin() + nk, cand.end(), [](const Cand& a, const Cand& b) { return a.J < b.J; });
                if (B > 1) sort(cand.begin(), cand.begin() + nk, [](const Cand& a, const Cand& b) { return a.J < b.J; });
                nxt.resize(nk);
                for (int k = 0; k < nk; k++) {
                    const Cand& c = cand[k]; const St& s = cur[c.parent]; St& n = nxt[k];
                    i64 l[3];
                    if (c.sym >= m.ncell) for (int z = 0; z < 3; z++) l[z] = (i64)c.q[z] * m.dj_u;
                    else for (int z = 0; z < 3; z++) l[z] = m.LV[((size_t)c.sym * m.nr + c.ir) * 3 + z];
                    i64 np[3]; place(Fs[c.parent], s.c, l, np);
                    if (!inrange(np)) return false;
                    memcpy(n.a, s.b, 24); memcpy(n.b, s.c, 24); memcpy(n.c, np, 24);
                    n.ppc = s.pc; n.pc = c.sym >= m.ncell ? -1 : c.sym; n.J = c.J;
                    Step& st = steps[(size_t)i * B + k]; memcpy(st.q, c.q, 12); st.sym = c.sym; st.ir = c.ir; st.parent = c.parent;
                }
                swap(cur, nxt);
            }
            // traceback
            int best = 0; for (int k = 1; k < (int)cur.size(); k++) if (cur[k].J < cur[best].J) best = k;
            vector<int> path(L, 0);
            for (int i = L - 1, b = best; i >= 3; i--) { path[i] = b; b = steps[(size_t)i * B + b].parent; }
            // replay: exactly the decoder's arithmetic
            int pc = -1, ppc = -1;
            for (int i = 3; i < L; i++) {
                const Step& st = steps[(size_t)i * B + path[i]];
                int t = m.tid[m.ctx(pc, ppc)];
                const u32* cm = &m.cum[(size_t)t * (m.nsym + 1)];
                addsym(cm[st.sym], cm[st.sym + 1] - cm[st.sym], st.sym >= m.ncell ? CAT_JUMP : CAT_CELL);
                if (catbits && st.sym == m.ESC()) catbits[CNT_ESC] += 1;
                if (catbits && st.sym == m.BRK()) catbits[CNT_BRK] += 1;
                Frame F; make_frame(&D[3 * (i - 3)], &D[3 * (i - 2)], &D[3 * (i - 1)], F);
                if (ts) {   // training statistics: true direction in the decoded frame of the chosen path
                    ts->nres++;
                    if (st.sym == m.BRK()) ts->nbrk++;
                    else if (st.sym == m.ESC()) ts->nesc++;
                    else {
                        double x[3]; local(F, &D[3 * (i - 1)], &P[3 * (size_t)i], x);
                        double r = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                        ts->ctx.push_back(m.ctx(pc, ppc)); ts->tab.push_back(t);
                        ts->al.push_back((float)acos(max(-1.0, min(1.0, x[0] / max(r, 1e-9))))); ts->ph.push_back((float)atan2(x[2], x[1]));
                        ts->cell.push_back(st.sym); ts->ir.push_back(st.ir);
                    }
                }
                i64 l[3];
                if (st.sym >= m.ncell) {
                    for (int z = 0; z < 3; z++) { emit_gamma(syms, st.q[z], CAT_JUMP); l[z] = (i64)st.q[z] * m.dj_u; }
                    ppc = pc; pc = -1;
                } else {
                    addsym(m.bondcum[st.ir], m.bondf[st.ir], CAT_BOND);
                    for (int z = 0; z < 3; z++) l[z] = m.LV[((size_t)st.sym * m.nr + st.ir) * 3 + z];
                    ppc = pc; pc = st.sym;
                }
                place(F, &D[3 * (i - 1)], l, &D[3 * i]);
            }
        }
        if (catbits) for (auto& s : syms) catbits[s.cat] += s.sb - log2((double)s.freq);
        rans_encode(syms, out);
        dec.resize(3 * (size_t)L);
        for (size_t k = 0; k < dec.size(); k++) dec[k] = (i32)D[k];
        return true;
    }
};

// ------------------------------------------------------------------ decoder (GPU-portable logic)
// returns 0 ok, else error code. out: L*3 int32 units, seg: L ids (1-based), catbits optional
static int decode_entry(const Model& m, const u8* buf, size_t n, int L, i32* out, i32* seg, double* catbits) {
    RDec r; r.init(buf, n);
    vector<i64> D(3 * (size_t)max(L, 1), 0);   // GPU: three rolling atoms + output writes
    auto acc = [&](int cat, double b) { if (catbits) catbits[cat] += b; };
    int sg = 1; if (L >= 1) seg[0] = 1;
    if (L >= 2) {
        u32 b = r.bit(); acc(CAT_START, 1); sg += b; seg[1] = sg;
        i64 q1; if (!r.gamma(q1)) return 2; acc(CAT_START, gamma_len(q1));
        D[3] = m.R0_u + q1 * m.dj_u;
    }
    if (L >= 3) {
        u32 b = r.bit(); acc(CAT_START, 1); sg += b; seg[2] = sg;
        int ia = r.sym(m.startcum.data(), m.nA + 1, PB); acc(CAT_START, m.startbits[ia]);
        if (ia < m.nA) {
            int ir = r.sym(m.bondcum.data(), m.nr, PB); acc(CAT_BOND, m.bondbits[ir]);
            const i32* lv = &m.LV[((size_t)m.off[ia] * m.nr + ir) * 3];
            for (int k = 0; k < 3; k++) D[6 + k] = D[3 + k] + lv[k];
        } else {
            i64 gx, gy; if (!r.gamma(gx) || !r.gamma(gy)) return 2; acc(CAT_START, gamma_len(gx) + gamma_len(gy));
            D[6] = D[3] + gx * m.dj_u; D[7] = gy * m.dj_u; D[8] = 0;
        }
    }
    int pc = -1, ppc = -1;
    for (int i = 3; i < L; i++) {
        int t = m.tid[m.ctx(pc, ppc)];
        int s = r.sym(&m.cum[(size_t)t * (m.nsym + 1)], m.nsym, PB);
        if (catbits) acc(s >= m.ncell ? CAT_JUMP : CAT_CELL, m.bits[(size_t)t * m.nsym + s]);
        Frame F; make_frame(&D[3 * (i - 3)], &D[3 * (i - 2)], &D[3 * (i - 1)], F);
        i64 l[3];
        if (s >= m.ncell) {
            for (int z = 0; z < 3; z++) { i64 q; if (!r.gamma(q) || q > (1 << 20) || q < -(1 << 20)) return 2; acc(CAT_JUMP, gamma_len(q)); l[z] = q * m.dj_u; }
            if (s == m.BRK()) sg++;
            ppc = pc; pc = -1;
        } else {
            int ir = r.sym(m.bondcum.data(), m.nr, PB); acc(CAT_BOND, m.bondbits[ir]);
            for (int z = 0; z < 3; z++) l[z] = m.LV[((size_t)s * m.nr + ir) * 3 + z];
            ppc = pc; pc = s;
        }
        place(F, &D[3 * (i - 1)], l, &D[3 * i]);
        if (!inrange(&D[3 * i])) return 3;
        seg[i] = sg;
        if (r.err) return 4;
    }
    for (size_t k = 0; k < 3 * (size_t)L; k++) out[k] = (i32)D[k];
    return r.done() ? 0 : 1;
}

// ------------------------------------------------------------------ container file
struct File {
    Model m; u32 N = 0; vector<u16> L, nb; vector<u64> samp; vector<u8> streams;
    size_t model_z = 0, header = 0, index = 0;
    size_t entry_off(u32 i) const { size_t o = samp[i >> 6]; for (u32 k = i & ~63u; k < i; k++) o += nb[k]; return o; }
};
static void write_file(const string& path, const Model& m, const vector<vector<u8>>& st, const vector<int>& Ls, size_t* parts) {
    vector<u8> raw = m.serialize();
    vector<u8> z(ZSTD_compressBound(raw.size()));
    size_t zn = ZSTD_compress(z.data(), z.size(), raw.data(), raw.size(), 19); if (ZSTD_isError(zn)) die("zstd");
    FILE* f = fopen(path.c_str(), "wb"); if (!f) die("cannot write output");
    u32 N = st.size(), hdr[5] = {MAGIC, VERSION, N, (u32)zn, (u32)raw.size()};
    fwrite(hdr, 4, 5, f); fwrite(z.data(), 1, zn, f);
    for (u32 i = 0; i < N; i++) {
        if (Ls[i] > 65535 || st[i].size() > 65535) die("entry too long for the uint16 index (format v1 limit)");
        u16 a[2] = {(u16)Ls[i], (u16)st[i].size()}; fwrite(a, 2, 2, f);
    }
    u64 o = 0;
    for (u32 i = 0; i < N; i++) { if (i % 64 == 0) fwrite(&o, 8, 1, f); o += st[i].size(); }
    for (u32 i = 0; i < N; i++) fwrite(st[i].data(), 1, st[i].size(), f);
    fclose(f);
    parts[0] = 20; parts[1] = zn; parts[2] = 4 * (size_t)N + 8 * (size_t)((N + 63) / 64); parts[3] = o;
}
static bool read_file(const string& path, File& F) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return false;
    fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET);
    vector<u8> b(sz); if (fread(b.data(), 1, sz, f) != sz) { fclose(f); return false; } fclose(f);
    if (sz < 20) return false;
    u32 h[5]; memcpy(h, b.data(), 20);
    if (h[0] != MAGIC || h[1] != VERSION) { fprintf(stderr, "bad magic/version\n"); return false; }
    F.N = h[2]; size_t pos = 20;
    if (pos + h[3] > sz || h[4] > (1u << 30)) return false;
    vector<u8> raw(h[4]);
    size_t rn = ZSTD_decompress(raw.data(), raw.size(), b.data() + pos, h[3]);
    if (ZSTD_isError(rn) || rn != h[4]) { fprintf(stderr, "model block corrupt\n"); return false; }
    if (!F.m.deserialize(raw.data(), rn)) { fprintf(stderr, "model tables invalid\n"); return false; }
    pos += h[3]; F.model_z = h[3]; F.header = 20;
    size_t ns = (F.N + 63) / 64;
    if (pos + 4 * (size_t)F.N + 8 * ns > sz) return false;
    F.L.resize(F.N); F.nb.resize(F.N); F.samp.resize(ns);
    for (u32 i = 0; i < F.N; i++) { memcpy(&F.L[i], &b[pos + 4 * i], 2); memcpy(&F.nb[i], &b[pos + 4 * i + 2], 2); }
    pos += 4 * (size_t)F.N; memcpy(F.samp.data(), &b[pos], 8 * ns); pos += 8 * ns;
    F.index = 4 * (size_t)F.N + 8 * ns;
    F.streams.assign(b.begin() + pos, b.end());
    u64 tot = 0; for (u32 i = 0; i < F.N; i++) { if (i % 64 == 0 && F.samp[i >> 6] != tot) { fprintf(stderr, "index inconsistent\n"); return false; } tot += F.nb[i]; }
    if (tot != F.streams.size()) { fprintf(stderr, "stream size mismatch (%llu vs %zu)\n", (unsigned long long)tot, F.streams.size()); return false; }
    return true;
}

// ------------------------------------------------------------------ training
static const int NAF = 120, NPF = 180;
static void blur(vector<float>& H) {                 // gaussian sigma 1.5 bins, radius 6; alpha nearest, phi wrap
    static double w[13]; static bool init = false;
    if (!init) { double s = 0; for (int k = -6; k <= 6; k++) { w[k + 6] = exp(-0.5 * (k / 1.5) * (k / 1.5)); s += w[k + 6]; } for (double& x : w) x /= s; init = true; }
    vector<float> T(H.size());
    for (int a = 0; a < NAF; a++) for (int p = 0; p < NPF; p++) {
        double s = 0; for (int k = -6; k <= 6; k++) s += w[k + 6] * H[a * NPF + ((p + k) % NPF + NPF) % NPF];
        T[a * NPF + p] = (float)s;
    }
    for (int a = 0; a < NAF; a++) for (int p = 0; p < NPF; p++) {
        double s = 0; for (int k = -6; k <= 6; k++) s += w[k + 6] * T[max(0, min(NAF - 1, a + k)) * NPF + p];
        H[a * NPF + p] = (float)s;
    }
}
struct Trainer {
    Model& m; double beta1 = 20, beta2 = 20, betac = 20, zthr = 0.0; int nmin = 100;
    vector<int> cellg;  vector<double> carea;   // 9 fine-grid indices per cell, cell area
    vector<vector<double>> Pdens;              // per table: cell probabilities from the density model
    vector<int> tabkind;                        // per table: >=0 c2 ctx, -1-c1 parent, -1000 global
    explicit Trainer(Model& m_) : m(m_) {}

    void cellpoints() {
        cellg.resize((size_t)m.ncell * 9); carea.resize(m.ncell);
        double fr[3] = {-1.0 / 3, 0, 1.0 / 3};
        for (int ia = 0; ia < m.nA; ia++) for (int ip = 0; ip < m.nphi[ia]; ip++) {
            int c = m.off[ia] + ip, npf = m.nphi[ia];
            double lo = max((ia - 0.5) * m.dA, 0.0), hi = min((ia + 0.5) * m.dA, M_PI);
            carea[c] = (cos(lo) - cos(hi)) * 2 * M_PI / npf;
            for (int u = 0; u < 3; u++) for (int v = 0; v < 3; v++) {
                double A = lo + (hi - lo) * (0.5 + fr[u]), Pp = ip * 2 * M_PI / npf + 2 * M_PI / npf * fr[v];
                int ga = min((int)(A / M_PI * NAF), NAF - 1);
                double pm = fmod(Pp + M_PI, 2 * M_PI); if (pm < 0) pm += 2 * M_PI;
                int gp = ((int)(pm / (2 * M_PI) * NPF)) % NPF;
                cellg[(size_t)c * 9 + u * 3 + v] = ga * NPF + gp;
            }
        }
    }
    void uniform_model() {
        m.ntab = 1; m.tid.assign(m.nctx(), 0); m.freq.assign(m.nsym, 0);
        vector<double> p(m.nsym, 1.0); p[m.BRK()] = 1; p[m.ESC()] = 1;
        quantize(p.data(), m.nsym, PT, m.freq.data());
        vector<double> pb(m.nr, 1.0); m.bondf.resize(m.nr); quantize(pb.data(), m.nr, PT, m.bondf.data());
        vector<double> ps(m.nA + 1, 1.0); m.startf.resize(m.nA + 1); quantize(ps.data(), m.nA + 1, PT, m.startf.data());
        m.derive();
    }
    // choose tables from context counts, then fit the smoothed density per table
    void fit_density(const TrainStats& s) {
        size_t n = s.ctx.size();
        const int NCTX = m.nctx(), NB_C2 = m.nb2();
        vector<i64> cnt2(NCTX, 0), cnt1(SPECIAL + 1, 0);
        for (size_t k = 0; k < n; k++) { cnt2[s.ctx[k]]++; cnt1[s.ctx[k] / NB_C2]++; }
        // table assignment
        tabkind.clear(); m.tid.assign(NCTX, 0);
        vector<int> p1tab(SPECIAL + 1, -1); int gtab = -1;
        for (int c = 0; c < NCTX; c++) {
            if (cnt2[c] >= nmin) { m.tid[c] = tabkind.size(); tabkind.push_back(c); continue; }
            int c1 = c / NB_C2;
            if (cnt1[c1] >= nmin) { if (p1tab[c1] < 0) { p1tab[c1] = tabkind.size(); tabkind.push_back(-1 - c1); } m.tid[c] = p1tab[c1]; continue; }
            if (gtab < 0) { gtab = tabkind.size(); tabkind.push_back(-1000); }
            m.tid[c] = gtab;
        }
        m.ntab = tabkind.size();
        // fine histograms
        auto fb = [&](size_t k) { int fa = min((int)(s.al[k] / M_PI * NAF), NAF - 1); int fp = ((int)((s.ph[k] + M_PI) / (2 * M_PI) * NPF)) % NPF; if (fp < 0) fp += NPF; return fa * NPF + fp; };
        const int NF = NAF * NPF;
        vector<float> H0(NF, 0); vector<vector<float>> H1(SPECIAL + 1), H2(NCTX);
        for (int c = 0; c < NCTX; c++) if (cnt2[c] >= nmin) H2[c].assign(NF, 0);
        for (int c = 0; c <= SPECIAL; c++) if (cnt1[c] > 0) H1[c].assign(NF, 0);
        for (size_t k = 0; k < n; k++) { int f = fb(k); H0[f]++; H1[s.ctx[k] / NB_C2][f]++; if (!H2[s.ctx[k]].empty()) H2[s.ctx[k]][f]++; }
        blur(H0);
        double S0 = 0; for (float v : H0) S0 += v;
        vector<double> P0(NF); double z = 0; for (int f = 0; f < NF; f++) { P0[f] = H0[f] + 1e-3 / NF * S0; z += P0[f]; } for (double& v : P0) v /= z;
        vector<double> binarea(NAF); for (int a = 0; a < NAF; a++) binarea[a] = (M_PI / NAF) * (2 * M_PI / NPF) * sin((a + 0.5) / NAF * M_PI);
        auto P1of = [&](int c1, vector<double>& P) {
            P.assign(NF, 0);
            if (H1[c1].empty()) { P = P0; return; }
            double S = 0; for (float v : H1[c1]) S += v;
            for (int f = 0; f < NF; f++) P[f] = (H1[c1][f] + beta1 * P0[f]) / (S + beta1);
        };
        for (int c = 0; c <= SPECIAL; c++) if (!H1[c].empty()) blur(H1[c]);
        Pdens.assign(m.ntab, vector<double>());
        #pragma omp parallel for schedule(dynamic)
        for (int t = 0; t < m.ntab; t++) {
            int kd = tabkind[t]; vector<double> P;
            if (kd == -1000) P = P0;
            else if (kd < 0) P1of(-1 - kd, P);
            else {
                vector<double> Pp; P1of(kd / NB_C2, Pp);
                vector<float> h = H2[kd]; blur(h);
                double S = 0; for (float v : h) S += v;
                P.resize(NF); for (int f = 0; f < NF; f++) P[f] = (h[f] + beta2 * Pp[f]) / (S + beta2);
            }
            vector<double> pc(m.ncell); double zz = 0;
            for (int c = 0; c < m.ncell; c++) {
                double d = 0; for (int k = 0; k < 9; k++) { int g = cellg[(size_t)c * 9 + k]; d += P[g] / binarea[g / NPF]; }
                pc[c] = d / 9 * carea[c]; zz += pc[c];
            }
            for (double& v : pc) v /= zz;
            Pdens[t] = pc;
        }
        set_tables(Pdens, s);
    }
    void set_tables(const vector<vector<double>>& Pc, const TrainStats& s) {
        double pbrk = max((double)s.nbrk / max<i64>(s.nres, 1), 1.0 / PT), pesc = 1.0 / 16384;
        m.freq.assign((size_t)m.ntab * m.nsym, 0);
        vector<double> p(m.nsym);
        for (int t = 0; t < m.ntab; t++) {
            for (int c = 0; c < m.ncell; c++) p[c] = Pc[t][c] * (1 - pbrk - pesc);
            p[m.BRK()] = pbrk; p[m.ESC()] = pesc;
            quantize(p.data(), m.nsym, PT, &m.freq[(size_t)t * m.nsym], zthr);
            u32& fe = m.freq[(size_t)t * m.nsym + m.ESC()]; if (fe == 0) { fe = 1; /* keep sum */ u32* f = &m.freq[(size_t)t * m.nsym]; int j = 0; for (int i = 0; i < m.nsym; i++) if (f[i] > f[j]) j = i; f[j]--; }
            u32& fb = m.freq[(size_t)t * m.nsym + m.BRK()]; if (fb == 0) { fb = 1; u32* f = &m.freq[(size_t)t * m.nsym]; int j = 0; for (int i = 0; i < m.nsym; i++) if (f[i] > f[j]) j = i; f[j]--; }
        }
        vector<double> pb(m.nr, 0.05); for (u8 v : s.ir) pb[v] += 1;
        m.bondf.assign(m.nr, 0); quantize(pb.data(), m.nr, PT, m.bondf.data(), 0.0);
        vector<double> ps(m.nA + 1, 0.5); for (i64 v : s.startia) ps[v] += 1;
        m.startf.assign(m.nA + 1, 0); quantize(ps.data(), m.nA + 1, PT, m.startf.data(), 0.0);
        m.derive();
    }
    void ecvq(const TrainStats& s) {   // P = (count of chosen cells + betac * Pdens) / (n + betac), per table
        vector<vector<double>> P(m.ntab, vector<double>(m.ncell, 0)); vector<double> nt(m.ntab, 0);
        for (size_t k = 0; k < s.cell.size(); k++) { P[s.tab[k]][s.cell[k]] += 1; nt[s.tab[k]] += 1; }
        for (int t = 0; t < m.ntab; t++) for (int c = 0; c < m.ncell; c++) P[t][c] = (P[t][c] + betac * Pdens[t][c]) / (nt[t] + betac);
        set_tables(P, s);
    }
};

// ------------------------------------------------------------------ driver helpers
struct EncResult { vector<vector<u8>> st; vector<vector<i32>> dec; double cat[NACC] = {0}; double sec = 0; i64 nres = 0; int fails = 0; };
static EncResult encode_set(const Set& S, const vector<int>& idx, const Model& m, double lam, int B, TrainStats* ts, int threads) {
    EncResult R; int n = idx.size(); R.st.resize(n); R.dec.resize(n);
    vector<TrainStats> tss(ts ? n : 0);
    vector<vector<double>> Ps(n);
    for (int j = 0; j < n; j++) canonicalize(&S.ca[3 * S.off[idx[j]]], S.L[idx[j]], Ps[j]);
    double t0 = now();
    vector<double> cat(NACC * (size_t)threads, 0);
    int fails = 0;
    #pragma omp parallel num_threads(threads)
    {
        Encoder E(m, lam, B); int tid = omp_get_thread_num();
        #pragma omp for schedule(dynamic, 16) reduction(+ : fails)
        for (int j = 0; j < n; j++) {
            int i = idx[j];
            if (!E.encode(Ps[j].data(), &S.seg[S.off[i]], S.L[i], R.st[j], R.dec[j], &cat[NACC * tid], ts ? &tss[j] : nullptr)) fails++;
        }
    }
    R.sec = now() - t0; R.fails = fails;
    for (int t = 0; t < threads; t++) for (int c = 0; c < NACC; c++) R.cat[c] += cat[NACC * t + c];
    for (int j = 0; j < n; j++) R.nres += S.L[idx[j]];
    if (ts) for (auto& x : tss) ts->merge(x);
    return R;
}
static void dev_stats(const Set& S, const vector<int>& idx, const vector<vector<i32>>& dec, double& rmsd, double& p99, double& mx, double& bonderr) {
    vector<double> d2; double sb = 0; i64 nb = 0;
    for (size_t j = 0; j < idx.size(); j++) {
        int i = idx[j], L = S.L[i]; vector<double> P; canonicalize(&S.ca[3 * S.off[i]], L, P);
        for (int r = 0; r < L; r++) { double s = 0; for (int k = 0; k < 3; k++) { double d = dec[j][3 * r + k] / US - P[3 * r + k]; s += d * d; } d2.push_back(s); }
        for (int r = 1; r < L; r++) if (S.seg[S.off[i] + r] == S.seg[S.off[i] + r - 1]) {
            double s = 0; for (int k = 0; k < 3; k++) { double d = (dec[j][3 * r + k] - dec[j][3 * r - 3 + k]) / US - (P[3 * r + k] - P[3 * r - 3 + k]); s += d * d; } sb += s; nb++;
        }
    }
    double s = 0; for (double v : d2) s += v; rmsd = sqrt(s / d2.size());
    vector<double> c = d2; size_t k = (size_t)(0.99 * (c.size() - 1)); nth_element(c.begin(), c.begin() + k, c.end()); p99 = sqrt(c[k]);
    mx = sqrt(*max_element(d2.begin(), d2.end())); bonderr = sqrt(sb / max<i64>(nb, 1));
}

struct Args {
    vector<string> pos; double delta = 0.3, kappa = 0.2; int beam = 1, half = -1, threads = 4, nmin = 1000, nc2 = 6, ecvq = 3, iters = 2; double zthr = 0.0; int btrain = 1;
    string dump, check, model;
};
static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; i++) {
        string s = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) die("missing value"); return string(argv[++i]); };
        if (s == "--delta") a.delta = stod(nx()); else if (s == "--kappa") a.kappa = stod(nx());
        else if (s == "--beam") a.beam = stoi(nx()); else if (s == "--half") a.half = stoi(nx());
        else if (s == "--threads") a.threads = stoi(nx()); else if (s == "--nmin") a.nmin = stoi(nx());
        else if (s == "--ecvq") a.ecvq = stoi(nx()); else if (s == "--iters") a.iters = stoi(nx());
        else if (s == "--dump") a.dump = nx(); else if (s == "--check") a.check = nx();
        else if (s == "--model") a.model = nx(); else if (s == "--zthr") a.zthr = stod(nx()); else if (s == "--btrain") a.btrain = stoi(nx()); else if (s == "--nc2") a.nc2 = stoi(nx());
        else a.pos.push_back(s);
    }
    return a;
}
static void save_blob(const string& p, const vector<u8>& b) { FILE* f = fopen(p.c_str(), "wb"); if (!f) die("write"); fwrite(b.data(), 1, b.size(), f); fclose(f); }
static vector<u8> load_blob(const string& p) { FILE* f = fopen(p.c_str(), "rb"); if (!f) die("open"); fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET); vector<u8> b(n); if (fread(b.data(), 1, n, f) != n) die("read"); fclose(f); return b; }
static void dump_dec(const string& p, const vector<vector<i32>>& dec) {
    FILE* f = fopen(p.c_str(), "wb"); if (!f) die("write");
    for (auto& d : dec) fwrite(d.data(), 4, d.size(), f);
    fclose(f);
}

// sphc train SETPREFIX MODEL.out --delta D --kappa K [--half 0|1] [--nmin N] [--ecvq 3] [--threads 4]
static int cmd_train(Args& a) {
    if (a.pos.size() < 2) die("usage: train SETPREFIX MODEL");
    Set S = load_set(a.pos[0]); vector<int> idx = select_half(S, a.half);
    Model m; m.nc2 = a.nc2; m.geometry(a.delta); m.kappa = a.kappa;
    Trainer T(m); T.nmin = a.nmin; T.zthr = a.zthr; T.cellpoints(); T.uniform_model();
    double lam = a.kappa * a.delta * a.delta, t0 = now();
    TrainStats s; encode_set(S, idx, m, 0.0, 1, &s, a.threads);
    for (int it = 0; it < a.iters; it++) {
        T.fit_density(s);
        if (it < a.iters - 1) { s = TrainStats(); encode_set(S, idx, m, lam, a.btrain, &s, a.threads); }
    }
    for (int it = 0; it < a.ecvq; it++) {
        s = TrainStats(); EncResult R = encode_set(S, idx, m, lam, a.btrain, &s, a.threads);
        double tot = R.cat[0] + R.cat[1] + R.cat[2] + R.cat[3];
        fprintf(stderr, "ecvq pass %d: train ideal %.3f bits/res\n", it, tot / R.nres);
        T.ecvq(s);
    }
    vector<u8> raw = m.serialize();
    save_blob(a.pos[1], raw);
    vector<u8> z(ZSTD_compressBound(raw.size())); size_t zn = ZSTD_compress(z.data(), z.size(), raw.data(), raw.size(), 19);
    printf("train: entries %zu delta %.3f kappa %.3f ncell %d nr %d tables %d raw %zu B zstd %zu B, %.1f s\n",
           idx.size(), a.delta, a.kappa, m.ncell, m.nr, m.ntab, raw.size(), zn, now() - t0);
    return 0;
}
static Model load_model(const string& p) {
    vector<u8> b = load_blob(p); Model m; if (!m.deserialize(b.data(), b.size())) die("bad model"); return m;
}
// sphc encode SETPREFIX MODEL OUT.sphc [--beam B] [--half h] [--dump dec.i32] [--threads T]
static int cmd_encode(Args& a) {
    if (a.pos.size() < 3) die("usage: encode SETPREFIX MODEL OUT");
    Set S = load_set(a.pos[0]); vector<int> idx = select_half(S, a.half); Model m = load_model(a.pos[1]);
    double lam = m.kappa * m.delta * m.delta;
    EncResult R = encode_set(S, idx, m, lam, a.beam, nullptr, a.threads);
    if (R.fails) die("some entries could not be encoded");
    vector<int> Ls; for (int i : idx) Ls.push_back(S.L[i]);
    size_t parts[4]; write_file(a.pos[2], m, R.st, Ls, parts);
    double rm, p99, mx, be; dev_stats(S, idx, R.dec, rm, p99, mx, be);
    size_t tot = parts[0] + parts[1] + parts[2] + parts[3];
    double ideal = R.cat[0] + R.cat[1] + R.cat[2] + R.cat[3];
    printf("encode: entries %zu residues %lld beam %d threads %d: %.3f s = %.0f res/s total, %.0f res/s/thread\n",
           idx.size(), (long long)R.nres, a.beam, a.threads, R.sec, R.nres / R.sec, R.nres / R.sec / a.threads);
    printf("  file %zu B = %.4f B/res (header %zu, model %zu, index %zu, streams %zu = %.4f B/res)\n", tot, (double)tot / R.nres, parts[0], parts[1], parts[2], parts[3], (double)parts[3] / R.nres);
    printf("  ideal bits/res: cell %.4f bond %.4f jump %.4f start %.4f total %.4f; stream %.4f bits/res (flush+rounding %.2f bits/entry)\n",
           R.cat[0] / R.nres, R.cat[1] / R.nres, R.cat[2] / R.nres, R.cat[3] / R.nres, ideal / R.nres, parts[3] * 8.0 / R.nres, (parts[3] * 8.0 - ideal) / idx.size());
    printf("  rmsd %.4f p99 %.4f max %.4f bond-vector err %.4f A; escapes %.0f breaks %.0f\n", rm, p99, mx, be, R.cat[CNT_ESC], R.cat[CNT_BRK]);
    printf("JSON {\"entries\":%zu,\"nres\":%lld,\"beam\":%d,\"threads\":%d,\"enc_sec\":%.4f,\"file\":%zu,\"header\":%zu,\"model\":%zu,\"index\":%zu,\"streams\":%zu,"
           "\"cell\":%.1f,\"bond\":%.1f,\"jump\":%.1f,\"start\":%.1f,\"rmsd\":%.5f,\"p99\":%.5f,\"max\":%.5f,\"bonderr\":%.5f,\"delta\":%.4f,\"kappa\":%.4f}\n",
           idx.size(), (long long)R.nres, a.beam, a.threads, R.sec, tot, parts[0], parts[1], parts[2], parts[3], R.cat[0], R.cat[1], R.cat[2], R.cat[3], rm, p99, mx, be, m.delta, m.kappa);
    if (!a.dump.empty()) dump_dec(a.dump, R.dec);
    return 0;
}
// sphc decode IN.sphc OUTPREFIX [--threads T] [--check enc_dump.i32]   -> OUT.ca.f32 (canonical frame, A), OUT.ca.i32, OUT.len.i32, OUT.seg.i32
static int cmd_decode(Args& a) {
    if (a.pos.size() < 2) die("usage: decode IN OUTPREFIX");
    File F; if (!read_file(a.pos[0], F)) die("cannot read container");
    vector<size_t> off(F.N + 1, 0); vector<size_t> roff(F.N + 1, 0);
    for (u32 i = 0; i < F.N; i++) { off[i + 1] = off[i] + F.nb[i]; roff[i + 1] = roff[i] + F.L[i]; }
    vector<i32> out(3 * roff[F.N]), seg(roff[F.N]);
    int bad = 0; double t0 = now();
    #pragma omp parallel for schedule(dynamic, 16) num_threads(a.threads) reduction(+ : bad)
    for (u32 i = 0; i < F.N; i++) {
        int rc = decode_entry(F.m, &F.streams[off[i]], F.nb[i], F.L[i], &out[3 * roff[i]], &seg[roff[i]], nullptr);
        if (rc) { bad++; fprintf(stderr, "entry %u: decode error %d\n", i, rc); }
    }
    double sec = now() - t0;
    printf("decode: entries %u residues %zu threads %d: %.3f s = %.0f res/s/thread; errors %d\n", F.N, roff[F.N], a.threads, sec, roff[F.N] / sec / a.threads, bad);
    // random access check through the sampled index
    for (u32 i = 0; i < F.N; i += 997) if (F.entry_off(i) != off[i]) die("index random access mismatch");
    string p = a.pos[1];
    { FILE* f = fopen((p + ".ca.i32").c_str(), "wb"); fwrite(out.data(), 4, out.size(), f); fclose(f); }
    { vector<float> fl(out.size()); for (size_t k = 0; k < out.size(); k++) fl[k] = out[k] / (float)US; FILE* f = fopen((p + ".ca.f32").c_str(), "wb"); fwrite(fl.data(), 4, fl.size(), f); fclose(f); }
    { vector<i32> Ls(F.L.begin(), F.L.end()); FILE* f = fopen((p + ".len.i32").c_str(), "wb"); fwrite(Ls.data(), 4, Ls.size(), f); fclose(f); }
    { FILE* f = fopen((p + ".seg.i32").c_str(), "wb"); fwrite(seg.data(), 4, seg.size(), f); fclose(f); }
    if (!a.check.empty()) {
        vector<u8> ref = load_blob(a.check);
        bool same = ref.size() == out.size() * 4 && memcmp(ref.data(), out.data(), ref.size()) == 0;
        printf("round-trip vs encoder closed loop: %s\n", same ? "BIT-EXACT" : "MISMATCH");
        if (!same) return 2;
    }
    return bad ? 3 : 0;
}
// sphc stats IN.sphc [SETPREFIX --half h]
static int cmd_stats(Args& a) {
    File F; if (!read_file(a.pos[0], F)) die("cannot read container");
    double cat[NCAT] = {0}; i64 nres = 0; int bad = 0;
    vector<vector<i32>> dec(F.N); size_t o = 0;
    for (u32 i = 0; i < F.N; i++) {
        dec[i].resize(3 * (size_t)F.L[i]); vector<i32> sg(F.L[i]);
        if (decode_entry(F.m, &F.streams[o], F.nb[i], F.L[i], dec[i].data(), sg.data(), cat)) bad++;
        o += F.nb[i]; nres += F.L[i];
    }
    size_t tot = F.header + F.model_z + F.index + F.streams.size();
    double ideal = cat[0] + cat[1] + cat[2] + cat[3];
    printf("stats: entries %u residues %lld mean L %.1f, decode errors %d\n", F.N, (long long)nres, (double)nres / F.N, bad);
    printf("  model: delta %.3f kappa %.3f ncell %d nr %d tables %d (zstd %zu B; decoder RAM cum tables %.2f MB as u32, %.2f MB as u16)\n",
           F.m.delta, F.m.kappa, F.m.ncell, F.m.nr, F.m.ntab, F.model_z, F.m.ntab * (F.m.nsym + 1) * 4 / 1e6, F.m.ntab * (F.m.nsym + 1) * 2 / 1e6);
    printf("  file %zu B: header %zu model %zu index %zu streams %zu\n", tot, F.header, F.model_z, F.index, F.streams.size());
    printf("  ideal bits/res cell %.4f bond %.4f jump %.4f start %.4f; streams %.4f bits/res; flush+rounding %.2f bits/entry\n",
           cat[0] / nres, cat[1] / nres, cat[2] / nres, cat[3] / nres, F.streams.size() * 8.0 / nres, (F.streams.size() * 8.0 - ideal) / F.N);
    printf("JSON {\"entries\":%u,\"nres\":%lld,\"file\":%zu,\"model\":%zu,\"index\":%zu,\"streams\":%zu,\"cell\":%.1f,\"bond\":%.1f,\"jump\":%.1f,\"start\":%.1f,\"ntab\":%d,\"ncell\":%d}\n",
           F.N, (long long)nres, tot, F.model_z, F.index, F.streams.size(), cat[0], cat[1], cat[2], cat[3], F.m.ntab, F.m.ncell);
    if (a.pos.size() >= 2) {
        Set S = load_set(a.pos[1]); vector<int> idx = select_half(S, a.half);
        if (idx.size() != F.N) die("set/half does not match file");
        double rm, p99, mx, be; dev_stats(S, idx, dec, rm, p99, mx, be);
        int segok = 1;
        printf("  rmsd %.4f p99 %.4f max %.4f bond-vector err %.4f A\n", rm, p99, mx, be);
        (void)segok;
    }
    return bad ? 3 : 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "sphc train|encode|decode|stats ...\n"); return 1; }
    string c = argv[1]; Args a = parse(argc, argv);
    if (c == "train") return cmd_train(a);
    if (c == "encode") return cmd_encode(a);
    if (c == "decode") return cmd_decode(a);
    if (c == "stats") return cmd_stats(a);
    die("unknown command");
}
