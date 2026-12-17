// zerop_compact: compact 0p gallery store (~7 B/residue instead of ~76 B/residue for an 0PDBv4 DB).
//
// The store keeps only what cannot be recomputed: C-alpha coordinates (lossless on the 0.001 A grid,
// rANS-coded against the 3.8 A virtual-bond length, in small zstd frames with a trained dictionary),
// amino acids, names, and 8-bit scalar-quantized (SQ8) Stage-1 vectors. At search time the SQ8 codes
// shortlist candidates; those candidates are decoded, their 55D descriptors and 512D domain vectors are
// recomputed (bit-exact port of features.py; pool.py up to BLAS summation order), and a regular 0PDBv4
// mini DB is written that is byte-identical to `sw_fast_0p_mmap createdb` on the same entries. The
// unmodified `sw_fast_0p_mmap search` then runs on that mini DB, so scores are identical to a search
// of the full 0PDBv4 DB as long as the shortlist contains the stock Stage-1 top-k (see --exact).
//
//   zerop_compact build    SRC PROJ OUT [--group 4] [--level 19] [--dict-kb 32] [--limit N | --keys FILE]
//                          [--seg SEG_I32] [--sample-frames 4096] [--vec-out F16FILE]
//                          SRC: a Foldseek DB prefix (needs SRC, SRC_ca, SRC_h) or a zerop coords.bin
//   zerop_compact feat-set COORDS_BIN PROJ OUT_PREFIX [--seg SEG_I32]   coords.bin -> zerop raw set
//   zerop_compact stage1   OUT QUERY_TIER0_F32 OUT_IDS[.bin] [--n 1000] [--margin M [--cap 20000] | --exact]
//   zerop_compact expand   OUT PROJ IDS DB_PREFIX [--raw-set]  shortlist -> 0PDBv4 mini DB
//   zerop_compact dump     OUT TEXT_OUT                       decoded names/sequences/breaks/milli-A coordinates
//
// Segments. The descriptors depend on where a chain is broken. The store keeps the break positions of
// every entry. coords.bin has no chain information, so pass --seg (int32 segment id per residue, entries
// concatenated in coords.bin order; zerop.io.write_seg_bin writes it) for anything that can hold more
// than one chain. Without --seg, and for Foldseek DBs, breaks come from the reference parser's distance
// rule alone (CA-CA outside (2.5, 4.5) A), which misses a chain change that sits at bond distance.
//
// --exact. Every SQ8 score is within d of the float score, so a margin of 2d below the (n+1)-th SQ8 score
// keeps the float top-(n+1): the stock top-n, whichever single entry (the query itself) stock excludes.
// Vectors outside the sampled SQ8 range are kept as float32 in OUT.sq8x and scored exactly, so the bound
// holds for every entry. --exact never truncates the shortlist (it cannot be combined with --cap).
//
// --gpu (feat-set, build, stage1, expand): run featurize/pool and the SQ8 scan on CUDA (binary built with
// ZEROP_WITH_CUDA). Descriptors stay bit-identical to the CPU path except where CUDA exp() differs in the last bit.
//
// PROJ and ZC_NULL_TABLE come from scripts/export_compact_tables.py (the projections and polymer-null
// moments of the Python reference). Threads: OMP_NUM_THREADS.
#include <zstd.h>
#include <zdict.h>
#include <omp.h>
extern "C" {
enum CBLAS_ORDER { CblasRowMajor = 101 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };
void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, int, int, int, float, const float*, int, const float*, int, float, float*, int);
void openblas_set_num_threads(int) __attribute__((weak));   // OpenBLAS only; other BLAS: no-op
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using std::string;
using std::vector;

static constexpr int DIM = 55, T0 = 512, IN88 = 88;
static const char* B62 = "ARNDCQEGHILKMFPSTWYV";

[[noreturn]] static void die(const string& m) { std::cerr << "zerop_compact: " << m << "\n"; std::exit(1); }

static constexpr uint32_t MAXL = 65535;            // 0PDBv4 keeps L and the name length as uint16
static constexpr int64_t MILLI_MAX = 2147483647;   // coordinates are int32 milli-Angstrom in the store
static constexpr int64_t STEP_MAX = (int64_t)1 << 33;

// Every file is treated as untrusted input: sizes, offsets and counts are checked before use.
struct Cur {   // bounds-checked cursor
    const uint8_t* p; const uint8_t* e; const char* what;
    void need(size_t k) const { if ((size_t)(e - p) < k) die(string("corrupt ") + what + " (truncated)"); }
    template <class T> T get() { need(sizeof(T)); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    const uint8_t* take(size_t k) { need(k); const uint8_t* r = p; p += k; return r; }
};
template <class T> static void read_exact(std::istream& f, T* dst, size_t count, const string& what) {
    f.read((char*)dst, (std::streamsize)(count * sizeof(T)));
    if (!f || (size_t)f.gcount() != count * sizeof(T)) die("truncated " + what);
}
static uint64_t file_size(const string& path) { struct stat st; if (stat(path.c_str(), &st) != 0) die("cannot stat " + path); return (uint64_t)st.st_size; }

// ----------------------------------------------------------------------------- mmap + Foldseek DB
struct Map {
    const uint8_t* p = nullptr; size_t n = 0;
    explicit Map(const string& path) {
        int fd = ::open(path.c_str(), O_RDONLY); if (fd < 0) die("cannot open " + path);
        struct stat st; if (fstat(fd, &st) != 0) die("cannot stat " + path); n = st.st_size;
        if (n) { p = (const uint8_t*)mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0); if (p == MAP_FAILED) die("mmap " + path); }
        ::close(fd);
    }
    ~Map() { if (p && n) munmap((void*)p, n); }
};

struct Idx { uint64_t off; uint32_t len; };
static bool parse_uint(const char*& s, const char* e, uint64_t& v) {
    if (s >= e || *s < '0' || *s > '9') return false;
    for (v = 0; s < e && *s >= '0' && *s <= '9'; ++s) { if (v > (UINT64_MAX - 9) / 10) return false; v = v * 10 + (uint64_t)(*s - '0'); }
    return true;
}
// Foldseek .index: "key\toffset\tlength\n"; returns entries in file order (sorted by key).
static vector<std::pair<uint32_t, Idx>> read_index(const string& path) {
    Map m(path); vector<std::pair<uint32_t, Idx>> v; v.reserve(m.n / 24);
    const char* s = (const char*)m.p; const char* e = s + m.n;
    while (s < e) {
        uint64_t k, o, l;
        if (!parse_uint(s, e, k) || s >= e || *s++ != '\t' || !parse_uint(s, e, o) || s >= e || *s++ != '\t' || !parse_uint(s, e, l)
            || (s < e && *s != '\n') || k > UINT32_MAX || l > UINT32_MAX)
            die("malformed line " + std::to_string(v.size() + 1) + " in " + path);
        if (s < e) ++s;
        v.push_back({(uint32_t)k, {o, (uint32_t)l}});
    }
    return v;
}

// Foldseek _ca entry -> milli-Angstrom integer coordinates. false: unknown layout, or a coordinate that is
// not finite or does not fit int32 milli-Angstrom. *offgrid is set when a float coordinate was not on the
// 0.001 A grid (it is rounded to it, so the store is not lossless for that entry).
static bool decode_ca_milli(const uint8_t* r, size_t n, int L, vector<int64_t>& xyz /*3*L, axis-major*/, bool* offgrid) {
    xyz.assign(3 * (size_t)L, 0);
    if (L > 2 && (n == 6 * (size_t)L + 6 || n == 6 * (size_t)L + 7)) {
        size_t pos = 0;
        for (int k = 0; k < 3; ++k) {
            int32_t s; memcpy(&s, r + pos, 4); pos += 4;
            int64_t c = s; xyz[k * L] = c;
            for (int i = 1; i < L; ++i) { int16_t d; memcpy(&d, r + pos, 2); pos += 2; c += d; if (c > MILLI_MAX || c < -MILLI_MAX) return false; xyz[k * L + i] = c; }
        }
        return true;
    }
    if (n == 12 * (size_t)L || n == 12 * (size_t)L + 1) {
        for (int k = 0; k < 3; ++k) for (int i = 0; i < L; ++i) {
            float f; memcpy(&f, r + 4 * ((size_t)k * L + i), 4);
            if (!std::isfinite(f) || std::fabs((double)f) * 1000.0 > (double)MILLI_MAX) return false;
            const int64_t m = llround((double)f * 1000.0); xyz[k * L + i] = m;
            if (offgrid && (float)((double)m / 1000.0) != f) *offgrid = true;
        }
        return true;
    }
    return false;
}

// numpy float32 pairwise summation: a port of NumPy's pairwise_sum (PW_BLOCKSIZE 128), BSD-3-Clause,
// Copyright (c) 2005-2025 NumPy Developers; see THIRD_PARTY_LICENSES.md.
static float pw_sum(const float* a, size_t n) {
    if (n < 8) { float r = 0.0f; for (size_t i = 0; i < n; ++i) r += a[i]; return r; }
    if (n <= 128) {
        float r[8]; for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8; for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2; n2 -= n2 % 8; return pw_sum(a, n2) + pw_sum(a + n2, n - n2);
}
// numpy: x / max(sqrt(add.reduce(x*x)), 1e-8) in float32
static void l2n_np(float* x, size_t n) {
    vector<float> sq(n); for (size_t i = 0; i < n; ++i) sq[i] = x[i] * x[i];
    float d = std::max(std::sqrt(pw_sum(sq.data(), n)), 1e-8f); for (size_t i = 0; i < n; ++i) x[i] /= d;
}

// ----------------------------------------------------------------------------- featurizer (features.py)
struct NullMoments { double mu[10], sd[10]; };
static vector<double> g_null; static int g_null_lmax = -1;   // exported from numpy: [L][10][mu,sd]
static void load_null(const string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) die("cannot open " + path);
    int32_t lmax; read_exact(f, &lmax, 1, path);
    if (lmax < 0 || (uint64_t)(lmax + 1) * 160 + 4 > file_size(path)) die("corrupt null-moments table " + path);
    g_null.resize((size_t)(lmax + 1) * 20); read_exact(f, g_null.data(), g_null.size(), path); g_null_lmax = lmax;
}
static NullMoments null_moments_calc(int L);
static NullMoments null_moments(int L) {
    if (L <= g_null_lmax) { NullMoments m; for (int c = 0; c < 10; ++c) { m.mu[c] = g_null[((size_t)L * 10 + c) * 2]; m.sd[c] = g_null[((size_t)L * 10 + c) * 2 + 1]; } return m; }
    return null_moments_calc(L);
}
static NullMoments null_moments_calc(int L) {
    NullMoments m{};
    const double s_cos = 1.0 / std::sqrt(3.0), s_chir1 = std::sqrt(2.0) / 3.0;
    // chi_3 distance on linspace(3.8, 20, 2049)
    const int G = 2049; double wsum = 0, mu_r = 0, var = 0; vector<double> rg(G), wr(G);
    for (int i = 0; i < G; ++i) { rg[i] = (i == G - 1) ? 20.0 : 3.8 + i * ((20.0 - 3.8) / (G - 1)); wr[i] = rg[i] * rg[i] * std::exp(-(rg[i] * rg[i]) / 32.0); wsum += wr[i]; }
    for (int i = 0; i < G; ++i) { wr[i] /= wsum; mu_r += wr[i] * rg[i]; }
    for (int i = 0; i < G; ++i) var += wr[i] * (rg[i] - mu_r) * (rg[i] - mu_r);
    double sd_r = std::sqrt(var), sd_sep4, sd_log, mu_f, sd_f;
    if (L >= 4) {
        double ws = 0; vector<double> wt(L - 2);
        for (int d = 2; d < L; ++d) { wt[d - 2] = (L - d) * std::pow((double)d, -1.5); ws += wt[d - 2]; }
        double a = 0, b = 0, c = 0, f2 = 0;
        for (int d = 2; d < L; ++d) {
            double w = wt[d - 2] / ws, f = (double)d / L, m4 = std::min((double)d, 4.0), lg = std::log1p((double)d);
            a += w * m4 * m4; b += w * lg * lg; c += w * f; f2 += w * f * f;
        }
        sd_sep4 = std::sqrt(a); sd_log = std::sqrt(b); mu_f = c; sd_f = std::sqrt(std::max(f2 - c * c, 1e-6));
    } else { sd_sep4 = 3.0; sd_log = std::log1p((double)std::max(L, 2)); mu_f = 0.1; sd_f = 0.15; }
    double mu[10] = {1.0 / 3.0, 0, 0, 0, mu_r, 0, 0, mu_f, 0, 0};
    double sd[10] = {0.5 * s_cos, s_cos, s_cos, s_cos, sd_r, sd_sep4, sd_log, sd_f, s_chir1, s_cos};
    memcpy(m.mu, mu, sizeof mu); memcpy(m.sd, sd, sizeof sd); return m;
}

static inline void unit3(const double* a, double* o) {
    double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); n = std::max(n, 1e-10);
    o[0] = a[0] / n; o[1] = a[1] / n; o[2] = a[2] / n;
}
static inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}

// ca: L x 3 (row-major, Angstrom, values as float32 like the reference); seg: L ints. out: L x 55 float.
static void featurize(const vector<float>& caf, const vector<int>& seg, vector<float>& out) {
    const int L = (int)seg.size(); out.assign((size_t)L * DIM, 0.0f);
    if (L < 3) return;
    const int K = std::min(4, std::max(L - 1, 1));
    vector<double> ca(3 * (size_t)L); for (size_t i = 0; i < ca.size(); ++i) ca[i] = (double)caf[i];
    vector<char> inside(L, 0), fin(L, 1);
    for (int i = 1; i < L - 1; ++i) inside[i] = (seg[i - 1] == seg[i]) && (seg[i] == seg[i + 1]);
    for (int i = 0; i < L; ++i) fin[i] = std::isfinite(ca[3 * i]) && std::isfinite(ca[3 * i + 1]) && std::isfinite(ca[3 * i + 2]);
    vector<double> vc(ca);
    for (int i = 1; i < L - 1; ++i) {
        if (!inside[i]) continue;
        double o[3]; bool ok = true;
        for (int k = 0; k < 3; ++k) { o[k] = 2.0 * ca[3 * i + k] - 0.5 * (ca[3 * (i - 1) + k] + ca[3 * (i + 1) + k]); ok &= std::isfinite(o[k]); }
        if (ok) for (int k = 0; k < 3; ++k) vc[3 * i + k] = o[k];
    }
    vector<double> u1(3 * (size_t)L), u2(3 * (size_t)L);
    for (int i = 0; i < L; ++i) {
        int p = std::max(i - 1, 0), n = std::min(i + 1, L - 1); double a[3], b[3];
        for (int k = 0; k < 3; ++k) { a[k] = ca[3 * i + k] - ca[3 * p + k]; b[k] = ca[3 * n + k] - ca[3 * i + k]; }
        unit3(a, &u1[3 * i]); unit3(b, &u2[3 * i]);
    }
    const NullMoments nm = null_moments(L);
    static int LP[45], CP[45]; static bool init = false;
    if (!init) { int t = 0; for (int r = 0; r < 10; ++r) for (int c = r + 1; c < 10; ++c) { LP[t] = r; CP[t] = c; ++t; } init = true; }
    const double s10 = std::sqrt(10.0), s45 = std::sqrt(45.0);
    const double INF = std::numeric_limits<double>::infinity();
    int nj[4]; double nd[4];
    for (int i = 0; i < L; ++i) {
        // K nearest partners by virtual-center distance; ties -> lower index (stable).
        auto scan = [&](bool fallback) {
            int cnt = 0;
            for (int a = 0; a < K; ++a) { nd[a] = INF; nj[a] = -1; }
            for (int j = 0; j < L; ++j) {
                if (!inside[j]) continue;
                if (fallback) { if (j == i) continue; }
                else if (seg[j] == seg[i] && std::abs(j - i) <= 1) continue;
                ++cnt;
                double dx = vc[3 * j] - vc[3 * i], dy = vc[3 * j + 1] - vc[3 * i + 1], dz = vc[3 * j + 2] - vc[3 * i + 2];
                double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (!(d < nd[K - 1])) continue;
                int a = K - 1; while (a > 0 && d < nd[a - 1]) { nd[a] = nd[a - 1]; nj[a] = nj[a - 1]; --a; }
                nd[a] = d; nj[a] = j;
            }
            return cnt;
        };
        if (scan(false) == 0) scan(true);
        // rows with fewer than K good partners: numpy argsort puts inf entries in index order
        { vector<char> used(L, 0); for (int a = 0; a < K; ++a) if (nj[a] >= 0) used[nj[a]] = 1;
          int nxt = 0; for (int a = 0; a < K; ++a) if (nj[a] < 0) { while (used[nxt]) ++nxt; nj[a] = nxt; used[nxt] = 1; } }
        bool anyfin = false; for (int a = 0; a < K; ++a) anyfin |= std::isfinite(nd[a]);
        const bool valid = fin[i] && inside[i] && anyfin;
        if (!valid) continue;   // whole row stays zero
        double w[4], ws = 0;
        for (int a = 0; a < K; ++a) { w[a] = std::exp(-(nd[a] * nd[a]) / (2.0 * 16.0)); ws += w[a]; }
        ws = std::max(ws, 1e-30); for (int a = 0; a < K; ++a) w[a] /= ws;
        double pbar[10] = {0}, prc[45] = {0};
        double c12[3]; cross3(&u1[3 * i], &u2[3 * i], c12); double uc12[3]; unit3(c12, uc12);
        for (int a = 0; a < K; ++a) {
            int sj = std::min(std::max(nj[a], 1), L - 2);
            const double* u3 = &u1[3 * sj]; const double* u4 = &u2[3 * sj];
            double dv[3] = {ca[3 * sj] - ca[3 * i], ca[3 * sj + 1] - ca[3 * i + 1], ca[3 * sj + 2] - ca[3 * i + 2]};
            double u5[3]; unit3(dv, u5);
            double sep = (double)(sj - i), as = std::fabs(sep), sg = (sep > 0) - (sep < 0);
            double c13[3]; cross3(&u1[3 * i], u3, c13);
            double r[10] = {dot3(u3, u4), dot3(&u1[3 * i], u4), dot3(&u2[3 * i], u3), dot3(&u1[3 * i], u3),
                            std::sqrt(dot3(dv, dv)), sg * std::min(as, 4.0), sg * std::log1p(as), as / (double)L,
                            dot3(c13, u5), dot3(uc12, u5)};
            for (int c = 0; c < 10; ++c) pbar[c] += w[a] * r[c];
            for (int t = 0; t < 45; ++t) prc[t] += w[a] * (r[LP[t]] * r[CP[t]]);
        }
        double v[DIM];
        for (int c = 0; c < 10; ++c) v[c] = ((pbar[c] - nm.mu[c]) / nm.sd[c]) / s10;
        for (int t = 0; t < 45; ++t) {
            double mur = nm.mu[LP[t]], muc = nm.mu[CP[t]], sdr = nm.sd[LP[t]], sdc = nm.sd[CP[t]];
            double pr = pbar[LP[t]], pc = pbar[CP[t]];
            v[10 + t] = ((prc[t] - mur * pc - muc * pr + mur * muc) / (sdr * sdc)) / s45;
        }
        float f[DIM];
        for (int c = 0; c < DIM; ++c) { double x = v[c]; if (!std::isfinite(x)) x = std::isnan(x) ? 0.0 : (x > 0 ? 3.4028234663852886e38 : -3.4028234663852886e38); f[c] = (float)x; }
        l2n_np(f, DIM);
        for (int c = 0; c < DIM; ++c) out[(size_t)i * DIM + c] = f[c];
    }
}

// ----------------------------------------------------------------------------- pooling (pool.py)
struct Proj { int r48, c48, rq, cq, rl, cl, rf, cf; vector<float> P48, Pq, Pl, Pf; };
static Proj load_proj(const string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) die("cannot open " + path);
    Proj p; auto rd = [&](int& r, int& c, vector<float>& v, int wr, int wc) {
        int32_t s[2]; read_exact(f, s, 2, path); r = s[0]; c = s[1]; if (r != wr || c != wc) die("projection shapes in " + path);
        v.resize((size_t)r * c); read_exact(f, v.data(), v.size(), path); };
    rd(p.r48, p.c48, p.P48, 88, 48); rd(p.rq, p.cq, p.Pq, 3916, 512); rd(p.rl, p.cl, p.Pl, 12936, 512); rd(p.rf, p.cf, p.Pf, 1024, 512);
    return p;
}
static void l2n(float* x, size_t n) { l2n_np(x, n); }
static inline float ssqrt(float x) { return (x > 0) - (x < 0) ? ((x > 0) ? std::sqrt(x) : -std::sqrt(-x)) : 0.0f; }
// y[cols] = x[rows] @ P[rows x cols]
static void vecmat(const float* x, const float* P, int rows, int cols, float* y) {
    vector<double> acc(cols, 0.0);
    for (int r = 0; r < rows; ++r) { float xr = x[r]; if (xr == 0.0f) continue; const float* pr = P + (size_t)r * cols; for (int c = 0; c < cols; ++c) acc[c] += (double)xr * pr[c]; }
    for (int c = 0; c < cols; ++c) y[c] = (float)acc[c];
}

// Everything of pool.py before the three large projections; false -> zero vector.
static bool pool_prep(const vector<float>& X55, const vector<int>& seg, const Proj& P, float* zq_in_out, float* z_out) {
    const int L = (int)seg.size();
    if (L < 5) return false;
    for (float v : X55) if (!std::isfinite(v)) return false;
    vector<float> X((size_t)L * IN88, 0.0f);
    for (int i = 0; i < L; ++i) { memcpy(&X[(size_t)i * IN88], &X55[(size_t)i * DIM], DIM * 4); l2n(&X[(size_t)i * IN88], IN88); }
    // z_quad
    vector<double> mean(IN88, 0.0); for (int i = 0; i < L; ++i) for (int c = 0; c < IN88; ++c) mean[c] += X[(size_t)i * IN88 + c];
    vector<float> meanf(IN88); for (int c = 0; c < IN88; ++c) meanf[c] = (float)(mean[c] / L);
    vector<float> X1((size_t)L * IN88);
    for (int i = 0; i < L; ++i) { for (int c = 0; c < IN88; ++c) X1[(size_t)i * IN88 + c] = X[(size_t)i * IN88 + c] - meanf[c]; l2n(&X1[(size_t)i * IN88], IN88); }
    vector<float> zq_in(3916); { vector<float> m(meanf); l2n(m.data(), IN88); for (int c = 0; c < IN88; ++c) zq_in[c] = 0.65f * m[c]; }
    { size_t t = 0; vector<float> cu(3828);
      for (int r = 0; r < IN88; ++r) for (int c = r + 1; c < IN88; ++c) { double s = 0; for (int i = 0; i < L; ++i) s += (double)X1[(size_t)i * IN88 + r] * X1[(size_t)i * IN88 + c]; cu[t++] = ssqrt((float)(s / L)); }
      l2n(cu.data(), cu.size()); memcpy(&zq_in[IN88], cu.data(), cu.size() * 4); }
    memcpy(zq_in_out, zq_in.data(), 3916 * 4);
    // Xr = l2n(X @ P48), Xc = Xr - mean
    vector<float> Xc((size_t)L * 48);
    for (int i = 0; i < L; ++i) { vecmat(&X[(size_t)i * IN88], P.P48.data(), IN88, 48, &Xc[(size_t)i * 48]); l2n(&Xc[(size_t)i * 48], 48); }
    vector<double> mu(48, 0.0); for (int i = 0; i < L; ++i) for (int c = 0; c < 48; ++c) mu[c] += Xc[(size_t)i * 48 + c];
    vector<float> muf(48); for (int c = 0; c < 48; ++c) muf[c] = (float)(mu[c] / L);
    for (int i = 0; i < L; ++i) for (int c = 0; c < 48; ++c) Xc[(size_t)i * 48 + c] -= muf[c];
    vector<float> z(12936); size_t o = 0;
    { vector<float> m(muf); l2n(m.data(), 48); for (int c = 0; c < 48; ++c) z[o++] = 0.65f * m[c]; }
    auto cov = [&](int lg, vector<float>& C) {   // (Xc[:-lg]*v).T @ Xc[lg:] / max(sum v, 1)
        C.assign(48 * 48, 0.0f); if (L <= lg) return;
        vector<double> acc(48 * 48, 0.0); int nv = 0;
        for (int i = 0; i + lg < L; ++i) {
            bool v = lg == 0 ? true : (seg[i] == seg[i + lg]); if (!v) continue; ++nv;
            const float* a = &Xc[(size_t)i * 48]; const float* b = &Xc[(size_t)(i + lg) * 48];
            for (int r = 0; r < 48; ++r) { double ar = a[r]; for (int c = 0; c < 48; ++c) acc[r * 48 + c] += ar * b[c]; }
        }
        double den = lg == 0 ? (double)L : std::max((double)nv, 1.0);
        for (int t = 0; t < 48 * 48; ++t) C[t] = (float)(acc[t] / den);
    };
    vector<float> C0; cov(0, C0);
    { size_t s = o; for (int r = 0; r < 48; ++r) for (int c = r + 1; c < 48; ++c) z[o++] = ssqrt(C0[r * 48 + c]); l2n(&z[s], o - s); }
    vector<float> Cl[9];
    for (int lg : {1, 2, 4, 8}) {
        cov(lg, Cl[lg]); size_t s = o;
        for (int t = 0; t < 48 * 48; ++t) z[o++] = ssqrt(Cl[lg][t]);
        l2n(&z[s], o - s); for (size_t t = s; t < o; ++t) z[t] *= 0.55f;
    }
    { size_t s = o; double sl = std::sqrt((double)L);
      for (int f = 0; f < 6; ++f) for (int c = 0; c < 48; ++c) {
          double acc = 0; for (int i = 0; i < L; ++i) {
              float tp = ((float)i + 0.5f) / (float)L; double ang = M_PI * (double)(f / 2 + 1) * (double)tp;
              float fm = (float)((f % 2 == 0) ? std::cos(ang) : std::sin(ang)); acc += (double)fm * Xc[(size_t)i * 48 + c]; }
          z[o++] = ssqrt((float)(acc / sl)); }
      l2n(&z[s], o - s); for (size_t t = s; t < o; ++t) z[t] *= 0.55f; }
    for (int lg : {1, 4}) {
        size_t s = o;
        for (int r = 0; r < 48; ++r) for (int c = r + 1; c < 48; ++c) z[o++] = ssqrt(Cl[lg][r * 48 + c] - Cl[lg][c * 48 + r]);
        l2n(&z[s], o - s); for (size_t t = s; t < o; ++t) z[t] *= 0.7f * 0.55f;
    }
    if (o != 12936) die("pool layout");
    memcpy(z_out, z.data(), 12936 * 4);
    return true;
}

// Batched 512D vectors: rows X[i]/seg[i] -> out[i*512]; three SGEMMs per batch (single-threaded BLAS).
static void domain_vectors(const vector<const vector<float>*>& X, const vector<const vector<int>*>& S, const Proj& P, float* out) {
    const int nb = (int)X.size(); if (!nb) return;
    vector<float> Zq((size_t)nb * 3916, 0.0f), Zl((size_t)nb * 12936, 0.0f), A((size_t)nb * 512), F((size_t)nb * 1024);
    vector<char> ok(nb);
    for (int i = 0; i < nb; ++i) ok[i] = pool_prep(*X[i], *S[i], P, &Zq[(size_t)i * 3916], &Zl[(size_t)i * 12936]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nb, 512, 3916, 1.0f, Zq.data(), 3916, P.Pq.data(), 512, 0.0f, A.data(), 512);
    for (int i = 0; i < nb; ++i) { float* a = &A[(size_t)i * 512]; l2n(a, 512); for (int c = 0; c < 512; ++c) F[(size_t)i * 1024 + 512 + c] = 0.70f * a[c]; }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nb, 512, 12936, 1.0f, Zl.data(), 12936, P.Pl.data(), 512, 0.0f, A.data(), 512);
    for (int i = 0; i < nb; ++i) { float* a = &A[(size_t)i * 512]; l2n(a, 512); memcpy(&F[(size_t)i * 1024], a, 512 * 4); }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nb, 512, 1024, 1.0f, F.data(), 1024, P.Pf.data(), 512, 0.0f, out, 512);
    for (int i = 0; i < nb; ++i) { float* o = out + (size_t)i * 512; if (ok[i]) l2n(o, 512); else std::fill(o, o + 512, 0.0f); }
}
static void domain_vector(const vector<float>& X55, const vector<int>& seg, const Proj& P, float* out) {
    domain_vectors({&X55}, {&seg}, P, out);
}

// Segment breaks: the positions i >= 1 that start a new segment, ascending. The reference parser breaks
// at every chain change and wherever CA-CA is outside (2.5, 4.5) A; with no chain information only the
// distance rule is available.
static vector<uint32_t> breaks_from_ca(const vector<float>& ca) {
    const size_t L = ca.size() / 3; vector<uint32_t> b;
    for (size_t i = 1; i < L; ++i) {
        double dx = (double)ca[3 * i] - ca[3 * i - 3], dy = (double)ca[3 * i + 1] - ca[3 * i - 2], dz = (double)ca[3 * i + 2] - ca[3 * i - 1];
        double d = std::sqrt(dx * dx + dy * dy + dz * dz); if (!(d > 2.5 && d < 4.5)) b.push_back((uint32_t)i);
    }
    return b;
}
static vector<int> seg_from_breaks(size_t L, const vector<uint32_t>& brk) {
    vector<int> s(L, 1); size_t b = 0;
    for (size_t i = 1; i < L; ++i) { s[i] = s[i - 1]; if (b < brk.size() && brk[b] == i) { ++s[i]; ++b; } }
    return s;
}

// ----------------------------------------------------------------------------- zerop raw set writer
static string clean_seq(const string& s);
struct Rec { string name, seq; vector<float> ca; vector<int> seg; };   // ca row-major L x 3
static void write_raw_set(const string& prefix, const vector<Rec>& recs, const vector<vector<float>>& feats, const vector<vector<float>>& vecs) {
    FILE* fc = fopen((prefix + ".coords.bin").c_str(), "wb"); FILE* ff = fopen((prefix + ".feat.bin").c_str(), "wb");
    FILE* ft = fopen((prefix + ".tier0.bin").c_str(), "wb"); FILE* fn = fopen((prefix + ".names.txt").c_str(), "wb");
    if (!fc || !ff || !ft || !fn) die("cannot write raw set " + prefix);
    int32_t n = (int32_t)recs.size(); fwrite(&n, 4, 1, fc);
    for (size_t e = 0; e < recs.size(); ++e) {
        const Rec& r = recs[e]; int32_t k = (int32_t)r.name.size(), L = (int32_t)r.seq.size();
        fwrite(&k, 4, 1, fc); fwrite(r.name.data(), 1, k, fc); fwrite(&L, 4, 1, fc);
        for (int a = 0; a < 3; ++a) for (int i = 0; i < L; ++i) fwrite(&r.ca[3 * i + a], 4, 1, fc);
        { string cs = clean_seq(r.seq); fwrite(cs.data(), 1, L, fc); } string pad(L, 'A'); fwrite(pad.data(), 1, L, fc);
        fwrite(feats[e].data(), 4, feats[e].size(), ff); fwrite(vecs[e].data(), 4, T0, ft);
        fprintf(fn, "%s\n", r.name.c_str());
    }
    fclose(fc); fclose(ff); fclose(ft); fclose(fn);
}
static string clean_seq(const string& s) { string o(s); for (char& c : o) if (!strchr(B62, c) || c == 0) c = 'A'; return o; }

// ----------------------------------------------------------------------------- Foldseek DB access
struct FsDb {
    vector<std::pair<uint32_t, Idx>> ia, ic, ih; Map *A, *C, *H;
    explicit FsDb(const string& db) : ia(read_index(db + ".index")), ic(read_index(db + "_ca.index")), ih(read_index(db + "_h.index")), A(new Map(db)), C(new Map(db + "_ca")), H(new Map(db + "_h")) {
        if (ia.size() != ic.size() || ia.size() != ih.size()) die("index sizes differ");
        for (size_t i = 0; i < ia.size(); ++i) if (ia[i].first != ic[i].first || ia[i].first != ih[i].first) die("index keys differ");
    }
    ~FsDb() { delete A; delete C; delete H; }
    bool get(size_t i, string& name, string& seq, vector<int64_t>& milli, bool* offgrid) const {
        const Idx& a = ia[i].second; const Idx& c = ic[i].second; const Idx& h = ih[i].second;
        auto in = [](const Idx& x, const Map* m) { return x.len >= 1 && x.off <= m->n && x.len <= m->n - x.off; };
        if (!in(a, A) || !in(c, C) || !in(h, H)) die("Foldseek DB entry " + std::to_string(ia[i].first) + ": index points outside the data file");
        seq.assign((const char*)A->p + a.off, a.len - 1); while (!seq.empty() && (seq.back() == '\n' || seq.back() == 0)) seq.pop_back();
        string hd((const char*)H->p + h.off, h.len - 1); name = hd.substr(0, hd.find_first_of(" \t\n"));
        if (name.size() > MAXL) die("Foldseek DB entry " + std::to_string(ia[i].first) + ": name longer than 65535 bytes");
        if (seq.size() > MAXL) return false;   // 0PDBv4 cannot hold it
        return decode_ca_milli(C->p + c.off, c.len - 1, (int)seq.size(), milli, offgrid);
    }
};
// (float)((double)i / 1000.0), as zerop_ca_d16.h
static void milli_to_rows(const vector<int64_t>& m, int L, vector<float>& ca) { ca.resize(3 * (size_t)L); for (int a = 0; a < 3; ++a) for (int i = 0; i < L; ++i) ca[3 * i + a] = (float)((double)m[(size_t)a * L + i] / 1000.0); }

// ----------------------------------------------------------------------------- rANS
// rans_put / rans_adv follow the byte-wise rANS coder of ryg_rans (Fabian Giesen, public domain / CC0,
// https://github.com/rygorous/ryg_rans); see THIRD_PARTY_LICENSES.md.
static constexpr uint32_t RANS_L = 1u << 23, SB = 16;
static inline void rans_put(uint32_t& x, uint8_t*& ptr, uint32_t start, uint32_t freq) {
    uint32_t x_max = ((RANS_L >> SB) << 8) * freq;
    while (x >= x_max) { *--ptr = (uint8_t)(x & 0xff); x >>= 8; }
    x = ((x / freq) << SB) + (x % freq) + start;
}
static inline void rans_adv(uint32_t& x, const uint8_t*& ptr, const uint8_t* end, uint32_t start, uint32_t freq) {
    x = freq * (x >> SB) + (x & ((1u << SB) - 1)) - start;
    while (x < RANS_L) { if (ptr == end) die("corrupt frame (rANS stream ends early)"); x = (x << 8) | *ptr++; }
}

// Static model over integer values lo .. lo+nsym-2; symbol nsym-1 is the escape (value stored raw).
struct Model {
    int32_t lo = 0; uint32_t nsym = 0; vector<uint32_t> freq, cum; vector<uint16_t> slot;
    void from_counts(int32_t lo_, const vector<uint64_t>& cnt /* nsym, last = escapes */) {
        lo = lo_; nsym = (uint32_t)cnt.size(); freq.assign(nsym, 0); uint64_t tot = 0;
        vector<uint64_t> c(cnt); if (!c.back()) c.back() = 1; for (auto v : c) tot += v;
        int64_t sum = 0; for (uint32_t i = 0; i < nsym; ++i) { if (c[i]) freq[i] = std::max<uint32_t>(1, (uint32_t)((double)c[i] * (1u << SB) / tot)); sum += freq[i]; }
        int64_t diff = (int64_t)(1u << SB) - sum; vector<uint32_t> ord(nsym); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return freq[a] > freq[b]; });
        for (size_t k = 0; diff != 0; k = (k + 1) % nsym) {
            uint32_t i = ord[k]; if (!freq[i]) { k = nsym - 1; continue; }
            if (diff > 0) { freq[i] += (uint32_t)diff; diff = 0; } else { uint32_t t = (uint32_t)std::min<int64_t>(-diff, freq[i] - 1); freq[i] -= t; diff += t; }
        }
        finalize();
    }
    void finalize() {
        cum.assign(nsym + 1, 0); for (uint32_t i = 0; i < nsym; ++i) cum[i + 1] = cum[i] + freq[i];
        if (cum[nsym] != (1u << SB)) die("model normalization");
        slot.resize(1u << SB); for (uint32_t i = 0; i < nsym; ++i) for (uint32_t s = cum[i]; s < cum[i + 1]; ++s) slot[s] = (uint16_t)i;
    }
    uint32_t idx(int64_t v) const { int64_t i = v - lo; return (i >= 0 && i < (int64_t)nsym - 1 && freq[i]) ? (uint32_t)i : nsym - 1; }
    void save(FILE* f) const { fwrite(&lo, 4, 1, f); fwrite(&nsym, 4, 1, f); fwrite(freq.data(), 4, nsym, f); }
    void load(std::ifstream& f, int32_t want_lo, uint32_t want_nsym) {
        read_exact(f, &lo, 1, "zmod"); read_exact(f, &nsym, 1, "zmod"); if (lo != want_lo || nsym != want_nsym) die("corrupt zmod (model shape)");
        freq.resize(nsym); read_exact(f, freq.data(), nsym, "zmod"); for (uint32_t v : freq) if (v > (1u << SB)) die("corrupt zmod (frequency)");
        finalize();
    }
};
struct Models { Model U, R, A, AA; };   // off-axis steps, bond-length residual, axis/sign, amino acid bytes
static const int32_t U_LO = -4000, U_N = 8001, R_LO = -512, R_N = 1024;

// Step d (milli-A) -> axis/sign s, the two other components (u, v in axis order), residual of the
// largest component against the 3.8 A virtual-bond prediction.
static inline void step_split(const int64_t d[3], int& s, int64_t& u, int64_t& v, int64_t& res) {
    int big = 0; if (std::llabs(d[1]) > std::llabs(d[big])) big = 1; if (std::llabs(d[2]) > std::llabs(d[big])) big = 2;
    int a = (big + 1) % 3, b = (big + 2) % 3; if (a > b) std::swap(a, b);
    u = d[a]; v = d[b]; double p2 = 3800.0 * 3800.0 - (double)u * u - (double)v * v;
    int64_t pred = llround(std::sqrt(std::max(p2, 0.0))); res = std::llabs(d[big]) - pred; s = big * 2 + (d[big] < 0);
}
static inline void step_join(int s, int64_t u, int64_t v, int64_t res, int64_t d[3]) {
    int big = s / 2, a = (big + 1) % 3, b = (big + 2) % 3; if (a > b) std::swap(a, b);
    double p2 = 3800.0 * 3800.0 - (double)u * u - (double)v * v; int64_t pred = llround(std::sqrt(std::max(p2, 0.0)));
    int64_t w = pred + res; d[a] = u; d[b] = v; d[big] = (s & 1) ? -w : w;
}

struct Raw { string name, seq; vector<int64_t> mi; vector<uint32_t> brk; };   // mi: 3*L axis-major milli-A; brk: segment breaks
static void count_entry(const Raw& r, vector<uint64_t>& cu, vector<uint64_t>& cr, vector<uint64_t>& ca, vector<uint64_t>& caa) {
    const size_t L = r.seq.size();
    for (unsigned char c : r.seq) ++caa[c];
    for (size_t i = 1; i < L; ++i) {
        int64_t d[3] = {r.mi[i] - r.mi[i - 1], r.mi[L + i] - r.mi[L + i - 1], r.mi[2 * L + i] - r.mi[2 * L + i - 1]};
        int s; int64_t u, v, res; step_split(d, s, u, v, res); ++ca[s];
        for (int64_t x : {u, v}) { int64_t k = x - U_LO; if (k >= 0 && k < U_N) ++cu[k]; else ++cu[U_N]; }
        int64_t k = res - R_LO; if (k >= 0 && k < R_N) ++cr[k]; else ++cr[R_N];
    }
}

// Frame (before zstd): u32 m | per entry u32 L, u16 namelen, name, i32 start[3], u16 nbreak, u16 break[] |
//                      u32 nesc, i64 esc[] | u32 nbytes, rANS bytes
static void encode_frame(const Models& M, const vector<const Raw*>& es, vector<uint8_t>& out) {
    auto put = [&](const void* p, size_t k) { const uint8_t* c = (const uint8_t*)p; out.insert(out.end(), c, c + k); };
    uint32_t m = (uint32_t)es.size(); put(&m, 4);
    struct Sym { const Model* md; uint32_t i; }; vector<Sym> syms; vector<int64_t> esc;
    auto emit = [&](const Model& md, int64_t v) { uint32_t i = md.idx(v); syms.push_back({&md, i}); if (i == md.nsym - 1) esc.push_back(v); };
    for (const Raw* r : es) {
        uint32_t L = (uint32_t)r->seq.size(); uint16_t nl = (uint16_t)r->name.size(); put(&L, 4); put(&nl, 2); put(r->name.data(), nl);
        int32_t st[3] = {0, 0, 0}; for (int a = 0; a < 3; ++a) if (L) st[a] = (int32_t)r->mi[(size_t)a * L]; put(st, 12);
        uint16_t nbk = (uint16_t)r->brk.size(); put(&nbk, 2); for (uint32_t b : r->brk) { uint16_t b16 = (uint16_t)b; put(&b16, 2); }
        for (unsigned char c : r->seq) emit(M.AA, c);
        for (size_t i = 1; i < L; ++i) {
            int64_t d[3] = {r->mi[i] - r->mi[i - 1], r->mi[L + i] - r->mi[L + i - 1], r->mi[2 * L + i] - r->mi[2 * L + i - 1]};
            int s; int64_t u, v, res; step_split(d, s, u, v, res); emit(M.A, s); emit(M.U, u); emit(M.U, v); emit(M.R, res);
        }
    }
    uint32_t ne = (uint32_t)esc.size(); put(&ne, 4); put(esc.data(), 8 * esc.size());
    vector<uint8_t> buf(16 + 4 * syms.size()); uint8_t* end = buf.data() + buf.size(); uint8_t* ptr = end; uint32_t x = RANS_L;
    for (size_t k = syms.size(); k-- > 0;) { const Model& md = *syms[k].md; uint32_t i = syms[k].i; rans_put(x, ptr, md.cum[i], md.freq[i]); }
    ptr -= 4; ptr[0] = x; ptr[1] = x >> 8; ptr[2] = x >> 16; ptr[3] = x >> 24;
    uint32_t nb = (uint32_t)(end - ptr); put(&nb, 4); put(ptr, nb);
}
static void decode_frame(const Models& M, const uint8_t* p, size_t len, uint32_t expect, vector<Rec>& recs) {
    Cur c{p, p + len, "frame"};
    const uint32_t m = c.get<uint32_t>(); if (m != expect) die("corrupt frame (entry count)");
    recs.assign(m, Rec()); vector<uint32_t> Ls(m); vector<std::array<int32_t, 3>> st(m); vector<uint32_t> brk;
    for (uint32_t e = 0; e < m; ++e) {
        Ls[e] = c.get<uint32_t>(); if (Ls[e] > MAXL) die("corrupt frame (entry length)");
        const uint16_t nl = c.get<uint16_t>(); recs[e].name.assign((const char*)c.take(nl), nl); memcpy(st[e].data(), c.take(12), 12);
        brk.resize(c.get<uint16_t>()); uint32_t prev = 0;
        for (uint32_t& b : brk) { b = c.get<uint16_t>(); if (b <= prev || b >= Ls[e]) die("corrupt frame (segment breaks)"); prev = b; }
        recs[e].seg = seg_from_breaks(Ls[e], brk);
    }
    const uint32_t ne = c.get<uint32_t>(); const uint8_t* esc = c.take(8 * (size_t)ne); size_t ke = 0;
    const uint32_t nb = c.get<uint32_t>(); if (nb < 4) die("corrupt frame (rANS stream)");
    const uint8_t* ptr = c.take(nb); const uint8_t* end = ptr + nb; if (c.p != c.e) die("corrupt frame (trailing bytes)");
    uint32_t x = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | ((uint32_t)ptr[3] << 24); ptr += 4;
    auto get = [&](const Model& md, int64_t lo, int64_t hi) -> int64_t {
        uint32_t i = md.slot[x & ((1u << SB) - 1)]; rans_adv(x, ptr, end, md.cum[i], md.freq[i]); int64_t v;
        if (i == md.nsym - 1) { if (ke >= ne) die("corrupt frame (escape count)"); memcpy(&v, esc + 8 * ke++, 8); } else v = (int64_t)md.lo + i;
        if (v < lo || v > hi) die("corrupt frame (value out of range)");
        return v;
    };
    for (uint32_t e = 0; e < m; ++e) {
        const uint32_t L = Ls[e]; Rec& r = recs[e]; r.seq.resize(L); for (uint32_t i = 0; i < L; ++i) r.seq[i] = (char)get(M.AA, 0, 255);
        r.ca.assign(3 * (size_t)L, 0.0f); int64_t c3[3] = {st[e][0], st[e][1], st[e][2]};
        for (uint32_t i = 0; i < L; ++i) {
            if (i) {
                int s = (int)get(M.A, 0, 5); int64_t u = get(M.U, -STEP_MAX, STEP_MAX), v = get(M.U, -STEP_MAX, STEP_MAX), res = get(M.R, -STEP_MAX, STEP_MAX), d[3];
                step_join(s, u, v, res, d);
                for (int a = 0; a < 3; ++a) { c3[a] += d[a]; if (c3[a] > MILLI_MAX || c3[a] < -MILLI_MAX) die("corrupt frame (coordinate out of range)"); }
            }
            for (int a = 0; a < 3; ++a) r.ca[3 * i + a] = (float)((double)c3[a] / 1000.0);
        }
    }
    // a complete rANS stream ends in the encoder's start state with every byte and escape consumed
    if (x != RANS_L || ptr != end || ke != ne) die("corrupt frame (rANS stream does not close)");
}

// ----------------------------------------------------------------------------- compact store files
//   OUT.zf    zstd frames (dictionary OUT.zdict, content checksum) of G rANS-coded entries ; OUT.zmod  rANS models
//   OUT.zoff  "ZC0P0004" u32 n, u32 G, u32 nf, u64 off[nf+1]
//   OUT.sq8   n x 512 u8 ; OUT.sq8p  float vmin[512], vdiff[512]
//   OUT.sq8x  entries with a value outside the SQ8 range: records of u32 id, float32 vec[512], ascending id
static const char ZOFF_MAGIC[9] = "ZC0P0004";
static constexpr uint32_t MAXG = 4096;
static constexpr size_t SQX_REC = 4 + 4 * (size_t)T0;
struct Store {
    uint32_t n = 0, G = 4, nf = 0; vector<uint64_t> off; Map* zf = nullptr; ZSTD_DDict* dd = nullptr; Models M;
    explicit Store(const string& out) {
        std::ifstream f(out + ".zoff", std::ios::binary); if (!f) die("cannot open " + out + ".zoff");
        char mg[8]; read_exact(f, mg, 8, "zoff");
        if (memcmp(mg, ZOFF_MAGIC, 8)) die(memcmp(mg, "ZC0P000", 7) ? "bad zoff magic" : "store was written by an older zerop_compact; rebuild it");
        read_exact(f, &n, 1, "zoff"); read_exact(f, &G, 1, "zoff"); read_exact(f, &nf, 1, "zoff");
        if (G < 1 || G > MAXG || n > UINT32_MAX - MAXG || nf != (n + G - 1) / G || file_size(out + ".zoff") != 20 + 8 * ((uint64_t)nf + 1)) die("corrupt zoff header");
        off.resize((size_t)nf + 1); read_exact(f, off.data(), off.size(), "zoff");
        zf = new Map(out + ".zf");
        if (off[0] != 0 || off[nf] != zf->n) die("corrupt zoff (offsets do not cover " + out + ".zf)");
        for (uint32_t i = 0; i < nf; ++i) if (off[i] > off[i + 1]) die("corrupt zoff (offsets not ascending)");
        Map d(out + ".zdict"); dd = ZSTD_createDDict(d.p, d.n); if (!dd) die("cannot load " + out + ".zdict");
        std::ifstream fm(out + ".zmod", std::ios::binary); if (!fm) die("cannot open " + out + ".zmod");
        M.U.load(fm, U_LO, U_N + 1); M.R.load(fm, R_LO, R_N + 1); M.A.load(fm, 0, 7); M.AA.load(fm, 0, 257);
    }
    ~Store() { delete zf; ZSTD_freeDDict(dd); }
    void frame(uint32_t fi, ZSTD_DCtx* dc, vector<uint8_t>& buf, vector<Rec>& recs) const {
        if (fi >= nf) die("frame id out of range");
        const uint8_t* src = zf->p + off[fi]; size_t cs = off[fi + 1] - off[fi];
        unsigned long long raw = ZSTD_getFrameContentSize(src, cs);
        // an entry needs under 4 MiB before zstd even if every symbol is an escape
        if (raw == ZSTD_CONTENTSIZE_ERROR || raw == ZSTD_CONTENTSIZE_UNKNOWN || raw > (unsigned long long)G * (4u << 20)) die("corrupt zstd frame");
        buf.resize(raw); size_t got = ZSTD_decompress_usingDDict(dc, buf.data(), raw, src, cs, dd); if (ZSTD_isError(got) || got != raw) die("corrupt zstd frame");
        decode_frame(M, buf.data(), raw, (uint32_t)std::min<uint64_t>(G, (uint64_t)n - (uint64_t)fi * G), recs);
    }
};

static void featurize_batch(const vector<Rec>& recs, size_t b, size_t e, const Proj& P, vector<vector<float>>& feats, float* vecs /*(e-b)*512*/) {
    vector<vector<int>> segs(e - b); vector<const vector<float>*> X; vector<const vector<int>*> S;
    for (size_t i = b; i < e; ++i) { segs[i - b] = recs[i].seg; featurize(recs[i].ca, segs[i - b], feats[i]); X.push_back(&feats[i]); S.push_back(&segs[i - b]); }
    domain_vectors(X, S, P, vecs);
}

struct SQ8 { vector<float> vmin, vdiff; };
// Returns the number of dimensions whose value lies outside the sampled range. Such an entry does not
// satisfy the SQ8 error bound; build keeps its float vector in OUT.sq8x and stage1 scores it exactly.
static int sq8_encode(const SQ8& q, const float* x, uint8_t* c) {
    int clip = 0;
    for (int d = 0; d < T0; ++d) {
        if (!(q.vdiff[d] > 0.0f)) { c[d] = 0; clip += !(x[d] == q.vmin[d]); continue; }   // constant dimension in the sample
        float t = std::nearbyint((x[d] - q.vmin[d]) / q.vdiff[d] * 255.0f);
        if (!(t >= 0.0f && t <= 255.0f)) { ++clip; t = t > 255.0f ? 255.0f : 0.0f; }
        c[d] = (uint8_t)t;
    }
    return clip;
}

// ----------------------------------------------------------------------------- commands
static string arg_after(int argc, char** argv, const string& k, const string& def) { for (int i = 1; i + 1 < argc; ++i) if (k == argv[i]) return argv[i + 1]; return def; }
static const size_t CH = 64;   // entries per featurize/SGEMM batch
static bool g_gpu = false;
#ifdef ZEROP_COMPACT_CUDA
bool zc_gpu_available();
void zc_gpu_init(const float* P48, const float* Pq, const float* Pl, const float* Pf);
void zc_gpu_featurize_pool(int n, const int64_t* off, const float* ca, const int* seg, const double* null20, float* feat, float* vec);
void zc_gpu_sq8_scores(const uint8_t* codes, size_t m, const float* qs, size_t g, float* out, bool new_chunk);
#endif
// feats[i] (L x 55) and V (n x 512) for recs; CPU (OpenMP + BLAS) or CUDA.
static void featurize_all(const vector<Rec>& recs, const Proj& P, vector<vector<float>>& feats, float* V) {
    const size_t n = recs.size(); feats.resize(n);
#ifdef ZEROP_COMPACT_CUDA
    if (g_gpu) {
        zc_gpu_init(P.P48.data(), P.Pq.data(), P.Pl.data(), P.Pf.data());
        vector<int64_t> off(n + 1, 0); for (size_t i = 0; i < n; ++i) off[i + 1] = off[i] + (int64_t)recs[i].seq.size();
        vector<float> ca(3 * (size_t)off[n]); vector<int> seg(off[n]); vector<double> nul(20 * n); vector<float> F((size_t)off[n] * DIM);
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 0; i < n; ++i) {
            memcpy(&ca[3 * (size_t)off[i]], recs[i].ca.data(), recs[i].ca.size() * 4);
            std::copy(recs[i].seg.begin(), recs[i].seg.end(), seg.begin() + off[i]);
            NullMoments m = null_moments((int)recs[i].seq.size()); memcpy(&nul[20 * i], m.mu, 80); memcpy(&nul[20 * i + 10], m.sd, 80);
        }
        zc_gpu_featurize_pool((int)n, off.data(), ca.data(), seg.data(), nul.data(), F.data(), V);
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 0; i < n; ++i) feats[i].assign(F.begin() + off[i] * DIM, F.begin() + off[i + 1] * DIM);
        return;
    }
#endif
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < n; b += CH) featurize_batch(recs, b, std::min(n, b + CH), P, feats, &V[b * T0]);
}

// zerop coords.bin: i32 n | per entry: i32 namelen, name, i32 L, float32 x[L], y[L], z[L], seq[L], pad[L]
struct CoordsEntry { string name, seq; vector<float> soa; };
static vector<CoordsEntry> read_coords_bin(const string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) die("cannot open " + path);
    int32_t n; read_exact(f, &n, 1, path); if (n < 0 || (uint64_t)n > file_size(path) / 8) die("corrupt coords.bin header in " + path);
    vector<CoordsEntry> v(n); string pad;
    for (int e = 0; e < n; ++e) {
        int32_t k, L; read_exact(f, &k, 1, path); if (k < 0 || (uint32_t)k > MAXL) die("corrupt coords.bin (name length) in " + path);
        v[e].name.resize(k); read_exact(f, &v[e].name[0], k, path); read_exact(f, &L, 1, path);
        if (L < 0 || (uint32_t)L > MAXL) die("entry " + v[e].name + ": length " + std::to_string(L) + " is outside 0..65535");
        v[e].soa.resize(3 * (size_t)L); read_exact(f, v[e].soa.data(), v[e].soa.size(), path);
        v[e].seq.resize(L); read_exact(f, &v[e].seq[0], L, path); pad.resize(L); read_exact(f, &pad[0], L, path);
    }
    return v;
}
// --seg: int32 segment id per residue, entries concatenated in coords.bin order. Only the positions
// where the id changes are used (the reference parser numbers segments in order).
static vector<vector<uint32_t>> read_seg_breaks(const string& path, const vector<CoordsEntry>& es) {
    Map m(path); uint64_t tot = 0; for (auto& e : es) tot += e.seq.size();
    if (m.n != 4 * tot) die("--seg " + path + ": expected " + std::to_string(4 * tot) + " bytes (int32 per residue), found " + std::to_string(m.n));
    vector<vector<uint32_t>> out(es.size()); const uint8_t* p = m.p;
    for (size_t i = 0; i < es.size(); ++i) {
        int32_t prev = 0;
        for (size_t j = 0; j < es[i].seq.size(); ++j, p += 4) { int32_t sg; memcpy(&sg, p, 4); if (j && sg != prev) out[i].push_back((uint32_t)j); prev = sg; }
    }
    return out;
}
static void note_no_seg(const char* cmd) {
    fprintf(stderr, "%s: no --seg given; segment breaks come from CA-CA distance only (a chain change at bond distance is not seen)\n", cmd);
}

static int cmd_feat_set(int argc, char** argv) {
    const string coords = argv[2], proj = argv[3], out = argv[4], segf = arg_after(argc, argv, "--seg", "");
    Proj P = load_proj(proj); vector<CoordsEntry> ce = read_coords_bin(coords); const int n = (int)ce.size();
    vector<vector<uint32_t>> brk; if (!segf.empty()) brk = read_seg_breaks(segf, ce); else note_no_seg("feat-set");
    vector<Rec> recs(n);
    for (int e = 0; e < n; ++e) {
        Rec& r = recs[e]; const size_t L = ce[e].seq.size(); r.name = std::move(ce[e].name); r.seq = std::move(ce[e].seq);
        r.ca.resize(3 * L); for (int a = 0; a < 3; ++a) for (size_t i = 0; i < L; ++i) r.ca[3 * i + a] = ce[e].soa[(size_t)a * L + i];
        r.seg = seg_from_breaks(L, segf.empty() ? breaks_from_ca(r.ca) : brk[e]);
    }
    vector<vector<float>> feats(n), vecs(n, vector<float>(T0)); vector<float> V((size_t)n * T0);
    double t0 = omp_get_wtime(); size_t res = 0; for (auto& r : recs) res += r.seq.size();
    featurize_all(recs, P, feats, V.data());
    double dt = omp_get_wtime() - t0;
    for (int e = 0; e < n; ++e) memcpy(vecs[e].data(), &V[(size_t)e * T0], T0 * 4);
    fprintf(stderr, "feat-set: %d entries %zu residues %.2fs (%.0f res/s, %s)\n", n, res, dt, res / dt, g_gpu ? "GPU" : (std::to_string(omp_get_max_threads()) + " threads").c_str());
    write_raw_set(out, recs, feats, vecs); return 0;
}

// zerop coords.bin -> Raw entries. Coordinates must be finite, fit int32 milli-Angstrom and lie on the
// 0.001 A grid (PDB/mmCIF input does); anything else cannot be stored losslessly and is refused.
static vector<Raw> read_coords_raw(const string& path, const string& segf) {
    vector<CoordsEntry> ce = read_coords_bin(path); vector<vector<uint32_t>> brk;
    if (!segf.empty()) brk = read_seg_breaks(segf, ce); else note_no_seg("build");
    vector<Raw> v(ce.size());
    for (size_t e = 0; e < ce.size(); ++e) {
        Raw& r = v[e]; const vector<float>& soa = ce[e].soa; r.name = std::move(ce[e].name); r.seq = std::move(ce[e].seq); r.mi.resize(soa.size());
        for (size_t t = 0; t < soa.size(); ++t) {
            if (!std::isfinite(soa[t]) || std::fabs((double)soa[t]) * 1000.0 > (double)MILLI_MAX) die("entry " + r.name + ": a coordinate is not finite or is outside +-2147483 A");
            int64_t m = llround((double)soa[t] * 1000.0); r.mi[t] = m;
            if ((float)((double)m / 1000.0) != soa[t]) die("entry " + r.name + ": coordinates are not on the 0.001 A grid; the store is lossless only for such input");
        }
        if (!segf.empty()) r.brk = std::move(brk[e]);
        else { vector<float> rows; milli_to_rows(r.mi, (int)r.seq.size(), rows); r.brk = breaks_from_ca(rows); }
    }
    return v;
}
static Rec rec_from_raw(const Raw& r) {
    Rec x; x.name = r.name; x.seq = r.seq; milli_to_rows(r.mi, (int)r.seq.size(), x.ca); x.seg = seg_from_breaks(r.seq.size(), r.brk); return x;
}
static FILE* open_w(const string& path) { FILE* f = fopen(path.c_str(), "wb"); if (!f) die("cannot write " + path); return f; }
static void close_w(FILE* f, const string& path) { bool bad = ferror(f); bad |= fclose(f) != 0; if (bad) die("write error on " + path); }

static int cmd_build(int argc, char** argv) {
    const string db = argv[2], proj = argv[3], out = argv[4], segf = arg_after(argc, argv, "--seg", "");
    const uint32_t G = (uint32_t)std::stoul(arg_after(argc, argv, "--group", "4")); if (G < 1 || G > MAXG) die("--group must be 1..4096");
    const int lvl = std::stoi(arg_after(argc, argv, "--level", "19"));
    const size_t dict_kb = std::stoul(arg_after(argc, argv, "--dict-kb", "32"));
    const size_t sample_frames = std::stoul(arg_after(argc, argv, "--sample-frames", "4096")); if (sample_frames < 1) die("--sample-frames must be at least 1");
    Proj P = load_proj(proj);
    const string vec_out = arg_after(argc, argv, "--vec-out", "");   // optional: fp16 512-D Stage-1 vectors, entry order
    const bool coords_in = db.size() > 4 && db.compare(db.size() - 4, 4, ".bin") == 0;
    FsDb* F = nullptr; vector<Raw> craw; vector<size_t> sel; size_t ntot;
    if (coords_in) { craw = read_coords_raw(db, segf); ntot = craw.size(); }
    else { if (!segf.empty()) die("--seg needs a coords.bin source"); F = new FsDb(db); ntot = F->ia.size(); }
    string keys = arg_after(argc, argv, "--keys", "");
    if (!keys.empty()) { if (!F) die("--keys needs a Foldseek DB"); std::unordered_set<uint32_t> ks; std::ifstream kf(keys); if (!kf) die("cannot open " + keys); uint32_t k; while (kf >> k) ks.insert(k); for (size_t i = 0; i < ntot; ++i) if (ks.count(F->ia[i].first)) sel.push_back(i); }
    else { size_t lim = std::stoull(arg_after(argc, argv, "--limit", "0")); size_t n = lim ? std::min(lim, ntot) : ntot; sel.resize(n); std::iota(sel.begin(), sel.end(), 0); }
    if (sel.size() > UINT32_MAX - MAXG) die("too many entries for one store");
    const uint32_t n = (uint32_t)sel.size(), nf = (n + G - 1) / G; double t0 = omp_get_wtime();
    // false: the entry cannot be stored (unknown _ca layout, non-finite or out-of-range coordinate, more
    // than 65535 residues); it is kept as an empty entry so ids stay aligned with the source.
    auto fetch = [&](uint32_t e, Raw& r, bool* offgrid) -> bool {
        if (!F) { r = craw[sel[e]]; return true; }
        if (!F->get(sel[e], r.name, r.seq, r.mi, offgrid)) { r.seq.clear(); r.mi.clear(); r.brk.clear(); return false; }
        vector<float> rows; milli_to_rows(r.mi, (int)r.seq.size(), rows); r.brk = breaks_from_ca(rows); return true;
    };
    // pass 0: sample frames -> rANS models, zstd dictionary, SQ8 ranges
    const uint32_t ns = (uint32_t)std::min<size_t>(nf, sample_frames); vector<vector<Raw>> sraw(ns);
    for (uint32_t s = 0; s < ns; ++s) { uint32_t fi = (uint32_t)((uint64_t)s * nf / ns); for (uint32_t e = fi * G; e < std::min(n, fi * G + G); ++e) { Raw r; fetch(e, r, nullptr); sraw[s].push_back(std::move(r)); } }
    Models M; { vector<uint64_t> cu(U_N + 1, 0), cr(R_N + 1, 0), ca(7, 0), caa(257, 0);
        for (auto& fr : sraw) for (auto& r : fr) count_entry(r, cu, cr, ca, caa);
        for (auto* c : {&cu, &cr}) for (auto& v : *c) if (v) ++v;   // keep every seen value cheap
        M.U.from_counts(U_LO, cu); M.R.from_counts(R_LO, cr); M.A.from_counts(0, ca); M.AA.from_counts(0, caa); }
    vector<uint8_t> dict(dict_kb * 1024);
    { vector<uint8_t> cat; vector<size_t> sz;
      for (auto& fr : sraw) { vector<const Raw*> es; for (auto& r : fr) es.push_back(&r); vector<uint8_t> b; encode_frame(M, es, b); cat.insert(cat.end(), b.begin(), b.end()); sz.push_back(b.size()); }
      size_t ds = ZDICT_trainFromBuffer(dict.data(), dict.size(), cat.data(), sz.data(), (unsigned)sz.size());
      if (ZDICT_isError(ds)) { fprintf(stderr, "build: no zstd dictionary (%s); small galleries compress without one\n", ZDICT_getErrorName(ds)); ds = 0; }
      dict.resize(ds); }
    SQ8 Q; Q.vmin.assign(T0, 0.0f); Q.vdiff.assign(T0, 0.0f);
    { vector<Rec> srecs; for (auto& fr : sraw) for (auto& r : fr) srecs.push_back(rec_from_raw(r));
      vector<vector<float>> fe(srecs.size()); vector<float> V(srecs.size() * T0);
#pragma omp parallel for schedule(dynamic, 1)
      for (size_t b = 0; b < srecs.size(); b += CH) featurize_batch(srecs, b, std::min(srecs.size(), b + CH), P, fe, &V[b * T0]);
      if (!srecs.empty()) {
          vector<float> vmin(T0, 1e30f), vmax(T0, -1e30f);
          for (size_t i = 0; i < srecs.size(); ++i) for (int d = 0; d < T0; ++d) { vmin[d] = std::min(vmin[d], V[i * T0 + d]); vmax[d] = std::max(vmax[d], V[i * T0 + d]); }
          for (int d = 0; d < T0; ++d) { float r = vmax[d] - vmin[d]; Q.vmin[d] = vmin[d] - 0.02f * r; Q.vdiff[d] = 1.04f * r; }
      } }
    sraw.clear();
    fprintf(stderr, "build: models + dictionary (%zu B) + SQ8 ranges from %u sample frames (%.1fs)\n", dict.size(), ns, omp_get_wtime() - t0);
    ZSTD_CDict* cd = ZSTD_createCDict(dict.data(), dict.size(), lvl); if (!cd) die("cannot create the zstd dictionary");
    FILE* fz = open_w(out + ".zf"); FILE* fq = open_w(out + ".sq8"); FILE* fx = open_w(out + ".sq8x");
    FILE* fv = vec_out.empty() ? nullptr : open_w(vec_out);
    vector<uint64_t> off(nf + 1, 0); uint64_t pos = 0; size_t res = 0, bad = 0, clipped = 0, offg = 0; uint64_t rans_bytes = 0;
    const uint32_t SB_ = 65536;   // frames per super-batch (written in order)
    for (uint32_t f0 = 0; f0 < nf; f0 += SB_) {
        uint32_t f1 = std::min(nf, f0 + SB_); vector<vector<uint8_t>> frames(f1 - f0);
        uint32_t e0 = f0 * G, e1 = std::min(n, f1 * G); vector<uint8_t> codes((size_t)(e1 - e0) * T0);
        vector<_Float16> vh(fv ? (size_t)(e1 - e0) * T0 : 0);
        const uint32_t FPC = (uint32_t)std::max<size_t>(1, CH / G);
        vector<Rec> sb_recs(g_gpu ? e1 - e0 : 0);
        vector<std::pair<uint32_t, vector<float>>> clips;   // entries outside the SQ8 range: id, float vector
#pragma omp parallel reduction(+ : res, bad, rans_bytes, clipped, offg)
        {
            // every frame carries the zstd content checksum, so a damaged frame fails to decompress
            ZSTD_CCtx* cc = ZSTD_createCCtx();
            if (!cc || ZSTD_isError(ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 1)) || ZSTD_isError(ZSTD_CCtx_refCDict(cc, cd))) die("zstd setup");
#pragma omp for schedule(dynamic, 1)
            for (uint32_t t0f = f0; t0f < f1; t0f += FPC) {
                uint32_t t1f = std::min(f1, t0f + FPC), eb = t0f * G, ee = std::min(n, t1f * G);
                vector<Raw> raws(ee - eb); vector<Rec> recs(ee - eb);
                for (uint32_t e = eb; e < ee; ++e) { Raw& r = raws[e - eb]; bool og = false; if (!fetch(e, r, &og)) ++bad; offg += og; recs[e - eb] = rec_from_raw(r); res += r.seq.size(); }
                for (uint32_t fi = t0f; fi < t1f; ++fi) {
                    vector<const Raw*> es; for (uint32_t e = fi * G; e < std::min(n, fi * G + G); ++e) es.push_back(&raws[e - eb]);
                    vector<uint8_t> raw; encode_frame(M, es, raw); rans_bytes += raw.size();
                    vector<uint8_t> z(ZSTD_compressBound(raw.size())); size_t cs = ZSTD_compress2(cc, z.data(), z.size(), raw.data(), raw.size());
                    if (ZSTD_isError(cs)) die("zstd compress"); z.resize(cs); frames[fi - f0].swap(z);
                }
                if (g_gpu) { for (size_t i = 0; i < recs.size(); ++i) sb_recs[eb - e0 + i] = std::move(recs[i]); continue; }
                vector<vector<float>> fe(recs.size()); vector<float> V(recs.size() * T0); featurize_batch(recs, 0, recs.size(), P, fe, V.data());
                if (fv) for (size_t t = 0; t < recs.size() * T0; ++t) vh[(size_t)(eb - e0) * T0 + t] = (_Float16)V[t];
                for (size_t i = 0; i < recs.size(); ++i) if (sq8_encode(Q, &V[i * T0], &codes[(size_t)(eb - e0 + i) * T0]) > 0) {
                    ++clipped;
#pragma omp critical(zc_clip)
                    clips.emplace_back(eb + (uint32_t)i, vector<float>(&V[i * T0], &V[i * T0] + T0));
                }
            }
            ZSTD_freeCCtx(cc);
        }
        if (g_gpu) {
            vector<vector<float>> fe; vector<float> V(sb_recs.size() * T0); featurize_all(sb_recs, P, fe, V.data());
            if (fv) for (size_t t = 0; t < sb_recs.size() * T0; ++t) vh[t] = (_Float16)V[t];
            for (size_t i = 0; i < sb_recs.size(); ++i) if (sq8_encode(Q, &V[i * T0], &codes[i * T0]) > 0) { ++clipped; clips.emplace_back(e0 + (uint32_t)i, vector<float>(&V[i * T0], &V[i * T0] + T0)); }
        }
        for (uint32_t fi = f0; fi < f1; ++fi) { off[fi] = pos; fwrite(frames[fi - f0].data(), 1, frames[fi - f0].size(), fz); pos += frames[fi - f0].size(); }
        fwrite(codes.data(), 1, codes.size(), fq);
        if (fv) fwrite(vh.data(), 2, vh.size(), fv);
        std::sort(clips.begin(), clips.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& c : clips) { fwrite(&c.first, 4, 1, fx); fwrite(c.second.data(), 4, T0, fx); }
        fprintf(stderr, "build: %u/%u entries, %.0fs\n", e1, n, omp_get_wtime() - t0);
    }
    if (fv) close_w(fv, vec_out);
    off[nf] = pos; close_w(fz, out + ".zf"); close_w(fq, out + ".sq8"); close_w(fx, out + ".sq8x"); ZSTD_freeCDict(cd);
    FILE* fo = open_w(out + ".zoff"); fwrite(ZOFF_MAGIC, 1, 8, fo); fwrite(&n, 4, 1, fo); fwrite(&G, 4, 1, fo); fwrite(&nf, 4, 1, fo); fwrite(off.data(), 8, (size_t)nf + 1, fo); close_w(fo, out + ".zoff");
    FILE* fd = open_w(out + ".zdict"); fwrite(dict.data(), 1, dict.size(), fd); close_w(fd, out + ".zdict");
    FILE* fm = open_w(out + ".zmod"); M.U.save(fm); M.R.save(fm); M.A.save(fm); M.AA.save(fm); close_w(fm, out + ".zmod");
    FILE* fp = open_w(out + ".sq8p"); fwrite(Q.vmin.data(), 4, T0, fp); fwrite(Q.vdiff.data(), 4, T0, fp); close_w(fp, out + ".sq8p");
    delete F;
    if (bad) fprintf(stderr, "build: WARNING %zu entries could not be stored (unknown _ca layout, non-finite or out-of-range coordinates, or more than 65535 residues); they are empty in the store\n", bad);
    if (offg) fprintf(stderr, "build: WARNING %zu entries had float coordinates off the 0.001 A grid; they were rounded to it, so the store is not lossless for them\n", offg);
    if (clipped) fprintf(stderr, "build: %zu entries lie outside the sampled SQ8 range; their float vectors are in %s.sq8x and stage1 scores them exactly\n", clipped, out.c_str());
    double dt = omp_get_wtime() - t0, R = (double)std::max<size_t>(res, 1); const double mod_b = (double)file_size(out + ".zmod"), sqx_b = (double)clipped * SQX_REC;
    fprintf(stderr, "build: %u entries %zu residues bad=%zu | frames %.3f B/res (pre-zstd %.3f) + offsets %.3f + dict/models %.4f + sq8 %.3f + sq8x %.3f = %.3f B/res | %.0fs (%.0f res/s)\n",
            n, res, bad, pos / R, rans_bytes / R, 8.0 * (nf + 1) / R, (dict.size() + mod_b) / R, (double)n * T0 / R, sqx_b / R,
            (pos + 8.0 * (nf + 1) + dict.size() + mod_b + (double)n * T0 + sqx_b + 4096) / R, dt, R / dt);
    return 0;
}

static int cmd_stage1(int argc, char** argv) {
    const string out = argv[2], qf = argv[3], ids_out = argv[4];
    const size_t N = std::stoull(arg_after(argc, argv, "--n", "1000")); if (N < 1 || N > UINT32_MAX) die("--n must be at least 1");
    // The stock Stage-1 drops the query's own entry before it takes the top-n, so the cut is placed at
    // rank n+1: the shortlist then holds the top-n of the rest whichever entry that is.
    const size_t NR = N + 1;
    const float margin_arg = std::stof(arg_after(argc, argv, "--margin", "0")); if (!(margin_arg >= 0.0f) || !std::isfinite(margin_arg)) die("--margin must be a finite number >= 0");
    bool exact = false; for (int i = 5; i < argc; ++i) exact |= string(argv[i]) == "--exact";
    const string cap_s = arg_after(argc, argv, "--cap", "");
    if (exact && !cap_s.empty()) die("--exact cannot be combined with --cap: a truncated shortlist may miss part of the stock top-n");
    const size_t CAP = exact ? std::numeric_limits<size_t>::max() : std::stoull(cap_s.empty() ? "20000" : cap_s); if (CAP < 1) die("--cap must be at least 1");
    Store S(out); const size_t n = S.n; Map codes(out + ".sq8"); if (codes.n != n * (size_t)T0) die("corrupt store: " + out + ".sq8 does not hold n x 512 codes");
    SQ8 Q; { std::ifstream f(out + ".sq8p", std::ios::binary); if (!f) die("cannot open " + out + ".sq8p"); Q.vmin.resize(T0); Q.vdiff.resize(T0); read_exact(f, Q.vmin.data(), T0, "sq8p"); read_exact(f, Q.vdiff.data(), T0, "sq8p");
      for (int d = 0; d < T0; ++d) if (!std::isfinite(Q.vmin[d]) || !std::isfinite(Q.vdiff[d]) || Q.vdiff[d] < 0.0f) die("corrupt store: bad SQ8 range in " + out + ".sq8p"); }
    // entries outside the SQ8 range, scored from their float vectors
    Map cx(out + ".sq8x"); if (cx.n % SQX_REC) die("corrupt store: " + out + ".sq8x"); const size_t nx = cx.n / SQX_REC; vector<uint32_t> xid(nx);
    for (size_t k = 0; k < nx; ++k) { memcpy(&xid[k], cx.p + k * SQX_REC, 4); if (xid[k] >= n || (k && xid[k] <= xid[k - 1])) die("corrupt store: " + out + ".sq8x"); }
    Map qm(qf); if (!qm.n || qm.n % (4 * (size_t)T0)) die(qf + ": expected float32 x 512 per query");
    const size_t nq = qm.n / (4 * T0); const float* q = (const float*)qm.p;
    for (size_t i = 0; i < nq * T0; ++i) if (!std::isfinite(q[i])) die(qf + ": query vector " + std::to_string(i / T0) + " is not finite");
    // score = q.vmin + sum_d (q_d * vdiff_d / 255) * code_d
    vector<float> qs(nq * T0); vector<double> qc(nq, 0.0);
    for (size_t i = 0; i < nq; ++i) for (int d = 0; d < T0; ++d) { qs[i * T0 + d] = q[i * T0 + d] * Q.vdiff[d] / 255.0f; qc[i] += (double)q[i * T0 + d] * Q.vmin[d]; }
    // --exact: every SQ8 score is within d = sum_d |q_d| vdiff_d / 510 of the float score (entries outside
    // the range are scored from their float vectors, error 0), so the NR-th SQ8 score is within d of the
    // NR-th float score and a margin of 2d keeps the float top-NR. The extra 1e-3 covers the fp16 rounding
    // of the stock Stage-1 vectors (|q| = |t| = 1, 2^-11 per element).
    vector<float> margin(nq, margin_arg);
    if (exact) for (size_t i = 0; i < nq; ++i) { double d = 0; for (int t = 0; t < T0; ++t) d += std::fabs((double)q[i * T0 + t]) * Q.vdiff[t] / 510.0; margin[i] = (float)(2.0 * (d + 1e-3)); }
    using HP = std::pair<float, uint32_t>;
    // Blocked scan: one SGEMM per (query block x entry chunk), then a per-query running threshold
    // (NR-th best so far minus the margin) decides what is kept.
    vector<vector<HP>> cand(nq); vector<float> thr(nq, -std::numeric_limits<float>::infinity()); double t0 = omp_get_wtime();
    const size_t CH = 16384, QB = 2048; vector<float> F(g_gpu ? 0 : CH * T0), Sc(QB * CH);
    for (size_t a = 0; a < n; a += CH) {
        const size_t m = std::min(CH, n - a);
        const size_t x0 = std::lower_bound(xid.begin(), xid.end(), (uint32_t)a) - xid.begin(), x1 = std::lower_bound(xid.begin(), xid.end(), (uint32_t)(a + m)) - xid.begin();
        if (!g_gpu) {
#pragma omp parallel for schedule(static)
            for (size_t e = 0; e < m; ++e) { const uint8_t* c = codes.p + (a + e) * T0; float* r = &F[e * T0]; for (int d = 0; d < T0; ++d) r[d] = (float)c[d]; }
        }
        for (size_t q0 = 0; q0 < nq; q0 += QB) {
            const size_t g = std::min(QB, nq - q0);
#ifdef ZEROP_COMPACT_CUDA
            if (g_gpu) zc_gpu_sq8_scores(codes.p + a * T0, m, &qs[q0 * T0], g, Sc.data(), q0 == 0); else
#endif
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)g, (int)m, T0, 1.0f, &qs[q0 * T0], T0, F.data(), T0, 0.0f, Sc.data(), (int)m);
            if (x1 > x0) {
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < g; ++i) for (size_t k = x0; k < x1; ++k) {
                    const float* v = (const float*)(cx.p + k * SQX_REC + 4); const float* qq = q + (q0 + i) * T0; double dot = 0;
                    for (int d = 0; d < T0; ++d) dot += (double)qq[d] * v[d];
                    Sc[i * m + (xid[k] - a)] = (float)(dot - qc[q0 + i]);
                }
            }
#pragma omp parallel for schedule(dynamic, 16)
            for (size_t i = 0; i < g; ++i) {
                auto& v = cand[q0 + i]; const float* sc = &Sc[i * m]; const float c = (float)qc[q0 + i], t = thr[q0 + i];
                for (size_t e = 0; e < m; ++e) { const float x = sc[e] + c; if (x >= t) v.push_back({x, (uint32_t)(a + e)}); }
                if (v.size() < NR) continue;
                std::nth_element(v.begin(), v.begin() + (NR - 1), v.end(), [](const HP& x, const HP& y) { return x.first > y.first; });
                const float t2 = v[NR - 1].first - margin[q0 + i];
                if (t2 > t) { thr[q0 + i] = t2; v.erase(std::remove_if(v.begin(), v.end(), [&](const HP& x) { return x.first < t2; }), v.end()); }
            }
        }
    }
    // OUT_IDS ending in .bin: per query a uint32 count followed by that many uint32 ids; otherwise text
    const bool bin = ids_out.size() > 4 && ids_out.compare(ids_out.size() - 4, 4, ".bin") == 0;
    FILE* f = fopen(ids_out.c_str(), bin ? "wb" : "w"); if (!f) die("cannot write " + ids_out); size_t capped = 0, tot = 0;
    for (size_t i = 0; i < nq; ++i) {
        vector<HP>& all = cand[i];
        std::sort(all.begin(), all.end(), [](const HP& a, const HP& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        size_t k = std::min(NR, all.size()); float thr = k ? all[k - 1].first - margin[i] : -1e30f;
        while (k < all.size() && k < CAP && all[k].first >= thr) ++k;
        if (k == CAP && k < all.size() && all[k].first >= thr) ++capped;
        if (bin) { vector<uint32_t> o(k + 1); o[0] = (uint32_t)k; for (size_t t = 0; t < k; ++t) o[t + 1] = all[t].second; fwrite(o.data(), 4, k + 1, f); }
        else { for (size_t t = 0; t < k; ++t) fprintf(f, "%s%u", t ? " " : "", all[t].second); fprintf(f, "\n"); }
        tot += k;
    }
    close_w(f, ids_out);
    fprintf(stderr, "stage1%s: %zu queries x %zu entries (%zu scored from float vectors), mean pool %.0f, cap hit %zu, %.3fs\n", g_gpu ? " (GPU)" : "", nq, n, nx, (double)tot / std::max<size_t>(nq, 1), capped, omp_get_wtime() - t0);
    return 0;
}


bool zc_write_stock_db(const string& out, const vector<string>& names, const vector<string>& seqs, const vector<const float*>& ca, const vector<const float*>& feat, const float* t0);
static int cmd_expand(const string& out, const string& proj, const string& idsf, const string& outp, bool raw_set) {
    double t0 = omp_get_wtime();
    Proj P = load_proj(proj); Store S(out); vector<uint32_t> ids;
    if (idsf.size() > 4 && idsf.compare(idsf.size() - 4, 4, ".bin") == 0) {
        Map m(idsf); if (m.n % 4) die("corrupt shortlist " + idsf); const size_t nb = m.n / 4;
        auto at = [&](size_t i) { uint32_t v; memcpy(&v, m.p + 4 * i, 4); return v; };
        for (size_t pos = 0; pos < nb;) { const size_t k = at(pos); if (k > nb - pos - 1) die("corrupt shortlist " + idsf + " (count runs past the end)"); for (size_t t = 0; t < k; ++t) ids.push_back(at(pos + 1 + t)); pos += k + 1; }
    } else {
        std::ifstream f(idsf); if (!f) die("cannot open " + idsf); uint64_t x;
        while (f >> x) { if (x > UINT32_MAX) die("shortlist " + idsf + ": id out of range"); ids.push_back((uint32_t)x); }
        if (!f.eof()) die("shortlist " + idsf + ": not a list of ids");
    }
    std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (!ids.empty() && ids.back() >= S.n) die("shortlist " + idsf + ": id " + std::to_string(ids.back()) + " is not in the store (" + std::to_string(S.n) + " entries)");
    vector<uint32_t> fr; for (uint32_t i : ids) if (fr.empty() || fr.back() != i / S.G) fr.push_back(i / S.G);
    vector<Rec> recs(ids.size()); double t1 = omp_get_wtime();
#pragma omp parallel
    {
        ZSTD_DCtx* dc = ZSTD_createDCtx(); vector<uint8_t> buf; vector<Rec> fr_recs;
#pragma omp for schedule(dynamic, 16)
        for (size_t k = 0; k < fr.size(); ++k) {
            S.frame(fr[k], dc, buf, fr_recs);
            for (auto it = std::lower_bound(ids.begin(), ids.end(), fr[k] * S.G); it != ids.end() && *it < fr[k] * S.G + S.G; ++it)
                recs[it - ids.begin()] = std::move(fr_recs[*it - fr[k] * S.G]);
        }
        ZSTD_freeDCtx(dc);
    }
    double t2 = omp_get_wtime(); vector<vector<float>> feats(ids.size()); vector<float> V(ids.size() * T0); size_t res = 0; for (auto& r : recs) res += r.seq.size();
    featurize_all(recs, P, feats, V.data());
    double t3 = omp_get_wtime(); vector<vector<float>> vecs; if (raw_set) { vecs.assign(ids.size(), vector<float>(T0)); for (size_t i = 0; i < ids.size(); ++i) memcpy(vecs[i].data(), &V[i * T0], T0 * 4); }
    if (raw_set) write_raw_set(outp, recs, feats, vecs);
    else { vector<string> nm, sq; vector<const float*> cp, fp; for (size_t i = 0; i < ids.size(); ++i) { nm.push_back(recs[i].name); sq.push_back(clean_seq(recs[i].seq)); cp.push_back(recs[i].ca.data()); fp.push_back(feats[i].data()); }
           if (!zc_write_stock_db(outp, nm, sq, cp, fp, V.data())) die("write stock db " + outp); }
    fprintf(stderr, "expand: %zu entries (%zu frames, %zu residues): load %.3fs decode %.3fs featurize %.3fs write %.3fs\n", ids.size(), fr.size(), res, t1 - t0, t2 - t1, t3 - t2, omp_get_wtime() - t3);
    return 0;
}

// Dump decoded entries for a lossless round-trip check: ">name L breaks" (comma-separated segment
// breaks, "-" for none), the sequence, then one line of milli-A coordinates per residue.
static int cmd_dump(const string& out, const string& outp) {
    Store S(out); FILE* f = open_w(outp); ZSTD_DCtx* dc = ZSTD_createDCtx(); vector<uint8_t> buf; vector<Rec> recs;
    for (uint32_t fi = 0; fi < S.nf; ++fi) {
        S.frame(fi, dc, buf, recs);
        for (auto& r : recs) {
            string bk; for (size_t i = 1; i < r.seg.size(); ++i) if (r.seg[i] != r.seg[i - 1]) bk += (bk.empty() ? "" : ",") + std::to_string(i);
            fprintf(f, ">%s %zu %s\n%s\n", r.name.c_str(), r.seq.size(), bk.empty() ? "-" : bk.c_str(), r.seq.c_str());
            for (size_t i = 0; i < r.seq.size(); ++i) fprintf(f, "%lld %lld %lld\n", llround(r.ca[3 * i] * 1000.0), llround(r.ca[3 * i + 1] * 1000.0), llround(r.ca[3 * i + 2] * 1000.0));
        }
    }
    ZSTD_freeDCtx(dc); close_w(f, outp); return 0;
}

static int run(int argc, char** argv) {
    if (argc < 2) die("usage: see the header of cpp/zerop_compact.cpp");
    string c = argv[1];
    { const char* np = getenv("ZC_NULL_TABLE"); if (!np) die("set ZC_NULL_TABLE (scripts/export_compact_tables.py writes it)"); load_null(np); }
    if (openblas_set_num_threads) openblas_set_num_threads(1);   // BLAS runs inside OpenMP threads
    for (int i = 2; i < argc; ++i) if (string(argv[i]) == "--gpu") {
#ifdef ZEROP_COMPACT_CUDA
        if (!zc_gpu_available()) die("--gpu: no CUDA device");
        g_gpu = true;
#else
        die("--gpu: this binary was built without CUDA (configure with -DZEROP_WITH_CUDA=ON)");
#endif
    }
    if (c == "feat-set" && argc >= 5) return cmd_feat_set(argc, argv);
    if (c == "build" && argc >= 5) return cmd_build(argc, argv);
    if (c == "stage1" && argc >= 5) return cmd_stage1(argc, argv);
    if (c == "expand" && argc >= 6) return cmd_expand(argv[2], argv[3], argv[4], argv[5], std::any_of(argv + 6, argv + argc, [](const char* x) { return string(x) == "--raw-set"; }));
    if (c == "dump" && argc >= 4) return cmd_dump(argv[2], argv[3]);
    die("unknown command or missing arguments: " + c);
}

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::bad_alloc&) { die("out of memory"); }
    catch (const std::exception& e) { die(string("bad argument or input (") + e.what() + ")"); }
}
