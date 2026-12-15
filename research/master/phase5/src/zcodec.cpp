// zcodec: lossy closed-loop C-alpha codec for the compact zerop database (phase 5).
//
// Per residue i >= 3 the true CA is expressed in the local frame of the three previously DECODED atoms, quantized
// on a near-equal-area (alpha, phi) cell grid of the 3.8 A sphere plus a bond-length symbol, entropy-coded with a
// static order-2 context model (rANS, 16-bit frequencies), and placed by the decoder with integer-only arithmetic
// (zgeom.h), so CPU and CUDA decoders give identical coordinates. Encoder: greedy or beam-search RDO
// (J = sum |err|^2 + lambda * bits). Amino acids: optional, coded after the coordinates with a context made from the
// decoded virtual dihedrals of residues i+1 and i+2.
//
// Commands
//   zcodec encode MODEL IN.coords.bin OUTPREFIX [--seg SEG.bin] [--names LIST] [--kappa 0.2] [--beam 8] [--aa 1]
//                 [--stats PREFIX] [--dec OUT.coords.bin] [--report JSON] [--threads N]
//   zcodec decode MODEL STOREPREFIX OUT.coords.bin [--gpu] [--threads N] [--reps R] [--seg-out SEG.bin]
//   zcodec fs2coords FSDB OUT.coords.bin --mod M --rem R [--max N]      Foldseek DB subset -> zerop coords.bin
//   zcodec cmp A.coords.bin B.coords.bin                                bitwise comparison (coordinates + seq)
// Files of a store (OUTPREFIX): .zcd entry payloads (rANS streams, one per entry, concatenated);
//   .zci index (magic, n, per entry varint L + varint payload bytes; checkpoint every 64 entries);
//   .znm names (zstd-19 blocks of 256 names). The model (MODEL) is per database.
#include "zgeom.h"
#include <zstd.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using std::string;
using std::vector;
using namespace zg;

[[noreturn]] static void die(const string& m) { fprintf(stderr, "zcodec: %s\n", m.c_str()); std::exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static string arg_after(int argc, char** argv, const string& k, const string& def) { for (int i = 1; i + 1 < argc; ++i) if (k == argv[i]) return argv[i + 1]; return def; }
static bool has_flag(int argc, char** argv, const string& k) { for (int i = 1; i < argc; ++i) if (k == argv[i]) return true; return false; }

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
struct Cur {
    const uint8_t* p; const uint8_t* e; string what;
    void need(size_t k) const { if ((size_t)(e - p) < k) die("corrupt " + what + " (truncated)"); }
    template <class T> T get() { need(sizeof(T)); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    template <class T> void arr(vector<T>& v, size_t n) { need(n * sizeof(T)); v.resize(n); memcpy(v.data(), p, n * sizeof(T)); p += n * sizeof(T); }
};
static void write_file(const string& path, const vector<uint8_t>& b) {
    string tmp = path + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f) die("cannot write " + tmp);
    if (fwrite(b.data(), 1, b.size(), f) != b.size() || fclose(f) != 0) die("write error " + tmp);
    if (rename(tmp.c_str(), path.c_str()) != 0) die("rename " + tmp);
}
static void put_varint(vector<uint8_t>& o, uint64_t v) { while (v >= 128) { o.push_back((uint8_t)(v | 128)); v >>= 7; } o.push_back((uint8_t)v); }
static uint64_t get_varint(Cur& c) { uint64_t v = 0; int s = 0; for (;;) { uint8_t b = c.get<uint8_t>(); v |= (uint64_t)(b & 127) << s; if (!(b & 128)) break; s += 7; if (s > 63) die("corrupt varint"); } return v; }

// ----------------------------------------------------------------------------- entries
struct Entry { string name, seq; vector<float> ca; /* L x 3 rows, A */ vector<uint32_t> brk; /* ascending, >= 1 */ };

// zerop coords.bin: i32 n | per entry: i32 namelen, name, i32 L, float32 x[L], y[L], z[L], seq[L], pad[L]
static vector<Entry> read_coords_bin(const string& path) {
    Map m(path); Cur c{m.p, m.p + m.n, path};
    int32_t n = c.get<int32_t>(); if (n < 0) die("bad coords.bin");
    vector<Entry> v(n);
    for (int e = 0; e < n; ++e) {
        int32_t k = c.get<int32_t>(); c.need(k); v[e].name.assign((const char*)c.p, k); c.p += k;
        int32_t L = c.get<int32_t>(); if (L < 0 || L > 65535) die("bad L");
        vector<float> soa; c.arr(soa, 3 * (size_t)L);
        v[e].ca.resize(3 * (size_t)L); for (int a = 0; a < 3; ++a) for (int i = 0; i < L; ++i) v[e].ca[3 * i + a] = soa[(size_t)a * L + i];
        c.need(2 * (size_t)L); v[e].seq.assign((const char*)c.p, L); c.p += 2 * (size_t)L;
    }
    return v;
}
static void write_coords_bin(const string& path, const vector<Entry>& es) {
    vector<uint8_t> b; auto put = [&](const void* p, size_t k) { const uint8_t* q = (const uint8_t*)p; b.insert(b.end(), q, q + k); };
    int32_t n = (int32_t)es.size(); put(&n, 4);
    for (auto& e : es) {
        int32_t k = (int32_t)e.name.size(), L = (int32_t)e.seq.size(); put(&k, 4); put(e.name.data(), k); put(&L, 4);
        for (int a = 0; a < 3; ++a) for (int i = 0; i < L; ++i) put(&e.ca[3 * i + a], 4);
        put(e.seq.data(), L); string pad(L, 'A'); put(pad.data(), L);
    }
    write_file(path, b);
}
static void apply_seg(vector<Entry>& es, const string& segf) {
    Map m(segf); size_t tot = 0; for (auto& e : es) tot += e.seq.size();
    if (m.n != 4 * tot) die("--seg size mismatch");
    const int32_t* s = (const int32_t*)m.p;
    for (auto& e : es) { e.brk.clear(); for (size_t j = 1; j < e.seq.size(); ++j) if (s[j] != s[j - 1]) e.brk.push_back((uint32_t)j); s += e.seq.size(); }
}
// reference-parser distance rule (CA-CA outside (2.5, 4.5) A) when no chain information exists
static void breaks_from_ca(Entry& e) {
    e.brk.clear(); size_t L = e.seq.size();
    for (size_t i = 1; i < L; ++i) {
        double d2 = 0; for (int a = 0; a < 3; ++a) { double t = (double)e.ca[3 * i + a] - e.ca[3 * (i - 1) + a]; d2 += t * t; }
        double d = std::sqrt(d2); if (!(d > 2.5 && d < 4.5)) e.brk.push_back((uint32_t)i);
    }
}

// ----------------------------------------------------------------------------- model
static const char* AA20 = "ACDEFGHIKLMNPQRSTVWY";
struct CModel {
    double delta = 0, rratio = 1; int nA = 0, ncell = 0, nr = 0, M = 0, n2 = 0, R0q = 0, jstep = 0, naactx = 0;
    vector<int32_t> nphi, off, dir, rad; vector<uint16_t> b1; vector<uint8_t> c2;
    vector<uint32_t> rcum, pcum, bcum, aacum;
    // derived
    vector<int32_t> ring_of, xhat;   // xhat[(cell*nr+ir)*3] Q10
    vector<float> cbits, bbits, aabits;
    int amap[256];
    size_t file_bytes = 0;
    const uint32_t* rrow(int ctx) const { return &rcum[(size_t)ctx * (nA + 1)]; }
    const uint32_t* prow(int ctx, int ia) const { return &pcum[(size_t)ctx * (ncell + nA) + off[ia] + ia]; }
    int ctx2(int pc, int pc2) const { int c1 = pc < 0 ? 324 : b1[pc]; int cl = pc2 < 0 ? 6 : c2[pc2]; return c1 * 7 + cl; }
};
static void check_cum(const uint32_t* c, int n, const char* w) {
    if (c[0] != 0 || c[n] != (1u << SB)) die(string("model: bad cumulative table ") + w);
    for (int i = 0; i < n; ++i) if (c[i + 1] <= c[i]) die(string("model: zero frequency in ") + w);
}
static CModel load_model(const string& path) {
    Map m(path); Cur c{m.p, m.p + m.n, path}; CModel M_;
    CModel& md = M_; md.file_bytes = m.n;
    char mg[4]; memcpy(mg, c.p, 4); c.p += 4; if (memcmp(mg, "ZCM1", 4)) die("model magic");
    md.delta = c.get<double>(); md.rratio = c.get<double>();
    md.nA = c.get<int32_t>(); md.ncell = c.get<int32_t>(); md.nr = c.get<int32_t>(); md.M = c.get<int32_t>(); md.n2 = c.get<int32_t>();
    md.R0q = c.get<int32_t>(); md.jstep = c.get<int32_t>(); md.naactx = c.get<int32_t>();
    if (md.n2 != 325 * 7) die("model: n2");
    c.arr(md.nphi, md.nA); c.arr(md.off, md.nA + 1); c.arr(md.dir, 3 * (size_t)md.ncell); c.arr(md.rad, md.nr);
    c.arr(md.b1, md.ncell); c.arr(md.c2, md.ncell);
    c.arr(md.rcum, (size_t)md.n2 * (md.nA + 1)); c.arr(md.pcum, (size_t)md.n2 * (md.ncell + md.nA)); c.arr(md.bcum, md.nr + 1); c.arr(md.aacum, (size_t)md.naactx * (NAA + 1));
    if (md.off[md.nA] != md.ncell) die("model: off");
    for (int k = 0; k < md.n2; ++k) { check_cum(md.rrow(k), md.nA, "ring"); for (int a = 0; a < md.nA; ++a) check_cum(md.prow(k, a), md.nphi[a], "phi"); }
    check_cum(md.bcum.data(), md.nr, "bond"); for (int k = 0; k < md.naactx; ++k) check_cum(&md.aacum[(size_t)k * (NAA + 1)], NAA, "aa");
    md.ring_of.resize(md.ncell); for (int a = 0; a < md.nA; ++a) for (int p = md.off[a]; p < md.off[a + 1]; ++p) md.ring_of[p] = a;
    md.xhat.resize((size_t)md.ncell * md.nr * 3);
    for (int cl = 0; cl < md.ncell; ++cl) for (int r = 0; r < md.nr; ++r) for (int k = 0; k < 3; ++k)
        md.xhat[((size_t)cl * md.nr + r) * 3 + k] = (int32_t)rshift((int64_t)md.dir[3 * cl + k] * md.rad[r], QU);
    md.cbits.resize((size_t)md.n2 * md.ncell);
    for (int k = 0; k < md.n2; ++k) { const uint32_t* rr = md.rrow(k);
        for (int a = 0; a < md.nA; ++a) { const uint32_t* pr = md.prow(k, a); double ba = SB - std::log2((double)(rr[a + 1] - rr[a]));
            for (int p = 0; p < md.nphi[a]; ++p) md.cbits[(size_t)k * md.ncell + md.off[a] + p] = (float)(ba + SB - std::log2((double)(pr[p + 1] - pr[p]))); } }
    md.bbits.resize(md.nr); for (int r = 0; r < md.nr; ++r) md.bbits[r] = (float)(SB - std::log2((double)(md.bcum[r + 1] - md.bcum[r])));
    for (int i = 0; i < 256; ++i) md.amap[i] = 20; for (int i = 0; i < 20; ++i) md.amap[(int)AA20[i]] = i;
    return M_;
}

// ----------------------------------------------------------------------------- encoder
struct Sym { uint32_t start, freq; };
struct Emit {
    vector<Sym> s; double bits[6] = {0, 0, 0, 0, 0, 0};   // 0 side(start, breaks), 1 cell, 2 bond, 3 jump, 4 aa, 5 unused
    void sym(uint32_t st, uint32_t fr, int cat) { s.push_back({st, fr}); bits[cat] += SB - std::log2((double)fr); }
    void raw(uint32_t v, int k, int cat) { if (k == 0) return; s.push_back({v << (SB - k), 1u << (SB - k)}); bits[cat] += k; }
    void gamma_u(uint64_t v, int cat) {
        uint64_t n = v + 1; int nb = 0; while ((n >> nb) > 1) ++nb;
        for (int i = 0; i < nb; ++i) raw(0, 1, cat); raw(1, 1, cat);
        for (int k = nb; k > 0;) { int t = k > 16 ? 16 : k; raw((uint32_t)((n >> (k - t)) & ((1u << t) - 1)), t, cat); k -= t; }
    }
    void gamma_s(int64_t v, int cat) { gamma_u((uint64_t)(v < 0 ? -v : v), cat); if (v) raw(v < 0, 1, cat); }
    void cum(const uint32_t* c, int i, int cat) { sym(c[i], c[i + 1] - c[i], cat); }
};
static void rans_flush(const vector<Sym>& s, vector<uint8_t>& out) {
    vector<uint8_t> buf(16 + 4 * s.size() + 8); uint8_t* end = buf.data() + buf.size(); uint8_t* ptr = end; uint32_t x = RANS_L;
    for (size_t k = s.size(); k-- > 0;) {
        uint32_t fr = s[k].freq, x_max = ((RANS_L >> SB) << 8) * fr;
        while (x >= x_max) { *--ptr = (uint8_t)(x & 0xff); x >>= 8; }
        x = ((x / fr) << SB) + (x % fr) + s[k].start;
    }
    ptr -= 4; ptr[0] = x; ptr[1] = x >> 8; ptr[2] = x >> 16; ptr[3] = x >> 24;
    out.assign(ptr, end);
}

struct EncOpt { double lam = 0; int beam = 1; bool aa = true; bool stats = false; int rcand = 1; };
struct StatRec { int32_t ctx2, cell, ir; float al, ph; };
struct EncRes {
    vector<uint8_t> payload; vector<int32_t> dec;   // Q10, L x 3
    double sse = 0, maxd2 = 0, bond_sse = 0; size_t nbond = 0; double bits[6] = {0, 0, 0, 0, 0, 0};
    vector<StatRec> st; vector<int32_t> aast;   // aa stats: ctx, sym pairs
};

static inline int aa_pk(const CModel& md, const vector<int32_t>& cell, int j, int L) { return (j < L && j >= 3 && cell[j] >= 0) ? md.b1[cell[j]] % 18 : 18; }

static void encode_entry(const CModel& md, const Entry& e, const EncOpt& o, EncRes& R) {
    const int L = (int)e.seq.size();
    // canonical frame (rigid motion is not stored): p0 at origin, p1 on +x, p2 in the xy plane (y >= 0)
    vector<double> P(3 * (size_t)L);
    {
        double t[3] = {0, 0, 0}; if (L >= 1) { t[0] = e.ca[0]; t[1] = e.ca[1]; t[2] = e.ca[2]; } double Rm[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (L >= 3) {
            double v1[3], v2[3]; for (int a = 0; a < 3; ++a) { v1[a] = e.ca[3 + a] - t[a]; v2[a] = e.ca[6 + a] - t[a]; }
            double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]); if (n1 < 1e-9) { v1[0] = 1; v1[1] = v1[2] = 0; n1 = 1; }
            double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1}; double d = v2[0] * e1[0] + v2[1] * e1[1] + v2[2] * e1[2];
            double w[3] = {v2[0] - d * e1[0], v2[1] - d * e1[1], v2[2] - d * e1[2]}; double nw = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            if (nw < 1e-6) { double z[3] = {0, 0, 1}; if (std::fabs(e1[2]) >= 0.9) { z[0] = 1; z[2] = 0; }
                w[0] = e1[1] * z[2] - e1[2] * z[1]; w[1] = e1[2] * z[0] - e1[0] * z[2]; w[2] = e1[0] * z[1] - e1[1] * z[0]; nw = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); }
            double e2[3] = {w[0] / nw, w[1] / nw, w[2] / nw}; double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            for (int a = 0; a < 3; ++a) { Rm[0][a] = e1[a]; Rm[1][a] = e2[a]; Rm[2][a] = e3[a]; }
        } else if (L == 2) {
            double v1[3]; for (int a = 0; a < 3; ++a) v1[a] = e.ca[3 + a] - t[a]; double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            if (n1 > 1e-9) { // any rotation taking v1 to +x
                double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1}; double z[3] = {0, 0, 1}; if (std::fabs(e1[2]) >= 0.9) { z[0] = 1; z[2] = 0; }
                double w[3] = {z[1] * e1[2] - z[2] * e1[1], z[2] * e1[0] - z[0] * e1[2], z[0] * e1[1] - z[1] * e1[0]}; double nw = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                double e2[3] = {w[0] / nw, w[1] / nw, w[2] / nw}; double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                for (int a = 0; a < 3; ++a) { Rm[0][a] = e1[a]; Rm[1][a] = e2[a]; Rm[2][a] = e3[a]; }
            }
        }
        for (int i = 0; i < L; ++i) { double x[3]; for (int a = 0; a < 3; ++a) x[a] = (double)e.ca[3 * i + a] - t[a];
            for (int r = 0; r < 3; ++r) P[3 * i + r] = Rm[r][0] * x[0] + Rm[r][1] * x[1] + Rm[r][2] * x[2]; }
        if (L >= 3) { P[3 + 1] = P[3 + 2] = 0; P[6 + 2] = 0; if (P[6 + 1] < 0) P[6 + 1] = 0; }
        if (L == 2) { P[3 + 1] = P[3 + 2] = 0; }
    }
    vector<uint8_t> isb(L, 0); for (uint32_t b : e.brk) if (b < (uint32_t)L) isb[b] = 1;
    Emit em; vector<int64_t> D(3 * (size_t)L, 0); vector<int32_t> cell(L, -1);
    const double sc = 1.0 / (1 << QC);
    const int bl = bitlen((uint32_t)L);
    if (L >= 2) {
        int64_t q1 = llround((P[3] * (1 << QC) - md.R0q) / md.jstep);
        D[3] = md.R0q + q1 * md.jstep;
    }
    if (L >= 3) {
        double v[3] = {P[6] - D[3] * sc, P[7], P[8]}; double r2 = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        double a2 = std::acos(std::max(-1.0, std::min(1.0, v[0] / std::max(r2, 1e-9)))); double dA = md.delta / 3.8;
        int ia2 = (int)std::max<int64_t>(0, std::min<int64_t>(md.nA - 1, llround(a2 / dA)));
        int64_t qr = llround((r2 * (1 << QC) - md.R0q) / md.jstep);
        int64_t rad = md.R0q + qr * md.jstep; int c0 = md.off[ia2];
        for (int k = 0; k < 3; ++k) D[6 + k] = D[3 + k] + rshift((int64_t)md.dir[3 * c0 + k] * rad, QU);
    }
    // residues 3..L-1: beam search
    const int B = std::max(1, o.beam);
    struct St { int64_t a[3], b[3], c[3]; int pc, pc2; double J; };
    struct Hist { int parent; int32_t cell, ir; int32_t q[3]; int64_t d[3]; };
    vector<St> cur, nxt; cur.reserve(B); nxt.reserve(B);
    St s0; for (int k = 0; k < 3; ++k) { s0.a[k] = D[k]; s0.b[k] = D[3 + k]; s0.c[k] = D[6 + k]; } s0.pc = -1; s0.pc2 = -1; s0.J = 0; cur.push_back(s0);
    vector<Hist> hist(L > 3 ? (size_t)(L - 3) * B : 0);
    struct Cand { double J; int b; int32_t cell, ir; int64_t d[3]; };
    vector<Cand> pool; pool.reserve(B + 1); vector<Frame> frs(B);
    auto better = [](const Cand& x, const Cand& y) { if (x.J != y.J) return x.J < y.J; if (x.b != y.b) return x.b < y.b; if (x.cell != y.cell) return x.cell < y.cell; return x.ir < y.ir; };
    auto worse = better;   // std heap with comparator 'better' keeps the worst candidate at the front
    const double dA = md.delta / 3.8, dr = md.delta * md.rratio, TWO_PI = 2 * M_PI;
    for (int i = 3; i < L; ++i) {
        const double* p = &P[3 * (size_t)i]; pool.clear();
        for (int b = 0; b < (int)cur.size(); ++b) {
            const St& s = cur[b]; Frame& fr = frs[b]; make_frame(s.a, s.b, s.c, fr);
            double v[3] = {p[0] - s.c[0] * sc, p[1] - s.c[1] * sc, p[2] - s.c[2] * sc}, x[3];
            for (int j = 0; j < 3; ++j) x[j] = (fr.F[0][j] * v[0] + fr.F[1][j] * v[1] + fr.F[2][j] * v[2]) / (double)ONE_U;
            if (isb[i]) {
                Cand c; c.b = b; c.cell = -1; c.ir = 0; int64_t xq[3]; double bits = 0;
                for (int k = 0; k < 3; ++k) { int64_t q = llround(x[k] * (1 << QC) / md.jstep); xq[k] = q * md.jstep;
                    uint64_t aq = (uint64_t)(q < 0 ? -q : q); int nb = 0; while (((aq + 1) >> nb) > 1) ++nb; bits += 2 * nb + 1 + (q != 0); }
                place(s.c, fr, xq, c.d); double d2 = 0; for (int k = 0; k < 3; ++k) { double t = c.d[k] * sc - p[k]; d2 += t * t; }
                c.J = s.J + d2 + o.lam * bits;
                if ((int)pool.size() < B) { pool.push_back(c); std::push_heap(pool.begin(), pool.end(), worse); }
                else if (c.J < pool.front().J) { std::pop_heap(pool.begin(), pool.end(), worse); pool.back() = c; std::push_heap(pool.begin(), pool.end(), worse); }
                continue;
            }
            const int ctx = md.ctx2(s.pc, s.pc2); const float* cb = &md.cbits[(size_t)ctx * md.ncell];
            double r = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
            double al = std::acos(std::max(-1.0, std::min(1.0, x[0] / std::max(r, 1e-9)))), ph = std::atan2(x[2], x[1]);
            int64_t ia0 = llround(al / dA), ir0 = llround((r - 3.8) / dr);
            int cells[9], nc = 0;
            for (int da = -1; da <= 1; ++da) {
                int ia = (int)std::max<int64_t>(0, std::min<int64_t>(md.nA - 1, ia0 + da)); int npf = md.nphi[ia];
                int64_t ip0 = llround(ph / TWO_PI * npf);
                for (int dp = -1; dp <= 1; ++dp) {
                    int ip = (int)(((ip0 + dp) % npf + npf) % npf); int cl = md.off[ia] + ip;
                    bool dup = false; for (int t = 0; t < nc; ++t) dup |= cells[t] == cl; if (!dup) cells[nc++] = cl;
                }
            }
            int irs[3], nir = 0; for (int d = -o.rcand; d <= o.rcand; ++d) { int ir = (int)std::max<int64_t>(-md.M, std::min<int64_t>(md.M, ir0 + d)) + md.M;
                bool dup = false; for (int t = 0; t < nir; ++t) dup |= irs[t] == ir; if (!dup) irs[nir++] = ir; }
            for (int t = 0; t < nc; ++t) for (int u = 0; u < nir; ++u) {
                Cand c; c.b = b; c.cell = cells[t]; c.ir = irs[u];
                // distortion in the local frame (the frame is orthonormal to ~1e-4); exact placement only for kept candidates
                const int32_t* xh = &md.xhat[((size_t)c.cell * md.nr + c.ir) * 3]; double d2 = 0; for (int k = 0; k < 3; ++k) { double tt = xh[k] * sc - x[k]; d2 += tt * tt; }
                c.J = s.J + d2 + o.lam * (cb[c.cell] + md.bbits[c.ir]);
                if ((int)pool.size() < B) { pool.push_back(c); std::push_heap(pool.begin(), pool.end(), worse); }
                else if (c.J < pool.front().J) { std::pop_heap(pool.begin(), pool.end(), worse); pool.back() = c; std::push_heap(pool.begin(), pool.end(), worse); }
            }
        }
        // pool is a max-heap of the B best candidates (ties: lower parent, cell, ir first, so the result is deterministic)
        int keep = (int)pool.size(); std::sort(pool.begin(), pool.end(), better);
        nxt.clear();
        for (int k = 0; k < keep; ++k) {
            Cand& c = pool[k]; const St& s = cur[c.b]; St n;
            if (c.cell >= 0) { const int32_t* xh = &md.xhat[((size_t)c.cell * md.nr + c.ir) * 3]; int64_t xx[3] = {xh[0], xh[1], xh[2]}; place(s.c, frs[c.b], xx, c.d); }
            for (int t = 0; t < 3; ++t) { n.a[t] = s.b[t]; n.b[t] = s.c[t]; n.c[t] = c.d[t]; }
            n.pc2 = s.pc; n.pc = c.cell; n.J = c.J; nxt.push_back(n);
            Hist& h = hist[(size_t)(i - 3) * B + k]; h.parent = c.b; h.cell = c.cell; h.ir = c.ir; for (int t = 0; t < 3; ++t) h.d[t] = c.d[t];
        }
        std::swap(cur, nxt);
    }
    // backtrack best path (beam 0 after sorting is the best)
    if (L > 3) { int b = 0; for (int i = L - 1; i >= 3; --i) { const Hist& h = hist[(size_t)(i - 3) * B + b]; cell[i] = h.cell; for (int t = 0; t < 3; ++t) D[3 * (size_t)i + t] = h.d[t]; b = h.parent; } }
    // bond symbols: need ir per residue; recover by matching the decoded position (cheap: from hist of best path)
    {
        // second pass over hist along best path to get ir (stored in q[0] above)
        vector<int32_t> irv(L, 0);
        if (L > 3) { int b = 0; for (int i = L - 1; i >= 3; --i) { const Hist& h = hist[(size_t)(i - 3) * B + b]; irv[i] = h.ir; b = h.parent; } }
        // re-emit in the correct interleaved order: rebuild the symbol list (cell then bond per residue)
        Emit e2; e2.gamma_u(e.brk.size(), 0); for (uint32_t b : e.brk) e2.raw(b, bl, 0);
        if (L >= 2) e2.gamma_s((D[3] - md.R0q) / md.jstep, 0);
        if (L >= 3) {
            double v[3] = {P[6] - D[3] * sc, P[7], P[8]}; double r2 = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            double a2 = std::acos(std::max(-1.0, std::min(1.0, v[0] / std::max(r2, 1e-9))));
            int ia2 = (int)std::max<int64_t>(0, std::min<int64_t>(md.nA - 1, llround(a2 / dA))); e2.raw(ia2, bitlen(md.nA), 0);
            e2.gamma_s(llround((r2 * (1 << QC) - md.R0q) / md.jstep), 0);
        }
        int qc = -1, qc2 = -1;
        for (int i = 3; i < L; ++i) {
            Frame fr; make_frame(&D[3 * (size_t)(i - 3)], &D[3 * (size_t)(i - 2)], &D[3 * (size_t)(i - 1)], fr);
            const double* p = &P[3 * (size_t)i]; double v[3]; for (int k = 0; k < 3; ++k) v[k] = p[k] - D[3 * (size_t)(i - 1) + k] * sc;
            double x[3]; for (int j = 0; j < 3; ++j) x[j] = (fr.F[0][j] * v[0] + fr.F[1][j] * v[1] + fr.F[2][j] * v[2]) / (double)ONE_U;
            if (isb[i]) { for (int j = 0; j < 3; ++j) e2.gamma_s(llround(x[j] * (1 << QC) / md.jstep), 3); qc2 = qc; qc = -1; continue; }
            int ctx = md.ctx2(qc, qc2); int cl = cell[i], ia = md.ring_of[cl];
            e2.cum(md.rrow(ctx), ia, 1); e2.cum(md.prow(ctx, ia), cl - md.off[ia], 1); e2.cum(md.bcum.data(), irv[i], 2);
            if (o.stats) { double r = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                R.st.push_back({ctx, cl, irv[i], (float)std::acos(std::max(-1.0, std::min(1.0, x[0] / std::max(r, 1e-9)))), (float)std::atan2(x[2], x[1])}); }
            qc2 = qc; qc = cl;
        }
        if (o.aa) for (int i = 0; i < L; ++i) {
            int actx = aa_pk(md, cell, i + 1, L) * 19 + aa_pk(md, cell, i + 2, L); unsigned char ch = (unsigned char)e.seq[i]; int a = md.amap[ch];
            e2.cum(&md.aacum[(size_t)actx * (NAA + 1)], a, 4); if (a == 20) e2.raw(ch, 8, 4);
            if (o.stats) { R.aast.push_back(actx); R.aast.push_back(a); }
        }
        em = std::move(e2);
    }
    for (size_t t = 0; t < 3 * (size_t)L; ++t) if (D[t] > INT32_MAX || D[t] < -INT32_MAX) die("entry " + e.name + ": decoded coordinate outside int32 Q10 range");
    rans_flush(em.s, R.payload);
    for (int k = 0; k < 6; ++k) R.bits[k] = em.bits[k];
    R.dec.resize(3 * (size_t)L);
    for (int i = 0; i < L; ++i) { double d2 = 0; for (int k = 0; k < 3; ++k) { R.dec[3 * i + k] = (int32_t)D[3 * (size_t)i + k]; double t = D[3 * (size_t)i + k] * sc - P[3 * (size_t)i + k]; d2 += t * t; }
        R.sse += d2; R.maxd2 = std::max(R.maxd2, d2);
        if (i > 0 && !isb[i]) { double b2 = 0; for (int k = 0; k < 3; ++k) { double t = (D[3 * (size_t)i + k] - D[3 * (size_t)(i - 1) + k]) * sc - (P[3 * (size_t)i + k] - P[3 * (size_t)(i - 1) + k]); b2 += t * t; } R.bond_sse += b2; ++R.nbond; } }
}

// ----------------------------------------------------------------------------- decoder (CPU): the shared zg::decode_entry_v
static ModelView view_of(const CModel& md) {
    ModelView v; v.nA = md.nA; v.ncell = md.ncell; v.nr = md.nr; v.M = md.M; v.n2 = md.n2; v.R0q = md.R0q; v.jstep = md.jstep; v.naactx = md.naactx;
    v.nphi = md.nphi.data(); v.off = md.off.data(); v.dir = md.dir.data(); v.rad = md.rad.data(); v.b1 = md.b1.data(); v.c2 = md.c2.data();
    v.rcum = md.rcum.data(); v.pcum = md.pcum.data(); v.bcum = md.bcum.data(); v.aacum = md.aacum.data(); return v;
}
static bool decode_entry(const CModel& md, const uint8_t* p, size_t n, int L, int32_t* xyz, char* seq, vector<uint32_t>* brk_out, bool aa) {
    thread_local vector<uint8_t> isb; thread_local vector<int16_t> cell; isb.resize(std::max(L, 1)); cell.resize(std::max(L, 1));
    ModelView v = view_of(md); bool ok = decode_entry_v(v, p, n, L, xyz, seq, isb.data(), cell.data(), aa);
    if (brk_out) for (int i = 1; i < L; ++i) if (isb[i]) brk_out->push_back(i);
    return ok;
}

// ----------------------------------------------------------------------------- store
struct Store { vector<uint32_t> L; vector<uint64_t> off; vector<string> names; bool aa = true; string prefix; size_t zcd_bytes = 0, zci_bytes = 0, znm_bytes = 0; };
static void write_store(const string& pre, const vector<Entry>& es, const vector<vector<uint8_t>*>& pay, bool aa, Store& st) {
    vector<uint8_t> zcd; for (auto* p : pay) zcd.insert(zcd.end(), p->begin(), p->end());
    write_file(pre + ".zcd", zcd); st.zcd_bytes = zcd.size();
    vector<uint8_t> zci = {'Z', 'C', 'I', '1'}; uint32_t n = (uint32_t)es.size(); zci.insert(zci.end(), (uint8_t*)&n, (uint8_t*)&n + 4); zci.push_back(aa ? 1 : 0);
    vector<uint8_t> body; vector<uint64_t> ck; uint64_t pos = 0;
    for (size_t i = 0; i < es.size(); ++i) { if (i % 64 == 0) { ck.push_back(pos); ck.push_back(body.size()); } put_varint(body, es[i].seq.size()); put_varint(body, pay[i]->size()); pos += pay[i]->size(); }
    uint32_t nck = (uint32_t)ck.size() / 2; zci.insert(zci.end(), (uint8_t*)&nck, (uint8_t*)&nck + 4);
    for (uint64_t v : ck) zci.insert(zci.end(), (uint8_t*)&v, (uint8_t*)&v + 5);   // 40-bit little-endian offsets
    zci.insert(zci.end(), body.begin(), body.end()); write_file(pre + ".zci", zci); st.zci_bytes = zci.size();
    // names: zstd-19 blocks of 256
    vector<uint8_t> znm = {'Z', 'C', 'N', '1'}; znm.insert(znm.end(), (uint8_t*)&n, (uint8_t*)&n + 4); vector<uint8_t> blocks; vector<uint32_t> boff;
    for (size_t b = 0; b < es.size(); b += 256) {
        string s; for (size_t i = b; i < std::min(es.size(), b + 256); ++i) { s += es[i].name; s += '\n'; }
        vector<uint8_t> z(ZSTD_compressBound(s.size())); size_t k = ZSTD_compress(z.data(), z.size(), s.data(), s.size(), 19); if (ZSTD_isError(k)) die("zstd");
        boff.push_back((uint32_t)blocks.size()); blocks.insert(blocks.end(), z.begin(), z.begin() + k);
    }
    boff.push_back((uint32_t)blocks.size());
    for (auto v : boff) znm.insert(znm.end(), (uint8_t*)&v, (uint8_t*)&v + 4);
    znm.insert(znm.end(), blocks.begin(), blocks.end()); write_file(pre + ".znm", znm); st.znm_bytes = znm.size();
}
static Store read_store(const string& pre) {
    Store st; st.prefix = pre; Map m(pre + ".zci"); Cur c{m.p, m.p + m.n, "zci"}; st.zci_bytes = m.n;
    if (m.n < 4 || memcmp(m.p, "ZCI1", 4)) die("zci magic"); c.p += 4; uint32_t n = c.get<uint32_t>(); st.aa = c.get<uint8_t>() != 0;
    uint32_t nck = c.get<uint32_t>(); c.need((size_t)nck * 10); c.p += (size_t)nck * 10;
    st.L.resize(n); st.off.resize(n + 1); st.off[0] = 0;
    for (uint32_t i = 0; i < n; ++i) { st.L[i] = (uint32_t)get_varint(c); st.off[i + 1] = st.off[i] + get_varint(c); }
    st.zcd_bytes = st.off[n];
    {   Map z(pre + ".znm"); Cur q{z.p, z.p + z.n, "znm"}; st.znm_bytes = z.n; q.p += 4; uint32_t nn = q.get<uint32_t>(); if (nn != n) die("znm count");
        uint32_t nb = (n + 255) / 256; vector<uint32_t> bo; q.arr(bo, nb + 1); const uint8_t* base = q.p;
        for (uint32_t b = 0; b < nb; ++b) { size_t cap = ZSTD_getFrameContentSize(base + bo[b], bo[b + 1] - bo[b]); string s(cap, 0);
            size_t k = ZSTD_decompress(&s[0], cap, base + bo[b], bo[b + 1] - bo[b]); if (ZSTD_isError(k)) die("znm zstd"); s.resize(k);
            size_t p0 = 0; for (size_t p = 0; p < s.size(); ++p) if (s[p] == '\n') { st.names.push_back(s.substr(p0, p - p0)); p0 = p + 1; } } }
    return st;
}

#ifdef ZC_CUDA
bool zc_gpu_decode(const ModelView& md, const uint8_t* zcd, size_t zcd_bytes, const uint64_t* off, const uint32_t* L, size_t n, bool aa,
                   int32_t* xyz_out, char* seq_out, double* sec_kernel, int reps);
bool zc_gpu_decode_feat(const ModelView& md, const uint8_t* zcd, size_t zcd_bytes, const uint64_t* off, const uint32_t* L, size_t n, int reps, double* sec_total, double* sec_decode);
bool zc_gpu_shortlist_bench(const ModelView& md, const uint8_t* zcd, size_t zb, const uint64_t* off, const uint32_t* L, size_t n, int nq, int K, bool check);
#endif

// ----------------------------------------------------------------------------- commands
static int cmd_encode(int argc, char** argv) {
    if (argc < 5) die("usage: encode MODEL IN.coords.bin OUTPREFIX ...");
    CModel md = load_model(argv[2]); vector<Entry> es = read_coords_bin(argv[3]); const string out = argv[4];
    string segf = arg_after(argc, argv, "--seg", ""); if (!segf.empty()) apply_seg(es, segf); else for (auto& e : es) breaks_from_ca(e);
    string namesf = arg_after(argc, argv, "--names", "");
    if (!namesf.empty()) { Map m(namesf); std::unordered_set<string> keep; string s((const char*)m.p, m.n); size_t p0 = 0;
        for (size_t p = 0; p <= s.size(); ++p) if (p == s.size() || s[p] == '\n' || s[p] == ' ' || s[p] == '\t') { if (p > p0) keep.insert(s.substr(p0, p - p0)); p0 = p + 1; }
        vector<Entry> k2; for (auto& e : es) if (keep.count(e.name)) k2.push_back(std::move(e)); es.swap(k2); }
    EncOpt o; double kappa = std::stod(arg_after(argc, argv, "--kappa", "0.2")); o.lam = kappa * md.delta * md.delta; o.beam = std::stoi(arg_after(argc, argv, "--beam", "8"));
    o.aa = std::stoi(arg_after(argc, argv, "--aa", "1")) != 0; o.rcand = std::stoi(arg_after(argc, argv, "--rcand", "1")); string statp = arg_after(argc, argv, "--stats", ""); o.stats = !statp.empty();
    int th = std::stoi(arg_after(argc, argv, "--threads", "32")); omp_set_num_threads(th);
    const size_t n = es.size(); vector<EncRes> R(n); size_t nres = 0; for (auto& e : es) nres += e.seq.size();
    double t0 = now();
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t i = 0; i < n; ++i) encode_entry(md, es[i], o, R[i]);
    double dt = now() - t0;
    // single-thread speed on a sample (first 300 entries or all), for the per-thread rate
    double t1 = now(); size_t r1 = 0; { size_t m = std::min<size_t>(n, 300); for (size_t i = 0; i < m; ++i) { EncRes tmp; encode_entry(md, es[i], o, tmp); r1 += es[i].seq.size(); } } double dt1 = now() - t1;
    vector<vector<uint8_t>*> pay(n); for (size_t i = 0; i < n; ++i) pay[i] = &R[i].payload;
    Store st; write_store(out, es, pay, o.aa, st);
    double sse = 0, maxd2 = 0, bsse = 0; size_t nb = 0; double bits[6] = {0}; size_t nbrk = 0;
    for (size_t i = 0; i < n; ++i) { sse += R[i].sse; maxd2 = std::max(maxd2, R[i].maxd2); bsse += R[i].bond_sse; nb += R[i].nbond; for (int k = 0; k < 6; ++k) bits[k] += R[i].bits[k]; nbrk += es[i].brk.size(); }
    double tot_bits_actual = 8.0 * st.zcd_bytes;
    const char* cat[5] = {"side", "cell", "bond", "jump", "aa"};
    FILE* rf = stdout; string rep = arg_after(argc, argv, "--report", ""); if (!rep.empty()) rf = fopen((rep + ".tmp").c_str(), "w");
    fprintf(rf, "{\n \"entries\": %zu, \"residues\": %zu, \"breaks\": %zu, \"delta\": %g, \"kappa\": %g, \"lambda\": %g, \"beam\": %d, \"aa\": %d,\n", n, nres, nbrk, md.delta, kappa, o.lam, o.beam, (int)o.aa);
    fprintf(rf, " \"rmsd\": %.5f, \"maxdev\": %.4f, \"bond_err_rms\": %.5f,\n", std::sqrt(sse / nres), std::sqrt(maxd2), std::sqrt(bsse / std::max<size_t>(nb, 1)));
    for (int k = 0; k < 5; ++k) fprintf(rf, " \"ideal_bpr_%s\": %.5f,\n", cat[k], bits[k] / nres);
    double ideal_all = bits[0] + bits[1] + bits[2] + bits[3] + bits[4];
    fprintf(rf, " \"ideal_bpr_total\": %.5f, \"actual_bpr_zcd\": %.5f, \"flush_bytes_per_entry\": 4, \"rans_overhead_bpr\": %.5f,\n", ideal_all / nres, tot_bits_actual / nres, (tot_bits_actual - ideal_all - 32.0 * n) / nres);
    fprintf(rf, " \"zcd_bytes\": %zu, \"zci_bytes\": %zu, \"znm_bytes\": %zu, \"model_bytes\": %zu,\n", st.zcd_bytes, st.zci_bytes, st.znm_bytes, md.file_bytes);
    fprintf(rf, " \"B_per_res_zcd\": %.5f, \"B_per_res_zcd_zci_znm\": %.5f, \"mean_L\": %.2f,\n", (double)st.zcd_bytes / nres, (double)(st.zcd_bytes + st.zci_bytes + st.znm_bytes) / nres, (double)nres / n);
    fprintf(rf, " \"bytes_per_entry_zci\": %.3f, \"bytes_per_entry_znm\": %.3f, \"bytes_per_entry_flush\": 4,\n", (double)st.zci_bytes / n, (double)st.znm_bytes / n);
    fprintf(rf, " \"enc_sec\": %.3f, \"enc_threads\": %d, \"enc_res_per_s\": %.0f, \"enc_res_per_s_1thread\": %.0f\n}\n", dt, th, nres / dt, r1 / dt1);
    if (rf != stdout) { fclose(rf); rename((rep + ".tmp").c_str(), rep.c_str()); fprintf(stderr, "report %s: rmsd %.4f bpr(actual zcd) %.4f ideal %.4f enc %.0f res/s (1 thread %.0f)\n", rep.c_str(), std::sqrt(sse / nres), tot_bits_actual / nres, ideal_all / nres, nres / dt, r1 / dt1); }
    string decf = arg_after(argc, argv, "--dec", "");
    if (!decf.empty()) {   // encoder-side decoded coordinates (canonical frame) as coords.bin
        vector<Entry> de(n); for (size_t i = 0; i < n; ++i) { de[i].name = es[i].name; de[i].seq = es[i].seq; size_t L = es[i].seq.size(); de[i].ca.resize(3 * L);
            for (size_t t = 0; t < 3 * L; ++t) de[i].ca[t] = (float)R[i].dec[t] / (float)(1 << QC); }
        write_coords_bin(decf, de);
    }
    if (o.stats) {
        vector<uint8_t> b, a; for (size_t i = 0; i < n; ++i) { const uint8_t* p = (const uint8_t*)R[i].st.data(); b.insert(b.end(), p, p + R[i].st.size() * sizeof(StatRec));
            const uint8_t* q = (const uint8_t*)R[i].aast.data(); a.insert(a.end(), q, q + R[i].aast.size() * 4); }
        write_file(statp + ".sym", b); write_file(statp + ".aa", a);
    }
    return 0;
}

static int cmd_decode(int argc, char** argv) {
    if (argc < 5) die("usage: decode MODEL STORE OUT.coords.bin [--gpu] [--threads N] [--reps R]");
    CModel md = load_model(argv[2]); Store st = read_store(argv[3]); const string out = argv[4];
    const bool gpu = has_flag(argc, argv, "--gpu"); int th = std::stoi(arg_after(argc, argv, "--threads", "32")); omp_set_num_threads(th);
    int reps = std::stoi(arg_after(argc, argv, "--reps", "1"));
    const size_t n = st.L.size(); Map zcd(string(argv[3]) + ".zcd"); if (zcd.n != st.zcd_bytes) die("zcd size");
    vector<uint64_t> roff(n + 1, 0); for (size_t i = 0; i < n; ++i) roff[i + 1] = roff[i] + st.L[i];
    vector<int32_t> xyz(3 * roff[n]); string seq(roff[n], 'X'); size_t nres = roff[n];
    double best = 1e30, kern = 0;
    vector<uint32_t> brkcnt(n, 0);
    for (int r = 0; r < reps; ++r) {
        double t0 = now();
        if (gpu) {
#ifdef ZC_CUDA
            double ks = 0; if (!zc_gpu_decode(view_of(md), zcd.p, zcd.n, st.off.data(), st.L.data(), n, st.aa, xyz.data(), &seq[0], &ks, 1)) die("gpu decode failed"); kern = ks;
#else
            die("built without CUDA");
#endif
        } else {
            int bad = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
            for (size_t i = 0; i < n; ++i) { vector<uint32_t> bk; if (!decode_entry(md, zcd.p + st.off[i], st.off[i + 1] - st.off[i], st.L[i], &xyz[3 * roff[i]], &seq[roff[i]], &bk, st.aa)) ++bad; brkcnt[i] = bk.size(); }
            if (bad) die(std::to_string(bad) + " entries failed to decode");
        }
        best = std::min(best, now() - t0);
    }
    fprintf(stderr, "decode %s: %zu entries %zu residues best %.3fs = %.0f res/s%s\n", gpu ? "GPU" : (std::to_string(th) + " threads").c_str(), n, nres, best, nres / best,
            gpu ? (" (kernel " + std::to_string(kern) + " s = " + std::to_string((long long)(nres / kern)) + " res/s)").c_str() : "");
    printf("{\"mode\": \"%s\", \"entries\": %zu, \"residues\": %zu, \"best_sec\": %.4f, \"res_per_s\": %.0f, \"kernel_sec\": %.4f}\n", gpu ? "gpu" : "cpu", n, nres, best, nres / best, kern);
    if (gpu && has_flag(argc, argv, "--shortlist")) {   // --shortlist K [--nq N] [--check]
#ifdef ZC_CUDA
        int K = std::stoi(arg_after(argc, argv, "--shortlist", "1000")), nq = std::stoi(arg_after(argc, argv, "--nq", "200"));
        if (!zc_gpu_shortlist_bench(view_of(md), zcd.p, zcd.n, st.off.data(), st.L.data(), n, nq, K, has_flag(argc, argv, "--check"))) die("shortlist bench failed");
#endif
    }
    if (gpu && has_flag(argc, argv, "--feat")) {
#ifdef ZC_CUDA
        double tt = 0, td = 0; if (!zc_gpu_decode_feat(view_of(md), zcd.p, zcd.n, st.off.data(), st.L.data(), n, reps, &tt, &td)) die("gpu decode+feat failed");
        printf("{\"mode\": \"gpu_decode_feat\", \"residues\": %zu, \"total_sec\": %.4f, \"res_per_s\": %.0f, \"decode_sec\": %.4f}\n", nres, tt, nres / tt, td);
#endif
    }
    vector<Entry> es(n);
    for (size_t i = 0; i < n; ++i) { es[i].name = st.names[i]; es[i].seq = st.aa ? seq.substr(roff[i], st.L[i]) : string(st.L[i], 'A'); es[i].ca.resize(3 * (size_t)st.L[i]);
        for (size_t t = 0; t < 3 * (size_t)st.L[i]; ++t) es[i].ca[t] = (float)xyz[3 * roff[i] + t] / (float)(1 << QC); }
    write_coords_bin(out, es);
    string sego = arg_after(argc, argv, "--seg-out", "");
    if (!sego.empty()) {   // int32 segment id per residue (CPU decode only re-reads breaks)
        vector<uint8_t> b; for (size_t i = 0; i < n; ++i) { vector<uint32_t> bk; vector<int32_t> tmp(3 * (size_t)st.L[i]); decode_entry(md, zcd.p + st.off[i], st.off[i + 1] - st.off[i], st.L[i], tmp.data(), nullptr, &bk, false);
            int32_t s = 0; size_t k = 0; for (uint32_t j = 0; j < st.L[i]; ++j) { if (k < bk.size() && bk[k] == j) { ++s; ++k; } b.insert(b.end(), (uint8_t*)&s, (uint8_t*)&s + 4); } }
        write_file(sego, b);
    }
    return 0;
}

static int cmd_cmp(int argc, char** argv) {
    if (argc < 4) die("usage: cmp A B");
    vector<Entry> a = read_coords_bin(argv[2]), b = read_coords_bin(argv[3]);
    if (a.size() != b.size()) { printf("DIFFER entry count %zu %zu\n", a.size(), b.size()); return 1; }
    size_t dc = 0, ds = 0, dn = 0, nres = 0; double maxd = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name) ++dn; if (a[i].seq != b[i].seq) ++ds; if (a[i].ca.size() != b[i].ca.size()) { ++dc; continue; }
        nres += a[i].seq.size(); bool d = memcmp(a[i].ca.data(), b[i].ca.data(), a[i].ca.size() * 4) != 0; dc += d;
        for (size_t t = 0; t < a[i].ca.size(); ++t) maxd = std::max(maxd, (double)std::fabs(a[i].ca[t] - b[i].ca[t]));
    }
    printf("{\"entries\": %zu, \"residues\": %zu, \"entries_coord_differ\": %zu, \"entries_seq_differ\": %zu, \"entries_name_differ\": %zu, \"max_abs_diff\": %g, \"bit_identical\": %s}\n",
           a.size(), nres, dc, ds, dn, maxd, (dc == 0 && ds == 0 && dn == 0) ? "true" : "false");
    return (dc || ds || dn) ? 1 : 0;
}

// Foldseek DB subset -> coords.bin (entries with index % mod == rem, in index order)
struct Idx { uint64_t off; uint32_t len; };
static vector<std::pair<uint32_t, Idx>> read_index(const string& path) {
    Map m(path); vector<std::pair<uint32_t, Idx>> v; const char* s = (const char*)m.p; const char* e = s + m.n;
    while (s < e) { char* q; unsigned long k = strtoul(s, &q, 10); s = q + 1; unsigned long long o = strtoull(s, &q, 10); s = q + 1; unsigned long l = strtoul(s, &q, 10); s = q; while (s < e && *s != '\n') ++s; ++s;
        v.push_back({(uint32_t)k, {o, (uint32_t)l}}); }
    return v;
}
static int cmd_fs2coords(int argc, char** argv) {
    const string db = argv[2], out = argv[3]; size_t mod = std::stoul(arg_after(argc, argv, "--mod", "50")), rem = std::stoul(arg_after(argc, argv, "--rem", "0")), mx = std::stoul(arg_after(argc, argv, "--max", "0"));
    auto ia = read_index(db + ".index"), ic = read_index(db + "_ca.index"), ih = read_index(db + "_h.index");
    if (ia.size() != ic.size() || ia.size() != ih.size()) die("index sizes differ");
    Map A(db), C(db + "_ca"), H(db + "_h"); vector<Entry> es; size_t skipped = 0;
    for (size_t i = rem; i < ia.size(); i += mod) {
        if (ia[i].first != ic[i].first || ia[i].first != ih[i].first) die("keys differ");
        Entry e; const Idx& a = ia[i].second; const Idx& c = ic[i].second; const Idx& h = ih[i].second;
        e.seq.assign((const char*)A.p + a.off, a.len - 1); while (!e.seq.empty() && (e.seq.back() == '\n' || e.seq.back() == 0)) e.seq.pop_back();
        string hd((const char*)H.p + h.off, h.len - 1); e.name = hd.substr(0, hd.find_first_of(" \t\n"));
        int L = (int)e.seq.size(); const uint8_t* r = C.p + c.off; size_t n = c.len - 1; e.ca.resize(3 * (size_t)L);
        if (L > 2 && (n == 6 * (size_t)L + 6 || n == 6 * (size_t)L + 7)) { size_t pos = 0;
            for (int k = 0; k < 3; ++k) { int32_t s; memcpy(&s, r + pos, 4); pos += 4; int64_t v = s; e.ca[k] = (float)((double)v / 1000.0);
                for (int j = 1; j < L; ++j) { int16_t dd; memcpy(&dd, r + pos, 2); pos += 2; v += dd; e.ca[3 * j + k] = (float)((double)v / 1000.0); } } }
        else if (n == 12 * (size_t)L || n == 12 * (size_t)L + 1) { for (int k = 0; k < 3; ++k) for (int j = 0; j < L; ++j) memcpy(&e.ca[3 * j + k], r + 4 * ((size_t)k * L + j), 4); }
        else { ++skipped; continue; }
        es.push_back(std::move(e)); if (mx && es.size() >= mx) break;
    }
    write_coords_bin(out, es); fprintf(stderr, "fs2coords: %zu entries (skipped %zu)\n", es.size(), skipped); return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) die("commands: encode decode fs2coords cmp");
    string c = argv[1];
    if (c == "encode") return cmd_encode(argc, argv);
    if (c == "decode") return cmd_decode(argc, argv);
    if (c == "fs2coords") return cmd_fs2coords(argc, argv);
    if (c == "cmp") return cmd_cmp(argc, argv);
    die("unknown command " + c);
}
