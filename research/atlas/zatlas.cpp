// zatlas: ranks the all-against-all of the atlas. Same superposition and dynamic programming as zresc.cpp (rescore3d), but all traces are decoded once and both normalisations of the TM-score are written.
//   zatlas decode MODEL KEY2ID.u32 OUT THREADS STORE...      -> OUT.xyz (float x[L] y[L] z[L] per key), OUT.off (uint64 residue offsets)
//   zatlas rank COORDS ALN_DB QMAP.u32 OUT.bin THREADS TMIN  -> records {u32 q, u32 t, float tm_q, float tm_t, u16 n_aligned, u16 cov (pairs within 5 A)}; keys of the padded database
//   zatlas trim COORDS SCAN_DB QMAP.u32 OUT_DB ALL            -> scan result without the targets after the first ALL whose length differs more than twofold (TM-score by the longer chain < 0.5)
// QMAP: key of the query database -> key of the padded database. Hits with max(tm_q, tm_t) >= TMIN are written. Hits are realigned (two rounds) if the superposition of the string alignment gives max >= 0.3.
#define main zcodec_main
#include "/home/noahh/frontier_testbed/zerop_master/h_codec/src/zcodec.cpp"
#undef main
#include <cmath>
#include <memory>
namespace tmx {
using namespace std;
#include "../../rescore3d/tmcore.h"
}
static Store open_store(const string& pre) { Store st; st.prefix = pre; Map m(pre + ".zci"); Cur c{m.p, m.p + m.n, "zci"}; c.p += 4; uint32_t n = c.get<uint32_t>(); st.aa = c.get<uint8_t>() != 0; uint32_t nck = c.get<uint32_t>(); c.p += (size_t)nck * 10;
    st.L.resize(n); st.off.resize(n + 1); st.off[0] = 0; for (uint32_t i = 0; i < n; ++i) { st.L[i] = (uint32_t)get_varint(c); st.off[i + 1] = st.off[i] + get_varint(c); } st.zcd_bytes = st.off[n]; return st; }
struct Rec { uint32_t q, t; float tq, tt; uint16_t n, c; };
static int dec(int c, char** v) { CModel md = load_model(v[2]); Map k2i(v[3]); const uint32_t* key = (const uint32_t*)k2i.p; const size_t n = k2i.n / 4; int ns = c - 6; omp_set_num_threads(atoi(v[5])); vector<Store> S(ns); vector<std::unique_ptr<Map>> D(ns);
    for (int i = 0; i < ns; ++i) { S[i] = open_store(v[6 + i]); D[i].reset(new Map(string(v[6 + i]) + ".zcd")); }
    vector<uint64_t> off(n + 1, 0); for (size_t i = 0; i < n; ++i) off[i + 1] = off[i] + S[key[i] >> 28].L[key[i] & 0xfffffff]; FILE* f = fopen((string(v[4]) + ".off").c_str(), "w"); fwrite(off.data(), 8, n + 1, f); fclose(f);
    f = fopen((string(v[4]) + ".xyz").c_str(), "w+"); if (ftruncate(fileno(f), off[n] * 12)) die("size"); float* o = (float*)mmap(0, off[n] * 12, PROT_READ | PROT_WRITE, MAP_SHARED, fileno(f), 0); if (o == MAP_FAILED) die("mmap"); size_t bad = 0;
#pragma omp parallel reduction(+ : bad)
    { vector<int32_t> x; string q;
#pragma omp for schedule(dynamic, 256)
      for (size_t i = 0; i < n; ++i) { const Store& s = S[key[i] >> 28]; const uint32_t e = key[i] & 0xfffffff; const int L = s.L[e]; if (x.size() < 3 * (size_t)L) { x.resize(3 * (size_t)L); q.resize(L); } const uint8_t* p = D[key[i] >> 28]->p; if (!decode_entry(md, p + s.off[e], s.off[e + 1] - s.off[e], L, x.data(), &q[0], nullptr, s.aa)) { ++bad; continue; }
        float* y = o + 3 * off[i]; for (int j = 0; j < L; ++j) for (int d = 0; d < 3; ++d) y[d * L + j] = x[3 * j + d] * (1.f / (1 << QC)); } }
    printf("{\"entries\": %zu, \"residues\": %zu, \"bad\": %zu}\n", n, (size_t)off[n], bad); return bad > 0; }
static int rank(int c, char** v) { if (c < 8) die("usage"); const double T0 = now(); string pre = v[2], ap = v[3]; Map X(pre + ".xyz"), O(pre + ".off"), QM(v[4]); const float* xyz = (const float*)X.p; const uint64_t* off = (const uint64_t*)O.p; const uint32_t* qm = (const uint32_t*)QM.p; omp_set_num_threads(atoi(v[6])); const float tmin = atof(v[7]);
    vector<std::unique_ptr<Map>> A; vector<size_t> a0; size_t tot = 0; for (int i = -1;; ++i) { string f = i < 0 ? ap : ap + "." + std::to_string(i); struct stat sb; if (stat(f.c_str(), &sb)) { if (i < 0) continue; break; } a0.push_back(tot); tot += sb.st_size; A.emplace_back(sb.st_size ? new Map(f) : nullptr); if (i < 0) break; }
    struct QR { uint32_t k; size_t o, n; }; vector<QR> Q; { FILE* f = fopen((ap + ".index").c_str(), "r"); if (!f) die("index"); unsigned long long a, b, d; while (fscanf(f, "%llu %llu %llu", &a, &b, &d) == 3) Q.push_back({(uint32_t)a, (size_t)b, (size_t)d}); fclose(f); }
    auto chain = [&](uint32_t k) { tmx::Chain y; y.L = off[k + 1] - off[k]; y.x = xyz + 3 * off[k]; y.y = y.x + y.L; y.z = y.y + y.L; return y; }; FILE* out = fopen((string(v[5]) + ".part").c_str(), "w"); if (!out) die("out"); size_t pairs = 0, kept = 0, bad = 0;
#pragma omp parallel reduction(+ : pairs, kept, bad)
    { tmx::Buf b; vector<Rec> r;
#pragma omp for schedule(dynamic, 8)
      for (size_t z = 0; z < Q.size(); ++z) { const uint32_t qk = qm[Q[z].k]; const tmx::Chain x = chain(qk); const float dq = tmx::d0of(x.L), iq = 1 / (dq * dq); size_t w = 0; while (w + 1 < a0.size() && a0[w + 1] <= Q[z].o) ++w; if (Q[z].n < 2) continue;
        const char *p = (const char*)A[w]->p + (Q[z].o - a0[w]), *e = p + Q[z].n - 1;
        while (p < e && *p) { const char* f = p; const uint32_t tk = strtoul(p, nullptr, 10); p = (const char*)memchr(p, '\n', e - p); p = p ? p + 1 : e; if (tk == qk) continue; ++pairs; const tmx::Chain y = chain(tk); int qs = 0, ts = 0; for (int k = 0; k < 10; ++k) { while (*f != '\t') ++f; ++f; if (k == 3) qs = atoi(f); if (k == 6) ts = atoi(f); }
          b.qi.clear(); b.ti.clear(); int a = qs, d = ts, k = 0; for (; *f != '\n' && *f != '\t'; ++f) { if (*f >= '0' && *f <= '9') { k = 10 * k + *f - '0'; continue; } if (*f == 'M') while (k--) { b.qi.push_back(a++); b.ti.push_back(d++); } else if (*f == 'I') a += k; else if (*f == 'D') d += k; else break; k = 0; }
          if (a > x.L || d > y.L) { ++bad; continue; } const float dt = tmx::d0of(y.L), it = 1 / (dt * dt); tmx::Rot R; tmx::load(b, x, y); float s = tmx::superpose(b, iq, R, 0), bt = 0, bq = s / x.L; int n = b.qi.size(); if (s <= 0) continue; 
          bt = tmx::tmw(b, n, R, it, b.w.data()) / y.L; if (std::max(bq, bt) < 0.3f) continue;
          for (int g = 0; g < 2; ++g) { tmx::realign(b, x, y, R, iq); int m = b.qi.size(); if (m < 3) break; tmx::load(b, x, y); float t = tmx::tmw(b, m, R, iq, b.w.data()); tmx::Rot R2 = R; t = tmx::climb(b, m, iq, R2, 12, t) / x.L; if (t > bq) { bool stop = t < bq * 1.002f; bq = t; R = R2; if (stop) break; } else break; }
          tmx::realign(b, x, y, R, it); int m = b.qi.size(); if (m >= 3) { tmx::load(b, x, y); float t = tmx::tmw(b, m, R, it, b.w.data()); tmx::Rot R2 = R; bt = std::max(bt, tmx::climb(b, m, it, R2, 12, t) / y.L); n = m; }
          if (std::max(bq, bt) < tmin) continue; int cv = 0; tmx::tmw(b, n, R, 1 / 25.f, b.w.data()); for (int i = 0; i < n; ++i) cv += b.w[i] >= 0.25f; r.push_back({qk, tk, bq, bt, (uint16_t)std::min(n, 65535), (uint16_t)std::min(cv, 65535)}); ++kept; }
        if (r.size() > 100000) {
#pragma omp critical
          fwrite(r.data(), sizeof(Rec), r.size(), out); r.clear(); } }
#pragma omp critical
      fwrite(r.data(), sizeof(Rec), r.size(), out); }
    if (fclose(out) || rename((string(v[5]) + ".part").c_str(), v[5])) die("write"); printf("{\"queries\": %zu, \"pairs\": %zu, \"kept\": %zu, \"bad\": %zu, \"wall_s\": %.1f}\n", Q.size(), pairs, kept, bad, now() - T0); return 0; }
static int trim(int c, char** v) { if (c < 7) die("usage"); string pre = v[2], ap = v[3], op = v[5]; const int all = atoi(v[6]); Map O(pre + ".off"), QM(v[4]); const uint64_t* off = (const uint64_t*)O.p; const uint32_t* qm = (const uint32_t*)QM.p; auto len = [&](uint32_t k) { return off[k + 1] - off[k]; };
    vector<std::unique_ptr<Map>> A; vector<size_t> a0; size_t tot = 0; for (int i = -1;; ++i) { string f = i < 0 ? ap : ap + "." + std::to_string(i); struct stat sb; if (stat(f.c_str(), &sb)) { if (i < 0) continue; break; } a0.push_back(tot); tot += sb.st_size; A.emplace_back(sb.st_size ? new Map(f) : nullptr); if (i < 0) break; }
    FILE *f = fopen((ap + ".index").c_str(), "r"), *o = fopen(op.c_str(), "w"), *x = fopen((op + ".index").c_str(), "w"); if (!f || !o || !x) die("open"); unsigned long long k, b, n; size_t at = 0, in = 0, kept = 0; string r;
    while (fscanf(f, "%llu %llu %llu", &k, &b, &n) == 3) { size_t w = 0; while (w + 1 < a0.size() && a0[w + 1] <= b) ++w; const char *p = (const char*)A[w]->p + (b - a0[w]), *e = p + n - 1; const size_t lq = len(qm[k]); int i = 0; r.clear();
        while (p < e && *p) { const char* g = (const char*)memchr(p, '\n', e - p); g = g ? g + 1 : e; const size_t lt = len(strtoul(p, nullptr, 10)); ++in; if (i++ < all || 2 * std::min(lq, lt) >= std::max(lq, lt)) { r.append(p, g - p); ++kept; } p = g; }
        r.push_back(0); fwrite(r.data(), 1, r.size(), o); fprintf(x, "%llu\t%zu\t%zu\n", k, at, r.size()); at += r.size(); }
    fclose(f); if (fclose(o) || fclose(x)) die("write"); printf("{\"in\": %zu, \"kept\": %zu}\n", in, kept); return 0; }
int main(int c, char** v) { if (c < 6) die("usage: see source"); string m = v[1]; return m == "decode" ? dec(c, v) : m == "rank" ? rank(c, v) : m == "trim" ? trim(c, v) : 2; }
