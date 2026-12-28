// zresc: second half of the search on the compact database. Reads the result of Foldseek's string alignment (3Di + amino acids, no coordinates), decodes the coarse C-alpha trace of every hit from the
// compact store, superposes the aligned pairs, improves the best TOPN by dynamic programming (tmcore.h), sorts by TM-score normalised by the query and writes the first MAXOUT hits.
// Compiled with -DZRESC_CUDA (and zdec.cu) the traces are decoded on the GPU; the results are identical.
// usage: zresc MODEL.zcm KEY2ID.u32 ALN_DB QUERY.lookup QUERIES.coords.bin OUT.tsv THREADS NDP TOPN MAXOUT STORE...    KEY2ID: target key -> store << 28 | entry
#define main zcodec_main
#include "../../h_codec/src/zcodec.cpp"
#undef main
#ifdef ZRESC_CUDA
#include "zdec.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#endif
#include <cmath>
#include <fstream>
#include <functional>
#include <memory>
#include <string_view>
#include <unordered_map>
namespace tmx {
using namespace std;
#include "tmcore.h"
}
struct Hit { uint32_t id; float s, k = 0; tmx::Rot R; const char* row; };
static Store open_store(const string& pre) {   // read_store without the names
    Store st; st.prefix = pre; Map m(pre + ".zci"); Cur c{m.p, m.p + m.n, "zci"}; c.p += 4; uint32_t n = c.get<uint32_t>(); st.aa = c.get<uint8_t>() != 0; uint32_t nck = c.get<uint32_t>(); c.p += (size_t)nck * 10;
    st.L.resize(n); st.off.resize(n + 1); st.off[0] = 0; for (uint32_t i = 0; i < n; ++i) { st.L[i] = (uint32_t)get_varint(c); st.off[i + 1] = st.off[i] + get_varint(c); } st.zcd_bytes = st.off[n]; return st;
}
// ranking: tm = TM-score normalised by the query; btm = bits of the string alignment x tm; max = tm x Lq / max(Lq, Lt); geo = tm x sqrt(Lq / Lt); bmax, bgeo = bits x those; bits = Foldseek's order
static float rank_key(const string& m, float s, float bits, float lq, float lt) {
    float g = m == "tm" || m == "btm" ? s : m == "max" || m == "bmax" ? s * lq / std::max(lq, lt) : m == "geo" || m == "bgeo" ? s * std::sqrt(lq / lt) : m == "bits" ? 1.f : -1.f; if (g < 0) die("unknown ranking " + m); return m[0] == 'b' ? g * bits : g;
}
int main(int c, char** v) {
    vector<string> MD; { string m = getenv("ZRESC_RANK") ? getenv("ZRESC_RANK") : "tm"; size_t a = 0; while (a <= m.size()) { size_t b = m.find(',', a); if (b == string::npos) b = m.size(); MD.push_back(m.substr(a, b - a)); a = b + 1; } }
    if (c < 12) die("usage: see source"); const double T0 = now(); const int th = atoi(v[7]), ndp = atoi(v[8]), topn = atoi(v[9]), maxout = atoi(v[10]), ns = c - 11; omp_set_num_threads(th);
    CModel md = load_model(v[1]); Map k2i(v[2]); const uint32_t* key = (const uint32_t*)k2i.p; vector<Store> S(ns); vector<std::unique_ptr<Map>> D(ns), N(ns);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < ns; ++i) { S[i] = open_store(v[11 + i]); D[i].reset(new Map(string(v[11 + i]) + ".zcd")); N[i].reset(new Map(string(v[11 + i]) + ".znm")); }
    // alignment result: one file or parts .0 .1 ..., offsets run through the parts
    vector<std::unique_ptr<Map>> A; vector<size_t> a0; size_t tot = 0; string ap = v[3];
    if (access(ap.c_str(), R_OK) == 0) { A.emplace_back(new Map(ap)); a0.push_back(0); tot = A[0]->n; } else for (int i = 0; access((ap + "." + std::to_string(i)).c_str(), R_OK) == 0; ++i) { struct stat sb; string f = ap + "." + std::to_string(i); if (stat(f.c_str(), &sb) || !sb.st_size) continue; A.emplace_back(new Map(f)); a0.push_back(tot); tot += A.back()->n; }
    struct QR { uint32_t k; size_t o, n; int q = -1; }; vector<QR> QS; { FILE* f = fopen((ap + ".index").c_str(), "r"); if (!f) die("index"); unsigned long long a, b, d; while (fscanf(f, "%llu %llu %llu", &a, &b, &d) == 3) QS.push_back({(uint32_t)a, (size_t)b, (size_t)d}); fclose(f); }
    std::unordered_map<string, int> want; vector<string> qn(QS.size()); { std::unordered_map<uint32_t, int> kk; for (size_t i = 0; i < QS.size(); ++i) kk[QS[i].k] = i; std::ifstream f(v[4]); string l; while (std::getline(f, l)) { size_t p = l.find('\t'), r = l.find('\t', p + 1); auto it = kk.find((uint32_t)atoll(l.c_str())); if (it != kk.end()) { qn[it->second] = l.substr(p + 1, r - p - 1); want[qn[it->second]] = it->second; } } }
    vector<tmx::Chain> Q(QS.size()); { Map m(v[5]); const char* p = (const char*)m.p; int n; memcpy(&n, p, 4); p += 4; for (int i = 0; i < n; ++i) { int k, L; memcpy(&k, p, 4); string nm(p + 4, k); p += 4 + k; memcpy(&L, p, 4); p += 4; auto it = want.find(nm); if (it != want.end()) Q[it->second].set(p, L); p += 14 * (size_t)L; } }
    const double T1 = now(); vector<vector<Hit>> H(QS.size() * MD.size()); double cd = 0, cs = 0, cp = 0, gd = 0, gw = 0; size_t pairs = 0, bad = 0;
    auto parse = [&](size_t z, vector<Hit>& h) { h.clear(); if (!Q[z].L) return; size_t w = 0; while (w + 1 < a0.size() && a0[w + 1] <= QS[z].o) ++w; const char *p = (const char*)A[w]->p + (QS[z].o - a0[w]), *e = p + QS[z].n - 1;
        while (p < e && *p) { Hit u; u.row = p; u.id = key[strtoul(p, nullptr, 10)]; h.push_back(u); p = (const char*)memchr(p, '\n', e - p); if (!p) break; ++p; } };
    auto len = [&](const Hit& u) { return (int)S[u.id >> 28].L[u.id & 0xfffffff]; };
    // superpose, realign and rank the hits of query z; co: coordinates of all hits, off: start of every hit in co
    auto rescore = [&](size_t z, vector<Hit>& h, const float* co, const size_t* off, tmx::Buf& b, double& cs, double& cp, size_t& bad) { const tmx::Chain& x = Q[z]; const float d0 = tmx::d0of(x.L), id2 = 1 / (d0 * d0); double t1 = now();
        auto chain = [&](size_t i) { tmx::Chain y; y.L = len(h[i]); y.x = co + off[i]; y.y = y.x + y.L; y.z = y.y + y.L; return y; };
        for (size_t i = 0; i < h.size(); ++i) { const tmx::Chain y = chain(i); const char* f = h[i].row; int qs = 0, ts = 0; for (int k = 0; k < 10; ++k) { while (*f != '\t') ++f; ++f; if (k == 3) qs = atoi(f); if (k == 6) ts = atoi(f); }
          b.qi.clear(); b.ti.clear(); int a = qs, d = ts, k = 0; for (; *f != '\n' && *f != '\t'; ++f) { if (*f >= '0' && *f <= '9') { k = 10 * k + *f - '0'; continue; } if (*f == 'M') while (k--) { b.qi.push_back(a++); b.ti.push_back(d++); } else if (*f == 'I') a += k; else d += k; k = 0; }
          if (a > x.L || d > y.L) { ++bad; h[i].s = 0; continue; } tmx::load(b, x, y); h[i].s = tmx::superpose(b, id2, h[i].R, 0) / x.L; }
        double t2 = now(); cs += t2 - t1; vector<int> o(h.size()); for (size_t i = 0; i < o.size(); ++i) o[i] = i; auto gt = [&](int a, int d) { return h[a].s > h[d].s; }; const int m = ndp ? std::min<int>(topn, o.size()) : 0; if (m) { std::partial_sort(o.begin(), o.begin() + m, o.end(), gt); }
        for (int i = 0; i < m; ++i) { Hit& u = h[o[i]]; if (u.s <= 0) continue; const tmx::Chain y = chain(o[i]); tmx::Rot R = u.R; for (int r = 0; r < ndp; ++r) { tmx::realign(b, x, y, R, id2); int n = b.qi.size(); if (n < 3) break; tmx::load(b, x, y); float s = tmx::tmw(b, n, R, id2, b.w.data()); s = tmx::climb(b, n, id2, R, 12, s) / x.L; bool more = s > u.s * 1.002f; if (s > u.s) { u.s = s; u.R = R; } if (!more) break; } }
        const int k = std::min<int>(maxout, h.size()); for (size_t m = 0; m < MD.size(); ++m) { for (Hit& u : h) { const char* f = (const char*)memchr(u.row, '\t', 32) + 1; u.k = rank_key(MD[m], u.s, atof(f), x.L, len(u)); }
          vector<Hit>& g = H[m * QS.size() + z]; g.resize(k); std::partial_sort_copy(h.begin(), h.end(), g.begin(), g.end(), [](const Hit& a, const Hit& d) { return a.k > d.k; }); } cp += now() - t2; };
#ifdef ZRESC_CUDA
    // One producer thread copies the compressed entries of the next batch of queries and decodes them on the GPU; the other threads take single queries from the decoded batches, so nobody waits for the slowest query
    // of a batch. A buffer is filled again when its last query is done.
    const size_t RES = getenv("ZRESC_BATCH_RES") ? strtoull(getenv("ZRESC_BATCH_RES"), 0, 10) : 48000000, ENT = RES / 16, BYT = 3 * RES; const int NB = 4;
    struct Batch { vector<size_t> q; vector<vector<Hit>> h; vector<vector<size_t>> off; float* co = 0; size_t left = 0; }; Batch B[NB]; std::mutex mu; std::condition_variable cv; std::deque<std::pair<int, size_t>> todo; bool end = false;
    std::thread prod([&] { double t = now(); zdec_init(view_of(md), RES, ENT, BYT); uint8_t* pz = (uint8_t*)zdec_pinned(BYT); for (Batch& b : B) b.co = (float*)zdec_pinned(12 * RES); gd += now() - t;
        vector<uint64_t> of, ro; vector<uint32_t> L, od; vector<Hit> next; size_t z = 0; int s = 0; bool have = false;
        while (z < QS.size()) { Batch& b = B[s]; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !b.left; }); } b.q.clear(); b.h.clear(); b.off.clear(); of.assign(1, 0); ro.assign(1, 0); L.clear();
            while (z < QS.size()) { if (!have) { parse(z, next); have = true; } size_t r = 0, y = 0; for (Hit& u : next) { const Store& st = S[u.id >> 28]; const uint32_t i = u.id & 0xfffffff; r += st.L[i]; y += st.off[i + 1] - st.off[i]; }
                if (ro.back() + r > RES || of.back() + y > BYT || L.size() + next.size() > ENT) { if (b.q.empty()) die("one query needs a larger ZRESC_BATCH_RES"); break; }
                vector<size_t> f; for (Hit& u : next) { const Store& st = S[u.id >> 28]; const uint32_t i = u.id & 0xfffffff; const size_t n = st.off[i + 1] - st.off[i]; memcpy(pz + of.back(), D[u.id >> 28]->p + st.off[i], n); f.push_back(3 * ro.back()); L.push_back(st.L[i]); of.push_back(of.back() + n); ro.push_back(ro.back() + st.L[i]); }
                b.q.push_back(z++); b.h.push_back(std::move(next)); b.off.push_back(std::move(f)); next.clear(); have = false; }
            od.resize(L.size()); { uint32_t mx = 0; for (uint32_t l : L) mx = std::max(mx, l); vector<uint32_t> c(mx + 2, 0); for (uint32_t l : L) ++c[mx - l + 1]; for (size_t i = 1; i < c.size(); ++i) c[i] += c[i - 1]; for (uint32_t i = 0; i < L.size(); ++i) od[c[mx - L[i]]++] = i; }
            double t = now(); if (zdec_run(pz, of.data(), L.data(), ro.data(), od.data(), L.size(), false, b.co)) die("decode"); gw += now() - t; { std::lock_guard<std::mutex> l(mu); b.left = b.q.size(); for (size_t i = 0; i < b.left; ++i) todo.push_back({s, i}); } cv.notify_all(); s = (s + 1) % NB; }
        { std::lock_guard<std::mutex> l(mu); end = true; } cv.notify_all(); });
    omp_set_num_threads(std::max(1, th - 1));
#pragma omp parallel reduction(+ : cs, cp, pairs, bad)
    { tmx::Buf f; for (;;) { std::pair<int, size_t> t; { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !todo.empty() || end; }); if (todo.empty()) break; t = todo.front(); todo.pop_front(); }
          Batch& b = B[t.first]; const size_t i = t.second; if (Q[b.q[i]].L) { pairs += b.h[i].size(); rescore(b.q[i], b.h[i], b.co, b.off[i].data(), f, cs, cp, bad); } else ++bad;
          bool last; { std::lock_guard<std::mutex> l(mu); last = !--b.left; } if (last) cv.notify_all(); } }
    prod.join(); omp_set_num_threads(th);
#else
#pragma omp parallel reduction(+ : cd, cs, cp, pairs, bad)
    { tmx::Buf b; vector<int32_t> xyz; string seq; vector<float> co; vector<size_t> off; vector<Hit> h;
#pragma omp for schedule(dynamic, 1)
      for (size_t z = 0; z < QS.size(); ++z) { if (!Q[z].L) { ++bad; continue; } co.clear(); off.clear(); double t = now(); parse(z, h);
        for (Hit& u : h) { const Store& s = S[u.id >> 28]; const uint32_t i = u.id & 0xfffffff; const int L = s.L[i]; if (xyz.size() < 3 * (size_t)L) { xyz.resize(3 * (size_t)L); seq.resize(L); } if (!decode_entry(md, D[u.id >> 28]->p + s.off[i], s.off[i + 1] - s.off[i], L, xyz.data(), &seq[0], nullptr, s.aa)) die("decode");
          size_t o = co.size(); off.push_back(o); co.resize(o + 3 * (size_t)L); float *X = &co[o], *Y = X + L, *Z = Y + L; const int32_t* I = xyz.data(); for (int j = 0; j < L; ++j) { X[j] = I[3 * j] * (1.f / (1 << QC)); Y[j] = I[3 * j + 1] * (1.f / (1 << QC)); Z[j] = I[3 * j + 2] * (1.f / (1 << QC)); } }
        cd += now() - t; pairs += h.size(); rescore(z, h, co.data(), off.data(), b, cs, cp, bad); } }
#endif
    const double T2 = now(); // names: only the blocks (256 names) that hold a reported hit
    vector<std::unordered_map<uint32_t, vector<string>>> nb(ns); vector<std::pair<int, uint32_t>> bl; for (auto& h : H) for (auto& u : h) { auto r = nb[u.id >> 28].try_emplace((u.id & 0xfffffff) / 256); if (r.second) bl.push_back({(int)(u.id >> 28), (u.id & 0xfffffff) / 256}); }
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t i = 0; i < bl.size(); ++i) { const Map& z = *N[bl[i].first]; uint32_t n; memcpy(&n, z.p + 4, 4); const uint32_t* bo = (const uint32_t*)(z.p + 8); const uint8_t* base = z.p + 8 + 4 * ((size_t)(n + 255) / 256 + 1); const uint32_t k = bl[i].second; size_t cap = ZSTD_getFrameContentSize(base + bo[k], bo[k + 1] - bo[k]); string s(cap, 0); size_t g = ZSTD_decompress(&s[0], cap, base + bo[k], bo[k + 1] - bo[k]); if (ZSTD_isError(g)) die("names"); vector<string>& o = nb[bl[i].first].find(k)->second; size_t p0 = 0; for (size_t p = 0; p < g; ++p) if (s[p] == '\n') { o.push_back(s.substr(p0, p - p0)); p0 = p + 1; } }
    vector<string> out(H.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (size_t z = 0; z < H.size(); ++z) { char t[64]; for (auto& u : H[z]) { snprintf(t, sizeof t, "\t%.4f\t%.4f\n", u.k, u.s); out[z] += qn[z % QS.size()] + "\t" + nb[u.id >> 28].find((u.id & 0xfffffff) / 256)->second[u.id & 255] + t; } }
    for (size_t m = 0; m < MD.size(); ++m) { FILE* f = fopen((MD.size() == 1 ? string(v[6]) : string(v[6]) + "." + MD[m] + ".tsv").c_str(), "w"); if (!f) die("out"); for (size_t z = 0; z < QS.size(); ++z) fwrite(out[m * QS.size() + z].data(), 1, out[m * QS.size() + z].size(), f); fclose(f); } const double T3 = now();
    printf("{\"queries\": %zu, \"pairs\": %zu, \"bad\": %zu, \"threads\": %d, \"ndp\": %d, \"topn\": %d, \"open_s\": %.3f, \"work_s\": %.3f, \"output_s\": %.3f, \"decode_cpu_s\": %.2f, \"superpose_cpu_s\": %.2f, \"dp_cpu_s\": %.2f, \"gpu_setup_s\": %.3f, \"gpu_decode_s\": %.3f, \"total_s\": %.3f, \"ms_per_query\": %.2f}\n", QS.size(), pairs, bad, th, ndp, topn, T1 - T0, T2 - T1, T3 - T2, cd, cs, cp, gd, gw, T3 - T0, 1000 * (T3 - T0) / QS.size());
}
