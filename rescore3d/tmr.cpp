// tmr: rescore the hits of a string alignment by TM-score on decoded C-alpha traces (E24, 2026-12-23).
// Step 1: superpose the aligned pairs of the given alignment. The maximum of sum 1/(1+d^2/d0^2) is a fixed point of the weighted Kabsch fit with
// weights 1/(1+d^2/d0^2)^2, so we iterate that fit from a few start segments (all pairs, halves, quarters). Step 2 (best TOPN of a query by step 1): global alignment on
// 1/(1+d^2/d0^2) after superposition (gap opening 0.6, no extension, as TM-align), then step 1 again on the new pairs; NDP rounds. Score: TM normalised by the query.
// usage: tmr QUERIES.coords.bin ALN.tsv OUT.tsv THREADS NDP TOPN SEEDS TARGETS.coords.bin...      ALN: query target qstart tstart cigar bits (1-based, grouped by query)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
using namespace std;
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void die(const string& s) { fprintf(stderr, "tmr: %s\n", s.c_str()); exit(1); }
struct Map { const char* p; size_t n; Map(const string& f) { int d = open(f.c_str(), O_RDONLY); struct stat s; if (d < 0 || fstat(d, &s)) die("open " + f); n = s.st_size; p = (const char*)mmap(0, n, PROT_READ, MAP_PRIVATE, d, 0); if (p == MAP_FAILED) die("mmap " + f); close(d); } };
#include "tmcore.h"
struct Hit { int t; int qs, ts; string_view cig; string_view bits; float s1 = 0, s2 = 0; Rot R; };
int main(int c, char** v) {
  if (c < 9) die("usage: see source"); double T0 = now(); int th = atoi(v[4]), ndp = atoi(v[5]), topn = atoi(v[6]), seeds = atoi(v[7]); omp_set_num_threads(th);
  Map A(v[2]); unordered_map<string_view, int> qid, tid; vector<string_view> qn, tn; vector<vector<Hit>> H;
  for (const char *p = A.p, *e = A.p + A.n; p < e;) { string_view f[6]; for (int i = 0; i < 6; ++i) { const char* s = p; while (p < e && *p != '\t' && *p != '\n') ++p; f[i] = string_view(s, p - s); ++p; }
    auto a = qid.try_emplace(f[0], (int)qn.size()); if (a.second) { qn.push_back(f[0]); H.emplace_back(); } auto b = tid.try_emplace(f[1], (int)tn.size()); if (b.second) tn.push_back(f[1]); Hit h; h.t = b.first->second; h.qs = atoi(f[2].data()) - 1; h.ts = atoi(f[3].data()) - 1; h.cig = f[4]; h.bits = f[5]; H[a.first->second].push_back(h); }
  vector<Chain> Q(qn.size()), T(tn.size());
  auto rd = [&](const char* f, unordered_map<string_view, int>& id, vector<Chain>& C) { Map m(f); const char* p = m.p; int n; memcpy(&n, p, 4); p += 4; for (int i = 0; i < n; ++i) { int k, L; memcpy(&k, p, 4); string_view nm(p + 4, k); p += 4 + k; memcpy(&L, p, 4); p += 4; auto it = id.find(nm); if (it != id.end() && !C[it->second].L) C[it->second].set(p, L); p += 14 * (size_t)L; } munmap((void*)m.p, m.n); };
  rd(v[1], qid, Q);
#pragma omp parallel for schedule(dynamic, 1) num_threads(8)
  for (int i = 8; i < c; ++i) rd(v[i], tid, T);
  size_t mq = 0, mt = 0; for (auto& x : Q) mq += !x.L; for (auto& x : T) mt += !x.L; vector<pair<int, int>> P; for (int q = 0; q < (int)H.size(); ++q) for (int i = 0; i < (int)H[q].size(); ++i) P.push_back({q, i});
  double T1 = now(); size_t bad = 0;
#pragma omp parallel
  { Buf b;
#pragma omp for schedule(dynamic, 64) reduction(+ : bad)
    for (size_t z = 0; z < P.size(); ++z) { int q = P[z].first; Hit& h = H[q][P[z].second]; const Chain &x = Q[q], &y = T[h.t]; if (!x.L || !y.L) continue; b.qi.clear(); b.ti.clear(); int i = h.qs, j = h.ts, k = 0;
      for (char ch : h.cig) { if (ch >= '0' && ch <= '9') { k = 10 * k + ch - '0'; continue; } if (ch == 'M') while (k--) { b.qi.push_back(i++); b.ti.push_back(j++); } else if (ch == 'I') i += k; else j += k; k = 0; }
      if (i > x.L || j > y.L) { ++bad; continue; }
      float d0 = d0of(x.L), id2 = 1 / (d0 * d0); load(b, x, y); h.s1 = superpose(b, id2, h.R, seeds) / x.L; h.s2 = h.s1; } }
  double T2 = now(); size_t nd = 0;
  if (ndp > 0) { vector<pair<int, int>> P2; for (int q = 0; q < (int)H.size(); ++q) { vector<int> o(H[q].size()); for (size_t i = 0; i < o.size(); ++i) o[i] = i; int k = min((int)o.size(), topn); partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return H[q][a].s1 > H[q][b].s1; }); for (int i = 0; i < k; ++i) if (H[q][o[i]].s1 > 0) P2.push_back({q, o[i]}); } nd = P2.size();
#pragma omp parallel
    { Buf b;
#pragma omp for schedule(dynamic, 16)
      for (size_t z = 0; z < P2.size(); ++z) { int q = P2[z].first; Hit& h = H[q][P2[z].second]; const Chain &x = Q[q], &y = T[h.t]; float d0 = d0of(x.L), id2 = 1 / (d0 * d0); Rot R = h.R;
        for (int r = 0; r < ndp; ++r) { realign(b, x, y, R, id2); int n = b.qi.size(); if (n < 3) break; load(b, x, y); float s = tmw(b, n, R, id2, b.w.data()); s = climb(b, n, id2, R, 12, s) / x.L; bool more = s > h.s2 * 1.002f; if (s > h.s2) { h.s2 = s; h.R = R; } if (!more) break; } } } }
  double T3 = now(); FILE* o = fopen(v[3], "w"); if (!o) die("out");
  for (int q = 0; q < (int)H.size(); ++q) for (auto& h : H[q]) fprintf(o, "%.*s\t%.*s\t%.4f\t%.4f\t%.*s\n", (int)qn[q].size(), qn[q].data(), (int)tn[h.t].size(), tn[h.t].data(), h.s2, h.s1, (int)h.bits.size(), h.bits.data());
  fclose(o); printf("{\"queries\": %zu, \"pairs\": %zu, \"dp_pairs\": %zu, \"threads\": %d, \"ndp\": %d, \"topn\": %d, \"seeds\": %d, \"missing_queries\": %zu, \"missing_targets\": %zu, \"bad_alignments\": %zu, \"load_s\": %.3f, \"superpose_s\": %.3f, \"dp_s\": %.3f, \"ms_per_query\": %.2f}\n", H.size(), P.size(), nd, th, ndp, topn, seeds, mq, mt, bad, T1 - T0, T2 - T1, T3 - T2, 1000 * (T3 - T1) / H.size());
}
