// laln: gapped local alignment in learned letters (+ the pair 3Di, amino acid), then 3D scores on the traces, for the candidates of a scan.
//   laln LETTERS.u8 PAIR.u16|- DB.off COORDS PROFILES QROWS.u32 SCAN.out K OUT THREADS SHIFT OPEN EXTEND [NQ STEP]
// PROFILES as for lscan2 (score units: 1/4 nat); SHIFT is taken off every aligned pair; the first residue of a gap costs OPEN, every further one EXTEND. NQ/STEP: every STEP-th query only.
// OUT: records {u32 query row, u32 target row, f32 alignment score, f32 tm_q, f32 tm_t, f32 lddt of the string alignment, f32 lddt of the final alignment, u16 aligned residues (strings), u16 (final)}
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
namespace tmx {
using namespace std;
#include "../../rescore3d/tmcore.h"
}
using std::vector; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Map { const char* p = nullptr; size_t n = 0; Map(const std::string& f) { int d = open(f.c_str(), O_RDONLY); struct stat s; if (d < 0 || fstat(d, &s)) { perror(f.c_str()); exit(1); } n = s.st_size; p = (const char*)mmap(0, n, PROT_READ, MAP_SHARED, d, 0); if (p == MAP_FAILED) { perror("mmap"); exit(1); } close(d); } };
struct Rec { uint32_t q, t; float s, tq, tt, l1, l2; uint16_t n1, n2; };
struct Hit { uint32_t t; float s; };
// C-alpha lDDT over the aligned residues: pairs within 15 A in the query, difference below 0.5, 1, 2, 4 A
static float lddt(const tmx::Chain& x, const tmx::Chain& y, const vector<int>& qi, const vector<int>& ti, vector<float>& w) {
  const int n = qi.size(); if (n < 4) return 0; w.resize(6 * n); float *a = w.data(), *b = a + n, *c = b + n, *d = c + n, *e = d + n, *f = e + n; for (int i = 0; i < n; ++i) { a[i] = x.x[qi[i]]; b[i] = x.y[qi[i]]; c[i] = x.z[qi[i]]; d[i] = y.x[ti[i]]; e[i] = y.y[ti[i]]; f[i] = y.z[ti[i]]; } float s = 0, m = 0;
  for (int i = 0; i < n; ++i) { float u = 0, v = 0; 
#pragma omp simd reduction(+ : u, v)
    for (int j = 0; j < n; ++j) { const float p = (a[i] - a[j]) * (a[i] - a[j]) + (b[i] - b[j]) * (b[i] - b[j]) + (c[i] - c[j]) * (c[i] - c[j]), q = (d[i] - d[j]) * (d[i] - d[j]) + (e[i] - e[j]) * (e[i] - e[j]) + (f[i] - f[j]) * (f[i] - f[j]), z = fabsf(sqrtf(p) - sqrtf(q)), k = (p < 225.f && p > 0.f) ? 1.f : 0.f; v += k; u += k * ((z < .5f) + (z < 1.f) + (z < 2.f) + (z < 4.f)); }
    s += u / 4; m += v; }
  return m > 0 ? s / m : 0; }
int main(int c, char** v) {
  if (c < 14) return 2; const double t0 = now(); Map A(v[1]), O(v[3]), X(std::string(v[4]) + ".xyz"), P(v[5]), Q(v[6]), S(v[7]); const bool two = strcmp(v[2], "-"); Map* B = two ? new Map(v[2]) : nullptr; const uint64_t* off = (const uint64_t*)O.p; const float* xyz = (const float*)X.p; const uint32_t* qr = (const uint32_t*)Q.p; const int nq = Q.n / 4; const size_t Ks = S.n / 8 / nq, K = std::min<size_t>(atoll(v[8]), Ks);
  omp_set_num_threads(atoi(v[10])); const int shift = atoi(v[11]), go = atoi(v[12]), ge = atoi(v[13]); const int step = c > 14 ? atoi(v[14]) : 1; vector<const int8_t*> P1(nq), P2(nq); vector<int> L(nq); { int n, w; memcpy(&n, P.p, 4); memcpy(&w, P.p + 4, 4); if (n != nq || w != (int)two) { fprintf(stderr, "profiles do not fit\n"); return 1; } const char* p = P.p + 8; for (int q = 0; q < nq; ++q) { memcpy(&L[q], p, 4); p += 4; P1[q] = (const int8_t*)p; p += 256ull * L[q]; P2[q] = (const int8_t*)p; if (two) p += 441ull * L[q]; } }
  const uint8_t* la = (const uint8_t*)A.p; const uint16_t* lb = two ? (const uint16_t*)B->p : nullptr; vector<vector<Rec>> R(nq); uint64_t cells = 0; double ta = 0, tb = 0; auto chain = [&](uint32_t k) { tmx::Chain y; y.L = off[k + 1] - off[k]; y.x = xyz + 3 * off[k]; y.y = y.x + y.L; y.z = y.y + y.L; return y; };
#pragma omp parallel reduction(+ : cells, ta, tb)
  { tmx::Buf b; vector<int> H, E, sc; vector<uint8_t> T; vector<float> w;
#pragma omp for schedule(dynamic, 1) collapse(2)
    for (int q = 0; q < nq; ++q) for (int part = 0; part < 16; ++part) { if (q % step) continue; vector<Rec> r; const int Lq = L[q]; const tmx::Chain x = chain(qr[q]); const float dq = tmx::d0of(x.L), iq = 1 / (dq * dq); const Hit* h = (const Hit*)S.p + (size_t)q * Ks;
      for (size_t k = part; k < K; k += 16) { const uint32_t t = h[k].t; if (t == qr[q]) continue; const double c0 = now(); const int Lt = off[t + 1] - off[t]; cells += (uint64_t)Lq * Lt; H.assign(Lq + 1, 0); E.assign(Lq + 1, -1000000); sc.resize(Lq); T.resize((size_t)Lq * Lt); int best = 0, bi = -1, bj = -1;
        for (int j = 0; j < Lt; ++j) { const int8_t* p1 = P1[q] + (size_t)la[off[t] + j] * Lq; if (two) { const int8_t* p2 = P2[q] + (size_t)lb[off[t] + j] * Lq; for (int i = 0; i < Lq; ++i) sc[i] = p1[i] + p2[i] - shift; } else for (int i = 0; i < Lq; ++i) sc[i] = p1[i] - shift;
          uint8_t* tr = T.data() + (size_t)j * Lq; int diag = 0, F = -1000000, left = 0;   // H[i + 1]: previous target residue; left: this one, query residue before
          for (int i = 0; i < Lq; ++i) { const int up = H[i + 1]; const int e1 = up - go, e2 = E[i + 1] - ge; const int e = std::max(e1, e2); E[i + 1] = e; const int f1 = left - go, f2 = F - ge; F = std::max(f1, f2); int m = diag + sc[i]; diag = up; int z = m > 0 ? m : 0; uint8_t d = m > 0 ? 1 : 0; d = e > z ? 2 : d; z = std::max(z, e); d = F > z ? 3 : d; z = std::max(z, F); tr[i] = d | (e2 > e1 ? 4 : 0) | (f2 > f1 ? 8 : 0); H[i + 1] = left = z; if (z > best) { best = z; bi = i; bj = j; } } }
        b.qi.clear(); b.ti.clear(); { int i = bi, j = bj, s = 0; while (i >= 0 && j >= 0) { const uint8_t d = T[(size_t)j * Lq + i]; if (s == 0) { const int m = d & 3; if (!m) break; if (m == 1) { b.qi.push_back(i); b.ti.push_back(j); --i; --j; } else s = m; } else if (s == 2) { if (!(d & 4)) s = 0; --j; } else { if (!(d & 8)) s = 0; --i; } } } std::reverse(b.qi.begin(), b.qi.end()); std::reverse(b.ti.begin(), b.ti.end()); const double c1 = now(); ta += c1 - c0;
        const tmx::Chain y = chain(t); Rec o{qr[q], t, (float)best, 0, 0, 0, 0, (uint16_t)std::min<size_t>(b.qi.size(), 65535), 0}; if (b.qi.size() >= 4) { o.l1 = lddt(x, y, b.qi, b.ti, w); const float dt = tmx::d0of(y.L), it = 1 / (dt * dt); tmx::Rot Z; tmx::load(b, x, y); float s = tmx::superpose(b, iq, Z, 0), bq = s / x.L, bt = 0; int n = b.qi.size();
          if (s > 0) { bt = tmx::tmw(b, n, Z, it, b.w.data()) / y.L;
            if (std::max(bq, bt) >= 0.2f) { for (int g = 0; g < 2; ++g) { tmx::realign(b, x, y, Z, iq); int m = b.qi.size(); if (m < 3) break; tmx::load(b, x, y); float t_ = tmx::tmw(b, m, Z, iq, b.w.data()); tmx::Rot R2 = Z; t_ = tmx::climb(b, m, iq, R2, 12, t_) / x.L; if (t_ > bq) { bool stop = t_ < bq * 1.002f; bq = t_; Z = R2; if (stop) break; } else break; }
              tmx::realign(b, x, y, Z, it); int m = b.qi.size(); if (m >= 3) { tmx::load(b, x, y); float t_ = tmx::tmw(b, m, Z, it, b.w.data()); tmx::Rot R2 = Z; bt = std::max(bt, tmx::climb(b, m, it, R2, 12, t_) / y.L); } }
            o.tq = bq; o.tt = bt; o.l2 = lddt(x, y, vector<int>(b.qi.begin(), b.qi.end()), vector<int>(b.ti.begin(), b.ti.end()), w); o.n2 = std::min<size_t>(b.qi.size(), 65535); } }
        r.push_back(o); tb += now() - c1; }
#pragma omp critical
      R[q].insert(R[q].end(), r.begin(), r.end()); } }
  FILE* f = fopen(v[9], "wb"); size_t n = 0; for (auto& r : R) { std::sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.t < b.t; }); fwrite(r.data(), sizeof(Rec), r.size(), f); n += r.size(); } if (fclose(f)) return 1; printf("{\"pairs\": %zu, \"cells\": %.3g, \"align_core_s\": %.0f, \"3d_core_s\": %.0f, \"wall_s\": %.1f}\n", n, (double)cells, ta, tb, now() - t0); return 0; }
