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
#include <immintrin.h>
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
// 16 x 16 transpose of 16-bit numbers
static inline void tr16(const __m256i* r, __m256i* o) {
  __m256i w[16]; for (int g = 0; g < 16; g += 8) { const __m256i* q = r + g; __m256i t[8], u[8]; for (int i = 0; i < 4; ++i) { t[2 * i] = _mm256_unpacklo_epi16(q[2 * i], q[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_epi16(q[2 * i], q[2 * i + 1]); }
    for (int i = 0; i < 2; ++i) { u[4 * i] = _mm256_unpacklo_epi32(t[4 * i], t[4 * i + 2]); u[4 * i + 1] = _mm256_unpackhi_epi32(t[4 * i], t[4 * i + 2]); u[4 * i + 2] = _mm256_unpacklo_epi32(t[4 * i + 1], t[4 * i + 3]); u[4 * i + 3] = _mm256_unpackhi_epi32(t[4 * i + 1], t[4 * i + 3]); }
    for (int i = 0; i < 4; ++i) { w[g + 2 * i] = _mm256_unpacklo_epi64(u[i], u[4 + i]); w[g + 2 * i + 1] = _mm256_unpackhi_epi64(u[i], u[4 + i]); } }
  for (int i = 0; i < 8; ++i) { o[i] = _mm256_permute2x128_si256(w[i], w[8 + i], 0x20); o[i + 8] = _mm256_permute2x128_si256(w[i], w[8 + i], 0x31); } }
// One query against 16 targets (AVX2, 16-bit). Same recurrence, same order and same ties as the scalar loop in main; trace byte of lane l: T[(j * Lq + i) * 16 + l]. A best score at the 16-bit limit must be redone by the scalar loop.
struct Work { vector<__m256i> H, E, S; vector<uint8_t> T; };
static void dp16(const int8_t* P1, const int8_t* P2, int Lp, int Lq, const uint8_t* const* la, const uint16_t* const* lb, const int* Lt, int shift, int go, int ge, Work& W, int* best, int* bi, int* bj) {
  const int M = *std::max_element(Lt, Lt + 16); W.H.assign(Lq + 1, _mm256_setzero_si256()); W.E.assign(Lq + 1, _mm256_set1_epi16(-30000)); W.S.resize(Lp); W.T.resize((size_t)M * Lq * 16); __m256i *H = W.H.data(), *E = W.E.data(), *S = W.S.data(); const __m256i z0 = _mm256_setzero_si256(), vo = _mm256_set1_epi16(go), ve = _mm256_set1_epi16(ge), vs = _mm256_set1_epi16(shift), one = _mm256_set1_epi16(1), low = _mm256_set1_epi16(-30000), c4 = _mm256_set1_epi16(4), c8 = _mm256_set1_epi16(8), c2 = _mm256_set1_epi16(2), c3 = _mm256_set1_epi16(3); __m256i B = z0, I = _mm256_set1_epi16(-1), J = I;
  for (int j = 0; j < M; ++j) { const int8_t *p1[16], *p2[16]; for (int l = 0; l < 16; ++l) { p1[l] = j < Lt[l] ? P1 + (size_t)la[l][j] * Lp : nullptr; p2[l] = P2 && p1[l] ? P2 + (size_t)lb[l][j] * Lp : nullptr; }
    for (int i = 0; i < Lp; i += 16) { __m256i r[16]; for (int l = 0; l < 16; ++l) { if (!p1[l]) { r[l] = low; continue; } __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p1[l] + i))); if (p2[l]) x = _mm256_add_epi16(x, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p2[l] + i)))); r[l] = _mm256_sub_epi16(x, vs); } tr16(r, S + i); }
    uint8_t* tr = W.T.data() + (size_t)j * Lq * 16; __m256i diag = z0, F = low, left = z0; const __m256i vj = _mm256_set1_epi16(j);
    for (int i = 0; i < Lq; ++i) { const __m256i up = H[i + 1], e1 = _mm256_subs_epi16(up, vo), e2 = _mm256_subs_epi16(E[i + 1], ve), e = _mm256_max_epi16(e1, e2); E[i + 1] = e; const __m256i f1 = _mm256_subs_epi16(left, vo), f2 = _mm256_subs_epi16(F, ve); F = _mm256_max_epi16(f1, f2); const __m256i m = _mm256_adds_epi16(diag, S[i]); diag = up;
      __m256i z = _mm256_max_epi16(m, z0), d = _mm256_and_si256(_mm256_cmpgt_epi16(m, z0), one); d = _mm256_blendv_epi8(d, c2, _mm256_cmpgt_epi16(e, z)); z = _mm256_max_epi16(z, e); d = _mm256_blendv_epi8(d, c3, _mm256_cmpgt_epi16(F, z)); z = _mm256_max_epi16(z, F); d = _mm256_or_si256(d, _mm256_or_si256(_mm256_and_si256(_mm256_cmpgt_epi16(e2, e1), c4), _mm256_and_si256(_mm256_cmpgt_epi16(f2, f1), c8)));
      _mm_storeu_si128((__m128i*)(tr + 16 * i), _mm_packus_epi16(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1))); H[i + 1] = left = z; const __m256i g = _mm256_cmpgt_epi16(z, B); B = _mm256_max_epi16(B, z); I = _mm256_blendv_epi8(I, _mm256_set1_epi16(i), g); J = _mm256_blendv_epi8(J, vj, g); } }
  alignas(32) int16_t x[16], y[16], w[16]; _mm256_store_si256((__m256i*)x, B); _mm256_store_si256((__m256i*)y, I); _mm256_store_si256((__m256i*)w, J); for (int l = 0; l < 16; ++l) { best[l] = x[l]; bi[l] = y[l]; bj[l] = w[l]; } }
int main(int c, char** v) {
  if (c < 14) return 2; const double t0 = now(); Map A(v[1]), O(v[3]), X(std::string(v[4]) + ".xyz"), P(v[5]), Q(v[6]), S(v[7]); const bool two = strcmp(v[2], "-"); Map* B = two ? new Map(v[2]) : nullptr; const uint64_t* off = (const uint64_t*)O.p; const float* xyz = (const float*)X.p; const uint32_t* qr = (const uint32_t*)Q.p; const int nq = Q.n / 4; const size_t Ks = S.n / 8 / nq, K = std::min<size_t>(atoll(v[8]), Ks);
  omp_set_num_threads(atoi(v[10])); const int shift = atoi(v[11]), go = atoi(v[12]), ge = atoi(v[13]); const int step = c > 14 ? atoi(v[14]) : 1; vector<const int8_t*> P1(nq), P2(nq); vector<int> L(nq); { int n, w; memcpy(&n, P.p, 4); memcpy(&w, P.p + 4, 4); if (n != nq || w != (int)two) { fprintf(stderr, "profiles do not fit\n"); return 1; } const char* p = P.p + 8; for (int q = 0; q < nq; ++q) { memcpy(&L[q], p, 4); p += 4; P1[q] = (const int8_t*)p; p += 256ull * L[q]; P2[q] = (const int8_t*)p; if (two) p += 441ull * L[q]; } }
  const uint8_t* la = (const uint8_t*)A.p; const uint16_t* lb = two ? (const uint16_t*)B->p : nullptr; vector<vector<Rec>> R(nq); uint64_t cells = 0; double ta = 0, tb = 0; auto chain = [&](uint32_t k) { tmx::Chain y; y.L = off[k + 1] - off[k]; y.x = xyz + 3 * off[k]; y.y = y.x + y.L; y.z = y.y + y.L; return y; };
#pragma omp parallel reduction(+ : cells, ta, tb)
  { tmx::Buf b; Work G; vector<int> H, E, sc; vector<uint8_t> T; vector<float> w;
#pragma omp for schedule(dynamic, 1) collapse(2)
    for (int q = 0; q < nq; ++q) for (int part = 0; part < 16; ++part) { if (q % step) continue; vector<Rec> r; const int Lq = L[q]; const tmx::Chain x = chain(qr[q]); const float dq = tmx::d0of(x.L), iq = 1 / (dq * dq); const Hit* h = (const Hit*)S.p + (size_t)q * Ks;
      vector<uint32_t> C; for (size_t k = part; k < K; k += 16) if (h[k].t != qr[q]) C.push_back(h[k].t); std::sort(C.begin(), C.end(), [&](uint32_t a, uint32_t b) { const uint64_t x = off[a + 1] - off[a], y = off[b + 1] - off[b]; return x != y ? x > y : a < b; }); int gb[16], gi[16], gj[16]; const int Lp = (Lq + 15) / 16 * 16;
      vector<int8_t> Q1((size_t)256 * Lp, 0), Q2(two ? (size_t)441 * Lp : 0, 0); for (int k = 0; k < 256; ++k) memcpy(&Q1[(size_t)k * Lp], P1[q] + (size_t)k * Lq, Lq); if (two) for (int k = 0; k < 441; ++k) memcpy(&Q2[(size_t)k * Lp], P2[q] + (size_t)k * Lq, Lq);
      for (size_t k = 0; k < C.size(); ++k) { const uint32_t t = C[k]; double c0 = now(); const int Lt = off[t + 1] - off[t], lane = k & 15; cells += (uint64_t)Lq * Lt;
        if (!lane) { const uint8_t* a1[16]; const uint16_t* a2[16]; int n_[16]; for (int l = 0; l < 16; ++l) { const uint32_t u = C[std::min(k + l, C.size() - 1)]; a1[l] = la + off[u]; a2[l] = two ? lb + off[u] : nullptr; n_[l] = k + l < C.size() ? off[u + 1] - off[u] : 0; } dp16(Q1.data(), two ? Q2.data() : nullptr, Lp, Lq, a1, a2, n_, shift, go, ge, G, gb, gi, gj); }
        int best = gb[lane], bi = gi[lane], bj = gj[lane]; const uint8_t* tp = G.T.data() + lane; int ts = 16; if (best > 32000) { tp = nullptr; ts = 1; best = 0; bi = bj = -1; H.assign(Lq + 1, 0); E.assign(Lq + 1, -1000000); sc.resize(Lq); T.resize((size_t)Lq * Lt);
        for (int j = 0; j < Lt; ++j) { const int8_t* p1 = P1[q] + (size_t)la[off[t] + j] * Lq; if (two) { const int8_t* p2 = P2[q] + (size_t)lb[off[t] + j] * Lq; for (int i = 0; i < Lq; ++i) sc[i] = p1[i] + p2[i] - shift; } else for (int i = 0; i < Lq; ++i) sc[i] = p1[i] - shift;
          uint8_t* tr = T.data() + (size_t)j * Lq; int diag = 0, F = -1000000, left = 0;   // H[i + 1]: previous target residue; left: this one, query residue before
          for (int i = 0; i < Lq; ++i) { const int up = H[i + 1]; const int e1 = up - go, e2 = E[i + 1] - ge; const int e = std::max(e1, e2); E[i + 1] = e; const int f1 = left - go, f2 = F - ge; F = std::max(f1, f2); int m = diag + sc[i]; diag = up; int z = m > 0 ? m : 0; uint8_t d = m > 0 ? 1 : 0; d = e > z ? 2 : d; z = std::max(z, e); d = F > z ? 3 : d; z = std::max(z, F); tr[i] = d | (e2 > e1 ? 4 : 0) | (f2 > f1 ? 8 : 0); H[i + 1] = left = z; if (z > best) { best = z; bi = i; bj = j; } } } tp = T.data(); }
        b.qi.clear(); b.ti.clear(); { int i = bi, j = bj, s = 0; while (i >= 0 && j >= 0) { const uint8_t d = tp[((size_t)j * Lq + i) * ts]; if (s == 0) { const int m = d & 3; if (!m) break; if (m == 1) { b.qi.push_back(i); b.ti.push_back(j); --i; --j; } else s = m; } else if (s == 2) { if (!(d & 4)) s = 0; --j; } else { if (!(d & 8)) s = 0; --i; } } } std::reverse(b.qi.begin(), b.qi.end()); std::reverse(b.ti.begin(), b.ti.end()); const double c1 = now(); ta += c1 - c0;
        const tmx::Chain y = chain(t); Rec o{qr[q], t, (float)best, 0, 0, 0, 0, (uint16_t)std::min<size_t>(b.qi.size(), 65535), 0}; if (b.qi.size() >= 4) { o.l1 = lddt(x, y, b.qi, b.ti, w); const float dt = tmx::d0of(y.L), it = 1 / (dt * dt); tmx::Rot Z; tmx::load(b, x, y); float s = tmx::superpose(b, iq, Z, 0), bq = s / x.L, bt = 0; int n = b.qi.size();
          if (s > 0) { bt = tmx::tmw(b, n, Z, it, b.w.data()) / y.L;
            if (std::max(bq, bt) >= 0.2f) { for (int g = 0; g < 2; ++g) { tmx::realign(b, x, y, Z, iq); int m = b.qi.size(); if (m < 3) break; tmx::load(b, x, y); float t_ = tmx::tmw(b, m, Z, iq, b.w.data()); tmx::Rot R2 = Z; t_ = tmx::climb(b, m, iq, R2, 12, t_) / x.L; if (t_ > bq) { bool stop = t_ < bq * 1.002f; bq = t_; Z = R2; if (stop) break; } else break; }
              tmx::realign(b, x, y, Z, it); int m = b.qi.size(); if (m >= 3) { tmx::load(b, x, y); float t_ = tmx::tmw(b, m, Z, it, b.w.data()); tmx::Rot R2 = Z; bt = std::max(bt, tmx::climb(b, m, it, R2, 12, t_) / y.L); } }
            o.tq = bq; o.tt = bt; o.l2 = lddt(x, y, vector<int>(b.qi.begin(), b.qi.end()), vector<int>(b.ti.begin(), b.ti.end()), w); o.n2 = std::min<size_t>(b.qi.size(), 65535); } }
        r.push_back(o); tb += now() - c1; }
#pragma omp critical
      R[q].insert(R[q].end(), r.begin(), r.end()); } }
  FILE* f = fopen(v[9], "wb"); size_t n = 0; for (auto& r : R) { std::sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.t < b.t; }); fwrite(r.data(), sizeof(Rec), r.size(), f); n += r.size(); } if (fclose(f)) return 1; printf("{\"pairs\": %zu, \"cells\": %.3g, \"align_core_s\": %.0f, \"3d_core_s\": %.0f, \"wall_s\": %.1f}\n", n, (double)cells, ta, tb, now() - t0); return 0; }
