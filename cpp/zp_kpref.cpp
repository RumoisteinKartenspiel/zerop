// zp_kpref: in-house k-mer prefilter for zerop (no Foldseek code or alphabet).
// Residue alphabet: K states from spherical k-means of 0p's per-residue feature directions (kmeans_states.py, fitted on
// unlabelled AFDB residues). Index: spaced k-mers of states over a target engine DB (0PDBv4). Query: similar k-mers
// (score >= T under the centred state matrix), two hits on one diagonal, then an ungapped max-subarray score along that
// diagonal with state matrix + w_aa * BLOSUM62. Output: top N targets per query by ungapped score.
// usage: zp_kpref QDB TDB CENTROIDS.f32 SUBMAT.f32 K OUT.tsv [--pattern 1101011] [--T 40] [--N 10000] [--threads 16]
//        [--waa 1.4] [--max-sim 300] [--states-cache PATH]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>

struct DbHeader { char magic[8]; uint32_t n_doms, n_alignable, dim, tier0_dim; uint64_t total_res; uint32_t max_L, hash_cap; uint64_t names_bytes; uint64_t reserved[2]; };
struct DomRec { uint64_t res_off; uint32_t name_off; uint16_t name_len; uint16_t L; uint32_t flags; uint32_t pad[3]; };
static const int B62[20][20] = {
#include "blosum62.inc"
};

static const uint8_t* mapf(const std::string& p, size_t& sz) {
    int fd = open(p.c_str(), O_RDONLY); if (fd < 0) { perror(p.c_str()); exit(1); }
    struct stat st; fstat(fd, &st); sz = st.st_size;
    void* m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); } return (const uint8_t*)m;
}
struct DB {
    const DbHeader* h; const DomRec* d; const char* names; const int8_t* feat; const float* rs; const uint8_t* aa;
    std::vector<uint8_t> st;  // states per residue
    void open_db(const std::string& p) {
        size_t s; const uint8_t* m = mapf(p + ".meta", s); h = (const DbHeader*)m; d = (const DomRec*)(m + sizeof(DbHeader));
        names = (const char*)(m + sizeof(DbHeader) + (size_t)h->n_doms * sizeof(DomRec) + (size_t)h->hash_cap * 8);
        feat = (const int8_t*)mapf(p + ".feat_u8", s); rs = (const float*)mapf(p + ".rscale_f32", s); aa = mapf(p + ".aa", s);
    }
    std::string name(uint32_t i) const { return std::string(names + d[i].name_off, d[i].name_len); }
    void assign(const std::vector<float>& C, const std::vector<float>& B, int K, const std::string& cache, int T) {
        size_t n = h->total_res; st.resize(n);
        if (!cache.empty()) { std::ifstream f(cache, std::ios::binary); if (f) { f.read((char*)st.data(), n); if ((size_t)f.gcount() == n) return; } }
        const int D = 55;
        #pragma omp parallel for schedule(static, 65536) num_threads(T)
        for (int64_t r = 0; r < (int64_t)n; r++) {
            const int8_t* x = feat + (size_t)r * D; float nrm = 0; for (int j = 0; j < D; j++) nrm += (float)x[j] * x[j]; nrm = nrm > 0 ? 1.f / sqrtf(nrm) : 0.f; float sg = (rs[r] < 0 ? -1.f : 1.f) * nrm; float best = -1e30f; int bi = 0;
            for (int k = 0; k < K; k++) { const float* c = &C[(size_t)k * D]; float s = 0; for (int j = 0; j < D; j++) s += c[j] * x[j]; s = s * sg - (B.empty() ? 0.f : B[k]); if (s > best) { best = s; bi = k; } }
            st[r] = (uint8_t)bi;
        }
        if (!cache.empty()) { std::ofstream f(cache, std::ios::binary); f.write((const char*)st.data(), n); }
    }
};

int main(int argc, char** argv) {
    std::string biasf;
    if (argc < 7) { fprintf(stderr, "usage: zp_kpref QDB TDB CENT SUBMAT K OUT [--pattern P] [--T t] [--N n] [--threads t] [--waa w] [--max-sim m] [--states-cache P] [--qstates-cache P]\n"); return 1; }
    std::string qp = argv[1], tp = argv[2], cp = argv[3], sp = argv[4], out = argv[6]; int K = atoi(argv[5]);
    std::string pat = "1101011", tcache, qcache; float T = 40, waa = 1.4f; int N = 10000, nth = 16, maxsim = 300, rankhits = 0;
    for (int i = 7; i < argc; i++) { std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--pattern") pat = nx(); else if (a == "--T") T = atof(nx().c_str()); else if (a == "--N") N = atoi(nx().c_str());
        else if (a == "--threads") nth = atoi(nx().c_str()); else if (a == "--waa") waa = atof(nx().c_str()); else if (a == "--max-sim") maxsim = atoi(nx().c_str());
        else if (a == "--rank-hits") rankhits = atoi(nx().c_str()); else if (a == "--states-cache") tcache = nx(); else if (a == "--bias") biasf = nx(); else if (a == "--qstates-cache") qcache = nx(); else { fprintf(stderr, "bad arg %s\n", a.c_str()); return 1; } }
    auto t0 = std::chrono::steady_clock::now(); auto el = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::vector<float> C((size_t)K * 55), S((size_t)K * K), Bv;
    if (!biasf.empty()) { Bv.resize(K); FILE* fb = fopen(biasf.c_str(), "rb"); if (fread(Bv.data(), 4, K, fb) != (size_t)K) return 1; fclose(fb); }
    { FILE* f = fopen(cp.c_str(), "rb"); if (fread(C.data(), 4, C.size(), f) != C.size()) return 1; fclose(f); f = fopen(sp.c_str(), "rb"); if (fread(S.data(), 4, S.size(), f) != S.size()) return 1; fclose(f); }
    // centre the state matrix under the background state frequencies of the target DB (expected score 0)
    DB q, t; q.open_db(qp); t.open_db(tp);
    t.assign(C, Bv, K, tcache, nth); q.assign(C, Bv, K, qcache, nth);
    std::vector<double> bg(K, 0); for (size_t r = 0; r < t.st.size(); r += 7) bg[t.st[r]] += 1; double bs = 0; for (double v : bg) bs += v; for (auto& v : bg) v /= bs;
    double mu = 0; for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) mu += bg[a] * bg[b] * S[a * K + b];
    std::vector<float> Sc(S); for (auto& v : Sc) v -= (float)mu;
    fprintf(stderr, "[%.1fs] states assigned; matrix mean %.2f removed; diag %.1f\n", el(), mu, Sc[0]);
    // spaced k-mer pattern
    std::vector<int> off; for (int i = 0; i < (int)pat.size(); i++) if (pat[i] == '1') off.push_back(i);
    const int k = off.size(), span = pat.size(); uint64_t ncode = 1; for (int i = 0; i < k; i++) ncode *= K;
    if (ncode > (1ull << 32)) { fprintf(stderr, "too many codes\n"); return 1; }
    // index: CSR over k-mer codes -> (target id, position)
    const uint32_t nt = t.h->n_doms; std::vector<uint32_t> cnt(ncode + 1, 0);
    auto code_at = [&](const uint8_t* s, int p) { uint64_t c = 0; for (int j = 0; j < k; j++) c = c * K + s[p + off[j]]; return (uint32_t)c; };
    for (uint32_t i = 0; i < nt; i++) { const uint8_t* s = &t.st[t.d[i].res_off]; int L = t.d[i].L; for (int p = 0; p + span <= L; p++) cnt[code_at(s, p) + 1]++; }
    for (uint64_t c = 0; c < ncode; c++) cnt[c + 1] += cnt[c];
    const uint64_t npos = cnt[ncode]; std::vector<uint32_t> ent_t(npos); std::vector<uint16_t> ent_p(npos); { std::vector<uint32_t> fill(cnt.begin(), cnt.end() - 1);
    for (uint32_t i = 0; i < nt; i++) { const uint8_t* s = &t.st[t.d[i].res_off]; int L = t.d[i].L; for (int p = 0; p + span <= L; p++) { uint32_t c = code_at(s, p); uint64_t w = fill[c]++; ent_t[w] = i; ent_p[w] = (uint16_t)p; } } }
    fprintf(stderr, "[%.1fs] index: %u targets, %llu k-mers, %llu codes\n", el(), nt, (unsigned long long)npos, (unsigned long long)ncode);
    // per-state sorted substitution lists for similar k-mer enumeration
    std::vector<std::vector<std::pair<float, int>>> srt(K); for (int a = 0; a < K; a++) { for (int b = 0; b < K; b++) srt[a].push_back({Sc[a * K + b], b}); std::sort(srt[a].rbegin(), srt[a].rend()); }
    const uint32_t nq = q.h->n_doms; std::vector<std::vector<std::pair<float, uint32_t>>> res(nq);
    std::vector<double> nsim_tot(nth, 0), nhit_tot(nth, 0);
    #pragma omp parallel num_threads(nth)
    {
        int tid = omp_get_thread_num();
        std::vector<int16_t> lastd(nt, INT16_MIN); std::vector<int16_t> bestd(nt, INT16_MIN); std::vector<uint8_t> runc(nt, 0), bestc(nt, 0); std::vector<uint32_t> touched; std::vector<uint32_t> cand;
        std::vector<int> sel(k); std::vector<float> rest(k + 1);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t qi = 0; qi < (int64_t)nq; qi++) {
            const uint8_t* s = &q.st[q.d[qi].res_off]; const uint8_t* qa = q.aa + q.d[qi].res_off; int L = q.d[qi].L; touched.clear(); cand.clear();
            for (int p = 0; p + span <= L; p++) {
                int ql[16]; for (int j = 0; j < k; j++) ql[j] = s[p + off[j]];
                rest[k] = 0; for (int j = k - 1; j >= 0; j--) rest[j] = rest[j + 1] + srt[ql[j]][0].first;
                // depth-first enumeration of k-mers with score >= T (branch and bound), capped at maxsim
                int nsim = 0; std::vector<int> idx(k, 0); int depth = 0; float acc[17]; acc[0] = 0;
                while (depth >= 0 && nsim < maxsim) {
                    if (depth == k) {
                        uint64_t c = 0; for (int j = 0; j < k; j++) c = c * K + srt[ql[j]][idx[j]].second;
                        for (uint64_t w = cnt[c]; w < cnt[c + 1]; w++) { uint32_t tt = ent_t[w]; int16_t dg = (int16_t)((int)ent_p[w] - p);
                            if (lastd[tt] == INT16_MIN) touched.push_back(tt);
                            if (lastd[tt] == dg) { if (runc[tt] < 255) runc[tt]++; } else runc[tt] = 1;
                            if (runc[tt] >= 2 && runc[tt] > bestc[tt]) { if (bestc[tt] == 0) cand.push_back(tt); bestc[tt] = runc[tt]; bestd[tt] = dg; }
                            lastd[tt] = dg; }
                        nhit_tot[tid] += cnt[c + 1] - cnt[c]; nsim++; depth--; if (depth >= 0) idx[depth]++; continue; }
                    if (idx[depth] >= K || acc[depth] + srt[ql[depth]][idx[depth]].first + rest[depth + 1] < T) { idx[depth] = 0; depth--; if (depth >= 0) idx[depth]++; continue; }
                    acc[depth + 1] = acc[depth] + srt[ql[depth]][idx[depth]].first; depth++; if (depth < k) idx[depth] = 0;
                }
                nsim_tot[tid] += nsim;
            }
            // ungapped max-subarray along the two-hit diagonal
            std::vector<std::pair<float, uint32_t>> sc; sc.reserve(cand.size());
            for (uint32_t tt : cand) { int dg = bestd[tt]; const uint8_t* ts = &t.st[t.d[tt].res_off]; const uint8_t* ta = t.aa + t.d[tt].res_off; int TL = t.d[tt].L;
                float cur = 0, best = 0; int i0 = std::max(0, -dg), i1 = std::min(L, TL - dg);
                for (int i = i0; i < i1; i++) { int j = i + dg; float v = Sc[s[i] * K + ts[j]] + (qa[i] < 20 && ta[j] < 20 ? waa * B62[qa[i]][ta[j]] : 0.f); cur = std::max(0.f, cur + v); best = std::max(best, cur); }
                sc.push_back({rankhits ? (float)bestc[tt] * 1000.f + best : best, tt}); }
            for (uint32_t tt : touched) { lastd[tt] = INT16_MIN; bestd[tt] = INT16_MIN; runc[tt] = 0; bestc[tt] = 0; }
            if ((int)sc.size() > N) { std::nth_element(sc.begin(), sc.begin() + N, sc.end(), [](auto& a, auto& b) { return a.first > b.first; }); sc.resize(N); }
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) { return a.first > b.first; }); res[qi] = std::move(sc);
        }
    }
    double ns = 0, nh = 0; for (int i = 0; i < nth; i++) { ns += nsim_tot[i]; nh += nhit_tot[i]; }
    double tq = el();
    FILE* fo = fopen(out.c_str(), "w"); size_t nout = 0;
    for (uint32_t qi = 0; qi < nq; qi++) { std::string qn = q.name(qi); for (auto& r : res[qi]) { fprintf(fo, "%s\t%s\t%.1f\n", qn.c_str(), t.name(r.second).c_str(), r.first); nout++; } }
    fclose(fo);
    fprintf(stderr, "[%.1fs] %u queries, mean similar k-mers/query %.0f, index hits/query %.0f, mean output %.0f\n", el(), nq, ns / nq, nh / nq, (double)nout / nq);
    printf("{\"total_s\": %.3f, \"n_queries\": %u, \"sim_per_q\": %.1f, \"hits_per_q\": %.1f, \"out_per_q\": %.1f}\n", tq, nq, ns / nq, nh / nq, (double)nout / nq);
    return 0;
}
