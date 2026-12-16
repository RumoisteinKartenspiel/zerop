// zp_ungapped: in-house ungapped prefilter for zerop (CPU reference; no Foldseek code or alphabet).
// Each residue is mapped to one of K states (spherical k-means of 0p feature directions, kmeans_states.py). For every
// query-target pair the best ungapped segment over all diagonals is scored with the centred 0p state matrix
// (55*cos(c_a,c_b) - 20 - mean) + w_aa * BLOSUM62, in int16 (x4). Output: top N targets per query.
// usage: zp_ungapped QDB TDB CENT SUBMAT K OUT.tsv [--N 10000] [--threads 16] [--waa 1.4] [--qlimit n] [--states-cache P] [--qstates-cache P]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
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
    struct stat st; fstat(fd, &st); sz = st.st_size; void* m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); } return (const uint8_t*)m;
}
struct DB {
    const DbHeader* h; const DomRec* d; const char* names; const int8_t* feat; const float* rs; const uint8_t* aa; std::vector<uint8_t> st;
    void open_db(const std::string& p) { size_t s; const uint8_t* m = mapf(p + ".meta", s); h = (const DbHeader*)m; d = (const DomRec*)(m + sizeof(DbHeader));
        names = (const char*)(m + sizeof(DbHeader) + (size_t)h->n_doms * sizeof(DomRec) + (size_t)h->hash_cap * 8);
        feat = (const int8_t*)mapf(p + ".feat_u8", s); rs = (const float*)mapf(p + ".rscale_f32", s); aa = mapf(p + ".aa", s); }
    std::string name(uint32_t i) const { return std::string(names + d[i].name_off, d[i].name_len); }
    void assign(const std::vector<float>& C, const std::vector<float>& B, int K, const std::string& cache, int T) {
        size_t n = h->total_res; st.resize(n);
        if (!cache.empty()) { std::ifstream f(cache, std::ios::binary); if (f) { f.read((char*)st.data(), n); if ((size_t)f.gcount() == n) return; } }
        #pragma omp parallel for schedule(static, 65536) num_threads(T)
        for (int64_t r = 0; r < (int64_t)n; r++) { const int8_t* x = feat + (size_t)r * 55; float nrm = 0; for (int j = 0; j < 55; j++) nrm += (float)x[j] * x[j]; nrm = nrm > 0 ? 1.f / sqrtf(nrm) : 0.f; float sg = (rs[r] < 0 ? -1.f : 1.f) * nrm; float best = -1e30f; int bi = 0;
            for (int k = 0; k < K; k++) { const float* c = &C[(size_t)k * 55]; float s = 0; for (int j = 0; j < 55; j++) s += c[j] * x[j]; s = s * sg - (B.empty() ? 0.f : B[k]); if (s > best) { best = s; bi = k; } }
            st[r] = (uint8_t)bi; }
        if (!cache.empty()) { std::ofstream f(cache, std::ios::binary); f.write((const char*)st.data(), n); }
    }
};
int main(int argc, char** argv) {
    std::string biasf;
    if (argc < 7) { fprintf(stderr, "usage: zp_ungapped QDB TDB CENT SUBMAT K OUT [--N n] [--threads t] [--waa w] [--qlimit n] [--states-cache P] [--qstates-cache P]\n"); return 1; }
    std::string qp = argv[1], tp = argv[2], cp = argv[3], sp = argv[4], out = argv[6]; int K = atoi(argv[5]);
    int N = 10000, nth = 16, qlimit = 0; float waa = 1.4f; std::string tc, qc;
    for (int i = 7; i < argc; i++) { std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--N") N = atoi(nx().c_str()); else if (a == "--threads") nth = atoi(nx().c_str()); else if (a == "--waa") waa = atof(nx().c_str());
        else if (a == "--qlimit") qlimit = atoi(nx().c_str()); else if (a == "--states-cache") tc = nx(); else if (a == "--bias") biasf = nx(); else if (a == "--qstates-cache") qc = nx(); else { fprintf(stderr, "bad arg %s\n", a.c_str()); return 1; } }
    auto t0 = std::chrono::steady_clock::now(); auto el = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::vector<float> C((size_t)K * 55), S((size_t)K * K), Bv;
    if (!biasf.empty()) { Bv.resize(K); FILE* fb = fopen(biasf.c_str(), "rb"); if (fread(Bv.data(), 4, K, fb) != (size_t)K) return 1; fclose(fb); }
    { FILE* f = fopen(cp.c_str(), "rb"); if (fread(C.data(), 4, C.size(), f) != C.size()) return 1; fclose(f); f = fopen(sp.c_str(), "rb"); if (fread(S.data(), 4, S.size(), f) != S.size()) return 1; fclose(f); }
    DB q, t; q.open_db(qp); t.open_db(tp); t.assign(C, Bv, K, tc, nth); q.assign(C, Bv, K, qc, nth);
    std::vector<double> bg(K, 0); for (size_t r = 0; r < t.st.size(); r += 7) bg[t.st[r]] += 1; double bs = 0; for (double v : bg) bs += v; for (auto& v : bg) v /= bs;
    double mu = 0; for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) mu += bg[a] * bg[b] * S[a * K + b];
    // combined (state, aa) is too large; score = Sst[qs][ts] + Saa[qa][ta], both int16 x4
    std::vector<int16_t> Sst((size_t)K * K); for (int a = 0; a < K * K; a++) Sst[a] = (int16_t)lrintf(4.f * (S[a] - (float)mu));
    int16_t Saa[21][21]; for (int a = 0; a < 21; a++) for (int b = 0; b < 21; b++) Saa[a][b] = (a < 20 && b < 20) ? (int16_t)lrintf(4.f * waa * B62[a][b]) : 0;
    fprintf(stderr, "[%.1fs] states ready (K=%d, mean %.2f removed)\n", el(), K, mu);
    uint32_t nq = q.h->n_doms; if (qlimit > 0 && (uint32_t)qlimit < nq) nq = qlimit; const uint32_t nt = t.h->n_doms;
    std::vector<std::vector<std::pair<int, uint32_t>>> res(nq);
    // parallel over targets per query (keeps each query's profile hot); per-thread top lists merged
    for (uint32_t qi = 0; qi < nq; qi++) {
        const int L = q.d[qi].L; const uint8_t* qs = &q.st[q.d[qi].res_off]; const uint8_t* qa = q.aa + q.d[qi].res_off;
        // query profile: for each query position i, row over states and over aa
        std::vector<int16_t> prof((size_t)L * K), profa((size_t)L * 21);
        for (int i = 0; i < L; i++) { for (int b = 0; b < K; b++) prof[(size_t)i * K + b] = Sst[qs[i] * K + b]; for (int b = 0; b < 21; b++) profa[(size_t)i * 21 + b] = Saa[std::min<int>(qa[i], 20)][b]; }
        std::vector<std::vector<std::pair<int, uint32_t>>> part(nth);
        #pragma omp parallel num_threads(nth)
        {
            int tid = omp_get_thread_num(); std::vector<int32_t> prev, cur; auto& P = part[tid];
            #pragma omp for schedule(dynamic, 256)
            for (int64_t ti = 0; ti < (int64_t)nt; ti++) {
                const int TL = t.d[ti].L; const uint8_t* ts = &t.st[t.d[ti].res_off]; const uint8_t* ta = t.aa + t.d[ti].res_off;
                prev.assign(TL + 1, 0); cur.assign(TL + 1, 0); int best = 0;
                for (int i = 0; i < L; i++) { const int16_t* pr = &prof[(size_t)i * K]; const int16_t* pa = &profa[(size_t)i * 21]; int32_t bm = 0;
                    for (int j = 0; j < TL; j++) { int32_t v = prev[j] + pr[ts[j]] + pa[std::min<int>(ta[j], 20)]; v = v > 0 ? v : 0; cur[j + 1] = v; bm = v > bm ? v : bm; }
                    best = std::max<int>(best, bm); std::swap(prev, cur); }
                if ((int)P.size() < N || best > P.front().first) { P.push_back({best, (uint32_t)ti}); std::push_heap(P.begin(), P.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    if ((int)P.size() > N) { std::pop_heap(P.begin(), P.end(), [](auto& a, auto& b) { return a.first > b.first; }); P.pop_back(); } }
            }
        }
        auto& R = res[qi]; for (auto& P : part) R.insert(R.end(), P.begin(), P.end());
        std::sort(R.begin(), R.end(), [](auto& a, auto& b) { return a.first > b.first; }); if ((int)R.size() > N) R.resize(N);
        if (qi % 10 == 0) fprintf(stderr, "[%.1fs] query %u/%u\n", el(), qi, nq);
    }
    double tq = el(); FILE* fo = fopen(out.c_str(), "w");
    for (uint32_t qi = 0; qi < nq; qi++) { std::string qn = q.name(qi); for (auto& r : res[qi]) fprintf(fo, "%s\t%s\t%.2f\n", qn.c_str(), t.name(r.second).c_str(), r.first / 4.0); }
    fclose(fo); printf("{\"total_s\": %.3f, \"n_queries\": %u}\n", tq, nq); return 0;
}
