// Direct writer for the stock zerop 0PDBv4 mmap DB (same arithmetic as sw_fast_0p_mmap createdb;
// the norm loop is written as explicit FMA because createdb's loop is FMA-contracted under ZEROP_CXX_FLAGS).
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
struct DbHeader { char magic[8]; uint32_t n_doms, n_alignable, dim, tier0_dim; uint64_t total_res; uint32_t max_L, hash_cap; uint64_t names_bytes; uint64_t reserved[2]; };
struct DomRec { uint64_t res_off; uint32_t name_off; uint16_t name_len, L; uint32_t flags; uint32_t pad[3]; };
struct HashSlot { uint32_t hash, dom_id; };
static constexpr int Q = 90;
static inline uint16_t h16(float f) { return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0); }
static inline uint32_t fnv(const char* s, size_t n) { uint32_t h = 2166136261u; for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; } return h ? h : 1u; }

// names[i], seqs[i] (B62 letters), ca[i] row-major xyz, feat[i] L x 55, t0 n x 512
bool zc_write_stock_db(const std::string& out, const std::vector<std::string>& names, const std::vector<std::string>& seqs,
                       const std::vector<const float*>& ca, const std::vector<const float*>& feat, const float* t0) {
    const int D = 55, D0 = 512; const uint32_t n = (uint32_t)names.size();
    int code[256]; for (int i = 0; i < 256; i++) code[i] = 20; const char* B = "ARNDCQEGHILKMFPSTWYV"; for (int i = 0; i < 20; i++) code[(unsigned char)B[i]] = i;
    uint32_t cap = 1; while (cap < n * 2) cap <<= 1;
    std::vector<DomRec> dr(n); if (n) std::memset(dr.data(), 0, dr.size() * sizeof(DomRec)); std::vector<HashSlot> ht(cap, HashSlot{0u, 0xFFFFFFFFu}); std::string blob;
    // pass 1 (serial, cheap): names, hash table, offsets; pass 2 (OpenMP): per-entry arithmetic into whole-file buffers
    uint64_t off = 0, tot = 0; uint32_t maxL = 1; std::vector<uint64_t> ro(n + 1, 0);
    for (uint32_t id = 0; id < n; id++) {
        const std::string& nm = names[id]; const int L = (int)seqs[id].size(); DomRec& d = dr[id];
        d.name_off = (uint32_t)blob.size(); d.name_len = (uint16_t)nm.size(); blob.append(nm); blob.push_back('\0');
        uint32_t h = fnv(nm.data(), nm.size()), s = h & (cap - 1); while (ht[s].dom_id != 0xFFFFFFFFu) s = (s + 1) & (cap - 1); ht[s] = {h, id};
        d.res_off = off; d.L = (uint16_t)L; d.flags = 1; off += L; tot += L; maxL = std::max<uint32_t>(maxL, L); ro[id + 1] = off;
    }
    std::vector<uint16_t> TH((size_t)n * D0); std::vector<uint8_t> FU((size_t)tot * D), AA(tot); std::vector<float> RS(tot), CX(3 * (size_t)tot);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t ii = 0; ii < (int64_t)n; ii++) {
        const uint32_t id = (uint32_t)ii; const int L = (int)seqs[id].size(); const uint64_t r0 = ro[id]; float row[55];
        const float* z = t0 + (size_t)id * D0; double zn = 0; for (int k = 0; k < D0; k++) zn += (double)z[k] * (double)z[k];
        float zi = zn > 1e-24 ? (float)(1.0 / std::sqrt(zn)) : 0.0f; for (int k = 0; k < D0; k++) TH[(size_t)id * D0 + k] = h16(z[k] * zi);
        uint8_t* fu = &FU[r0 * D]; float* rs = &RS[r0];
        for (int r = 0; r < L; r++) {
            std::memcpy(row, feat[id] + (size_t)r * D, D * 4);
            float n2 = 0.0f; for (int k = 0; k < D; k++) n2 = std::fma(row[k], row[k], n2);   // stock createdb contracts this loop to FMA
            float inv = 1.0f / std::max(std::sqrt(n2), 1e-8f), mx = 0.0f;
            for (int k = 0; k < D; k++) { row[k] *= inv; mx = std::max(mx, std::abs(row[k])); }
            float sq = mx > 1e-12f ? mx / (float)Q : 0.0f, iq = mx > 1e-12f ? (float)Q / mx : 0.0f; rs[r] = sq;
            for (int k = 0; k < D; k++) { int q = (int)std::lrintf(row[k] * iq); q = std::max(-Q, std::min(Q, q)); fu[(size_t)r * D + k] = (uint8_t)(q + Q); }
        }
        for (int i = 0; i < L; i++) AA[r0 + i] = (uint8_t)code[(unsigned char)seqs[id][i]];
        float* cx = &CX[3 * r0]; for (int a = 0; a < 3; a++) for (int i = 0; i < L; i++) cx[(size_t)a * L + i] = ca[id][3 * i + a];
    }
    std::ofstream ot(out + ".tier0_fp16", std::ios::binary), of(out + ".feat_u8", std::ios::binary), orr(out + ".rscale_f32", std::ios::binary), oa(out + ".aa", std::ios::binary), oc(out + ".ca", std::ios::binary);
    ot.write((const char*)TH.data(), TH.size() * 2); of.write((const char*)FU.data(), FU.size()); orr.write((const char*)RS.data(), RS.size() * 4);
    oa.write((const char*)AA.data(), AA.size()); oc.write((const char*)CX.data(), CX.size() * 4);
    DbHeader hd; std::memset(&hd, 0, sizeof hd); std::memcpy(hd.magic, "0PDBv4", 6); hd.n_doms = n; hd.n_alignable = n; hd.dim = D; hd.tier0_dim = D0;
    hd.total_res = tot; hd.max_L = maxL; hd.hash_cap = cap; hd.names_bytes = blob.size();
    std::ofstream om(out + ".meta", std::ios::binary); om.write((const char*)&hd, sizeof hd); om.write((const char*)dr.data(), dr.size() * sizeof(DomRec));
    om.write((const char*)ht.data(), ht.size() * sizeof(HashSlot)); om.write(blob.data(), blob.size());
    return om && ot && of && orr && oa && oc;
}
