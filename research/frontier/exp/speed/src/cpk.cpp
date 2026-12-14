// cpk: code-profile Smith-Waterman prototype (Part B of the zerop "speed" experiment).
//
// Targets are strings of K=256 structural codes (1 byte/residue, spherical k-means on the 55-D descriptors)
// plus their amino acid. The query keeps float 55-D descriptors. Per query we precompute
//   Pc[k][i] = round(S * cos_scale * dot(q_i, centroid_k))                               (256 columns)
//   Pa[a][i] = round(S * (aa_weight * B62[aa_i][a] + cos_shift + bias_fwd[i]))           (20 columns)
//   Pr[a][i] = same with bias_rev[n-1-i]   (reverse pass, 180-degree rotated like the stock kernel)
// and the SW cell score is Pc[code_j][i] + Pa[aa_j][i]: two loads + one add, no 55-D dot product.
// S = 16 / gap_extend (stock int16 scaling: gap open 160, extend 16).
//
// The stock engine is #included so the stock kernel (unary build + Farrar fwd + rev) can be timed
// back to back on exactly the same pairs, with the same compiler and flags.
//
// Modes:
//   cpk check  PAIRS.tsv NQ        striped kernels vs scalar reference of the same recurrence
//   cpk bench  PAIRS.tsv NQ REPS   single-thread cells/s: stock vs code16 vs code8 (alternating, medians)
//   cpk score  PAIRS.tsv OUT.tsv KERNEL THREADS    (KERNEL = stock|code16|code8|ref) write q,t,score
//   cpk iq     NQ NT REPS          inter-query kernel (16 queries x 1 target per vector) throughput, full-scan style
// Options via env: CPK_CODES, CPK_CENT (files), CPK_S8 (8-bit scale, default S/4), CPK_NOBIAS=1.
#define main zerop_stock_main
#include "sw_fast_0p_mmap.cpp"
#undef main
#include <time.h>

static const char* BASE = "$TESTBED";
static const float COS_SCALE = 55.0f, COS_SHIFT = -20.0f, AA_W = 1.4f, GAP_O = 21.0f, GAP_E = 2.1f;
static const float S16 = 16.0f / GAP_E;

static double thread_cpu() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double wall_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

struct Env {
    MmapDB db;
    MmapFile f_feat, f_codes, f_cent;
    const float* feat = nullptr;     // Nres x 55 float (reference descriptors, query side)
    const uint8_t* codes = nullptr;  // Nres code bytes (target side)
    const float* cent = nullptr;     // 256 x 55
    short subM[21][21]; double pBack[21]; float aa_pair_tbl[21][21]; int b62_to_fs[21];
    bool bias = true;
    bool aaexp = false;          // CPK_AAEXP=1: aa term = expectation over the code's aa histogram (no aa stored)
    float paa[256][20];          // p(aa | code) over all DB residues
    float s8 = S16 / 4.0f;
    void init() {
        std::string pre = std::string(BASE) + "/data/prep/db/scope40";
        if (!db.open(pre, false, false)) std::exit(1);
        const char* fc = getenv("CPK_CODES"); const char* ce = getenv("CPK_CENT");
        std::string codes_p = fc ? fc : std::string(BASE) + "/exp/speed/data/codes_K256.u8";
        std::string cent_p = ce ? ce : std::string(BASE) + "/exp/speed/data/cent_K256_mean.f32";
        if (!f_feat.open_map(std::string(BASE) + "/data/prep/set.feat.bin") || !f_codes.open_map(codes_p) || !f_cent.open_map(cent_p)) std::exit(1);
        feat = (const float*)f_feat.data; codes = (const uint8_t*)f_codes.data; cent = (const float*)f_cent.data;
        if (getenv("CPK_NOBIAS")) bias = false;
        if (getenv("CPK_AAEXP")) aaexp = true;
        {   std::vector<double> cnt(256 * 20, 0.0);
            for (uint64_t r = 0; r < db.hdr->total_res; r++) cnt[codes[r] * 20 + std::min<int>(db.aa_code[r], 19)] += 1;
            for (int k = 0; k < 256; k++) { double t = 0; for (int a = 0; a < 20; a++) t += cnt[k * 20 + a];
                for (int a = 0; a < 20; a++) paa[k][a] = t > 0 ? (float)(cnt[k * 20 + a] / t) : 0.05f; } }
        if (getenv("CPK_S8")) s8 = (float)atof(getenv("CPK_S8"));
        for (int i = 0; i < 20; i++) { char c = B62_ORDER[i]; int fsi = 20; for (int j = 0; j < 20; j++) if (FS_ORDER[j] == c) fsi = j; b62_to_fs[i] = fsi; }
        b62_to_fs[20] = 20;
        build_stock_submat((double)AA_W, subM, pBack);
        std::memset(aa_pair_tbl, 0, sizeof(aa_pair_tbl));
        for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) aa_pair_tbl[a][b] = AA_W * B62[a][b];
    }
};
static Env E;

// ---------------------------------------------------------------------------------------------
// Pairs
// ---------------------------------------------------------------------------------------------
struct QPairs { uint32_t q; std::vector<uint32_t> t; };
static std::vector<QPairs> read_pairs(const std::string& path, int nq_max) {
    std::vector<QPairs> out; std::unordered_map<uint32_t, int> slot;
    std::ifstream f(path); std::string line;
    while (std::getline(f, line)) {
        size_t a = line.find('\t'); if (a == std::string::npos) continue;
        size_t b = line.find('\t', a + 1); size_t tl = (b == std::string::npos ? line.size() : b) - a - 1;
        int q = E.db.find_name(line.data(), a), t = E.db.find_name(line.data() + a + 1, tl);
        if (q < 0 || t < 0) continue;
        auto it = slot.find(q);
        if (it == slot.end()) { if (nq_max > 0 && (int)out.size() >= nq_max) continue; slot[q] = out.size(); out.push_back({(uint32_t)q, {}}); it = slot.find(q); }
        out[it->second].t.push_back((uint32_t)t);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Code profile (16-bit striped, 8-bit striped, and float values for the scalar reference)
// ---------------------------------------------------------------------------------------------
struct CodeProfile {
    int n = 0, seg16 = 0, seg8 = 0;
    std::vector<float> dotc;        // n x 256 : cos_scale * dot(q_i, c_k)       (raw units)
    std::vector<float> aaf, aar;    // n x 20  : aa + shift + bias_fwd[i] / bias_rev[n-1-i]
    std::vector<int32_t> ic, ia, ir;   // integer versions at S16 (n x 256, n x 20, n x 20) for the reference
    AlignedBuf Pc16, Pa16, Pr16;    // [k][seg16] __m256i (16 x int16)
    AlignedBuf Pc8, Pa8, Pr8;       // [k][seg8]  __m256i (32 x int8)
    AlignedBuf Pj16, Pjr16;         // fused one-lookup profiles [k][seg16] (only valid with CPK_AAEXP: aa-free cells)
    std::vector<int32_t> ic8, ia8, ir8;
    void build(uint32_t qd, bool want8) {
        const DomRec& dr = E.db.doms[qd];
        n = dr.L; seg16 = (n + 15) / 16; seg8 = (n + 31) / 32;
        const float* q = E.feat + dr.res_off * 55;
        const uint8_t* aac = E.db.aa_code + dr.res_off;
        std::vector<int> aa(n), fsaa(n);
        for (int i = 0; i < n; i++) { uint8_t c = aac[i]; aa[i] = c < 20 ? c : 19; fsaa[i] = E.b62_to_fs[c <= 20 ? c : 20]; }
        std::vector<float> bf(n, 0.f), br(n, 0.f);
        if (E.bias) {
            comp_bias_int8(fsaa.data(), n, E.subM, E.pBack, 1.0f, bf);
            std::vector<int> rs(n); for (int k = 0; k < n; k++) rs[k] = fsaa[n - 1 - k];
            comp_bias_int8(rs.data(), n, E.subM, E.pBack, 1.0f, br);
        }
        dotc.assign((size_t)n * 256, 0.f); aaf.resize((size_t)n * 20); aar.resize((size_t)n * 20);
        for (int i = 0; i < n; i++) {
            const float* qi = q + (size_t)i * 55;
            for (int k = 0; k < 256; k++) {
                const float* c = E.cent + (size_t)k * 55; float s = 0.f;
                for (int d = 0; d < 55; d++) s += qi[d] * c[d];
                dotc[(size_t)i * 256 + k] = COS_SCALE * s;
                if (E.aaexp) { float ea = 0.f; for (int a = 0; a < 20; a++) ea += E.paa[k][a] * E.aa_pair_tbl[aa[i]][a];
                               dotc[(size_t)i * 256 + k] += ea; }
            }
            for (int a = 0; a < 20; a++) {
                const float at = E.aaexp ? 0.f : E.aa_pair_tbl[aa[i]][a];
                aaf[(size_t)i * 20 + a] = at + COS_SHIFT + bf[i];
                aar[(size_t)i * 20 + a] = at + COS_SHIFT + br[n - 1 - i];
            }
        }
        ic.resize((size_t)n * 256); ia.resize((size_t)n * 20); ir.resize((size_t)n * 20);
        for (size_t x = 0; x < ic.size(); x++) ic[x] = (int32_t)std::lrintf(S16 * dotc[x]);
        for (size_t x = 0; x < ia.size(); x++) { ia[x] = (int32_t)std::lrintf(S16 * aaf[x]); ir[x] = (int32_t)std::lrintf(S16 * aar[x]); }
        Pc16.ensure((size_t)256 * seg16 * 32); Pa16.ensure((size_t)20 * seg16 * 32); Pr16.ensure((size_t)20 * seg16 * 32);
        int16_t* pc = (int16_t*)Pc16.ptr; int16_t* pa = (int16_t*)Pa16.ptr; int16_t* pr = (int16_t*)Pr16.ptr;
        for (int k = 0; k < 256; k++) for (int s = 0; s < seg16; s++) for (int l = 0; l < 16; l++) {
            int i = l * seg16 + s; pc[((size_t)k * seg16 + s) * 16 + l] = i < n ? (int16_t)ic[(size_t)i * 256 + k] : 0;
        }
        for (int a = 0; a < 20; a++) for (int s = 0; s < seg16; s++) for (int l = 0; l < 16; l++) {
            int i = l * seg16 + s; size_t o = ((size_t)a * seg16 + s) * 16 + l;
            pa[o] = i < n ? (int16_t)ia[(size_t)i * 20 + a] : (int16_t)-16000;
            pr[o] = i < n ? (int16_t)ir[(size_t)i * 20 + a] : (int16_t)-16000;
        }
        if (want8) build8();
        if (E.aaexp) {   // fused: Pc + (shift + bias), aa-independent
            Pj16.ensure((size_t)256 * seg16 * 32); Pjr16.ensure((size_t)256 * seg16 * 32);
            int16_t* pj = (int16_t*)Pj16.ptr; int16_t* pjr = (int16_t*)Pjr16.ptr;
            for (int k = 0; k < 256; k++) for (int s = 0; s < seg16; s++) for (int l = 0; l < 16; l++) {
                int i = l * seg16 + s; size_t o = ((size_t)k * seg16 + s) * 16 + l;
                pj[o] = i < n ? (int16_t)(ic[(size_t)i * 256 + k] + ia[(size_t)i * 20]) : (int16_t)-16000;
                pjr[o] = i < n ? (int16_t)(ic[(size_t)i * 256 + k] + ir[(size_t)i * 20]) : (int16_t)-16000;
            }
        }
    }
    void build8() {
        const float s8 = E.s8;
        ic8.resize((size_t)n * 256); ia8.resize((size_t)n * 20); ir8.resize((size_t)n * 20);
        auto cl = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
        // Pc and Pa are each clamped to +-63 so Pc + Pa never saturates int8 (it is added to H in one step).
        for (size_t x = 0; x < ic8.size(); x++) ic8[x] = cl((int)std::lrintf(s8 * dotc[x]), -63, 63);
        for (size_t x = 0; x < ia8.size(); x++) { ia8[x] = cl((int)std::lrintf(s8 * aaf[x]), -63, 63); ir8[x] = cl((int)std::lrintf(s8 * aar[x]), -63, 63); }
        Pc8.ensure((size_t)256 * seg8 * 32); Pa8.ensure((size_t)20 * seg8 * 32); Pr8.ensure((size_t)20 * seg8 * 32);
        int8_t* pc = (int8_t*)Pc8.ptr; int8_t* pa = (int8_t*)Pa8.ptr; int8_t* pr = (int8_t*)Pr8.ptr;
        for (int k = 0; k < 256; k++) for (int s = 0; s < seg8; s++) for (int l = 0; l < 32; l++) {
            int i = l * seg8 + s; pc[((size_t)k * seg8 + s) * 32 + l] = i < n ? (int8_t)ic8[(size_t)i * 256 + k] : 0;
        }
        for (int a = 0; a < 20; a++) for (int s = 0; s < seg8; s++) for (int l = 0; l < 32; l++) {
            int i = l * seg8 + s; size_t o = ((size_t)a * seg8 + s) * 32 + l;
            pa[o] = i < n ? (int8_t)ia8[(size_t)i * 20 + a] : (int8_t)-63;
            pr[o] = i < n ? (int8_t)ir8[(size_t)i * 20 + a] : (int8_t)-63;
        }
    }
};

// Scalar reference: same integer recurrence (stock Gotoh: H = max(0, Hdiag + u, E, F), E/F = max(H - go, E/F - ge)).
// rev: target scanned from the end with the reverse aa profile (equivalent to reversed query, 180-degree rotation).
static int32_t ref_sw(const CodeProfile& P, const uint8_t* tc, const uint8_t* ta, int m, bool rev, int go, int ge,
                      bool eight, int32_t sat_hi) {
    const int n = P.n; const int32_t NEG = -1000000000;
    std::vector<int32_t> H(n + 1, 0), Hn(n + 1, 0), F(n + 1, NEG);
    int32_t best = 0;
    for (int jj = 0; jj < m; jj++) {
        int j = rev ? m - 1 - jj : jj;
        Hn[0] = 0; int32_t Ev = NEG;
        for (int i = 1; i <= n; i++) {
            int32_t u = eight ? (P.ic8[(size_t)(i - 1) * 256 + tc[j]] + (rev ? P.ir8 : P.ia8)[(size_t)(i - 1) * 20 + ta[j]])
                              : (P.ic[(size_t)(i - 1) * 256 + tc[j]] + (rev ? P.ir : P.ia)[(size_t)(i - 1) * 20 + ta[j]]);
            F[i] = std::max(H[i] - go, F[i] - ge);
            int32_t h = std::max(std::max(0, H[i - 1] + u), std::max(Ev, F[i]));
            if (eight && h > sat_hi) h = sat_hi;   // mimic saturation only for the overflow flag
            Hn[i] = h; best = std::max(best, h);
            Ev = std::max(h - go, Ev - ge);
        }
        std::swap(H, Hn);
    }
    return best;
}

// 16-bit striped Farrar with the code profile (same structure and constants as the stock kernel; u computed on the fly).
template <bool REV, bool ONE = false>
static int16_t sw16_code(const CodeProfile& P, const uint8_t* __restrict tc, const uint8_t* __restrict ta, int m,
                         int16_t go, int16_t ge, __m256i* __restrict Hprev, __m256i* __restrict Hcur, __m256i* __restrict Fcol) {
    const int segQ = P.seg16;
    const __m256i* Pc = (const __m256i*)(ONE ? (REV ? P.Pjr16.ptr : P.Pj16.ptr) : P.Pc16.ptr);
    const __m256i* Pa = (const __m256i*)(REV ? P.Pr16.ptr : P.Pa16.ptr);
    const __m256i v_zero = _mm256_set1_epi16(SW_ZERO), v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go = _mm256_set1_epi16(go), v_ge = _mm256_set1_epi16(ge), v_go_ge = _mm256_set1_epi16((int16_t)(go - ge));
    for (int s = 0; s < segQ; s++) { Hprev[s] = v_zero; Fcol[s] = v_neginf; }
    __m256i v_best = v_zero;
    for (int jj = 0; jj < m; jj++) {
        const int j = REV ? m - 1 - jj : jj;
        const __m256i* __restrict pc = Pc + (size_t)tc[j] * segQ;
        const __m256i* __restrict pa = Pa + (size_t)ta[j] * segQ;
        __m256i vE = v_neginf;
        __m256i vHd = shift_left_1_epi16(Hprev[segQ - 1], v_zero);
        for (int s = 0; s < segQ; s++) {
            __m256i vu = ONE ? pc[s] : _mm256_adds_epi16(pc[s], pa[s]);
            __m256i vH = _mm256_adds_epi16(vHd, vu);
            vHd = Hprev[s];
            __m256i vF = _mm256_max_epi16(_mm256_subs_epi16(vHd, v_go), _mm256_subs_epi16(Fcol[s], v_ge));
            Fcol[s] = vF;
            vH = _mm256_max_epi16(_mm256_max_epi16(v_zero, vH), _mm256_max_epi16(vF, vE));
            Hcur[s] = vH;
            v_best = _mm256_max_epi16(v_best, vH);
            vE = _mm256_max_epi16(_mm256_subs_epi16(vH, v_go), _mm256_subs_epi16(vE, v_ge));
        }
        vE = shift_left_1_epi16(vE, v_neginf);
        int s = 0;
        while (true) {
            __m256i cmp = _mm256_cmpgt_epi16(vE, _mm256_subs_epi16(Hcur[s], v_go_ge));
            if (_mm256_testz_si256(cmp, cmp)) break;
            __m256i vH = _mm256_max_epi16(Hcur[s], vE);
            Hcur[s] = vH; v_best = _mm256_max_epi16(v_best, vH);
            vE = _mm256_subs_epi16(vE, v_ge);
            if (++s == segQ) { s = 0; vE = shift_left_1_epi16(vE, v_neginf); }
        }
        std::swap(Hprev, Hcur);
    }
    return hmax_epi16(v_best);
}

// 8-bit striped (32 lanes, signed, zero level = -128, saturation at +127 -> caller falls back to 16-bit).
static inline __m256i shift_left_1_epi8(__m256i v, __m256i fill) {
    __m256i lo = _mm256_permute2x128_si256(v, fill, 0x02);
    return _mm256_alignr_epi8(v, lo, 15);
}
static inline int8_t hmax_epi8(__m256i v) {
    __m128i m = _mm_max_epi8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi8(m, _mm_srli_si128(m, 8)); m = _mm_max_epi8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi8(m, _mm_srli_si128(m, 2)); m = _mm_max_epi8(m, _mm_srli_si128(m, 1));
    return (int8_t)_mm_extract_epi8(m, 0);
}
template <bool REV>
static int sw8_code(const CodeProfile& P, const uint8_t* __restrict tc, const uint8_t* __restrict ta, int m,
                    int8_t go, int8_t ge, __m256i* __restrict Hprev, __m256i* __restrict Hcur, __m256i* __restrict Fcol) {
    const int segQ = P.seg8;
    const __m256i* Pc = (const __m256i*)P.Pc8.ptr;
    const __m256i* Pa = (const __m256i*)(REV ? P.Pr8.ptr : P.Pa8.ptr);
    const __m256i v_zero = _mm256_set1_epi8(-128), v_go = _mm256_set1_epi8(go), v_ge = _mm256_set1_epi8(ge);
    const __m256i v_go_ge = _mm256_set1_epi8((int8_t)(go - ge)), v_sat = _mm256_set1_epi8(127);
    for (int s = 0; s < segQ; s++) { Hprev[s] = v_zero; Fcol[s] = v_zero; }
    __m256i v_best = v_zero;
    for (int jj = 0; jj < m; jj++) {
        const int j = REV ? m - 1 - jj : jj;
        const __m256i* __restrict pc = Pc + (size_t)tc[j] * segQ;
        const __m256i* __restrict pa = Pa + (size_t)ta[j] * segQ;
        __m256i vE = v_zero;
        __m256i vHd = shift_left_1_epi8(Hprev[segQ - 1], v_zero);
        for (int s = 0; s < segQ; s++) {
            __m256i vH = _mm256_adds_epi8(vHd, _mm256_adds_epi8(pc[s], pa[s]));
            vHd = Hprev[s];
            __m256i vF = _mm256_max_epi8(_mm256_subs_epi8(vHd, v_go), _mm256_subs_epi8(Fcol[s], v_ge));
            Fcol[s] = vF;
            vH = _mm256_max_epi8(_mm256_max_epi8(v_zero, vH), _mm256_max_epi8(vF, vE));
            Hcur[s] = vH;
            v_best = _mm256_max_epi8(v_best, vH);
            vE = _mm256_max_epi8(_mm256_subs_epi8(vH, v_go), _mm256_subs_epi8(vE, v_ge));
        }
        vE = shift_left_1_epi8(vE, v_zero);
        int s = 0;
        while (true) {
            __m256i cmp = _mm256_cmpgt_epi8(vE, _mm256_subs_epi8(Hcur[s], v_go_ge));
            if (_mm256_testz_si256(cmp, cmp)) break;
            __m256i vH = _mm256_max_epi8(Hcur[s], vE);
            Hcur[s] = vH; v_best = _mm256_max_epi8(v_best, vH);
            vE = _mm256_subs_epi8(vE, v_ge);
            if (++s == segQ) { s = 0; vE = shift_left_1_epi8(vE, v_zero); }
        }
        // early exit once saturated
        __m256i sat = _mm256_cmpeq_epi8(v_best, v_sat);
        if (!_mm256_testz_si256(sat, sat)) return 255;
        std::swap(Hprev, Hcur);
    }
    return (int)hmax_epi8(v_best) + 128;   // 0..254 ; 255 = saturated
}

// ---------------------------------------------------------------------------------------------
// Per-thread workspace and per-pair scoring
// ---------------------------------------------------------------------------------------------
struct Work {
    AlignedBuf hp, hc, fc, hb, ustr;
    QueryProfile QP;
    CodeProfile CP;
    uint64_t n8 = 0, fb_fwd = 0, fb_rev = 0, fb_sat = 0;
    Work() { int maxSeg = (E.db.hdr->max_L + 15) / 16 + 2; hp.reset(maxSeg * 32); hc.reset(maxSeg * 32); fc.reset(maxSeg * 32); hb.reset(maxSeg * 32);
             ustr.reset((size_t)E.db.hdr->max_L * maxSeg * 32); }
};
static const int16_t GO16 = (int16_t)std::lrintf(GAP_O * S16), GE16 = (int16_t)std::lrintf(GAP_E * S16);

enum Kern { K_STOCK, K_CODE16, K_CODE8, K_REF, K_CODE16J };

static void prep_query(Work& W, uint32_t q, Kern k) {
    if (k == K_STOCK)
        W.QP.init_from_mmap(E.db, q, 55, COS_SCALE, COS_SHIFT, S16, E.aa_pair_tbl, false, E.bias, true, false,
                            E.subM, E.pBack, 1.0f, E.b62_to_fs);
    else W.CP.build(q, k == K_CODE8);
}

// returns score in raw units (fwd - rev); for K_STOCK identical to the engine without --rescore3d
static float score_pair(Work& W, uint32_t t, Kern k) {
    const DomRec& td = E.db.doms[t]; const int m = td.L;
    const uint8_t* tc = E.codes + td.res_off; const uint8_t* ta = E.db.aa_code + td.res_off;
    __m256i *hp = (__m256i*)W.hp.ptr, *hc = (__m256i*)W.hc.ptr, *fc = (__m256i*)W.fc.ptr;
    if (k == K_STOCK) {
        __m256i* u = (__m256i*)W.ustr.ptr; int bi, bj;
        build_unary_qstriped_mmap_avx2(W.QP, E.db.feat_u8 + td.res_off * 55, E.db.rscale_f32 + td.res_off, ta, false, E.b62_to_fs, m, 55, u);
        int16_t f = farrar_qstriped_fwd_endpos_avx2(u, W.QP.L, m, W.QP.segQ, GO16, GE16, false, hp, hc, fc, (__m256i*)W.hb.ptr, bi, bj);
        int16_t r = farrar_qstriped_rev_score_avx2(u, (const __m256i*)W.QP.q_rev_delta_buf.ptr, W.QP.has_rev_delta, m, W.QP.segQ, GO16, GE16, SW_SAT_LIM, hp, hc, fc);
        return ((float)((int)f - SW_ZERO) - (float)((int)r - SW_ZERO)) / S16;
    }
    if (k == K_CODE16) {
        int16_t f = sw16_code<false>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        int16_t r = sw16_code<true>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        if (f >= SW_SAT_LIM || r >= SW_SAT_LIM) {   // int16 saturation (0.02% of pairs): exact int32 scalar fallback
            W.fb_sat++;
            return (float)(ref_sw(W.CP, tc, ta, m, false, GO16, GE16, false, 0) - ref_sw(W.CP, tc, ta, m, true, GO16, GE16, false, 0)) / S16;
        }
        return (float)((int)f - (int)r) / S16;
    }
    if (k == K_CODE16J) {
        int16_t f = sw16_code<false, true>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        int16_t r = sw16_code<true, true>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        if (f >= SW_SAT_LIM || r >= SW_SAT_LIM) { W.fb_sat++;
            return (float)(ref_sw(W.CP, tc, ta, m, false, GO16, GE16, false, 0) - ref_sw(W.CP, tc, ta, m, true, GO16, GE16, false, 0)) / S16; }
        return (float)((int)f - (int)r) / S16;
    }
    if (k == K_REF) {
        int32_t f = ref_sw(W.CP, tc, ta, m, false, GO16, GE16, false, 0), r = ref_sw(W.CP, tc, ta, m, true, GO16, GE16, false, 0);
        return (float)(f - r) / S16;
    }
    // K_CODE8 with per-direction 16-bit fallback
    const int8_t go8 = (int8_t)std::lrintf(GAP_O * E.s8), ge8 = (int8_t)std::lrintf(GAP_E * E.s8);
    float fs, rs; W.n8++;
    int f8 = sw8_code<false>(W.CP, tc, ta, m, go8, ge8, hp, hc, fc);
    if (f8 == 255) { W.fb_fwd++; int16_t v = sw16_code<false>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        fs = (v >= SW_SAT_LIM ? (float)ref_sw(W.CP, tc, ta, m, false, GO16, GE16, false, 0) : (float)((int)v - SW_ZERO)) / S16; }
    else fs = (float)f8 / E.s8;
    int r8 = sw8_code<true>(W.CP, tc, ta, m, go8, ge8, hp, hc, fc);
    if (r8 == 255) { W.fb_rev++; int16_t v = sw16_code<true>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc);
        rs = (v >= SW_SAT_LIM ? (float)ref_sw(W.CP, tc, ta, m, true, GO16, GE16, false, 0) : (float)((int)v - SW_ZERO)) / S16; }
    else rs = (float)r8 / E.s8;
    return fs - rs;
}

// ---------------------------------------------------------------------------------------------
// Inter-query kernel: 16 queries (lanes) x one target at a time, plain row/column DP, no lazy-F.
// Profile layout P[k][i] = __m256i over 16 queries. For a full scan with no prefilter.
// ---------------------------------------------------------------------------------------------
struct IQProfile {
    int nmax = 0; int nq = 0; std::vector<int> ns;
    AlignedBuf Pc, Pa, Pr;   // [256][nmax], [20][nmax], [20][nmax]  x 16 lanes int16
    void build(const std::vector<uint32_t>& qs) {
        nq = qs.size(); ns.resize(16, 0); nmax = 0;
        std::vector<CodeProfile> cps(nq);
        for (int l = 0; l < nq; l++) { cps[l].build(qs[l], false); ns[l] = cps[l].n; nmax = std::max(nmax, ns[l]); }
        Pc.ensure((size_t)256 * nmax * 32); Pa.ensure((size_t)20 * nmax * 32); Pr.ensure((size_t)20 * nmax * 32);
        int16_t* pc = (int16_t*)Pc.ptr; int16_t* pa = (int16_t*)Pa.ptr; int16_t* pr = (int16_t*)Pr.ptr;
        for (int i = 0; i < nmax; i++) for (int l = 0; l < 16; l++) {
            bool ok = l < nq && i < ns[l];
            for (int k = 0; k < 256; k++) pc[((size_t)k * nmax + i) * 16 + l] = ok ? (int16_t)cps[l].ic[(size_t)i * 256 + k] : 0;
            for (int a = 0; a < 20; a++) {
                pa[((size_t)a * nmax + i) * 16 + l] = ok ? (int16_t)cps[l].ia[(size_t)i * 20 + a] : (int16_t)-16000;
                pr[((size_t)a * nmax + i) * 16 + l] = ok ? (int16_t)cps[l].ir[(size_t)i * 20 + a] : (int16_t)-16000;
            }
        }
    }
};
template <bool REV>
static __m256i iq_sw16(const IQProfile& P, const uint8_t* tc, const uint8_t* ta, int m, int16_t go, int16_t ge,
                       __m256i* __restrict H, __m256i* __restrict F) {
    const int n = P.nmax;
    const __m256i v_zero = _mm256_set1_epi16(SW_ZERO), v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go = _mm256_set1_epi16(go), v_ge = _mm256_set1_epi16(ge);
    for (int i = 0; i < n; i++) { H[i] = v_zero; F[i] = v_neginf; }
    __m256i best = v_zero;
    const __m256i* Pc = (const __m256i*)P.Pc.ptr; const __m256i* Pa = (const __m256i*)(REV ? P.Pr.ptr : P.Pa.ptr);
    for (int jj = 0; jj < m; jj++) {
        const int j = REV ? m - 1 - jj : jj;
        const __m256i* __restrict pc = Pc + (size_t)tc[j] * n;
        const __m256i* __restrict pa = Pa + (size_t)ta[j] * n;
        __m256i diag = v_zero, Ev = v_neginf;
        for (int i = 0; i < n; i++) {
            __m256i hold = H[i];
            __m256i f = _mm256_max_epi16(_mm256_subs_epi16(hold, v_go), _mm256_subs_epi16(F[i], v_ge));
            F[i] = f;
            __m256i h = _mm256_adds_epi16(diag, _mm256_adds_epi16(pc[i], pa[i]));
            h = _mm256_max_epi16(_mm256_max_epi16(h, v_zero), _mm256_max_epi16(Ev, f));
            diag = hold; H[i] = h;
            best = _mm256_max_epi16(best, h);
            Ev = _mm256_max_epi16(_mm256_subs_epi16(h, v_go), _mm256_subs_epi16(Ev, v_ge));
        }
    }
    return best;
}

// ---------------------------------------------------------------------------------------------
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: see header\n"; return 1; }
    E.init();
    std::string mode = argv[1];
    if (mode == "check") {
        auto Q = read_pairs(argv[2], atoi(argv[3]));
        Work W; uint64_t npair = 0, bad16 = 0, bad8 = 0, n8ok = 0;
        const int8_t go8 = (int8_t)std::lrintf(GAP_O * E.s8), ge8 = (int8_t)std::lrintf(GAP_E * E.s8);
        __m256i *hp = (__m256i*)W.hp.ptr, *hc = (__m256i*)W.hc.ptr, *fc = (__m256i*)W.fc.ptr;
        for (auto& qp : Q) {
            W.CP.build(qp.q, true);
            for (uint32_t t : qp.t) {
                const DomRec& td = E.db.doms[t]; int m = td.L; const uint8_t* tc = E.codes + td.res_off; const uint8_t* ta = E.db.aa_code + td.res_off;
                for (int rev = 0; rev < 2; rev++) {
                    int32_t r = ref_sw(W.CP, tc, ta, m, rev, GO16, GE16, false, 0);
                    int32_t s = (rev ? (int)sw16_code<true>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc) : (int)sw16_code<false>(W.CP, tc, ta, m, GO16, GE16, hp, hc, fc)) - SW_ZERO;
                    if (r != s) { if (bad16 < 5) fprintf(stderr, "16-bit mismatch q=%u t=%u rev=%d ref=%d simd=%d\n", qp.q, t, rev, r, s); bad16++; }
                    int32_t r8 = ref_sw(W.CP, tc, ta, m, rev, go8, ge8, true, 1 << 30);
                    int s8 = rev ? sw8_code<true>(W.CP, tc, ta, m, go8, ge8, hp, hc, fc) : sw8_code<false>(W.CP, tc, ta, m, go8, ge8, hp, hc, fc);
                    if (r8 < 255) { n8ok++; if (s8 != r8) { if (bad8 < 5) fprintf(stderr, "8-bit mismatch q=%u t=%u rev=%d ref=%d simd=%d\n", qp.q, t, rev, r8, s8); bad8++; } }
                    else if (s8 != 255) { if (bad8 < 5) fprintf(stderr, "8-bit missed saturation ref=%d simd=%d\n", r8, s8); bad8++; }
                }
                npair++;
            }
        }
        // inter-query kernel vs reference: first 16 queries x their first 50 targets
        uint64_t badiq = 0, niq = 0;
        {
            std::vector<uint32_t> qs; for (size_t i = 0; i < Q.size() && qs.size() < 16; i++) qs.push_back(Q[i].q);
            IQProfile IP; IP.build(qs);
            AlignedBuf Hb((size_t)IP.nmax * 32), Fb((size_t)IP.nmax * 32);
            std::vector<CodeProfile> cps(qs.size()); for (size_t l = 0; l < qs.size(); l++) cps[l].build(qs[l], false);
            for (int ti = 0; ti < 50; ti++) {
                uint32_t t = Q[0].t[ti]; const DomRec& td = E.db.doms[t]; int m = td.L; const uint8_t* tc = E.codes + td.res_off; const uint8_t* ta = E.db.aa_code + td.res_off;
                for (int rev = 0; rev < 2; rev++) {
                    __m256i b = rev ? iq_sw16<true>(IP, tc, ta, m, GO16, GE16, (__m256i*)Hb.ptr, (__m256i*)Fb.ptr) : iq_sw16<false>(IP, tc, ta, m, GO16, GE16, (__m256i*)Hb.ptr, (__m256i*)Fb.ptr);
                    alignas(32) int16_t bb[16]; _mm256_store_si256((__m256i*)bb, b);
                    for (size_t l = 0; l < qs.size(); l++) { int32_t r = ref_sw(cps[l], tc, ta, m, rev, GO16, GE16, false, 0); niq++; if (r != bb[l] - SW_ZERO) badiq++; }
                }
            }
        }
        printf("check: pairs %lu  16-bit mismatches %lu / %lu  8-bit (unsaturated %lu of %lu) mismatches %lu  inter-query mismatches %lu / %lu\n",
               npair, bad16, 2 * npair, n8ok, 2 * npair, bad8, badiq, niq);
        return 0;
    }
    if (mode == "bench") {
        auto Q = read_pairs(argv[2], atoi(argv[3])); int reps = atoi(argv[4]);
        uint64_t cells = 0, npairs = 0;
        for (auto& qp : Q) for (uint32_t t : qp.t) { cells += (uint64_t)E.db.doms[qp.q].L * E.db.doms[t].L; npairs++; }
        Work W;
        const char* knames[] = {"stock", "code16", "code8", "code16j"};
        const Kern kk[] = {K_STOCK, K_CODE16, K_CODE8, K_CODE16J};
        const int NK = E.aaexp ? 4 : 3;
        std::vector<double> tc_[4], tw_[4]; std::vector<double> tparts[6];
        volatile float sink = 0;
        for (int r = 0; r < reps; r++) {
            for (int k = 0; k < NK; k++) {
                double c0 = thread_cpu(), w0 = wall_now();
                for (auto& qp : Q) { prep_query(W, qp.q, kk[k]); for (uint32_t t : qp.t) sink = sink + score_pair(W, t, kk[k]); }
                tc_[k].push_back(thread_cpu() - c0); tw_[k].push_back(wall_now() - w0);
            }
            // stock component split: unary only, unary+fwd, (rev = full - unary - fwd)
            {
                double c0 = thread_cpu();
                for (auto& qp : Q) { prep_query(W, qp.q, K_STOCK); for (uint32_t t : qp.t) { const DomRec& td = E.db.doms[t];
                    build_unary_qstriped_mmap_avx2(W.QP, E.db.feat_u8 + td.res_off * 55, E.db.rscale_f32 + td.res_off, E.db.aa_code + td.res_off, false, E.b62_to_fs, td.L, 55, (__m256i*)W.ustr.ptr); } }
                tparts[0].push_back(thread_cpu() - c0);
                c0 = thread_cpu();
                for (auto& qp : Q) { prep_query(W, qp.q, K_STOCK); for (uint32_t t : qp.t) { const DomRec& td = E.db.doms[t]; int bi, bj;
                    build_unary_qstriped_mmap_avx2(W.QP, E.db.feat_u8 + td.res_off * 55, E.db.rscale_f32 + td.res_off, E.db.aa_code + td.res_off, false, E.b62_to_fs, td.L, 55, (__m256i*)W.ustr.ptr);
                    sink = sink + farrar_qstriped_fwd_endpos_avx2((__m256i*)W.ustr.ptr, W.QP.L, td.L, W.QP.segQ, GO16, GE16, false, (__m256i*)W.hp.ptr, (__m256i*)W.hc.ptr, (__m256i*)W.fc.ptr, (__m256i*)W.hb.ptr, bi, bj); } }
                tparts[1].push_back(thread_cpu() - c0);
                // code16 forward only, and profile build only
                c0 = thread_cpu();
                for (auto& qp : Q) { prep_query(W, qp.q, K_CODE16); for (uint32_t t : qp.t) { const DomRec& td = E.db.doms[t];
                    sink = sink + sw16_code<false>(W.CP, E.codes + td.res_off, E.db.aa_code + td.res_off, td.L, GO16, GE16, (__m256i*)W.hp.ptr, (__m256i*)W.hc.ptr, (__m256i*)W.fc.ptr); } }
                tparts[2].push_back(thread_cpu() - c0);
                c0 = thread_cpu();
                for (auto& qp : Q) prep_query(W, qp.q, K_CODE8);
                tparts[3].push_back(thread_cpu() - c0);
            }
        }
        printf("bench: %zu queries, %lu pairs, %.3g cells per pass (n*m), reps %d, s8 %.3f\n", Q.size(), npairs, (double)cells, reps, E.s8);
        double base = median(tc_[0]);
        for (int k = 0; k < NK; k++) {
            double c = median(tc_[k]), w = median(tw_[k]);
            printf("  %-7s cpu %.3fs (wall %.3fs)  fwd+rev pair-GCUPS(cpu) %.3f  per-pass GCUPS %.3f  speedup vs stock %.2fx\n",
                   knames[k], c, w, cells / c * 1e-9, 2 * cells / c * 1e-9, base / c);
        }
        printf("  stock split (cpu medians): unary %.3fs, fwd %.3fs, rev %.3fs ; code16 fwd-only %.3fs ; code profile build (all queries) %.3fs\n",
               median(tparts[0]), median(tparts[1]) - median(tparts[0]), base - median(tparts[1]), median(tparts[2]), median(tparts[3]));
        printf("  code8 fallbacks: fwd %.3f rev %.3f of pairs\n", (double)W.fb_fwd / W.n8, (double)W.fb_rev / W.n8);
        printf("  all reps cpu stock/code16/code8:"); for (int r = 0; r < reps; r++) { printf(" ["); for (int k = 0; k < NK; k++) printf(" %.2f", tc_[k][r]); printf("]"); } printf("\n");
        return 0;
    }
    if (mode == "score") {
        auto Q = read_pairs(argv[2], 0); std::string kn = argv[4]; int th = atoi(argv[5]);
        Kern k = kn == "stock" ? K_STOCK : kn == "code16" ? K_CODE16 : kn == "code8" ? K_CODE8 : kn == "code16j" ? K_CODE16J : K_REF;
        std::vector<std::string> outs(Q.size());
        uint64_t n8 = 0, ff = 0, fr = 0, fs_ = 0;
        double w0 = wall_now();
        #pragma omp parallel num_threads(th) reduction(+:n8,ff,fr,fs_)
        {
            Work W;
            #pragma omp for schedule(dynamic, 1)
            for (size_t qi = 0; qi < Q.size(); qi++) {
                prep_query(W, Q[qi].q, k);
                std::vector<std::pair<float, uint32_t>> h; h.reserve(Q[qi].t.size());
                for (uint32_t t : Q[qi].t) h.push_back({score_pair(W, t, k), t});
                std::stable_sort(h.begin(), h.end(), [](auto& a, auto& b) { return a.first > b.first; });
                char buf[64]; std::string& o = outs[qi];
                for (auto& x : h) { o.append(E.db.dom_name(Q[qi].q), E.db.doms[Q[qi].q].name_len); o.push_back('\t');
                    o.append(E.db.dom_name(x.second), E.db.doms[x.second].name_len); int nb = snprintf(buf, 64, "\t%.6g\n", x.first); o.append(buf, nb); }
            }
            n8 += W.n8; ff += W.fb_fwd; fr += W.fb_rev; fs_ += W.fb_sat;
        }
        double w = wall_now() - w0;
        FILE* f = fopen(argv[3], "wb"); for (auto& o : outs) fwrite(o.data(), 1, o.size(), f); fclose(f);
        fprintf(stderr, "score %s: %zu queries, wall %.1fs", kn.c_str(), Q.size(), w);
        if (k == K_CODE8) fprintf(stderr, ", 8-bit fallback fwd %.3f rev %.3f", (double)ff / n8, (double)fr / n8);
        fprintf(stderr, ", int16 saturation fallbacks %lu\n", fs_);
        return 0;
    }
    if (mode == "iq") {
        // NQ queries (taken in DB order from queries_sub, grouped in 16s by length) against NT targets (DB order), REPS reps.
        int NQ = atoi(argv[2]), NT = atoi(argv[3]), reps = atoi(argv[4]);
        std::vector<uint32_t> qs; { std::ifstream f(std::string(BASE) + "/data/prep/queries_sub.txt"); std::string nm;
            while (f >> nm && (int)qs.size() < NQ) { int id = E.db.find_name(nm.data(), nm.size()); if (id >= 0) qs.push_back(id); } }
        std::sort(qs.begin(), qs.end(), [](uint32_t a, uint32_t b) { return E.db.doms[a].L < E.db.doms[b].L; });
        std::vector<uint32_t> ts; for (uint32_t t = 0; t < E.db.hdr->n_doms && (int)ts.size() < NT; t += 7) if (E.db.doms[t].L) ts.push_back(t);
        uint64_t useful = 0, padded = 0;
        std::vector<IQProfile> IPs;
        for (size_t b = 0; b < qs.size(); b += 16) { std::vector<uint32_t> g(qs.begin() + b, qs.begin() + std::min(qs.size(), b + 16)); IPs.emplace_back(); IPs.back().build(g); }
        uint64_t tl = 0; for (uint32_t t : ts) tl += E.db.doms[t].L;
        for (auto& P : IPs) { for (int l = 0; l < P.nq; l++) useful += (uint64_t)P.ns[l] * tl; padded += (uint64_t)16 * P.nmax * tl; }
        int maxn = 0; for (auto& P : IPs) maxn = std::max(maxn, P.nmax);
        AlignedBuf Hb((size_t)maxn * 32), Fb((size_t)maxn * 32);
        Work W;
        std::vector<double> tiq, tst; volatile int sink = 0;
        for (int r = 0; r < reps; r++) {
            double c0 = thread_cpu();
            for (auto& P : IPs) for (uint32_t t : ts) { const DomRec& td = E.db.doms[t];
                __m256i a = iq_sw16<false>(P, E.codes + td.res_off, E.db.aa_code + td.res_off, td.L, GO16, GE16, (__m256i*)Hb.ptr, (__m256i*)Fb.ptr);
                __m256i b = iq_sw16<true>(P, E.codes + td.res_off, E.db.aa_code + td.res_off, td.L, GO16, GE16, (__m256i*)Hb.ptr, (__m256i*)Fb.ptr);
                sink += _mm256_extract_epi16(_mm256_sub_epi16(a, b), 0); }
            tiq.push_back(thread_cpu() - c0);
            // same pairs with the striped code16 kernel and the stock kernel (one query at a time)
            c0 = thread_cpu();
            for (uint32_t q : qs) { prep_query(W, q, K_CODE16); for (uint32_t t : ts) sink += (int)score_pair(W, t, K_CODE16); }
            tst.push_back(thread_cpu() - c0);
        }
        std::vector<double> tsk;
        for (int r = 0; r < std::max(1, reps / 2); r++) { double c0 = thread_cpu();
            for (uint32_t q : qs) { prep_query(W, q, K_STOCK); for (uint32_t t : ts) sink += (int)score_pair(W, t, K_STOCK); }
            tsk.push_back(thread_cpu() - c0); }
        double a = median(tiq), b = median(tst), c = median(tsk);
        printf("iq: %zu queries x %zu targets, useful cells %.3g (padding overhead %.1f%%)\n", qs.size(), ts.size(), (double)useful, 100.0 * (padded - useful) / useful);
        printf("  inter-query16 fwd+rev: cpu %.3fs  pair-GCUPS %.3f\n", a, useful / a * 1e-9);
        printf("  striped code16 fwd+rev: cpu %.3fs  pair-GCUPS %.3f\n", b, useful / b * 1e-9);
        printf("  stock fwd+rev (unary+farrar): cpu %.3fs  pair-GCUPS %.3f\n", c, useful / c * 1e-9);
        printf("  ratios: iq/stock %.2fx  code16/stock %.2fx\n", c / a, c / b);
        return 0;
    }
    std::cerr << "unknown mode\n"; return 1;
}
