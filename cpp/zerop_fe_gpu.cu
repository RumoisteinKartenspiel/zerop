// sw_fast_0p_gpu: standalone CUDA 0PDBv4 Stage-1/Stage-2 search engine.
// License: MIT (see LICENSE and THIRD_PARTY_LICENSES.md). Strictly enforces csls = 0.0 and
// zero-parameter 0p scoring.
// Provenance: the Stage-3 TM-score (namespace mtm) is an independent clean-room implementation of
// Horn (1987) quaternion superposition and the Zhang & Skolnick (2004, 2005) TM-score search; it
// contains no TM-align or Foldseek code. Composition bias (build_stock_submat / comp_bias_int8)
// follows MMseqs2's MIT-licensed composition-bias formulation, and the BLOSUM62 table matches the
// one shipped with MMseqs2 (MIT); see THIRD_PARTY_LICENSES.md.
//
// Build: cmake -S . -B build -DZEROP_WITH_CUDA=ON && cmake --build build --target sw_fast_0p_gpu

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#if __has_include(<cub/cub.cuh>)
#include <cub/cub.cuh>
#elif __has_include(<cccl/cub/cub.cuh>)
#include <cccl/cub/cub.cuh>
#else
#error "CUB header (<cub/cub.cuh> or <cccl/cub/cub.cuh>) not found in CUDA include path"
#endif

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>

static const float B62[20][20] = {
// BLOSUM62, row/column order ARNDCQEGHILKMFPSTWYV.
{ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
{-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
{-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
{-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
{ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
{-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
{-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
{ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
{-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
{-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
{-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
{-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
{-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
{-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
{-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
{ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
{ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
{-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
{-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
{ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}
};
static double g_t3_tracesw=0,g_t3_traceback=0,g_t3_metrics=0;
static const char* B62_ORDER = "ARNDCQEGHILKMFPSTWYV";
static const char* FS_ORDER  = "ACDEFGHIKLMNPQRSTVWY";

static const double PROBM[20][20] = {
    { 3.9291,-0.4085,-1.7534,-0.8639,-2.2101, 0.1596,-1.6251,-1.3218,-0.7340,-1.4646,-0.9353,-1.5307,-0.8143,-0.8040,-1.4135, 1.1158,-0.0454,-0.1894,-2.5269,-1.7640},
    {-0.4085, 8.5821,-3.4600,-3.6125,-2.3755,-2.5004,-2.9878,-1.2277,-3.0363,-1.2775,-1.4198,-2.6598,-2.7952,-2.9019,-3.3892,-0.8750,-0.8667,-0.8077,-2.3041,-2.4071},
    {-1.7534,-3.4600, 5.7742, 1.5103,-3.4839,-1.3135,-1.1189,-3.1212,-0.7018,-3.6057,-3.0585, 1.2717,-1.4801,-0.3134,-1.6058,-0.2610,-1.0507,-3.1426,-4.2143,-3.0650},
    {-0.8639,-3.6125, 1.5103, 4.9028,-3.1924,-2.1102,-0.1177,-3.1944, 0.7753,-2.8465,-1.9980,-0.2680,-1.1162, 1.8546,-0.1154,-0.1469,-0.8633,-2.4423,-2.8354,-2.0205},
    {-2.2101,-2.3755,-3.4839,-3.1924, 6.0461,-3.1074,-1.2342,-0.1609,-3.0787, 0.4148, 0.0126,-2.9940,-3.5973,-3.1644,-2.7863,-2.3690,-2.1076,-0.8490, 0.9176, 2.9391},
    { 0.1596,-2.5004,-1.3135,-2.1102,-3.1074, 5.5633,-2.0409,-3.7249,-1.5280,-3.6270,-2.6766,-0.4228,-2.1335,-1.7852,-2.3041,-0.2925,-1.5754,-3.1387,-2.4915,-3.0398},
    {-1.6251,-2.9878,-1.1189,-0.1177,-1.2342,-2.0409, 7.5111,-3.2316,-0.7210,-2.7867,-1.5513, 0.5785,-2.1609, 0.4480,-0.2499,-0.8816,-1.6859,-3.1175,-2.3422, 1.6926},
    {-1.3218,-1.2277,-3.1212,-3.1944,-0.1609,-3.7249,-3.2316, 3.9985,-2.6701, 1.5216, 1.1268,-3.2170,-2.7567,-2.7696,-2.9902,-2.3482,-0.7176, 2.5470,-2.5805,-1.3314},
    {-0.7340,-3.0363,-0.7018, 0.7753,-3.0787,-1.5280,-0.7210,-2.6701, 4.5046,-2.4468,-1.3547,-0.1790,-1.0136, 1.2726, 2.1087,-0.2034,-0.6696,-2.2624,-2.9564,-1.8200},
    {-1.4646,-1.2775,-3.6057,-2.8465, 0.4148,-3.6270,-2.7867, 1.5216,-2.4468, 3.8494, 1.9918,-3.3789,-2.8601,-2.1339,-2.1546,-2.4426,-1.1975, 0.7884,-1.6319,-1.0621},
    {-0.9353,-1.4198,-3.0585,-1.9980, 0.0126,-2.6766,-1.5513, 1.1268,-1.3547, 1.9918, 5.3926,-2.1509,-2.4764,-0.4210,-1.3671,-1.4809,-0.6663, 0.6872,-1.4248,-0.9949},
    {-1.5307,-2.6598, 1.2717,-0.2680,-2.9940,-0.4228, 0.5785,-3.2170,-0.1790,-3.3789,-2.1509, 5.6532,-2.0004, 0.0017,-0.4398, 0.6009,-0.0461,-2.8763,-3.6959,-2.0818},
    {-0.8143,-2.7952,-1.4801,-1.1162,-3.5973,-2.1335,-2.1609,-2.7567,-1.0136,-2.8601,-2.4764,-2.0004, 7.3646,-1.2819,-2.1086,-0.8090,-1.0753,-2.3487,-3.6542,-2.9198},
    {-0.8040,-2.9019,-0.3134, 1.8546,-3.1644,-1.7852, 0.4480,-2.7696, 1.2726,-2.1339,-0.4210, 0.0017,-1.2819, 5.2851, 0.9828,-0.1011,-0.6753,-2.1984,-1.9465,-1.4211},
    {-1.4135,-3.3892,-1.6058,-0.1154,-2.7863,-2.3041,-0.2499,-2.9902, 2.1087,-2.1546,-1.3671,-0.4398,-2.1086, 0.9828, 5.4735,-0.7648,-1.1223,-2.5026,-2.6794,-1.6939},
    { 1.1158,-0.8750,-0.2610,-0.1469,-2.3690,-0.2925,-0.8816,-2.3482,-0.2034,-2.4426,-1.4809, 0.6009,-0.8090,-0.1011,-0.7648, 3.8844, 1.3811,-1.6462,-2.7519,-1.6858},
    {-0.0454,-0.8667,-1.0507,-0.8633,-2.1076,-1.5754,-1.6859,-0.7176,-0.6696,-1.1975,-0.6663,-0.0461,-1.0753,-0.6753,-1.1223, 1.3811, 4.5453,-0.0555,-2.4289,-1.6060},
    {-0.1894,-0.8077,-3.1426,-2.4423,-0.8490,-3.1387,-3.1175, 2.5470,-2.2624, 0.7884, 0.6872,-2.8763,-2.3487,-2.1984,-2.5026,-1.6462,-0.0555, 3.7689,-2.8343,-1.2075},
    {-2.5269,-2.3041,-4.2143,-2.8354, 0.9176,-2.4915,-2.3422,-2.5805,-2.9564,-1.6319,-1.4248,-3.6959,-3.6542,-1.9465,-2.6794,-2.7519,-2.4289,-2.8343,10.5040, 2.1542},
    {-1.7640,-2.4071,-3.0650,-2.0205, 2.9391,-3.0398, 1.6926,-1.3314,-1.8200,-1.0621,-0.9949,-2.0818,-2.9198,-1.4211,-1.6939,-1.6859,-1.6060,-1.2075, 2.1542, 6.5950}
};

static const double PBACK_RAW[21] = {
    0.07422, 0.02469, 0.05363, 0.05431, 0.04742, 0.07415, 0.02621, 0.06792, 0.05815, 0.09891,
    0.02499, 0.04465, 0.03854, 0.03426, 0.05161, 0.05723, 0.05089, 0.07292, 0.01303, 0.03228, 0.00001
};

static inline short clamp_submat_i16(double v) {
    if (!std::isfinite(v)) return 0;
    double r = (v < 0.0 ? v - 0.5 : v + 0.5);
    if (r > 32767.0) return 32767;
    if (r < -32768.0) return -32768;
    return (short)r;
}

static void build_stock_submat(double bitFactor, short M[21][21], double pBack[21]) {
    const double lam_over_ln2 = 0.34657 / std::log(2.0);
    for (int i = 0; i < 20; i++) pBack[i] = PBACK_RAW[i] * (1.0 - PBACK_RAW[20]);
    pBack[20] = PBACK_RAW[20];
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
            double v = bitFactor * lam_over_ln2 * PROBM[i][j];
            M[i][j] = clamp_submat_i16(v);
        }
    }
    for (int k = 0; k < 21; k++) {
        double v = bitFactor * lam_over_ln2 * (-1.0);
        short sv = clamp_submat_i16(v);
        M[k][20] = sv;
        M[20][k] = sv;
    }
}

static void comp_bias_int8(const int* seq, int N, const short M[21][21], const double pBack[21],
                           float scale, std::vector<float>& out) {
    const int windowSize = 40;
    out.resize(N);
    for (int i = 0; i < N; i++) {
        const int minPos = std::max(0, i - windowSize / 2);
        const int maxPos = std::min(N, i + windowSize / 2);
        const int windowLength = maxPos - minPos;
        int sum = 0;
        const short* row = M[seq[i]];
        for (int j = minPos; j < maxPos; j++) sum += row[seq[j]];
        sum -= row[seq[i]];
        float deltaS = (float)sum / (-1.0f * (float)windowLength);
        for (int a = 0; a < 21; a++) deltaS += (float)(pBack[a] * (float)row[a]);
        float t = scale * deltaS;
        out[i] = (float)((t < 0.0f) ? t - 0.5f : t + 0.5f);
        out[i] = (float)(int)(out[i]);
    }
}

static constexpr int16_t SW_ZERO    = -28000;
static constexpr int16_t SW_NEGINF  = -32000;
static constexpr int16_t SW_SAT_LIM =  32750;
static constexpr int     Q_INT8_MAX =  90;
static constexpr int     WARPS_PER_CTA = 4;
static constexpr int     TARGET_RING_STRIDE = 33;

struct DbHeader {
    char     magic[8];
    uint32_t n_doms;
    uint32_t n_alignable;
    uint32_t dim;
    uint32_t tier0_dim;
    uint64_t total_res;
    uint32_t max_L;
    uint32_t hash_cap;
    uint64_t names_bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(DbHeader) == 64, "DbHeader must be 64 bytes");

struct DomRec {
    uint64_t res_off;
    uint32_t name_off;
    uint16_t name_len;
    uint16_t L;
    uint32_t flags;
    uint32_t pad[3];
};
static_assert(sizeof(DomRec) == 32, "DomRec must be 32 bytes");

struct HashSlot {
    uint32_t hash;
    uint32_t dom_id;
};
static_assert(sizeof(HashSlot) == 8, "HashSlot must be 8 bytes");

struct MmapFile {
    int fd = -1;
    size_t size = 0;
    const uint8_t* data = nullptr;
    MmapFile() = default;
    ~MmapFile() { close_map(); }
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    bool open_map(const std::string& path, bool required = true) {
        close_map();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (required) std::cerr << "ERROR: cannot open " << path << "\n";
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0) {
            ::close(fd); fd = -1;
            if (required) std::cerr << "ERROR: fstat failed " << path << "\n";
            return false;
        }
        size = (size_t)st.st_size;
        if (size > 0) {
            void* p = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd); fd = -1; size = 0;
                if (required) std::cerr << "ERROR: mmap failed " << path << "\n";
                return false;
            }
            data = (const uint8_t*)p;
        }
        return true;
    }
    void close_map() {
        if (data && size > 0) ::munmap((void*)data, size);
        if (fd >= 0) ::close(fd);
        data = nullptr; size = 0; fd = -1;
    }
    void evict_range(size_t off, size_t len) const {
        if (fd < 0 || !data || len == 0 || off >= size) return;
        size_t end = std::min(size, off + len);
        long ps = ::sysconf(_SC_PAGESIZE);
        size_t page = (ps > 0) ? (size_t)ps : 4096u;
        size_t a_off = off & ~(page - 1u);
        size_t a_end = (end == size) ? size : (end & ~(page - 1u));
        if (a_end > a_off) {
            (void)::madvise((void*)(data + a_off), a_end - a_off, MADV_DONTNEED);
            (void)::posix_fadvise(fd, (off_t)a_off, (off_t)(a_end - a_off), POSIX_FADV_DONTNEED);
        }
    }
    void evict_all() const {
        if (fd < 0 || !data || size == 0) return;
        (void)::madvise((void*)data, size, MADV_DONTNEED);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
};

static inline bool checked_add(size_t a, size_t b, size_t& out) {
    out = a + b;
    return out >= a;
}
static inline bool checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
static inline uint32_t fnv1a_32(const char* s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

struct MmapDB {
    MmapFile f_meta, f_tier0, f_feat, f_rscale, f_aa, f_ca;
    const DbHeader* hdr = nullptr;
    const DomRec*   doms = nullptr;
    const HashSlot* htab = nullptr;
    const char*     names_base = nullptr;
    const uint16_t* tier0_fp16 = nullptr;
    const uint8_t*  feat_u8 = nullptr;
    const float*    rscale_f32 = nullptr;
    const uint8_t*  aa_code = nullptr;
    const float*    ca_soa = nullptr;

    bool open(const std::string& prefix, bool need_tier0, bool need_ca) {
        if (!f_meta.open_map(prefix + ".meta")) return false;
        if (f_meta.size < sizeof(DbHeader)) { std::cerr << "Corrupt .meta\n"; return false; }
        hdr = (const DbHeader*)f_meta.data;
        if (std::memcmp(hdr->magic, "0PDBv4", 6) != 0) {
            std::cerr << "Invalid magic in " << prefix << ".meta\n";
            return false;
        }
        if (hdr->dim != 55) {
            std::cerr << "ERROR: unsupported feature dim " << hdr->dim << " (GPU engine requires D=55)\n";
            return false;
        }
        if (hdr->tier0_dim == 0 || (hdr->tier0_dim % 8) != 0) {
            std::cerr << "ERROR: unsupported tier0_dim " << hdr->tier0_dim << " (expected positive multiple of 8)\n";
            return false;
        }
        if (hdr->hash_cap == 0 || (hdr->hash_cap & (hdr->hash_cap - 1)) != 0) {
            std::cerr << "ERROR: invalid hash_cap in " << prefix << ".meta\n";
            return false;
        }
        size_t off_doms = sizeof(DbHeader), off_htab = 0, off_names = 0, x = 0;
        if (!checked_mul((size_t)hdr->n_doms, sizeof(DomRec), x) || !checked_add(off_doms, x, off_htab) ||
            !checked_mul((size_t)hdr->hash_cap, sizeof(HashSlot), x) || !checked_add(off_htab, x, off_names)) {
            std::cerr << "ERROR: .meta extent overflow in " << prefix << ".meta\n";
            return false;
        }
        if (off_names > f_meta.size || (size_t)hdr->names_bytes > f_meta.size - off_names) {
            std::cerr << "ERROR: truncated .meta file: " << prefix << ".meta\n";
            return false;
        }
        doms       = (const DomRec*)(f_meta.data + off_doms);
        htab       = (const HashSlot*)(f_meta.data + off_htab);
        names_base = (const char*)(f_meta.data + off_names);
        uint64_t prev_end = 0;
        bool has_pos = false;
        for (uint32_t i = 0; i < hdr->n_doms; i++) {
            const DomRec& d = doms[i];
            if ((uint64_t)d.name_off + d.name_len > hdr->names_bytes) {
                std::cerr << "ERROR: name span outside .meta names blob (domain " << i << ")\n";
                return false;
            }
            if (d.L > hdr->max_L) {
                std::cerr << "ERROR: record length exceeds header max_L (domain " << i << ")\n";
                return false;
            }
            if (d.L > 0) {
                if (d.res_off > hdr->total_res || (uint64_t)d.L > hdr->total_res - d.res_off) {
                    std::cerr << "ERROR: residue span outside sidecars (domain " << i << ")\n";
                    return false;
                }
                if (has_pos && d.res_off < prev_end) {
                    std::cerr << "ERROR: overlapping or non-monotonic residue spans in " << prefix << ".meta (domain " << i << ")\n";
                    return false;
                }
                prev_end = d.res_off + (uint64_t)d.L;
                has_pos = true;
            }
        }
        for (uint32_t slot = 0; slot < hdr->hash_cap; slot++) {
            uint32_t id = htab[slot].dom_id;
            if (id != 0xFFFFFFFFu && id >= hdr->n_doms) {
                std::cerr << "ERROR: hash slot references out-of-range domain in " << prefix << ".meta\n";
                return false;
            }
        }
        if (need_tier0) {
            if (!f_tier0.open_map(prefix + ".tier0_fp16")) return false;
            size_t need = 0;
            if (!checked_mul((size_t)hdr->n_doms, (size_t)hdr->tier0_dim, need) ||
                !checked_mul(need, sizeof(uint16_t), need) || f_tier0.size < need) {
                std::cerr << "ERROR: truncated .tier0_fp16\n"; return false;
            }
            tier0_fp16 = (const uint16_t*)f_tier0.data;
        }
        if (!f_feat.open_map(prefix + ".feat_u8")) return false;
        if (!f_rscale.open_map(prefix + ".rscale_f32")) return false;
        if (!f_aa.open_map(prefix + ".aa")) return false;
        size_t feat_need = 0, rs_need = 0;
        if (!checked_mul((size_t)hdr->total_res, (size_t)hdr->dim, feat_need) ||
            !checked_mul((size_t)hdr->total_res, sizeof(float), rs_need) ||
            f_feat.size < feat_need || f_rscale.size < rs_need || f_aa.size < (size_t)hdr->total_res) {
            std::cerr << "ERROR: truncated DB sidecar file for " << prefix << "\n";
            return false;
        }
        feat_u8    = f_feat.data;
        rscale_f32 = (const float*)f_rscale.data;
        aa_code    = f_aa.data;
        if (need_ca) {
            if (!f_ca.open_map(prefix + ".ca")) return false;
            if (f_ca.size < (size_t)hdr->total_res * 3 * sizeof(float)) {
                std::cerr << "ERROR: truncated .ca file for " << prefix << "\n";
                return false;
            }
            ca_soa = (const float*)f_ca.data;
        }
        return true;
    }
    inline const char* dom_name(uint32_t id) const { return names_base + doms[id].name_off; }
    int find_name(const char* s, size_t len) const {
        uint32_t h = fnv1a_32(s, len);
        uint32_t mask = hdr->hash_cap - 1;
        uint32_t slot = h & mask;
        for (uint32_t probe = 0; probe < hdr->hash_cap; probe++) {
            uint32_t id = htab[slot].dom_id;
            if (id == 0xFFFFFFFFu) return -1;
            if (htab[slot].hash == h && doms[id].name_len == len &&
                std::memcmp(names_base + doms[id].name_off, s, len) == 0) return (int)id;
            slot = (slot + 1) & mask;
        }
        return -1;
    }
};

struct alignas(64) PackedResidue {
    int8_t feat[56];
    float rscale;
    uint8_t aa;
    uint8_t pad[3];
};
static_assert(sizeof(PackedResidue) == 64, "PackedResidue must be 64 bytes");

struct alignas(8) QProf {
    float rscale;
    float qscl;
    float bf;
    float br_aligned;
    int16_t delta;
    uint8_t aa;
    uint8_t pad[5];
};
static_assert(sizeof(QProf) == 24, "QProf must be 24 bytes");

struct GpuJob {
    uint32_t tid;
    uint32_t qslot;
    uint32_t admission;
    uint32_t qL;
    uint32_t tL;
    uint32_t block;
    uint32_t pad0;
    uint32_t pad1;
    uint64_t q_res_off;
    uint64_t t_res_off;
};
static_assert(sizeof(GpuJob) == 48, "GpuJob must be 48 bytes");

struct SWResult {
    float fwd;
    float rev;
    float score;
    uint32_t flags;
    int32_t fwd_i16;
    int32_t rev_i16;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(SWResult) == 32, "SWResult unexpected size");

struct MemTracker {
    uint64_t current = 0;
    uint64_t peak = 0;
    uint64_t h2d = 0;
};
static void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
#define CUDA_CHECK(x) cuda_check((x), #x)
struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    MemTracker* tr = nullptr;
    DevBuf() = default;
    explicit DevBuf(MemTracker* t) : tr(t) {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes), tr(o.tr) { o.p = nullptr; o.bytes = 0; o.tr = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(0); p = o.p; bytes = o.bytes; tr = o.tr; o.p = nullptr; o.bytes = 0; o.tr = nullptr; }
        return *this;
    }
    ~DevBuf() { reset(0); }
    void reset(size_t nbytes) {
        if (p) { cudaFree(p); if (tr) tr->current -= bytes; p = nullptr; }
        bytes = 0;
        if (nbytes) {
            cudaError_t err = cudaMalloc(&p, nbytes);
            if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
            bytes = nbytes;
            if (tr) { tr->current += bytes; tr->peak = std::max(tr->peak, tr->current); }
        }
    }
    template<typename T> T* as() { return reinterpret_cast<T*>(p); }
    template<typename T> const T* as() const { return reinterpret_cast<const T*>(p); }
};
static void memcpy_h2d(void* dst, const void* src, size_t bytes, MemTracker* tr) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    if (tr) tr->h2d += bytes;
}
static void memcpy_d2h(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
struct PinnedBuf {
    void* p = nullptr;
    size_t bytes = 0;
    PinnedBuf() = default;
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    ~PinnedBuf() { reset(0); }
    void reset(size_t nbytes) {
        if (p) { cudaFreeHost(p); p = nullptr; }
        bytes = 0;
        if (nbytes) {
            cudaError_t err = cudaHostAlloc(&p, nbytes, cudaHostAllocDefault);
            if (err != cudaSuccess) throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
            bytes = nbytes;
        }
    }
    template<typename T> T* as() { return reinterpret_cast<T*>(p); }
    template<typename T> const T* as() const { return reinterpret_cast<const T*>(p); }
};
static inline bool parse_int_strict(const std::string& val, int& out) {
    try { size_t idx = 0; out = std::stoi(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static inline bool parse_i64_strict(const std::string& val, int64_t& out) {
    try { size_t idx = 0; out = std::stoll(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static inline bool parse_float_strict(const std::string& val, float& out) {
    try { size_t idx = 0; out = std::stof(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static void pack_residue_range(const MmapDB& db, uint64_t res0, uint64_t count, PackedResidue* out) {
    const int D = (int)db.hdr->dim;
    for (uint64_t r = 0; r < count; r++) {
        const uint64_t g = res0 + r;
        const uint8_t* src = db.feat_u8 + g * (size_t)D;
        PackedResidue& d = out[r];
        for (int k = 0; k < D; k++) d.feat[k] = (int8_t)((int)src[k] - Q_INT8_MAX);
        for (int k = D; k < 56; k++) d.feat[k] = 0;
        d.rscale = db.rscale_f32[g];
        d.aa = db.aa_code[g];
        d.pad[0] = d.pad[1] = d.pad[2] = 0;
    }
}

__global__ void pack_raw_residues_kernel(const uint8_t* __restrict feat,
                                         const float* __restrict rscale,
                                         const uint8_t* __restrict aa,
                                         int D, uint64_t n,
                                         PackedResidue* __restrict out) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t* src = feat + idx * (uint64_t)D;
    PackedResidue* dst = out + idx;
    uint32_t* words = reinterpret_cast<uint32_t*>(dst->feat);
    #pragma unroll
    for (int w = 0; w < 14; w++) {
        uint32_t v = 0;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int k = w * 4 + b;
            uint32_t x = 0;
            if (k < D) x = (uint32_t)((int)src[k] - Q_INT8_MAX) & 0xffu;
            v |= x << (8 * b);
        }
        words[w] = v;
    }
    dst->rscale = rscale[idx];
    dst->aa = aa[idx];
    dst->pad[0] = dst->pad[1] = dst->pad[2] = 0;
}

__device__ inline float h16_as_float(uint16_t x) { return __half2float(__ushort_as_half(x)); }
static inline float host_h2f(uint16_t h){
    uint32_t sgn=(uint32_t)(h&0x8000u)<<16,ex=(h>>10)&0x1fu,man=h&0x3ffu,f;
    if(ex==0){if(man==0)f=sgn;else{int e=-1;do{e++;man<<=1;}while(!(man&0x400u));man&=0x3ffu;f=sgn|((uint32_t)(127-15-e)<<23)|(man<<13);}}
    else if(ex==31)f=sgn|0x7f800000u|(man<<13);
    else f=sgn|((ex+112u)<<23)|(man<<13);
    float r;memcpy(&r,&f,4);return r;}
__global__ void exact_stage1_dot_kernel(const uint16_t* __restrict target,
                                        const uint16_t* __restrict query,
                                        float* __restrict out,
                                        int tile_n, int batch_q, int ldc, int D0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int t = idx - qi * tile_n;
    const uint16_t* qp = query + (size_t)qi * D0;
    const uint16_t* tp = target + (size_t)t * D0;
    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;
    for (int k = 0; k < D0; k += 8) {
        a0 = __fmaf_rn(h16_as_float(qp[k+0]), h16_as_float(tp[k+0]), a0);
        a1 = __fmaf_rn(h16_as_float(qp[k+1]), h16_as_float(tp[k+1]), a1);
        a2 = __fmaf_rn(h16_as_float(qp[k+2]), h16_as_float(tp[k+2]), a2);
        a3 = __fmaf_rn(h16_as_float(qp[k+3]), h16_as_float(tp[k+3]), a3);
        a4 = __fmaf_rn(h16_as_float(qp[k+4]), h16_as_float(tp[k+4]), a4);
        a5 = __fmaf_rn(h16_as_float(qp[k+5]), h16_as_float(tp[k+5]), a5);
        a6 = __fmaf_rn(h16_as_float(qp[k+6]), h16_as_float(tp[k+6]), a6);
        a7 = __fmaf_rn(h16_as_float(qp[k+7]), h16_as_float(tp[k+7]), a7);
    }
    float p0=__fadd_rn(a0,a4), p1=__fadd_rn(a1,a5), p2=__fadd_rn(a2,a6), p3=__fadd_rn(a3,a7);
    out[(size_t)qi * ldc + t] = __fadd_rn(__fadd_rn(p0,p1),__fadd_rn(p2,p3));
}
__device__ inline uint64_t stage1_key(float x, uint32_t tid) {
    uint32_t bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;
    uint32_t ascending = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((uint64_t)(~ascending) << 32) | (uint64_t)tid;
}
static inline float decode_stage1_key_score(uint64_t key) {
    uint32_t ascending = ~(uint32_t)(key >> 32);
    uint32_t bits = (ascending & 0x80000000u) ? (ascending & 0x7FFFFFFFu) : (~ascending);
    float x = 0.0f;
    std::memcpy(&x, &bits, sizeof(float));
    return x;
}
__global__ void make_stage1_keys_kernel(const float* __restrict scores,
                                        const uint32_t* __restrict target_len,
                                        const int* __restrict self_ids,
                                        uint64_t* __restrict keys,
                                        uint32_t* __restrict vals,
                                        int tile_n, int batch_q, int ldc, uint32_t target0,
                                        const float* __restrict bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int local_t = idx - qi * tile_n;
    uint32_t tid = target0 + (uint32_t)local_t;
    float s = scores[(size_t)qi * ldc + local_t];
    if (bias) s -= bias[tid];   // hubness correction (CSLS): s(q,t) - a * r_t
    bool valid = target_len[tid] > 0 && (int)tid != self_ids[qi] && isfinite(s);
    keys[idx] = valid ? stage1_key(s, tid) : UINT64_MAX;
    vals[idx] = tid;
}
__global__ void merge_topk_kernel(const uint64_t* __restrict cur_keys,
                                  const uint32_t* __restrict cur_vals,
                                  const uint64_t* __restrict tile_keys,
                                  const uint32_t* __restrict tile_vals,
                                  uint64_t* __restrict out_keys,
                                  uint32_t* __restrict out_vals,
                                  int* __restrict counts,
                                  int batch_q, int tile_n, int K) {
    int qi = blockIdx.x;
    if (qi >= batch_q) return;
    const uint64_t* ak = cur_keys + (size_t)qi * K;
    const uint32_t* av = cur_vals + (size_t)qi * K;
    const uint64_t* bk = tile_keys + (size_t)qi * tile_n;
    const uint32_t* bv = tile_vals + (size_t)qi * tile_n;
    uint64_t* ok = out_keys + (size_t)qi * K;
    uint32_t* ov = out_vals + (size_t)qi * K;
    __shared__ int sh_na, sh_nb, sh_nout;
    if (threadIdx.x == 0) {
        int lo = 0, hi = tile_n;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (bk[mid] == UINT64_MAX) hi = mid;
            else lo = mid + 1;
        }
        int na = counts[qi];
        na = na < 0 ? 0 : (na > K ? K : na);
        sh_na = na;
        sh_nb = lo;
        sh_nout = min(K, na + lo);
        counts[qi] = sh_nout;
    }
    __syncthreads();
    const int na = sh_na, nb = sh_nb, nout = sh_nout;
    for (int pos = threadIdx.x; pos < nout; pos += blockDim.x) {
        int lo = max(0, pos - nb), hi = min(pos, na);
        int ia = lo;
        while (lo <= hi) {
            ia = (lo + hi) >> 1;
            int ib = pos - ia;
            bool need_more_a = (ia < na && ib > 0 && ak[ia] < bk[ib - 1]);
            bool need_less_a = (ib < nb && ia > 0 && bk[ib] < ak[ia - 1]);
            if (need_more_a) lo = ia + 1;
            else if (need_less_a) hi = ia - 1;
            else break;
        }
        int ib = pos - ia;
        uint64_t ka = (ia < na) ? ak[ia] : UINT64_MAX;
        uint64_t kb = (ib < nb) ? bk[ib] : UINT64_MAX;
        if (ka <= kb) { ok[pos] = ka; ov[pos] = av[ia]; }
        else          { ok[pos] = kb; ov[pos] = bv[ib]; }
    }
}

__device__ inline int satadd16i(int a, int b) {
    int x = a + b;
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : x);
}
__device__ inline int satsub16i(int a, int b) {
    int x = a - b;
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : x);
}
__device__ inline int rn16i(float x) {
    int v = __float2int_rn(x);
    return v > 32767 ? 32767 : (v < -32768 ? -32768 : v);
}
__device__ inline int warp_max_i(int x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { int y = __shfl_xor_sync(0xffffffffu,x,o); x = x > y ? x : y; }
    return x;
}
__device__ inline float warp_max_f(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { float y = __shfl_xor_sync(0xffffffffu,x,o); x = x > y ? x : y; }
    return x;
}
__device__ inline void load_target_tick(const PackedResidue* __restrict tpack,
                                        size_t target_local_res0, int lt, int d, bool reverse_target,
                                        uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                                        float sh_trs[WARPS_PER_CTA][32],
                                        uint32_t sh_taa[WARPS_PER_CTA][32], int wid) {
    int lane = threadIdx.x;
    if (d < lt && lane < 16) {
        int xsrc = reverse_target ? (lt - 1 - d) : d;
        const uint32_t* src = (const uint32_t*)((const char*)tpack + (target_local_res0 + (size_t)xsrc) * 64u);
        uint32_t v = src[lane];
        int slot = d & 31;
        if (lane < 14) sh_tw[wid][lane][slot] = v;
        else if (lane == 14) sh_trs[wid][slot] = __uint_as_float(v);
        else sh_taa[wid][slot] = v & 0xffu;
    }
}

__device__ inline void load_target_tick_f32(const PackedResidue* __restrict tpack,
                                             size_t target_local_res0, int lt, int d,
                                             float sh_tf[WARPS_PER_CTA][55][32],
                                             uint32_t sh_taa[WARPS_PER_CTA][32], int wid) {
    int lane = threadIdx.x;
    if (d < lt) {
        const uint32_t* src = (const uint32_t*)((const char*)tpack + (target_local_res0 + (size_t)d) * 64u);
        float trs = __uint_as_float(src[14]);
        int slot = d & 31;
        for (int k = lane; k < 55; k += 32) {
            uint32_t w = src[k >> 2];
            uint32_t xb = (w >> ((k & 3) * 8)) & 0xffu;
            int sb = xb >= 128u ? (int)xb - 256 : (int)xb;
            sh_tf[wid][k][slot] = __fmul_rn((float)sb, trs);
        }
        if (lane == 0) sh_taa[wid][slot] = src[15] & 0xffu;
    }
}

__device__ int sw_i16_pass(const PackedResidue* __restrict qpack,
                           const QProf* __restrict qprof,
                           const PackedResidue* __restrict tpack,
                           size_t qres0, size_t target_local_res0,
                           int lq, int lt, bool reverse_target, bool add_delta,
                           int go, int ge, float sw_scale, float cos_shift,
                           const float aa_shared[21*21],
                           uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                           float sh_trs[WARPS_PER_CTA][32],
                           uint32_t sh_taa[WARPS_PER_CTA][32], int wid,
                           int16_t* frontH0, int16_t* frontH1,
                           int16_t* frontF0, int16_t* frontF1) {
    const int lane = threadIdx.x;
    const uint32_t mask = 0xffffffffu;
    int best = (int)SW_ZERO;
    int16_t* topH = frontH0; int16_t* botH = frontH1;
    int16_t* topF = frontF0; int16_t* botF = frontF1;
    for (int x = lane; x <= lt; x += 32) {
        frontH0[x]=SW_ZERO; frontH1[x]=SW_ZERO; frontF0[x]=SW_NEGINF; frontF1[x]=SW_NEGINF;
    }
    __syncwarp(mask);
    const int nstrip = (lq + 31) >> 5;
    for (int strip = 0; strip < nstrip; strip++) {
        int row = (strip << 5) + lane;
        bool validrow = row < lq;
        int h = min(32, lq - (strip << 5));
        uint32_t qw[14];
        float qscl=0.0f, bf=0.0f;
        int delta=0, qa=19;
        #pragma unroll
        for (int k=0;k<14;k++) qw[k]=0;
        if (validrow) {
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            #pragma unroll
            for (int k=0;k<14;k++) qw[k]=qsrc[k];
            QProf qp=qprof[qres0+(size_t)row];
            qscl=qp.qscl; bf=qp.bf; delta=(int)qp.delta; qa=(int)qp.aa;
        }
        int westH=(int)SW_ZERO, westE=(int)SW_NEGINF, curH=(int)SW_ZERO, curF=(int)SW_NEGINF, prevNH=(int)SW_ZERO;
        int ticks = lt + h - 1;
        for (int d=0; d<ticks; d++) {
            load_target_tick(tpack,target_local_res0,lt,d,reverse_target,sh_tw,sh_trs,sh_taa,wid);
            __syncwarp(mask);
            int shH=__shfl_up_sync(mask,curH,1);
            int shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;
            bool valid=validrow && x>=0 && x<lt;
            int nH=shH,nF=shF;
            if (lane==0 && valid) { nH=(int)topH[x+1]; nF=(int)topF[x+1]; }
            if (valid) {
                int xm=x&31;
                uint32_t tw[14];
                #pragma unroll
                for (int k=0;k<14;k++) tw[k]=sh_tw[wid][k][xm];
                float trs=sh_trs[wid][xm];
                int ta=(int)sh_taa[wid][xm]; ta=ta<20?ta:19;
                int dot=0;
                #pragma unroll
                for (int k=0;k<14;k++) dot=__dp4a((int)qw[k],(int)tw[k],dot);
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float off=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),bf));
                float uf_f=__fmaf_rn((float)dot,__fmul_rn(trs,qscl),off);
                int uf=rn16i(uf_f);
                int u=add_delta?satadd16i(uf,delta):uf;
                int E=max(satsub16i(westH,go),satsub16i(westE,ge));
                int F=max(satsub16i(nH,go),satsub16i(nF,ge));
                int hh=(int)SW_ZERO;
                int hd=satadd16i(prevNH,u);
                if(hd>hh)hh=hd; if(E>hh)hh=E; if(F>hh)hh=F;
                westH=hh; westE=E; curH=hh; curF=F; best=max(best,hh);
                if(lane==h-1){botH[x+1]=(int16_t)hh;botF[x+1]=(int16_t)F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        int16_t* tH=topH;topH=botH;botH=tH; int16_t* tF=topF;topF=botF;botF=tF;
    }
    return warp_max_i(best);
}

__global__ void sw_i16_kernel(const GpuJob* __restrict jobs,int njobs,
                              const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                              const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                              int16_t* __restrict frontier,int frontier_stride,
                              const float* __restrict aa_pair,int do_rev,int go,int ge,
                              float sw_scale,float cos_shift,SWResult* __restrict results) {
    __shared__ uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE];
    __shared__ float sh_trs[WARPS_PER_CTA][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    int16_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        size_t target_local0=(size_t)(job.t_res_off-packed_res_base);
        int16_t* h0=fbase;int16_t* h1=h0+frontier_stride;int16_t* f0=h1+frontier_stride;int16_t* f1=f0+frontier_stride;
        int bestf=sw_i16_pass(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                              false,false,go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,h0,h1,f0,f1);
        int bestr=(int)SW_ZERO;
        if(do_rev)bestr=sw_i16_pass(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                    true,true,go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,h0,h1,f0,f1);
        if(lane==0){
            SWResult r{}; r.fwd_i16=bestf;r.rev_i16=bestr;
            r.flags=(bestf>=(int)SW_SAT_LIM||bestr>=(int)SW_SAT_LIM)?1u:0u;
            results[ji]=r;
        }
    }
}


// ---- V2 fused tensor-core unary production + packed s16x2 dynamic programming ----
static constexpr int V2_ROWS = 32;
static constexpr int V2_RING_COLS = 64;
static constexpr int V2_RING_MASK = 63;
static constexpr uint32_t V2_REPLAY_FLAG = 1u;
static constexpr uint32_t V2_SUSPECT_FLAG = 2u;

struct V2WarpSmem {
    uint32_t ring[V2_ROWS][V2_RING_COLS];
    float qscale[V2_ROWS];
    float qoff[V2_ROWS][21];
    int16_t qdelta[V2_ROWS];
    float trs[2][8];
    int32_t taa[2][8];
};

__host__ __device__ inline int v2_lo16(uint32_t x) {
    uint32_t v=x&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline int v2_hi16(uint32_t x) {
    uint32_t v=(x>>16)&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline uint32_t v2_pack16(int lo,int hi) {
    return ((uint32_t)(uint16_t)lo)|(((uint32_t)(uint16_t)hi)<<16);
}
__host__ __device__ inline int v2_wrap16(int x) {
    uint32_t v=(uint32_t)x&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline uint32_t v2_addmax16x2_scalar(uint32_t a,uint32_t b,uint32_t c) {
    int lo=v2_wrap16(v2_lo16(a)+v2_lo16(b));
    int hi=v2_wrap16(v2_hi16(a)+v2_hi16(b));
    lo=lo>v2_lo16(c)?lo:v2_lo16(c);
    hi=hi>v2_hi16(c)?hi:v2_hi16(c);
    return v2_pack16(lo,hi);
}
__host__ __device__ inline uint32_t v2_max3_16x2_scalar(uint32_t a,uint32_t b,uint32_t c) {
    int alo=v2_lo16(a),ahi=v2_hi16(a);
    int lo=alo>v2_lo16(b)?alo:v2_lo16(b); lo=lo>v2_lo16(c)?lo:v2_lo16(c);
    int hi=ahi>v2_hi16(b)?ahi:v2_hi16(b); hi=hi>v2_hi16(c)?hi:v2_hi16(c);
    return v2_pack16(lo,hi);
}
__device__ inline uint32_t v2_addmax16x2(uint32_t a,uint32_t b,uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __viaddmax_s16x2(a,b,c);
#else
    return v2_addmax16x2_scalar(a,b,c);
#endif
}
__device__ inline uint32_t v2_max2_16x2(uint32_t a,uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vmaxs2(a,b);
#else
    return v2_max3_16x2_scalar(a,b,b);
#endif
}
__device__ inline uint32_t v2_max3_16x2(uint32_t a,uint32_t b,uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimax3_s16x2(a,b,c);
#else
    return v2_max3_16x2_scalar(a,b,c);
#endif
}
__host__ __device__ inline uint32_t v2_classify_flags(int peak,bool wrapped,int suspect_threshold) {
    if(wrapped||peak>=(int)SW_SAT_LIM)return V2_REPLAY_FLAG;
    if(peak>=suspect_threshold)return V2_SUSPECT_FLAG;
    return 0u;
}

__device__ inline uint32_t v2_feat_word(const PackedResidue* r,int bytepos) {
    if(!r||bytepos>=56)return 0u;
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(r)+bytepos);
}
__device__ inline int v2_feat_byte(const PackedResidue* r,int k) {
    if(!r||k>=56)return 0;
    return (int)r->feat[k];
}
__device__ inline void v2_mma_step(int& d0,int& d1,int& d2,int& d3,
                                   uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
                                   uint32_t b0,uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n\t"
        : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
    (void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;
#endif
}

// Compute the four accumulator-mapped dots for one 16x8 row block.  The second
// K-half deliberately zeroes byte positions 56..63: those bytes are rscale/aa
// metadata in PackedResidue, not features.
__device__ inline void v2_compute_dots_stream(const PackedResidue* __restrict qpack,
                                               const PackedResidue* __restrict tpack,
                                               size_t qres0,int strip_base,int rows_in_strip,
                                               size_t target_base,int target_len,int reverse_stream,
                                               int row_block,int x0,int dot[4]) {
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    dot[0]=dot[1]=dot[2]=dot[3]=0;
    const int row_a=row_block*16+group;
    const int row_b=row_a+8;
    const bool vrow_a=row_a<rows_in_strip;
    const bool vrow_b=row_b<rows_in_strip;
    const PackedResidue* qa=vrow_a?(qpack+qres0+(size_t)(strip_base+row_a)):nullptr;
    const PackedResidue* qb=vrow_b?(qpack+qres0+(size_t)(strip_base+row_b)):nullptr;
    const int x=x0+group;
    const bool vt=x>=0&&x<target_len;
    const int tx=reverse_stream?(target_len-1-x):x;
    const PackedResidue* tr=vt?(tpack+target_base+(size_t)tx):nullptr;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    #pragma unroll
    for(int kh=0;kh<2;kh++) {
        const int p0=kh*32+cfirst;
        const int p1=kh*32+csecond;
        uint32_t a0=v2_feat_word(qa,p0);
        uint32_t a1=v2_feat_word(qb,p0);
        uint32_t a2=v2_feat_word(qa,p1);
        uint32_t a3=v2_feat_word(qb,p1);
        uint32_t b0=v2_feat_word(tr,p0);
        uint32_t b1=v2_feat_word(tr,p1);
        v2_mma_step(dot[0],dot[1],dot[2],dot[3],a0,a1,a2,a3,b0,b1);
    }
#else
    #pragma unroll
    for(int z=0;z<4;z++) {
        const int rowlocal=row_block*16+group+(z>=2?8:0);
        const int col=tig*2+(z&1);
        const int x=x0+col;
        int acc=0;
        if(rowlocal<rows_in_strip&&x>=0&&x<target_len) {
            const int tx=reverse_stream?(target_len-1-x):x;
            const PackedResidue* qp=qpack+qres0+(size_t)(strip_base+rowlocal);
            const PackedResidue* tp=tpack+target_base+(size_t)tx;
            #pragma unroll
            for(int w=0;w<14;w++)acc=__dp4a((int)v2_feat_word(qp,w*4),(int)v2_feat_word(tp,w*4),acc);
        }
        dot[z]=acc;
    }
#endif
}

__device__ inline int v2_convert_unary(int dot,int rowlocal,int stream_col,V2WarpSmem& sm,int stream) {
    int ta=sm.taa[stream][stream_col];ta=ta<20?ta:19;
    float scale=__fmul_rn(sm.trs[stream][stream_col],sm.qscale[rowlocal]);
    float uf_f=__fmaf_rn((float)dot,scale,sm.qoff[rowlocal][ta]);
    return rn16i(uf_f);
}

__device__ inline void v2_load_q_strip_frags(const PackedResidue* __restrict qpack,
                                             size_t qres0,int strip_base,int rows_in_strip,
                                             uint32_t qa_frag[2][2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    #pragma unroll
    for(int rb=0;rb<2;rb++) {
        const int row_a=rb*16+group;
        const int row_b=row_a+8;
        const PackedResidue* qa=(row_a<rows_in_strip)?(qpack+qres0+(size_t)(strip_base+row_a)):nullptr;
        const PackedResidue* qb=(row_b<rows_in_strip)?(qpack+qres0+(size_t)(strip_base+row_b)):nullptr;
        #pragma unroll
        for(int kh=0;kh<2;kh++) {
            const int p0=kh*32+cfirst;
            const int p1=kh*32+csecond;
            qa_frag[rb][kh][0]=v2_feat_word(qa,p0);
            qa_frag[rb][kh][1]=v2_feat_word(qb,p0);
            qa_frag[rb][kh][2]=v2_feat_word(qa,p1);
            qa_frag[rb][kh][3]=v2_feat_word(qb,p1);
        }
    }
#else
    (void)qpack;(void)qres0;(void)strip_base;(void)rows_in_strip;(void)qa_frag;
#endif
}

__device__ inline void v2_produce_tile(const PackedResidue* __restrict qpack,
                                        const PackedResidue* __restrict tpack,
                                        size_t qres0,int strip_base,int rows_in_strip,
                                        size_t base_a,int len_a,size_t base_b,int len_b,
                                        bool rev_mode,int x0,const uint32_t qa_frag[2][2][4],V2WarpSmem& sm) {
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
    if(lane<8) {
        const int x=x0+lane;
        for(int stream=0;stream<2;stream++) {
            const int len=stream==0?len_a:len_b;
            const size_t base=stream==0?base_a:base_b;
            const bool valid=x>=0&&x<len;
            const int tx=(rev_mode&&stream==1)?(len-1-x):x;
            const PackedResidue* rp=valid?(tpack+base+(size_t)tx):nullptr;
            sm.trs[stream][lane]=rp?rp->rscale:0.0f;
            int aa=rp?(int)rp->aa:19;sm.taa[stream][lane]=aa<20?aa:19;
        }
    }
    __syncwarp(0xffffffffu);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int xg=x0+group;
    const PackedResidue* tra=(xg>=0&&xg<len_a)?(tpack+base_a+(size_t)xg):nullptr;
    const int txb=rev_mode?(len_b-1-xg):xg;
    const PackedResidue* trb=(xg>=0&&xg<len_b)?(tpack+base_b+(size_t)txb):nullptr;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    uint32_t ba00=v2_feat_word(tra,cfirst),     ba01=v2_feat_word(tra,csecond);
    uint32_t ba10=v2_feat_word(tra,32+cfirst),  ba11=v2_feat_word(tra,32+csecond);
    uint32_t bb00=v2_feat_word(trb,cfirst),     bb01=v2_feat_word(trb,csecond);
    uint32_t bb10=v2_feat_word(trb,32+cfirst),  bb11=v2_feat_word(trb,32+csecond);
#endif
    #pragma unroll
    for(int rb=0;rb<2;rb++) {
        int da[4],db[4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        da[0]=da[1]=da[2]=da[3]=0;
        v2_mma_step(da[0],da[1],da[2],da[3],qa_frag[rb][0][0],qa_frag[rb][0][1],qa_frag[rb][0][2],qa_frag[rb][0][3],ba00,ba01);
        v2_mma_step(da[0],da[1],da[2],da[3],qa_frag[rb][1][0],qa_frag[rb][1][1],qa_frag[rb][1][2],qa_frag[rb][1][3],ba10,ba11);
        db[0]=db[1]=db[2]=db[3]=0;
        v2_mma_step(db[0],db[1],db[2],db[3],qa_frag[rb][0][0],qa_frag[rb][0][1],qa_frag[rb][0][2],qa_frag[rb][0][3],bb00,bb01);
        v2_mma_step(db[0],db[1],db[2],db[3],qa_frag[rb][1][0],qa_frag[rb][1][1],qa_frag[rb][1][2],qa_frag[rb][1][3],bb10,bb11);
#else
        (void)qa_frag;
        v2_compute_dots_stream(qpack,tpack,qres0,strip_base,rows_in_strip,base_a,len_a,0,rb,x0,da);
        v2_compute_dots_stream(qpack,tpack,qres0,strip_base,rows_in_strip,base_b,len_b,rev_mode?1:0,rb,x0,db);
#endif
        #pragma unroll
        for(int z=0;z<4;z++) {
            const int rowlocal=rb*16+group+(z>=2?8:0);
            const int col=tig*2+(z&1);
            const int x=x0+col;
            int va=-1024,vb=-1024;
            if(rowlocal<rows_in_strip) {
                if(x>=0&&x<len_a)va=v2_convert_unary(da[z],rowlocal,col,sm,0);
                if(x>=0&&x<len_b) {
                    vb=v2_convert_unary(db[z],rowlocal,col,sm,1);
                    if(rev_mode)vb=satadd16i(vb,(int)sm.qdelta[rowlocal]);
                }
            }
            if(rowlocal<V2_ROWS)sm.ring[rowlocal][x&V2_RING_MASK]=v2_pack16(va,vb);
        }
    }
    __syncwarp(0xffffffffu);
}

__global__ void sw_i16x2_mma_kernel(const GpuJob* __restrict jobs,int njobs,int nwork,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                                    uint32_t* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,int do_rev,int go,int ge,
                                    float sw_scale,float cos_shift,int suspect_threshold,
                                    int* __restrict work_counter,SWResult* __restrict results) {
    __shared__ V2WarpSmem smem[WARPS_PER_CTA];
    const int lane=threadIdx.x,wid=threadIdx.y;
    const uint32_t mask=0xffffffffu;
    V2WarpSmem& sm=smem[wid];
    const int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    uint32_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    const uint32_t floorp=v2_pack16((int)SW_ZERO,(int)SW_ZERO);
    const uint32_t neginfp=v2_pack16((int)SW_NEGINF,(int)SW_NEGINF);
    const uint32_t minp=v2_pack16(-32768,-32768);
    const uint32_t ngo=v2_pack16(-go,-go);
    const uint32_t nge=v2_pack16(-ge,-ge);
    const uint32_t ge_floor=v2_pack16(-32768+ge,-32768+ge);
    const uint32_t go_floor=v2_pack16(-32768+go,-32768+go);
    for(;;) {
        int wi=0;
        if(lane==0)wi=atomicAdd(work_counter,1);
        wi=__shfl_sync(mask,wi,0);
        if(wi>=nwork)break;
        GpuJob ja,jb;
        size_t base_a,base_b;
        int len_a,len_b;
        bool has_b=true;
        int out_a,out_b;
        if(do_rev) {
            ja=jobs[wi];jb=ja;out_a=wi;out_b=wi;
            base_a=base_b=(size_t)(ja.t_res_off-packed_res_base);
            len_a=len_b=(int)ja.tL;
        }else{
            out_a=wi*2;out_b=out_a+1;
            ja=jobs[out_a];
            has_b=out_b<njobs;
            if(has_b&&(jobs[out_b].pad1!=0u||jobs[out_b].qslot!=ja.qslot))has_b=false;
            jb=has_b?jobs[out_b]:ja;
            base_a=(size_t)(ja.t_res_off-packed_res_base);
            base_b=has_b?(size_t)(jb.t_res_off-packed_res_base):base_a;
            len_a=(int)ja.tL;len_b=has_b?(int)jb.tL:0;
        }
        const int lq=(int)ja.qL;
        const int maxlt=len_a>len_b?len_a:len_b;
        const int minlt=len_a<len_b?len_a:len_b;
        uint32_t* h0=fbase;uint32_t* h1=h0+frontier_stride;uint32_t* f0=h1+frontier_stride;uint32_t* f1=f0+frontier_stride;
        for(int x=lane;x<=maxlt;x+=32){h0[x]=floorp;h1[x]=floorp;f0[x]=neginfp;f1[x]=neginfp;}
        __syncwarp(mask);
        uint32_t* topH=h0;uint32_t* botH=h1;uint32_t* topF=f0;uint32_t* botF=f1;
        uint32_t peak_vec=floorp;
        const int nstrip=(lq+31)>>5;
        bool exit_early=false;
        for(int strip=0;strip<nstrip&&!exit_early;strip++) {
            const int strip_base=strip<<5;
            const int rows_in_strip=min(32,lq-strip_base);
            if(lane<rows_in_strip) {
                const int row=strip_base+lane;
                QProf qp=qprof[(size_t)ja.q_res_off+(size_t)row];
                int qa=(int)qp.aa;qa=qa<20?qa:19;
                sm.qscale[lane]=qp.qscl;
                sm.qdelta[lane]=qp.delta;
                #pragma unroll
                for(int ta=0;ta<21;ta++) {
                    float aa=aa_pair[(size_t)qa*21u+(size_t)ta];
                    sm.qoff[lane][ta]=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),qp.bf));
                }
            }else if(lane<V2_ROWS) {
                sm.qscale[lane]=0.0f;sm.qdelta[lane]=0;
                #pragma unroll
                for(int ta=0;ta<21;ta++)sm.qoff[lane][ta]=0.0f;
            }
            uint32_t qa_frag[2][2][4];
            v2_load_q_strip_frags(qpack,(size_t)ja.q_res_off,strip_base,rows_in_strip,qa_frag);
            __syncwarp(mask);
            uint32_t westH=floorp,westE=neginfp,curH=floorp,curF=neginfp,prevNH=floorp;
            const int ticks=maxlt+rows_in_strip-1;
            for(int d=0;d<ticks;d++) {
                if((d&7)==0&&d<maxlt) {
                    v2_produce_tile(qpack,tpack,(size_t)ja.q_res_off,strip_base,rows_in_strip,
                                    base_a,len_a,base_b,len_b,do_rev!=0,d,qa_frag,sm);
                }
                __syncwarp(mask);
                uint32_t shH=__shfl_up_sync(mask,curH,1);
                uint32_t shF=__shfl_up_sync(mask,curF,1);
                const int x=d-lane;
                const bool valid=lane<rows_in_strip&&x>=0&&x<maxlt;
                uint32_t nH=shH,nF=shF;
                if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
                if(valid) {
                    uint32_t u=sm.ring[lane][x&V2_RING_MASK];
                    // DPX s16x2 addition is modular; clamp affine-gap states to exact
                    // saturation thresholds before subtracting positive gap costs.
                    // Caller guarantees |u| <= U_MAX <= 4000, so prevNH + u >= -32000 > -32768
                    // (no underflow) and any positive wrap implies peak >= suspect_threshold.
                    uint32_t westE_c=v2_max2_16x2(westE,ge_floor);
                    uint32_t egap=v2_addmax16x2(westE_c,nge,minp);
                    uint32_t westH_c=v2_max2_16x2(westH,go_floor);
                    uint32_t E=v2_addmax16x2(westH_c,ngo,egap);
                    uint32_t nF_c=v2_max2_16x2(nF,ge_floor);
                    uint32_t fgap=v2_addmax16x2(nF_c,nge,minp);
                    uint32_t nH_c=v2_max2_16x2(nH,go_floor);
                    uint32_t F=v2_addmax16x2(nH_c,ngo,fgap);
                    uint32_t hd=v2_addmax16x2(prevNH,u,minp);
                    uint32_t hh=v2_max3_16x2(hd,E,F);
                    hh=v2_max2_16x2(hh,floorp);
                    if(x<minlt) {
                        peak_vec=v2_max2_16x2(peak_vec,hh);
                    }else{
                        uint32_t pmask=v2_pack16(x<len_a?v2_lo16(hh):(int)SW_ZERO,x<len_b?v2_hi16(hh):(int)SW_ZERO);
                        peak_vec=v2_max2_16x2(peak_vec,pmask);
                    }
                    westH=hh;westE=E;curH=hh;curF=F;
                    if(lane==rows_in_strip-1){botH[x+1]=hh;botF[x+1]=F;}
                }
                prevNH=nH;
                if((d&7)==7) {
                    const int pa=v2_lo16(peak_vec),pb=v2_hi16(peak_vec);
                    const bool cross_a=__any_sync(mask,pa>=(int)SW_SAT_LIM);
                    const bool cross_b=__any_sync(mask,pb>=(int)SW_SAT_LIM);
                    const bool done=do_rev?(cross_a||cross_b):(cross_a&&(cross_b||!has_b));
                    if(done){exit_early=true;break;}
                }
            }
            __syncwarp(mask);
            uint32_t* tH=topH;topH=botH;botH=tH;uint32_t* tF=topF;topF=botF;botF=tF;
        }
        int peak_a=warp_max_i(v2_lo16(peak_vec));
        int peak_b=warp_max_i(v2_hi16(peak_vec));
        const bool wrap_a=false,wrap_b=false;
        if(lane==0) {
            if(do_rev) {
                uint32_t fa=v2_classify_flags(peak_a,wrap_a,suspect_threshold);
                uint32_t fb=v2_classify_flags(peak_b,wrap_b,suspect_threshold);
                SWResult r{};
                r.fwd_i16=peak_a;r.rev_i16=peak_b;
                r.flags=(fa|fb)&V2_REPLAY_FLAG?V2_REPLAY_FLAG:((fa|fb)&V2_SUSPECT_FLAG?V2_SUSPECT_FLAG:0u);
                results[out_a]=r;
            }else{
                SWResult ra{};
                ra.fwd_i16=peak_a;ra.rev_i16=(int)SW_ZERO;
                ra.flags=v2_classify_flags(peak_a,wrap_a,suspect_threshold);
                results[out_a]=ra;
                if(has_b) {
                    SWResult rb{};
                    rb.fwd_i16=peak_b;rb.rev_i16=(int)SW_ZERO;
                    rb.flags=v2_classify_flags(peak_b,wrap_b,suspect_threshold);
                    results[out_b]=rb;
                }
            }
        }
    }
}


__device__ inline int sbyte_from_word(uint32_t w,int byte){
    uint32_t x=(w>>(byte*8))&0xffu;
    return x>=128u?(int)x-256:(int)x;
}
__device__ inline float fp32_unary55_hoisted(const float qf[55],const float* __restrict tf,int xm,
                                              float aa,float bias,
                                              float cos_scale,float cos_shift){
    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;
    #define SWF_ACC(K,ACC) do{ACC=__fmaf_rn(qf[(K)],tf[(K)*32+xm],ACC);}while(0)
    SWF_ACC(0,a0);SWF_ACC(1,a1);SWF_ACC(2,a2);SWF_ACC(3,a3);SWF_ACC(4,a4);SWF_ACC(5,a5);SWF_ACC(6,a6);SWF_ACC(7,a7);
    SWF_ACC(8,a0);SWF_ACC(9,a1);SWF_ACC(10,a2);SWF_ACC(11,a3);SWF_ACC(12,a4);SWF_ACC(13,a5);SWF_ACC(14,a6);SWF_ACC(15,a7);
    SWF_ACC(16,a0);SWF_ACC(17,a1);SWF_ACC(18,a2);SWF_ACC(19,a3);SWF_ACC(20,a4);SWF_ACC(21,a5);SWF_ACC(22,a6);SWF_ACC(23,a7);
    SWF_ACC(24,a0);SWF_ACC(25,a1);SWF_ACC(26,a2);SWF_ACC(27,a3);SWF_ACC(28,a4);SWF_ACC(29,a5);SWF_ACC(30,a6);SWF_ACC(31,a7);
    SWF_ACC(32,a0);SWF_ACC(33,a1);SWF_ACC(34,a2);SWF_ACC(35,a3);SWF_ACC(36,a4);SWF_ACC(37,a5);SWF_ACC(38,a6);SWF_ACC(39,a7);
    SWF_ACC(40,a0);SWF_ACC(41,a1);SWF_ACC(42,a2);SWF_ACC(43,a3);SWF_ACC(44,a4);SWF_ACC(45,a5);SWF_ACC(46,a6);SWF_ACC(47,a7);
    SWF_ACC(48,a0);SWF_ACC(49,a0);SWF_ACC(50,a0);SWF_ACC(51,a0);SWF_ACC(52,a0);SWF_ACC(53,a0);SWF_ACC(54,a0);
    #undef SWF_ACC
    float dot=__fadd_rn(a0,a1);dot=__fadd_rn(dot,a2);dot=__fadd_rn(dot,a3);dot=__fadd_rn(dot,a4);
    dot=__fadd_rn(dot,a5);dot=__fadd_rn(dot,a6);dot=__fadd_rn(dot,a7);
    float raw=__fmaf_rn(cos_scale,dot,cos_shift);
    return __fadd_rn(__fadd_rn(raw,aa),bias);
}

__device__ float sw_f32_pass(const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                             const PackedResidue* __restrict tpack,
                             size_t qres0,size_t target_local_res0,
                             int lq,int lt,bool reverse_rows,bool reverse_pass,
                             float gap_open,float gap_extend,float cos_scale,float cos_shift,
                             const float aa_shared[21*21],
                             float sh_tf[WARPS_PER_CTA][55][32],
                             uint32_t sh_taa[WARPS_PER_CTA][32],int wid,
                             float* frontH0,float* frontH1,float* frontF0,float* frontF1){
    const int lane=threadIdx.x;const uint32_t mask=0xffffffffu;const float NEGF=-1e30f;
    float best=0.0f;
    float* topH=frontH0;float* botH=frontH1;float* topF=frontF0;float* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){frontH0[x]=0.0f;frontH1[x]=0.0f;frontF0[x]=NEGF;frontF1[x]=NEGF;}
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;bool validrow=row<lq;int h=min(32,lq-(strip<<5));
        int qrow=reverse_rows?(lq-1-row):row;
        float qf[55];float qrs=0.0f,bias=0.0f;int qa=19;
        #pragma unroll
        for(int k=0;k<55;k++)qf[k]=0.0f;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)qrow)*64u);
            QProf qp=qprof[qres0+(size_t)qrow];qrs=qp.rscale;bias=reverse_pass?qp.br_aligned:qp.bf;qa=(int)qp.aa;
            #pragma unroll
            for(int k=0;k<55;k++){
                uint32_t xb=(qsrc[k>>2]>>((k&3)*8))&0xffu;
                int sb=xb>=128u?(int)xb-256:(int)xb;
                qf[k]=__fmul_rn((float)sb,qrs);
            }
        }
        float westH=0.0f,westE=NEGF,curH=0.0f,curF=NEGF,prevNH=0.0f;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick_f32(tpack,target_local_res0,lt,d,sh_tf,sh_taa,wid);
            __syncwarp(mask);
            float shH=__shfl_up_sync(mask,curH,1);
            float shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;bool valid=validrow&&x>=0&&x<lt;
            float nH=shH,nF=shF;
            if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
            if(valid){
                int xm=x&31;int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float u=fp32_unary55_hoisted(qf,&sh_tf[wid][0][0],xm,aa,bias,cos_scale,cos_shift);
                float E=max(__fsub_rn(westH,gap_open),__fsub_rn(westE,gap_extend));
                float F=max(__fsub_rn(nH,gap_open),__fsub_rn(nF,gap_extend));
                float hh=__fadd_rn(prevNH,u);
                if(0.0f>hh)hh=0.0f;if(E>hh)hh=E;if(F>hh)hh=F;
                westH=hh;westE=E;curH=hh;curF=F;best=max(best,hh);
                if(lane==h-1){botH[x+1]=hh;botF[x+1]=F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        float* tH=topH;topH=botH;botH=tH;float* tF=topF;topF=botF;botF=tF;
    }
    return warp_max_f(best);
}

__global__ void sw_f32_kernel(const GpuJob* __restrict jobs,int njobs,
                              const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                              const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                              float* __restrict frontier,int frontier_stride,
                              const float* __restrict aa_pair,int do_rev,int only_flagged,
                              float gap_open,float gap_extend,float cos_scale,float cos_shift,
                              const int* __restrict job_indices,int* __restrict work_counter,
                              SWResult* __restrict results){
    __shared__ float sh_tf[WARPS_PER_CTA][55][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    float* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    const uint32_t mask=0xffffffffu;
    for(;;){
        int work=0;
        if(work_counter){
            if(lane==0)work=atomicAdd(work_counter,1);
            work=__shfl_sync(mask,work,0);
        }else{
            break;
        }
        if(work>=njobs)break;
        int ji=job_indices?job_indices[work]:work;
        if(only_flagged&&(results[ji].flags&1u)==0)continue;
        GpuJob job=jobs[ji];
        size_t target_local0=(size_t)(job.t_res_off-packed_res_base);
        float* h0=fbase;float* h1=h0+frontier_stride;float* f0=h1+frontier_stride;float* f1=f0+frontier_stride;
        float bestf=sw_f32_pass(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                false,false,gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,h0,h1,f0,f1);
        float bestr=0.0f;
        if(do_rev)bestr=sw_f32_pass(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                    true,true,gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,h0,h1,f0,f1);
        if(lane==0){
            SWResult r=results[ji];r.fwd=bestf;r.rev=bestr;r.score=do_rev?__fsub_rn(bestf,bestr):bestf;results[ji]=r;
        }
    }
}

struct TraceInfo {
    int end_i;
    int end_j;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(TraceInfo) == 16, "TraceInfo unexpected size");

struct Rescore3DResult {
    float score;
    float lddt;
    float tm;
    uint32_t path_len;
};
static_assert(sizeof(Rescore3DResult) == 16, "Rescore3DResult unexpected size");

__device__ inline void trace_store4(uint32_t* __restrict trace_pair,int row,int x,int row_words,uint32_t v){
    uint32_t* w=trace_pair+(size_t)row*(size_t)row_words+(size_t)(x>>3);
    (*w)|=(v&15u)<<((x&7)*4);
}
__device__ inline uint32_t trace_load4(const uint32_t* __restrict trace_pair,int row,int x,int row_words){
    uint32_t w=trace_pair[(size_t)row*(size_t)row_words+(size_t)(x>>3)];
    return (w>>((x&7)*4))&15u;
}
__device__ inline bool endpoint_better(int hs,int row,int x,int bs,int brow,int bx){
    if(hs!=bs)return hs>bs;
    if(row!=brow)return row<brow;
    return x<bx;
}
__device__ inline void warp_reduce_endpoint(int& best,int& bestrow,int& bestx){
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        int os=__shfl_xor_sync(0xffffffffu,best,off);
        int orow=__shfl_xor_sync(0xffffffffu,bestrow,off);
        int ox=__shfl_xor_sync(0xffffffffu,bestx,off);
        if(endpoint_better(os,orow,ox,best,bestrow,bestx)){best=os;bestrow=orow;bestx=ox;}
    }
}

__device__ int sw_trace_i16_pass(const PackedResidue* __restrict qpack,
                                 const QProf* __restrict qprof,
                                 const PackedResidue* __restrict tpack,
                                 size_t qres0,size_t target_local_res0,
                                 int lq,int lt,int go,int ge,float sw_scale,float cos_shift,
                                 const float aa_shared[21*21],
                                 uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                                 float sh_trs[WARPS_PER_CTA][32],
                                 uint32_t sh_taa[WARPS_PER_CTA][32],int wid,
                                 int16_t* frontH0,int16_t* frontH1,
                                 int16_t* frontF0,int16_t* frontF1,
                                 uint32_t* __restrict trace_pair,int row_words,
                                 int& out_row,int& out_col){
    const int lane=threadIdx.x;
    const uint32_t mask=0xffffffffu;
    int best=(int)SW_ZERO,bestrow=0x7fffffff,bestx=0x7fffffff;
    int16_t* topH=frontH0;int16_t* botH=frontH1;
    int16_t* topF=frontF0;int16_t* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){
        frontH0[x]=SW_ZERO;frontH1[x]=SW_ZERO;frontF0[x]=SW_NEGINF;frontF1[x]=SW_NEGINF;
    }
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;
        bool validrow=row<lq;
        int h=min(32,lq-(strip<<5));
        uint32_t qw[14];
        float qscl=0.0f,bf=0.0f;
        int qa=19;
        #pragma unroll
        for(int k=0;k<14;k++)qw[k]=0;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            #pragma unroll
            for(int k=0;k<14;k++)qw[k]=qsrc[k];
            QProf qp=qprof[qres0+(size_t)row];
            qscl=qp.qscl;bf=qp.bf;qa=(int)qp.aa;
        }
        int westH=(int)SW_ZERO,westE=(int)SW_NEGINF,curH=(int)SW_ZERO,curF=(int)SW_NEGINF,prevNH=(int)SW_ZERO;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick(tpack,target_local_res0,lt,d,false,sh_tw,sh_trs,sh_taa,wid);
            __syncwarp(mask);
            int shH=__shfl_up_sync(mask,curH,1);
            int shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;
            bool valid=validrow&&x>=0&&x<lt;
            int nH=shH,nF=shF;
            if(lane==0&&valid){nH=(int)topH[x+1];nF=(int)topF[x+1];}
            if(valid){
                int xm=x&31;
                uint32_t tw[14];
                #pragma unroll
                for(int k=0;k<14;k++)tw[k]=sh_tw[wid][k][xm];
                float trs=sh_trs[wid][xm];
                int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                int dot=0;
                #pragma unroll
                for(int k=0;k<14;k++)dot=__dp4a((int)qw[k],(int)tw[k],dot);
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float off=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),bf));
                float uf_f=__fmaf_rn((float)dot,__fmul_rn(trs,qscl),off);
                int uf=rn16i(uf_f);
                int u=uf;
                int e_open=satsub16i(westH,go),e_ext=satsub16i(westE,ge);
                uint32_t ebit=(e_ext>e_open)?4u:0u;
                int E=e_ext>e_open?e_ext:e_open;
                int f_open=satsub16i(nH,go),f_ext=satsub16i(nF,ge);
                uint32_t fbit=(f_ext>f_open)?8u:0u;
                int F=f_ext>f_open?f_ext:f_open;
                int hh=(int)SW_ZERO;
                uint32_t hsrc=0u;
                int hd=satadd16i(prevNH,u);
                if(hd>hh){hh=hd;hsrc=1u;}
                if(E>hh){hh=E;hsrc=2u;}
                if(F>hh){hh=F;hsrc=3u;}
                trace_store4(trace_pair,row,x,row_words,hsrc|ebit|fbit);
                if(endpoint_better(hh,row,x,best,bestrow,bestx)){best=hh;bestrow=row;bestx=x;}
                westH=hh;westE=E;curH=hh;curF=F;
                if(lane==h-1){botH[x+1]=(int16_t)hh;botF[x+1]=(int16_t)F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        int16_t* tH=topH;topH=botH;botH=tH;int16_t* tF=topF;topF=botF;botF=tF;
    }
    warp_reduce_endpoint(best,bestrow,bestx);
    out_row=bestrow;out_col=bestx;
    return best;
}

__global__ void sw_trace_i16_kernel(const GpuJob* __restrict jobs,int njobs,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,
                                    int16_t* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,int go,int ge,
                                    float sw_scale,float cos_shift,
                                    uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                    TraceInfo* __restrict info){
    __shared__ uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE];
    __shared__ float sh_trs[WARPS_PER_CTA][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    int16_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        int row_words=((int)job.tL+7)>>3;
        int16_t* h0=fbase;int16_t* h1=h0+frontier_stride;int16_t* f0=h1+frontier_stride;int16_t* f1=f0+frontier_stride;
        int er=-1,ec=-1;
        int best=sw_trace_i16_pass(qpack,qprof,tpack,(size_t)job.q_res_off,(size_t)job.t_res_off,(int)job.qL,(int)job.tL,
                                   go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,h0,h1,f0,f1,
                                   trace+trace_words[ji],row_words,er,ec);
        if(lane==0){
            TraceInfo z;
            z.end_i=(best>(int)SW_ZERO)?er:-1;
            z.end_j=(best>(int)SW_ZERO)?ec:-1;
            z.flags=(best>=(int)SW_SAT_LIM)?1u:0u;
            z.pad=0u;
            info[ji]=z;
        }
    }
}

__device__ float sw_trace_f32_pass(const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                   const PackedResidue* __restrict tpack,
                                   size_t qres0,size_t target_local_res0,
                                   int lq,int lt,
                                   float gap_open,float gap_extend,float cos_scale,float cos_shift,
                                   const float aa_shared[21*21],
                                   float sh_tf[WARPS_PER_CTA][55][32],
                                   uint32_t sh_taa[WARPS_PER_CTA][32],int wid,
                                   float* frontH0,float* frontH1,float* frontF0,float* frontF1,
                                   uint32_t* __restrict trace_pair,int row_words,
                                   int& out_row,int& out_col){
    const int lane=threadIdx.x;const uint32_t mask=0xffffffffu;const float NEGF=-1e30f;
    const uint32_t ntrace_words=(uint32_t)lq*(uint32_t)row_words;
    for(uint32_t z=(uint32_t)lane;z<ntrace_words;z+=32u)trace_pair[z]=0u;
    __syncwarp(mask);
    float best=0.0f;int bestrow=0x7fffffff,bestx=0x7fffffff;
    float* topH=frontH0;float* botH=frontH1;
    float* topF=frontF0;float* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){frontH0[x]=0.0f;frontH1[x]=0.0f;frontF0[x]=NEGF;frontF1[x]=NEGF;}
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;bool validrow=row<lq;int h=min(32,lq-(strip<<5));
        float qf[55];float qrs=0.0f,bias=0.0f;int qa=19;
        #pragma unroll
        for(int k=0;k<55;k++)qf[k]=0.0f;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            QProf qp=qprof[qres0+(size_t)row];qrs=qp.rscale;bias=qp.bf;qa=(int)qp.aa;
            #pragma unroll
            for(int k=0;k<55;k++){
                uint32_t xb=(qsrc[k>>2]>>((k&3)*8))&0xffu;
                int sb=xb>=128u?(int)xb-256:(int)xb;
                qf[k]=__fmul_rn((float)sb,qrs);
            }
        }
        float westH=0.0f,westE=NEGF,curH=0.0f,curF=NEGF,prevNH=0.0f;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick_f32(tpack,target_local_res0,lt,d,sh_tf,sh_taa,wid);
            __syncwarp(mask);
            float shH=__shfl_up_sync(mask,curH,1);
            float shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;bool valid=validrow&&x>=0&&x<lt;
            float nH=shH,nF=shF;
            if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
            if(valid){
                int xm=x&31;int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float u=fp32_unary55_hoisted(qf,&sh_tf[wid][0][0],xm,aa,bias,cos_scale,cos_shift);
                float e_open=__fsub_rn(westH,gap_open),e_ext=__fsub_rn(westE,gap_extend);
                uint32_t ebit=(e_ext>e_open)?4u:0u;
                float E=e_ext>e_open?e_ext:e_open;
                float f_open=__fsub_rn(nH,gap_open),f_ext=__fsub_rn(nF,gap_extend);
                uint32_t fbit=(f_ext>f_open)?8u:0u;
                float F=f_ext>f_open?f_ext:f_open;
                float hh=0.0f;uint32_t hsrc=0u;
                float hd=__fadd_rn(prevNH,u);
                if(hd>hh){hh=hd;hsrc=1u;}
                if(E>hh){hh=E;hsrc=2u;}
                if(F>hh){hh=F;hsrc=3u;}
                trace_store4(trace_pair,row,x,row_words,hsrc|ebit|fbit);
                if(hh>best||(hh==best&&(row<bestrow||(row==bestrow&&x<bestx)))){best=hh;bestrow=row;bestx=x;}
                westH=hh;westE=E;curH=hh;curF=F;
                if(lane==h-1){botH[x+1]=hh;botF[x+1]=F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        float* tH=topH;topH=botH;botH=tH;float* tF=topF;topF=botF;botF=tF;
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        float os=__shfl_xor_sync(0xffffffffu,best,off);
        int orow=__shfl_xor_sync(0xffffffffu,bestrow,off);
        int ox=__shfl_xor_sync(0xffffffffu,bestx,off);
        if(os>best||(os==best&&(orow<bestrow||(orow==bestrow&&ox<bestx)))){best=os;bestrow=orow;bestx=ox;}
    }
    out_row=bestrow;out_col=bestx;
    return best;
}

__global__ void sw_trace_f32_kernel(const GpuJob* __restrict jobs,int njobs,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,
                                    float* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,
                                    float gap_open,float gap_extend,float cos_scale,float cos_shift,
                                    uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                    TraceInfo* __restrict info,int only_flagged){
    __shared__ float sh_tf[WARPS_PER_CTA][55][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    float* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        if(only_flagged&&(info[ji].flags&1u)==0u)continue;
        GpuJob job=jobs[ji];
        int row_words=((int)job.tL+7)>>3;
        float* h0=fbase;float* h1=h0+frontier_stride;float* f0=h1+frontier_stride;float* f1=f0+frontier_stride;
        int er=-1,ec=-1;
        float best=sw_trace_f32_pass(qpack,qprof,tpack,(size_t)job.q_res_off,(size_t)job.t_res_off,(int)job.qL,(int)job.tL,
                                     gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,h0,h1,f0,f1,
                                     trace+trace_words[ji],row_words,er,ec);
        if(lane==0){
            TraceInfo z;
            z.end_i=(best>0.0f)?er:-1;
            z.end_j=(best>0.0f)?ec:-1;
            z.flags=0u;
            z.pad=0u;
            info[ji]=z;
        }
    }
}

__global__ void traceback3d_kernel(const GpuJob* __restrict jobs,int njobs,
                                   const uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                   const TraceInfo* __restrict info,
                                   uint32_t* __restrict path,const uint64_t* __restrict path_offsets,
                                   uint32_t* __restrict path_len){
    int ji=blockIdx.x*blockDim.x+threadIdx.x;
    if(ji>=njobs)return;
    GpuJob job=jobs[ji];
    int i=info[ji].end_i,j=info[ji].end_j,state=0,count=0;
    int row_words=((int)job.tL+7)>>3;
    const uint32_t* tr=trace+trace_words[ji];
    int maxsteps=2*((int)job.qL+(int)job.tL)+8;
    for(int steps=0;i>=0&&j>=0&&steps<maxsteps;steps++){
        uint32_t t=trace_load4(tr,i,j,row_words);
        if(state==0){
            uint32_t hs=t&3u;
            if(hs==0u)break;
            if(hs==1u){count++;i--;j--;}
            else if(hs==2u)state=1;
            else state=2;
        }else if(state==1){
            uint32_t es=(t>>2)&1u;
            j--;
            if(es==0u)state=0;
        }else{
            uint32_t fs=(t>>3)&1u;
            i--;
            if(fs==0u)state=0;
        }
    }
    if(count<0)count=0;
    uint32_t maxlen=min(job.qL,job.tL);
    if((uint32_t)count>maxlen)count=(int)maxlen;
    path_len[ji]=(uint32_t)count;
    if(!count)return;
    i=info[ji].end_i;j=info[ji].end_j;state=0;
    int pos=count-1;
    uint32_t* dst=path+path_offsets[ji];
    for(int steps=0;i>=0&&j>=0&&pos>=0&&steps<maxsteps;steps++){
        uint32_t t=trace_load4(tr,i,j,row_words);
        if(state==0){
            uint32_t hs=t&3u;
            if(hs==0u)break;
            if(hs==1u){
                dst[pos--]=((uint32_t)i<<16)|(uint32_t)j;
                i--;j--;
            }else if(hs==2u)state=1;
            else state=2;
        }else if(state==1){
            uint32_t es=(t>>2)&1u;
            j--;
            if(es==0u)state=0;
        }else{
            uint32_t fs=(t>>3)&1u;
            i--;
            if(fs==0u)state=0;
        }
    }
}

__device__ inline float warp_sum_f32(float x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(0xffffffffu,x,off);
    return x;
}
__device__ inline int warp_sum_i32(int x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(0xffffffffu,x,off);
    return x;
}

__device__ float lddt3d_warp(const float* __restrict coords,const uint32_t* __restrict path,int maxL,int K,
                             const float* __restrict qnorm,uint64_t qoff,int lane){
    float sum=0.0f;
    int cnt=0;
    const float* txc=coords+(size_t)0*maxL;
    const float* tyc=coords+(size_t)1*maxL;
    const float* tzc=coords+(size_t)2*maxL;
    const float* qxc=coords+(size_t)3*maxL;
    const float* qyc=coords+(size_t)4*maxL;
    const float* qzc=coords+(size_t)5*maxL;
    for(int a=lane;a<K;a+=32){
        int qi=(int)(path[a]>>16);
        float xai=qxc[a],yai=qyc[a],zai=qzc[a];
        float xat=txc[a],yat=tyc[a],zat=tzc[a];
        int acc=0;
        for(int b=0;b<K;b++){
            if(b==a)continue;
            float dx=xai-qxc[b],dy=yai-qyc[b],dz=zai-qzc[b];
            float dq2=dx*dx+dy*dy+dz*dz;
            if(dq2>=225.0f)continue;
            float dq=sqrtf(dq2);
            if(dq>=15.0f)continue;
            float ex=xat-txc[b],ey=yat-tyc[b],ez=zat-tzc[b];
            float dt2=ex*ex+ey*ey+ez*ez;
            float dl=fabsf(dq-sqrtf(dt2));
            acc+=(dl<0.5f?1:0)+(dl<1.0f?1:0)+(dl<2.0f?1:0)+(dl<4.0f?1:0);
        }
        float v=0.25f*(float)acc*qnorm[qoff+(size_t)qi];
        if(v==v){sum+=v;cnt++;}
    }
    sum=warp_sum_f32(sum);
    cnt=warp_sum_i32(cnt);
    return cnt?sum/(float)cnt:0.0f;
}

// ---------------------------------------------------------------------------------------------
// TM-score of a fixed residue alignment, one warp per alignment (MIT License, see LICENSE).
//
// Independent CUDA implementation of the method in cpp/zerop_tm_mit.h, written from the published
// method descriptions only:
//   * B. K. P. Horn, J. Opt. Soc. Am. A 4:629-642 (1987): the optimal rotation is the unit quaternion
//     given by the dominant eigenvector of a symmetric 4x4 matrix built from the centred
//     cross-covariance. We find it with cyclic Jacobi rotations. A unit quaternion always maps to a
//     proper rotation (det R = +1), so mirror images are never fitted by a reflection.
//   * Y. Zhang & J. Skolnick, Proteins 57:702-710 (2004): TM-score and d0(L).
//   * Y. Zhang & J. Skolnick, Nucleic Acids Res. 33:2302-2309 (2005): fragment-seeded superposition
//     search with iterative distance-cutoff refinement, search-time d0 and the d8 score cutoff.
// The search schedule, constants, parameter formulas and normalisation length are the same as in
// zerop_tm_mit.h (see the notes there). GPU numerics: superposition moments are accumulated in float
// in two passes (centroids, then centred products); the 4x4 eigenproblem is solved in float and
// re-solved in double (same routine as the CPU header) whenever the float solve is not clearly
// converged or the two largest eigenvalues are close. Coordinates are recentred in double first.
//
// Scratch per warp (floats/ints of length maxL): xyz[6] (mobile = target x,y,z; fixed = query
// x,y,z), d2, selA, selB.
// ---------------------------------------------------------------------------------------------
namespace mtm {

constexpr unsigned kFull=0xffffffffu;

struct Pose { float R[9]; float t[3]; };
struct Params { float d0, d_sel, d8; };

__device__ inline void identity(Pose& P){
    #pragma unroll
    for(int i=0;i<9;i++)P.R[i]=(i%4==0)?1.0f:0.0f;
    P.t[0]=P.t[1]=P.t[2]=0.0f;
}

// Parameters are evaluated in double and rounded once to float (bit-identical to the CPU header).
__device__ inline float d8_cutoff(int L){ return (float)(1.5*pow((double)L,0.3)+3.5); }
__device__ inline Params params_search(int L){
    Params p;
    double core=(L<=19)?0.168:1.24*cbrt((double)L-15.0)-1.8;
    p.d0=(float)(core+0.8);
    p.d_sel=fminf(8.0f,fmaxf(4.5f,p.d0));
    p.d8=d8_cutoff(L);
    return p;
}
__device__ inline Params params_final(int L){
    Params p;
    float d=0.5f;
    if(L>21){
        d=(float)(1.24*cbrt((double)L-15.0)-1.8);
        if(d<0.5f)d=0.5f;
    }
    p.d0=d;p.d_sel=d;p.d8=d8_cutoff(L);
    return p;
}

// ---- Horn (1987) 4x4 symmetric eigenproblem by cyclic Jacobi rotations -----------------------
template<typename T,int p,int r>
__device__ inline void jacobi_rotate(T (&a)[4][4],T (&v)[4][4],T tol){
    const T apr=a[p][r];
    if(!(fabs(apr)>tol))return;
    // Angle phi with tan(2 phi) = 2 a_pr / (a_rr - a_pp), |phi| <= pi/4, from D = |a_rr - a_pp| and
    // rho = sqrt(D^2 + 4 a_pr^2): cos(phi) = (D + rho) / sqrt(2 rho (rho + D)),
    // sin(phi) = +-2 a_pr / sqrt(2 rho (rho + D)), tan(phi) = +-2 a_pr / (D + rho).
    const T diff=a[r][r]-a[p][p];
    const T D=fabs(diff);
    const T two_apr=(diff>=T(0))?T(2)*apr:T(-2)*apr;
    const T rho=sqrt(D*D+T(4)*apr*apr);
    const T inv=T(1)/sqrt(T(2)*rho*(rho+D));
    const T c=(D+rho)*inv;
    const T s=two_apr*inv;
    const T tn=two_apr/(D+rho);
    a[p][p]-=tn*apr;
    a[r][r]+=tn*apr;
    a[p][r]=a[r][p]=T(0);
    constexpr int o1=(p!=0&&r!=0)?0:(p!=1&&r!=1)?1:2;
    constexpr int o2=(p!=3&&r!=3)?3:(p!=2&&r!=2)?2:1;
    {
        const T gp=a[o1][p],gr=a[o1][r];
        a[o1][p]=a[p][o1]=c*gp-s*gr;
        a[o1][r]=a[r][o1]=s*gp+c*gr;
    }
    {
        const T gp=a[o2][p],gr=a[o2][r];
        a[o2][p]=a[p][o2]=c*gp-s*gr;
        a[o2][r]=a[r][o2]=s*gp+c*gr;
    }
    #pragma unroll
    for(int k=0;k<4;k++){
        const T gp=v[k][p],gr=v[k][r];
        v[k][p]=c*gp-s*gr;
        v[k][r]=s*gp+c*gr;
    }
}

template<typename T>
__device__ inline T off_diag(const T (&a)[4][4]){
    return fmax(fmax(fmax(fabs(a[0][1]),fabs(a[0][2])),fmax(fabs(a[0][3]),fabs(a[1][2]))),
                fmax(fabs(a[1][3]),fabs(a[2][3])));
}

template<typename T>
__device__ inline void jacobi_sweeps(T (&a)[4][4],T (&v)[4][4],T tol,int max_sweeps){
    for(int sweep=0;sweep<max_sweeps;sweep++){
        if(!(off_diag(a)>tol))break;
        jacobi_rotate<T,0,1>(a,v,tol);
        jacobi_rotate<T,2,3>(a,v,tol);
        jacobi_rotate<T,0,2>(a,v,tol);
        jacobi_rotate<T,1,3>(a,v,tol);
        jacobi_rotate<T,0,3>(a,v,tol);
        jacobi_rotate<T,1,2>(a,v,tol);
    }
}

// Double-precision solve (same stopping rule and tie-break as the CPU header): sweeps stop once every
// off-diagonal entry is below 1e-12 of the largest entry; on ties the lowest index wins, so N == 0
// gives the identity quaternion.
__device__ inline void dominant_eigvec_f64(const double (&N)[4][4],double q[4]){
    double a[4][4],v[4][4];
    double scale=0.0;
    #pragma unroll
    for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++){
            a[i][j]=N[i][j];
            v[i][j]=(i==j)?1.0:0.0;
            scale=fmax(scale,fabs(a[i][j]));
        }
    if(!(scale>0.0)||!isfinite(scale)){q[0]=1.0;q[1]=q[2]=q[3]=0.0;return;}
    jacobi_sweeps<double>(a,v,scale*1e-12,32);
    int best=0;
    for(int i=1;i<4;i++)if(a[i][i]>a[best][best])best=i;
    double n2=0.0;
    for(int i=0;i<4;i++){q[i]=v[i][best];n2+=q[i]*q[i];}
    if(!(n2>0.0)||!isfinite(n2)){q[0]=1.0;q[1]=q[2]=q[3]=0.0;return;}
    const double inv=1.0/sqrt(n2);
    for(int i=0;i<4;i++)q[i]*=inv;
}

// Float solve on the scale-normalised matrix. Returns false (caller re-solves in double) unless the
// sweeps converged and the largest eigenvalue is separated from the next one by >= 1e-2 of the
// matrix scale, which bounds the eigenvector error well below the float resolution of the pose.
__device__ inline bool dominant_eigvec_f32(const double (&N)[4][4],double q[4]){
    double scale=0.0;
    #pragma unroll
    for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++)scale=fmax(scale,fabs(N[i][j]));
    if(!(scale>0.0)||!isfinite(scale))return false;
    const double inv_scale=1.0/scale;
    float a[4][4],v[4][4];
    #pragma unroll
    for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++){a[i][j]=(float)(N[i][j]*inv_scale);v[i][j]=(i==j)?1.0f:0.0f;}
    jacobi_sweeps<float>(a,v,2e-7f,12);
    if(!(off_diag(a)<=1e-5f))return false;
    int best=0;
    for(int i=1;i<4;i++)if(a[i][i]>a[best][best])best=i;
    float second=-INFINITY;
    for(int i=0;i<4;i++)if(i!=best)second=fmaxf(second,a[i][i]);
    if(!(a[best][best]-second>=1e-2f))return false;
    float n2=0.0f;
    for(int i=0;i<4;i++)n2+=v[i][best]*v[i][best];
    if(!(n2>0.0f)||!isfinite(n2))return false;
    const float inv=rsqrtf(n2);
    for(int i=0;i<4;i++)q[i]=(double)(v[i][best]*inv);
    return true;
}

// Pose from the centred cross-covariance S (mobile x fixed) and both centroids.
__device__ inline void pose_from_moments(const double (&S)[3][3],const double cm[3],const double cf[3],Pose& P){
    const double Sxx=S[0][0],Sxy=S[0][1],Sxz=S[0][2];
    const double Syx=S[1][0],Syy=S[1][1],Syz=S[1][2];
    const double Szx=S[2][0],Szy=S[2][1],Szz=S[2][2];
    const double N[4][4]={
        {Sxx+Syy+Szz, Syz-Szy,      Szx-Sxz,      Sxy-Syx},
        {Syz-Szy,     Sxx-Syy-Szz,  Sxy+Syx,      Szx+Sxz},
        {Szx-Sxz,     Sxy+Syx,     -Sxx+Syy-Szz,  Syz+Szy},
        {Sxy-Syx,     Szx+Sxz,      Syz+Szy,     -Sxx-Syy+Szz}};
    double q[4];
    if(!dominant_eigvec_f32(N,q))dominant_eigvec_f64(N,q);
    const double w=q[0],x=q[1],y=q[2],z=q[3];
    const double R[3][3]={
        {w*w+x*x-y*y-z*z, 2.0*(x*y-w*z),   2.0*(x*z+w*y)},
        {2.0*(y*x+w*z),   w*w-x*x+y*y-z*z, 2.0*(y*z-w*x)},
        {2.0*(z*x-w*y),   2.0*(z*y+w*x),   w*w-x*x-y*y+z*z}};
    #pragma unroll
    for(int i=0;i<3;i++){
        P.t[i]=(float)(cf[i]-(R[i][0]*cm[0]+R[i][1]*cm[1]+R[i][2]*cm[2]));
        #pragma unroll
        for(int j=0;j<3;j++)P.R[3*i+j]=(float)R[i][j];
    }
}

// Warp totals are reduced with a butterfly and then taken from lane 0, so every lane holds the
// bit-identical value and all lanes follow the same control flow.
__device__ inline float warp_total(float x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(kFull,x,off);
    return __shfl_sync(kFull,x,0);
}
__device__ inline double warp_total(double x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(kFull,x,off);
    return __shfl_sync(kFull,x,0);
}
__device__ inline int warp_total(int x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(kFull,x,off);
    return x;
}
__device__ inline float warp_min(float x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x=fminf(x,__shfl_xor_sync(kFull,x,off));
    return x;
}

// Least-squares rotation of the mobile onto the fixed points over n members (member z is
// idx ? idx[z] : first + z); pairs with any non-finite coordinate are skipped.
__device__ void fit(const float* __restrict xyz,int maxL,const int* __restrict idx,int first,int n,
                    int lane,Pose& P){
    float s[6]={0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    int used=0;
    for(int z=lane;z<n;z+=32){
        const int k=idx?idx[z]:first+z;
        float c[6];
        #pragma unroll
        for(int a=0;a<6;a++)c[a]=xyz[(size_t)a*maxL+k];
        if(!isfinite(c[0]+c[1]+c[2]+c[3]+c[4]+c[5]))continue;
        #pragma unroll
        for(int a=0;a<6;a++)s[a]+=c[a];
        used++;
    }
    used=warp_total(used);
    if(used==0){identity(P);return;}
    const float inv_used=1.0f/(float)used;
    float cen[6];
    #pragma unroll
    for(int a=0;a<6;a++)cen[a]=warp_total(s[a])*inv_used;
    float M[9]={0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    for(int z=lane;z<n;z+=32){
        const int k=idx?idx[z]:first+z;
        float c[6];
        #pragma unroll
        for(int a=0;a<6;a++)c[a]=xyz[(size_t)a*maxL+k];
        if(!isfinite(c[0]+c[1]+c[2]+c[3]+c[4]+c[5]))continue;
        #pragma unroll
        for(int a=0;a<6;a++)c[a]-=cen[a];
        #pragma unroll
        for(int i=0;i<3;i++)
            #pragma unroll
            for(int j=0;j<3;j++)M[3*i+j]=fmaf(c[i],c[3+j],M[3*i+j]);
    }
    double S[3][3],cm[3],cf[3];
    bool finite=true;
    #pragma unroll
    for(int i=0;i<3;i++){
        cm[i]=(double)cen[i];cf[i]=(double)cen[3+i];
        #pragma unroll
        for(int j=0;j<3;j++){
            S[i][j]=(double)warp_total(M[3*i+j]);
            finite=finite&&isfinite(S[i][j]);
        }
    }
    if(!finite){identity(P);return;}
    pose_from_moments(S,cm,cf,P);
}

// Apply a pose: store squared distances in d2 and return the warp-total TM numerator over pairs
// with d < d8.
__device__ float apply(const float* __restrict xyz,int maxL,int K,const Pose& P,float d8sq,float inv_d0sq,
                       float* __restrict d2,int lane){
    const float* ax=xyz;
    const float* ay=xyz+(size_t)maxL;
    const float* az=xyz+(size_t)2*maxL;
    const float* bx=xyz+(size_t)3*maxL;
    const float* by=xyz+(size_t)4*maxL;
    const float* bz=xyz+(size_t)5*maxL;
    float total=0.0f;
    for(int k=lane;k<K;k+=32){
        const float x=ax[k],y=ay[k],z=az[k];
        const float dx=fmaf(P.R[0],x,fmaf(P.R[1],y,fmaf(P.R[2],z,P.t[0])))-bx[k];
        const float dy=fmaf(P.R[3],x,fmaf(P.R[4],y,fmaf(P.R[5],z,P.t[1])))-by[k];
        const float dz=fmaf(P.R[6],x,fmaf(P.R[7],y,fmaf(P.R[8],z,P.t[2])))-bz[k];
        const float e=fmaf(dx,dx,fmaf(dy,dy,dz*dz));
        d2[k]=e;
        if(e<d8sq)total+=1.0f/fmaf(e,inv_d0sq,1.0f);   // false for NaN
    }
    __syncwarp(kFull);
    return warp_total(total);
}

// Indices k with d2[k] < r2, in increasing order, written to out; returns the count (warp-uniform).
__device__ int gather(const float* __restrict d2,int K,float r2,int* __restrict out,int lane){
    int n=0;
    for(int base=0;base<K;base+=32){
        const int k=base+lane;
        const bool take=(k<K)&&(d2[k]<r2);
        const unsigned m=__ballot_sync(kFull,take);
        if(take)out[n+__popc(m&((1u<<lane)-1u))]=k;
        n+=__popc(m);
    }
    __syncwarp(kFull);
    return n;
}

__device__ inline float widened(float radius,int step){ return (float)((double)radius+0.5*step); }

// Pairs within `radius`. If fewer than 3 survive (and K > 3), the radius grows in 0.5 A steps (at most
// 256) until 3 do; with fewer than 3 finite distances the original selection is kept. The needed step
// is derived from the third-smallest finite distance.
__device__ int pick(const float* __restrict d2,int K,float radius,int* __restrict out,int lane){
    const int n=gather(d2,K,radius*radius,out,lane);
    if(n>=3||K<=3)return n;
    float m0=INFINITY,m1=INFINITY,m2=INFINITY;   // this lane's three smallest finite values
    int finite=0;
    for(int k=lane;k<K;k+=32){
        const float e=d2[k];
        if(!isfinite(e))continue;
        finite++;
        if(e<m2){
            if(e<m1){m2=m1;if(e<m0){m1=m0;m0=e;}else m1=e;}
            else m2=e;
        }
    }
    if(warp_total(finite)<3)return n;
    float third=INFINITY;
    for(int r=0;r<3;r++){
        third=warp_min(m0);
        const unsigned holders=__ballot_sync(kFull,m0==third);
        if(lane==__ffs(holders)-1){m0=m1;m1=m2;m2=INFINITY;}
    }
    auto ok=[&](int st){const float rr=widened(radius,st);return third<rr*rr;};
    int step=(int)floor((sqrt((double)third)-(double)radius)*2.0)+1;
    step=max(1,min(step,256));
    while(step>1&&ok(step-1))step--;
    while(step<256&&!ok(step))step++;
    const float rr=widened(radius,step);
    return gather(d2,K,rr*rr,out,lane);
}

// Best TM numerator over all fragment seeds (lengths K, K/2, K/4, ... down to 4; at most six
// lengths; window starts every 40 residues plus the last window) and their refinement chains.
__device__ float best_sum(const float* __restrict xyz,int maxL,int K,const Params& sp,float* __restrict d2,
                          int* __restrict selA,int* __restrict selB,int lane){
    const float d8sq=sp.d8*sp.d8;
    const float inv_d0sq=1.0f/(sp.d0*sp.d0);
    const int min_len=min(K,4);
    int lens[6],nlen=0;
    for(int s=0;s<6;s++){
        const int f=K>>s;
        if(f<=min_len||s==5){lens[nlen++]=min_len;break;}
        lens[nlen++]=f;
    }
    float best=-1.0f;
    int* cur=selA;
    int* nxt=selB;
    Pose P;
    for(int li=0;li<nlen;li++){
        const int len=lens[li],last=K-len;
        for(int start=0;;start=min(start+40,last)){
            // Seed: superpose one contiguous window, keep pairs within d_sel - 1.
            fit(xyz,maxL,nullptr,start,len,lane,P);
            float s=apply(xyz,maxL,K,P,d8sq,inv_d0sq,d2,lane);
            best=fmaxf(best,s);
            int n=pick(d2,K,sp.d_sel-1.0f,cur,lane);
            // Refine: re-fit on the kept pairs, keep pairs within d_sel + 1, until stable.
            for(int round=0;round<20;round++){
                fit(xyz,maxL,cur,0,n,lane,P);
                s=apply(xyz,maxL,K,P,d8sq,inv_d0sq,d2,lane);
                best=fmaxf(best,s);
                const int m=pick(d2,K,sp.d_sel+1.0f,nxt,lane);
                bool stable=(m==n);
                if(stable){
                    bool differs=false;
                    for(int z=lane;z<m;z+=32)differs=differs||(nxt[z]!=cur[z]);
                    stable=!__any_sync(kFull,differs);
                }
                int* tmp=cur;cur=nxt;nxt=tmp;
                n=m;
                if(stable)break;
            }
            if(start>=last)break;
        }
    }
    return best<0.0f?0.0f:best;
}

// Recentre each point set on its own centroid (over finite rows), in double.
__device__ void recentre(float* __restrict xyz,int maxL,int K,int lane){
    for(int set=0;set<2;set++){
        float* c[3]={xyz+(size_t)(3*set)*maxL,xyz+(size_t)(3*set+1)*maxL,xyz+(size_t)(3*set+2)*maxL};
        double s[3]={0.0,0.0,0.0};
        int n=0;
        for(int k=lane;k<K;k+=32){
            const double a=c[0][k],b=c[1][k],d=c[2][k];
            if(!isfinite(a+b+d))continue;
            s[0]+=a;s[1]+=b;s[2]+=d;n++;
        }
        n=warp_total(n);
        if(!n)continue;
        #pragma unroll
        for(int i=0;i<3;i++){
            const double m=warp_total(s[i])/(double)n;
            for(int k=lane;k<K;k+=32)c[i][k]=(float)((double)c[i][k]-m);
        }
    }
    __syncwarp(kFull);
}

// TM-score of K aligned pairs held in xyz, normalised by L. fast1: search-time parameters only;
// otherwise also search with the final d0 and keep the larger numerator.
__device__ float score_warp(float* __restrict xyz,int maxL,int K,int L,bool fast1,float* __restrict d2,
                            int* __restrict selA,int* __restrict selB,int lane){
    if(K<3)return 0.0f;
    recentre(xyz,maxL,K,lane);
    double best=(double)best_sum(xyz,maxL,K,params_search(L),d2,selA,selB,lane);
    if(!fast1)best=fmax(best,(double)best_sum(xyz,maxL,K,params_final(L),d2,selA,selB,lane));
    const double tm=best/(double)L;
    return isfinite(tm)?(float)tm:0.0f;
}

}  // namespace mtm

__global__ void metrics3d_kernel(const GpuJob* __restrict jobs,int njobs,
                                 const float* __restrict scores1d,
                                 const uint32_t* __restrict path,const uint64_t* __restrict path_offsets,
                                 const uint32_t* __restrict path_len,
                                 const float* __restrict qca,const float* __restrict tca,
                                 const float* __restrict qnorm,
                                 int tm_fast1,int maxL,uint8_t* __restrict tm_scratch,size_t tm_stride,
                                 Rescore3DResult* __restrict out){
    int lane=threadIdx.x,wid=threadIdx.y;
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        int K=(int)path_len[ji];
        float s1=scores1d[ji];
        float lddt=0.0f,tmv=0.0f;
        if(K>=2){
            const uint32_t* pp=path+path_offsets[ji];
            uint8_t* ws=tm_scratch+(size_t)warp_global*tm_stride;
            float* coords=(float*)ws;
            float* d2=coords+(size_t)6*maxL;
            int* selA=(int*)(d2+maxL);
            int* selB=selA+maxL;
            const size_t qb=(size_t)job.q_res_off*3u,tb=(size_t)job.t_res_off*3u;
            for(int k=lane;k<K;k+=32){
                uint32_t pv=pp[k];
                int qi=(int)(pv>>16),ti=(int)(pv&65535u);
                coords[(size_t)0*maxL+k]=tca[tb+(size_t)ti];
                coords[(size_t)1*maxL+k]=tca[tb+(size_t)job.tL+(size_t)ti];
                coords[(size_t)2*maxL+k]=tca[tb+(size_t)2u*job.tL+(size_t)ti];
                coords[(size_t)3*maxL+k]=qca[qb+(size_t)qi];
                coords[(size_t)4*maxL+k]=qca[qb+(size_t)job.qL+(size_t)qi];
                coords[(size_t)5*maxL+k]=qca[qb+(size_t)2u*job.qL+(size_t)qi];
            }
            __syncwarp(0xffffffffu);
            lddt=lddt3d_warp(coords,pp,maxL,K,qnorm,job.q_res_off,lane);
            __syncwarp(0xffffffffu);
            if(K>=3){
                // Normalisation length: the shorter of the two aligned spans (as in zerop_tm_mit.h).
                uint32_t pfirst=pp[0],plast=pp[K-1];
                int qspan=(int)(plast>>16)-(int)(pfirst>>16);
                int tspan=(int)(plast&65535u)-(int)(pfirst&65535u);
                int normLen=min(qspan,tspan);
                if(normLen<1)normLen=1;
                tmv=mtm::score_warp(coords,maxL,K,normLen,tm_fast1!=0,d2,selA,selB,lane);
            }
        }
        if(lane==0){
            Rescore3DResult r;
            r.lddt=lddt;
            r.tm=tmv;
            r.path_len=(uint32_t)K;
            if(K==0)r.score=s1;
            else{
                float metric_prod=fmaxf(0.0f,lddt)*(float)fmax((double)tmv,0.0);
                r.score=s1*(float)sqrt((double)metric_prod);
            }
            if(!isfinite(r.score))r.score=0.0f;
            if(!isfinite(r.lddt))r.lddt=0.0f;
            if(!isfinite(r.tm))r.tm=0.0f;
            out[ji]=r;
        }
        __syncwarp(0xffffffffu);
    }
}


__global__ void compact_flagged_kernel(const SWResult* __restrict results,int njobs,
                                       int* __restrict indices,int* __restrict count) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=njobs)return;
    if((results[idx].flags&V2_REPLAY_FLAG)!=0u) {
        int pos=atomicAdd(count,1);
        indices[pos]=idx;
    }
}

__global__ void packed_scale_norm_scan_kernel(const PackedResidue* __restrict residues,uint64_t n,
                                              uint32_t* __restrict max_bits) {
    uint64_t stride=(uint64_t)gridDim.x*blockDim.x;
    uint32_t best=0;
    for(uint64_t idx=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=stride) {
        const PackedResidue* r=residues+idx;
        const uint32_t* w=reinterpret_cast<const uint32_t*>(r->feat);
        int sumsq=0;
        #pragma unroll
        for(int z=0;z<14;z++)sumsq=__dp4a((int)w[z],(int)w[z],sumsq);
        float sn=sqrtf((float)sumsq)*fabsf(r->rscale);
        if(isfinite(sn)) {
            uint32_t bits=__float_as_uint(sn);
            if(bits>best)best=bits;
        }
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1) {
        uint32_t other=__shfl_xor_sync(0xffffffffu,best,off);
        if(other>best)best=other;
    }
    if((threadIdx.x&31)==0&&best!=0u)atomicMax(max_bits,best);
}

struct Stage1Selector{
    int B=0,K=0,tilecap=0,ldc=0,D0=0;
    DevBuf qemb,scores,self,keys_in,vals_in,keys_out,vals_out,run_keys[2],run_vals[2],counts,offsets,cubtmp;
    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;const float* bias=nullptr;
    int DX=0;const uint16_t* xt=nullptr;DevBuf qx;   // optional extra Stage-1 block (summed vector): dot(qx,xt) added

    static size_t query_cub_bytes(int b,int tile_cap){
        size_t bytes=0;
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,bytes,
            (const uint64_t*)nullptr,(uint64_t*)nullptr,(const uint32_t*)nullptr,(uint32_t*)nullptr,
            (int64_t)b*(int64_t)tile_cap,b,(const int*)nullptr,(const int*)nullptr,0,64,nullptr));
        return std::max<size_t>(bytes,1);
    }
    static uint64_t estimate_bytes(int b,int k,int tile_cap,int d0,size_t cub_bytes){
        int ldc=(tile_cap+7)&~7;
        uint64_t total=0;
        total+=(uint64_t)b*d0*sizeof(uint16_t);
        total+=(uint64_t)b*ldc*sizeof(float);
        total+=(uint64_t)b*sizeof(int);
        total+=(uint64_t)b*tile_cap*(sizeof(uint64_t)+sizeof(uint32_t))*2u;
        if(k>0)total+=(uint64_t)b*k*(sizeof(uint64_t)+sizeof(uint32_t))*2u;
        total+=(uint64_t)b*sizeof(int)+(uint64_t)(b+1)*sizeof(int);
        total+=(uint64_t)cub_bytes;
        return total;
    }
    void init(MemTracker* tracker,int b,int k,int tile_cap,int d0){
        tr=tracker;B=b;K=k;tilecap=tile_cap;D0=d0;ldc=(tilecap+7)&~7;
        qemb.tr=scores.tr=self.tr=keys_in.tr=vals_in.tr=keys_out.tr=vals_out.tr=counts.tr=offsets.tr=cubtmp.tr=tr;
        for(int z=0;z<2;z++){run_keys[z].tr=tr;run_vals[z].tr=tr;}
        qemb.reset((size_t)B*D0*sizeof(uint16_t));scores.reset((size_t)B*ldc*sizeof(float));
        self.reset((size_t)B*sizeof(int));
        keys_in.reset((size_t)B*tilecap*sizeof(uint64_t));vals_in.reset((size_t)B*tilecap*sizeof(uint32_t));
        keys_out.reset((size_t)B*tilecap*sizeof(uint64_t));vals_out.reset((size_t)B*tilecap*sizeof(uint32_t));
        if(K>0)for(int z=0;z<2;z++){run_keys[z].reset((size_t)B*K*sizeof(uint64_t));run_vals[z].reset((size_t)B*K*sizeof(uint32_t));}
        counts.reset((size_t)B*sizeof(int));offsets.reset((size_t)(B+1)*sizeof(int));
        cubbytes=query_cub_bytes(B,tilecap);cubtmp.reset(cubbytes);
    }
    void reset_batch(int b){ping=false;CUDA_CHECK(cudaMemset(counts.p,0,(size_t)b*sizeof(int)));}
    void upload_offsets(int b,int tile_n){
        std::vector<int> ho((size_t)b+1);for(int i=0;i<=b;i++)ho[i]=i*tile_n;
        memcpy_h2d(offsets.p,ho.data(),(size_t)(b+1)*sizeof(int),tr);
    }
    void process_tile(cublasHandle_t blas,const uint16_t* target_tile,const uint32_t* target_len,
                      int tile_n,int b,uint32_t target0,bool exact_stage1,double& gemm_s,double& select_s){
        auto t0=std::chrono::steady_clock::now();const float one=1.0f,zero=0.0f;
        int items=tile_n*b,threads=256,blocks=(items+threads-1)/threads;
        if(!exact_stage1){
            cublasStatus_t st=cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,tile_n,b,D0,&one,
                target_tile,CUDA_R_16F,D0,qemb.as<uint16_t>(),CUDA_R_16F,D0,&zero,
                scores.as<float>(),CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
            if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx failed");
            if(DX>0){
                st=cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,tile_n,b,DX,&one,
                    xt+(size_t)target0*DX,CUDA_R_16F,DX,qx.as<uint16_t>(),CUDA_R_16F,DX,&one,
                    scores.as<float>(),CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
                if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx (extra) failed");
            }
        }else{
            exact_stage1_dot_kernel<<<blocks,threads>>>(target_tile,qemb.as<uint16_t>(),scores.as<float>(),tile_n,b,ldc,D0);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());auto t1=std::chrono::steady_clock::now();
        gemm_s+=std::chrono::duration<double>(t1-t0).count();
        make_stage1_keys_kernel<<<blocks,threads>>>(scores.as<float>(),target_len,self.as<int>(),
            keys_in.as<uint64_t>(),vals_in.as<uint32_t>(),tile_n,b,ldc,target0,bias);
        CUDA_CHECK(cudaGetLastError());upload_offsets(b,tile_n);
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(cubtmp.p,cubbytes,keys_in.as<uint64_t>(),keys_out.as<uint64_t>(),
            vals_in.as<uint32_t>(),vals_out.as<uint32_t>(),items,b,offsets.as<int>(),offsets.as<int>()+1,0,64,nullptr));
        if(K>0){
            const uint64_t* ck=run_keys[ping?1:0].as<uint64_t>();const uint32_t* cv=run_vals[ping?1:0].as<uint32_t>();
            uint64_t* ok=run_keys[ping?0:1].as<uint64_t>();uint32_t* ov=run_vals[ping?0:1].as<uint32_t>();
            merge_topk_kernel<<<b,256>>>(ck,cv,keys_out.as<uint64_t>(),vals_out.as<uint32_t>(),ok,ov,counts.as<int>(),b,tile_n,K);
            CUDA_CHECK(cudaGetLastError());ping=!ping;
        }
        CUDA_CHECK(cudaDeviceSynchronize());auto t2=std::chrono::steady_clock::now();
        select_s+=std::chrono::duration<double>(t2-t1).count();
    }
    void download(int b,std::vector<uint32_t>& vals,std::vector<int>& cnt){
        vals.assign((size_t)b*std::max(K,0),0);cnt.assign((size_t)b,0);if(K<=0)return;
        memcpy_d2h(cnt.data(),counts.p,(size_t)b*sizeof(int));
        memcpy_d2h(vals.data(),run_vals[ping?1:0].as<uint32_t>(),(size_t)b*K*sizeof(uint32_t));
    }
    void download_with_keys(int b,std::vector<uint64_t>& keys,std::vector<uint32_t>& vals,std::vector<int>& cnt){
        keys.assign((size_t)b*std::max(K,0),UINT64_MAX);
        vals.assign((size_t)b*std::max(K,0),0);cnt.assign((size_t)b,0);if(K<=0)return;
        memcpy_d2h(cnt.data(),counts.p,(size_t)b*sizeof(int));
        memcpy_d2h(keys.data(),run_keys[ping?1:0].as<uint64_t>(),(size_t)b*K*sizeof(uint64_t));
        memcpy_d2h(vals.data(),run_vals[ping?1:0].as<uint32_t>(),(size_t)b*K*sizeof(uint32_t));
    }
    void download_tile(int b,int tile_n,std::vector<uint64_t>& keys,std::vector<uint32_t>& vals){
        keys.assign((size_t)b*tile_n,0);vals.assign((size_t)b*tile_n,0);
        memcpy_d2h(keys.data(),keys_out.p,(size_t)b*tile_n*sizeof(uint64_t));
        memcpy_d2h(vals.data(),vals_out.p,(size_t)b*tile_n*sizeof(uint32_t));
    }
};

struct Options{
    std::string cands_tsv,s1_bias,s1x_t,s1x_q,fz_t,fz_q,q_input,t_prefix,out_path,out_bin_prefix,timing_json,exclude_name,prec="int8",kernel="auto";
    int topk=1000,max_out=1000,sort_hits=1,gpu=0,batch_q=64,shard_id=0,num_shards=1;
    int stage1_min_k=0,stage1_max_k=0;
    bool topk_set=false,maxout_set=false,dense=false,rev=false,comp_bias=false,no_exclude_self=false,exact_stage1=false,prune_rev=false,rescore3d=false,tm_fast1=false;
    bool stage1_thresh_set=false,stage1_mink_set=false,stage1_maxk_set=false,low_host_ram=false;
    float stage1_thresh=-std::numeric_limits<float>::infinity();
    float cos_scale=55.0f,cos_shift=-20.0f,aa_weight=1.4f,comp_bias_scale=1.0f;
    float gap_open=21.0f,gap_extend=2.1f,csls=0.0f;int64_t max_block_bytes=0;
    // frontier engine additions
    uint64_t bound_scan_max_res=32ull*1024ull*1024ull;   // host scan for the int16 (v2) kernel bound when the DB is not resident; 0 = no limit
    int rescore_topn=0;int gather_threads=1;   // >0: 3D-rescore only the top N per query by SW/sqrt(min L) (middle stage in the engine)
    bool gate=false,gate_two_pass=false;int gate_mode=2;float gate_thresh=0.0f;float len_norm=0.0f,score_norm_minl=0.0f,final_z3=0.0f;float s1_bias_w=1.0f;int s1x_dim=256;
};
static void print_rescore3d_usage(std::ostream& os);
static void print_usage(std::ostream& os){
    os<<"Usage:\n  sw_fast_0p_gpu search <qdb_or_qlist> <tdb> <out.tsv|none>\n"
      <<"    [--topk K | --dense | --stage1-thresh T [--stage1-min-k M] [--stage1-max-k K]]\n"
      <<"    [--max-out M] [--out-bin PREFIX] [--low-host-ram]\n"
      <<"    [--aa-weight W] [--rev] [--comp-bias] [--rescore3d] [--tm-fast1]\n"
      <<"    [--comp-bias-scale X] [--cos-scale 55.0] [--cos-shift -20.0] [--gap-open X] [--gap-extend X]\n"
      <<"    [--prec int8|fp32] [--csls 0.0] [--exclude-name NAME] [--no-exclude-self]\n"
      <<"    [--sort-hits 0|1] [--gpu DEVICE] [--batch-q B] [--max-block-bytes N] [--timing-json PATH] [--exact-stage1]\n"
      <<"    [--kernel auto|v1|v2] [--prune-rev] [--shard-id I --num-shards S]\n"
      <<"  frontier engine: [--cands-tsv FILE] [--gate-thresh T [--gate-mode sqrt_minl|sqrt_lq|raw] [--gate-two-pass]] [--rescore-topn N] [--gather-threads T] [--bound-scan-max-res MRES(0=all)] [--len-norm P] [--s1-bias F32FILE [--s1-bias-w W]] [--s1-extra T_F16 Q_F16 [--s1-extra-dim 256]] [--final-z3 C [--final-z3-vecs T_F16 Q_F16]]\n";
    print_rescore3d_usage(os);
}
static bool unsupported_option(const std::string& a){
    static const char* bad[]={"--vec3d","--t548-neg-3d","--stock-submat-aa",
      "--dump-pre3d","--dump-aln","--dump-top",
      "--feat-f32","--isa","--threads"};
    for(const char* x:bad)if(a==x)return true;return false;
}
static bool parse_options(int argc,char** argv,Options& o,int& rc){
    if(argc<5){print_usage(std::cerr);rc=1;return false;}
    o.q_input=argv[2];o.t_prefix=argv[3];o.out_path=argv[4];
    for(int a=5;a<argc;a++){
        std::string arg=argv[a];
        auto nf=[&](float& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_float_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        auto ni=[&](int& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_int_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        if(unsupported_option(arg)){std::cerr<<"ERROR: unsupported option in GPU SW-only interface: "<<arg<<"\n";rc=1;return false;}
        else if(arg=="--topk"){if(!ni(o.topk,"--topk"))return false;o.topk_set=true;}
        else if(arg=="--dense")o.dense=true;
        else if(arg=="--cands-tsv"){if(a+1>=argc){rc=1;return false;}o.cands_tsv=argv[++a];}
        else if(arg=="--gate-enable")o.gate=true;
        else if(arg=="--s1-bias"){if(a+1>=argc){rc=1;return false;}o.s1_bias=argv[++a];}
        else if(arg=="--s1-extra"){if(a+2>=argc){rc=1;return false;}o.s1x_t=argv[++a];o.s1x_q=argv[++a];}
        else if(arg=="--s1-extra-dim"){if(a+1>=argc){rc=1;return false;}o.s1x_dim=std::stoi(argv[++a]);}
        else if(arg=="--final-z3"){if(!nf(o.final_z3,"--final-z3"))return false;}
        else if(arg=="--final-z3-vecs"){if(a+2>=argc){rc=1;return false;}o.fz_t=argv[++a];o.fz_q=argv[++a];}
        else if(arg=="--score-norm-minl"){if(!nf(o.score_norm_minl,"--score-norm-minl"))return false;}
        else if(arg=="--s1-bias-w"){if(!nf(o.s1_bias_w,"--s1-bias-w"))return false;}
        else if(arg=="--gate-two-pass")o.gate_two_pass=true;
        else if(arg=="--rescore-topn"){if(!ni(o.rescore_topn,"--rescore-topn"))return false;}
        else if(arg=="--gather-threads"){if(!ni(o.gather_threads,"--gather-threads"))return false;}
        else if(arg=="--bound-scan-max-res"){int v=0;if(!ni(v,"--bound-scan-max-res"))return false;o.bound_scan_max_res=v<=0?~0ull:(uint64_t)v*1024ull*1024ull;}
        else if(arg=="--gate-thresh"){if(!nf(o.gate_thresh,"--gate-thresh"))return false;o.gate=true;}
        else if(arg=="--gate-mode"){if(a+1>=argc){rc=1;return false;}std::string m=argv[++a];
            if(m=="raw")o.gate_mode=0;else if(m=="sqrt_lq")o.gate_mode=1;else if(m=="sqrt_minl")o.gate_mode=2;else{std::cerr<<"ERROR: --gate-mode raw|sqrt_lq|sqrt_minl\n";rc=1;return false;}}
        else if(arg=="--len-norm"){if(!nf(o.len_norm,"--len-norm"))return false;}
        else if(arg=="--stage1-thresh"){if(!nf(o.stage1_thresh,"--stage1-thresh"))return false;o.stage1_thresh_set=true;}
        else if(arg=="--stage1-min-k"){if(!ni(o.stage1_min_k,"--stage1-min-k"))return false;o.stage1_mink_set=true;}
        else if(arg=="--stage1-max-k"){if(!ni(o.stage1_max_k,"--stage1-max-k"))return false;o.stage1_maxk_set=true;}
        else if(arg=="--out-bin"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --out-bin\n";rc=1;return false;}o.out_bin_prefix=argv[++a];}
        else if(arg=="--low-host-ram")o.low_host_ram=true;
        else if(arg=="--max-out"){if(!ni(o.max_out,"--max-out"))return false;o.maxout_set=true;}
        else if(arg=="--aa-weight"){if(!nf(o.aa_weight,"--aa-weight"))return false;}
        else if(arg=="--rev")o.rev=true;
        else if(arg=="--rescore3d")o.rescore3d=true;
        else if(arg=="--tm-fast1")o.tm_fast1=true;
        else if(arg=="--comp-bias")o.comp_bias=true;
        else if(arg=="--comp-bias-scale"){if(!nf(o.comp_bias_scale,"--comp-bias-scale"))return false;}
        else if(arg=="--cos-scale"){if(!nf(o.cos_scale,"--cos-scale"))return false;}
        else if(arg=="--cos-shift"){if(!nf(o.cos_shift,"--cos-shift"))return false;}
        else if(arg=="--gap-open"){if(!nf(o.gap_open,"--gap-open"))return false;}
        else if(arg=="--gap-extend"){if(!nf(o.gap_extend,"--gap-extend"))return false;}
        else if(arg=="--prec"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --prec\n";rc=1;return false;}o.prec=argv[++a];}
        else if(arg=="--csls"){if(!nf(o.csls,"--csls"))return false;}
        else if(arg=="--exclude-name"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --exclude-name\n";rc=1;return false;}o.exclude_name=argv[++a];}
        else if(arg=="--no-exclude-self")o.no_exclude_self=true;
        else if(arg=="--exact-stage1")o.exact_stage1=true;
        else if(arg=="--prune-rev")o.prune_rev=true;
        else if(arg=="--kernel"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --kernel\n";rc=1;return false;}o.kernel=argv[++a];}
        else if(arg=="--shard-id"){if(!ni(o.shard_id,"--shard-id"))return false;}
        else if(arg=="--num-shards"){if(!ni(o.num_shards,"--num-shards"))return false;}
        else if(arg=="--sort-hits"){if(!ni(o.sort_hits,"--sort-hits"))return false;}
        else if(arg=="--gpu"){if(!ni(o.gpu,"--gpu"))return false;}
        else if(arg=="--batch-q"){if(!ni(o.batch_q,"--batch-q"))return false;}
        else if(arg=="--max-block-bytes"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --max-block-bytes\n";rc=1;return false;}std::string v=argv[++a];if(!parse_i64_strict(v,o.max_block_bytes)){std::cerr<<"ERROR: invalid --max-block-bytes '"<<v<<"'\n";rc=1;return false;}}
        else if(arg=="--timing-json"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --timing-json\n";rc=1;return false;}o.timing_json=argv[++a];}
        else{std::cerr<<"Unknown search arg: "<<arg<<"\n";rc=1;return false;}
    }
    if(!std::isfinite(o.csls)||o.csls!=0.0f){std::cerr<<"ERROR: csls = 0.0 strictly enforced (got "<<o.csls<<")\n";rc=1;return false;}
    if(!std::isfinite(o.aa_weight)||o.aa_weight<0.0f||o.aa_weight>1000.0f){std::cerr<<"ERROR: --aa-weight must be finite and in [0, 1000] (got "<<o.aa_weight<<")\n";rc=1;return false;}
    if(!std::isfinite(o.cos_scale)||!std::isfinite(o.cos_shift)||!std::isfinite(o.comp_bias_scale)){std::cerr<<"ERROR: scoring parameters must be finite\n";rc=1;return false;}
    if(o.dense&&o.topk_set){std::cerr<<"ERROR: explicit --topk conflicts with --dense\n";rc=1;return false;}
    if(o.stage1_thresh_set&&(o.dense||o.topk_set)){std::cerr<<"ERROR: --stage1-thresh conflicts with --dense and explicit --topk\n";rc=1;return false;}
    if((o.stage1_mink_set||o.stage1_maxk_set)&&!o.stage1_thresh_set){std::cerr<<"ERROR: --stage1-min-k/--stage1-max-k require --stage1-thresh\n";rc=1;return false;}
    if(o.stage1_thresh_set){
        if(std::isnan(o.stage1_thresh)||(std::isinf(o.stage1_thresh)&&o.stage1_thresh>0.0f)){std::cerr<<"ERROR: --stage1-thresh must be finite or -inf\n";rc=1;return false;}
        if(o.stage1_min_k<0||o.stage1_max_k<0){std::cerr<<"ERROR: --stage1-min-k and --stage1-max-k must be nonnegative\n";rc=1;return false;}
        if(o.stage1_max_k>0&&o.stage1_min_k>o.stage1_max_k){std::cerr<<"ERROR: --stage1-min-k cannot exceed --stage1-max-k\n";rc=1;return false;}
    }
    if((o.dense||o.stage1_thresh_set)&&!o.maxout_set)o.max_out=0;
    if(o.max_out<0){std::cerr<<"ERROR: --max-out must be nonnegative (got "<<o.max_out<<")\n";rc=1;return false;}
    if((o.out_path=="none"||o.out_path=="/dev/null")&&o.out_bin_prefix.empty()){std::cerr<<"ERROR: out.tsv='none' requires --out-bin PREFIX\n";rc=1;return false;}
    if(!std::isfinite(o.gap_extend)||o.gap_extend<=0.0f||!std::isfinite(o.gap_open)||o.gap_open<0.0f){std::cerr<<"ERROR: invalid gap penalties\n";rc=1;return false;}
    if(o.prec!="int8"&&o.prec!="fp32"){std::cerr<<"ERROR: --prec must be int8 or fp32\n";rc=1;return false;}
    if(o.gpu<0||o.batch_q<=0){std::cerr<<"ERROR: --gpu must be nonnegative and --batch-q positive\n";rc=1;return false;}
    if(o.sort_hits!=0&&o.sort_hits!=1){std::cerr<<"ERROR: --sort-hits must be 0 or 1\n";rc=1;return false;}
    if(o.max_block_bytes<0){std::cerr<<"ERROR: --max-block-bytes must be nonnegative\n";rc=1;return false;}
    if(o.prec=="int8"){
        double sw_scale_d=16.0/(double)o.gap_extend;
        double gs=std::round((double)o.gap_open*sw_scale_d);
        if(!std::isfinite(gs)||gs<0.0||gs>3980.0){std::cerr<<"ERROR: scaled gap_open exceeds int16 Farrar range (use --prec fp32) (open="<<o.gap_open<<", extend="<<o.gap_extend<<")\n";rc=1;return false;}
        double max_bias=o.comp_bias?(2.0*std::fabs((double)o.comp_bias_scale)*(5.3*(double)o.aa_weight)+2.0):0.0;
        double max_cell_scaled=(1.05*std::fabs((double)o.cos_scale)+std::fabs((double)o.cos_shift)+11.0*(double)o.aa_weight+max_bias)*sw_scale_d;
        if(!std::isfinite(max_cell_scaled)||max_cell_scaled>32700.0){std::cerr<<"ERROR: scaled per-cell score exceeds int16 range (use --prec fp32)\n";rc=1;return false;}
    }
    if(o.kernel!="auto"&&o.kernel!="v1"&&o.kernel!="v2"){std::cerr<<"ERROR: --kernel must be auto, v1, or v2\n";rc=1;return false;}
    if(o.prune_rev&&(!o.rev||o.max_out<=0)){std::cerr<<"ERROR: --prune-rev requires --rev and --max-out M > 0\n";rc=1;return false;}
    if(o.rescore3d&&!o.rev){std::cerr<<"ERROR: --rescore3d requires --rev\n";rc=1;return false;}
    if(o.gate&&(!o.rescore3d||!o.rev||o.prune_rev||o.dense)){std::cerr<<"ERROR: --gate-* requires --rescore3d --rev, no --prune-rev, no --dense\n";rc=1;return false;}
    if(o.rescore3d&&o.prune_rev){std::cerr<<"ERROR: --rescore3d cannot be combined with --prune-rev\n";rc=1;return false;}
    if(o.num_shards<=0||o.shard_id<0||o.shard_id>=o.num_shards){std::cerr<<"ERROR: require 0 <= --shard-id < --num-shards\n";rc=1;return false;}
    return true;
}

static void build_query_batch(const MmapDB& qdb,const std::vector<uint32_t>& qids,size_t q0,size_t qn,
                              float cos_scale,float sw_scale,bool doBias,bool doRev,
                              const short subM[21][21],const double pBack[21],float comp_bias_scale,
                              const int b62_to_fs[21],std::vector<PackedResidue>& qpack,
                              std::vector<QProf>& qprof,std::vector<uint64_t>& qres_off,std::vector<int>& qlens){
    qres_off.clear();qlens.clear();uint64_t total=0;
    for(size_t z=0;z<qn;z++){uint32_t qid=qids[q0+z];qres_off.push_back(total);qlens.push_back((int)qdb.doms[qid].L);total+=qdb.doms[qid].L;}
    qpack.resize((size_t)total);qprof.resize((size_t)total);
    for(size_t z=0;z<qn;z++){
        uint32_t qid=qids[q0+z];const DomRec& dr=qdb.doms[qid];int L=(int)dr.L;uint64_t base=qres_off[z];
        pack_residue_range(qdb,dr.res_off,(uint64_t)L,qpack.data()+base);
        std::vector<int> aa((size_t)L),fsaa((size_t)L);std::vector<float> rscale((size_t)L);
        const uint8_t* aac=qdb.aa_code+dr.res_off;const float* rs=qdb.rscale_f32+dr.res_off;
        for(int i=0;i<L;i++){uint8_t c=aac[i];aa[i]=(c<20)?(int)c:19;fsaa[i]=b62_to_fs[c<=20?c:20];rscale[i]=rs[i];}
        std::vector<float> bf((size_t)L,0.0f),br((size_t)L,0.0f);
        if(doBias){
            comp_bias_int8(fsaa.data(),L,subM,pBack,comp_bias_scale,bf);
            if(doRev){std::vector<int> rsq((size_t)L);for(int k=0;k<L;k++)rsq[k]=fsaa[L-1-k];comp_bias_int8(rsq.data(),L,subM,pBack,comp_bias_scale,br);}
        }
        for(int i=0;i<L;i++){
            QProf p{};p.rscale=rscale[i];p.qscl=(cos_scale*sw_scale)*rscale[i];p.bf=doBias?bf[i]:0.0f;
            float bra=(doBias&&doRev)?br[L-1-i]:0.0f;p.br_aligned=bra;p.delta=(int16_t)std::lrintf(sw_scale*(bra-p.bf));p.aa=(uint8_t)aa[i];
            qprof[base+(size_t)i]=p;
        }
    }
}


struct HitLite {
    uint32_t tid = 0xffffffffu;
    float score = 0.0f;
    float lddt = 0.0f;
    float tm = 0.0f;
};
struct DenseHit {
    uint64_t s1key = 0;
    uint32_t tid = 0;
    float score = 0.0f;
};
static inline bool dense_better_score(const DenseHit& a,const DenseHit& b){
    if(a.score!=b.score)return a.score>b.score;
    return a.tid<b.tid;
}
static inline bool dense_better_s1(const DenseHit& a,const DenseHit& b){
    return a.s1key<b.s1key;
}

struct OutputWriter {
    FILE* fp = nullptr;
    std::vector<char> iobuf;
    OutputWriter() = default;
    OutputWriter(const OutputWriter&) = delete;
    OutputWriter& operator=(const OutputWriter&) = delete;
    ~OutputWriter(){ if(fp) fclose(fp); }
    void open(const std::string& path){
        if(path.empty())return;
        fp=fopen(path.c_str(),"wb");
        if(!fp)throw std::runtime_error("Cannot write "+path);
        iobuf.resize(1<<20);
        setvbuf(fp,iobuf.data(),_IOFBF,iobuf.size());
    }
    void write(const std::string& s){
        if(fp&&!s.empty()&&fwrite(s.data(),1,s.size(),fp)!=s.size())throw std::runtime_error("short write while writing TSV");
    }
    void close(){
        if(!fp)return;
        FILE* x=fp;fp=nullptr;
        if(fclose(x)!=0)throw std::runtime_error("failed to close output TSV");
    }
};

static std::string json_escape(const std::string& s){
    std::string out;out.reserve(s.size()+8);
    for(unsigned char c:s){
        if(c=='\\'||c=='\"'){out.push_back('\\');out.push_back((char)c);}
        else if(c=='\n')out+="\\n";
        else if(c=='\r')out+="\\r";
        else if(c=='\t')out+="\\t";
        else if(c<0x20){char b[8];snprintf(b,sizeof(b),"\\u%04x",(unsigned)c);out+=b;}
        else out.push_back((char)c);
    }
    return out;
}

static inline void write_json_stage1_thresh(std::ostream& os,const Options& opt){
    if(!opt.stage1_thresh_set)os<<"null";
    else if(std::isfinite(opt.stage1_thresh))os<<opt.stage1_thresh;
    else os<<"\"-inf\"";
}

struct BinaryCsrWriter {
    std::string prefix;
    FILE *fq=nullptr,*fo=nullptr,*ft=nullptr,*fs=nullptr,*fl=nullptr,*fm=nullptr;
    std::vector<char> bq,bo,bt,bs,bl,bm;
    std::vector<uint32_t> tid_tmp;
    std::vector<float> score_tmp,lddt_tmp,tm_tmp;
    uint64_t n_queries=0,total_edges=0,bytes_since_evict=0;
    uint64_t ev_q=0,ev_o=0,ev_t=0,ev_s=0;
    bool low_host_ram=false;
    BinaryCsrWriter() = default;
    BinaryCsrWriter(const BinaryCsrWriter&) = delete;
    BinaryCsrWriter& operator=(const BinaryCsrWriter&) = delete;
    ~BinaryCsrWriter(){
        if(fq)fclose(fq);
        if(fo)fclose(fo);
        if(ft)fclose(ft);
        if(fs)fclose(fs);
        if(fl)fclose(fl);
        if(fm)fclose(fm);
    }
    bool active() const { return !prefix.empty(); }
    void open(const std::string& p, bool low_ram, bool with3d=false){
        if(p.empty())return;
        prefix=p;low_host_ram=low_ram;
        // Remove any stale completion manifest before truncating data sidecars.
        (void)::unlink((p+".csr.json").c_str());
        (void)::unlink((p+".csr.json.tmp").c_str());
        auto open_one=[](const std::string& path,std::vector<char>& buf,size_t bufsz)->FILE*{
            FILE* f=fopen(path.c_str(),"wb");
            if(!f)throw std::runtime_error("Cannot write "+path);
            buf.resize(bufsz);
            setvbuf(f,buf.data(),_IOFBF,buf.size());
            return f;
        };
        fq=open_one(p+".qids.u32",bq,1<<20);
        fo=open_one(p+".offsets.u64",bo,1<<20);
        ft=open_one(p+".tids.u32",bt,4<<20);
        fs=open_one(p+".scores.f32",bs,4<<20);
        if(with3d){
            fl=open_one(p+".lddt.f32",bl,4<<20);
            fm=open_one(p+".tm.f32",bm,4<<20);
        }
        uint64_t zero=0;
        if(fwrite(&zero,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    static void sync_and_evict(FILE* f,const char* nm,uint64_t cur_bytes,uint64_t& prev_bytes){
        if(fflush(f)!=0)throw std::runtime_error(std::string("fflush failed on ")+nm);
        int fd=fileno(f);
        if(fd<0)throw std::runtime_error(std::string("invalid fd on ")+nm);
        if(::fdatasync(fd)!=0)throw std::runtime_error(std::string("fdatasync failed on ")+nm);
        if(cur_bytes>prev_bytes){
            (void)::posix_fadvise(fd,(off_t)prev_bytes,(off_t)(cur_bytes-prev_bytes),POSIX_FADV_DONTNEED);
            prev_bytes=cur_bytes;
        }
    }
    void write_query(uint32_t qid,const std::vector<HitLite>& hits){
        if(!active())return;
        const size_t ne=hits.size();
        tid_tmp.resize(ne);score_tmp.resize(ne);lddt_tmp.resize(ne);tm_tmp.resize(ne);
        for(size_t i=0;i<ne;i++){tid_tmp[i]=hits[i].tid;score_tmp[i]=hits[i].score;lddt_tmp[i]=hits[i].lddt;tm_tmp[i]=hits[i].tm;}
        if(fwrite(&qid,sizeof(uint32_t),1,fq)!=1)throw std::runtime_error("short write on qids.u32");
        if(ne>0){
            if(fwrite(tid_tmp.data(),sizeof(uint32_t),ne,ft)!=ne)throw std::runtime_error("short write on tids.u32");
            if(fwrite(score_tmp.data(),sizeof(float),ne,fs)!=ne)throw std::runtime_error("short write on scores.f32");
            if(fl&&fwrite(lddt_tmp.data(),sizeof(float),ne,fl)!=ne)throw std::runtime_error("short write on lddt.f32");
            if(fm&&fwrite(tm_tmp.data(),sizeof(float),ne,fm)!=ne)throw std::runtime_error("short write on tm.f32");
        }
        total_edges+=(uint64_t)ne;
        n_queries++;
        if(fwrite(&total_edges,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
        if(low_host_ram){
            bytes_since_evict+=(uint64_t)ne*(sizeof(uint32_t)+sizeof(float))+sizeof(uint32_t)+sizeof(uint64_t);
            if(bytes_since_evict>=(64ull<<20)){
                sync_and_evict(ft,"tids.u32",total_edges*sizeof(uint32_t),ev_t);
                sync_and_evict(fs,"scores.f32",total_edges*sizeof(float),ev_s);
                sync_and_evict(fq,"qids.u32",n_queries*sizeof(uint32_t),ev_q);
                sync_and_evict(fo,"offsets.u64",(n_queries+1u)*sizeof(uint64_t),ev_o);
                bytes_since_evict=0;
            }
        }
    }
    void close_and_write_meta(const Options& opt,uint32_t n_targets,uint32_t n_alignable){
        if(!active())return;
        auto close_one=[](FILE*& f,const char* nm,bool do_sync){
            if(!f)return;
            FILE* x=f;f=nullptr;
            if(fflush(x)!=0){fclose(x);throw std::runtime_error(std::string("fflush failed on ")+nm);}
            if(do_sync&&::fdatasync(fileno(x))!=0){fclose(x);throw std::runtime_error(std::string("fdatasync failed on ")+nm);}
            if(fclose(x)!=0)throw std::runtime_error(std::string("failed to close ")+nm);
        };
        close_one(fq,"qids.u32",true);close_one(fo,"offsets.u64",true);
        close_one(ft,"tids.u32",true);close_one(fs,"scores.f32",true);
        close_one(fl,"lddt.f32",true);close_one(fm,"tm.f32",true);
        std::string tmp_path=prefix+".csr.json.tmp",final_path=prefix+".csr.json";
        std::ostringstream mf;
        mf<<std::setprecision(9)
          <<"{\n  \"format\": \""<<(opt.rescore3d?"0p_csr3d_f32_v1":"0p_csr_f32_v1")<<"\",\n"
          <<"  \"complete\": true,\n"
          <<"  \"endian\": \"little\",\n"
          <<"  \"dtypes\": {\"qids\": \"uint32\", \"offsets\": \"uint64\", \"tids\": \"uint32\", \"scores\": \"float32\""<<(opt.rescore3d?", \"lddt\": \"float32\", \"tm\": \"float32\"":"")<<"},\n"
          <<"  \"n_queries\": "<<n_queries<<",\n  \"total_edges\": "<<total_edges<<",\n"
          <<"  \"n_targets\": "<<n_targets<<",\n  \"n_alignable_targets\": "<<n_alignable<<",\n"
          <<"  \"shard_id\": "<<opt.shard_id<<",\n  \"num_shards\": "<<opt.num_shards<<",\n"
          <<"  \"q_input\": \""<<json_escape(opt.q_input)<<"\",\n"
          <<"  \"t_prefix\": \""<<json_escape(opt.t_prefix)<<"\",\n"
          <<"  \"stage1_thresh_enabled\": "<<(opt.stage1_thresh_set?"true":"false")<<",\n"
          <<"  \"stage1_thresh\": ";write_json_stage1_thresh(mf,opt);mf<<",\n"
          <<"  \"stage1_min_k\": "<<opt.stage1_min_k<<",\n  \"stage1_max_k\": "<<opt.stage1_max_k<<",\n"
          <<"  \"topk\": "<<(opt.dense||opt.stage1_thresh_set?0:opt.topk)<<",\n"
          <<"  \"max_out\": "<<opt.max_out<<",\n  \"sort_hits\": "<<opt.sort_hits<<",\n"
          <<"  \"exact_stage1\": "<<(opt.exact_stage1?"true":"false")<<",\n"
          <<"  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
          <<"  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n"
          <<"  \"aa_weight\": "<<opt.aa_weight<<",\n  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n"
          <<"  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
          <<"  \"rev\": "<<(opt.rev?"true":"false")<<",\n  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n"
          <<"  \"files\": {\n"
          <<"    \"qids.u32\": "<<(n_queries*sizeof(uint32_t))<<",\n"
          <<"    \"offsets.u64\": "<<((n_queries+1u)*sizeof(uint64_t))<<",\n"
          <<"    \"tids.u32\": "<<(total_edges*sizeof(uint32_t))<<",\n"
          <<"    \"scores.f32\": "<<(total_edges*sizeof(float));
        if(opt.rescore3d)mf<<",\n"
          <<"    \"lddt.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"tm.f32\": "<<(total_edges*sizeof(float));
        mf<<"\n  }\n}\n";
        std::string payload=mf.str();
        FILE* jf=fopen(tmp_path.c_str(),"wb");
        if(!jf)throw std::runtime_error("Cannot write "+tmp_path);
        if(fwrite(payload.data(),1,payload.size(),jf)!=payload.size()||fflush(jf)!=0||::fdatasync(fileno(jf))!=0||fclose(jf)!=0){
            throw std::runtime_error("failed to write/sync "+tmp_path);
        }
        if(::rename(tmp_path.c_str(),final_path.c_str())!=0)throw std::runtime_error("failed to atomically publish "+final_path);
    }
};

static std::vector<HitLite> finalize_hit_group(const MmapDB& tdb,std::vector<HitLite> hits,const Options& opt,uint64_t& total_emitted){
    std::vector<HitLite> hv;hv.reserve(hits.size());
    for(const HitLite& h:hits)if(h.tid<tdb.hdr->n_doms)hv.push_back(h);
    int ne=(int)hv.size();
    auto cmp=[](const HitLite&a,const HitLite&b){return(a.score!=b.score)?(a.score>b.score):(a.tid<b.tid);};
    if(opt.sort_hits){
        if(opt.max_out>0&&opt.max_out<ne){std::nth_element(hv.begin(),hv.begin()+opt.max_out,hv.end(),cmp);ne=opt.max_out;}
        std::sort(hv.begin(),hv.begin()+ne,cmp);
    }else if(opt.max_out>0&&opt.max_out<ne)ne=opt.max_out;
    hv.resize((size_t)ne);
    total_emitted+=(uint64_t)ne;
    return hv;
}

static std::string format_hit_group_tsv(const MmapDB& qdb,uint32_t qid,const MmapDB& tdb,const std::vector<HitLite>& hv,bool with3d){
    const char* qn=qdb.dom_name(qid);size_t qnl=qdb.doms[qid].name_len;
    std::string out;out.reserve(hv.size()*44);char nb[96];
    for(const HitLite& h:hv){
        out.append(qn,qnl);out.push_back('\t');
        out.append(tdb.dom_name(h.tid),tdb.doms[h.tid].name_len);
        int nn=with3d?snprintf(nb,sizeof(nb),"\t%.6g\t%.6g\t%.6g\n",h.score,h.lddt,h.tm)
                     :snprintf(nb,sizeof(nb),"\t%.6g\n",h.score);
        out.append(nb,(size_t)nn);
    }
    return out;
}

struct DenseAccumulator {
    int mode = 0;
    int sort_hits = 1;
    size_t bound = 0;
    std::vector<DenseHit> all;
    std::vector<DenseHit> heap;
    DenseAccumulator(int sort_hits_,int max_out,uint64_t reserve_n):sort_hits(sort_hits_){
        if(max_out>0){
            mode=sort_hits?1:2;bound=(size_t)max_out;heap.reserve(bound);
        }else{
            mode=0;all.reserve((size_t)std::min<uint64_t>(reserve_n,1u<<20));
        }
    }
    void add(const DenseHit& h){
        if(mode==0){all.push_back(h);return;}
        bool (*better)(const DenseHit&,const DenseHit&)=(mode==1)?dense_better_score:dense_better_s1;
        // std::push_heap places the greatest element under heap_cmp at front();
        // using better(a,b) puts the WORST hit at front() so better incoming hits evict it.
        auto heap_cmp=[better](const DenseHit&a,const DenseHit&b){return better(a,b);};
        if(heap.size()<bound){
            heap.push_back(h);
            std::push_heap(heap.begin(),heap.end(),heap_cmp);
        }else if(bound&&better(h,heap.front())){
            std::pop_heap(heap.begin(),heap.end(),heap_cmp);
            heap.back()=h;
            std::push_heap(heap.begin(),heap.end(),heap_cmp);
        }
    }
    std::vector<HitLite> finish(){
        std::vector<DenseHit> v=(mode==0)?std::move(all):std::move(heap);
        bool (*better)(const DenseHit&,const DenseHit&)=(sort_hits)?dense_better_score:dense_better_s1;
        std::sort(v.begin(),v.end(),better);
        std::vector<HitLite> out;out.reserve(v.size());
        for(const DenseHit& h:v)out.push_back(HitLite{h.tid,h.score});
        return out;
    }
};

struct GpuPackStaging {
    int D=0;
    uint64_t cap_res=0;
    DevBuf d_feat[2],d_rscale[2],d_aa[2];
    PinnedBuf h_feat[2],h_rscale[2],h_aa[2];
    cudaStream_t stream[2]{};
    cudaEvent_t copy_done[2]{};
    bool slot_used[2]{false,false};
    static uint64_t device_bytes(uint64_t cap,int dim){return 2u*cap*((uint64_t)dim+sizeof(float)+1u);}
    void init(MemTracker* tr,uint64_t cap,int dim){
        if(!cap||dim<=0)throw std::runtime_error("invalid GPU packing staging size");
        D=dim;cap_res=cap;
        for(int z=0;z<2;z++){
            d_feat[z].tr=d_rscale[z].tr=d_aa[z].tr=tr;
            d_feat[z].reset((size_t)cap*(size_t)D);
            d_rscale[z].reset((size_t)cap*sizeof(float));
            d_aa[z].reset((size_t)cap);
            h_feat[z].reset((size_t)cap*(size_t)D);
            h_rscale[z].reset((size_t)cap*sizeof(float));
            h_aa[z].reset((size_t)cap);
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream[z],cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[z],cudaEventDisableTiming));
        }
    }
    ~GpuPackStaging(){
        for(int z=0;z<2;z++){
            if(stream[z]){(void)cudaStreamSynchronize(stream[z]);(void)cudaStreamDestroy(stream[z]);}
            if(copy_done[z])cudaEventDestroy(copy_done[z]);
        }
    }
    GpuPackStaging()=default;
    GpuPackStaging(const GpuPackStaging&)=delete;
    GpuPackStaging& operator=(const GpuPackStaging&)=delete;
    void wait_host_slot(int slot){
        if(slot_used[slot])CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
    }
    void enqueue_pack(int slot,uint64_t n,PackedResidue* out,MemTracker* tr){
        if(n>cap_res)throw std::runtime_error("GPU packing staging overflow");
        if(!n)return;
        cudaStream_t st=stream[slot];
        CUDA_CHECK(cudaMemcpyAsync(d_feat[slot].p,h_feat[slot].p,(size_t)n*(size_t)D,cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaMemcpyAsync(d_rscale[slot].p,h_rscale[slot].p,(size_t)n*sizeof(float),cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaMemcpyAsync(d_aa[slot].p,h_aa[slot].p,(size_t)n,cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaEventRecord(copy_done[slot],st));
        slot_used[slot]=true;
        if(tr)tr->h2d+=(uint64_t)n*((uint64_t)D+sizeof(float)+1u);
        const unsigned threads=256;
        uint64_t blocks=(n+threads-1)/threads;
        if(blocks>(uint64_t)std::numeric_limits<int>::max())throw std::runtime_error("packing kernel grid too large");
        pack_raw_residues_kernel<<<(unsigned)blocks,threads,0,st>>>(d_feat[slot].as<uint8_t>(),d_rscale[slot].as<float>(),d_aa[slot].as<uint8_t>(),D,n,out);
        CUDA_CHECK(cudaGetLastError());
    }
    void pack(uint64_t n,PackedResidue* out,MemTracker* tr){
        wait_host_slot(0);
        enqueue_pack(0,n,out,tr);
        CUDA_CHECK(cudaStreamSynchronize(stream[0]));
    }
    void synchronize(){
        for(int z=0;z<2;z++)if(stream[z])CUDA_CHECK(cudaStreamSynchronize(stream[z]));
    }
};

static void copy_pack_slice_parallel(const MmapDB& db,uint64_t res0,uint64_t n,GpuPackStaging& st,int slot,int max_threads=8){
    const int D=(int)db.hdr->dim;
    int nt=std::max(1,std::min(max_threads,(int)std::thread::hardware_concurrency()));
    nt=std::min<int>(nt,(int)std::min<uint64_t>(8,std::max<uint64_t>(1,n)));
    if(nt<=1||n<1024){
        std::memcpy(st.h_feat[slot].p,db.feat_u8+res0*(size_t)D,(size_t)n*(size_t)D);
        std::memcpy(st.h_rscale[slot].p,db.rscale_f32+res0,(size_t)n*sizeof(float));
        std::memcpy(st.h_aa[slot].p,db.aa_code+res0,(size_t)n);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)nt);
    for(int ti=0;ti<nt;ti++){
        uint64_t begin=n*(uint64_t)ti/(uint64_t)nt;
        uint64_t end=n*(uint64_t)(ti+1)/(uint64_t)nt;
        workers.emplace_back([&,begin,end](){
            if(end<=begin)return;
            std::memcpy((char*)st.h_feat[slot].p+begin*(size_t)D,db.feat_u8+(res0+begin)*(size_t)D,(size_t)(end-begin)*(size_t)D);
            std::memcpy((char*)st.h_rscale[slot].p+begin*sizeof(float),db.rscale_f32+res0+begin,(size_t)(end-begin)*sizeof(float));
            std::memcpy((char*)st.h_aa[slot].p+begin,db.aa_code+res0+begin,(size_t)(end-begin));
        });
    }
    for(std::thread& t:workers)t.join();
}

static void upload_pack_range(const MmapDB& db,uint64_t res0,uint64_t count,
                              GpuPackStaging& st,PackedResidue* out,MemTracker* tr,bool low_host_ram=false){
    const size_t D=(size_t)db.hdr->dim;
    int slice=0;
    for(uint64_t pos=0;pos<count;){
        uint64_t n=std::min<uint64_t>(st.cap_res,count-pos);
        const uint64_t g=res0+pos;
        const int slot=slice&1;
        st.wait_host_slot(slot);
        copy_pack_slice_parallel(db,g,n,st,slot,8);
        if(low_host_ram){
            db.f_feat.evict_range((size_t)g*D,(size_t)n*D);
            db.f_rscale.evict_range((size_t)g*sizeof(float),(size_t)n*sizeof(float));
            db.f_aa.evict_range((size_t)g,(size_t)n);
        }
        st.enqueue_pack(slot,n,out+pos,tr);
        pos+=n;slice++;
    }
    st.synchronize();
    if(low_host_ram){
        db.f_feat.evict_all();
        db.f_rscale.evict_all();
        db.f_aa.evict_all();
    }
}

struct GatherChunk {
    std::vector<uint32_t> tids;
    std::vector<uint64_t> local_off;
    uint64_t total_res=0;
};
static std::vector<GatherChunk> partition_gather_targets(const MmapDB& db,const std::vector<uint32_t>& sorted_unique_tids,uint64_t cap_res){
    if(!cap_res)throw std::runtime_error("zero target gather capacity");
    std::vector<GatherChunk> out;
    GatherChunk cur;
    for(uint32_t tid:sorted_unique_tids){
        if(tid>=db.hdr->n_doms)throw std::runtime_error("admitted target ID out of range");
        uint64_t L=(uint64_t)db.doms[tid].L;
        if(!L)continue;
        if(L>cap_res)throw std::runtime_error("target gather chunk cannot hold longest admitted target");
        if(cur.total_res&&cur.total_res+L>cap_res){
            out.push_back(std::move(cur));cur=GatherChunk();
        }
        cur.local_off.push_back(cur.total_res);
        cur.tids.push_back(tid);
        cur.total_res+=L;
    }
    if(!cur.tids.empty())out.push_back(std::move(cur));
    return out;
}
static int g_gather_threads=1;   // --gather-threads: host threads copying candidate residues into the staging slot (streaming mode)
static void gather_slice_host(const MmapDB& db,const GatherChunk& chunk,uint64_t start,uint64_t n,GpuPackStaging& st,int slot){
    const int D=(int)db.hdr->dim;
    const uint64_t end=start+n;
    auto work=[&](size_t i0,size_t i1)->uint64_t{
        uint64_t covered=0;
        for(size_t i=i0;i<i1;i++){
            uint32_t tid=chunk.tids[i];
            uint64_t ts=chunk.local_off[i],L=(uint64_t)db.doms[tid].L,te=ts+L;
            if(te<=start||ts>=end)continue;
            uint64_t os=std::max(ts,start),oe=std::min(te,end),cnt=oe-os;
            uint64_t src_res=db.doms[tid].res_off+(os-ts);
            uint64_t dst_res=os-start;
            std::memcpy((char*)st.h_feat[slot].p+dst_res*(size_t)D,db.feat_u8+src_res*(size_t)D,(size_t)cnt*(size_t)D);
            std::memcpy((char*)st.h_rscale[slot].p+dst_res*sizeof(float),db.rscale_f32+src_res,(size_t)cnt*sizeof(float));
            std::memcpy((char*)st.h_aa[slot].p+dst_res,db.aa_code+src_res,(size_t)cnt);
            covered=std::max(covered,dst_res+cnt);
        }
        return covered;
    };
    uint64_t covered=0;
    const size_t nt=chunk.tids.size();
    const int T=(int)std::min<size_t>((size_t)std::max(1,g_gather_threads),std::max<size_t>(1,nt/64));
    if(T<=1)covered=work(0,nt);
    else{
        std::vector<uint64_t> cov((size_t)T,0);std::vector<std::thread> th;
        for(int t=0;t<T;t++)th.emplace_back([&,t](){cov[(size_t)t]=work(nt*(size_t)t/(size_t)T,nt*(size_t)(t+1)/(size_t)T);});
        for(auto& x:th)x.join();
        for(uint64_t c:cov)covered=std::max(covered,c);
    }
    if(covered!=n)throw std::runtime_error("internal target gather did not cover the requested residue slice");
}
static void upload_pack_gather_chunk(const MmapDB& db,const GatherChunk& chunk,
                                     GpuPackStaging& st,PackedResidue* out,MemTracker* tr){
    int slice=0;
    for(uint64_t pos=0;pos<chunk.total_res;){
        uint64_t n=std::min<uint64_t>(st.cap_res,chunk.total_res-pos);
        int slot=slice&1;
        st.wait_host_slot(slot);
        gather_slice_host(db,chunk,pos,n,st,slot);
        st.enqueue_pack(slot,n,out+pos,tr);
        pos+=n;slice++;
    }
    st.synchronize();
}

struct Stage2Context {
    const PackedResidue* qpack=nullptr;
    const QProf* qprof=nullptr;
    PackedResidue* tpack=nullptr;
    void* frontier=nullptr;
    int frontier_stride=0;
    const float* aa_pair=nullptr;
    bool rev=false;
    bool int8_prec=true;
    int go_i16=0;
    int ge_i16=0;
    float sw_scale=0.0f;
    float cos_shift=0.0f;
    float gap_open=0.0f;
    float gap_extend=0.0f;
    float cos_scale=0.0f;
    int grid_ctas=1;
    int kernel_mode=1;
    bool v2_safe=false;
    int v2_suspect_threshold=32767;
    MemTracker* mem=nullptr;
    double* stage2_kernel_s=nullptr;
    double* fp32_replay_s=nullptr;
    uint64_t* v2_suspect_reruns=nullptr;
    uint64_t* v2_kernel_batches=nullptr;
};
struct Stage2Workspace {
    DevBuf d_jobs,d_results,d_tmp_jobs,d_tmp_results,d_work,d_indices,d_count;
    void init(MemTracker* tr){
        d_jobs.tr=d_results.tr=d_tmp_jobs.tr=d_tmp_results.tr=d_work.tr=d_indices.tr=d_count.tr=tr;
        d_work.reset(4);d_count.reset(4);
    }
    void ensure(size_t njobs){
        size_t jb=std::max<size_t>(njobs*sizeof(GpuJob),1),rb=std::max<size_t>(njobs*sizeof(SWResult),1);
        size_t ib=std::max<size_t>(njobs*sizeof(int),1);
        if(d_jobs.bytes<jb)d_jobs.reset(jb);
        if(d_results.bytes<rb)d_results.reset(rb);
        if(d_tmp_jobs.bytes<jb)d_tmp_jobs.reset(jb);
        if(d_tmp_results.bytes<rb)d_tmp_results.reset(rb);
        if(d_indices.bytes<ib)d_indices.reset(ib);
    }
    inline void reset_work(){CUDA_CHECK(cudaMemset(d_work.p,0,4));}
    std::vector<SWResult> run(const std::vector<GpuJob>& input,const Stage2Context& ctx){
        std::vector<SWResult> out;
        const size_t n=input.size();
        if(!n)return out;
        if(n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many Stage-2 jobs in one launch batch");
        const bool use_v2=ctx.int8_prec&&ctx.kernel_mode==2&&ctx.v2_safe;
        std::vector<GpuJob> ordered=input;
        for(size_t i=0;i<n;i++)ordered[i].pad0=(uint32_t)i;
        if(use_v2&&!ctx.rev){
            std::stable_sort(ordered.begin(),ordered.end(),[](const GpuJob&a,const GpuJob&b){
                if(a.qslot!=b.qslot)return a.qslot<b.qslot;
                if(a.tL!=b.tL)return a.tL>b.tL;
                if(a.qL!=b.qL)return a.qL>b.qL;
                if(a.tid!=b.tid)return a.tid<b.tid;
                return a.admission<b.admission;
            });
        }else{
            std::stable_sort(ordered.begin(),ordered.end(),[](const GpuJob&a,const GpuJob&b){
                uint64_t aw=(uint64_t)a.qL*(uint64_t)a.tL,bw=(uint64_t)b.qL*(uint64_t)b.tL;
                if(aw!=bw)return aw>bw;
                if(a.tL!=b.tL)return a.tL>b.tL;
                if(a.qL!=b.qL)return a.qL>b.qL;
                if(a.tid!=b.tid)return a.tid<b.tid;
                return a.admission<b.admission;
            });
        }
        std::vector<GpuJob> kernel_jobs;
        const GpuJob* launch_jobs=ordered.data();
        size_t kernel_n=n;
        if(use_v2&&!ctx.rev){
            kernel_jobs.reserve(n+64);
            size_t pos=0;
            while(pos<n){
                size_t end=pos+1;
                while(end<n&&ordered[end].qslot==ordered[pos].qslot)end++;
                for(size_t z=pos;z<end;z++)kernel_jobs.push_back(ordered[z]);
                if(((end-pos)&1u)!=0u){
                    GpuJob pad=ordered[end-1];
                    pad.pad1=1u;
                    kernel_jobs.push_back(pad);
                }
                pos=end;
            }
            kernel_n=kernel_jobs.size();
            launch_jobs=kernel_jobs.data();
        }
        if(kernel_n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many packed Stage-2 jobs in one launch batch");
        ensure(kernel_n);
        CUDA_CHECK(cudaMemset(d_results.p,0,kernel_n*sizeof(SWResult)));
        memcpy_h2d(d_jobs.p,launch_jobs,kernel_n*sizeof(GpuJob),ctx.mem);
        int nj=(int)kernel_n;
        std::vector<SWResult> phys(kernel_n);
        if(ctx.int8_prec){
            auto k0=std::chrono::steady_clock::now();
            if(use_v2){
                reset_work();
                int nwork=ctx.rev?nj:(nj+1)/2;
                sw_i16x2_mma_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,nwork,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<uint32_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                    ctx.sw_scale,ctx.cos_shift,ctx.v2_suspect_threshold,d_work.as<int>(),d_results.as<SWResult>());
                if(ctx.v2_kernel_batches)(*ctx.v2_kernel_batches)++;
            }else{
                sw_i16_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                    ctx.sw_scale,ctx.cos_shift,d_results.as<SWResult>());
            }
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));

            if(use_v2){
                std::vector<GpuJob> suspect_jobs;
                std::vector<int> suspect_pos;
                for(int i=0;i<nj;i++){
                    if((phys[i].flags&V2_SUSPECT_FLAG)!=0u&&(phys[i].flags&V2_REPLAY_FLAG)==0u){
                        suspect_pos.push_back(i);
                        suspect_jobs.push_back(launch_jobs[i]);
                    }
                }
                if(!suspect_jobs.empty()){
                    size_t sn=suspect_jobs.size();
                    CUDA_CHECK(cudaMemset(d_tmp_results.p,0,sn*sizeof(SWResult)));
                    memcpy_h2d(d_tmp_jobs.p,suspect_jobs.data(),sn*sizeof(GpuJob),ctx.mem);
                    sw_i16_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_tmp_jobs.as<GpuJob>(),(int)sn,ctx.qpack,ctx.qprof,ctx.tpack,0,
                        reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                        ctx.sw_scale,ctx.cos_shift,d_tmp_results.as<SWResult>());
                    CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<SWResult> sr(sn);
                    memcpy_d2h(sr.data(),d_tmp_results.p,sn*sizeof(SWResult));
                    for(size_t z=0;z<sn;z++)phys[suspect_pos[z]]=sr[z];
                    if(ctx.v2_suspect_reruns)*ctx.v2_suspect_reruns+=(uint64_t)sn;
                }
                memcpy_h2d(d_results.p,phys.data(),kernel_n*sizeof(SWResult),ctx.mem);
            }
            auto k1=std::chrono::steady_clock::now();
            if(ctx.stage2_kernel_s)*ctx.stage2_kernel_s+=std::chrono::duration<double>(k1-k0).count();

            CUDA_CHECK(cudaMemset(d_count.p,0,4));
            int threads=256,blocks=(nj+threads-1)/threads;
            compact_flagged_kernel<<<blocks,threads>>>(d_results.as<SWResult>(),nj,d_indices.as<int>(),d_count.as<int>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            int replay_n=0;
            memcpy_d2h(&replay_n,d_count.p,sizeof(int));
            if(replay_n>0){
                reset_work();
                sw_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),replay_n,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,0,
                    ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,d_indices.as<int>(),d_work.as<int>(),d_results.as<SWResult>());
                CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            }
            auto k2=std::chrono::steady_clock::now();
            if(ctx.fp32_replay_s)*ctx.fp32_replay_s+=std::chrono::duration<double>(k2-k1).count();
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));
        }else{
            auto k0=std::chrono::steady_clock::now();
            reset_work();
            sw_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,ctx.qpack,ctx.qprof,ctx.tpack,0,
                reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,0,
                ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,nullptr,d_work.as<int>(),d_results.as<SWResult>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            auto k1=std::chrono::steady_clock::now();
            if(ctx.stage2_kernel_s)*ctx.stage2_kernel_s+=std::chrono::duration<double>(k1-k0).count();
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));
        }
        out.assign(n,SWResult{});
        for(size_t i=0;i<kernel_n;i++){
            if(launch_jobs[i].pad1!=0u)continue;
            uint32_t orig=launch_jobs[i].pad0;
            if(orig<n)out[orig]=phys[i];
        }
        return out;
    }
};

struct ChunkedJobs {
    std::vector<std::vector<GpuJob>> jobs;
    std::vector<std::vector<uint32_t>> orig;
};
static ChunkedJobs map_jobs_to_gather_chunks(const std::vector<GpuJob>& jobs,const std::vector<GatherChunk>& chunks){
    std::unordered_map<uint32_t,std::pair<uint32_t,uint64_t>> loc;
    for(uint32_t ci=0;ci<chunks.size();ci++){
        for(size_t i=0;i<chunks[ci].tids.size();i++)loc.emplace(chunks[ci].tids[i],std::make_pair(ci,chunks[ci].local_off[i]));
    }
    ChunkedJobs out;out.jobs.resize(chunks.size());out.orig.resize(chunks.size());
    for(uint32_t ji=0;ji<jobs.size();ji++){
        auto it=loc.find(jobs[ji].tid);
        if(it==loc.end())throw std::runtime_error("admitted target missing from gather partition");
        GpuJob j=jobs[ji];
        j.block=it->second.first;
        j.t_res_off=it->second.second;
        uint32_t ci=it->second.first;
        out.jobs[ci].push_back(j);
        out.orig[ci].push_back(ji);
    }
    return out;
}
static std::vector<SWResult> execute_stage2_jobs(const std::vector<GpuJob>& jobs,const MmapDB& tdb,bool resident,
                                                 uint64_t chunk_cap_res,GpuPackStaging& packst,
                                                 Stage2Workspace& ws,const Stage2Context& ctx,uint64_t& gather_chunks){
    if(jobs.empty())return {};
    if(resident)return ws.run(jobs,ctx);
    std::vector<uint32_t> unique_tids;unique_tids.reserve(jobs.size());
    for(const GpuJob& j:jobs)unique_tids.push_back(j.tid);
    std::sort(unique_tids.begin(),unique_tids.end());
    unique_tids.erase(std::unique(unique_tids.begin(),unique_tids.end()),unique_tids.end());
    std::vector<GatherChunk> chunks=partition_gather_targets(tdb,unique_tids,chunk_cap_res);
    ChunkedJobs cj=map_jobs_to_gather_chunks(jobs,chunks);
    std::vector<SWResult> out(jobs.size());
    for(size_t ci=0;ci<chunks.size();ci++){
        upload_pack_gather_chunk(tdb,chunks[ci],packst,ctx.tpack,ctx.mem);
        std::vector<SWResult> sub=ws.run(cj.jobs[ci],ctx);
        for(size_t pos=0;pos<sub.size();pos++)out[cj.orig[ci][pos]]=sub[pos];
        gather_chunks++;
    }
    return out;
}

static void build_query_ca_batch(const MmapDB& qdb,const std::vector<uint32_t>& qids,size_t q0,size_t qn,
                                 const std::vector<uint64_t>& qres_off,std::vector<float>& qca,std::vector<float>& qnorm){
    uint64_t total=0;
    for(size_t z=0;z<qn;z++)total+=qdb.doms[qids[q0+z]].L;
    qca.assign((size_t)total*3u,0.0f);
    qnorm.assign((size_t)total,std::numeric_limits<float>::infinity());
    for(size_t z=0;z<qn;z++){
        uint32_t qid=qids[q0+z];
        const DomRec& dr=qdb.doms[qid];
        int L=(int)dr.L;
        size_t dst=(size_t)qres_off[z]*3u;
        const float* src=qdb.ca_soa+(size_t)dr.res_off*3u;
        std::memcpy(qca.data()+dst,src,(size_t)L*3u*sizeof(float));
        std::vector<int> cnt((size_t)L,0);
        for(int a=0;a<L;a++){
            float xa=qca[dst+(size_t)a],ya=qca[dst+(size_t)L+(size_t)a],za=qca[dst+(size_t)2u*L+(size_t)a];
            for(int b=a+1;b<L;b++){
                float dx=xa-qca[dst+(size_t)b],dy=ya-qca[dst+(size_t)L+(size_t)b],dz=za-qca[dst+(size_t)2u*L+(size_t)b];
                float d2=dx*dx+dy*dy+dz*dz;
                if(d2<225.0f){
                    float d=sqrtf(d2);
                    if(d<15.0f){cnt[(size_t)a]++;cnt[(size_t)b]++;}
                }
            }
        }
        for(int a=0;a<L;a++)if(cnt[(size_t)a])qnorm[qres_off[z]+(size_t)a]=1.0f/(float)cnt[(size_t)a];
    }
}

struct CaStream {
    uint64_t cap_res=0;
    PinnedBuf h_ca;
    void init(uint64_t cap){
        cap_res=cap;
        h_ca.reset((size_t)std::max<uint64_t>(cap*3u*sizeof(float),1u));
    }
    void upload_gather(const MmapDB& db,const GatherChunk& chunk,float* dst,MemTracker* tr,bool low_host_ram){
        if(chunk.total_res>cap_res)throw std::runtime_error("CA gather chunk capacity exceeded");
        float* h=h_ca.as<float>();
        auto cp=[&](size_t i0,size_t i1){
            for(size_t i=i0;i<i1;i++){
                uint32_t tid=chunk.tids[i];
                const DomRec& dr=db.doms[tid];
                std::memcpy(h+(size_t)chunk.local_off[i]*3u,db.ca_soa+(size_t)dr.res_off*3u,(size_t)dr.L*3u*sizeof(float));
            }
        };
        const size_t nt=chunk.tids.size();
        const int T=(int)std::min<size_t>((size_t)std::max(1,g_gather_threads),std::max<size_t>(1,nt/64));
        if(T<=1)cp(0,nt);
        else{std::vector<std::thread> th;for(int t=0;t<T;t++)th.emplace_back([&,t](){cp(nt*(size_t)t/(size_t)T,nt*(size_t)(t+1)/(size_t)T);});for(auto& x:th)x.join();}
        size_t bytes=(size_t)chunk.total_res*3u*sizeof(float);
        memcpy_h2d(dst,h,bytes,tr);
        if(low_host_ram){
            for(size_t i=0;i<chunk.tids.size();i++){
                uint32_t tid=chunk.tids[i];
                const DomRec& dr=db.doms[tid];
                db.f_ca.evict_range((size_t)dr.res_off*3u*sizeof(float),(size_t)dr.L*3u*sizeof(float));
            }
        }
    }
};

struct Rescore3DWorkspace {
    DevBuf d_jobs,d_scores,d_traceoff,d_pathoff,d_info,d_pathlen,d_path,d_trace,d_out,d_tm;
    int maxL=0,nwarps=0;
    size_t tm_stride=0;
    void init(MemTracker* tr,int maxL_,int nwarps_){
        maxL=std::max(1,maxL_);
        nwarps=std::max(1,nwarps_);
        tm_stride=(size_t)(7u*(uint64_t)maxL*sizeof(float)+2u*(uint64_t)maxL*sizeof(int));
        tm_stride=(tm_stride+15u)&~size_t(15u);
        d_jobs.tr=d_scores.tr=d_traceoff.tr=d_pathoff.tr=d_info.tr=d_pathlen.tr=d_path.tr=d_trace.tr=d_out.tr=d_tm.tr=tr;
        d_tm.reset(tm_stride*(size_t)nwarps);
    }
    void ensure_jobs(size_t n){
        size_t jb=std::max<size_t>(n*sizeof(GpuJob),1),sb=std::max<size_t>(n*sizeof(float),1);
        size_t ob=std::max<size_t>(n*sizeof(uint64_t),1),ib=std::max<size_t>(n*sizeof(TraceInfo),1);
        size_t pb=std::max<size_t>(n*sizeof(uint32_t),1),rb=std::max<size_t>(n*sizeof(Rescore3DResult),1);
        if(d_jobs.bytes<jb)d_jobs.reset(jb);
        if(d_scores.bytes<sb)d_scores.reset(sb);
        if(d_traceoff.bytes<ob)d_traceoff.reset(ob);
        if(d_pathoff.bytes<ob)d_pathoff.reset(ob);
        if(d_info.bytes<ib)d_info.reset(ib);
        if(d_pathlen.bytes<pb)d_pathlen.reset(pb);
        if(d_out.bytes<rb)d_out.reset(rb);
    }
    void ensure_trace_path(size_t trace_bytes,size_t path_bytes){
        trace_bytes=std::max<size_t>(trace_bytes,1);
        path_bytes=std::max<size_t>(path_bytes,1);
        if(d_trace.bytes<trace_bytes)d_trace.reset(trace_bytes);
        if(d_path.bytes<path_bytes)d_path.reset(path_bytes);
    }
};

struct Rescore3DContext {
    const MmapDB* tdb=nullptr;
    const PackedResidue* qpack=nullptr;
    const QProf* qprof=nullptr;
    const float* qca=nullptr;
    const float* qnorm=nullptr;
    PackedResidue* tpack=nullptr;
    float* tca=nullptr;
    bool resident=false;
    uint64_t chunk_cap_res=0;
    GpuPackStaging* packst=nullptr;
    CaStream* cast=nullptr;
    const float* aa_pair=nullptr;
    void* frontier=nullptr;
    int frontier_stride=0;
    bool int8_prec=true;
    bool tm_fast1=false;
    int go_i16=0,ge_i16=0;
    float sw_scale=0.0f,cos_shift=0.0f,gap_open=0.0f,gap_extend=0.0f,cos_scale=0.0f;
    int grid_ctas=1;
    uint64_t trace_budget_bytes=0;
    MemTracker* mem=nullptr;
    Rescore3DWorkspace* ws=nullptr;
    bool low_host_ram=false;
};

static inline uint64_t rescore_pair_bytes(const GpuJob& j){
    uint64_t row_words=((uint64_t)j.tL+7u)>>3;
    uint64_t trace=(uint64_t)j.qL*row_words*sizeof(uint32_t);
    uint64_t path=(uint64_t)std::min(j.qL,j.tL)*sizeof(uint32_t);
    return trace+path;
}

static std::vector<Rescore3DResult> process_rescore3d_chunk(const std::vector<GpuJob>& jobs,const std::vector<float>& scores,
                                                            const Rescore3DContext& ctx){
    const size_t n=jobs.size();
    if(!n)return {};
    if(n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many 3D jobs in one wave");
    std::vector<uint64_t> traceoff(n),pathoff(n);
    uint64_t trace_words=0,path_entries=0;
    for(size_t i=0;i<n;i++){
        const GpuJob& j=jobs[i];
        traceoff[i]=trace_words;
        pathoff[i]=path_entries;
        trace_words+=(uint64_t)j.qL*(((uint64_t)j.tL+7u)>>3);
        path_entries+=(uint64_t)std::min(j.qL,j.tL);
    }
    uint64_t trace_bytes=trace_words*sizeof(uint32_t),path_bytes=path_entries*sizeof(uint32_t);
    if(trace_bytes+path_bytes>ctx.trace_budget_bytes)
        throw std::runtime_error("3D wave exceeds trace arena budget");
    Rescore3DWorkspace& ws=*ctx.ws;
    ws.ensure_jobs(n);
    ws.ensure_trace_path((size_t)trace_bytes,(size_t)path_bytes);
    memcpy_h2d(ws.d_jobs.p,jobs.data(),n*sizeof(GpuJob),ctx.mem);
    memcpy_h2d(ws.d_scores.p,scores.data(),n*sizeof(float),ctx.mem);
    memcpy_h2d(ws.d_traceoff.p,traceoff.data(),n*sizeof(uint64_t),ctx.mem);
    memcpy_h2d(ws.d_pathoff.p,pathoff.data(),n*sizeof(uint64_t),ctx.mem);
    if(trace_bytes)CUDA_CHECK(cudaMemset(ws.d_trace.p,0,(size_t)trace_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());auto pf0=std::chrono::steady_clock::now();
    if(ctx.int8_prec){
        sw_trace_i16_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.go_i16,ctx.ge_i16,ctx.sw_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>());
        CUDA_CHECK(cudaGetLastError());
        sw_trace_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>(),1);
        CUDA_CHECK(cudaGetLastError());
    }else{
        sw_trace_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>(),0);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());auto pf1=std::chrono::steady_clock::now();g_t3_tracesw+=std::chrono::duration<double>(pf1-pf0).count();
    int threads=256,blocks=(int)((n+threads-1)/threads);
    traceback3d_kernel<<<blocks,threads>>>(ws.d_jobs.as<GpuJob>(),(int)n,ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),
        ws.d_info.as<TraceInfo>(),ws.d_path.as<uint32_t>(),ws.d_pathoff.as<uint64_t>(),ws.d_pathlen.as<uint32_t>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());auto pf2=std::chrono::steady_clock::now();g_t3_traceback+=std::chrono::duration<double>(pf2-pf1).count();
    metrics3d_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ws.d_scores.as<float>(),
        ws.d_path.as<uint32_t>(),ws.d_pathoff.as<uint64_t>(),ws.d_pathlen.as<uint32_t>(),ctx.qca,ctx.tca,ctx.qnorm,
        ctx.tm_fast1?1:0,ws.maxL,ws.d_tm.as<uint8_t>(),ws.tm_stride,ws.d_out.as<Rescore3DResult>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    {auto pf3=std::chrono::steady_clock::now();g_t3_metrics+=std::chrono::duration<double>(pf3-pf2).count();}
    std::vector<Rescore3DResult> out(n);
    memcpy_d2h(out.data(),ws.d_out.p,n*sizeof(Rescore3DResult));
    return out;
}

static void execute_rescore3d_jobs(const std::vector<GpuJob>& jobs,const std::vector<float>& scores,
                                   Rescore3DContext& cxi,std::vector<Rescore3DResult>& out){
    const size_t n=jobs.size();
    out.assign(n,Rescore3DResult{});
    if(!n)return;
    Rescore3DContext& ctx=cxi;
    if(ctx.trace_budget_bytes==0){
        size_t free_b=0,total_b=0;
        CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
        uint64_t cap=(total_b>=100ull*1024ull*1024ull*1024ull)?(16ull<<30):(2ull<<30);
        uint64_t budget=(uint64_t)(free_b/3u);
        ctx.trace_budget_bytes=std::max<uint64_t>(256ull<<20,std::min<uint64_t>(cap,budget));
    }
    size_t pos=0;
    while(pos<n){
        uint64_t bytes=0;
        size_t end=pos;
        while(end<n){
            uint64_t need=rescore_pair_bytes(jobs[end]);
            if(need>ctx.trace_budget_bytes)throw std::runtime_error("single 3D pair exceeds trace arena budget");
            if(end>pos&&bytes+need>ctx.trace_budget_bytes)break;
            bytes+=need;
            end++;
        }
        size_t wn=end-pos;
        if(ctx.resident){
            std::vector<GpuJob> sub(jobs.begin()+pos,jobs.begin()+end);
            std::vector<float> ss(scores.begin()+pos,scores.begin()+end);
            std::vector<Rescore3DResult> rr=process_rescore3d_chunk(sub,ss,ctx);
            for(size_t z=0;z<wn;z++)out[pos+z]=rr[z];
        }else{
            std::vector<uint32_t> unique_tids;
            unique_tids.reserve(wn);
            for(size_t z=pos;z<end;z++)unique_tids.push_back(jobs[z].tid);
            std::sort(unique_tids.begin(),unique_tids.end());
            unique_tids.erase(std::unique(unique_tids.begin(),unique_tids.end()),unique_tids.end());
            std::vector<GatherChunk> chunks=partition_gather_targets(*ctx.tdb,unique_tids,ctx.chunk_cap_res);
            std::vector<GpuJob> wave_jobs(jobs.begin()+pos,jobs.begin()+end);
            ChunkedJobs cj=map_jobs_to_gather_chunks(wave_jobs,chunks);
            for(size_t ci=0;ci<chunks.size();ci++){
                upload_pack_gather_chunk(*ctx.tdb,chunks[ci],*ctx.packst,ctx.tpack,ctx.mem);
                ctx.cast->upload_gather(*ctx.tdb,chunks[ci],ctx.tca,ctx.mem,ctx.low_host_ram);
                std::vector<float> ss;
                ss.reserve(cj.jobs[ci].size());
                for(uint32_t orig:cj.orig[ci])ss.push_back(scores[pos+(size_t)orig]);
                std::vector<Rescore3DResult> rr=process_rescore3d_chunk(cj.jobs[ci],ss,ctx);
                for(size_t z=0;z<rr.size();z++)out[pos+(size_t)cj.orig[ci][z]]=rr[z];
            }
        }
        pos=end;
    }
}

static void rescore3d_hit_batch(std::vector<std::vector<HitLite>>& batch_hits,
                                const std::vector<uint64_t>& qoff,const std::vector<int>& qlens,
                                const MmapDB& tdb,Rescore3DContext& ctx,uint64_t& pairs3d,bool gate=false){
    std::vector<GpuJob> jobs;
    std::vector<float> scores;
    std::vector<std::pair<int,int>> loc;
    for(size_t z=0;z<batch_hits.size();z++){
        for(size_t hi=0;hi<batch_hits[z].size();hi++){
            HitLite& h=batch_hits[z][hi];
            if(h.tid>=tdb.hdr->n_doms)continue;
            if(!(h.score>0.0f)){
                if(!(gate&&h.score<0.0f))h.score=0.0f;
                h.lddt=0.0f;h.tm=0.0f;
                continue;
            }
            const DomRec& dr=tdb.doms[h.tid];
            if(!dr.L){h.score=0.0f;h.lddt=0.0f;h.tm=0.0f;continue;}
            GpuJob j{};
            j.tid=h.tid;
            j.qslot=(uint32_t)z;
            j.admission=(uint32_t)hi;
            j.qL=(uint32_t)qlens[z];
            j.tL=dr.L;
            j.q_res_off=qoff[z];
            j.t_res_off=dr.res_off;
            jobs.push_back(j);
            scores.push_back(h.score);
            loc.push_back(std::make_pair((int)z,(int)hi));
        }
    }
    std::vector<Rescore3DResult> rr;
    execute_rescore3d_jobs(jobs,scores,ctx,rr);
    for(size_t i=0;i<rr.size();i++){
        HitLite& h=batch_hits[(size_t)loc[i].first][(size_t)loc[i].second];
        h.score=rr[i].score;
        h.lddt=rr[i].lddt;
        h.tm=rr[i].tm;
        if(rr[i].path_len)pairs3d++;
    }
}

static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale);
// Rescoring gate (as the CPU engine): stat < thresh -> no 3D rescoring, score = rejected tail (negative, ordered by fwd)
static inline float gate_stat(float s,int n,int m,int mode){
    if(mode==1)return s/std::sqrt((float)n);
    if(mode==2)return s/std::sqrt((float)std::min(n,m));
    return s;
}
static inline float rejected_tail_score(float F){float fp=(F>0.0f)?F:0.0f;return std::min(-1e-7f,-1.0f/(1.0f+0.01f*fp));}

struct PrunedRevOutput {
    std::vector<HitLite> hits;
    uint64_t evaluated=0;
    uint64_t pruned=0;
};
static inline bool certified_better(const HitLite& a,const HitLite& b){
    if(a.score!=b.score)return a.score>b.score;
    return a.tid<b.tid;
}
struct PrunedRevBatchOutput {
    std::vector<std::vector<HitLite>> hits;
    uint64_t evaluated=0,pruned=0;
};
struct PrunedCand {
    uint32_t tid;
    uint32_t tL;
    uint64_t t_res_off;
    float fwd;
};
static PrunedRevBatchOutput finish_pruned_rev_batch(int b,const std::vector<int>& qlens,const std::vector<uint64_t>& qoff,
                                                    std::vector<std::vector<PrunedCand>>& orders,
                                                    const MmapDB& tdb,bool resident,
                                                    uint64_t chunk_cap_res,GpuPackStaging& packst,
                                                    Stage2Workspace& ws,const Stage2Context& ctx,uint64_t& gather_chunks,
                                                    int max_out,float inv_sw_scale,
                                                    uint64_t& total_cells,uint64_t& replay_cells,uint64_t& fp32_fallbacks){
    PrunedRevBatchOutput out;
    out.hits.resize((size_t)b);
    if(max_out<=0)throw std::runtime_error("--prune-rev requires --max-out > 0");
    const size_t m=(size_t)max_out;
    std::vector<size_t> pos((size_t)b,0);
    std::vector<std::vector<HitLite>> certified((size_t)b);
    for(int z=0;z<b;z++){
        std::sort(orders[(size_t)z].begin(),orders[(size_t)z].end(),[](const PrunedCand&a,const PrunedCand&b_){
            if(a.fwd!=b_.fwd)return a.fwd>b_.fwd;
            return a.tid<b_.tid;
        });
    }
    const size_t first_wave=std::max<size_t>(m*2u,2048u);
    const size_t next_wave=std::max<size_t>(m*4u,4096u);
    int iter=0;
    for(;;){
        std::vector<GpuJob> evaljobs;
        const size_t wlim=(iter==0)?first_wave:next_wave;
        for(int z=0;z<b;z++){
            auto& ord=orders[(size_t)z];
            auto& cert=certified[(size_t)z];
            bool has_m=cert.size()>=m;
            HitLite mth{};
            if(has_m){
                if(cert.size()>m){
                    std::nth_element(cert.begin(),cert.begin()+(ptrdiff_t)m,cert.end(),certified_better);
                    cert.resize(m);
                }
                std::sort(cert.begin(),cert.end(),certified_better);
                mth=cert[m-1];
            }
            size_t taken=0;
            while(pos[(size_t)z]<ord.size()&&taken<wlim){
                const PrunedCand& c=ord[pos[(size_t)z]];
                if(has_m){
                    bool can_beat=(c.fwd>mth.score)||(c.fwd==mth.score&&c.tid<mth.tid);
                    if(!can_beat)break;
                }
                GpuJob j{};j.tid=c.tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)pos[(size_t)z];
                j.qL=(uint32_t)qlens[(size_t)z];j.tL=c.tL;j.block=0;
                j.q_res_off=qoff[(size_t)z];j.t_res_off=c.t_res_off;
                evaljobs.push_back(j);
                pos[(size_t)z]++;taken++;
            }
        }
        if(evaljobs.empty())break;
        std::vector<SWResult> rrs=execute_stage2_jobs(evaljobs,tdb,resident,chunk_cap_res,packst,ws,ctx,gather_chunks);
        for(size_t e=0;e<evaljobs.size();e++){
            SWResult r=decode_stage2_result(rrs[e],ctx.int8_prec,true,inv_sw_scale);
            const GpuJob& j=evaljobs[e];
            total_cells+=(uint64_t)j.qL*j.tL*2u;
            if(ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)j.qL*j.tL*2u;}
            certified[(size_t)j.qslot].push_back(HitLite{j.tid,r.score});
        }
        iter++;
    }
    for(int z=0;z<b;z++){
        out.evaluated+=(uint64_t)pos[(size_t)z];
        out.pruned+=(uint64_t)(orders[(size_t)z].size()-pos[(size_t)z]);
        auto& cert=certified[(size_t)z];
        std::sort(cert.begin(),cert.end(),certified_better);
        if(cert.size()>m)cert.resize(m);
        out.hits[(size_t)z]=std::move(cert);
    }
    return out;
}

static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale){
    if(int8_prec&&(r.flags&1u)==0){
        int F=(int)r.fwd_i16-(int)SW_ZERO;
        int R=(int)r.rev_i16-(int)SW_ZERO;
        float fw=float(F)*inv_sw_scale;
        float rv=float(R)*inv_sw_scale;
        r.fwd=fw;
        r.rev=rv;
        r.score=rev?(float(F-R)*inv_sw_scale):fw;
    }
    return r;
}
struct QueryBoundStats {
    double max_scale_norm=0.0;
    double max_off=0.0;
    int max_delta=0;
};
static QueryBoundStats compute_query_bound_stats(const std::vector<PackedResidue>& qpack,
                                                  const std::vector<QProf>& qprof,
                                                  const std::vector<float>& aa_pair,
                                                  float sw_scale,float cos_shift){
    QueryBoundStats out;
    const size_t n=std::min(qpack.size(),qprof.size());
    for(size_t i=0;i<n;i++){
        int sumsq=0;
        for(int k=0;k<55;k++){int v=(int)qpack[i].feat[k];sumsq+=v*v;}
        double sn=std::fabs((double)qprof[i].qscl)*std::sqrt((double)sumsq);
        if(sn>out.max_scale_norm)out.max_scale_norm=sn;
        int ad=std::abs((int)qprof[i].delta);if(ad>out.max_delta)out.max_delta=ad;
        int qa=(int)qprof[i].aa;qa=qa<20?qa:19;
        for(int ta=0;ta<21;ta++){
            float aa=aa_pair[(size_t)qa*21u+(size_t)ta];
            float off=sw_scale*((aa+cos_shift)+qprof[i].bf);
            double ao=std::fabs((double)off);
            if(ao>out.max_off)out.max_off=ao;
        }
    }
    return out;
}
static double scan_target_scale_norm_host(const MmapDB& db,int max_threads){
    const uint64_t n=db.hdr->total_res;
    const int D=(int)db.hdr->dim;
    if(!n)return 0.0;
    int nt=std::max(1,std::min(max_threads,(int)std::thread::hardware_concurrency()));
    nt=std::min(nt,(int)std::min<uint64_t>(16,n));
    std::vector<double> local((size_t)nt,0.0);
    std::vector<std::thread> workers;
    for(int ti=0;ti<nt;ti++){
        uint64_t begin=n*(uint64_t)ti/(uint64_t)nt;
        uint64_t end=n*(uint64_t)(ti+1)/(uint64_t)nt;
        workers.emplace_back([&,ti,begin,end](){
            double best=0.0;
            for(uint64_t r=begin;r<end;r++){
                const uint8_t* src=db.feat_u8+r*(size_t)D;
                int sumsq=0;
                for(int k=0;k<D;k++){int v=(int)src[k]-Q_INT8_MAX;sumsq+=v*v;}
                double sn=std::fabs((double)db.rscale_f32[r])*std::sqrt((double)sumsq);
                if(sn>best)best=sn;
            }
            local[(size_t)ti]=best;
        });
    }
    for(std::thread& t:workers)t.join();
    double best=0.0;for(double x:local)best=std::max(best,x);
    return best;
}

static uint64_t max_query_batch_residues(const MmapDB& qdb,const std::vector<uint32_t>& qids,int batch_cap){
    uint64_t best=0;
    for(size_t q0=0;q0<qids.size();q0+=(size_t)batch_cap){
        size_t n=std::min<size_t>((size_t)batch_cap,qids.size()-q0);
        uint64_t sum=0;
        for(size_t i=0;i<n;i++)sum+=qdb.doms[qids[q0+i]].L;
        best=std::max(best,sum);
    }
    return best;
}


struct RescoreModeOptions {
    std::string q_input,t_prefix,in_prefix,out_prefix,out_tsv="none",timing_json,prec="int8";
    int top_k=10000,max_out=0,gpu=0,batch_q=64;
    bool tm_fast1=false,comp_bias=false,low_host_ram=false;
    float cos_scale=55.0f,cos_shift=-20.0f,aa_weight=1.4f,comp_bias_scale=1.0f;
    float gap_open=21.0f,gap_extend=2.1f,csls=0.0f;
};

static void print_rescore3d_usage(std::ostream& os){
    os<<"Usage:\n  sw_fast_0p_gpu rescore3d <qdb> <tdb> <in_csr_prefix> <out_prefix>\n"
      <<"    [--top-k K] [--max-out M] [--tm-fast1] [--prec int8|fp32]\n"
      <<"    [--cos-scale X] [--cos-shift X] [--aa-weight W] [--comp-bias] [--comp-bias-scale X]\n"
      <<"    [--gap-open X] [--gap-extend X] [--csls 0.0] [--gpu D] [--batch-q B]\n"
      <<"    [--low-host-ram] [--timing-json PATH] [--out-tsv PATH|none]\n";
}

static bool parse_rescore3d_options(int argc,char**argv,RescoreModeOptions& o,int& rc){
    if(argc<6){print_rescore3d_usage(std::cerr);rc=1;return false;}
    o.q_input=argv[2];o.t_prefix=argv[3];o.in_prefix=argv[4];o.out_prefix=argv[5];
    for(int a=6;a<argc;a++){
        std::string arg=argv[a];
        auto nf=[&](float& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_float_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        auto ni=[&](int& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_int_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        if(arg=="--top-k"){if(!ni(o.top_k,"--top-k"))return false;}
        else if(arg=="--max-out"){if(!ni(o.max_out,"--max-out"))return false;}
        else if(arg=="--tm-fast1")o.tm_fast1=true;
        else if(arg=="--prec"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --prec\n";rc=1;return false;}o.prec=argv[++a];}
        else if(arg=="--cos-scale"){if(!nf(o.cos_scale,"--cos-scale"))return false;}
        else if(arg=="--cos-shift"){if(!nf(o.cos_shift,"--cos-shift"))return false;}
        else if(arg=="--aa-weight"){if(!nf(o.aa_weight,"--aa-weight"))return false;}
        else if(arg=="--comp-bias")o.comp_bias=true;
        else if(arg=="--comp-bias-scale"){if(!nf(o.comp_bias_scale,"--comp-bias-scale"))return false;}
        else if(arg=="--gap-open"){if(!nf(o.gap_open,"--gap-open"))return false;}
        else if(arg=="--gap-extend"){if(!nf(o.gap_extend,"--gap-extend"))return false;}
        else if(arg=="--csls"){if(!nf(o.csls,"--csls"))return false;}
        else if(arg=="--gpu"){if(!ni(o.gpu,"--gpu"))return false;}
        else if(arg=="--batch-q"){if(!ni(o.batch_q,"--batch-q"))return false;}
        else if(arg=="--low-host-ram")o.low_host_ram=true;
        else if(arg=="--timing-json"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --timing-json\n";rc=1;return false;}o.timing_json=argv[++a];}
        else if(arg=="--out-tsv"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --out-tsv\n";rc=1;return false;}o.out_tsv=argv[++a];}
        else{std::cerr<<"Unknown rescore3d arg: "<<arg<<"\n";rc=1;return false;}
    }
    if(o.top_k<0){std::cerr<<"ERROR: --top-k must be >= 0\n";rc=1;return false;}
    if(o.max_out<0){std::cerr<<"ERROR: --max-out must be >= 0\n";rc=1;return false;}
    if(o.prec!="int8"&&o.prec!="fp32"){std::cerr<<"ERROR: --prec must be int8 or fp32\n";rc=1;return false;}
    if(!std::isfinite(o.csls)||o.csls!=0.0f){std::cerr<<"ERROR: csls = 0.0 strictly enforced (got "<<o.csls<<")\n";rc=1;return false;}
    if(!std::isfinite(o.cos_scale)||!std::isfinite(o.cos_shift)||!std::isfinite(o.aa_weight)||!std::isfinite(o.comp_bias_scale)||
       !std::isfinite(o.gap_open)||!std::isfinite(o.gap_extend)||o.gap_extend<=0.0f||o.gap_open<0.0f){
        std::cerr<<"ERROR: invalid finite scoring parameters\n";rc=1;return false;
    }
    if(o.batch_q<=0){std::cerr<<"ERROR: --batch-q must be positive\n";rc=1;return false;}
    return true;
}

static std::string read_text_file(const std::string& path){
    std::ifstream f(path,std::ios::binary);
    if(!f.good())throw std::runtime_error("Cannot open "+path);
    std::ostringstream ss;ss<<f.rdbuf();
    return ss.str();
}
static bool json_has_token(const std::string& js,const std::string& token){return js.find(token)!=std::string::npos;}
static uint64_t json_u64(const std::string& js,const std::string& key,uint64_t fallback){
    size_t p=js.find("\""+key+"\"");
    if(p==std::string::npos)return fallback;
    p=js.find(':',p);
    if(p==std::string::npos)return fallback;
    p++;
    while(p<js.size()&&(js[p]==' '||js[p]=='\t'||js[p]=='\n'))p++;
    return std::strtoull(js.c_str()+p,nullptr,10);
}

struct InputEdgeStream {
    FILE* fp=nullptr;
    bool pipe=false;
    std::string path;
    InputEdgeStream()=default;
    InputEdgeStream(const InputEdgeStream&)=delete;
    InputEdgeStream& operator=(const InputEdgeStream&)=delete;
    ~InputEdgeStream(){close();}
    static std::string shell_quote(const std::string& x){
        std::string out="'";
        for(char c:x){if(c=='\'')out+="'\\''";else out.push_back(c);}
        out+="'";
        return out;
    }
    void open(const std::string& raw_path){
        path=raw_path;
        if(::access(raw_path.c_str(),R_OK)==0){
            fp=fopen(raw_path.c_str(),"rb");
            pipe=false;
        }else{
            std::string z=raw_path+".zst";
            if(::access(z.c_str(),R_OK)==0){
                std::string cmd="zstd -dc -- "+shell_quote(z);
                fp=popen(cmd.c_str(),"r");
                pipe=true;
                path=z;
            }
        }
        if(!fp)throw std::runtime_error("Cannot open "+raw_path+" or "+raw_path+".zst");
    }
    void read_exact(void* dst,size_t bytes,const char* what){
        if(bytes&&fread(dst,1,bytes,fp)!=bytes)throw std::runtime_error(std::string("truncated input stream for ")+what);
    }
    void skip_exact(size_t bytes,const char* what){
        char buf[1<<16];
        while(bytes){
            size_t n=std::min(bytes,sizeof(buf));
            read_exact(buf,n,what);
            bytes-=n;
        }
    }
    int close(){
        if(!fp)return 0;
        FILE* x=fp;fp=nullptr;
        return pipe?pclose(x):fclose(x);
    }
};

struct Csr3DWriter {
    std::string prefix;
    FILE *fq=nullptr,*fo=nullptr,*ft=nullptr,*fs=nullptr,*fl=nullptr,*fm=nullptr;
    std::vector<char> bq,bo,bt,bs,bl,bm;
    std::vector<uint32_t> tid_tmp;
    std::vector<float> xtmp,ltmp,mtmp;
    uint64_t n_queries=0,total_edges=0;
    Csr3DWriter()=default;
    Csr3DWriter(const Csr3DWriter&)=delete;
    Csr3DWriter& operator=(const Csr3DWriter&)=delete;
    ~Csr3DWriter(){if(fq)fclose(fq);if(fo)fclose(fo);if(ft)fclose(ft);if(fs)fclose(fs);if(fl)fclose(fl);if(fm)fclose(fm);}
    static void unlink_tmps(const std::string& p){
        const char* ext[]={".qids.u32",".offsets.u64",".tids.u32",".scores3d.f32",".lddt.f32",".tm.f32",".csr3d.json"};
        for(const char* e:ext)(void)::unlink((p+e+".tmp").c_str());
    }
    FILE* open_one(const std::string& final_path,std::vector<char>& buf,size_t bufsz){
        FILE* f=fopen((final_path+".tmp").c_str(),"wb");
        if(!f)throw std::runtime_error("Cannot write "+final_path+".tmp");
        buf.resize(bufsz);setvbuf(f,buf.data(),_IOFBF,buf.size());
        return f;
    }
    void open(const std::string& p){
        prefix=p;
        unlink_tmps(p);
        fq=open_one(p+".qids.u32",bq,1<<20);
        fo=open_one(p+".offsets.u64",bo,1<<20);
        ft=open_one(p+".tids.u32",bt,4<<20);
        fs=open_one(p+".scores3d.f32",bs,4<<20);
        fl=open_one(p+".lddt.f32",bl,4<<20);
        fm=open_one(p+".tm.f32",bm,4<<20);
        uint64_t zero=0;
        if(fwrite(&zero,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    void write_query(uint32_t qid,const std::vector<HitLite>& hits){
        size_t ne=hits.size();
        tid_tmp.resize(ne);xtmp.resize(ne);ltmp.resize(ne);mtmp.resize(ne);
        for(size_t i=0;i<ne;i++){tid_tmp[i]=hits[i].tid;xtmp[i]=hits[i].score;ltmp[i]=hits[i].lddt;mtmp[i]=hits[i].tm;}
        if(fwrite(&qid,sizeof(uint32_t),1,fq)!=1)throw std::runtime_error("short write on qids.u32");
        if(ne){
            if(fwrite(tid_tmp.data(),sizeof(uint32_t),ne,ft)!=ne)throw std::runtime_error("short write on tids.u32");
            if(fwrite(xtmp.data(),sizeof(float),ne,fs)!=ne)throw std::runtime_error("short write on scores3d.f32");
            if(fwrite(ltmp.data(),sizeof(float),ne,fl)!=ne)throw std::runtime_error("short write on lddt.f32");
            if(fwrite(mtmp.data(),sizeof(float),ne,fm)!=ne)throw std::runtime_error("short write on tm.f32");
        }
        total_edges+=ne;n_queries++;
        if(fwrite(&total_edges,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    static void close_one(FILE*& f,const char* nm){
        FILE* x=f;f=nullptr;
        if(!x)return;
        if(fflush(x)!=0){fclose(x);throw std::runtime_error(std::string("fflush failed on ")+nm);}
        if(::fdatasync(fileno(x))!=0){fclose(x);throw std::runtime_error(std::string("fdatasync failed on ")+nm);}
        if(fclose(x)!=0)throw std::runtime_error(std::string("failed to close ")+nm);
    }
    static void publish_one(const std::string& final_path){
        std::string tmp=final_path+".tmp";
        if(::rename(tmp.c_str(),final_path.c_str())!=0)throw std::runtime_error("failed to atomically publish "+final_path);
    }
    void close_and_write_meta(const RescoreModeOptions& opt,uint32_t n_targets){
        close_one(fq,"qids.u32");close_one(fo,"offsets.u64");close_one(ft,"tids.u32");
        close_one(fs,"scores3d.f32");close_one(fl,"lddt.f32");close_one(fm,"tm.f32");
        (void)::unlink((prefix+".csr3d.json").c_str());
        publish_one(prefix+".qids.u32");publish_one(prefix+".offsets.u64");publish_one(prefix+".tids.u32");
        publish_one(prefix+".scores3d.f32");publish_one(prefix+".lddt.f32");publish_one(prefix+".tm.f32");
        std::string tmp=prefix+".csr3d.json.tmp",fin=prefix+".csr3d.json";
        std::ostringstream mf;
        mf<<std::setprecision(9)
          <<"{\n  \"format\": \"0p_csr3d_f32_v1\",\n  \"complete\": true,\n  \"endian\": \"little\",\n"
          <<"  \"dtypes\": {\"qids\": \"uint32\", \"offsets\": \"uint64\", \"tids\": \"uint32\", \"scores3d\": \"float32\", \"lddt\": \"float32\", \"tm\": \"float32\"},\n"
          <<"  \"n_queries\": "<<n_queries<<",\n  \"total_edges\": "<<total_edges<<",\n  \"n_targets\": "<<n_targets<<",\n"
          <<"  \"input_csr\": \""<<json_escape(opt.in_prefix)+"\",\n  \"q_input\": \""<<json_escape(opt.q_input)+"\",\n  \"t_prefix\": \""<<json_escape(opt.t_prefix)+"\",\n"
          <<"  \"top_k\": "<<opt.top_k<<",\n  \"max_out\": "<<opt.max_out<<",\n  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n"
          <<"  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
          <<"  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n  \"aa_weight\": "<<opt.aa_weight<<",\n"
          <<"  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n"
          <<"  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
          <<"  \"files\": {\n"
          <<"    \"qids.u32\": "<<(n_queries*sizeof(uint32_t))<<",\n"
          <<"    \"offsets.u64\": "<<((n_queries+1u)*sizeof(uint64_t))<<",\n"
          <<"    \"tids.u32\": "<<(total_edges*sizeof(uint32_t))<<",\n"
          <<"    \"scores3d.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"lddt.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"tm.f32\": "<<(total_edges*sizeof(float))<<"\n"
          <<"  }\n}\n";
        std::string payload=mf.str();
        FILE* jf=fopen(tmp.c_str(),"wb");
        if(!jf)throw std::runtime_error("Cannot write "+tmp);
        if(fwrite(payload.data(),1,payload.size(),jf)!=payload.size()||fflush(jf)!=0||::fdatasync(fileno(jf))!=0||fclose(jf)!=0)
            throw std::runtime_error("failed to write/sync "+tmp);
        if(::rename(tmp.c_str(),fin.c_str())!=0)throw std::runtime_error("failed to atomically publish "+fin);
    }
};

static int run_rescore3d_mode(int argc,char**argv){
    auto t0=std::chrono::steady_clock::now();
    RescoreModeOptions opt;int prc=0;
    if(!parse_rescore3d_options(argc,argv,opt,prc))return prc;
    try{
        if(opt.in_prefix==opt.out_prefix)throw std::runtime_error("in_csr_prefix and out_prefix must differ");
        {
            struct stat st_in{},st_out{};
            if(::stat((opt.in_prefix+".qids.u32").c_str(),&st_in)==0&&::stat((opt.out_prefix+".qids.u32").c_str(),&st_out)==0&&
               st_in.st_dev==st_out.st_dev&&st_in.st_ino==st_out.st_ino){
                throw std::runtime_error("in_csr_prefix and out_prefix resolve to the same files");
            }
        }
        if(opt.prec=="int8"){
            double sw_scale_d=16.0/(double)opt.gap_extend;
            double gs=std::round((double)opt.gap_open*sw_scale_d);
            if(!std::isfinite(gs)||gs<0.0||gs>3980.0)throw std::runtime_error("scaled gap_open exceeds int16 Farrar range (use --prec fp32)");
            double max_bias=opt.comp_bias?(2.0*std::fabs((double)opt.comp_bias_scale)*(5.3*(double)opt.aa_weight)+2.0):0.0;
            double max_cell_scaled=(1.05*std::fabs((double)opt.cos_scale)+std::fabs((double)opt.cos_shift)+11.0*(double)opt.aa_weight+max_bias)*sw_scale_d;
            if(!std::isfinite(max_cell_scaled)||max_cell_scaled>32700.0)throw std::runtime_error("scaled per-cell score exceeds int16 range (use --prec fp32)");
        }
        std::string manifest=read_text_file(opt.in_prefix+".csr.json");
        if(!json_has_token(manifest,"\"format\": \"0p_csr_f32_v1\""))throw std::runtime_error("input manifest is not 0p_csr_f32_v1");
        if(!json_has_token(manifest,"\"complete\": true"))throw std::runtime_error("input CSR manifest is incomplete");
        if(!json_has_token(manifest,"\"endian\": \"little\""))throw std::runtime_error("input CSR endian is not little");
        if(!json_has_token(manifest,"\"rev\": true"))throw std::runtime_error("input CSR manifest must have rev=true for --rescore3d");
        const bool input_sorted=!json_has_token(manifest,"\"sort_hits\": 0");
        MmapDB qdb,tdb;
        if(!qdb.open(opt.q_input,false,true))return 1;
        if(!tdb.open(opt.t_prefix,false,true))return 1;
        if(qdb.hdr->dim!=tdb.hdr->dim)throw std::runtime_error("query/target feature dimensions differ");
        if(qdb.hdr->max_L>65535u||tdb.hdr->max_L>65535u)throw std::runtime_error("max_L exceeds 16-bit path index limit (65535)");
        MmapFile fqids,foff;
        if(!fqids.open_map(opt.in_prefix+".qids.u32"))return 1;
        if(!foff.open_map(opt.in_prefix+".offsets.u64"))return 1;
        if(fqids.size%sizeof(uint32_t)||foff.size%sizeof(uint64_t)||foff.size<sizeof(uint64_t))throw std::runtime_error("corrupt CSR qids/offsets file sizes");
        size_t nq=fqids.size/sizeof(uint32_t);
        if(foff.size!=(nq+1u)*sizeof(uint64_t))throw std::runtime_error("CSR offsets length does not equal n_queries+1");
        uint64_t manifest_nq=json_u64(manifest,"n_queries",nq);
        if(manifest_nq!=nq)throw std::runtime_error("CSR manifest n_queries does not match qids.u32");
        std::vector<uint32_t> row_qid(nq);
        std::vector<uint64_t> row_off(nq+1u);
        if(nq)std::memcpy(row_qid.data(),fqids.data,nq*sizeof(uint32_t));
        std::memcpy(row_off.data(),foff.data,(nq+1u)*sizeof(uint64_t));
        if(row_off[0]!=0)throw std::runtime_error("CSR offsets[0] must be 0");
        uint64_t manifest_edges=json_u64(manifest,"total_edges",row_off.back());
        if(row_off.back()!=manifest_edges)throw std::runtime_error("CSR offsets.back() does not match manifest total_edges");
        for(size_t i=0;i<nq;i++){
            if(row_qid[i]>=qdb.hdr->n_doms)throw std::runtime_error("CSR qid out of query DB range");
            if(row_off[i]>row_off[i+1])throw std::runtime_error("CSR offsets are not monotonic");
        }
        InputEdgeStream tids_in,scores_in;
        tids_in.open(opt.in_prefix+".tids.u32");
        scores_in.open(opt.in_prefix+".scores.f32");
        int b62_to_fs[21];for(int i=0;i<20;i++){char c=B62_ORDER[i];int f=20;for(int j=0;j<20;j++)if(FS_ORDER[j]==c){f=j;break;}b62_to_fs[i]=f;}b62_to_fs[20]=20;
        short subM[21][21];double pBack[21];build_stock_submat((double)opt.aa_weight,subM,pBack);
        std::vector<float> aa_pair(21*21,0.0f);for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=opt.aa_weight*B62[a][b];
        CUDA_CHECK(cudaSetDevice(opt.gpu));
        cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        size_t free_b=0,total_b=0;CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
        MemTracker mem;
        const float sw_scale=16.0f/opt.gap_extend;
        const int go_i16=(int)(int16_t)std::lrintf(opt.gap_open*sw_scale),ge_i16=(int)(int16_t)std::lrintf(opt.gap_extend*sw_scale);
        int max_blocks_per_sm=0;
        if(opt.prec=="int8")CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16_kernel,WARPS_PER_CTA*32,0));
        else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_f32_kernel,WARPS_PER_CTA*32,0));
        const int grid_ctas=std::min(2048,std::max(1,prop.multiProcessorCount)*std::max(1,max_blocks_per_sm)),nwarps=grid_ctas*WARPS_PER_CTA;
        const int frontier_stride=(int)tdb.hdr->max_L+1;
        const uint64_t frontier_bytes=(uint64_t)nwarps*(uint64_t)frontier_stride*4u*sizeof(float);
        int batch_cap=std::min<int>(opt.batch_q,std::max<size_t>(nq,1u));
        uint64_t max_qres=0;
        for(size_t q0=0;q0<nq;q0+=(size_t)batch_cap){
            uint64_t sum=0;
            for(size_t z=q0;z<std::min(nq,q0+(size_t)batch_cap);z++)sum+=qdb.doms[row_qid[z]].L;
            max_qres=std::max(max_qres,sum);
        }
        const uint64_t packed_bytes=(uint64_t)tdb.hdr->total_res*sizeof(PackedResidue);
        const uint64_t ca_bytes=(uint64_t)tdb.hdr->total_res*3u*sizeof(float);
        const uint64_t target_bytes=packed_bytes+ca_bytes;
        const uint64_t bytes_per_res=(uint64_t)sizeof(PackedResidue)+3u*sizeof(float);
        uint64_t slice_cap_res=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,tdb.hdr->total_res));
        uint64_t max_len=std::max(qdb.hdr->max_L,tdb.hdr->max_L);
        uint64_t tm_stride=((max_len*9u*4u)+15u)&~15ull;
        uint64_t fixed_est=frontier_bytes+max_qres*(sizeof(PackedResidue)+sizeof(QProf)+4u*sizeof(float))+aa_pair.size()*sizeof(float)+GpuPackStaging::device_bytes(slice_cap_res,(int)tdb.hdr->dim)+(uint64_t)nwarps*tm_stride;
        const uint64_t headroom=512ull<<20;
        bool resident=(fixed_est+target_bytes+headroom<=free_b);
        uint64_t longest_bytes=(uint64_t)tdb.hdr->max_L*bytes_per_res;
        uint64_t block_budget=std::min<uint64_t>(256ull<<20,std::max<uint64_t>(longest_bytes,free_b/8u));
        if(target_bytes)block_budget=std::min(block_budget,target_bytes);
        if(!resident){
            if(fixed_est+headroom>=free_b)throw std::runtime_error("insufficient VRAM for fixed rescore3d allocations");
            block_budget=std::min(block_budget,free_b-fixed_est-headroom);
        }
        if(block_budget<longest_bytes)throw std::runtime_error("target block budget cannot hold longest target");
        uint64_t chunk_cap_res=std::max<uint64_t>(1,block_budget/bytes_per_res);
        if(chunk_cap_res<(uint64_t)tdb.hdr->max_L)throw std::runtime_error("target block budget cannot hold longest target");
        slice_cap_res=std::min(slice_cap_res,resident?std::max<uint64_t>(1,tdb.hdr->total_res):chunk_cap_res);
        DevBuf d_tpack(&mem),d_tca(&mem),d_aapair(&mem),d_frontier(&mem),d_qpack(&mem),d_qprof(&mem),d_qca(&mem),d_qnorm(&mem);
        d_tpack.reset((size_t)std::max<uint64_t>(resident?packed_bytes:chunk_cap_res*sizeof(PackedResidue),1));
        d_tca.reset((size_t)std::max<uint64_t>(resident?ca_bytes:chunk_cap_res*3u*sizeof(float),1));
        d_aapair.reset(aa_pair.size()*sizeof(float));memcpy_h2d(d_aapair.p,aa_pair.data(),aa_pair.size()*sizeof(float),&mem);
        d_frontier.reset((size_t)frontier_bytes);
        d_qpack.reset((size_t)std::max<uint64_t>(max_qres*sizeof(PackedResidue),1));
        d_qprof.reset((size_t)std::max<uint64_t>(max_qres*sizeof(QProf),1));
        d_qca.reset((size_t)std::max<uint64_t>(max_qres*3u*sizeof(float),1));
        d_qnorm.reset((size_t)std::max<uint64_t>(max_qres*sizeof(float),1));
        GpuPackStaging packst;packst.init(&mem,slice_cap_res,(int)tdb.hdr->dim);
        if(resident&&tdb.hdr->total_res){
            upload_pack_range(tdb,0,tdb.hdr->total_res,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
            if(opt.low_host_ram){
                const size_t ca_chunk=64ull<<20;
                for(size_t off=0;off<(size_t)ca_bytes;off+=ca_chunk){
                    size_t n=std::min(ca_chunk,(size_t)ca_bytes-off);
                    memcpy_h2d((char*)d_tca.p+off,(const char*)tdb.ca_soa+off,n,&mem);
                    tdb.f_ca.evict_range(off,n);
                }
                tdb.f_ca.evict_all();
            }else{
                memcpy_h2d(d_tca.p,tdb.ca_soa,(size_t)ca_bytes,&mem);
            }
        }
        Rescore3DWorkspace r3ws;r3ws.init(&mem,(int)max_len,nwarps);
        CaStream cast;cast.init(resident?1:chunk_cap_res);
        Rescore3DContext r3ctx;
        r3ctx.tdb=&tdb;r3ctx.qpack=d_qpack.as<PackedResidue>();r3ctx.qprof=d_qprof.as<QProf>();
        r3ctx.qca=d_qca.as<float>();r3ctx.qnorm=d_qnorm.as<float>();r3ctx.tpack=d_tpack.as<PackedResidue>();r3ctx.tca=d_tca.as<float>();
        r3ctx.resident=resident;r3ctx.chunk_cap_res=chunk_cap_res;r3ctx.packst=&packst;r3ctx.cast=&cast;
        r3ctx.aa_pair=d_aapair.as<float>();r3ctx.frontier=d_frontier.p;r3ctx.frontier_stride=frontier_stride;
        r3ctx.int8_prec=(opt.prec=="int8");r3ctx.tm_fast1=opt.tm_fast1;
        r3ctx.go_i16=go_i16;r3ctx.ge_i16=ge_i16;r3ctx.sw_scale=sw_scale;r3ctx.cos_shift=opt.cos_shift;
        r3ctx.gap_open=opt.gap_open;r3ctx.gap_extend=opt.gap_extend;r3ctx.cos_scale=opt.cos_scale;
        r3ctx.grid_ctas=grid_ctas;r3ctx.mem=&mem;r3ctx.ws=&r3ws;r3ctx.low_host_ram=opt.low_host_ram;
        OutputWriter tsv;
        bool write_tsv=!(opt.out_tsv.empty()||opt.out_tsv=="none"||opt.out_tsv=="/dev/null");
        if(write_tsv)tsv.open(opt.out_tsv);
        Csr3DWriter outwr;outwr.open(opt.out_prefix);
        uint64_t pairs3d=0,total_input_edges=row_off.back(),total_output_edges=0;
        double stage3_s=0.0;
        auto cmp=[](const HitLite&a,const HitLite&b){return(a.score!=b.score)?(a.score>b.score):(a.tid<b.tid);};
        for(size_t qb=0;qb<nq;qb+=(size_t)batch_cap){
            size_t b=std::min(nq-qb,(size_t)batch_cap);
            std::vector<uint32_t> qids;
            std::vector<std::vector<HitLite>> groups(b);
            for(size_t z=0;z<b;z++){
                size_t row=qb+z;
                uint32_t qid=row_qid[row];
                qids.push_back(qid);
                uint64_t len=row_off[row+1]-row_off[row];
                uint64_t take=(opt.top_k==0)?len:std::min<uint64_t>((uint64_t)opt.top_k,len);
                if(input_sorted||take==len){
                    std::vector<uint32_t> tv((size_t)take);
                    std::vector<float> sv((size_t)take);
                    if(take){
                        tids_in.read_exact(tv.data(),(size_t)take*sizeof(uint32_t),"tids.u32");
                        scores_in.read_exact(sv.data(),(size_t)take*sizeof(float),"scores.f32");
                    }
                    uint64_t skip=len-take;
                    if(skip){
                        tids_in.skip_exact((size_t)skip*sizeof(uint32_t),"tids.u32");
                        scores_in.skip_exact((size_t)skip*sizeof(float),"scores.f32");
                    }
                    groups[z].reserve((size_t)take);
                    for(size_t k=0;k<(size_t)take;k++)if(tv[k]<tdb.hdr->n_doms)groups[z].push_back(HitLite{tv[k],std::isfinite(sv[k])?sv[k]:0.0f,0.0f,0.0f});
                }else{
                    std::vector<uint32_t> tv((size_t)len);
                    std::vector<float> sv((size_t)len);
                    if(len){
                        tids_in.read_exact(tv.data(),(size_t)len*sizeof(uint32_t),"tids.u32");
                        scores_in.read_exact(sv.data(),(size_t)len*sizeof(float),"scores.f32");
                    }
                    groups[z].reserve((size_t)len);
                    for(size_t k=0;k<(size_t)len;k++)if(tv[k]<tdb.hdr->n_doms)groups[z].push_back(HitLite{tv[k],std::isfinite(sv[k])?sv[k]:0.0f,0.0f,0.0f});
                    if(take<groups[z].size()){
                        std::nth_element(groups[z].begin(),groups[z].begin()+(ptrdiff_t)take,groups[z].end(),cmp);
                        groups[z].resize((size_t)take);
                    }
                    std::sort(groups[z].begin(),groups[z].end(),cmp);
                }
            }
            std::vector<PackedResidue> qph;std::vector<QProf> qpr;std::vector<uint64_t> qoff;std::vector<int> qlens;
            build_query_batch(qdb,qids,0,b,opt.cos_scale,sw_scale,opt.comp_bias,false,subM,pBack,opt.comp_bias_scale,b62_to_fs,qph,qpr,qoff,qlens);
            if(!qph.empty())memcpy_h2d(d_qpack.p,qph.data(),qph.size()*sizeof(PackedResidue),&mem);
            if(!qpr.empty())memcpy_h2d(d_qprof.p,qpr.data(),qpr.size()*sizeof(QProf),&mem);
            std::vector<float> qca_host,qnorm_host;
            build_query_ca_batch(qdb,qids,0,b,qoff,qca_host,qnorm_host);
            if(!qca_host.empty())memcpy_h2d(d_qca.p,qca_host.data(),qca_host.size()*sizeof(float),&mem);
            if(!qnorm_host.empty())memcpy_h2d(d_qnorm.p,qnorm_host.data(),qnorm_host.size()*sizeof(float),&mem);
            auto r0=std::chrono::steady_clock::now();
            rescore3d_hit_batch(groups,qoff,qlens,tdb,r3ctx,pairs3d);
            auto r1=std::chrono::steady_clock::now();
            stage3_s+=std::chrono::duration<double>(r1-r0).count();
            for(size_t z=0;z<b;z++){
                std::vector<HitLite>& hv=groups[z];
                std::sort(hv.begin(),hv.end(),cmp);
                if(opt.max_out>0&&hv.size()>(size_t)opt.max_out)hv.resize((size_t)opt.max_out);
                total_output_edges+=hv.size();
                outwr.write_query(qids[z],hv);
                if(write_tsv)tsv.write(format_hit_group_tsv(qdb,qids[z],tdb,hv,true));
            }
        }
        int ct=tids_in.close();
        int cs=scores_in.close();
        if(ct!=0||cs!=0)throw std::runtime_error("zstd decoder failed while reading input CSR");
        tsv.close();
        outwr.close_and_write_meta(opt,tdb.hdr->n_doms);
        if(!opt.timing_json.empty()){
            auto t1=std::chrono::steady_clock::now();
            std::ofstream jf(opt.timing_json);
            if(!jf){std::cerr<<"ERROR: cannot open timing json '"<<opt.timing_json<<"'\n";return 1;}
            jf<<std::setprecision(9)
              <<"{\n  \"mode\": \"gpu_rescore3d\",\n  \"n_queries\": "<<nq<<",\n  \"input_edges\": "<<total_input_edges<<",\n"
              <<"  \"output_edges\": "<<total_output_edges<<",\n  \"pairs3d\": "<<pairs3d<<",\n  \"stage3_s\": "<<stage3_s<<",\n"
              <<"  \"total_s\": "<<std::chrono::duration<double>(t1-t0).count()<<",\n  \"gpu_name\": \""<<prop.name<<"\",\n"
              <<"  \"residency_mode\": \""<<(resident?"resident":"streaming")<<"\",\n  \"top_k\": "<<opt.top_k<<",\n  \"max_out\": "<<opt.max_out<<",\n"
              <<"  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
              <<"  \"peak_device_bytes\": "<<mem.peak<<",\n  \"h2d_bytes\": "<<mem.h2d<<"\n}\n";
            jf.flush();
            if(!jf){std::cerr<<"ERROR: failed writing timing json '"<<opt.timing_json<<"'\n";return 1;}
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}

static int run_search(int argc,char** argv){
    auto t_cli_start=std::chrono::steady_clock::now();Options opt;int prc=0;
    if(!parse_options(argc,argv,opt,prc))return prc;
    g_gather_threads=std::max(1,opt.gather_threads);
    const bool q_is_db=(::access((opt.q_input+".meta").c_str(),R_OK)==0);
    const bool dense_stage1_free=(opt.dense&&opt.sort_hits==1);
    const bool need_tier0=!dense_stage1_free;
    MmapDB tdb,qdb_sep;
    if(!tdb.open(opt.t_prefix,need_tier0,opt.rescore3d))return 1;
    if(q_is_db){
        if(!qdb_sep.open(opt.q_input,need_tier0,opt.rescore3d))return 1;
        if(qdb_sep.hdr->dim!=tdb.hdr->dim||qdb_sep.hdr->tier0_dim!=tdb.hdr->tier0_dim){std::cerr<<"ERROR: query DB dims do not match target DB dims\n";return 1;}
    }
    const MmapDB& qdb=q_is_db?qdb_sep:tdb;
    auto t_mmap_done=std::chrono::steady_clock::now();
    int b62_to_fs[21];for(int i=0;i<20;i++){char c=B62_ORDER[i];int f=20;for(int j=0;j<20;j++)if(FS_ORDER[j]==c){f=j;break;}b62_to_fs[i]=f;}b62_to_fs[20]=20;
    short subM[21][21];double pBack[21];build_stock_submat((double)opt.aa_weight,subM,pBack);
    std::vector<float> aa_pair(21*21,0.0f);for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=opt.aa_weight*B62[a][b];
    std::vector<uint32_t> qids;std::vector<int> self_tids;
    if(q_is_db){
        int excl=opt.exclude_name.empty()?-1:tdb.find_name(opt.exclude_name.data(),opt.exclude_name.size());
        for(uint32_t qi=0;qi<qdb.hdr->n_doms;qi++)if(qdb.doms[qi].L>0){qids.push_back(qi);self_tids.push_back(opt.no_exclude_self?-1:(excl>=0?excl:tdb.find_name(qdb.dom_name(qi),qdb.doms[qi].name_len)));}
    }else{
        std::ifstream fq(opt.q_input);if(!fq.good()){std::cerr<<"Cannot open "<<opt.q_input<<"\n";return 1;}std::string qn;
        int excl=opt.exclude_name.empty()?-1:tdb.find_name(opt.exclude_name.data(),opt.exclude_name.size());
        while(fq>>qn){int qid=tdb.find_name(qn.data(),qn.size());if(qid>=0&&tdb.doms[qid].L>0){qids.push_back((uint32_t)qid);self_tids.push_back(opt.no_exclude_self?-1:(excl>=0?excl:qid));}}
    }
    // --cands-tsv "query<TAB>target": replaces Stage 1; queries and their order come from the file
    std::unordered_map<uint32_t,std::vector<uint32_t>> cands_map;
    if(!opt.cands_tsv.empty()){
        qids.clear();self_tids.clear();
        std::ifstream ft(opt.cands_tsv);if(!ft.good()){std::cerr<<"Cannot open "<<opt.cands_tsv<<"\n";return 1;}
        std::string line;size_t mx=0,nbad=0;
        while(std::getline(ft,line)){
            size_t t1=line.find('\t');if(t1==std::string::npos)continue;size_t t2=line.find('\t',t1+1);
            int qid=q_is_db?qdb.find_name(line.data(),t1):tdb.find_name(line.data(),t1);
            size_t tl=(t2==std::string::npos)?(line.size()-t1-1):(t2-t1-1);
            int tid=tdb.find_name(line.data()+t1+1,tl);
            if(qid<0||tid<0||qdb.doms[qid].L==0||tdb.doms[tid].L==0){nbad++;continue;}
            auto it=cands_map.find((uint32_t)qid);
            if(it==cands_map.end()){
                qids.push_back((uint32_t)qid);
                self_tids.push_back(opt.no_exclude_self?-1:(q_is_db?tdb.find_name(qdb.dom_name(qid),qdb.doms[qid].name_len):qid));
                it=cands_map.emplace((uint32_t)qid,std::vector<uint32_t>()).first;
            }
            it->second.push_back((uint32_t)tid);mx=std::max(mx,it->second.size());
        }
        if((int)mx>opt.topk){std::cerr<<"ERROR: --cands-tsv list longer than --topk ("<<mx<<")\n";return 1;}
        std::cerr<<"cands-tsv: "<<qids.size()<<" queries, max list "<<mx<<", skipped lines "<<nbad<<"\n";
    }
    if(opt.num_shards>1){
        std::vector<uint32_t> shard_qids;std::vector<int> shard_self;
        for(size_t ord=0;ord<qids.size();ord++){
            if((int)(ord%(size_t)opt.num_shards)==opt.shard_id){
                shard_qids.push_back(qids[ord]);shard_self.push_back(self_tids[ord]);
            }
        }
        qids=std::move(shard_qids);self_tids=std::move(shard_self);
    }
    const int Q_cnt=(int)qids.size(),D=(int)tdb.hdr->dim,D0=(int)tdb.hdr->tier0_dim;
    const float sw_scale=16.0f/opt.gap_extend,inv_sw_scale=1.0f/sw_scale;
    const int go_i16=(int)(int16_t)std::lrintf(opt.gap_open*sw_scale),ge_i16=(int)(int16_t)std::lrintf(opt.gap_extend*sw_scale);
    cublasHandle_t blas=nullptr;
    try{
        const bool write_tsv=!(opt.out_path=="none"||opt.out_path=="/dev/null");
        OutputWriter outwr;if(write_tsv)outwr.open(opt.out_path);
        BinaryCsrWriter binwr;if(!opt.out_bin_prefix.empty())binwr.open(opt.out_bin_prefix,opt.low_host_ram,opt.rescore3d);
        CUDA_CHECK(cudaSetDevice(opt.gpu));cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasCreate failed");
        size_t free_b=0,total_b=0;CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));MemTracker mem;

        int batch_cap=std::min(opt.batch_q,std::max(1,Q_cnt));
        if(opt.dense)batch_cap=std::min(batch_cap,64);
        if(opt.dense&&!dense_stage1_free)batch_cap=1;
        const uint64_t max_tile_product=(uint64_t)std::numeric_limits<int>::max()/2u;
        if((uint64_t)batch_cap>max_tile_product)throw std::runtime_error("--batch-q exceeds supported segmented-sort range");
        uint64_t tile_cap_by_batch=max_tile_product/(uint64_t)batch_cap;
        if(!tile_cap_by_batch)throw std::runtime_error("--batch-q leaves no valid target tile rows");
        uint32_t tile_cap32=(uint32_t)std::min<uint64_t>(tile_cap_by_batch,(uint64_t)std::numeric_limits<int>::max());
        int max_tile_domains=(int)std::min<uint32_t>(std::min<uint32_t>(32768u,std::max<uint32_t>(1u,tdb.hdr->n_doms)),tile_cap32);
        if(max_tile_domains<=0)throw std::runtime_error("invalid target tile row count");

        int Ksel=0;
        if(!opt.dense){
            if(opt.stage1_thresh_set){
                if(opt.low_host_ram&&opt.stage1_max_k==0&&tdb.hdr->n_alignable>100000u){
                    throw std::runtime_error("--low-host-ram with --stage1-thresh on >100k targets requires --stage1-max-k > 0");
                }
                if(opt.stage1_max_k>0)Ksel=std::min(std::max(opt.stage1_max_k,opt.stage1_min_k),(int)tdb.hdr->n_alignable);
                else Ksel=(int)tdb.hdr->n_alignable;
            }else if(opt.topk>0){
                Ksel=std::min(opt.topk,(int)tdb.hdr->n_alignable);
            }
        }
        const uint64_t tier0_bytes=(uint64_t)tdb.hdr->n_doms*(uint64_t)D0*sizeof(uint16_t);
        const uint64_t packed_bytes=(uint64_t)tdb.hdr->total_res*sizeof(PackedResidue);
        const uint64_t ca_bytes=opt.rescore3d?(uint64_t)tdb.hdr->total_res*3u*sizeof(float):0;
        const uint64_t target_res_bytes=packed_bytes+ca_bytes;
        const uint64_t target_bytes_per_res=(uint64_t)sizeof(PackedResidue)+(opt.rescore3d?3u*sizeof(float):0u);
        int resolved_kernel=1;
        if(opt.kernel=="v2"||(opt.kernel=="auto"&&prop.major>=8))resolved_kernel=2;
        if(opt.kernel=="v1")resolved_kernel=1;
        if(resolved_kernel==2&&prop.major<8)throw std::runtime_error("--kernel v2 requires compute capability 8.0 or newer");
        int max_blocks_per_sm=0;
        if(opt.prec=="int8"){
            if(resolved_kernel==2)CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16x2_mma_kernel,WARPS_PER_CTA*32,0));
            else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16_kernel,WARPS_PER_CTA*32,0));
        }else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_f32_kernel,WARPS_PER_CTA*32,0));
        const int grid_ctas=std::min(2048,std::max(1,prop.multiProcessorCount)*std::max(1,max_blocks_per_sm)),nwarps=grid_ctas*WARPS_PER_CTA;
        const int frontier_stride=(int)tdb.hdr->max_L+1;
        const uint64_t frontier_bytes=(uint64_t)nwarps*(uint64_t)frontier_stride*4u*sizeof(float);
        const uint64_t max_qres=max_query_batch_residues(qdb,qids,batch_cap);
        const uint64_t query_dev_bytes=max_qres*(sizeof(PackedResidue)+sizeof(QProf)+(opt.rescore3d?4u*sizeof(float):0u));
        const uint64_t rescore_max_len=std::max(qdb.hdr->max_L,tdb.hdr->max_L);
        const uint64_t tm_scratch_bytes=opt.rescore3d?((uint64_t)nwarps*(((rescore_max_len*9u*4u)+15u)&~15ull)):0;
        uint64_t slice_cap_res=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,tdb.hdr->total_res));
        const uint64_t raw_slice_dev_bytes=GpuPackStaging::device_bytes(slice_cap_res,D);
        size_t cubbytes_est=dense_stage1_free?0:Stage1Selector::query_cub_bytes(batch_cap,max_tile_domains);
        uint64_t selector_est=dense_stage1_free?0:Stage1Selector::estimate_bytes(batch_cap,Ksel,max_tile_domains,D0,cubbytes_est);
        uint64_t stage2_job_est=(uint64_t)batch_cap*(uint64_t)(opt.dense?max_tile_domains:std::max(Ksel,0))*(2u*(sizeof(GpuJob)+sizeof(SWResult))+sizeof(int));
        uint64_t fixed_est=frontier_bytes+(uint64_t)tdb.hdr->n_doms*sizeof(uint32_t)+aa_pair.size()*sizeof(float)+query_dev_bytes+raw_slice_dev_bytes+selector_est+stage2_job_est+tm_scratch_bytes;
        const uint64_t headroom=512ull<<20;
        bool tier0_resident=need_tier0&&(fixed_est+tier0_bytes+headroom<=free_b);
        uint64_t tier0_tile_bytes=need_tier0?(uint64_t)max_tile_domains*(uint64_t)D0*sizeof(uint16_t):0;
        uint64_t tier0_alloc_bytes=need_tier0?(tier0_resident?tier0_bytes:tier0_tile_bytes):0;
        bool resident=false;
        if(opt.max_block_bytes==0)resident=(fixed_est+tier0_alloc_bytes+target_res_bytes+headroom<=free_b);
        if(std::getenv("ZP_DEBUG_PLAN"))std::cerr<<"[plan] free_b="<<free_b<<" total_b="<<total_b<<" fixed_est="<<fixed_est<<" (frontier="<<frontier_bytes<<" query="<<query_dev_bytes<<" slice="<<raw_slice_dev_bytes<<" selector="<<selector_est<<" stage2_jobs="<<stage2_job_est<<" tm_scratch="<<tm_scratch_bytes<<") tier0_alloc="<<tier0_alloc_bytes<<" target_res="<<target_res_bytes<<" resident="<<resident<<" batch_cap="<<batch_cap<<" Ksel="<<Ksel<<" max_tile_domains="<<max_tile_domains<<"\n";

        const uint64_t longest_target_bytes=(uint64_t)tdb.hdr->max_L*target_bytes_per_res;
        uint64_t block_budget=opt.max_block_bytes>0?(uint64_t)opt.max_block_bytes:std::min<uint64_t>(256ull<<20,std::max<uint64_t>(longest_target_bytes,free_b/8u));
        if(target_res_bytes)block_budget=std::min(block_budget,target_res_bytes);
        if(!resident){
            uint64_t base_need=fixed_est+tier0_alloc_bytes+headroom;
            if(base_need>=free_b)throw std::runtime_error("insufficient VRAM for fixed streaming planner allocations");
            uint64_t avail=free_b-base_need;
            if(block_budget>avail)block_budget=avail;
            if(block_budget<longest_target_bytes)throw std::runtime_error("target block budget cannot hold longest target within free VRAM");
        }
        if(block_budget<longest_target_bytes)throw std::runtime_error("target block budget cannot hold longest target");
        uint64_t chunk_cap_res=std::max<uint64_t>(1,block_budget/target_bytes_per_res);
        if(chunk_cap_res<(uint64_t)tdb.hdr->max_L)throw std::runtime_error("target block budget cannot hold longest target");
        slice_cap_res=std::min(slice_cap_res,resident?std::max<uint64_t>(1,tdb.hdr->total_res):chunk_cap_res);

        DevBuf d_tier0(&mem),d_tpack(&mem),d_tlen(&mem),d_aapair(&mem),d_frontier(&mem),d_qpack(&mem),d_qprof(&mem),d_qca(&mem),d_qnorm(&mem),d_tca(&mem);
        d_tier0.reset((size_t)std::max<uint64_t>(tier0_alloc_bytes,1));
        d_tpack.reset((size_t)std::max<uint64_t>(resident?packed_bytes:chunk_cap_res*sizeof(PackedResidue),1));
        GpuPackStaging packst;packst.init(&mem,slice_cap_res,D);
        std::vector<uint32_t> hlens(tdb.hdr->n_doms);
        for(uint32_t i=0;i<tdb.hdr->n_doms;i++)hlens[i]=((tdb.doms[i].flags&1u)&&tdb.doms[i].L>0)?tdb.doms[i].L:0u;
        d_tlen.reset((size_t)std::max<size_t>(hlens.size()*sizeof(uint32_t),1));
        if(!hlens.empty())memcpy_h2d(d_tlen.p,hlens.data(),hlens.size()*sizeof(uint32_t),&mem);
        d_aapair.reset(aa_pair.size()*sizeof(float));memcpy_h2d(d_aapair.p,aa_pair.data(),aa_pair.size()*sizeof(float),&mem);
        d_frontier.reset((size_t)frontier_bytes);
        d_qpack.reset((size_t)std::max<uint64_t>(max_qres*sizeof(PackedResidue),1));
        d_qprof.reset((size_t)std::max<uint64_t>(max_qres*sizeof(QProf),1));
        d_qca.reset((size_t)std::max<uint64_t>(opt.rescore3d?max_qres*3u*sizeof(float):1u,1u));
        d_qnorm.reset((size_t)std::max<uint64_t>(opt.rescore3d?max_qres*sizeof(float):1u,1u));
        d_tca.reset((size_t)std::max<uint64_t>(opt.rescore3d?(resident?ca_bytes:chunk_cap_res*3u*sizeof(float)):1u,1u));
        if(tier0_resident&&tier0_bytes){
            if(opt.low_host_ram){
                const size_t t0_chunk=64ull<<20;
                for(size_t off=0;off<(size_t)tier0_bytes;off+=t0_chunk){
                    size_t n=std::min(t0_chunk,(size_t)tier0_bytes-off);
                    memcpy_h2d((char*)d_tier0.p+off,(const char*)tdb.tier0_fp16+off,n,&mem);
                    tdb.f_tier0.evict_range(off,n);
                }
                tdb.f_tier0.evict_all();
            }else{
                memcpy_h2d(d_tier0.p,tdb.tier0_fp16,(size_t)tier0_bytes,&mem);
            }
        }
        auto dbload0=std::chrono::steady_clock::now();
        if(resident&&tdb.hdr->total_res)upload_pack_range(tdb,0,tdb.hdr->total_res,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
        if(opt.rescore3d&&resident&&ca_bytes){
            if(opt.low_host_ram){
                const size_t ca_chunk=64ull<<20;
                for(size_t off=0;off<(size_t)ca_bytes;off+=ca_chunk){
                    size_t n=std::min(ca_chunk,(size_t)ca_bytes-off);
                    memcpy_h2d((char*)d_tca.p+off,(const char*)tdb.ca_soa+off,n,&mem);
                    tdb.f_ca.evict_range(off,n);
                }
                tdb.f_ca.evict_all();
            }else{
                memcpy_h2d(d_tca.p,tdb.ca_soa,(size_t)ca_bytes,&mem);
            }
        }
        auto dbload1=std::chrono::steady_clock::now();
        double db_load_s=std::chrono::duration<double>(dbload1-dbload0).count();

        double target_max_scale_norm=0.0;
        bool target_bound_valid=false;
        if(resident&&tdb.hdr->total_res){
            DevBuf d_normstat(&mem);d_normstat.reset(4);
            CUDA_CHECK(cudaMemset(d_normstat.p,0,4));
            int scan_threads=256;
            uint64_t scan_blocks=std::min<uint64_t>(2048,(tdb.hdr->total_res+scan_threads-1)/scan_threads);
            packed_scale_norm_scan_kernel<<<(unsigned)std::max<uint64_t>(1,scan_blocks),scan_threads>>>(d_tpack.as<PackedResidue>(),tdb.hdr->total_res,d_normstat.as<uint32_t>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            uint32_t bits=0;memcpy_d2h(&bits,d_normstat.p,4);
            if(bits){
                float scan_norm=0.0f;std::memcpy(&scan_norm,&bits,4);
                target_max_scale_norm=(double)scan_norm*1.000001+1e-7;
                target_bound_valid=true;
            }
        }
        if(!target_bound_valid&&tdb.hdr->total_res<=opt.bound_scan_max_res){
            target_max_scale_norm=scan_target_scale_norm_host(tdb,16)*(1.0+1e-12)+1e-12;
            target_bound_valid=true;
        }

        Stage1Selector selector;
        if(Q_cnt>0&&!dense_stage1_free)selector.init(&mem,batch_cap,Ksel,max_tile_domains,D0);
        DevBuf d_s1bias(&mem);
        if(!opt.s1_bias.empty()){
            // per-target Stage-1 bias (float32, target DB entry order); Stage-1 score = dot - w * bias
            std::ifstream fb(opt.s1_bias,std::ios::binary|std::ios::ate);if(!fb)throw std::runtime_error("cannot open --s1-bias");
            size_t nb=(size_t)fb.tellg();if(nb!=(size_t)tdb.hdr->n_doms*4u)throw std::runtime_error("--s1-bias size != 4 * n_targets");
            std::vector<float> hb(tdb.hdr->n_doms);fb.seekg(0);fb.read((char*)hb.data(),nb);
            for(auto& x:hb)x*=opt.s1_bias_w;
            d_s1bias.reset(nb);memcpy_h2d(d_s1bias.p,hb.data(),nb,&mem);selector.bias=d_s1bias.as<float>();
        }
        DevBuf d_s1x(&mem);std::vector<uint16_t> h_s1xq;std::vector<float> h_s1xt,h_s1xq_f;
        if(!opt.s1x_t.empty()){
            // extra Stage-1 block: fp16 target vectors (target DB order, weight folded in) and query vectors (query DB order)
            int DX=opt.s1x_dim;auto rd=[&](const std::string& f,size_t n){std::ifstream fi(f,std::ios::binary|std::ios::ate);
                if(!fi)throw std::runtime_error("cannot open "+f);size_t nb=(size_t)fi.tellg();
                if(nb!=n*(size_t)DX*2u)throw std::runtime_error(f+": size != n * dim * 2");
                std::vector<uint16_t> v(n*(size_t)DX);fi.seekg(0);fi.read((char*)v.data(),nb);return v;};
            std::vector<uint16_t> ht=rd(opt.s1x_t,tdb.hdr->n_doms);h_s1xq=rd(opt.s1x_q,qdb.hdr->n_doms);
            if(opt.final_z3!=0.0f){
                // --final-z3-vecs: separate vectors for the final-score term (e.g. original z3 when Stage 1 uses a transformed space)
                std::vector<uint16_t> ft=opt.fz_t.empty()?ht:rd(opt.fz_t,tdb.hdr->n_doms),fq=opt.fz_q.empty()?h_s1xq:rd(opt.fz_q,qdb.hdr->n_doms);
                h_s1xt.resize(ft.size());for(size_t i=0;i<ft.size();i++)h_s1xt[i]=host_h2f(ft[i]);for(auto v:fq)h_s1xq_f.push_back(host_h2f(v));}
            d_s1x.reset(ht.size()*2);memcpy_h2d(d_s1x.p,ht.data(),ht.size()*2,&mem);
            selector.DX=DX;selector.xt=d_s1x.as<uint16_t>();selector.qx.tr=&mem;selector.qx.reset((size_t)batch_cap*DX*2);
        }
        auto upload_qx=[&](size_t qb,int b){
            if(selector.DX<=0)return;int DX=selector.DX;std::vector<uint16_t> v((size_t)b*DX);
            for(int z=0;z<b;z++)memcpy(v.data()+(size_t)z*DX,h_s1xq.data()+(size_t)qids[qb+z]*DX,(size_t)DX*2);
            memcpy_h2d(selector.qx.p,v.data(),v.size()*2,&mem);
        };
        Stage2Workspace stage2ws;stage2ws.init(&mem);
        Rescore3DWorkspace r3ws;
        CaStream cast;
        if(opt.rescore3d){
            r3ws.init(&mem,(int)std::max(tdb.hdr->max_L,qdb.hdr->max_L),nwarps);
            cast.init(resident?1:chunk_cap_res);
        }
        double stage1_s=0,stage2_s=0,gemm_s=0,select_s=0,stage2_kernel_s=0,fp32_replay_s=0,write_s=0,stage3_s=0;
        uint64_t total_pairs=0,total_cells=0,replay_cells=0,fp32_fallbacks=0,total_emitted=0,gather_chunks=0,pairs3d=0;
        uint64_t v2_suspect_reruns=0,v2_kernel_batches=0,rev_pairs_evaluated=0,rev_pairs_pruned=0,gate_pass_fwd=0,gate_pass_final=0;
        const uint32_t nstage1_tiles=(tdb.hdr->n_doms+(uint32_t)max_tile_domains-1)/(uint32_t)max_tile_domains;

        Stage2Context s2ctx;
        s2ctx.qprof=d_qprof.as<QProf>();s2ctx.tpack=d_tpack.as<PackedResidue>();
        s2ctx.frontier=d_frontier.p;s2ctx.frontier_stride=frontier_stride;s2ctx.aa_pair=d_aapair.as<float>();
        s2ctx.rev=opt.rev;s2ctx.int8_prec=(opt.prec=="int8");s2ctx.go_i16=go_i16;s2ctx.ge_i16=ge_i16;
        s2ctx.sw_scale=sw_scale;s2ctx.cos_shift=opt.cos_shift;s2ctx.gap_open=opt.gap_open;s2ctx.gap_extend=opt.gap_extend;
        s2ctx.cos_scale=opt.cos_scale;s2ctx.grid_ctas=grid_ctas;s2ctx.mem=&mem;
        s2ctx.stage2_kernel_s=&stage2_kernel_s;s2ctx.fp32_replay_s=&fp32_replay_s;
        s2ctx.kernel_mode=resolved_kernel;s2ctx.v2_suspect_reruns=&v2_suspect_reruns;s2ctx.v2_kernel_batches=&v2_kernel_batches;

        Rescore3DContext r3ctx;
        if(opt.rescore3d){
            r3ctx.tdb=&tdb;r3ctx.qpack=d_qpack.as<PackedResidue>();r3ctx.qprof=d_qprof.as<QProf>();
            r3ctx.qca=d_qca.as<float>();r3ctx.qnorm=d_qnorm.as<float>();
            r3ctx.tpack=d_tpack.as<PackedResidue>();r3ctx.tca=d_tca.as<float>();
            r3ctx.resident=resident;r3ctx.chunk_cap_res=chunk_cap_res;r3ctx.packst=&packst;r3ctx.cast=&cast;
            r3ctx.aa_pair=d_aapair.as<float>();r3ctx.frontier=d_frontier.p;r3ctx.frontier_stride=frontier_stride;
            r3ctx.int8_prec=(opt.prec=="int8");r3ctx.tm_fast1=opt.tm_fast1;
            r3ctx.go_i16=go_i16;r3ctx.ge_i16=ge_i16;r3ctx.sw_scale=sw_scale;r3ctx.cos_shift=opt.cos_shift;
            r3ctx.gap_open=opt.gap_open;r3ctx.gap_extend=opt.gap_extend;r3ctx.cos_scale=opt.cos_scale;
            r3ctx.grid_ctas=grid_ctas;r3ctx.mem=&mem;r3ctx.ws=&r3ws;r3ctx.low_host_ram=opt.low_host_ram;
        }

        // Output runs in a background thread (sorting, formatting, writing overlap with GPU work); order is kept.
        std::mutex wq_mu;std::condition_variable wq_cv;std::deque<std::pair<uint32_t,std::vector<HitLite>>> wq;bool wq_done=false;
        double writer_busy_s=0;std::string writer_err;
        std::thread writer([&](){
            for(;;){
                std::pair<uint32_t,std::vector<HitLite>> item;
                {std::unique_lock<std::mutex> lk(wq_mu);wq_cv.wait(lk,[&]{return wq_done||!wq.empty();});
                 if(wq.empty())break;item=std::move(wq.front());wq.pop_front();}
                wq_cv.notify_all();
                auto w0=std::chrono::steady_clock::now();
                try{
                    std::vector<HitLite> hv=finalize_hit_group(tdb,std::move(item.second),opt,total_emitted);
                    if(binwr.active())binwr.write_query(item.first,hv);
                    if(write_tsv){std::string out=format_hit_group_tsv(qdb,item.first,tdb,hv,opt.rescore3d);outwr.write(out);}
                }catch(const std::exception& e){if(writer_err.empty())writer_err=e.what();}
                writer_busy_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-w0).count();
            }
        });
        auto emit_group=[&](uint32_t qid,std::vector<HitLite> hits){
            auto w0=std::chrono::steady_clock::now();
            if(opt.len_norm>0.0f){float f=1.0f/std::pow((float)qdb.doms[qid].L,opt.len_norm);for(auto& h:hits)h.score*=f;}
            if(opt.final_z3!=0.0f&&!h_s1xt.empty()){   // rescored pairs: score *= exp(C * dot(q_extra, t_extra))
                const int DX=selector.DX;const float* qv=&h_s1xq_f[(size_t)qid*DX];
                for(auto& h:hits)if(h.score>0.0f&&h.tid<tdb.hdr->n_doms){const float* tv=&h_s1xt[(size_t)h.tid*DX];float d=0;for(int k=0;k<DX;k++)d+=qv[k]*tv[k];h.score*=std::exp(opt.final_z3*d);}
            }
            if(opt.score_norm_minl>0.0f){   // rescored pairs: score / min(Lq,Lt)^p (changes the order within a query)
                float qL=(float)qdb.doms[qid].L;
                for(auto& h:hits)if(h.score>0.0f&&h.tid<tdb.hdr->n_doms)h.score/=std::pow(std::min(qL,(float)tdb.doms[h.tid].L),opt.score_norm_minl);
            }
            {std::unique_lock<std::mutex> lk(wq_mu);wq_cv.wait(lk,[&]{return wq.size()<256;});wq.emplace_back(qid,std::move(hits));}
            wq_cv.notify_all();
            auto w1=std::chrono::steady_clock::now();write_s+=std::chrono::duration<double>(w1-w0).count();
        };
        auto finish_writer=[&](){
            {std::lock_guard<std::mutex> lk(wq_mu);wq_done=true;}wq_cv.notify_all();
            if(writer.joinable())writer.join();
            if(!writer_err.empty())throw std::runtime_error("output writer: "+writer_err);
        };
        struct WriterGuard{std::function<void()> f;~WriterGuard(){if(f)f();}} wguard{[&](){
            {std::lock_guard<std::mutex> lk(wq_mu);wq_done=true;}wq_cv.notify_all();if(writer.joinable())writer.join();}};
        auto upload_batch_queries=[&](int qb,int b,std::vector<PackedResidue>& qph,std::vector<QProf>& qpr,std::vector<uint64_t>& qoff,std::vector<int>& qlens){
            build_query_batch(qdb,qids,(size_t)qb,(size_t)b,opt.cos_scale,sw_scale,opt.comp_bias,opt.rev,subM,pBack,opt.comp_bias_scale,b62_to_fs,qph,qpr,qoff,qlens);
            if(!qph.empty())memcpy_h2d(d_qpack.p,qph.data(),qph.size()*sizeof(PackedResidue),&mem);
            if(!qpr.empty())memcpy_h2d(d_qprof.p,qpr.data(),qpr.size()*sizeof(QProf),&mem);
            if(opt.rescore3d){
                std::vector<float> qca_host,qnorm_host;
                build_query_ca_batch(qdb,qids,(size_t)qb,(size_t)b,qoff,qca_host,qnorm_host);
                if(!qca_host.empty())memcpy_h2d(d_qca.p,qca_host.data(),qca_host.size()*sizeof(float),&mem);
                if(!qnorm_host.empty())memcpy_h2d(d_qnorm.p,qnorm_host.data(),qnorm_host.size()*sizeof(float),&mem);
            }
            QueryBoundStats qbstats=compute_query_bound_stats(qph,qpr,aa_pair,sw_scale,opt.cos_shift);
            double ub=qbstats.max_scale_norm*target_max_scale_norm+qbstats.max_off+(double)qbstats.max_delta+8.0;
            int umax=(int)std::ceil(ub);
            s2ctx.v2_safe=target_bound_valid&&umax<=4000&&go_i16<=4000;
            s2ctx.v2_suspect_threshold=std::max(1,32767-std::max(0,umax));
        };
        auto run_rescore3d=[&](std::vector<std::vector<HitLite>>& groups,const std::vector<uint64_t>& qoff,const std::vector<int>& qlens){
            if(!opt.rescore3d)return;
            auto r0=std::chrono::steady_clock::now();
            if(opt.rescore_topn>0){
                // middle stage: keep the top N per query by SW/sqrt(min L) for 3D, the rest go to the negative tail
                const int N=opt.rescore_topn;
                for(size_t z=0;z<groups.size();z++){
                    std::vector<float> st;st.reserve(groups[z].size());
                    for(const HitLite& h:groups[z])if(h.tid<tdb.hdr->n_doms&&h.score>0.0f)st.push_back(gate_stat(h.score,qlens[z],(int)tdb.doms[h.tid].L,2));
                    if((int)st.size()<=N)continue;
                    std::nth_element(st.begin(),st.begin()+(N-1),st.end(),std::greater<float>());
                    const float th=st[(size_t)N-1];int kept=0;
                    for(HitLite& h:groups[z]){
                        if(!(h.tid<tdb.hdr->n_doms&&h.score>0.0f))continue;
                        float g=gate_stat(h.score,qlens[z],(int)tdb.doms[h.tid].L,2);
                        if(g>th||(g==th&&kept<N)){if(g==th)kept++;else kept++;}
                        else h.score=rejected_tail_score(h.score);
                    }
                }
            }
            rescore3d_hit_batch(groups,qoff,qlens,tdb,r3ctx,pairs3d,opt.gate||opt.rescore_topn>0);
            auto r1=std::chrono::steady_clock::now();
            stage3_s+=std::chrono::duration<double>(r1-r0).count();
        };
        auto tile_pointer=[&](uint32_t dom0,int tn)->const uint16_t*{
            if(tier0_resident)return (const uint16_t*)d_tier0.p+(size_t)dom0*(size_t)D0;
            size_t off=(size_t)dom0*(size_t)D0*sizeof(uint16_t),len=(size_t)tn*(size_t)D0*sizeof(uint16_t);
            memcpy_h2d(d_tier0.p,tdb.tier0_fp16+(size_t)dom0*(size_t)D0,len,&mem);
            if(opt.low_host_ram)tdb.f_tier0.evict_range(off,len);
            return (const uint16_t*)d_tier0.p;
        };

        for(int qb=0;qb<Q_cnt;qb+=batch_cap){
            int b=std::min(batch_cap,Q_cnt-qb);
            std::vector<PackedResidue> qph;std::vector<QProf> qpr;std::vector<uint64_t> qoff;std::vector<int> qlens;
            upload_batch_queries(qb,b,qph,qpr,qoff,qlens);
            s2ctx.qpack=d_qpack.as<PackedResidue>();

            if(opt.dense){
                if(dense_stage1_free){
                    if(opt.prune_rev){
                        std::vector<std::vector<PrunedCand>> orders((size_t)b);
                        for(int z=0;z<b;z++)orders[(size_t)z].reserve((size_t)tdb.hdr->n_alignable);
                        Stage2Context fctx=s2ctx;fctx.rev=false;
                        auto ts2a=std::chrono::steady_clock::now();
                        for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                            int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                            std::vector<GpuJob> jobs;jobs.reserve((size_t)b*(size_t)tn);
                            for(int z=0;z<b;z++){
                                int self=self_tids[(size_t)qb+(size_t)z];
                                for(int c=0;c<tn;c++){
                                    uint32_t tid=dom0+(uint32_t)c;
                                    if(tid>=tdb.hdr->n_doms||!hlens[tid]||(int)tid==self)continue;
                                    GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                                    j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                                    jobs.push_back(j);
                                }
                            }
                            total_pairs+=jobs.size();
                            std::vector<SWResult> frs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                            for(size_t e=0;e<jobs.size();e++){
                                SWResult r=decode_stage2_result(frs[e],s2ctx.int8_prec,false,inv_sw_scale);
                                total_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;
                                if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                                orders[(size_t)jobs[e].qslot].push_back(PrunedCand{jobs[e].tid,jobs[e].tL,jobs[e].t_res_off,r.score});
                            }
                        }
                        PrunedRevBatchOutput pr=finish_pruned_rev_batch(b,qlens,qoff,orders,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks,
                                                                        opt.max_out,inv_sw_scale,total_cells,replay_cells,fp32_fallbacks);
                        auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                        rev_pairs_evaluated+=pr.evaluated;rev_pairs_pruned+=pr.pruned;
                        for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(pr.hits[(size_t)z]));
                        continue;
                    }
                    std::vector<DenseAccumulator> accs;
                    accs.reserve((size_t)b);
                    for(int z=0;z<b;z++)accs.emplace_back(opt.sort_hits,opt.rescore3d?0:opt.max_out,tdb.hdr->n_alignable);
                    for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                        int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                        std::vector<GpuJob> jobs;std::vector<int> job_z;
                        jobs.reserve((size_t)b*(size_t)tn);job_z.reserve((size_t)b*(size_t)tn);
                        for(int z=0;z<b;z++){
                            int self=self_tids[(size_t)qb+(size_t)z];
                            for(int c=0;c<tn;c++){
                                uint32_t tid=dom0+(uint32_t)c;
                                if(tid>=tdb.hdr->n_doms||!hlens[tid]||(int)tid==self)continue;
                                GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                                j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                                jobs.push_back(j);job_z.push_back(z);
                            }
                        }
                        total_pairs+=jobs.size();
                        for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                        auto ts2a=std::chrono::steady_clock::now();
                        std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                        for(size_t e=0;e<jobs.size();e++){
                            SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                            if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                            accs[(size_t)job_z[e]].add(DenseHit{0,jobs[e].tid,r.score});
                        }
                        auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                    }
                    std::vector<std::vector<HitLite>> dense_groups((size_t)b);
                    for(int z=0;z<b;z++)dense_groups[(size_t)z]=accs[(size_t)z].finish();
                    run_rescore3d(dense_groups,qoff,qlens);
                    for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(dense_groups[(size_t)z]));
                    continue;
                }
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p,qe.data(),qe.size()*sizeof(uint16_t),&mem);
                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                upload_qx(qb,b);
                selector.reset_batch(b);
                DenseAccumulator acc(opt.sort_hits,opt.rescore3d?0:opt.max_out,tdb.hdr->n_alignable);
                std::vector<uint64_t> tilekeys;std::vector<uint32_t> tilevals;
                for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                    int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                    const uint16_t* tgt=tile_pointer(dom0,tn);
                    auto ts1a=std::chrono::steady_clock::now();
                    selector.process_tile(blas,tgt,d_tlen.as<uint32_t>(),tn,b,dom0,opt.exact_stage1,gemm_s,select_s);
                    selector.download_tile(b,tn,tilekeys,tilevals);
                    auto ts1b=std::chrono::steady_clock::now();stage1_s+=std::chrono::duration<double>(ts1b-ts1a).count();
                    std::vector<GpuJob> jobs;std::vector<uint64_t> jobkeys;
                    for(int z=0;z<b;z++){
                        size_t row=(size_t)z*(size_t)tn;
                        for(int c=0;c<tn;c++){
                            uint64_t s1key=tilekeys[row+(size_t)c];
                            if(s1key==UINT64_MAX)break;
                            uint32_t tid=tilevals[row+(size_t)c];
                            if(tid>=tdb.hdr->n_doms||tdb.doms[tid].L==0)continue;
                            GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                            j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                            jobs.push_back(j);jobkeys.push_back(s1key);
                        }
                    }
                    total_pairs+=jobs.size();
                    for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                    auto ts2a=std::chrono::steady_clock::now();
                    std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                    for(size_t e=0;e<jobs.size();e++){
                        SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                        if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                        acc.add(DenseHit{jobkeys[e],jobs[e].tid,r.score});
                    }
                    auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                }
                std::vector<std::vector<HitLite>> dense_one(1);
                dense_one[0]=acc.finish();
                run_rescore3d(dense_one,qoff,qlens);
                emit_group(qids[qb],std::move(dense_one[0]));
                continue;
            }

            std::vector<uint64_t> candkeys;std::vector<uint32_t> cand;std::vector<int> candcnt;
            auto ts1a=std::chrono::steady_clock::now();
            if(!opt.cands_tsv.empty()){
                cand.assign((size_t)b*(size_t)Ksel,0);candcnt.assign((size_t)b,0);
                for(int z=0;z<b;z++){const auto& v=cands_map[qids[qb+z]];int self=self_tids[(size_t)qb+(size_t)z];int c=0;
                    for(uint32_t t:v)if((int)t!=self)cand[(size_t)z*Ksel+(size_t)(c++)]=t;candcnt[z]=c;}
            }else if(Ksel>0){
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p,qe.data(),qe.size()*sizeof(uint16_t),&mem);
                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                upload_qx(qb,b);
                selector.reset_batch(b);
                for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                    int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                    const uint16_t* tgt=tile_pointer(dom0,tn);
                    selector.process_tile(blas,tgt,d_tlen.as<uint32_t>(),tn,b,dom0,opt.exact_stage1,gemm_s,select_s);
                }
                if(opt.stage1_thresh_set)selector.download_with_keys(b,candkeys,cand,candcnt);
                else selector.download(b,cand,candcnt);
            }else candcnt.assign((size_t)b,0);
            auto ts1b=std::chrono::steady_clock::now();stage1_s+=std::chrono::duration<double>(ts1b-ts1a).count();

            std::vector<GpuJob> jobs;
            std::vector<std::vector<HitLite>> batch_hits((size_t)b);
            for(int z=0;z<b;z++){
                int cnt=candcnt.empty()?0:candcnt[z];
                int admit_n=cnt;
                if(opt.stage1_thresh_set&&cnt>0){
                    const uint64_t* krow=candkeys.data()+(size_t)z*(size_t)Ksel;
                    int lo=0,hi=cnt;
                    while(lo<hi){
                        int mid=(lo+hi)>>1;
                        if(krow[mid]!=UINT64_MAX&&decode_stage1_key_score(krow[mid])>=opt.stage1_thresh)lo=mid+1;
                        else hi=mid;
                    }
                    int p_end=lo;
                    if(opt.stage1_max_k>0&&p_end>=opt.stage1_max_k)admit_n=opt.stage1_max_k;
                    else if(p_end>=opt.stage1_min_k)admit_n=p_end;
                    else admit_n=std::min(opt.stage1_min_k,cnt);
                }
                batch_hits[z].assign((size_t)admit_n,HitLite{});
                for(int c=0;c<admit_n;c++){
                    uint32_t tid=cand[(size_t)z*(size_t)Ksel+(size_t)c];
                    if(tid>=tdb.hdr->n_doms||tdb.doms[tid].L==0)continue;
                    GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                    j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                    jobs.push_back(j);
                    batch_hits[z][c].tid=tid;
                }
            }
            if(opt.low_host_ram&&((qb/batch_cap)&31)==31){
                qdb.f_feat.evict_all();qdb.f_rscale.evict_all();qdb.f_aa.evict_all();qdb.f_tier0.evict_all();
            }
            total_pairs+=jobs.size();
            auto ts2a=std::chrono::steady_clock::now();
            if(opt.prune_rev){
                Stage2Context fctx=s2ctx;fctx.rev=false;
                std::vector<SWResult> frs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                std::vector<std::vector<PrunedCand>> orders((size_t)b);
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(frs[e],s2ctx.int8_prec,false,inv_sw_scale);
                    total_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                    orders[(size_t)jobs[e].qslot].push_back(PrunedCand{jobs[e].tid,jobs[e].tL,jobs[e].t_res_off,r.score});
                }
                PrunedRevBatchOutput pr=finish_pruned_rev_batch(b,qlens,qoff,orders,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks,
                                                                opt.max_out,inv_sw_scale,total_cells,replay_cells,fp32_fallbacks);
                rev_pairs_evaluated+=pr.evaluated;rev_pairs_pruned+=pr.pruned;
                for(int z=0;z<b;z++)batch_hits[(size_t)z]=std::move(pr.hits[(size_t)z]);
            }else if(opt.gate&&opt.gate_two_pass){
                // pass 1: forward only (two pairs per warp); pass 2: forward+reverse for pairs whose forward score passes
                // the gate. Exact: score = F - R <= F, so a pair failing on F fails on the final score too.
                Stage2Context fctx=s2ctx;fctx.rev=false;
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL;
                std::vector<SWResult> rs1=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                std::vector<GpuJob> jobs2;std::vector<float> fv(jobs.size());std::vector<size_t> idx2;
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(rs1[e],s2ctx.int8_prec,false,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                    float F=r.score;fv[e]=F;
                    int z=(int)jobs[e].qslot,adm=(int)jobs[e].admission;
                    if(F>0.0f&&gate_stat(F,(int)jobs[e].qL,(int)jobs[e].tL,opt.gate_mode)>=opt.gate_thresh){jobs2.push_back(jobs[e]);idx2.push_back(e);}
                    else if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=rejected_tail_score(F);
                }
                gate_pass_fwd+=jobs2.size();
                for(const auto& j:jobs2)total_cells+=(uint64_t)j.qL*j.tL*2u;
                std::vector<SWResult> rs2=execute_stage2_jobs(jobs2,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                for(size_t k=0;k<jobs2.size();k++){
                    SWResult r=decode_stage2_result(rs2[k],s2ctx.int8_prec,true,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs2[k].qL*jobs2[k].tL*2u;}
                    int z=(int)jobs2[k].qslot,adm=(int)jobs2[k].admission;float F=fv[idx2[k]];
                    float sc=r.score;
                    bool ok=(sc>0.0f)&&gate_stat(sc,(int)jobs2[k].qL,(int)jobs2[k].tL,opt.gate_mode)>=opt.gate_thresh;
                    if(ok)gate_pass_final++;
                    if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=ok?sc:rejected_tail_score(F);
                }
            }else{
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                    int z=(int)jobs[e].qslot,adm=(int)jobs[e].admission;
                    float sc=r.score;
                    if(opt.gate){
                        bool ok=(sc>0.0f)&&gate_stat(sc,(int)jobs[e].qL,(int)jobs[e].tL,opt.gate_mode)>=opt.gate_thresh;
                        if(ok)gate_pass_final++;else sc=rejected_tail_score(r.fwd);
                    }
                    if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=sc;
                }
            }
            auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
            run_rescore3d(batch_hits,qoff,qlens);
            for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(batch_hits[z]));
        }
        {auto w0=std::chrono::steady_clock::now();finish_writer();write_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-w0).count();}
        outwr.close();
        binwr.close_and_write_meta(opt,tdb.hdr->n_doms,tdb.hdr->n_alignable);

        auto tdone=std::chrono::steady_clock::now();
        double mmap_s=std::chrono::duration<double>(t_mmap_done-t_cli_start).count(),total_s=std::chrono::duration<double>(tdone-t_cli_start).count();
        double gcups=stage2_kernel_s>0?(double)total_cells/(1e9*stage2_kernel_s):0.0;
        if(!opt.timing_json.empty()){
            int rv=0,dv=0,cv=0;cudaRuntimeGetVersion(&rv);cudaDriverGetVersion(&dv);cublasGetVersion(blas,&cv);
            std::ofstream jf(opt.timing_json);
            if(!jf){std::cerr<<"ERROR: cannot open timing json '"<<opt.timing_json<<"'\n";cublasDestroy(blas);return 1;}
            jf<<std::setprecision(9)
              <<"{\n  \"mode\": \"gpu_search\",\n  \"prec\": \""<<opt.prec<<"\",\n"
              <<"  \"n_targets\": "<<tdb.hdr->n_doms<<",\n  \"n_alignable_targets\": "<<tdb.hdr->n_alignable<<",\n  \"n_queries\": "<<Q_cnt<<",\n"
              <<"  \"topk\": "<<(opt.dense||opt.stage1_thresh_set?0:opt.topk)<<",\n  \"dense\": "<<(opt.dense?"true":"false")<<",\n"
              <<"  \"stage1_thresh_enabled\": "<<(opt.stage1_thresh_set?"true":"false")<<",\n"
              <<"  \"stage1_thresh\": ";write_json_stage1_thresh(jf,opt);jf<<",\n"
              <<"  \"stage1_min_k\": "<<opt.stage1_min_k<<",\n  \"stage1_max_k\": "<<opt.stage1_max_k<<",\n"
              <<"  \"out_bin\": \""<<json_escape(opt.out_bin_prefix)<<"\",\n  \"low_host_ram\": "<<(opt.low_host_ram?"true":"false")<<",\n"
              <<"  \"max_out\": "<<opt.max_out<<",\n"
              <<"  \"total_pairs\": "<<total_pairs<<",\n  \"mean_stage1_cands_per_query\": "<<(Q_cnt?(double)total_pairs/Q_cnt:0.0)<<",\n"
              <<"  \"mean_emitted_per_query\": "<<(Q_cnt?(double)total_emitted/Q_cnt:0.0)<<",\n  \"fp32_fallbacks\": "<<fp32_fallbacks<<",\n"
              <<"  \"csls\": 0.0,\n  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n  \"aa_weight\": "<<opt.aa_weight<<",\n"
              <<"  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
              <<"  \"rev\": "<<(opt.rev?"true":"false")<<",\n  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n  \"rescore3d\": "<<(opt.rescore3d?"true":"false")<<",\n  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n  \"pairs3d\": "<<pairs3d<<",\n  \"stage3_s\": "<<stage3_s<<",\n  \"exact_stage1\": "<<(opt.exact_stage1?"true":"false")<<",\n"
              <<"  \"mmap_open_s\": "<<mmap_s<<",\n  \"stage1_s\": "<<stage1_s<<",\n  \"stage2_s\": "<<stage2_s<<",\n  \"tsv_write_s\": "<<write_s<<",\n"
              <<"  \"internal_total_s\": "<<total_s<<",\n  \"ms_per_query\": "<<(Q_cnt?1000.0*total_s/Q_cnt:0.0)<<",\n  \"internal_ms_per_query\": "<<(Q_cnt?1000.0*total_s/Q_cnt:0.0)<<",\n"
              <<"  \"stage1_ms_per_query\": "<<(Q_cnt?1000.0*stage1_s/Q_cnt:0.0)<<",\n  \"stage2_ms_per_query\": "<<(Q_cnt?1000.0*stage2_s/Q_cnt:0.0)<<",\n"
              <<"  \"gpu_name\": \""<<prop.name<<"\",\n  \"gpu_sm\": \""<<prop.major<<prop.minor<<"\",\n  \"cuda_runtime_version\": "<<rv<<",\n"
              <<"  \"cuda_driver_version\": "<<dv<<",\n  \"cublas_version\": "<<cv<<",\n  \"residency_mode\": \""<<(resident?"resident":"streaming")<<"\",\n"
              <<"  \"tier0_resident\": "<<(tier0_resident?"true":"false")<<",\n  \"target_blocks\": "<<nstage1_tiles<<",\n  \"stage2_gather_chunks\": "<<gather_chunks<<",\n"
              <<"  \"max_block_bytes\": "<<block_budget<<",\n  \"batch_q_actual\": "<<batch_cap<<",\n"
              <<"  \"total_cells\": "<<total_cells<<",\n  \"fp32_replay_cells\": "<<replay_cells<<",\n  \"gcups\": "<<gcups<<",\n"
              <<"  \"stage1_gemm_s\": "<<gemm_s<<",\n  \"stage1_select_s\": "<<select_s<<",\n  \"stage2_kernel_s\": "<<stage2_kernel_s<<",\n"
              <<"  \"stage2_fp32_replay_s\": "<<fp32_replay_s<<",\n  \"kernel_version\": \""<<((resolved_kernel==2&&v2_kernel_batches>0)?"v2_mma_dpx":"v1")<<"\",\n"
              <<"  \"v2_suspect_reruns\": "<<v2_suspect_reruns<<",\n  \"v2_kernel_batches\": "<<v2_kernel_batches<<",\n"
              <<"  \"prune_rev\": "<<(opt.prune_rev?"true":"false")<<",\n  \"rev_pairs_evaluated\": "<<rev_pairs_evaluated<<",\n"
              <<"  \"rev_pairs_pruned\": "<<rev_pairs_pruned<<",\n  \"shard_id\": "<<opt.shard_id<<",\n  \"num_shards\": "<<opt.num_shards<<",\n"
              <<"  \"prof_t3_tracesw_s\": "<<g_t3_tracesw<<",\n  \"prof_t3_traceback_s\": "<<g_t3_traceback<<",\n  \"prof_t3_metrics_s\": "<<g_t3_metrics<<",\n"<<"  \"writer_busy_s\": "<<writer_busy_s<<",\n  \"gate\": "<<(opt.gate?"true":"false")<<",\n  \"gate_thresh\": "<<opt.gate_thresh<<",\n  \"gate_mode\": "<<opt.gate_mode<<",\n"<<"  \"gate_pass_fwd\": "<<gate_pass_fwd<<",\n  \"gate_pass_final\": "<<gate_pass_final<<",\n  \"len_norm\": "<<opt.len_norm<<",\n"<<"  \"s1_extra\": \""<<json_escape(opt.s1x_t)<<"\",\n  \"s1_bias\": \""<<json_escape(opt.s1_bias)<<"\",\n  \"s1_bias_w\": "<<opt.s1_bias_w<<",\n  \"cands_tsv\": \""<<json_escape(opt.cands_tsv)<<"\",\n"<<"  \"db_load_s\": "<<db_load_s<<",\n  \"peak_device_bytes\": "<<mem.peak<<",\n  \"h2d_bytes\": "<<mem.h2d<<"\n}\n";
            jf.flush();
            if(!jf){std::cerr<<"ERROR: failed writing timing json '"<<opt.timing_json<<"'\n";cublasDestroy(blas);return 1;}
        }
        cublasDestroy(blas);return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";if(blas)cublasDestroy(blas);return 1;}
}

int main(int argc,char** argv){
    std::setlocale(LC_ALL,"C");
    if(argc>=2&&std::string(argv[1])=="--help"){print_usage(std::cout);return 0;}
    if(argc>=2&&std::string(argv[1])=="search")return run_search(argc,argv);
    if(argc>=2&&std::string(argv[1])=="rescore3d")return run_rescore3d_mode(argc,argv);
    print_usage(std::cerr);return 1;
}
