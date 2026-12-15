// zerop_z3: 256-D 3Di k-mer vectors for the frontier engine's Stage 1 (C++ port of research/master/phase1/vecs.py
// Z3Model.transform; output bit-compatible up to float summation order).
//
//   zerop_z3 MODEL.bin SS_DB OUT.f16 [--w W] [--int8 OUT.i8]
//
// SS_DB: a Foldseek/MMseqs 3Di DB (SS_DB + SS_DB.index); entries are written in index-file order.
// MODEL.bin (from scripts/export_z3_model.py): "ZZ3M0001", int32 dim, float clip, float F[20*20], float mu[8000],
// float V[8000*dim] (row-major). Vector: 3-mer counts over the 20 3Di letters -> smoothed with F along each of the
// three positions -> sqrt -> L2 -> minus mu -> times V -> L2 -> int8 (round(x/clip*127), clipped) -> L2 -> times W.
// Output: fp16, n x dim. Threads: OMP_NUM_THREADS.
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void die(const std::string& m) { std::cerr << "zerop_z3: " << m << "\n"; std::exit(1); }

int main(int argc, char** argv) {
    if (argc < 4) die("usage: zerop_z3 MODEL.bin SS_DB OUT.f16 [--w W] [--int8 OUT.i8]");
    std::string model = argv[1], db = argv[2], out = argv[3], out8;
    float W = 1.0f;
    for (int a = 4; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--w" && a + 1 < argc) W = std::stof(argv[++a]);
        else if (s == "--int8" && a + 1 < argc) out8 = argv[++a];
        else die("unknown option " + s);
    }
    std::ifstream fm(model, std::ios::binary); if (!fm) die("cannot open " + model);
    char mg[8]; fm.read(mg, 8); if (memcmp(mg, "ZZ3M0001", 8)) die("bad model magic");
    int32_t dim; float clip; fm.read((char*)&dim, 4); fm.read((char*)&clip, 4);
    if (dim <= 0 || dim > 4096 || !(clip > 0)) die("bad model header");
    std::vector<float> F(400), mu(8000), V((size_t)8000 * dim);
    fm.read((char*)F.data(), 1600); fm.read((char*)mu.data(), 32000); fm.read((char*)V.data(), V.size() * 4);
    if (!fm) die("truncated model");
    // index
    struct E { uint64_t off, len; };
    std::vector<E> idx; { std::ifstream fi(db + ".index"); if (!fi) die("cannot open " + db + ".index");
        uint64_t k, o, l; while (fi >> k >> o >> l) idx.push_back({o, l}); }
    int fd = open(db.c_str(), O_RDONLY); if (fd < 0) die("cannot open " + db);
    struct stat st; fstat(fd, &st); size_t sz = st.st_size;
    const char* data = (const char*)mmap(nullptr, sz ? sz : 1, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) die("mmap failed");
    int code[256]; for (int i = 0; i < 256; ++i) code[i] = -1;
    const char* A = "ACDEFGHIKLMNPQRSTVWY"; for (int i = 0; i < 20; ++i) code[(unsigned char)A[i]] = i;
    const size_t n = idx.size();
    std::vector<_Float16> res(n * (size_t)dim); std::vector<int8_t> res8(out8.empty() ? 0 : n * (size_t)dim);
#pragma omp parallel
    {
        std::vector<double> C(8000), T1(8000), T2(8000); std::vector<float> x(8000), y(dim);
#pragma omp for schedule(dynamic, 256)
        for (size_t e = 0; e < n; ++e) {
            const E& r = idx[e];
            if (r.off + r.len > sz) die("index entry beyond data");
            const char* s = data + r.off; size_t L = r.len >= 2 ? r.len - 2 : 0;   // strip "\n\0"
            std::fill(C.begin(), C.end(), 0.0);
            for (size_t i = 0; i + 2 < L; ++i) {
                int a = code[(unsigned char)s[i]], b = code[(unsigned char)s[i + 1]], c = code[(unsigned char)s[i + 2]];
                if (a < 0 || b < 0 || c < 0) continue;
                C[a * 400 + b * 20 + c] += 1.0;
            }
            // mode products: T[a',b',c'] = sum C[a,b,c] F[a,a'] F[b,b'] F[c,c']
            for (int a = 0; a < 20; ++a) for (int b = 0; b < 20; ++b) for (int c2 = 0; c2 < 20; ++c2) {
                double v = 0; for (int c = 0; c < 20; ++c) v += C[a * 400 + b * 20 + c] * F[c * 20 + c2]; T1[a * 400 + b * 20 + c2] = v; }
            for (int a = 0; a < 20; ++a) for (int b2 = 0; b2 < 20; ++b2) for (int c = 0; c < 20; ++c) {
                double v = 0; for (int b = 0; b < 20; ++b) v += T1[a * 400 + b * 20 + c] * F[b * 20 + b2]; T2[a * 400 + b2 * 20 + c] = v; }
            double nn = 0;
            for (int a2 = 0; a2 < 20; ++a2) for (int b = 0; b < 20; ++b) for (int c = 0; c < 20; ++c) {
                double v = 0; for (int a = 0; a < 20; ++a) v += T2[a * 400 + b * 20 + c] * F[a * 20 + a2];
                v = std::sqrt(std::max(v, 0.0)); x[a2 * 400 + b * 20 + c] = (float)v; nn += v * v; }
            float inv = 1.0f / (float)std::max(std::sqrt(nn), 1e-9);
            for (int k = 0; k < 8000; ++k) x[k] = x[k] * inv - mu[k];
            double n2 = 0;
            for (int d = 0; d < dim; ++d) y[d] = 0;
            for (int k = 0; k < 8000; ++k) { float xv = x[k]; const float* row = &V[(size_t)k * dim]; for (int d = 0; d < dim; ++d) y[d] += xv * row[d]; }
            for (int d = 0; d < dim; ++d) n2 += (double)y[d] * y[d];
            float iv = 1.0f / (float)std::max(std::sqrt(n2), 1e-9);
            double q2 = 0; std::vector<int8_t> q(dim);
            for (int d = 0; d < dim; ++d) { float v = std::nearbyint(y[d] * iv / clip * 127.0f); v = std::min(127.0f, std::max(-127.0f, v)); q[d] = (int8_t)v; q2 += v * v; }
            float qi = 1.0f / (float)std::max(std::sqrt(q2), 1e-9);
            for (int d = 0; d < dim; ++d) res[e * dim + d] = (_Float16)(W * q[d] * qi);
            if (!res8.empty()) memcpy(&res8[e * dim], q.data(), dim);
        }
    }
    FILE* fo = fopen(out.c_str(), "wb"); if (!fo) die("cannot write " + out);
    fwrite(res.data(), 2, res.size(), fo); fclose(fo);
    if (!out8.empty()) { FILE* f8 = fopen(out8.c_str(), "wb"); if (!f8) die("cannot write " + out8); fwrite(res8.data(), 1, res8.size(), f8); fclose(f8); }
    fprintf(stderr, "zerop_z3: %zu entries, dim %d\n", n, dim);
    return 0;
}
