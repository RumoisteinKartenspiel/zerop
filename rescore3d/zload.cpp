// zload: the compact database (per store: .zcd C-alpha + amino acids, .zci sizes, .znm names, .z3d 3Di strings) in the form that Foldseek's GPU search opens, unpacked into memory.
//   zload pack KEY2ID.u32 PADDED_SS_DB STORE...            build step: compress the 3Di strings of every store entry into STORE.z3d (zstd blocks of 2^24 residues, in entry order)
//   zload load MODEL.zcm OUTPREFIX THREADS STORE...        start of a search session: writes OUTPREFIX (amino acids), OUTPREFIX_ss (3Di codes, padded for the GPU), their .index/.dbtype and
//                                                          OUTPREFIX.key2id.u32 (Foldseek key -> store << 28 | entry). Keys are given by length, then by store and entry. Put OUTPREFIX on a RAM disk.
// .z3d: "Z3D1", uint32 entries, uint32 blocks, uint64 residues, uint64 end offset of every block, zstd frames. One byte per residue before compression (Foldseek's 3Di code; +32 = masked).
#define main zcodec_main
#include "../../h_codec/src/zcodec.cpp"
#undef main
#include <algorithm>
#include <memory>
static const size_t BLK = 1u << 24;
static Store open_store(const string& pre) {   // sizes and offsets only
    Store st; st.prefix = pre; Map m(pre + ".zci"); Cur c{m.p, m.p + m.n, "zci"}; if (m.n < 4 || memcmp(m.p, "ZCI1", 4)) die("zci magic"); c.p += 4; uint32_t n = c.get<uint32_t>(); st.aa = c.get<uint8_t>() != 0; uint32_t nck = c.get<uint32_t>(); c.need((size_t)nck * 10); c.p += (size_t)nck * 10;
    st.L.resize(n); st.off.resize(n + 1); st.off[0] = 0; for (uint32_t i = 0; i < n; ++i) { st.L[i] = (uint32_t)get_varint(c); st.off[i + 1] = st.off[i] + get_varint(c); } st.zcd_bytes = st.off[n]; return st;
}
struct OutMap { uint8_t* p; size_t n; OutMap(const string& f, size_t k) : n(k) { int d = open(f.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644); if (d < 0) die("create " + f); int e = posix_fallocate(d, 0, k); if (e) die("no space for " + f); p = (uint8_t*)mmap(0, k, PROT_READ | PROT_WRITE, MAP_SHARED, d, 0); if (p == MAP_FAILED) die("mmap " + f); close(d); } ~OutMap() { munmap(p, n); } };
static int pack(int c, char** v) {
    if (c < 5) die("usage: zload pack KEY2ID.u32 PADDED_SS_DB STORE..."); Map k2i(v[2]); const uint32_t* key = (const uint32_t*)k2i.p; const size_t nk = k2i.n / 4; Map ss(v[3]); vector<uint64_t> ko(nk), kl(nk, 0);
    FILE* f = fopen((string(v[3]) + ".index").c_str(), "r"); if (!f) die("index"); unsigned long long a, b, d; while (fscanf(f, "%llu %llu %llu", &a, &b, &d) == 3) { if (a >= nk) die("key"); ko[a] = b; kl[a] = d; } fclose(f);
    for (int s = 0; s < c - 4; ++s) { Store st = open_store(v[4 + s]); const size_t n = st.L.size(); vector<uint32_t> i2k(n, UINT32_MAX); for (size_t k = 0; k < nk; ++k) if (key[k] != UINT32_MAX && (int)(key[k] >> 28) == s) i2k[key[k] & 0xfffffff] = k;
        vector<uint64_t> ro(n + 1, 0); for (size_t i = 0; i < n; ++i) { if (i2k[i] == UINT32_MAX || kl[i2k[i]] != st.L[i] + 2ull) die("3Di string missing or of other length, store " + std::to_string(s) + " entry " + std::to_string(i)); ro[i + 1] = ro[i] + st.L[i]; }
        vector<uint8_t> raw(ro[n]);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) memcpy(&raw[ro[i]], ss.p + ko[i2k[i]], st.L[i]);
        const size_t nb = (raw.size() + BLK - 1) / BLK; vector<vector<uint8_t>> z(nb);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = 0; k < nb; ++k) { size_t m = std::min(BLK, raw.size() - k * BLK); z[k].resize(ZSTD_compressBound(m)); size_t g = ZSTD_compress(z[k].data(), z[k].size(), &raw[k * BLK], m, 19); if (ZSTD_isError(g)) die("zstd"); z[k].resize(g); }
        FILE* o = fopen((string(v[4 + s]) + ".z3d").c_str(), "wb"); if (!o) die("out"); uint32_t h[2] = {(uint32_t)n, (uint32_t)nb}; uint64_t R = raw.size(), e = 0; fwrite("Z3D1", 1, 4, o); fwrite(h, 4, 2, o); fwrite(&R, 8, 1, o); for (auto& x : z) { e += x.size(); fwrite(&e, 8, 1, o); } for (auto& x : z) fwrite(x.data(), 1, x.size(), o); if (fclose(o)) die("write");
        printf("{\"store\": \"%s\", \"entries\": %zu, \"residues\": %llu, \"z3d_bytes\": %llu, \"B_per_res\": %.4f}\n", v[4 + s], n, (unsigned long long)R, (unsigned long long)(20 + 8 * nb + e), (20. + 8 * nb + e) / R); fflush(stdout); }
    return 0;
}
static void index_file(const string& f, const vector<uint32_t>& L, bool pad) {   // key, offset, length + 2; text, written in parallel pieces
    const size_t n = L.size(), P = 256; vector<uint64_t> o(n + 1, 0); for (size_t i = 0; i < n; ++i) o[i + 1] = o[i] + (pad ? (L[i] + 3) / 4 * 4 : L[i] + 2); vector<string> s(P);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t p = 0; p < P; ++p) { char t[64]; for (size_t i = n * p / P; i < n * (p + 1) / P; ++i) { int k = snprintf(t, sizeof t, "%zu\t%llu\t%u\n", i, (unsigned long long)o[i], L[i] + 2); s[p].append(t, k); } }
    FILE* h = fopen(f.c_str(), "wb"); if (!h) die("create " + f); for (auto& x : s) if (fwrite(x.data(), 1, x.size(), h) != x.size()) die("write " + f); if (fclose(h)) die("write " + f);
}
static int load(int c, char** v) {
    if (c < 6) die("usage: zload load MODEL.zcm OUTPREFIX THREADS STORE..."); const double T0 = now(); omp_set_num_threads(atoi(v[4])); CModel md = load_model(v[2]); const string out = v[3]; const int ns = c - 5; vector<Store> S(ns); vector<std::unique_ptr<Map>> D(ns), Z(ns);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < ns; ++i) { string p = v[5 + i]; S[i] = open_store(p); D[i].reset(new Map(p + ".zcd")); Z[i].reset(new Map(p + ".z3d")); if (memcmp(Z[i]->p, "Z3D1", 4)) die("z3d magic"); if (D[i]->n != S[i].zcd_bytes) die("zcd size"); }
    // keys: counting sort by length
    uint32_t mx = 0; size_t N = 0, disk = 0; for (int i = 0; i < ns; ++i) { N += S[i].L.size(); disk += D[i]->n + Z[i]->n; for (uint32_t l : S[i].L) mx = std::max(mx, l); struct stat sb; for (const char* e : {".zci", ".znm"}) if (!stat((string(v[5 + i]) + e).c_str(), &sb)) disk += sb.st_size; }
    vector<uint64_t> cnt(mx + 2, 0); for (auto& s : S) for (uint32_t l : s.L) ++cnt[l + 1]; for (size_t l = 1; l < cnt.size(); ++l) cnt[l] += cnt[l - 1];
    vector<uint32_t> KL(N); vector<vector<uint32_t>> key(ns); { OutMap k2(out + ".key2id.u32", 4 * N); for (int s = 0; s < ns; ++s) { key[s].resize(S[s].L.size()); for (size_t i = 0; i < key[s].size(); ++i) { uint64_t k = cnt[S[s].L[i]]++; key[s][i] = k; KL[k] = S[s].L[i]; ((uint32_t*)k2.p)[k] = (uint32_t)s << 28 | (uint32_t)i; } } }
    vector<uint64_t> oa(N + 1, 0), os(N + 1, 0); for (size_t k = 0; k < N; ++k) { oa[k + 1] = oa[k] + KL[k] + 2; os[k + 1] = os[k] + (KL[k] + 3) / 4 * 4; } const double T1 = now();
    {   OutMap o(out + "_ss", os[N]);   // 3Di: a block may start or end inside an entry
        struct Job { int s; uint32_t b; }; vector<Job> J; vector<vector<uint64_t>> ro(ns); for (int s = 0; s < ns; ++s) { uint32_t h[2]; uint64_t R; memcpy(h, Z[s]->p + 4, 8); memcpy(&R, Z[s]->p + 12, 8); auto& r = ro[s]; r.assign(S[s].L.size() + 1, 0); for (size_t i = 0; i < S[s].L.size(); ++i) r[i + 1] = r[i] + S[s].L[i]; if (h[0] != S[s].L.size() || R != r.back()) die("z3d does not belong to the store"); for (uint32_t b = 0; b < h[1]; ++b) J.push_back({s, b}); }
#pragma omp parallel
        { vector<uint8_t> raw;
#pragma omp for schedule(dynamic, 1)
          for (size_t j = 0; j < J.size(); ++j) { const int s = J[j].s; const size_t b = J[j].b; const uint8_t* p = Z[s]->p; uint32_t nb; memcpy(&nb, p + 8, 4); auto end = [&](size_t k) { uint64_t e; memcpy(&e, p + 20 + 8 * k, 8); return e; }; const uint64_t f0 = b ? end(b - 1) : 0, f1 = end(b), a = b * BLK, e = std::min<uint64_t>(a + BLK, ro[s].back()); raw.resize(BLK);
            if (ZSTD_decompress(raw.data(), BLK, p + 20 + 8 * (size_t)nb + f0, f1 - f0) != e - a) die("z3d block"); size_t i = std::upper_bound(ro[s].begin(), ro[s].end(), a) - ro[s].begin() - 1;
            for (; i < S[s].L.size() && ro[s][i] < e; ++i) { const uint64_t x = std::max(ro[s][i], a), y = std::min(ro[s][i + 1], e), k = key[s][i]; memcpy(o.p + os[k] + (x - ro[s][i]), &raw[x - a], y - x); if (y == ro[s][i + 1]) for (uint64_t q = os[k] + S[s].L[i]; q < os[k + 1]; ++q) o.p[q] = 20; } } } }
    const double T2 = now();
    {   OutMap o(out, oa[N]); vector<std::pair<int, uint32_t>> J; for (int s = 0; s < ns; ++s) for (uint32_t i = 0; i < S[s].L.size(); i += 256) J.push_back({s, i}); size_t bad = 0;
#pragma omp parallel reduction(+ : bad)
        { vector<int32_t> xyz;
#pragma omp for schedule(dynamic, 4)
          for (size_t j = 0; j < J.size(); ++j) { const Store& t = S[J[j].first]; for (uint32_t i = J[j].second; i < std::min<size_t>(t.L.size(), J[j].second + 256ul); ++i) { const uint32_t L = t.L[i]; if (xyz.size() < 3 * (size_t)L) xyz.resize(3 * (size_t)L); char* q = (char*)o.p + oa[key[J[j].first][i]]; if (!decode_entry(md, D[J[j].first]->p + t.off[i], t.off[i + 1] - t.off[i], L, xyz.data(), q, nullptr, t.aa)) ++bad; q[L] = '\n'; q[L + 1] = 0; } } }
        if (bad) die("decode"); }
    const double T3 = now(); index_file(out + ".index", KL, false); index_file(out + "_ss.index", KL, true); { const uint32_t a = 0, b = 0x00080000; FILE* f = fopen((out + ".dbtype").c_str(), "wb"); fwrite(&a, 4, 1, f); fclose(f); f = fopen((out + "_ss.dbtype").c_str(), "wb"); fwrite(&b, 4, 1, f); fclose(f); }
    printf("{\"entries\": %zu, \"residues\": %llu, \"disk_bytes\": %zu, \"disk_B_per_res\": %.4f, \"open_s\": %.2f, \"tdi_s\": %.2f, \"aa_s\": %.2f, \"index_s\": %.2f, \"total_s\": %.2f, \"threads\": %s}\n", N, (unsigned long long)(oa[N] - 2 * N), disk, disk / double(oa[N] - 2 * N), T1 - T0, T2 - T1, T3 - T2, now() - T3, now() - T0, v[4]); return 0;
}
int main(int c, char** v) { string m = c > 1 ? v[1] : ""; if (m == "pack") return pack(c, v); if (m == "load") return load(c, v); die("usage: zload pack|load ..."); }
