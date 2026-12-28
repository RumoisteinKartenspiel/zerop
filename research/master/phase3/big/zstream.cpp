// zstream: C-alpha member of a Foldseek database read from a (truncated) stream -> compact stores, without the coordinates ever being on disk.
//   ... | zstream encode  MODEL.zcm FSDB OUTPREFIX THREADS ENTRIES_PER_STORE [--raw]    writes OUTPREFIX<k>.{zcd,zci,znm,z3d}, same settings as zcodec encode --beam 8 --kappa 0.2
//   ... | zstream extract KEYS.txt  FSDB OUT_CA [--raw]                                 keeps the original records of the listed keys: OUT_CA, OUT_CA.index (key, offset, length)
// stdin: the tar stream (members before afdb50_ca are skipped) or, with --raw, the bytes of the _ca file. FSDB needs aa, _ss, _h and their indexes. A record of L residues has 6 L + 8 bytes (int32 start and
// int16 differences per axis, 1/1000 A) and follows the order of the sequence file. The last, incomplete record is dropped.
#define main zcodec_main
#include "../../h_codec/src/zcodec.cpp"
#undef main
#include <algorithm>
struct Row { uint32_t key, L; uint64_t aa, h; uint32_t hl; };
static bool rd(void* p, size_t n) { char* q = (char*)p; while (n) { ssize_t k = read(0, q, n); if (k < 0) die("read"); if (!k) return false; q += k; n -= k; } return true; }
static void skip(size_t n) { static vector<char> b(1 << 24); while (n) { size_t k = std::min(n, b.size()); if (!rd(b.data(), k)) die("stream ended before the C-alpha member"); n -= k; } }
static void seek_ca() { char h[512]; for (;;) { if (!rd(h, 512) || !h[0]) die("no C-alpha member"); h[99] = 0; const char* s = strrchr(h, '/'); string nm = s ? s + 1 : h; size_t n = 0; const uint8_t* f = (const uint8_t*)h + 124; if (f[0] & 0x80) for (int i = 1; i < 12; ++i) n = n << 8 | f[i]; else n = strtoull((const char*)f, nullptr, 8);
    if (nm == "afdb50_ca") { fprintf(stderr, "C-alpha member: %zu bytes\n", n); return; } skip((n + 511) / 512 * 512); } }
static vector<Row> rows(const string& db) { auto ia = read_index(db + ".index"), ih = read_index(db + "_h.index"); if (ia.size() != ih.size()) die("index sizes differ"); vector<Row> r(ia.size());
    for (size_t i = 0; i < r.size(); ++i) { if (ia[i].first != ih[i].first) die("keys differ"); r[i] = {ia[i].first, (uint32_t)ia[i].second.len - 2, ia[i].second.off, ih[i].second.off, (uint32_t)ih[i].second.len}; }
    std::stable_sort(r.begin(), r.end(), [](const Row& a, const Row& b) { return a.aa < b.aa; }); return r; }
static int encode(int c, char** v) {
    if (c < 7) die("usage"); CModel md = load_model(v[2]); const string db = v[3], out = v[4]; const int th = atoi(v[5]); const size_t per = strtoull(v[6], 0, 10), SUB = 200000; const bool raw = has_flag(c, v, "--raw"); omp_set_num_threads(th);
    vector<Row> R = rows(db); Map A(db), S(db + "_ss"), H(db + "_h"); if (!raw) seek_ca(); EncOpt o; o.lam = 0.2 * md.delta * md.delta; o.beam = 8; o.aa = true; o.rcand = 1;
    uint8_t code[256]; memset(code, 20, 256); { const char* al = "ACDEFGHIKLMNPQRSTVWYX"; for (int i = 0; al[i]; ++i) { code[(uint8_t)al[i]] = i; code[(uint8_t)tolower(al[i])] = i + 32; } }
    size_t i = 0, nres = 0, odd = 0, nbond = 0; double sse = 0, T0 = now(); bool end = false; vector<uint8_t> buf; vector<uint64_t> off;
    for (int st = 0; !end && i < R.size(); ++st) { const size_t i0 = i; vector<Entry> es; vector<EncRes> er; vector<uint8_t> tdi;
        while (!end && i < R.size() && i - i0 < per) { size_t m = std::min({SUB, R.size() - i, per - (i - i0)}); off.assign(1, 0); for (size_t k = 0; k < m; ++k) off.push_back(off.back() + 6ull * R[i + k].L + 8); buf.resize(off[m]);
            size_t got = 0; while (got < off[m]) { ssize_t k = read(0, &buf[got], off[m] - got); if (k < 0) die("read"); if (!k) { end = true; break; } got += k; }
            if (end) m = std::upper_bound(off.begin(), off.end(), got) - off.begin() - 1; if (!m) break;
            const size_t b = es.size(); es.resize(b + m); er.resize(b + m); vector<uint64_t> ro(m + 1, tdi.size()); for (size_t k = 0; k < m; ++k) ro[k + 1] = ro[k] + R[i + k].L; tdi.resize(ro[m]);
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : odd, nbond, sse, nres)
            for (size_t k = 0; k < m; ++k) { const Row& r = R[i + k]; Entry& e = es[b + k]; const int L = r.L; if (L < 3) die("entry with fewer than 3 residues"); e.seq.assign((const char*)A.p + r.aa, L); string hd((const char*)H.p + r.h, r.hl); e.name = hd.substr(0, hd.find_first_of(string(" \t\n\0", 4)));
                e.ca.resize(3 * (size_t)L); const uint8_t* q = &buf[off[k]]; for (int a = 0; a < 3; ++a) { int32_t s; memcpy(&s, q, 4); q += 4; int64_t x = s; e.ca[a] = (float)((double)x / 1000.0); for (int j = 1; j < L; ++j) { int16_t d; memcpy(&d, q, 2); q += 2; x += d; e.ca[3 * j + a] = (float)((double)x / 1000.0); } }
                breaks_from_ca(e); if (e.brk.size() * 10 > (size_t)L) ++odd; encode_entry(md, e, o, er[b + k]); sse += er[b + k].sse; nres += L; nbond += L - 1; vector<float>().swap(e.ca); vector<int32_t>().swap(er[b + k].dec); for (int j = 0; j < L; ++j) tdi[ro[k] + j] = code[S.p[r.aa + j]]; }
            if (odd * 20 > nres / 100 + 1000) die("too many broken chains: the stream is out of step with the index"); i += m; }
        if (es.empty()) break; const string p = out + std::to_string(st); { vector<vector<uint8_t>*> pay(es.size()); for (size_t k = 0; k < es.size(); ++k) pay[k] = &er[k].payload; Store s; write_store(p, es, pay, true, s); }
        const size_t B = 1u << 24, nb = (tdi.size() + B - 1) / B; vector<vector<uint8_t>> z(nb);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = 0; k < nb; ++k) { size_t m = std::min(B, tdi.size() - k * B); z[k].resize(ZSTD_compressBound(m)); size_t g = ZSTD_compress(z[k].data(), z[k].size(), &tdi[k * B], m, 19); if (ZSTD_isError(g)) die("zstd"); z[k].resize(g); }
        FILE* f = fopen((p + ".z3d").c_str(), "wb"); if (!f) die("out"); uint32_t h[2] = {(uint32_t)es.size(), (uint32_t)nb}; uint64_t N = tdi.size(), e = 0; fwrite("Z3D1", 1, 4, f); fwrite(h, 4, 2, f); fwrite(&N, 8, 1, f); for (auto& x : z) { e += x.size(); fwrite(&e, 8, 1, f); } for (auto& x : z) fwrite(x.data(), 1, x.size(), f); if (fclose(f)) die("write z3d");
        printf("{\"store\": %d, \"entries\": %zu, \"residues\": %zu, \"total_entries\": %zu, \"total_residues\": %zu, \"rmsd\": %.4f, \"entries_over_10pct_breaks\": %zu, \"s\": %.0f}\n", st, es.size(), tdi.size(), i, nres, std::sqrt(sse / nres), odd, now() - T0); fflush(stdout); }
    printf("{\"done\": true, \"entries\": %zu, \"of\": %zu, \"residues\": %zu, \"stream_complete\": %s, \"s\": %.0f}\n", i, R.size(), nres, end ? "false" : "true", now() - T0); return 0;
}
static int extract(int c, char** v) {
    if (c < 5) die("usage"); vector<bool> want; { FILE* f = fopen(v[2], "r"); if (!f) die("keys"); size_t k; while (fscanf(f, "%zu", &k) == 1) { if (k >= want.size()) want.resize(2 * k + 1); want[k] = true; } fclose(f); }
    vector<Row> R = rows(v[3]); if (!has_flag(c, v, "--raw")) seek_ca(); string out = v[4]; FILE *f = fopen(out.c_str(), "wb"), *x = fopen((out + ".index").c_str(), "w"); if (!f || !x) die("out"); vector<char> b; size_t o = 0, n = 0;
    vector<char> io(1 << 24); setvbuf(f, io.data(), _IOFBF, io.size()); vector<char> in(1 << 25); size_t p = 0, e = 0; bool end = false;
    for (const Row& r : R) { const size_t m = 6ull * r.L + 8; if (m > in.size()) die("record"); while (e - p < m && !end) { memmove(in.data(), &in[p], e - p); e -= p; p = 0; ssize_t k = read(0, &in[e], in.size() - e); if (k < 0) die("read"); if (!k) end = true; e += k; } if (e - p < m) break;
        if (r.key < want.size() && want[r.key]) { if (fwrite(&in[p], 1, m, f) != m) die("write"); fprintf(x, "%u\t%zu\t%zu\n", r.key, o, m); o += m; ++n; } p += m; }
    if (fclose(f) || fclose(x)) die("write"); printf("{\"kept\": %zu, \"bytes\": %zu}\n", n, o); return 0;
}
int main(int c, char** v) { string m = c > 1 ? v[1] : ""; if (m == "encode") return encode(c, v); if (m == "extract") return extract(c, v); die("usage: zstream encode|extract ..."); }
