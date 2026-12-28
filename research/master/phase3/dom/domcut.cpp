// domcut: cuts chains into structural domains from C-alpha contacts (recursive cuts with the fewest contacts between the two parts, as in PDP, Alexandrov & Shindyalov 2003).
//   domcut stats IN.coords.bin                     per chain: length, lowest cut ratio, contacts per residue (calibration on single domains)
//   domcut cut FSDB ROWS.u32 THR CMIN OUT [--equal]   pieces of the listed rows (order of the index) that are cut or trimmed: OUT.coords.bin, OUT.3di (one line each), OUT.owner.u32 (row).
//                                                  --equal: control, the same number of pieces per chain with equal lengths
// contact: C-alpha distance < 10 A, sequence distance > 3. Cut ratio: contacts between the parts / (n1 n2)^0.43, divided by all contacts / n^0.86. A part has at least MINP residues; the inner part of a double
// cut must have its two ends within 12 A. A piece of n residues is cut while its lowest ratio is below THR (n/100)^-1.223 (THR 0.262: 10 % of the SCOPe domains of the development folds are cut, 9 % of the test folds). Pieces with fewer than CMIN contacts per residue (disordered) are dropped.
#define main zcodec_main
#include "../../h_codec/src/zcodec.cpp"
#undef main
#include <algorithm>
static const int MINP = 40;
struct Cut { double r = 1e9; int a = 0, b = 0; };   // b = 0: single cut before a; otherwise a..b-1 is the inner part
struct Chain { const float* x; };
static Cut best(const float* x, const vector<int>& id, double& perres, vector<int>& P) {
    const int n = id.size(); Cut c; P.assign((size_t)(n + 1) * (n + 1), 0); auto p = [&](int i, int j) -> int& { return P[(size_t)i * (n + 1) + j]; };
    for (int i = 0; i < n; ++i) { int row = 0; const float* a = x + 3 * (size_t)id[i]; for (int j = 0; j < n; ++j) { const float* b = x + 3 * (size_t)id[j]; if (abs(id[i] - id[j]) > 3) { float d = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]); row += d < 100.f; } p(i + 1, j + 1) = p(i, j + 1) + row; } }
    const double tot = p(n, n) / 2.0; perres = 2 * tot / n; if (n < 2 * MINP || tot == 0) return c; const double ref = tot / std::pow(n, 0.86); static thread_local vector<double> w; if ((int)w.size() <= n) for (int i = w.size(); i <= n; ++i) w.push_back(std::pow(std::max(i, 1), 0.43));
    for (int k = MINP; k + MINP <= n; ++k) { const double r = (p(k, n) - p(k, k)) / (w[k] * w[n - k]) / ref; if (r < c.r) c = {r, k, 0}; }
    for (int a = 1; a < n; a += 2) for (int b = a + MINP; b < n && n - (b - a) >= MINP; b += 2) { const float *u = x + 3 * (size_t)id[a], *v = x + 3 * (size_t)id[b - 1]; float d = (u[0] - v[0]) * (u[0] - v[0]) + (u[1] - v[1]) * (u[1] - v[1]) + (u[2] - v[2]) * (u[2] - v[2]); if (d > 144.f) continue;
        const int in = p(b, b) - p(a, b) - p(b, a) + p(a, a), all = p(b, n) - p(a, n); const double r = (all - in) / (w[b - a] * w[n - b + a]) / ref; if (r < c.r) c = {r, a, b}; }
    return c;
}
static void split(const float* x, vector<int> id, double thr, double cmin, vector<vector<int>>& out, vector<int>& P) {
    double pr; Cut c = best(x, id, pr, P); if (c.r >= thr * std::pow(id.size() / 100.0, -1.223)) { if (pr >= cmin && (int)id.size() >= MINP) out.push_back(id); return; }
    if (!c.b) { split(x, vector<int>(id.begin(), id.begin() + c.a), thr, cmin, out, P); split(x, vector<int>(id.begin() + c.a, id.end()), thr, cmin, out, P); }
    else { vector<int> o(id.begin(), id.begin() + c.a); o.insert(o.end(), id.begin() + c.b, id.end()); split(x, vector<int>(id.begin() + c.a, id.begin() + c.b), thr, cmin, out, P); split(x, o, thr, cmin, out, P); }
}
int main(int c, char** v) {
    const string m = c > 1 ? v[1] : "";
    if (m == "stats") { vector<Entry> es = read_coords_bin(v[2]); vector<string> o(es.size());
#pragma omp parallel
        { vector<int> P;
#pragma omp for schedule(dynamic, 16)
          for (size_t i = 0; i < es.size(); ++i) { vector<int> id(es[i].seq.size()); for (size_t k = 0; k < id.size(); ++k) id[k] = k; double pr; Cut q = best(es[i].ca.data(), id, pr, P); char t[200]; snprintf(t, 200, "%s\t%zu\t%.4f\t%.3f\n", es[i].name.c_str(), id.size(), q.r, pr); o[i] = t; } }
        for (auto& s : o) fputs(s.c_str(), stdout); return 0; }
    if (m != "cut" || c < 7) die("usage: domcut stats|cut");
    const string db = v[2], out = v[6]; const double thr = atof(v[4]), cmin = atof(v[5]); const bool eq = has_flag(c, v, "--equal"); Map R(v[3]); const uint32_t* row = (const uint32_t*)R.p; const size_t n = R.n / 4;
    auto ia = read_index(db + ".index"), ic = read_index(db + "_ca.index"), is = read_index(db + "_ss.index"); if (ia.size() != ic.size() || ia.size() != is.size()) die("index sizes differ"); Map A(db), C(db + "_ca"), S(db + "_ss"); vector<vector<Entry>> E(n); vector<vector<string>> T(n); size_t ncut = 0, ntrim = 0, np = 0, bad = 0;
#pragma omp parallel reduction(+ : ncut, ntrim, np, bad)
    { vector<int> P; vector<float> x;
#pragma omp for schedule(dynamic, 32)
      for (size_t i = 0; i < n; ++i) { const uint32_t r = row[i]; const int L = ia[r].second.len - 2; if (ic[r].second.len != 6ull * L + 8 || ia[r].first != ic[r].first || ia[r].first != is[r].first) { ++bad; continue; } if (L < 2 * MINP) continue; x.resize(3 * (size_t)L);
          const uint8_t* q = C.p + ic[r].second.off; for (int a = 0; a < 3; ++a) { int32_t s; memcpy(&s, q, 4); q += 4; int64_t t = s; x[a] = t / 1000.f; for (int j = 1; j < L; ++j) { int16_t d; memcpy(&d, q, 2); q += 2; t += d; x[3 * (size_t)j + a] = t / 1000.f; } }
          vector<int> id(L); for (int k = 0; k < L; ++k) id[k] = k; vector<vector<int>> D; split(x.data(), id, thr, cmin, D, P); if (D.empty() || (D.size() == 1 && (int)D[0].size() == L)) continue; if (D.size() > 1) ++ncut; else ++ntrim; if (eq) { const int k = std::max<int>(2, D.size()); D.assign(k, {}); for (int j = 0; j < L; ++j) D[(long)j * k / L].push_back(j); }
          const char *a = (const char*)A.p + ia[r].second.off, *t = (const char*)S.p + is[r].second.off; for (auto& d : D) { Entry e; e.name = "r" + std::to_string(r); string s; for (int k : d) { e.seq += a[k]; s += t[k]; for (int g = 0; g < 3; ++g) e.ca.push_back(x[3 * (size_t)k + g]); } E[i].push_back(std::move(e)); T[i].push_back(std::move(s)); ++np; } } }
    vector<Entry> all; vector<uint32_t> own; FILE* f = fopen((out + ".3di").c_str(), "w"); if (!f) die("out"); all.reserve(np); for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < E[i].size(); ++k) { all.push_back(std::move(E[i][k])); own.push_back(row[i]); fprintf(f, "%s\n", T[i][k].c_str()); } fclose(f);
    write_coords_bin(out + ".coords.bin", all); f = fopen((out + ".owner.u32").c_str(), "wb"); fwrite(own.data(), 4, own.size(), f); fclose(f); printf("{\"chains\": %zu, \"cut\": %zu, \"trimmed\": %zu, \"pieces\": %zu, \"bad\": %zu}\n", n, ncut, ntrim, np, bad); return 0;
}
