// tarsample: read a tar stream (Foldseek/MMseqs2 DB tarball, already decompressed) on stdin and keep a
// deterministic random subset of entries, selected by a hash of the integer key: keep iff splitmix64(key) < f*2^64.
// The rule is the same for every member, so aa / 3Di / CA / header DBs stay consistent without coordination.
//  - X.index members are parsed and kept in memory; a filtered, re-offset X.index is written once the data is done.
//  - data member X whose X.index is already known: filtered while streaming.
//  - data member whose index is not yet known: written raw to RAWDIR, filtered at the end (then deleted).
//  - *.lookup and *_mapping (text "key\t..."): lines filtered by key.
//  - other members smaller than CUTOFF: copied as is.
// Usage: tarsample OUTDIR RAWDIR FRACTION [ACCESSIONS.txt] < stream.tar
// With ACCESSIONS, keys whose lookup name AF-<acc>-... has <acc> in the list are kept too (lookup must precede data).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <sys/stat.h>

static double FRAC;
static uint64_t THR;
static inline uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
#include <unordered_set>
static std::unordered_set<uint64_t> EXTRA;   // keys selected by name (e.g. AFDB cluster representatives)
static std::unordered_set<std::string> ACC;  // accessions to keep
static inline bool keep(uint64_t k) { return mix(k) < THR || (!EXTRA.empty() && EXTRA.count(k)); }

struct Ent { uint64_t key, off, len; };
static std::map<std::string, std::vector<Ent>> IDX;   // selected entries per DB name (sorted by offset)
static std::map<std::string, uint64_t> IDXN;           // total entries per index
static std::string OUT, RAW;
static std::vector<std::string> PENDING;               // raw data members waiting for their index

static void die(const char* m) { fprintf(stderr, "FATAL %s\n", m); exit(1); }
static void rd(void* p, size_t n) { if (fread(p, 1, n, stdin) != n) die("short read"); }
static uint64_t parse_size(const unsigned char* f) {
  if (f[0] & 0x80) { uint64_t v = 0; for (int i = 1; i < 12; i++) v = (v << 8) | f[i]; return v; }
  char b[13]; memcpy(b, f, 12); b[12] = 0; return strtoull(b, nullptr, 8);
}
static bool ends(const std::string& s, const char* e) { size_t n = strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }
static std::string base(const std::string& s) { size_t p = s.rfind('/'); return p == std::string::npos ? s : s.substr(p + 1); }

static void parse_index(const std::string& db, const char* buf, size_t n) {
  std::vector<Ent> v; uint64_t tot = 0; const char* p = buf; const char* e = buf + n;
  while (p < e) {
    char* q; uint64_t k = strtoull(p, &q, 10); uint64_t o = strtoull(q + 1, &q, 10); uint64_t l = strtoull(q + 1, &q, 10);
    while (q < e && *q != '\n') q++;
    p = q + 1; tot++;
    if (keep(k)) v.push_back({k, o, l});
  }
  std::sort(v.begin(), v.end(), [](const Ent& a, const Ent& b) { return a.off < b.off; });
  IDX[db] = v; IDXN[db] = tot;
  fprintf(stderr, "index %s: %lu entries, kept %zu\n", db.c_str(), (unsigned long)tot, v.size());
}

// Output state per DB: entries are copied piece by piece (split data files X.0, X.1, ... have global offsets).
struct OutState { FILE* fo = nullptr; uint64_t newoff = 0, base = 0; size_t i = 0; int nextpiece = 0; std::vector<Ent> outidx; };
static std::map<std::string, OutState> OS;
template <class G> static void filter_piece(const std::string& db, uint64_t size, G get) {
  auto& v = IDX[db]; auto& S = OS[db];
  if (!S.fo) { S.fo = fopen((OUT + "/" + db).c_str(), "wb"); if (!S.fo) die("open out"); }
  uint64_t pos = S.base, end = S.base + size; std::vector<char> buf(1 << 20);
  while (pos < end) {
    uint64_t next = (S.i < v.size() && v[S.i].off < end) ? v[S.i].off : end;
    if (next < pos) die("overlapping entries");
    while (pos < next) { uint64_t n = std::min<uint64_t>(buf.size(), next - pos); get(buf.data(), n); pos += n; }
    if (pos >= end) break;
    uint64_t L = v[S.i].len, done = 0;
    if (pos + L > end) die("entry spans piece end");
    while (done < L) { uint64_t n = std::min<uint64_t>(buf.size(), L - done); get(buf.data(), n); fwrite(buf.data(), 1, n, S.fo); done += n; }
    pos += L; S.outidx.push_back({v[S.i].key, S.newoff, L}); S.newoff += L; S.i++;
  }
  S.base = end; S.nextpiece++;
  fprintf(stderr, "piece of %s done: %zu/%zu entries so far, %lu bytes\n", db.c_str(), S.i, v.size(), (unsigned long)S.newoff);
}
static void finish_db(const std::string& db) {
  auto& S = OS[db]; auto& v = IDX[db];
  fclose(S.fo); S.fo = nullptr;
  if (S.i != v.size()) fprintf(stderr, "WARNING %s: %zu of %zu selected entries copied\n", db.c_str(), S.i, v.size());
  std::sort(S.outidx.begin(), S.outidx.end(), [](const Ent& a, const Ent& b) { return a.key < b.key; });
  FILE* fi = fopen((OUT + "/" + db + ".index").c_str(), "w");
  for (auto& e : S.outidx) fprintf(fi, "%lu\t%lu\t%lu\n", (unsigned long)e.key, (unsigned long)e.off, (unsigned long)e.len);
  fclose(fi);
  fprintf(stderr, "data %s: %zu entries, %lu bytes\n", db.c_str(), S.outidx.size(), (unsigned long)S.newoff);
}
// split "X.N" -> (X, N); returns N=-1 if not a piece name
static int piece_of(const std::string& b, std::string& db) {
  size_t p = b.rfind('.'); if (p == std::string::npos || p + 1 >= b.size()) { db = b; return -1; }
  for (size_t j = p + 1; j < b.size(); j++) if (b[j] < '0' || b[j] > '9') { db = b; return -1; }
  db = b.substr(0, p); return atoi(b.c_str() + p + 1);
}

static void filter_lines(FILE* fo, const char* buf, size_t n, std::string& carry) {
  // process complete lines; carry the partial tail
  size_t start = 0;
  std::string tmp;
  const char* b = buf;
  if (!carry.empty()) {
    const char* nl = (const char*)memchr(b, '\n', n);
    if (!nl) { carry.append(b, n); return; }
    carry.append(b, nl - b + 1);
    if (keep(strtoull(carry.c_str(), nullptr, 10))) fwrite(carry.data(), 1, carry.size(), fo);
    carry.clear(); start = nl - b + 1;
  }
  while (start < n) {
    const char* nl = (const char*)memchr(b + start, '\n', n - start);
    if (!nl) { carry.assign(b + start, n - start); return; }
    size_t len = nl - (b + start) + 1;
    if (keep(strtoull(b + start, nullptr, 10))) fwrite(b + start, 1, len, fo);
    start += len;
  }
}

int main(int argc, char** argv) {
  if (argc < 4) die("usage: tarsample OUTDIR RAWDIR FRACTION");
  OUT = argv[1]; RAW = argv[2]; FRAC = atof(argv[3]);
  if (argc > 4) { FILE* fa = fopen(argv[4], "r"); char l[256]; while (fgets(l, sizeof l, fa)) { l[strcspn(l, "\r\n")] = 0; if (*l) ACC.insert(l); } fclose(fa);
    fprintf(stderr, "%zu accessions to keep\n", ACC.size()); }
  THR = (uint64_t)(FRAC * 18446744073709551615.0);
  mkdir(OUT.c_str(), 0775); mkdir(RAW.c_str(), 0775);
  unsigned char h[512]; std::string longname;
  std::vector<char> buf(1 << 22);
  FILE* manifest = fopen((OUT + "/MEMBERS.txt").c_str(), "w");
  while (true) {
    rd(h, 512);
    bool zero = true; for (int i = 0; i < 512; i++) if (h[i]) { zero = false; break; }
    if (zero) break;
    uint64_t size = parse_size(h + 124); char type = h[156];
    std::string name;
    if (!longname.empty()) { name = longname; longname.clear(); }
    else {
      char nb[101]; memcpy(nb, h, 100); nb[100] = 0; name = nb;
      if (!memcmp(h + 257, "ustar", 5) && h[345]) { char pb[156]; memcpy(pb, h + 345, 155); pb[155] = 0; name = std::string(pb) + "/" + name; }
    }
    uint64_t pad = (512 - size % 512) % 512;
    if (type == 'L') { std::string s(size, 0); rd(&s[0], size); rd(buf.data(), pad); longname = s.c_str(); continue; }
    std::string b = base(name);
    fprintf(manifest, "%s\t%c\t%lu\n", name.c_str(), type ? type : '0', (unsigned long)size); fflush(manifest);
    fprintf(stderr, "member %s type %c size %lu\n", name.c_str(), type ? type : '0', (unsigned long)size);
    if (type != '0' && type != 0) { uint64_t r = size + pad; while (r) { uint64_t n = std::min<uint64_t>(r, buf.size()); rd(buf.data(), n); r -= n; } continue; }
    if (ends(b, ".index")) {
      std::vector<char> ib(size); rd(ib.data(), size); rd(buf.data(), pad);
      parse_index(b.substr(0, b.size() - 6), ib.data(), size);
      continue;
    }
    if (ends(b, ".lookup") && !ACC.empty()) {
      std::vector<char> lb(size); rd(lb.data(), size); rd(buf.data(), pad);
      const char* p = lb.data(); const char* e = p + size; uint64_t nl = 0;
      while (p < e) {
        const char* q = (const char*)memchr(p, '\n', e - p); if (!q) q = e;
        char* t; uint64_t k = strtoull(p, &t, 10);
        const char* nm = t + 1; const char* nme = (const char*)memchr(nm, '\t', q - nm); if (!nme) nme = q;
        std::string name(nm, nme - nm);
        size_t a = name.find("AF-"); if (a != std::string::npos) { size_t z = name.find('-', a + 3);
          if (z != std::string::npos && ACC.count(name.substr(a + 3, z - a - 3))) EXTRA.insert(k); }
        p = q + 1; nl++;
      }
      fprintf(stderr, "lookup %s: %lu lines, %zu keys selected by accession\n", b.c_str(), (unsigned long)nl, EXTRA.size());
      FILE* fo = fopen((OUT + "/" + b).c_str(), "wb"); std::string carry;
      filter_lines(fo, lb.data(), size, carry); fclose(fo);
      FILE* fx = fopen((OUT + "/extra_keys.txt").c_str(), "w"); for (auto k : EXTRA) fprintf(fx, "%lu\n", (unsigned long)k); fclose(fx);
      continue;
    }
    if (ends(b, ".lookup") || ends(b, "_mapping") || ends(b, "_taxonomy")) {
      FILE* fo = fopen((OUT + "/" + b).c_str(), "wb"); std::string carry; uint64_t r = size;
      while (r) { uint64_t n = std::min<uint64_t>(r, buf.size()); rd(buf.data(), n); filter_lines(fo, buf.data(), n, carry); r -= n; }
      rd(buf.data(), pad); fclose(fo); continue;
    }
    bool isdata = !ends(b, ".dbtype") && !ends(b, ".version") && !ends(b, ".source") && size > (getenv("TS_MINDATA") ? strtoull(getenv("TS_MINDATA"),0,10) : 1000000ULL);
    std::string db; int pc = piece_of(b, db);
    if (pc < 0) db = b;
    bool known = isdata && IDX.count(db) && (pc < 0 ? OS[db].nextpiece == 0 : OS[db].nextpiece == pc);
    if (known) {
      filter_piece(db, size, [&](char* p, uint64_t n) { rd(p, n); });
      if (pc < 0) finish_db(db);
      rd(buf.data(), pad); continue;
    }
    std::string dst = isdata ? RAW + "/" + b : OUT + "/" + b;
    if (isdata) PENDING.push_back(b);
    FILE* fo = fopen(dst.c_str(), "wb"); uint64_t r = size;
    while (r) { uint64_t n = std::min<uint64_t>(r, buf.size()); rd(buf.data(), n); fwrite(buf.data(), 1, n, fo); r -= n; }
    rd(buf.data(), pad); fclose(fo);
  }
  fclose(manifest);
  // post-hoc filtering of data members that came before their index (pieces in numeric order)
  std::sort(PENDING.begin(), PENDING.end(), [](const std::string& a, const std::string& b) {
    std::string da, dbb; int pa = piece_of(a, da), pb = piece_of(b, dbb);
    if (pa < 0) da = a; if (pb < 0) dbb = b; return da != dbb ? da < dbb : pa < pb; });
  for (auto& b : PENDING) {
    std::string db; int pc = piece_of(b, db); if (pc < 0 || !IDX.count(db)) db = b;
    if (!IDX.count(db)) { std::string src = RAW + "/" + b, dst = OUT + "/" + b; rename(src.c_str(), dst.c_str());
      fprintf(stderr, "no index for %s, kept as is\n", b.c_str()); continue; }
    if (pc >= 0 && db != b && OS[db].nextpiece != pc) { fprintf(stderr, "WARNING piece order %s\n", b.c_str()); }
    std::string src = RAW + "/" + b;
    FILE* fi = fopen(src.c_str(), "rb"); struct stat st; stat(src.c_str(), &st);
    filter_piece(db, st.st_size, [&](char* q, uint64_t n) { if (fread(q, 1, n, fi) != n) die("short raw"); });
    fclose(fi); remove(src.c_str());
  }
  for (auto& kv : OS) if (kv.second.fo) finish_db(kv.first);
  // indices without data in this tar (e.g. split data): write the filtered index as is
  for (auto& kv : IDX) {
    std::string f = OUT + "/" + kv.first + ".index"; struct stat st;
    if (stat(f.c_str(), &st) == 0) continue;
    fprintf(stderr, "WARNING index %s had no data member; writing filtered original offsets to %s.index.orig\n", kv.first.c_str(), kv.first.c_str());
    FILE* fi = fopen((f + ".orig").c_str(), "w");
    auto v = kv.second; std::sort(v.begin(), v.end(), [](const Ent& a, const Ent& b) { return a.key < b.key; });
    for (auto& e : v) fprintf(fi, "%lu\t%lu\t%lu\n", (unsigned long)e.key, (unsigned long)e.off, (unsigned long)e.len);
    fclose(fi);
  }
  fprintf(stderr, "DONE\n");
  return 0;
}
