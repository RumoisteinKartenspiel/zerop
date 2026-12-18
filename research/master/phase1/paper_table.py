"""Paper table (owner 2026-12-17): the 1 B-databank headline table, our compact configurations vs zerop v2 GPU diag and
Foldseek-GPU (no Foldseek CPU row), with ms/query. Writes/replaces the "# Paper table" section at the TOP of
e_review/SUMMARY.md (right after the title line) and e_review/paper_table.md. Every cell is either measured (m) or an
extrapolation (est); "pending" = the job that measures it has not finished.

ms/query columns (batch mode, B = 30 queries per launch unless noted; zerop v2 and Foldseek-GPU are batch runs too):
  ours  = code scan (e2e_timing scan, 32 B, B = 30) + featurize the S shortlist from the compact store (zerop_compact
          expand --gpu, fixed cost / B + marginal cost x unique entries per query in a batch of 30) + z3 from 3Di for S
          + engine SW + 3D (measured: SCOPe e_review/x1 timing JSON; 7.5 M middle stage phase 8 / S4).
          SCOPe: S = 3,000 shortlist, K = 1,000. 7.5 M: S = 30,000 shortlist (x1_20 config), K = 10,000, 3D on 3k.
  1 B   = 7.5 M value with the scan replaced by the 1 B scan (linear in N, two A40 shards in parallel) (est).
  v2    = engine-internal ms of v2 GPU diag + 3D (SCOPe: e_review/v2; 7.5 M: v2 scale, median of 3); 1 B: power-law
          extrapolation of its measured 0.5 -> 7.5 M curve (est).
  Foldseek-GPU = process wall time per query, GPU-resident DB (SCOPe e8/phase 8; 7.5 M phase 8); 1 B power law (est)."""
import os, re, json, math, glob
Z = "/home/noahh/frontier_testbed/zerop_master"; AF = "/home/noahh/frontier_testbed/data/afdb50_sample"; R = Z + "/e_review"
OUT = os.environ.get("PT_OUT", R + "/SUMMARY.md"); NE, NR = 7503768, 1965784514; L = NR / NE; R1B = 1e9 * L; LS = 1949312 / 11211
J = lambda f: json.load(open(f)) if os.path.exists(f) else None
sz = lambda ps: sum(os.path.getsize(f) for p in ps for f in glob.glob(p))
fmt = lambda v, d=1: "pending" if v is None or (isinstance(v, float) and v != v) else f"{v:,.{d}f}"

# ---------------------------------------------------------------- bytes
zc = sz([AF + "/zc/afdb.zf", AF + "/zc/afdb.zoff", AF + "/zc/afdb.zdict", AF + "/zc/afdb.zmod"]) / NR
m2_disk = (sz([AF + "/zc/afdb.*", AF + "/vec/afdb.t0f16", AF + "/vec/afdb.z3i8.npy", AF + "/vec/afdb.z3i8.keys.npy"]) + 4 * NE) / NR
e2e = J(os.environ.get("PT_E2E", R + "/e2e/e2e_timing.json")) or {}
tdi = e2e.get("tdi_bytes", {}).get("B_per_res")          # 3Di is needed to recompute z3 for the rerank; not in the compact store
codec045 = 0.757 + 0.500                                  # h_codec delta 0.45 beam 8: coords + aa + names + offsets (AFDB 150k)
v2b = J(R + "/v2/scale/build_all.json"); v2_disk = v2b["bytes"] / NR; v2_hot = v2b["files"]["afdb_all.diag_d256_b1.diagidx"] / NE
fs_disk = sz([AF + "/fsdb/afdb50", AF + "/fsdb/afdb50_ss", AF + "/fsdb/afdb50_ca", AF + "/fsdb/afdb50_h", AF + "/fsdb/afdb50*.index", AF + "/fsdb/afdb50*.dbtype", AF + "/fsdb/afdb50*.lookup"]) / NR
fs_hot = sz([AF + "/fsdb/afdb50", AF + "/fsdb/afdb50_ss"]) / NE; fsg_disk = fs_disk + fs_hot / L

# ---------------------------------------------------------------- timing parts (ms per query)
def scan_ms(N, bits=256, B=30):
    r = [x for x in e2e.get("scan", []) if x["N"] == N and x["bits"] == bits and x["B"] == B]
    return r[0]["ms_per_query"] if r else None
def feat_total_ms(entries, Lres):
    """featurize `entries` entries of mean length Lres in one expand call: fixed cost (S = 100 run) + marginal per residue"""
    f = e2e.get("featurize", [])
    by = {}
    for x in f:
        if x["rc"] == 0 and x["residues"]: by.setdefault(x["S"], []).append((x["secs"], x["residues"]))
    if 100 not in by or len(by) < 2: return None
    fix = min(s for s, _ in by[100]); big = max(by); sb, rb = min(by[big]); rate = (sb - fix) / max(1, rb - min(r for _, r in by[100]))
    return 1000 * (fix + rate * entries * Lres)
def feat_ms(S, Lres, B=30, share=1.0):
    """per query, batch of B: one expand call over the union of the batch's shortlists (S x share unique per query)"""
    t = feat_total_ms(B * S * share, Lres); return None if t is None else t / B
def z3_ms(S):
    r = {x["S"]: x for x in e2e.get("z3", [])}
    if not r: return None
    k = max(r); return 1000 * (r[k]["read_s"] + r[k]["transform_s"]) * S / k
def share(K, B=300):
    r = [x for x in e2e.get("sharing", []) if x["K"] == K and x["B"] == B and "itq256a" in x["dump"]]
    r1 = [x for x in e2e.get("sharing", []) if x["K"] == K and x["B"] == 1 and "itq256a" in x["dump"]]
    return r[0]["unique_per_query"] / r1[0]["unique_per_query"] if r and r1 else 1.0
def eng_scope(tag):
    t = J(R + f"/x1/{tag}.timing.json"); return t["ms_per_query"] if t else None
def add(*xs): return None if any(x is None for x in xs) else sum(xs)

# engine at 7.5 M: middle stage 10k -> SW -> 3D on 3k (phase 8, 95 ms streaming); S4 resident 88.9 ms (3D on 1k)
ENG75 = 95.0
sh10 = share(10000, 300)   # unique entries per query in a batch of all 300 queries (K = 10,000; proxy for the 30k shortlist)
NQS = 7814   # SCOPe: all TEST queries in one run (as v2 and Foldseek-GPU were timed); the union of shortlists covers the DB,
             # so the whole DB (11,211 entries) is featurized once and z3 computed once, amortized over the queries
def scope_ms(tag):
    ft = feat_total_ms(11211, LS); z = z3_ms(11211)
    return add(scan_ms(11211), None if ft is None else ft / NQS, None if z is None else z * (LS / L) / NQS, eng_scope(tag))
ours_scope = scope_ms("x1_c256_s3000_k1000")
ours_scope_lossy = scope_ms("x1_lossy_d0.45_b8_c256_s3000")
z30 = z3_ms(30000)
ours_75 = add(scan_ms(NE), feat_ms(30000, L, 300, sh10), None if z30 is None else z30 * sh10, ENG75)
scan1b = None
s75 = scan_ms(NE)
if s75 is not None: scan1b = s75 * (1e9 / NE) / 2
ours_1b = None if ours_75 is None or scan1b is None else ours_75 - s75 + scan1b
# speed variant: cold int8 PCA-256 rerank of the 30k shortlist, featurize only K = 3,000 (e2e reduced middle stage)
cold = {x["S"]: x["secs"] for x in e2e.get("cold_pca", [])}
# engine K3000 = SW on the 3k list + 3D on the top 1k (middle2 labels this variant "K3000_swn")
k3s = glob.glob(R + "/e2e/*K3000_afdb.swall.timing.json"); k3r = glob.glob(R + "/e2e/*K3000_swn_afdb.r3d.timing.json")
eng_k3 = None
if k3s and k3r:
    a_, b_ = J(k3s[0]), J(k3r[0])
    if a_ and b_: eng_k3 = a_.get("ms_per_query") + b_.get("ms_per_query")
fast_75 = add(scan_ms(NE), 1000 * cold[30000] if 30000 in cold else None, feat_ms(3000, L, 300, share(3000, 300)), eng_k3)
fast_1b = None if fast_75 is None or scan1b is None else fast_75 - s75 + scan1b

# SP (measured speed fixes, e_review/sp/sp_timing.json): warm int8 PCA-256 rerank in host RAM, zerop_compact v2 expand of the
# real batch union (K = 3,000, B = 300), z3 on the GPU; engine K3000 as above
sp = J(R + "/sp/sp_timing.json") or {}
def sp_feat(K, B, ver="v2"):
    r = [x["ms_per_query"] for x in sp.get("expand", []) if x["K"] == K and x["B"] == B and x["ver"] == ver and x["rc"] == 0]
    return sum(r) / len(r) if r else None
def sp_warm(S, B=30):
    r = [x["ms_per_query"] for x in sp.get("warm_pca", []) if x["S"] == S and x["B"] == B]
    return r[0] if r else None
spd_75 = add(scan_ms(NE), sp_warm(30000), sp_feat(3000, 300), eng_k3)
spd_1b = None if spd_75 is None or scan1b is None else spd_75 - s75 + scan1b
# LZ (lossy store at 7.5 M, e_review/lz): measured B/res of the whole encoded 7.5 M store
lz = J(R + "/lz/store_size.json")
lz_bpr = lz["B_per_res"] if lz else None

# v2 / Foldseek-GPU
v2_scope = 6.1; v2_75 = 557.75
v2rows = {}
for l in open(OUT) if os.path.exists(OUT) else []:
    m = re.match(r"\| (500000|1000000|2000000|5000000|all) \|.*?\| ([\d.]+) \[", l)
    if m and "ms/q diag" not in l: v2rows[m.group(1)] = float(m.group(2))
if "500000" in v2rows and "all" in v2rows:
    a_v2 = math.log(v2rows["all"] / v2rows["500000"]) / math.log(NE / 5e5); v2_75 = v2rows["all"]
else: a_v2 = 0.81
v2_1b = v2_75 * (1e9 / NE) ** a_v2
fsg_scope, fsg_05, fsg_75 = 6.57, 23.0, 94.0; a_fs = math.log(fsg_75 / fsg_05) / math.log(NE / 5e5); fsg_1b = fsg_75 * (1e9 / NE) ** a_fs

# ---------------------------------------------------------------- accuracy
roc = {}
for f in (R + "/x1/headline_x1.md", R + "/v2/headline_v2.md"):
    if os.path.exists(f):
        for l in open(f):
            p = [x.strip() for x in l.split("|")]
            if len(p) > 5 and p[1] and not p[1].startswith(("run", "---")): roc.setdefault(p[1], " / ".join(x.split(" [")[0] for x in p[2:5]))
def pk(files, rx):
    for f in files:
        d = J(f)
        if not d: continue
        for k, v in d.get("methods", {}).items():
            if re.search(rx, k): return v
    return None
PF = [R + "/lz/lz_paired_75M.json", R + "/e2e/e2e_paired_75M.json", R + "/x1/x1_paired_75M.json", R + "/v2/scale/paired_75M.json", R + "/e1/paired_75M.json"]
tm = (J(R + "/e3/pooled_tm.json") or {}).get("scales", {}).get("75M", {}).get("methods", {})
def ptm(rx):
    for k, v in tm.items():
        if re.search(rx, k): return v
    return None
def pcell(rx):
    a = pk(PF, rx); b = ptm(rx)
    s1 = f"{a['P@100']:.3f} / {a['P@1000']:.3f}" if a else "pending"
    s2 = f"{b['P@100_shorter']:.3f} / {b['P@1000_shorter']:.3f}" if b else "pending"
    return s1, s2

rows = [
 ("M2 reference (fp16 t0 + int8 z3 vectors, lossless compact store)", m2_disk, 1284, f"{fmt(5.78, 1)} (m, engine only, expanded DB)", "95 (m, middle stage only; expansion excluded)", f"{fmt(306 + 95, 0)} (est)",
  roc.get("fe6_all_k1000_m2_g35_tmf_r1", "0.914 / 0.673 / 0.216"), pcell(r"sum0\.5\+csls@all_K10000_swn_r3d3000$")),
 ("**Ours: 32 B codes + exact rerank, lossless store**", zc + 33 / L + (tdi or 0), 33, f"{fmt(ours_scope, 1)} (m, sum of stages)" if ours_scope else "pending",
  f"{fmt(ours_75, 0)} (m, sum of stages)" if ours_75 else "pending", f"{fmt(ours_1b, 0)} (est)" if ours_1b else "pending",
  roc.get("x1_c256_s3000_k1000", "pending"), pcell(r"itq256a\+csls>sum0\.5\+csls@0\.004@all_K10000_swn_r3d3000$")),
 ("**Ours: 32 B codes + exact rerank, lossy Cα store (δ 0.45 Å)**", codec045 + 33 / L + (tdi or 0), 33, f"{fmt(ours_scope_lossy, 1)} (m, sum of stages)" if ours_scope_lossy else "pending",
  f"{fmt(ours_75, 0)} (m + est decode)" if ours_75 else "pending", f"{fmt(ours_1b, 0)} (est)" if ours_1b else "pending",
  roc.get("x1_lossy_d0.45_b8_c256_s3000", "pending"), ("not run at 7.5 M (lossy 7.5 M run uses K3000: next row)", "—")),
 ("Ours, lossy Cα store at 7.5 M (δ 0.45 Å, whole store encoded), SW on 3k, 3D on 1k", (lz_bpr + 33 / L + (tdi or 0)) if lz_bpr else None, 33, "—",
  "see speed v2", "see speed v2", "—", pcell(r"^lz_75M:.*K3000_swn$") if lz else ("pending", "pending")),
 ("**Ours, speed v2 (measured): 32 B codes + warm int8 PCA-256 rerank (host RAM) + zerop_compact v2 featurize, SW on 3k (batch 300)**",
  zc + (33 + 256) / L + (tdi or 0), 33, "—", f"{fmt(spd_75, 0)} (m, sum of measured stages)" if spd_75 else "pending",
  f"{fmt(spd_1b, 0)} (est)" if spd_1b else "pending", roc.get("x1_c512_s3000_p256i8_k1000", "pending") + " (64 B codes + PCA rerank)" if roc.get("x1_c512_s3000_p256i8_k1000") else "pending",
  pcell(r"^s1_75M:.*itq256a\+csls>sum0\.5\+csls@0\.004@all_K3000_swn$")),
 ("**Ours, lossy store + speed v2: z3 int8 rebuilt from 3Di on the GPU at load (host RAM only, not on disk)**",
  (lz_bpr + 33 / L + (tdi or 0)) if lz_bpr else None, 33, "—",
  f"{fmt(spd_75, 0)} + lossy decode (not timed)" if spd_75 else "pending", f"{fmt(spd_1b, 0)} + lossy decode (est)" if spd_1b else "pending", "—",
  pcell(r"^lz_75M:.*K3000_swn$") if lz else ("pending", "pending")),
 ("Ours, speed variant: 32 B codes + cold PCA-256 rerank, SW on 3k, lossless", zc + (33 + 256) / L + 0, 33, "—",
  f"{fmt(fast_75, 0)} (m, sum of stages)" if fast_75 else "pending", f"{fmt(fast_1b, 0)} (est)" if fast_1b else "pending", "—",
  pcell(r"^s1_75M:.*itq256a\+csls>sum0\.5\+csls@0\.004@all_K3000_swn$")),
 ("zerop v2 GPU diag + 3D (upstream b369db8)", v2_disk, v2_hot, f"{fmt(v2_scope, 1)} (m)", f"{fmt(v2_75, 0)} (m)", f"{fmt(v2_1b, 0)} (est, α {a_v2:.2f})",
  roc.get("fs:/dev/shm/zerop_master/v2/v2_scope_diag_r3d_r1.tsv:2", "0.910 / 0.662 / 0.200"), pcell(r"^v2_diag_r3d_all$")),
 ("Foldseek-GPU default", fsg_disk, fs_hot, f"{fmt(fsg_scope, 1)} (m)", f"{fmt(fsg_75, 0)} (m)", f"{fmt(fsg_1b, 0)} (est, α {a_fs:.2f})",
  "0.879 / 0.573 / 0.125", pcell(r"^fs_gpu_default_all$")),
]
Lx = ["# Paper table: 1 B-structure databank (auto-generated by phase1/paper_table.py)", "",
      f"Disk B/res measured on the 7.5 M AFDB sample (mean L {L:.0f}); TB at 1 B = B/res x {R1B / 1e9:.0f} G residues. GPU memory = bytes per entry "
      "that must stay resident for Stage 1. ms/query on one A40 (GPU 6), all queries of a benchmark in one run as for zerop v2 and Foldseek-GPU (SCOPe 7,814; 7.5 M 300); (m) measured, (est) extrapolated (see phase1/paper_table.py). "
      "SCOPe = SCOPe40 TEST (7,814 queries, exclusive ROC5 fam / sf / fold). 7.5 M = 300 TEST queries, P@100 / P@1000 under the 0p-TM >= 0.5 truth "
      "and under the independent TM-align truth (shorter chain)." + (f" Our disk B/res includes the 3Di string ({tdi:.2f} B/res, zstd -19) needed to recompute z3 for the rerank." if tdi else " Our disk B/res does not yet include the 3Di string needed to recompute z3 (pending e2e measurement)."), "",
      "| configuration | disk B/res | GPU memory B/entry | disk TB at 1 B | ms/query SCOPe | ms/query 7.5 M | ms/query 1 B | SCOPe TEST ROC5 | 7.5 M P@100 / P@1000 (0p-TM) | 7.5 M P@100 / P@1000 (TM-align) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for name, disk, hot, ms_s, ms75, ms1b, rc, (p1, p2) in rows:
    Lx.append(f"| {name} | {fmt(disk, 2)} | {hot:,.0f} | {fmt(None if disk is None else disk * R1B / 1e12, 2)} | {ms_s} | {ms75} | {ms1b} | {rc} | {p1} | {p2} |")
Lx += ["", "Footnotes:",
       "- Foldseek-GPU largest setting (--max-seqs all, -e inf): SCOPe ROC5 0.897 / 0.602 / 0.136 at 56 ms/query (m); 7.5 M --max-seqs 10000 -e inf: 240 ms/query (m).",
       "- Our 7.5 M ms = scan + featurize of the 30k shortlist from the compact store (union over the batch of 300 queries) + z3 + middle-stage engine 95 ms (m); "
       "the featurizer is the bottleneck (see e_review/e2e/e2e_timing.json, per stage).",
       f"- Stage parts now: scan 7.5 M B=30 {fmt(scan_ms(NE), 2)} ms, B=1 {fmt(scan_ms(NE, 256, 1), 2)} ms; featurize 30k shortlist per query (batch 300) {fmt(feat_ms(30000, L, 300, sh10), 0)} ms, single query {fmt(feat_ms(30000, L, 1, 1.0), 0)} ms; "
       f"z3 30k {fmt(z3_ms(30000), 0)} ms (CPU numpy, unoptimised); cold PCA 30k reads {fmt(1000 * cold[30000] if 30000 in cold else None, 0)} ms; 1 B scan over 2 A40s {fmt(scan1b, 1)} ms (est).",
       f"- Speed v2 (e_review/sp/sp_timing.json, measured on GPU 7, nothing else running): 7.5 M ms = scan {fmt(scan_ms(NE), 2)} + warm int8 z3 rerank of the 30k shortlist from host RAM {fmt(sp_warm(30000), 1)} + zerop_compact v2 expand of the real batch union, K 3,000, batch 300, {fmt(sp_feat(3000, 300), 0)} (v1 {fmt(sp_feat(3000, 300, 'v1'), 0)}) + engine SW 3k / 3D 1k {fmt(eng_k3, 1)}. "
       f"Single query (B = 1) expand: {fmt(sp_feat(3000, 1), 0)} ms. zerop_compact v2 output is byte-identical to v1. The 1 B estimate keeps the per-query expand cost fixed (the batch union is already ~86 % unique at 7.5 M) and swaps in the 1 B scan; with the B = 1 expand cost it would be ~{fmt(add(spd_1b, sp_feat(3000, 1), -sp_feat(3000, 300) if sp_feat(3000, 300) else None), 0)} ms, still below the Foldseek-GPU 1 B estimate. Caveat: the 7.5 M precision in the speed rows is that of the exact t0 + z3 rerank of the 30k list; the z3-only PCA rerank that is timed here was scored on SCOPe only (ROC5 −0.003 / −0.003 / −0.001 vs exact), not at 7.5 M.",
       f"- z3 on the GPU (CuPy) reproduces the CPU int8 codes for 99.999 % of values (max |diff| 1) and is ~21x faster (30k entries: {fmt(1000 * sp['z3_gpu'][-1]['gpu_s'], 0)} vs {fmt(1000 * sp['z3_gpu'][-1]['cpu_s'], 0)} ms), so the 256 B/entry rerank vectors need not be stored: they are rebuilt from the 3Di string at load (~1 min at 7.5 M, ~2 h at 1 B on one A40) and held in host RAM (1.9 GB at 7.5 M, 256 GB at 1 B)." if sp.get("z3_gpu") else "",
       f"- Lossy store (e_review/lz/store_size.json): all 7,503,768 entries encoded with the δ 0.45 Å codec, {fmt(lz_bpr, 3)} B/res for coordinates (+ 33 B/entry codes + 0.30 B/res 3Di = 1.68 B/res). Against the same lossless K 3,000 pipeline the 7.5 M precision is unchanged under the TM-align truth and drops by at most 0.005 under the 0p-TM truth (P@100 0.874 to 0.869)." if lz else "",
       ""]
txt = "\n".join(Lx) + "\n<!-- end paper table -->"
open(os.environ.get("PT_MD", R + "/paper_table.md"), "w").write(txt + "\n")
S = open(OUT).read() if os.path.exists(OUT) else ""
S = re.sub(r"\n*# Paper table: 1 B-structure databank.*?<!-- end paper table -->\n*", "\n\n", S, flags=re.S)
lines = S.split("\n", 1)
S = lines[0] + "\n\n" + txt + "\n" + (lines[1] if len(lines) > 1 else "")
open(OUT + ".tmp", "w").write(S); os.replace(OUT + ".tmp", OUT)
print(txt)
