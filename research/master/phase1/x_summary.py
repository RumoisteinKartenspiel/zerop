"""Append the "1 B projection" section (X1-X4, owner 2026-12-17: judge everything at a 1 B-structure databank, bytes per
residue first) to e_review/SUMMARY.md; replaces its own section. Called at the end of v2_summary.py, or alone.

Sizes are measured on the 7.5 M AFDB sample (7,503,768 entries, 1,965,784,514 residues, mean L 262) and on the codec
operating points (h_codec/RESULTS.md, AFDB 150k rates); a 1 B databank is taken as 1e9 entries x 262 residues.
Hot = bytes per entry that must stay in GPU/host memory for Stage 1 (scanned for every query); cold = read only for
candidates. A40 = 48 GB (44 GB usable assumed). ms columns marked (est) are extrapolations, the rest measured."""
import os, json, re, math, glob
Z = "/home/noahh/frontier_testbed/zerop_master"; AF = "/home/noahh/frontier_testbed/data/afdb50_sample"
O = Z + "/e_review/x1"; OUT = Z + "/e_review/SUMMARY.md"; V2 = Z + "/e_review/v2/scale/build_all.json"
NE, NR = 7503768, 1965784514; L = NR / NE; R1B = 1e9 * L
sz = lambda ps: sum(os.path.getsize(f) for p in ps for f in glob.glob(p))
J = lambda f: json.load(open(f)) if os.path.exists(f) else None

zc_coords = sz([AF + "/zc/afdb.zf", AF + "/zc/afdb.zoff", AF + "/zc/afdb.zdict", AF + "/zc/afdb.zmod"]) / NR
ours_now = (sz([AF + "/zc/afdb.*", AF + "/vec/afdb.t0f16", AF + "/vec/afdb.z3i8.npy", AF + "/vec/afdb.z3i8.keys.npy"]) + 4 * NE) / NR
fs_disk = sz([AF + "/fsdb/afdb50", AF + "/fsdb/afdb50_ss", AF + "/fsdb/afdb50_ca", AF + "/fsdb/afdb50_h", AF + "/fsdb/afdb50*.index", AF + "/fsdb/afdb50*.dbtype", AF + "/fsdb/afdb50*.lookup"]) / NR
fs_aa3di = sz([AF + "/fsdb/afdb50", AF + "/fsdb/afdb50_ss"]) / NE          # bytes/entry Foldseek-GPU keeps on the GPU (padded copy ~ this)
b = J(V2); v2_disk = b["bytes"] / NR if b else float("nan"); v2_hot = b["files"]["afdb_all.diag_d256_b1.diagidx"] / NE if b else float("nan")
# codec (h_codec AFDB 150k, beam 8): coords + aa + names + offsets, B/res at L 268 (per-entry part converted to L 262 below)
codec = {"0.37": (0.811 + 0.500, 0.197), "0.45": (0.757 + 0.500, 0.225), "0.60": (0.678 + 0.500, 0.297)}
# S3: 64 B sign-code scan, one A40: 0.0305 ms per 1 M entries (device-resident, B 2048); 32 B assumed half (est)
s1_64 = 0.0305; ms_1b = lambda per_m, gpus: per_m * 1000 / gpus
FEAT = 4.6e6    # GPU decode + featurize residues/s (h_codec section 4, measured 4.5-4.8 M res/s)

rows = []
def row(name, disk, hot, cold_extra, s1ms, accs, note=""):
    rows.append((name, disk, hot, cold_extra, s1ms, accs, note))

# accuracy hooks: SCOPe TEST ROC5 from headline_x1.md, P@1000 at 7.5 M from x1_paired_75M.json (0p-TM truth)
roc = {}
hm = O + "/headline_x1.md"
if os.path.exists(hm):
    for l in open(hm):
        p = [x.strip() for x in l.split("|")]
        if len(p) > 5 and p[1].startswith(("x1_", "fe6_", "fs:")): roc[p[1]] = " / ".join(x.split(" [")[0] for x in p[2:5])
pk = {}
pj = J(O + "/x1_paired_75M.json")
if pj:
    for k, v in (pj.get("lists") or pj.get("precision") or {}).items():
        try: pk[k] = v.get("P@1000") or v.get("p1000")
        except AttributeError: pass
def acc(tag): return roc.get(tag, "pending")

row("ours now: M2 + middle (fp16 t0 + int8 z3 vectors, lossless compact store)", ours_now, 1024 + 256 + 4, 0, ms_1b(s1_64, 2) * 1284 / 64,
    acc("fe6_all_k1000_m2_g35_tmf_r1"), "vectors scanned in fp16: 20x the 64 B scan (est, linear in bytes)")
row("X1: 64 B codes + exact rerank of 3k shortlist (recompute), lossless store", zc_coords + 65 / L, 65, 0, ms_1b(s1_64, 2),
    acc("x1_c512_s3000_k1000"), f"recompute 3k x {L:.0f} res per query = {3000 * L / FEAT * 1e3:.0f} ms GPU featurize (est)")
row("X1: 64 B codes + rerank from cold int8 PCA-256 copy, lossless store", zc_coords + (65 + 256) / L, 65, 256, ms_1b(s1_64, 2),
    acc("x1_c512_s3000_p256i8_k1000"), "shortlist vectors read from disk: 3k x 256 B = 0.8 MB per query")
row("X1: 64 B codes only (no rerank), lossless store", zc_coords + 65 / L, 65, 0, ms_1b(s1_64, 2), acc("x1_c512_k1000"))
row("X1: 32 B codes + exact rerank of 3k, lossless store", zc_coords + 33 / L, 33, 0, ms_1b(s1_64 / 2, 2) , acc("x1_c256_s3000_k1000"), "32 B scan time = half of 64 B (est)")
for d, tag in (("0.37", "x1_lossy_d0.37_b8_m2cands"), ("0.45", "x1_lossy_d0.45_b8_c512_s3000"), ("0.60", "x1_lossy_d0.6_b8_c512_s3000")):
    c, rmsd = codec[d]; cres = c - 0.0  # per-residue at L 268; per-entry share differs < 0.01 B/res at L 262
    row(f"X1+X2: 64 B codes + rerank 3k, lossy Calpha codec delta {d} A (rmsd {rmsd} A, incl. aa, names, offsets)", cres + 65 / L, 65, 0, ms_1b(s1_64, 2), acc(tag))
row("X1+X2: 32 B codes + rerank 3k, lossy Calpha codec delta 0.45 A", codec["0.45"][0] + 33 / L, 33, 0, ms_1b(s1_64 / 2, 2), acc("x1_lossy_d0.45_b8_c256_s3000"), "32 B scan time = half of 64 B (est)")
row("X1+X2: 64 B codes + cold PCA-256 rerank, codec delta 0.45", codec["0.45"][0] + (65 + 256) / L, 65, 256, ms_1b(s1_64, 2), "pending (SCOPe run uses exact rerank)")
row("zerop v2 GPU diag (upstream b369db8; .meta .aa .ca_d16 + diag index)", v2_disk, v2_hot, 0, 558 * (1e9 / NE) ** 0.81,
    acc("fs:/dev/shm/zerop_master/v2/v2_scope_diag_r3d_r1.tsv:2"), "ms: whole search, 558 ms at 7.5 M, alpha 0.81 (est)")
row("Foldseek (CPU, aa + 3Di + Calpha + headers + indices; k-mer prefilter index not counted)", fs_disk, float("nan"), 0, float("nan"), "0.879 / 0.573 / 0.125 (GPU default, same DB)")
row("Foldseek-GPU (+ padded aa + 3Di copy on the GPU)", fs_disk + fs_aa3di / L, fs_aa3di, 0, 94 * (1e9 / NE) ** (math.log(94 / 23) / math.log(15)),
    "0.879 / 0.573 / 0.125", "ms: whole search, 94 ms at 7.5 M, alpha 0.52 from 0.5 -> 7.5 M (est)")

Lx = ["\n# 1 B projection: bytes first (X1-X4, auto-generated by phase1/x_summary.py)\n",
      f"1 B databank = 1e9 entries x {L:.0f} residues = {R1B / 1e12:.2f} T residues (1 B/res = {R1B / 1e9:.0f} GB). Disk = all files of the "
      "databank; hot = bytes per entry scanned by Stage 1 for every query (must sit in GPU memory; A40 = 44 GB usable). "
      "Stage-1 ms at 1 B for codes = S3 measurement (64 B, one A40: 0.0305 ms per 1 M entries) over 2 GPUs; other ms are "
      "extrapolations (est). ROC5 = SCOPe TEST exclusive fam / sf / fold (K = 1000, gate 35, tm-fast1) from e_review/x1.\n",
      "| configuration | disk B/res | disk TB at 1 B | hot B/entry | hot GB at 1 B | A40s for hot | Stage-1 / search ms at 1 B | SCOPe TEST ROC5 | note |",
      "|---|---|---|---|---|---|---|---|---|"]
f = lambda x, n=2: "—" if x != x else f"{x:.{n}f}"
for name, disk, hot, cold, s1, a, note in rows:
    hgb = hot * 1e9 / 1e9 if hot == hot else float("nan")
    Lx.append(f"| {name} | {f(disk)} | {f(disk * R1B / 1e12)} | {f(hot, 0)} | {f(hgb, 0)} | {f(math.ceil(hgb / 44), 0) if hgb == hgb else '—'} | {f(s1, 1)} | {a} | {note} |")
xr = J(O + "/x1_recall.json")
if xr:
    Lx.append("\nShare of the exact M2 top-1000 kept by each Stage-1 list (SCOPe TEST queries; x1_recall.json): " +
              "; ".join(f"{k} {v['recall_vs_exact']:.3f}" for k, v in xr["modes"].items() if "_rtc" not in k) +
              ". r_t from the entry's own code shortlist gives the same lists as the exact all-pairs r_t (rtc = exact to 4 decimals).")
te = J(O + "/tm_error.json")
if te:
    Lx.append("\n3D rescoring on lossy coordinates vs exact (same pairs): " + "; ".join(
        f"{k.replace('x1_lossy_', '').replace('_m2cands', '')}: |dTM| mean {v['tm_mean_abs_err']:.4f}, p95 {v['tm_p95_abs_err']:.4f}, TM>=0.5 flips {100 * v['tm05_flip_rate']:.2f} %"
        for k, v in te["runs"].items()))
for fn, title in ((O + "/x1_paired_75M.txt", "7.5 M, 0p-TM truth (e_paired; code-based Stage 1 + middle stage, 3D on 3k)"),):
    if os.path.exists(fn):
        ls_ = [re.sub(r"\s{2,}", "  ", l.rstrip()) for l in open(fn) if re.search(r"(itq|^fs_gpu_(default|ms10k|einf)_all\s|sum0\.5\+csls@all_K10000_swn_r3d3000\s)", l) and ("@300" not in l) and ("_K10000_swn " not in l)][:60]
        if ls_: Lx += [f"\n{title}:", "```"] + ls_ + ["```"]
Lx.append("\nBottleneck at 1 B (from these numbers): Stage 1 is solved by 64 B codes (64 GB hot, 2 A40s, ~15 ms). Per-query cost is then "
          f"dominated by building candidates from the compact store: GPU decode + featurize runs at ~4.6 M res/s, so 10k candidates x {L:.0f} "
          f"res = {10000 * L / FEAT * 1e3:.0f} ms per query per GPU unless candidates are shared across a query batch or stored expanded "
          "(78 B/res, not an option at 1 B). Recomputing exact vectors for a 3k rerank adds "
          f"{3000 * L / FEAT * 1e3:.0f} ms; a cold int8 PCA-256 copy costs {256 / L:.2f} B/res instead.")
notes = O + "/notes.txt"
if os.path.exists(notes): Lx.append("\nNotes from the X jobs: " + "; ".join(l.strip() for l in open(notes) if l.strip()))
txt = open(OUT).read() if os.path.exists(OUT) else ""
txt = txt.split("\n# 1 B projection")[0]
open(OUT + ".tmp", "w").write(txt.rstrip("\n") + "\n" + "\n".join(Lx) + "\n"); os.replace(OUT + ".tmp", OUT); print("appended 1 B projection to", OUT)
import subprocess as _sp8, sys as _sy8; _sp8.run([_sy8.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_refs.py")], check=False, stdout=_sp8.DEVNULL)   # v2 / Foldseek-GPU references (owner 2026-12-17)
import subprocess as _sp9, sys as _sy9; _sp9.run([_sy9.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_table.py")], check=False, stdout=_sp9.DEVNULL)   # paper table at the top (owner 2026-12-17)
