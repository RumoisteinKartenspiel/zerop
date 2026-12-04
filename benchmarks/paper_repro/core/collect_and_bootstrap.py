#!/usr/bin/env python3
"""Panel A/B collector + paired fold-cluster bootstrap for the 0p paper (csls=0.0).

Scans all three benchmarks (scope q250, scope_q1000, cath q1000) for expected
result cells (including the zero-corpus / cross-corpus / int8 control arms:
unitless, polymer_null, polymer_exact, domz_fixed, cathstats_e2e, int8,
scopestats), verifies coverage receipts, computes paired 10,000-draw
fold-cluster bootstrap 95% CIs (seed 20261107) for every 0p sw/swrev/swrev3d
cell minus Stock Foldseek / Stock LoLAlign references on the SAME candset
(Panel A exh + Panel B {fspref, tier0_matched_kq}); control arms are also
delta'd against the same-variant vc_clean55 cell. Writes COLLECTOR_STATUS.md +
FINAL_SUMMARY_TABLES.md + manifest_shas.json + results/bootstrap_deltas.json.

Usage: python3 collect_and_bootstrap.py [--status-only]
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import panel_common as P

C = P.C
BOOT_SEED = C.BOOT_SEED
N_DRAW = 10000

LEVELS = {"scope": ["Fam", "SFam", "Fold"],
          "scope_q1000": ["Fam", "SFam", "Fold"],
          "cath": ["S35", "H", "T"]}
BENCH_LABEL = {"scope": "SCOPe40 q250", "scope_q1000": "SCOPe40 q1000",
               "cath": "CATH20 q1000"}

ARMS_SW = {"scope": ["vc_clean55", "n33_clean55", "n33_clean55_domz"],
           "scope_q1000": ["vc_clean55", "vc_clean55_cathstats",
                           "vc_clean55_unitless", "vc_clean55_polymer_null",
                           "vc_clean55_domz_fixed", "vc_clean55_cathstats_e2e",
                           "vc_clean55_int8", "vc_clean55_polymer_exact"],
           "cath": ["vc_clean55", "n33_clean55", "n33_clean55_domz",
                    "vc_clean55_unitless", "vc_clean55_polymer_null",
                    "vc_clean55_domz_fixed", "vc_clean55_int8",
                    "vc_clean55_scopestats"]}
ARMS_LOL = {"scope": ["3di", "vc_clean55", "n33_clean55"],
            "scope_q1000": ["3di", "vc_clean55", "vc_clean55_cathstats"],
            "cath": ["3di", "vc_clean55", "n33_clean55"]}
CANDSETS = ["fspref", "tier0_matched_kq", "tier0_k1000"]

# zero-corpus / cross-corpus / quantization control arms:
# run ONLY on {exh, tier0_matched_kq} x {sw,swrev,swrev3d} x aa{0.0,1.4}.
CTRL_ARMS = {"vc_clean55_unitless", "vc_clean55_polymer_null",
             "vc_clean55_domz_fixed", "vc_clean55_cathstats_e2e",
             "vc_clean55_int8", "vc_clean55_polymer_exact"}


def arm_candsets(arm):
    if arm in CTRL_ARMS:
        return ["exh", "tier0_matched_kq"]
    # Panel B crossed matrix = {fspref, tier0_matched_kq}; tier0_k1000 is
    # only run for the n33 zero-fit arms + the scopestats cross-corpus arm
    # (matches existing q250/cath cells).
    cands = ["exh", "fspref", "tier0_matched_kq"]
    if arm.startswith("n33_clean55") or arm == "vc_clean55_scopestats":
        cands = cands + ["tier0_k1000"]
    return cands


def expected_cells(bench):
    cells = []
    for arm in ARMS_SW[bench]:
        cands = arm_candsets(arm)
        for var in ("sw", "swrev", "swrev3d"):
            for aa in ("aa00", "aa14"):
                for cand in cands:
                    cells.append(f"sw_{var}_{arm}_{cand}_{aa}")
                    if var == "swrev3d":
                        cells.append(f"sw_swrev3d_int_{arm}_{cand}_{aa}")
                        cells.append(f"sw_swrev3d_int1x_{arm}_{cand}_{aa}")
    for arm in ARMS_LOL[bench]:
        for md in (0, 1):
            for aa in ("aa00", "aa14"):
                for cand in ["exh", "fspref", "tier0_matched_kq"]:
                    cells.append(f"lol_{arm}_md{md}_{aa}_{cand}")
    for at in (0, 2):
        for sb in (0, 1):
            for rk in ("bits", "neglog_evalue", "native_order"):
                cells.append(f"fs_type{at}_sb{sb}_cb1_exh_{rk}")
            for cand in CANDSETS:
                for rk in ("bits", "neglog_evalue"):
                    cells.append(f"fs_type{at}_sb{sb}_cb1_{cand}_{rk}")
    return sorted(set(cells))


def result_path(bench, tag):
    """Panel-local results; FS exh cells for scope/cath live in T548 results."""
    p = P.PANEL_ROOT / "results" / bench / f"{tag}.json"
    if p.exists():
        return p
    if bench in ("scope", "cath") and "_exh_" in tag and tag.startswith("fs_"):
        p2 = P.T548.OUT / "results" / bench / f"{tag}.json"
        if p2.exists():
            return p2
    return p if p.exists() else None


def load_result(bench, tag):
    p = result_path(bench, tag)
    if p is None:
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def perq_path_for(bench, tag):
    """Find the perq npz for a tag: panel perq dir, else inside result json."""
    p = P.PANEL_ROOT / "perq" / bench / f"{tag}.npz"
    if p.exists():
        return p
    r = load_result(bench, tag)
    if r:
        for _, rec in r.items():
            pq = rec.get("perq")
            if pq and Path(pq).exists():
                return Path(pq)
    return None


def load_perq(bench, tag):
    p = perq_path_for(bench, tag)
    if p is None:
        return None
    z = np.load(p)
    qs = [x.decode() if isinstance(x, bytes) else str(x) for x in z["queries"]]
    return z["perq"], qs


def align_perq(entry, es):
    """Reorder a perq (n_q,3) matrix from its stored query order to es.queries."""
    if entry is None:
        return None
    pq, qs = entry
    if qs == list(es.queries):
        return pq
    idx = {q: i for i, q in enumerate(qs)}
    out = np.full((len(es.queries), pq.shape[1]), np.nan)
    for r, q in enumerate(es.queries):
        if q in idx:
            out[r] = pq[idx[q]]
    return out


def primary_panel(es):
    for k in ("q250", "q1000", "all"):
        if k in es.panels:
            return k
    return sorted(es.panels)[0]


DELTA_CANDS = ("exh", "fspref", "tier0_matched_kq")


def compute_deltas(es):
    """Paired deltas: 0p methods minus stock FS / stock LoL refs (Panel A exh +
    Panel B {fspref, tier0_matched_kq}); control arms also delta vs the
    same-variant vc_clean55 cell."""
    panel = primary_panel(es)
    draws = es.panel_draws()
    idx, mult, ncl = draws[panel]

    methods = []
    for arm in ARMS_SW[es.bench]:
        cands = [c for c in arm_candsets(arm) if c in DELTA_CANDS]
        for var in ("sw", "swrev", "swrev3d"):
            for aa in ("aa00", "aa14"):
                aal = "0.0" if aa == "aa00" else "1.4"
                for cand in cands:
                    methods.append((f"sw_{var}_{arm}_{cand}_{aa}",
                                    f"0p {arm} {var} aa={aal} [{cand}]",
                                    arm, var, aa, cand))

    def stock_refs(cand):
        return [
            (f"fs_type0_sb1_cb1_{cand}_bits", "Stock Foldseek type0 sb1 (aa=0.0)", ("aa00",)),
            (f"fs_type2_sb1_cb1_{cand}_bits", "Stock Foldseek type2 sb1 (aa=1.4)", ("aa14",)),
            (f"fs_type0_sb0_cb1_{cand}_bits", "Stock Foldseek type0 sb0 (aa=0.0)", ("aa00",)),
            (f"fs_type2_sb0_cb1_{cand}_bits", "Stock Foldseek type2 sb0 (aa=1.4)", ("aa14",)),
            (f"lol_3di_md0_aa00_{cand}", "Stock LoLAlign md0 (aa=0.0)", ("aa00",)),
            (f"lol_3di_md0_aa14_{cand}", "Stock LoLAlign md0 (aa=1.4)", ("aa14",)),
            (f"lol_3di_md1_aa00_{cand}", "Stock LoLAlign md1 (aa=0.0)", ("aa00",)),
            (f"lol_3di_md1_aa14_{cand}", "Stock LoLAlign md1 (aa=1.4)", ("aa14",)),
        ]

    out = {"bench": es.bench, "panel": panel, "n_queries_panel": int(len(idx)),
           "n_clusters": int(ncl), "n_draw": N_DRAW, "seed": BOOT_SEED,
           "levels": LEVELS[es.bench], "deltas": [], "missing": []}
    ref_cache = {}

    def ref_perq(rtag):
        if rtag not in ref_cache:
            rp = align_perq(load_perq(es.bench, rtag), es)
            ref_cache[rtag] = rp
            if rp is None:
                out["missing"].append(rtag)
        return ref_cache[rtag]

    for mtag, mname, arm, var, aa, cand in methods:
        mpq = align_perq(load_perq(es.bench, mtag), es)
        if mpq is None:
            out["missing"].append(mtag)
            continue
        pairs = [(rtag, rname) for rtag, rname, aa_ok in stock_refs(cand) if aa in aa_ok]
        if arm != "vc_clean55":
            pairs.append((f"sw_{var}_vc_clean55_{cand}_{aa}",
                          f"0p vc_clean55 {var} (same cell)"))
        for rtag, rname in pairs:
            rp = ref_perq(rtag)
            if rp is None:
                continue
            d = C.cluster_delta(mpq[idx], rp[idx], mult)
            out["deltas"].append(dict(method=mtag, method_name=mname,
                                      reference=rtag, reference_name=rname,
                                      candset=cand, aa=aa, variant=var, arm=arm,
                                      delta=d))
    out["missing"] = sorted(set(out["missing"]))
    return out


def cell_status(bench):
    exp = expected_cells(bench)
    have, missing = [], []
    roc = {}
    for tag in exp:
        r = load_result(bench, tag)
        if r is None:
            missing.append(tag)
        else:
            have.append(tag)
            pn = primary_panel_name(bench, r)
            if pn in r:
                roc[tag] = dict(roc5=r[pn]["roc5"], ci95_cluster=r[pn]["ci95_cluster"])
    return dict(expected=len(exp), complete=len(have), missing=missing, roc5=roc)


def primary_panel_name(bench, r):
    for k in ("q250", "q1000", "all"):
        if k in r:
            return k
    return sorted(r.keys())[0] if r else None


def scan_shards(bench):
    """Per-tag shard progress inside sw/ and lol/ work dirs."""
    prog = {}
    for kind in ("sw", "lol"):
        d = P.PANEL_ROOT / kind / bench
        if not d.exists():
            continue
        for tagdir in sorted(d.iterdir()):
            if not tagdir.is_dir():
                continue
            seals = list(tagdir.glob("run_q*_*.json"))
            done = (tagdir / "complete.json").exists()
            prog[f"{kind}/{tagdir.name}"] = dict(
                seals=len(seals), complete=done,
                shards=[(json.loads(s.read_text()).get("shard"))
                        for s in sorted(seals)])
    return prog


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--status-only", action="store_true",
                    help="coverage + status only; skip bootstrap deltas")
    ap.add_argument("--benches", default="scope,scope_q1000,cath")
    args = ap.parse_args()
    t0 = time.monotonic()

    benches = args.benches.split(",")
    evalsets = {b: P.make_evalset(b) for b in benches}

    status = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "benches": {}}
    for b in benches:
        cs = cell_status(b)
        cs["shards"] = scan_shards(b)
        status["benches"][b] = cs

    deltas = {}
    if not args.status_only:
        for b in benches:
            try:
                deltas[b] = compute_deltas(evalsets[b])
            except Exception as e:
                deltas[b] = dict(error=f"{type(e).__name__}: {e}")
        out_p = P.PANEL_ROOT / "results" / "bootstrap_deltas.json"
        P.save_json(out_p, deltas)
        write_final_tables(status, deltas)
        mp = update_manifest()
        print(f"[collector] manifest -> {mp}")

    write_status_md(status, deltas, t0)


def fmt_roc(roc5):
    return "`%.4f / %.4f / %.4f`" % tuple(roc5) if roc5 else "n/a"


def write_final_tables(status, deltas):
    """FINAL_SUMMARY_TABLES.md: Panel A/B result tables + paired delta CIs."""
    L = []
    L += [
        "# 0p Paper Panel A/B: Final Summary Tables",
        "",
        f"Generated: {status['generated_utc']}",
        "",
        "All cells `csls = 0.0`. Primary representation `vc_clean55` (55D);",
        "`vc_clean55_cathstats` (55D) uses CATH `fc_stats547.npz` standardization so",
        "zero SCOPe40 domains contribute even to unlabeled mean/std scalars.",
        "`aa=0.0` = pure structure; `aa=1.4` = structure + amino-acid blend.",
        "95% CIs: paired fold-cluster bootstrap, 10,000 draws, seed 20261107.",
        "",
    ]
    bench_order = ["scope", "scope_q1000", "cath"]

    # Panel A table: key methods at exh
    L += ["## Panel A: Exhaustive All-Pairs (ROC5 per level)", ""]
    hdr = "| Method | `aa` | " + " | ".join(BENCH_LABEL[b] for b in bench_order) + " |"
    L += [hdr, "|---|:---:|" + "---|" * len(bench_order)]

    def cell_roc(b, tag):
        r = status["benches"].get(b, {}).get("roc5", {}).get(tag)
        return fmt_roc(r["roc5"]) if r else "n/a"

    rows_a = []
    for aa, aalab, at in (("aa00", "0.0", 0), ("aa14", "1.4", 2)):
        rows_a += [
            (f"Stock Foldseek 3Di (sb0)", aalab, f"fs_type{at}_sb0_cb1_exh_bits"),
            (f"Stock Foldseek 3Di (sb1=swrev3d)", aalab, f"fs_type{at}_sb1_cb1_exh_bits"),
            ("Stock LoLAlign md0", aalab, f"lol_3di_md0_{aa}_exh"),
            ("Stock LoLAlign md1", aalab, f"lol_3di_md1_{aa}_exh"),
            ("**0p vc_clean55 sw**", aalab, f"sw_sw_vc_clean55_exh_{aa}"),
            ("**0p vc_clean55 swrev**", aalab, f"sw_swrev_vc_clean55_exh_{aa}"),
            ("**0p vc_clean55 swrev3d**", aalab, f"sw_swrev3d_vc_clean55_exh_{aa}"),
            ("0p vc_clean55_cathstats sw", aalab, f"sw_sw_vc_clean55_cathstats_exh_{aa}"),
            ("0p vc_clean55_cathstats swrev3d", aalab, f"sw_swrev3d_vc_clean55_cathstats_exh_{aa}"),
            ("0p vc_clean55 LoL md0", aalab, f"lol_vc_clean55_md0_{aa}_exh"),
            ("0p vc_clean55 LoL md1", aalab, f"lol_vc_clean55_md1_{aa}_exh"),
            ("0p n33_clean55 sw", aalab, f"sw_sw_n33_clean55_exh_{aa}"),
            ("0p n33_clean55 swrev3d", aalab, f"sw_swrev3d_n33_clean55_exh_{aa}"),
            ("0p n33_clean55_domz sw", aalab, f"sw_sw_n33_clean55_domz_exh_{aa}"),
            ("0p n33_clean55_domz swrev3d", aalab, f"sw_swrev3d_n33_clean55_domz_exh_{aa}"),
            ("0p vc55_unitless swrev3d", aalab, f"sw_swrev3d_vc_clean55_unitless_exh_{aa}"),
            ("0p vc55_polymer_null swrev3d", aalab, f"sw_swrev3d_vc_clean55_polymer_null_exh_{aa}"),
            ("0p vc55_polymer_exact swrev3d", aalab, f"sw_swrev3d_vc_clean55_polymer_exact_exh_{aa}"),
            ("0p vc55_domz_fixed swrev3d", aalab, f"sw_swrev3d_vc_clean55_domz_fixed_exh_{aa}"),
            ("0p vc55_int8 swrev3d", aalab, f"sw_swrev3d_vc_clean55_int8_exh_{aa}"),
            ("0p vc55_cathstats_e2e swrev3d", aalab, f"sw_swrev3d_vc_clean55_cathstats_e2e_exh_{aa}"),
            ("0p vc55_scopestats swrev3d", aalab, f"sw_swrev3d_vc_clean55_scopestats_exh_{aa}"),
        ]
    for name, aa, tag in rows_a:
        L.append(f"| {name} | {aa} | " + " | ".join(cell_roc(b, tag) for b in bench_order) + " |")
    L.append("")

    # Panel B table: swrev3d crossed at matched kq
    L += ["## Panel B: Matched-$k_q$ Two-Stage (`swrev3d`) at `fspref` / `tier0_matched_kq`", ""]
    L += [hdr, "|---|:---:|" + "---|" * len(bench_order)]
    for cand in ("fspref", "tier0_matched_kq"):
        for aa, aalab, at in (("aa00", "0.0", 0), ("aa14", "1.4", 2)):
            for name, tag in [
                (f"Stock FS 3Di [{cand},sb0]", f"fs_type{at}_sb0_cb1_{cand}_bits"),
                (f"Stock FS 3Di [{cand},sb1]", f"fs_type{at}_sb1_cb1_{cand}_bits"),
                (f"**0p vc55 swrev3d [{cand}]**", f"sw_swrev3d_vc_clean55_{cand}_{aa}"),
                (f"0p vc55cat swrev3d [{cand}]", f"sw_swrev3d_vc_clean55_cathstats_{cand}_{aa}"),
                (f"0p vc55_unitless swrev3d [{cand}]", f"sw_swrev3d_vc_clean55_unitless_{cand}_{aa}"),
                (f"0p vc55_polymer_null swrev3d [{cand}]", f"sw_swrev3d_vc_clean55_polymer_null_{cand}_{aa}"),
                (f"0p vc55_int8 swrev3d [{cand}]", f"sw_swrev3d_vc_clean55_int8_{cand}_{aa}"),
                (f"0p vc55_cathstats_e2e swrev3d [{cand}]", f"sw_swrev3d_vc_clean55_cathstats_e2e_{cand}_{aa}"),
                (f"Stock LoL 3di md0 [{cand}]", f"lol_3di_md0_{aa}_{cand}"),
                (f"Stock LoL 3di md1 [{cand}]", f"lol_3di_md1_{aa}_{cand}"),
            ]:
                L.append(f"| {name} | {aalab} | " + " | ".join(cell_roc(b, tag) for b in bench_order) + " |")
        L.append("| | | | | |"[:len(bench_order) * 3 + 7])
    L.append("")

    # Paired delta table
    L += ["## Paired Fold-Cluster Bootstrap Deltas (0p − Stock, pp, 95% CI)", ""]
    for b in bench_order:
        d = deltas.get(b)
        if not d or "error" in d:
            L.append(f"### {BENCH_LABEL[b]}: deltas pending")
            L.append("")
            continue
        L.append(f"### {BENCH_LABEL[b]} ({'/'.join(d['levels'])}, {d['n_clusters']} clusters)")
        L.append("")
        L.append("| Method − Reference | ΔFam/S35 | ΔSFam/H | ΔFold/T |")
        L.append("|---|---|---|---|")
        c_order = {c: i for i, c in enumerate(DELTA_CANDS)}
        last_cand = None
        for x in sorted(d["deltas"], key=lambda x: (c_order.get(x.get("candset"), 9),
                                                  x["method"], x["reference"])):
            if x.get("candset") != last_cand:
                last_cand = x.get("candset")
                L.append(f"| **{last_cand}** | | | |")
            cells = []
            for v in x["delta"]:
                cells.append(f"{100*v['mean']:+.2f} [{100*v['lo']:+.2f},{100*v['hi']:+.2f}]")
            L.append(f"| `{x['method']}` − `{x['reference']}` | " + " | ".join(cells) + " |")
        L.append("")
    (P.PANEL_ROOT / "FINAL_SUMMARY_TABLES.md").write_text("\n".join(L))


def update_manifest():
    """Append q1000 artifacts + jobs to manifest_shas.json (merge, keep old keys)."""
    mp = P.PANEL_ROOT / "manifest_shas.json"
    m = json.loads(mp.read_text()) if mp.exists() else {}
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    m["updated_utc"] = now
    m.setdefault("csls", 0.0)

    def put(sec, name, path):
        p = Path(path)
        if p.exists():
            m.setdefault(sec, {})[name] = dict(
                path=str(p), resolved_path=str(p), bytes=p.stat().st_size,
                sha256=P.sha256(p))

    put("feature_binaries", "feat_vc_clean55_cathstats_scope.bin",
        P.PANEL_ROOT / "feat_vc_clean55_cathstats_scope.bin")
    for nm in ("fspref_3di_scope_q1000", "tier0_matched_kq_scope_q1000",
               "tier0_k1000_scope_q1000"):
        put("shortlists_npz", nm, P.PANEL_ROOT / f"{nm}.npz")
    for s in ("fs_q1000_driver.py", "step_q1000_prep.py", "collect_and_bootstrap.py"):
        put("scripts", s, P.PANEL_ROOT / "scripts" / s)
    job_dir = P.PANEL_ROOT / "sbatch"
    for f in sorted(job_dir.rglob("q1k_*.sbatch")) + sorted(job_dir.rglob("gap_*.sbatch")):
        put("sbatch_files", str(f.relative_to(job_dir)), f)
    put("receipts", "fspref_3di_scope_q1000_seal",
        P.PANEL_ROOT / "fspref_3di_scope_q1000_seal.json")
    put("receipts", "T097_query_list_receipt",
        P.DATA / "queue_v2/T097/scores/receipt.json")
    put("receipts", "nativepref_parity",
        P.PANEL_ROOT / "foldseek/scope_q1000/nativepref_parity.json")
    put("receipts", "bootstrap_deltas", P.PANEL_ROOT / "results/bootstrap_deltas.json")
    put("receipts", "tier0_stage1_report_scope_q1000",
        P.PANEL_ROOT / "tier0_stage1_report_scope_q1000.json")
    if (P.PANEL_ROOT / "q1000_jobs.json").exists():
        m["slurm_jobs_q1000"] = json.loads((P.PANEL_ROOT / "q1000_jobs.json").read_text())["jobs"]
    mp.write_text(json.dumps(m, indent=1))
    return mp


def write_status_md(status, deltas, t0):
    lines = [
        "# 0p Panel A/B Collector Status",
        "",
        f"Generated: {status['generated_utc']} (collector runtime {time.monotonic()-t0:.1f}s)",
        "",
        "Policy: csls = 0.0 everywhere; zero corpus-fitted scalars in primary 0p.",
        "",
        "| Benchmark | Expected cells | Complete | Missing |",
        "|---|---|---|---|",
    ]
    for b, cs in status["benches"].items():
        lines.append(f"| {BENCH_LABEL.get(b, b)} | {cs['expected']} | {cs['complete']} | {len(cs['missing'])} |")
    lines.append("")
    for b, cs in status["benches"].items():
        if cs["missing"]:
            lines.append(f"## Missing: {BENCH_LABEL.get(b, b)}")
            lines.append("")
            for tag in cs["missing"]:
                lines.append(f"- `{tag}`")
            lines.append("")
    for b, cs in status["benches"].items():
        inflight = {k: v for k, v in cs["shards"].items() if not v["complete"]}
        if inflight:
            lines.append(f"## In-flight shards: {BENCH_LABEL.get(b, b)}")
            lines.append("")
            for k, v in inflight.items():
                lines.append(f"- `{k}`: {v['seals']} seal(s), shards={v['shards']}")
            lines.append("")
    if deltas:
        lines.append("## Paired delta bootstrap (10k draws, fold clusters, seed 20261107)")
        lines.append("")
        for b, d in deltas.items():
            if "error" in d:
                lines.append(f"- {BENCH_LABEL.get(b, b)}: bootstrap error {d['error']}")
            else:
                lines.append(f"- {BENCH_LABEL.get(b, b)}: {len(d['deltas'])} paired deltas; missing inputs: {d['missing'] or 'none'}")
        lines.append("")
    (P.PANEL_ROOT / "COLLECTOR_STATUS.md").write_text("\n".join(lines))
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
