"""Build the tidy CSVs in paper/data/ from run records. Run from the repo root or paper/.

Every row: benchmark, method, version, setting, metric, value, ci_lo, ci_hi, hardware, date, run_record.
Sources (all read-only):
- research/frontier/exp/gpu_a40/runs/*.json        archived A40 GPU baseline of 2026-12-15 (stock compact-store engine)
- $WORK/phase0/runs/*.json                          upstream 71130bf re-baselines (queue jobs p0_up_*)
- $WORK/phase0/foldseek/*.json                      Foldseek d609cff on SCOPe40 (queue job p0_foldseek_scope)
- $WORK/h_cath/cath_baselines.csv                   CATH v4.2.0 S40 baselines (helper, verified by re-evaluation)
- $WORK/h_aln/aln_baselines.csv                     HOMSTRAD/MALIDUP/MALISAM baselines (helper, verified)
- $WORK/phase*/paper_rows/*.csv                     rows written by later phases
Missing sources are skipped, so the notebooks always run.
"""
import csv, glob, json, os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("ZP_WORK", "/home/noahh/frontier_testbed/zerop_master"))
OUT = REPO / "paper" / "data"
COLS = ["benchmark", "method", "version", "setting", "metric", "value", "ci_lo", "ci_hi", "hardware", "date", "run_record"]
A40 = "NVIDIA A40 (gpu-m1 GPU 6), host AMD EPYC 7643"


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})
    print(f"{name}: {len(rows)} rows")


def metric_rows(base, m, prefix=""):
    rows = []
    for lv in ("family", "superfamily", "fold"):
        if lv in m:
            rows.append(dict(base, metric=f"{prefix}ROC5_{lv}", value=m[lv]["roc5"],
                             ci_lo=m[lv].get("roc5_ci95", ["", ""])[0], ci_hi=m[lv].get("roc5_ci95", ["", ""])[1]))
    for k in ("sens_at_fdr1", "sens_at_fdr5", "sens_at_fdr10"):
        if k in m:
            rows.append(dict(base, metric=k, value=m[k]))
    return rows


def a40_baseline():
    rows = []
    for p in sorted(glob.glob(str(REPO / "research/frontier/exp/gpu_a40/runs/*.json"))):
        if p.endswith(".timing.json"):
            continue
        r = json.load(open(p)); t = r.get("timing", {})
        tag = r["tag"]; qs = r.get("queries", "")
        base = dict(benchmark=f"SCOPe40 11,211 ({'2,000-query subset' if qs == 'sub' else 'all 11,211 queries'})",
                    method="0p", version="compact-store c85cedc (= upstream engine)", setting=tag,
                    hardware=A40 if r.get("engine", "gpu") != "cpu" else "AMD EPYC 7643, 6 threads",
                    date="2026-12-15", run_record=f"research/frontier/exp/gpu_a40/runs/{Path(p).name}")
        nq = t.get("n_queries") or (2000 if qs == "sub" else 11211)
        rows.append(dict(base, metric="wall_s", value=r["wall_s"]))
        rows.append(dict(base, metric="ms_per_query", value=1000 * r["wall_s"] / nq))
        for k in ("stage1_s", "stage2_s", "stage3_s", "tsv_write_s", "gcups", "total_pairs", "pairs3d", "peak_device_bytes"):
            if k in t:
                rows.append(dict(base, metric=k, value=t[k]))
        for k in ("prof_t3_tracesw_s", "prof_t3_traceback_s", "prof_t3_metrics_s"):
            if k in t:
                rows.append(dict(base, metric=k, value=t[k]))
        if "metrics" in r:
            rows += metric_rows(base, r["metrics"])
    write("tabS1_gpu_a40_baseline.csv", rows)


def phase0_upstream():
    rows = []
    for p in sorted(glob.glob(str(WORK / "phase0/runs/*.json"))):
        if p.endswith(".timing.json"):
            continue
        r = json.load(open(p)); t = r.get("timing", {}); tag = r["tag"]
        cpu = "cpu" in tag
        nq = t.get("n_queries", 11211)
        if r.get("queries") == "sub": nq = t.get("n_queries", 2000)
        base = dict(benchmark="SCOPe40 (2,000-query subset; harness evaluator)" if r.get("queries") == "sub" else "SCOPe40 (all 11,211 queries; harness evaluator)", method="0p", version="upstream 71130bf",
                    setting=tag, hardware="AMD EPYC 7643, 16 threads" if cpu else A40, date=r.get("date", "2026-12-15")[:10],
                    run_record=f"zerop_master/phase0/runs/{Path(p).name}")
        rows.append(dict(base, metric="wall_s", value=r["wall_s"]))
        rows.append(dict(base, metric="ms_per_query", value=1000 * r["wall_s"] / nq))
        for k in ("stage1_s", "stage2_s", "stage3_s", "tsv_write_s", "gcups", "total_pairs", "pairs3d"):
            if k in t:
                rows.append(dict(base, metric=k, value=t[k]))
        if "metrics" in r:
            rows += metric_rows(base, r["metrics"])
        for split in ("zeval_all", "zeval_test", "zeval_dev"):
            if split in r:
                rows += zeval_rows(dict(base, benchmark=f"SCOPe40 11,202, {split[6:]} queries"), r[split])
    write("tab0_upstream_scope.csv", rows)


def engine_runs(pattern, method, version, name):
    """run records of our engine (phases 2-4): same layout as phase0_upstream"""
    rows = []
    for p in sorted(glob.glob(str(WORK / pattern))):
        if p.endswith(".timing.json"):
            continue
        r = json.load(open(p)); t = r.get("timing", {}); tag = r["tag"]
        nq = t.get("n_queries", 2000 if r.get("queries") == "sub" else 11211)
        bench = "SCOPe40 (2,000-query subset; harness evaluator)" if r.get("queries") == "sub" else "SCOPe40 (all 11,211 queries; harness evaluator)"
        base = dict(benchmark=bench, method=method, version=version, setting=tag, hardware=A40,
                    date=r.get("date", "2026-12-15")[:10], run_record=f"zerop_master/{Path(p).parent.parent.name}/runs/{Path(p).name}")
        rows.append(dict(base, metric="wall_s", value=r["wall_s"]))
        rows.append(dict(base, metric="ms_per_query", value=1000 * r["wall_s"] / nq))
        for k in ("stage1_s", "stage2_s", "stage3_s", "gcups", "total_pairs", "pairs3d", "gate_thresh", "gate_pass_final"):
            if k in t:
                rows.append(dict(base, metric=k, value=t[k]))
        if "metrics" in r:
            rows += metric_rows(base, r["metrics"])
        for split in ("zeval_all", "zeval_test", "zeval_dev"):
            if split in r:
                rows += zeval_rows(dict(base, benchmark=f"SCOPe40 11,202, {split[6:]} queries" + (" (subset)" if r.get("queries") == "sub" else "")), r[split])
    write(name, rows)


def recall_rows():
    rows = []
    f = WORK / "phase1/scope_recall.json"
    if f.exists():
        d = json.load(open(f))
        for m, r in d["results"].items():
            for lv, v in r.items():
                for b, x in zip(d["budgets"], v):
                    rows.append(dict(benchmark="SCOPe40 11,202, test queries; database SCOPe40 only", method="Stage 1",
                                     version="phase1a", setting=m, metric=f"recall_{lv}@{b}", value=x, hardware="CPU",
                                     date="2026-12-15", run_record="zerop_master/phase1/scope_recall.json"))
    f = WORK / "phase1/scale_recall.json"
    if f.exists():
        d = json.load(open(f))
        for tag, r in d["runs"].items():
            base = dict(benchmark=f"SCOPe40 test queries; database SCOPe40 + AFDB distractors ({r['size']})", method="Stage 1",
                        version="phase1b", setting=r["method"], hardware=A40, date="2026-12-15",
                        run_record="zerop_master/phase1/scale_recall.json")
            rows.append(dict(base, metric="n_db", value=r["n_db"])); rows.append(dict(base, metric="bytes_per_entry", value=r["bytes_per_entry"]))
            for lv, v in r["recall"].items():
                for b, x in zip(d["budgets"], v):
                    rows.append(dict(base, metric=f"recall_{lv}@{b}", value=x))
    write("tab1_stage1_recall.csv", rows)


def cath_ours():
    rows = []
    for p in sorted(glob.glob(str(WORK / "phase2/cath_runs/eval*_fe3_cath_*.json"))):
        d = json.load(open(p)); name = Path(p).name; tag = name.split("_", 1)[1][:-5]
        rec = WORK / f"phase2/cath_runs/{tag}.json"; wall = json.load(open(rec))["wall_s"] if rec.exists() else None
        base = dict(benchmark="CATH S40", method="ours", version="zerop_fe_gpu (frontier-engine)", setting=tag, hardware=A40,
                    date="2026-12-15", run_record=f"zerop_master/phase2/cath_runs/{name}")
        if name.startswith("eval_"):
            if wall: rows.append(dict(base, metric="ms_per_query", value=wall))
            for mode in ("excl", "incl"):
                for k, v in d[mode].items():
                    rows.append(dict(base, metric=f"{k}_{mode}", value=v["value"], ci_lo=v["ci_lo"], ci_hi=v["ci_hi"]))
            for k, v in d["sens_at_fdr"].items(): rows.append(dict(base, metric=k, value=v))
        for ref, dd in d.get("paired", {}).items():
            rn = Path(ref).stem
            for lv, v in dd.items():
                rows.append(dict(base, metric=f"diff_vs_{rn}_{lv}", value=v["diff"], ci_lo=v["ci_lo"], ci_hi=v["ci_hi"]))
    write("tab3_cath_ours.csv", rows)


def zeval_rows(base, z):
    rows = []
    for mode in ("excl", "incl"):
        for lv, d in z["summary"][mode].items():
            ci = z.get("ci", {}).get(mode, {}).get(lv, ["", ""])
            rows.append(dict(base, metric=f"ROC5_{mode}_{lv}", value=d["roc5"], ci_lo=ci[0], ci_hi=ci[1]))
            rows.append(dict(base, metric=f"ROC1_{mode}_{lv}", value=d["roc1"]))
    for k in ("sens_at_fdr1", "sens_at_fdr5", "sens_at_fdr10"):
        if k in z:
            rows.append(dict(base, metric=k, value=z[k]))
    return rows


def foldseek_scope():
    rows = []
    for p in sorted(glob.glob(str(WORK / "phase0/foldseek/*.json"))):
        r = json.load(open(p))
        base = dict(benchmark="SCOPe40", method="foldseek", version=r.get("tool", "foldseek d609cff"),
                    setting=f"{r['tag']} rep{r['rep']} ({r['args']})", hardware="AMD EPYC 7643, 16 threads",
                    date="2026-12-15", run_record=f"zerop_master/phase0/foldseek/{Path(p).name}")
        rows.append(dict(base, metric="wall_s", value=r["wall_s"]))
        rows.append(dict(base, metric="ms_per_query", value=1000 * r["wall_s"] / 11211))
        for qs in ("all", "test", "dev"):
            if qs in r:
                rows += zeval_rows(dict(base, benchmark=f"SCOPe40 11,202, {qs} queries"), r[qs])
    write("tab0_foldseek_scope.csv", rows)


def copy_csv(src, name):
    if not Path(src).exists():
        print("missing", src); return
    rows = list(csv.DictReader(open(src)))
    write(name, rows)


def phase_rows():
    for p in sorted(glob.glob(str(WORK / "phase*/paper_rows/*.csv"))):
        copy_csv(p, Path(p).name)


if __name__ == "__main__":
    a40_baseline()
    phase0_upstream()
    foldseek_scope()
    copy_csv(WORK / "h_cath/cath_baselines.csv", "tab0_cath_baselines.csv")
    copy_csv(WORK / "h_aln/aln_baselines.csv", "tab0_aln_baselines.csv")
    engine_runs("phase2/runs/*.json", "ours", "zerop_fe_gpu (frontier-engine)", "tab2_engine_scope.csv")
    recall_rows()
    cath_ours()
    copy_csv(WORK / "h_codec/paper_rows.csv", "tab5_codec.csv")
    phase_rows()
