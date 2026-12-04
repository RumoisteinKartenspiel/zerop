#!/usr/bin/env python3
"""Verify sw_fast_0p_gpu hit-TSV numerical parity against a CPU golden TSV.

Inputs are headerless rows: query<TAB>target<TAB>score.  The script uses
file order as rank order, matching the sw_fast_0p_mmap/search contract.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Hits:
    path: str
    rows: list[tuple[str, str, float]]
    by_query: dict[str, list[tuple[str, float]]]
    pair_score: dict[tuple[str, str], float]
    query_order: list[str]
    duplicate_pairs: int
    nonfinite_scores: int


class InputError(Exception):
    pass


def load_hits(path: str) -> Hits:
    rows: list[tuple[str, str, float]] = []
    by_query: dict[str, list[tuple[str, float]]] = {}
    pair_score: dict[tuple[str, str], float] = {}
    query_order: list[str] = []
    duplicate_pairs = 0
    nonfinite_scores = 0

    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError as e:
        raise InputError(f"cannot open {path}: {e}") from e

    with fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                raise InputError(f"{path}:{lineno}: expected at least 3 TSV columns, got {len(cols)}")
            q, t, s_txt = cols[0], cols[1], cols[2]
            if not q or not t:
                raise InputError(f"{path}:{lineno}: empty query or target name")
            try:
                s = float(s_txt)
            except ValueError as e:
                raise InputError(f"{path}:{lineno}: invalid score {s_txt!r}") from e
            if not math.isfinite(s):
                nonfinite_scores += 1
            rows.append((q, t, s))
            if q not in by_query:
                by_query[q] = []
                query_order.append(q)
            by_query[q].append((t, s))
            key = (q, t)
            if key in pair_score:
                duplicate_pairs += 1
            else:
                pair_score[key] = s

    if not rows:
        raise InputError(f"{path}: no hit rows")
    return Hits(path, rows, by_query, pair_score, query_order, duplicate_pairs, nonfinite_scores)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return math.nan
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    if sxx == 0.0 or syy == 0.0:
        return math.nan
    return sxy / math.sqrt(sxx * syy)


def rankdata(values: list[float]) -> list[float]:
    """Average ranks, one-based, with ties handled like scipy.stats.rankdata."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        v = values[order[i]]
        while j < len(order) and values[order[j]] == v:
            j += 1
        # Zero-based positions i..j-1 correspond to one-based ranks i+1..j.
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return math.nan
    return pearson(rankdata(xs), rankdata(ys))


def percentile_nearest_rank(values: list[float], frac: float) -> float:
    if not values:
        return math.nan
    vals = sorted(values)
    idx = max(0, min(len(vals) - 1, int(math.ceil(frac * len(vals))) - 1))
    return vals[idx]


def finite_pairs(xs: Iterable[float], ys: Iterable[float]) -> tuple[list[float], list[float], int]:
    ox: list[float] = []
    oy: list[float] = []
    dropped = 0
    for x, y in zip(xs, ys):
        if math.isfinite(x) and math.isfinite(y):
            ox.append(x)
            oy.append(y)
        else:
            dropped += 1
    return ox, oy, dropped


def compare_score_maps(a: Hits, b: Hits) -> dict:
    shared_keys = sorted(set(a.pair_score) & set(b.pair_score))
    xa = [a.pair_score[k] for k in shared_keys]
    xb = [b.pair_score[k] for k in shared_keys]
    xa_f, xb_f, nonfinite_dropped = finite_pairs(xa, xb)
    diffs = [abs(x - y) for x, y in zip(xa_f, xb_f)]
    out = {
        "shared_pairs": len(shared_keys),
        "pairs_only_in_a": len(set(a.pair_score) - set(b.pair_score)),
        "pairs_only_in_b": len(set(b.pair_score) - set(a.pair_score)),
        "finite_pairs_used": len(xa_f),
        "nonfinite_pairs_dropped": nonfinite_dropped,
        "pearson_r": pearson(xa_f, xb_f),
        "spearman_rho": spearman(xa_f, xb_f),
        "max_abs_diff": max(diffs) if diffs else math.nan,
        "median_abs_diff": statistics.median(diffs) if diffs else math.nan,
        "p99_abs_diff": percentile_nearest_rank(diffs, 0.99) if diffs else math.nan,
        "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else math.nan,
    }

    # Per-query score diagnostics are important because pooled correlation can
    # hide one badly scaled or incorrectly reversed query.
    qstats = []
    for q in sorted(set(a.by_query) & set(b.by_query)):
        ta = {t: s for t, s in a.by_query[q]}
        tb = {t: s for t, s in b.by_query[q]}
        shared_t = sorted(set(ta) & set(tb))
        xs = [ta[t] for t in shared_t]
        ys = [tb[t] for t in shared_t]
        xs, ys, _ = finite_pairs(xs, ys)
        ds = [abs(x - y) for x, y in zip(xs, ys)]
        qstats.append({
            "query": q,
            "shared_pairs": len(xs),
            "spearman_rho": spearman(xs, ys),
            "median_abs_diff": statistics.median(ds) if ds else math.nan,
            "max_abs_diff": max(ds) if ds else math.nan,
        })
    finite_rhos = [x["spearman_rho"] for x in qstats if math.isfinite(x["spearman_rho"])]
    out["per_query"] = qstats
    out["per_query_spearman_mean"] = sum(finite_rhos) / len(finite_rhos) if finite_rhos else math.nan
    out["per_query_spearman_min"] = min(finite_rhos) if finite_rhos else math.nan
    return out


def unique_in_order(values: Iterable[str]) -> list[str]:
    seen = set()
    out = []
    for x in values:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def top_ids(h: Hits, q: str, n: int) -> list[str]:
    return unique_in_order(t for t, _ in h.by_query.get(q, [])[:n])


def overlap_metrics(gpu: Hits, cpu: Hits, n: int) -> dict:
    rows = []
    for q in cpu.query_order:
        ct = top_ids(cpu, q, n)
        gt = top_ids(gpu, q, n)
        cs = set(ct)
        gs = set(gt)
        inter = len(cs & gs)
        union = len(cs | gs)
        rows.append({
            "query": q,
            "cpu_n": len(cs),
            "gpu_n": len(gs),
            "intersection": inter,
            "recall": inter / len(cs) if cs else math.nan,
            "precision": inter / len(gs) if gs else math.nan,
            "jaccard": inter / union if union else math.nan,
            "missing_in_gpu": sorted(cs - gs),
            "extra_in_gpu": sorted(gs - cs),
        })
    def agg(key: str) -> dict:
        vals = [r[key] for r in rows if math.isfinite(r[key])]
        return {
            "mean": sum(vals) / len(vals) if vals else math.nan,
            "min": min(vals) if vals else math.nan,
            "median": statistics.median(vals) if vals else math.nan,
        }
    return {
        "n": n,
        "queries": len(rows),
        "recall": agg("recall"),
        "precision": agg("precision"),
        "jaccard": agg("jaccard"),
        "mean_intersection": sum(r["intersection"] for r in rows) / len(rows) if rows else math.nan,
        "per_query": rows,
    }


def exact_agreement(gpu: Hits, cpu: Hits) -> dict:
    top1_exact = 0
    top10_ordered_exact = 0
    top10_recalls = []
    rows = []
    for q in cpu.query_order:
        ct1 = top_ids(cpu, q, 1)
        gt1 = top_ids(gpu, q, 1)
        ct10 = top_ids(cpu, q, 10)
        gt10 = top_ids(gpu, q, 10)
        r1 = bool(ct1 and gt1 and ct1[0] == gt1[0])
        r10ordered = ct10 == gt10
        recall10 = len(set(ct10) & set(gt10)) / len(ct10) if ct10 else math.nan
        top1_exact += int(r1)
        top10_ordered_exact += int(r10ordered)
        top10_recalls.append(recall10)
        rows.append({
            "query": q,
            "top1_exact": r1,
            "cpu_top1": ct1[0] if ct1 else None,
            "gpu_top1": gt1[0] if gt1 else None,
            "top10_ordered_exact": r10ordered,
            "top10_recall": recall10,
            "cpu_top10": ct10,
            "gpu_top10": gt10,
        })
    denom = len(cpu.query_order)
    finite10 = [x for x in top10_recalls if math.isfinite(x)]
    return {
        "top1_exact_count": top1_exact,
        "top1_exact_rate": top1_exact / denom if denom else math.nan,
        "top10_ordered_exact_count": top10_ordered_exact,
        "top10_ordered_exact_rate": top10_ordered_exact / denom if denom else math.nan,
        "top10_overlap_mean": sum(finite10) / len(finite10) if finite10 else math.nan,
        "top10_overlap_min": min(finite10) if finite10 else math.nan,
        "per_query": rows,
    }


def fmt(x: float, digits: int = 6) -> str:
    if x is None or not math.isfinite(x):
        return "nan"
    return f"{x:.{digits}g}"


def summarize_worst(score_cmp: dict, agree: dict, ov100: dict, limit: int) -> list[dict]:
    byq = {}
    for r in score_cmp.get("per_query", []):
        byq.setdefault(r["query"], {})["score"] = r
    for r in agree.get("per_query", []):
        byq.setdefault(r["query"], {})["agreement"] = r
    for r in ov100.get("per_query", []):
        byq.setdefault(r["query"], {})["top100"] = r

    def badness(item):
        q, d = item
        ag = d.get("agreement", {})
        sc = d.get("score", {})
        t100 = d.get("top100", {})
        return (
            ag.get("top10_recall", 1.0),
            t100.get("recall", 1.0),
            -(sc.get("median_abs_diff", 0.0) if math.isfinite(sc.get("median_abs_diff", math.nan)) else 999999.0),
            q,
        )

    out = []
    for q, d in sorted(byq.items(), key=badness)[:limit]:
        sc = d.get("score", {})
        ag = d.get("agreement", {})
        t100 = d.get("top100", {})
        out.append({
            "query": q,
            "top10_recall": ag.get("top10_recall"),
            "top1_exact": ag.get("top1_exact"),
            "cpu_top1": ag.get("cpu_top1"),
            "gpu_top1": ag.get("gpu_top1"),
            "top100_recall": t100.get("recall"),
            "top100_jaccard": t100.get("jaccard"),
            "shared_pairs": sc.get("shared_pairs"),
            "spearman_rho": sc.get("spearman_rho"),
            "median_abs_diff": sc.get("median_abs_diff"),
            "max_abs_diff": sc.get("max_abs_diff"),
        })
    return out


def analyze(gpu_path: str, cpu_path: str, expected_queries: int) -> tuple[dict, Hits, Hits]:
    gpu = load_hits(gpu_path)
    cpu = load_hits(cpu_path)
    cpu_q = set(cpu.query_order)
    gpu_q = set(gpu.query_order)
    shared_q = sorted(cpu_q & gpu_q)
    missing_q = sorted(cpu_q - gpu_q)
    extra_q = sorted(gpu_q - cpu_q)
    coverage = {
        "expected_queries": expected_queries,
        "cpu_queries": len(cpu_q),
        "gpu_queries": len(gpu_q),
        "covered_cpu_queries": len(shared_q),
        "coverage_vs_cpu": len(shared_q) / len(cpu_q) if cpu_q else math.nan,
        "coverage_vs_expected": len(shared_q) / expected_queries if expected_queries else math.nan,
        "missing_queries": missing_q,
        "extra_queries": extra_q,
        "full_coverage": (len(shared_q) == expected_queries and len(cpu_q) == expected_queries),
    }
    scores = compare_score_maps(gpu, cpu)
    overlaps = {str(n): overlap_metrics(gpu, cpu, n) for n in (100, 500)}
    agreement = exact_agreement(gpu, cpu)
    result = {
        "gpu_tsv": gpu_path,
        "cpu_tsv": cpu_path,
        "coverage": coverage,
        "rows": {
            "gpu_rows": len(gpu.rows),
            "cpu_rows": len(cpu.rows),
            "gpu_duplicate_pairs": gpu.duplicate_pairs,
            "cpu_duplicate_pairs": cpu.duplicate_pairs,
            "gpu_nonfinite_scores": gpu.nonfinite_scores,
            "cpu_nonfinite_scores": cpu.nonfinite_scores,
        },
        "score_comparison": scores,
        "top_overlap": overlaps,
        "exact_agreement": agreement,
    }
    return result, gpu, cpu


def print_report(result: dict, gates: dict, fp32_result: dict | None, fp32_context: dict | None, max_diag: int) -> None:
    cov = result["coverage"]
    sc = result["score_comparison"]
    ag = result["exact_agreement"]
    rows = result["rows"]
    print("PARITY SUMMARY")
    print(f"  gpu_tsv: {result['gpu_tsv']}")
    print(f"  cpu_tsv: {result['cpu_tsv']}")
    print(
        "  query_coverage: "
        f"{cov['covered_cpu_queries']}/{cov['expected_queries']} covered "
        f"(cpu={cov['cpu_queries']}, gpu={cov['gpu_queries']}, "
        f"missing={len(cov['missing_queries'])}, extra={len(cov['extra_queries'])})"
    )
    print(f"  rows: gpu={rows['gpu_rows']} cpu={rows['cpu_rows']} duplicate_pairs gpu/cpu={rows['gpu_duplicate_pairs']}/{rows['cpu_duplicate_pairs']}")
    print(
        "  shared_score_pairs: "
        f"{sc['shared_pairs']} (only_gpu={sc['pairs_only_in_a']}, only_cpu={sc['pairs_only_in_b']})"
    )
    print(
        "  scores_gpu_vs_cpu: "
        f"pearson_r={fmt(sc['pearson_r'], 8)} spearman_rho={fmt(sc['spearman_rho'], 8)} "
        f"median_abs_diff={fmt(sc['median_abs_diff'])} p99_abs_diff={fmt(sc['p99_abs_diff'])} "
        f"max_abs_diff={fmt(sc['max_abs_diff'])}"
    )
    print(
        "  per_query_spearman: "
        f"mean={fmt(sc['per_query_spearman_mean'], 8)} min={fmt(sc['per_query_spearman_min'], 8)}"
    )
    for n in ("100", "500"):
        ov = result["top_overlap"][n]
        print(
            f"  top{n}_overlap: "
            f"recall_mean={fmt(ov['recall']['mean'], 8)} recall_min={fmt(ov['recall']['min'], 8)} "
            f"jaccard_mean={fmt(ov['jaccard']['mean'], 8)} jaccard_min={fmt(ov['jaccard']['min'], 8)}"
        )
    print(
        "  exact_agreement: "
        f"top1={ag['top1_exact_count']}/{cov['cpu_queries']} ({fmt(ag['top1_exact_rate'], 6)}) "
        f"top10_ordered={ag['top10_ordered_exact_count']}/{cov['cpu_queries']} ({fmt(ag['top10_ordered_exact_rate'], 6)}) "
        f"top10_overlap_mean={fmt(ag['top10_overlap_mean'], 8)}"
    )

    if fp32_result is not None:
        fs = fp32_result["score_comparison"]
        print("FP32 REFERENCE")
        print(f"  cpu_fp32_tsv: {fp32_result['cpu_tsv']}")
        print(
            "  gpu_vs_cpu_fp32: "
            f"pearson_r={fmt(fs['pearson_r'], 8)} spearman_rho={fmt(fs['spearman_rho'], 8)} "
            f"median_abs_diff={fmt(fs['median_abs_diff'])} p99_abs_diff={fmt(fs['p99_abs_diff'])} "
            f"max_abs_diff={fmt(fs['max_abs_diff'])}"
        )
    if fp32_context is not None:
        cs = fp32_context["score_comparison"]
        print(
            "  cpu_int8_vs_cpu_fp32_context: "
            f"pearson_r={fmt(cs['pearson_r'], 8)} spearman_rho={fmt(cs['spearman_rho'], 8)} "
            f"median_abs_diff={fmt(cs['median_abs_diff'])} p99_abs_diff={fmt(cs['p99_abs_diff'])} "
            f"max_abs_diff={fmt(cs['max_abs_diff'])}"
        )

    print("GATES")
    for name, g in gates.items():
        print(f"  {'PASS' if g['pass'] else 'FAIL'} {name}: value={fmt(g['value'], 8)} threshold {g['threshold']}")

    failing = [name for name, g in gates.items() if not g["pass"]]
    if failing:
        print(f"DIAGNOSTICS (worst {max_diag} queries; failing gates: {', '.join(failing)})")
        worst = summarize_worst(sc, ag, result["top_overlap"]["100"], max_diag)
        print("  query\ttop10_recall\ttop100_recall\tspearman\tmedian_abs\tmax_abs\tcpu_top1\tgpu_top1")
        for r in worst:
            print(
                f"  {r['query']}\t{fmt(r['top10_recall'])}\t{fmt(r['top100_recall'])}\t"
                f"{fmt(r['spearman_rho'])}\t{fmt(r['median_abs_diff'])}\t{fmt(r['max_abs_diff'])}\t"
                f"{r['cpu_top1']}\t{r['gpu_top1']}"
            )
        if cov["missing_queries"]:
            print("  missing_queries: " + ",".join(cov["missing_queries"][:20]))
        if cov["extra_queries"]:
            print("  extra_queries: " + ",".join(cov["extra_queries"][:20]))


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gpu-tsv", required=True, help="GPU hit TSV to test")
    ap.add_argument("--cpu-tsv", required=True, help="CPU golden hit TSV")
    ap.add_argument("--cpu-fp32-tsv", default=None, help="optional CPU fp32 golden TSV for diagnostic comparison")
    ap.add_argument("--expected-queries", type=int, default=64, help="expected complete SCOPe probe query count")
    ap.add_argument("--min-spearman", type=float, default=0.999, help="minimum pooled Spearman rho on shared pairs")
    ap.add_argument("--max-median-abs-diff", type=float, default=1.0, help="maximum median absolute score difference")
    ap.add_argument("--min-top10-overlap", type=float, default=0.98, help="minimum mean per-query top-10 target overlap")
    ap.add_argument("--strict-exact", action="store_true", help="require byte-identical TSVs, identical candidate sets, and 0.0 max abs diff (use --exact-stage1 on GPU if Stage-1 ties differ)")
    ap.add_argument("--allow-incomplete-coverage", action="store_true", help="do not hard-fail when fewer than expected queries are covered")
    ap.add_argument("--json-out", default=None, help="optional path for a machine-readable parity report")
    ap.add_argument("--max-diagnostics", type=int, default=10, help="number of worst queries to print on failure")
    args = ap.parse_args(argv)

    try:
        result, gpu, cpu = analyze(args.gpu_tsv, args.cpu_tsv, args.expected_queries)
        fp32_result = None
        fp32_context = None
        if args.cpu_fp32_tsv:
            fp32_result, _gpu_again, cpu_fp32 = analyze(args.gpu_tsv, args.cpu_fp32_tsv, args.expected_queries)
            # Contextual int8 quantization error: this distinguishes a broken GPU
            # implementation from the expected int8-vs-fp32 numerical difference.
            fp32_context = {
                "gpu_tsv": args.cpu_tsv,
                "cpu_tsv": args.cpu_fp32_tsv,
                "score_comparison": compare_score_maps(cpu, cpu_fp32),
            }

        sc = result["score_comparison"]
        ag = result["exact_agreement"]
        cov = result["coverage"]
        gates = {
            "query_coverage": {
                "value": cov["covered_cpu_queries"],
                "threshold": f"== {args.expected_queries}",
                "pass": bool(cov["full_coverage"] or args.allow_incomplete_coverage),
            },
            "spearman_rho": {
                "value": sc["spearman_rho"],
                "threshold": f">= {args.min_spearman}",
                "pass": bool(math.isfinite(sc["spearman_rho"]) and sc["spearman_rho"] >= args.min_spearman),
            },
            "median_abs_diff": {
                "value": sc["median_abs_diff"],
                "threshold": f"<= {args.max_median_abs_diff}",
                "pass": bool(math.isfinite(sc["median_abs_diff"]) and sc["median_abs_diff"] <= args.max_median_abs_diff),
            },
            "top10_overlap": {
                "value": ag["top10_overlap_mean"],
                "threshold": f">= {args.min_top10_overlap}",
                "pass": bool(math.isfinite(ag["top10_overlap_mean"]) and ag["top10_overlap_mean"] >= args.min_top10_overlap),
            },
        }
        if args.strict_exact:
            byte_exact = Path(args.gpu_tsv).read_bytes() == Path(args.cpu_tsv).read_bytes()
            cand_mismatches = int(sc["pairs_only_in_a"]) + int(sc["pairs_only_in_b"])
            gates["candidate_set_exact"] = {
                "value": cand_mismatches,
                "threshold": "== 0",
                "pass": cand_mismatches == 0,
            }
            gates["max_abs_diff_exact"] = {
                "value": sc["max_abs_diff"],
                "threshold": "== 0.0",
                "pass": bool(math.isfinite(sc["max_abs_diff"]) and sc["max_abs_diff"] == 0.0),
            }
            gates["tsv_byte_exact"] = {
                "value": byte_exact,
                "threshold": "== True",
                "pass": bool(byte_exact),
            }
        passed = all(g["pass"] for g in gates.values())

        print_report(result, gates, fp32_result, fp32_context, args.max_diagnostics)
        print(f"PARITY_RESULT: {'PASS' if passed else 'FAIL'}")

        if args.json_out:
            payload = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "passed": passed,
                "gates": gates,
                "primary": result,
                "gpu_vs_cpu_fp32": fp32_result,
                "cpu_int8_vs_cpu_fp32_context": fp32_context,
            }
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(json_safe(payload), indent=2) + "\n", encoding="utf-8")
        return 0 if passed else 1
    except InputError as e:
        print(f"INPUT_ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
