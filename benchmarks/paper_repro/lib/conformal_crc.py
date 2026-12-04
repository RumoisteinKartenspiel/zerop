"""Canonical Conformal Risk Control (CRC) for protein structure search & alignment.

Replaces the deprecated weighted hierarchical FNR rule (0.50 Fam + 0.35 SFam + 0.15 Fold),
which masked severe Fold/Superfamily false-negative rates behind easy Family hits.

Supported monotone risk functions (Angelopoulos et al., Conformal Risk Control):
  1. Pure per-level FNR (`level in {"Fold", "Superfamily", "Family"}`):
       L_q(lambda) = fraction of level-L positives of query q with score < lambda.
     Queries lacking positives at level L are excluded from that level's calibration
     denominator (targeting level-eligible queries, matching `i22_t389_common.fold_crc`).
     Because homology levels form a nested hierarchy, controlling Fold FNR or
     Superfamily FNR directly controls coarser distant homology without arbitrary weights.
  2. Joint per-level FNR (`levels=("Family", "Superfamily", "Fold")`):
       lambda_perlevel = min_{L in levels} lambda_L(alpha),
     guaranteeing CRC marginal FNR <= alpha at every level simultaneously (`t388_prep.py`).
  3. Stage-2 False Discovery Rate (`fdr_crc`):
       L_q(lambda) = FP_q(lambda) / max(|C_q(lambda)|, 1),
     where FP_q are retrieved non-homologs (different Fold/Topology).

Supports both query-level exchangeability and fold-cluster exchangeability
(`cluster_ids`, averaging per-query loss within each calibration fold cluster so
`G` fold-disjoint clusters form `G` exchangeable units with exact `1/(G + 1)` slack).
"""
from __future__ import annotations
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402

import numpy as np

VALID_LEVELS = ("Family", "Superfamily", "Fold")


def _validate_level(level: str) -> str:
    if level not in VALID_LEVELS:
        raise ValueError(
            f"Unsupported conformal level {level!r}; weighted 'Hierarchical' "
            f"(0.50/0.35/0.15) FNR is deprecated. Use one of {VALID_LEVELS}."
        )
    return level


def query_zscores(scores: np.ndarray, gallery_mask: np.ndarray | None = None,
                  self_cols: np.ndarray | None = None) -> np.ndarray:
    """Per-query z-score across finite gallery entries; self entries set to -inf."""
    scores = np.asarray(scores, dtype=np.float64)
    n_q, n_g = scores.shape
    z = np.full((n_q, n_g), -np.inf, dtype=np.float64)
    gmask = np.ones(n_g, dtype=bool) if gallery_mask is None else np.asarray(gallery_mask, dtype=bool)
    for r in range(n_q):
        valid = gmask & np.isfinite(scores[r]) & (scores[r] > -1e8)
        if self_cols is not None and 0 <= int(self_cols[r]) < n_g:
            valid[int(self_cols[r])] = False
        if np.any(valid):
            vals = scores[r, valid]
            mu = float(vals.mean())
            sd = float(vals.std()) + 1e-6
            z[r, valid] = (vals - mu) / sd
    return z


def _aggregate_clusters(losses: np.ndarray, eligible_rows: list[int],
                        cluster_ids: list | np.ndarray | None) -> tuple[np.ndarray, int]:
    """Optional fold-cluster aggregation: average query losses within each fold cluster."""
    if cluster_ids is None:
        return losses, len(eligible_rows)
    clusters = {}
    for idx_in_elig, r in enumerate(eligible_rows):
        cid = cluster_ids[r]
        clusters.setdefault(cid, []).append(idx_in_elig)
    ordered = [clusters[k] for k in sorted(clusters)]
    agg = np.vstack([losses[rows].mean(axis=0) for rows in ordered])
    return agg, len(ordered)


def level_fnr_crc(
    scores_cal: np.ndarray,
    pos_indices_cal: list[np.ndarray],
    alpha: float = 0.10,
    *,
    level: str = "Fold",
    cluster_ids_cal: list | np.ndarray | None = None,
) -> dict:
    """Exact-breakpoint Conformal Risk Control for pure Fold / Superfamily / Family FNR.

    Args:
        scores_cal: (n_cal, n_gallery) calibration score or per-query z-score matrix.
        pos_indices_cal: length-n_cal list of 1D integer arrays of true positives at `level`.
        alpha: target marginal FNR in (0, 1).
        level: one of {"Fold", "Superfamily", "Family"}. Rejects "Hierarchical".
        cluster_ids_cal: optional fold/topology cluster ID per calibration query.
    """
    _validate_level(level)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    scores_cal = np.asarray(scores_cal, dtype=np.float64)
    if np.isnan(scores_cal).any():
        raise ValueError("scores_cal must not contain NaN (use -inf for excluded entries)")

    use = [r for r, pos in enumerate(pos_indices_cal) if len(pos) > 0]
    if not use:
        raise ValueError(f"No {level}-eligible calibration queries")

    pos_scores = [np.sort(scores_cal[r, np.asarray(pos_indices_cal[r], dtype=np.int64)]) for r in use]
    finite_pos = np.concatenate([s[np.isfinite(s)] for s in pos_scores])
    grid = np.r_[-np.inf, np.unique(finite_pos), np.inf]

    q_losses = np.empty((len(use), len(grid)), dtype=np.float64)
    for idx, s in enumerate(pos_scores):
        q_losses[idx] = np.searchsorted(s, grid, side="left") / float(len(s))

    unit_losses, n_units = _aggregate_clusters(q_losses, use, cluster_ids_cal)
    upper = (unit_losses.sum(axis=0) + 1.0) / (float(n_units) + 1.0)
    feasible = np.flatnonzero(upper <= alpha)
    if len(feasible) > 0:
        j = int(feasible[-1])
        certified = True
    else:
        j = 0
        certified = False

    lam = float(grid[j])
    return dict(
        level=level,
        alpha=float(alpha),
        lambda_=lam,
        n_units=int(n_units),
        unit_type="fold_cluster" if cluster_ids_cal is not None else "query",
        n_eligible_queries=len(use),
        n_total_queries=len(pos_indices_cal),
        calibration_fnr=float(unit_losses[:, j].mean()),
        calibration_query_fnr=float(q_losses[:, j].mean()),
        crc_upper=float(upper[j]),
        certified=certified,
        full_set_fallback=(not certified),
    )


def perlevel_fnr_crc(
    scores_cal: np.ndarray,
    hits_cal: dict[str, list[np.ndarray]],
    alpha: float = 0.10,
    *,
    levels: tuple[str, ...] = VALID_LEVELS,
    cluster_ids_cal: list | np.ndarray | None = None,
) -> dict:
    """Simultaneous per-level CRC (`t388_prep.py`): `lambda = min_{L in levels} lambda_L(alpha)`."""
    for lv in levels:
        _validate_level(lv)
    by_level = {
        lv: level_fnr_crc(scores_cal, hits_cal[lv], alpha, level=lv, cluster_ids_cal=cluster_ids_cal)
        for lv in levels
    }
    binding = min(levels, key=lambda lv: by_level[lv]["lambda_"])
    certified = all(by_level[lv]["certified"] for lv in levels)
    return dict(
        alpha=float(alpha),
        lambda_=float(by_level[binding]["lambda_"]),
        binding_level=binding,
        certified=certified,
        full_set_fallback=(not certified),
        by_level=by_level,
    )


def evaluate_fnr_and_size(
    scores: np.ndarray,
    hits: dict[str, list[np.ndarray]],
    lam: float,
    *,
    self_cols: np.ndarray | None = None,
    gallery_mask: np.ndarray | None = None,
) -> dict:
    """Evaluate empirical FNR per level, recall cap, and candidate set sizes at threshold `lam`."""
    scores = np.asarray(scores, dtype=np.float64)
    cand = scores >= lam
    if gallery_mask is not None:
        cand &= np.asarray(gallery_mask, dtype=bool)[None, :]
    if self_cols is not None:
        for r, c in enumerate(self_cols):
            if 0 <= int(c) < cand.shape[1]:
                cand[r, int(c)] = False

    sizes = cand.sum(axis=1)
    fnr_by_level = {}
    recall_by_level = {}
    eligible_by_level = {}
    for lv in VALID_LEVELS:
        if lv not in hits:
            continue
        vals = [1.0 - float(cand[r, np.asarray(pos, dtype=np.int64)].mean())
                for r, pos in enumerate(hits[lv]) if len(pos) > 0]
        eligible_by_level[lv] = len(vals)
        fnr_by_level[lv] = float(np.mean(vals)) if vals else float("nan")
        recall_by_level[lv] = float(1.0 - np.mean(vals)) if vals else float("nan")

    return dict(
        lambda_=float(lam),
        mean_k=float(sizes.mean()),
        median_k=float(np.median(sizes)),
        p90_k=float(np.percentile(sizes, 90)),
        fnr=fnr_by_level,
        recall=recall_by_level,
        eligible=eligible_by_level,
    )


def fdr_crc(
    scores_cal: np.ndarray,
    nonhomolog_mask_cal: np.ndarray,
    alpha_fdr: float = 0.10,
    *,
    grid: np.ndarray | None = None,
    cluster_ids_cal: list | np.ndarray | None = None,
) -> dict:
    """Stage-2 False Discovery Rate CRC via per-query monotone envelope.

    Because raw FDR_q(lambda) = FP_q(lambda) / max(|C_q(lambda)|, 1) is not monotone in lambda,
    we construct the per-query monotone upper envelope:
        L_tilde_q(lambda) = sup_{t >= lambda} FDR_q(t) >= FDR_q(lambda),
    which is bounded in [0, 1] and monotone non-increasing in lambda for EVERY query before
    averaging. On a fixed threshold grid, applying finite-sample CRC to L_tilde_q controls
    E[FDR_test(lambda_hat)] <= E[L_tilde_test(lambda_hat)] <= alpha_fdr under exchangeability.
    """
    if not (0.0 < alpha_fdr < 1.0):
        raise ValueError(f"alpha_fdr must lie in (0, 1), got {alpha_fdr}")
    scores_cal = np.asarray(scores_cal, dtype=np.float64)
    fp_mask = np.asarray(nonhomolog_mask_cal, dtype=bool)
    assert scores_cal.shape == fp_mask.shape

    finite = scores_cal[np.isfinite(scores_cal) & (scores_cal > -1e8)]
    if grid is None:
        if len(finite) > 4000:
            qs = np.linspace(0.0, 1.0, 4001)
            grid = np.r_[np.unique(np.quantile(finite, qs)), np.inf]
        else:
            grid = np.r_[np.unique(finite), np.inf]

    n_q = len(scores_cal)
    q_fdr_raw = np.zeros((n_q, len(grid)), dtype=np.float64)
    q_fdr_env = np.zeros((n_q, len(grid)), dtype=np.float64)
    for r in range(n_q):
        s_all = np.sort(scores_cal[r][np.isfinite(scores_cal[r]) & (scores_cal[r] > -1e8)])
        s_fp = np.sort(scores_cal[r][fp_mask[r] & np.isfinite(scores_cal[r]) & (scores_cal[r] > -1e8)])
        n_ret = len(s_all) - np.searchsorted(s_all, grid, side="left")
        n_fp = len(s_fp) - np.searchsorted(s_fp, grid, side="left")
        raw_r = np.where(n_ret > 0, n_fp / np.maximum(n_ret, 1), 0.0)
        q_fdr_raw[r] = raw_r
        # Per-query monotone non-increasing upper envelope BEFORE averaging:
        q_fdr_env[r] = np.maximum.accumulate(raw_r[::-1])[::-1]

    rows = list(range(n_q))
    unit_fdr_env, n_units = _aggregate_clusters(q_fdr_env, rows, cluster_ids_cal)
    unit_fdr_raw, _ = _aggregate_clusters(q_fdr_raw, rows, cluster_ids_cal)
    upper = (unit_fdr_env.sum(axis=0) + 1.0) / (float(n_units) + 1.0)
    feasible = np.flatnonzero(upper <= alpha_fdr)
    j = int(feasible[0]) if len(feasible) > 0 else len(grid) - 1
    return dict(
        alpha_fdr=float(alpha_fdr),
        lambda_=float(grid[j]),
        n_units=int(n_units),
        calibration_fdr=float(unit_fdr_raw[:, j].mean()),
        calibration_fdr_envelope=float(unit_fdr_env[:, j].mean()),
        crc_upper=float(upper[j]),
        empty_set_fallback=(j == len(grid) - 1),
    )
