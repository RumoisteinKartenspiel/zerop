"""Multimer and multi-domain scoring.

Multimer
--------
Each complex is split into chains; every query chain is aligned to every target chain with the
monomer 0p score s (fwd - rev, times sqrt(LDDT * TM) when TM-align is available). Chains are
paired one-to-one by maximum-weight bipartite matching (Hungarian), and the complex score is the
length-symmetric matched-subunit density

    S(Q, T) = 1/2 (1/L_Q + 1/L_T) * sum_{matched (q, t)} max(0, s(q, t))

which uses the same 1/2 (1/L_Q + 1/L_T) normalisation as Foldseek-Multimer's avgTM and has no
fitted weight. The paper's headline multimer row also multiplies this by Foldseek
``scoremultimer`` avgTM (geometric mean); that step needs a Foldseek binary and is provided only
in ``benchmarks/paper_repro``.

Multi-domain
------------
``sw_gotoh_iter2 --iter2`` adds a second, non-overlapping local alignment after masking the
first one (both >= 15 residues and positive after the reverse-decoy subtraction), so two-domain
queries can match both domains of a target.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .features import featurize
from .io import Entry, write_coords_bin, write_feat_bin
from .pool import domain_vector
from .search import align_pairs
from .structure import list_chains, read_structure


def _hungarian(M):
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "multimer Hungarian chain matching needs SciPy: pip install 'zerop[multimer]'"
        ) from e
    return linear_sum_assignment(-M)


def chain_entries(path, prefix: str | None = None):
    """One :class:`Entry` per chain of a complex file (names ``<prefix>_<chain>``)."""
    full = read_structure(path)
    prefix = prefix or full.name
    out = []
    for ch in list_chains(full):
        b = full.select_chain(ch)
        X = featurize(b.bb, b.seg)
        out.append(Entry(f"{prefix}_{ch}", b.ca.astype(np.float32), b.seq, X, b.seg, domain_vector(X, b.seg)))
    return out


def multimer_scores(complexes: dict, pairs, *, rescore3d=None):
    """Score complex pairs.

    complexes: {complex_name: [Entry per chain]}; pairs: iterable of (query_complex, target_complex).
    Returns {(q, t): dict(score, matches=[(q_chain, t_chain, s)])}.
    """
    pairs = list(pairs)
    entries, seen = [], set()
    for q, t in pairs:
        for c in (q, t):
            if c not in seen:
                seen.add(c)
                entries += complexes[c]
    chain_pairs = sorted({(a.name, b.name) for q, t in pairs for a in complexes[q] for b in complexes[t]})
    with tempfile.TemporaryDirectory() as td:
        cb, fb = Path(td) / "c.bin", Path(td) / "f.bin"
        write_coords_bin(cb, entries)
        write_feat_bin(fb, entries)
        hits = align_pairs(cb, fb, chain_pairs, rescore3d=rescore3d)
    s = {(h.query, h.target): h.score for h in hits}
    out = {}
    for q, t in pairs:
        qc, tc = complexes[q], complexes[t]
        M = np.array([[max(0.0, s.get((a.name, b.name), 0.0)) for b in tc] for a in qc])
        r, c = _hungarian(M)
        LQ = sum(len(e.ca) for e in qc)
        LT = sum(len(e.ca) for e in tc)
        total = float(M[r, c].sum())
        out[(q, t)] = dict(score=0.5 * (1.0 / LQ + 1.0 / LT) * total,
                           matches=[(qc[i].name, tc[j].name, float(M[i, j])) for i, j in zip(r, c)])
    return out


def multidomain_pairs(coords_bin, feat_bin, pairs, *, rescore3d=None, dump_aln=None):
    """Two-pass (multi-domain) 0p scores for explicit pairs."""
    return align_pairs(coords_bin, feat_bin, pairs, rescore3d=rescore3d, dump_aln=dump_aln,
                       kernel="sw_gotoh_iter2", extra=("--iter2",))
