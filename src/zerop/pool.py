"""512D Stage-1 domain vector ("Tier-0").

A fixed, untrained pooling of the (L, 55) per-residue descriptors into one unit vector per
domain: within-chain centred lag covariances (lags 1, 2, 4, 8), low-frequency Fourier
position moments, antisymmetric lag terms and a quadratic kernel, combined with fixed
random projections drawn from ``numpy.random.default_rng(77)``. No PCA, no codebook,
no learned weights. Cosine similarity between these vectors is the Stage-1 prefilter.

The 88 x 48 QR projector is shipped as ``data/tier0_p48_seed77.npy`` so the result does not
depend on the local LAPACK build. The other projections are regenerated from the same RNG
stream (draw order preserved).
"""
from __future__ import annotations

import math
from functools import lru_cache
from importlib import resources

import numpy as np

from .constants import TIER0_DIM, TIER0_SEED

_IN_DIM = 88   # the paper pads 55D rows with zeros to the 88D layout of the pooling code


def _l2n(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def _ssqrt(X):
    return np.sign(X) * np.sqrt(np.abs(X))


@lru_cache(maxsize=1)
def projectors():
    rng = np.random.default_rng(TIER0_SEED)
    _ = rng.standard_normal((_IN_DIM, 48))             # consumed by the frozen P48 QR
    with resources.files("zerop.data").joinpath("tier0_p48_seed77.npy").open("rb") as fh:
        P48 = np.load(fh).astype(np.float32)
    iu48 = np.triu_indices(48, k=1)
    iu88 = np.triu_indices(_IN_DIM, k=1)
    P_q512 = (rng.standard_normal((_IN_DIM + len(iu88[0]), 512)) / math.sqrt(512.0)).astype(np.float32)
    _ = rng.standard_normal((_IN_DIM * 2, 128))         # unused block, kept for stream order
    d_lag = 48 + len(iu48[0]) + 4 * 48 * 48 + 6 * 48 + 2 * len(iu48[0])
    P_lag512 = (rng.standard_normal((d_lag, 512)) / math.sqrt(512.0)).astype(np.float32)
    P_f1 = (rng.standard_normal((1024, 512)) / math.sqrt(512.0)).astype(np.float32)
    return dict(P48=P48, iu48=iu48, iu88=iu88, P_q512=P_q512, P_lag512=P_lag512, P_f1=P_f1)


def domain_vector(X, seg) -> np.ndarray:
    """(512,) float32 unit vector from (L, 55) descriptors and (L,) segment ids.

    Domains with L < 5 or non-finite rows get the zero vector.
    """
    X = np.asarray(X, np.float32)
    seg = np.asarray(seg)
    L = len(X)
    if L < 5 or not np.isfinite(X).all():
        return np.zeros(TIER0_DIM, np.float32)
    if X.shape[1] != _IN_DIM:
        X88 = np.zeros((L, _IN_DIM), np.float32)
        X88[:, :X.shape[1]] = X
        X = X88
    X = _l2n(X)
    P = projectors()

    X1 = _l2n(X - X.mean(0, keepdims=True))
    C88 = (X1.T @ X1) / float(L)
    z_quad = _l2n(np.concatenate([0.65 * _l2n(X.mean(0)), _l2n(_ssqrt(C88[P["iu88"]]))]) @ P["P_q512"])

    Xr = _l2n(X @ P["P48"])
    mu = Xr.mean(0, keepdims=True)
    Xc = Xr - mu

    tp = (np.arange(L, dtype=np.float32) + 0.5) / float(L)
    fm = np.stack([np.cos(math.pi * tp), np.sin(math.pi * tp),
                   np.cos(2.0 * math.pi * tp), np.sin(2.0 * math.pi * tp),
                   np.cos(3.0 * math.pi * tp), np.sin(3.0 * math.pi * tp)])

    iu48 = P["iu48"]
    parts = [0.65 * _l2n(mu.ravel()), _l2n(_ssqrt(((Xc.T @ Xc) / float(L))[iu48]))]
    Cl = {}
    for lg in (1, 2, 4, 8):
        if L > lg:
            v = (seg[:-lg] == seg[lg:])[:, None]
            Ccl = ((Xc[:-lg] * v).T @ Xc[lg:]) / max(float(v.sum()), 1.0)
        else:
            Ccl = np.zeros((48, 48), np.float32)
        Cl[lg] = Ccl
        parts.append(0.55 * _l2n(_ssqrt(Ccl.ravel())))
    pm = _l2n(_ssqrt(((fm @ Xc) / math.sqrt(float(L))).ravel()))
    a1 = 0.7 * _l2n(_ssqrt((Cl[1] - Cl[1].T)[iu48]))
    a4 = 0.7 * _l2n(_ssqrt((Cl[4] - Cl[4].T)[iu48]))
    z_lp = _l2n(np.concatenate(parts + [0.55 * pm, 0.55 * a1, 0.55 * a4]) @ P["P_lag512"])
    return _l2n(np.concatenate([z_lp, 0.70 * z_quad]) @ P["P_f1"])
