"""FAISS indexing of 512D domain vectors (optional dependency: ``faiss-cpu >= 1.16``).

* ``flat``: exact inner product (cosine on unit vectors). This is the Stage-1 used by the
  C++ engine and in the paper's accuracy tables.
* ``ivf``:  IVF index whose coarse centroids come from spherical **e-means**
  (``faiss.contrib.e_means.NumpyEmeans``, 3 epochs) when available, otherwise from FAISS's
  spherical k-means. Any FAISS factory suffix can be used for the lists (e.g. ``Flat``,
  ``SQ8``). Centroid training is unsupervised geometry only: no labels are used.
"""
from __future__ import annotations

import numpy as np

from .constants import TIER0_DIM


def _faiss():
    try:
        import faiss
    except ImportError as e:  # pragma: no cover
        raise ImportError("indexing needs FAISS: pip install 'zerop[faiss]'") from e
    return faiss


def _unit(Z):
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def emeans_centroids(Z, nlist: int, *, nepochs: int = 3, seed: int = 1234):
    """Unit-norm spherical e-means centroids, or None if e-means is not available."""
    try:
        from faiss.contrib.e_means import NumpyEmeans
    except ImportError:
        return None
    em = NumpyEmeans(Z.shape[1], nlist, nepochs=nepochs, spherical=True, batch_law="auto",
                     seed=seed, capture_assignments=False)
    cents, _ = em.train(_unit(Z))
    return _unit(cents)


def build_index(Z, kind: str = "flat", *, nlist: int = 256, lists: str = "Flat",
                nprobe: int = 16, use_emeans: bool = True, seed: int = 1234):
    """Build a FAISS inner-product index over (N, 512) domain vectors."""
    faiss = _faiss()
    Z = _unit(Z)
    d = Z.shape[1]
    if d != TIER0_DIM:
        raise ValueError(f"expected {TIER0_DIM}D vectors, got {d}")
    if kind == "flat":
        idx = faiss.IndexFlatIP(d)
        idx.add(Z)
        return idx
    if kind != "ivf":
        raise ValueError(f"unknown index kind {kind!r}")
    nlist = int(min(nlist, max(1, len(Z) // 4)))
    idx = faiss.index_factory(d, f"IVF{nlist},{lists}", faiss.METRIC_INNER_PRODUCT)
    ivf = faiss.extract_index_ivf(idx)
    cents = emeans_centroids(Z, nlist, seed=seed) if use_emeans else None
    if cents is None:
        cp = faiss.ClusteringParameters()
        cp.spherical = True
        cp.niter = 20
        cp.seed = seed
        clus = faiss.Clustering(d, nlist, cp)
        q = faiss.IndexFlatIP(d)
        clus.train(Z, q)
        cents = _unit(faiss.vector_to_array(clus.centroids).reshape(nlist, d))
    ivf.quantizer.reset()
    ivf.quantizer.add(cents)
    idx.train(Z)          # trains only the list codec; coarse quantizer is already set
    idx.add(Z)
    ivf.nprobe = int(nprobe)
    return idx


def query(index, Zq, k: int = 1000):
    """(scores, ids) for the top-k gallery vectors of each query vector."""
    k = int(min(k, index.ntotal))
    return index.search(_unit(Zq), k)
