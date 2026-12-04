"""Opt-in parity check against the paper's ca_reflect feature stores.

Set ZEROP_PARITY_DATA to a directory containing
    all_ids_scope.txt                       (benchmark domain IDs)
    scope_target_ca_reflect.meta            (gallery names, lengths and row offsets)
    feat_scope_ca_reflect.bin               (55D rows)
    tier0_vec512_ca_reflect_scope.npz       (512D vectors, keys: names, Z)
By default the test checks the bundled fixtures. To sample the gallery, also set
ZEROP_SCOPE_PDBSTYLE to a SCOPe40 v2.01 pdbstyle tree (<pdbstyle>/<id[2:4]>/<id>.ent)
and optionally ZEROP_PARITY_N (default 200 domains, evenly spaced over the gallery).
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from zerop.features import featurize
from zerop.pool import domain_vector
from zerop.structure import read_structure

DATA = os.environ.get("ZEROP_PARITY_DATA")
PDBSTYLE = os.environ.get("ZEROP_SCOPE_PDBSTYLE")
pytestmark = pytest.mark.skipif(not DATA, reason="set ZEROP_PARITY_DATA to the ca_reflect feature store")


def test_paper_parity():
    d = Path(DATA)
    ids = (d / "all_ids_scope.txt").read_text().splitlines()
    meta = (d / "scope_target_ca_reflect.meta").read_bytes()
    header = struct.Struct("<8sIIIIQIIQQQ")
    rec = struct.Struct("<QIHHIIII")
    magic, n_doms, _, dim, _, total_res, _, hash_cap, _, _, _ = header.unpack_from(meta)
    assert magic.startswith(b"0PDBv4") and dim == 55
    names_start = header.size + n_doms * rec.size + hash_cap * 8
    off = {}
    for i in range(n_doms):
        row, name_offset, name_size, length, _, _, _, _ = rec.unpack_from(meta, header.size + i * rec.size)
        start = names_start + name_offset
        off[meta[start:start + name_size].decode("ascii")] = (row, length)
    assert len(ids) == n_doms and set(ids) == set(off)
    raw = np.memmap(d / "feat_scope_ca_reflect.bin", "<f4", "r").reshape(total_res, dim)
    with np.load(d / "tier0_vec512_ca_reflect_scope.npz") as z:
        vectors = dict(zip(z["names"], z["Z"]))
    if PDBSTYLE:
        n = int(os.environ.get("ZEROP_PARITY_N", "200"))
        alignable = [nm for nm in ids if off[nm][1]]
        pick = [alignable[i] for i in np.linspace(0, len(alignable) - 1, n).astype(int)]
        paths = [Path(PDBSTYLE) / nm[2:4] / f"{nm}.ent" for nm in pick]
    else:
        paths = sorted((Path(__file__).parent / "data").glob("*.ent"))
    err55 = err512 = 0.0
    checked, missing, len_mismatch = 0, 0, []
    for p in paths:
        nm = p.stem
        if not p.exists():
            missing += 1
            continue
        b = read_structure(p)
        o, L = off[nm]
        if len(b) != L:          # domain boundaries differ between SCOPe builds; not a featurizer issue
            len_mismatch.append((nm, len(b), L))
            continue
        X = featurize(b.bb, b.seg)
        assert np.isfinite(X).all(), f"non-finite 55D features for {nm}"
        err55 = max(err55, float(np.abs(X - raw[o:o + L]).max()))
        v = domain_vector(X, b.seg)
        assert np.isfinite(v).all(), f"non-finite 512D vector for {nm}"
        err512 = max(err512, float(np.abs(v - vectors[nm]).max()))
        checked += 1
    print(f"parity: {checked} domains, max|d55|={err55:.3e}, max|d512|={err512:.3e}, "
          f"missing files={missing}, length mismatches={len(len_mismatch)} {len_mismatch[:5]}")
    assert checked >= (max(1, len(paths) // 3) if PDBSTYLE else len(paths))
    assert err55 < 1e-6 and err512 < 1e-5
