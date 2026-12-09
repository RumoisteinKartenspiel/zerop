"""Bit-exact lossless 0PCAD16 delta-int16 coordinate compression tests."""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zerop import kernels
from zerop.io import Entry
from zerop.search import createdb, featurize_files, search
from webapp.engine import MmapGallery

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
SCRIPT = ROOT / "scripts" / "compress_ca_d16.py"


def _sidecar(prefix: Path, ext: str) -> Path:
    return Path(f"{prefix}{ext}")


def _have_mmap_kernel() -> bool:
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


needs_kernels = pytest.mark.skipif(not _have_mmap_kernel(), reason="sw_fast_0p_mmap not built")


@pytest.fixture(scope="module")
def ca_d16_dbs(tmp_path_factory):
    if not _have_mmap_kernel():
        pytest.skip("sw_fast_0p_mmap not built")
    td = tmp_path_factory.mktemp("ca_d16")
    ents = featurize_files(PDBS, workers=1)
    raw = createdb(ents, td / "raw")
    comp = createdb(ents, td / "comp")
    qents = [copy.copy(e) for e in ents]
    for e in qents:
        e.name = "q_" + e.name
    qdb = createdb(qents, td / "qdb")

    r_cpp = kernels.run("sw_fast_0p_mmap", ["compressca", comp, "--verify"])
    py_out = td / "python_output.ca_d16"
    r_py = subprocess.run(
        [sys.executable, str(SCRIPT), str(comp), str(py_out), "--verify"],
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(td=td, raw=raw, comp=comp, qdb=qdb, r_cpp=r_cpp, r_py=r_py, py_out=py_out)


@needs_kernels
def test_compressca_verify_python_bit_identical_and_mmap_gallery(ca_d16_dbs):
    comp = ca_d16_dbs["comp"]
    cpp_out = _sidecar(comp, ".ca_d16")
    assert "COMPRESSCA_OK" in ca_d16_dbs["r_cpp"].stderr
    assert "bit_mismatches=0" in ca_d16_dbs["r_cpp"].stderr
    assert "COMPRESSCA_OK" in ca_d16_dbs["r_py"].stdout
    assert "bit_mismatches=0" in ca_d16_dbs["r_py"].stdout
    assert ca_d16_dbs["py_out"].read_bytes() == cpp_out.read_bytes()

    spec_raw = dict(id="raw", label="raw", kind="generic", prefix=str(ca_d16_dbs["raw"]))
    spec_comp = dict(id="comp", label="comp", kind="generic", prefix=str(comp))
    raw_gallery = MmapGallery(spec_raw)
    comp_gallery = MmapGallery(spec_comp)
    assert raw_gallery.records.keys() == comp_gallery.records.keys()
    for sid in raw_gallery.records:
        seq_raw, ca_raw = raw_gallery.get_seq_ca(sid)
        seq_comp, ca_comp = comp_gallery.get_seq_ca(sid)
        assert seq_comp == seq_raw
        np.testing.assert_array_equal(ca_comp.view(np.uint32), ca_raw.view(np.uint32))
        coord_diff = float(np.max(np.abs(ca_comp - ca_raw))) if ca_raw.size else 0.0
        assert coord_diff == 0.0


@needs_kernels
def test_search_rescore3d_parity_with_raw_ca_deleted(ca_d16_dbs):
    raw = ca_d16_dbs["raw"]
    comp = ca_d16_dbs["comp"]
    qdb = ca_d16_dbs["qdb"]
    td = ca_d16_dbs["td"]
    _sidecar(comp, ".ca").unlink()
    assert not _sidecar(comp, ".ca").exists()
    assert _sidecar(comp, ".ca_d16").exists()

    base = search(qdb, raw, td / "hits_raw.tsv", topk=5, threads=2, rescore3d=True)
    enc = search(qdb, comp, td / "hits_ca_d16.tsv", topk=5, threads=2, rescore3d=True)
    assert base and enc
    base_by_pair = {(h.query, h.target): h for h in base}
    enc_by_pair = {(h.query, h.target): h for h in enc}
    assert enc_by_pair.keys() == base_by_pair.keys()
    score_diff = 0.0
    lddt_diff = 0.0
    tm_diff = 0.0
    for key, h0 in base_by_pair.items():
        h1 = enc_by_pair[key]
        score_diff = max(score_diff, abs(h1.score - h0.score))
        lddt_diff = max(lddt_diff, abs(float(h1.lddt) - float(h0.lddt)))
        tm_diff = max(tm_diff, abs(float(h1.tm) - float(h0.tm)))
    assert score_diff == 0.0
    assert lddt_diff == 0.0
    assert tm_diff == 0.0


@needs_kernels
def test_compressca_jump_and_nan_anchor_bit_exact(tmp_path):
    ca = np.array(
        [
            [np.nan, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [41.0, 1.0, 1.0],
            [41.001, 1.001, 1.001],
            [-0.0, 2.0, 2.0],
            [1.234567, 2.001, 2.003],
        ],
        dtype=np.float32,
    )
    feat = np.zeros((len(ca), 55), dtype=np.float32)
    feat[:, 0] = 1.0
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    ent = Entry("edge", ca, "AAAAAA", feat, np.ones(len(ca), dtype=np.int32), vec)
    db = createdb([ent], tmp_path / "edge")

    r_cpp = kernels.run(
        "sw_fast_0p_mmap",
        ["compressca", db, _sidecar(db, ".ca_d16"), "--scale", "1000", "--verify"],
    )
    assert "bit_mismatches=0" in r_cpp.stderr
    n_jumps = int(next(x.split("=", 1)[1] for x in r_cpp.stderr.split() if x.startswith("n_jumps=")))
    assert n_jumps > 0
    py_out = tmp_path / "edge_py.ca_d16"
    r_py = subprocess.run(
        [sys.executable, str(SCRIPT), str(db), str(py_out), "--scale", "1000", "--verify"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "bit_mismatches=0" in r_py.stdout
    assert py_out.read_bytes() == _sidecar(db, ".ca_d16").read_bytes()

    gallery = MmapGallery(dict(id="edge", label="edge", kind="generic", prefix=str(db)))
    seq, ca_dec = gallery.get_seq_ca("edge")
    assert seq == "AAAAAA"
    np.testing.assert_array_equal(ca_dec.view(np.uint32), ca.view(np.uint32))


@needs_kernels
def test_createdb_removes_stale_ca_d16(tmp_path):
    ents = featurize_files(PDBS[:1], workers=1)
    prefix = tmp_path / "rebuilt"
    stale = _sidecar(prefix, ".ca_d16")
    stale.write_bytes(b"stale")
    createdb(ents, prefix)
    assert not stale.exists()
    assert _sidecar(prefix, ".ca").exists()
