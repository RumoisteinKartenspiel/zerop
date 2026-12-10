"""zerop_compact: lossless compact store, exact features, and identical search scores."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zerop import kernels
from zerop.io import write_coords_bin
from zerop.search import createdb, featurize_files, search

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
EXPORT = ROOT / "scripts" / "export_compact_tables.py"
DB_FILES = (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca")


def _kernel(name):
    try:
        return kernels.find_kernel(name)
    except kernels.KernelNotFound:
        return None


pytestmark = pytest.mark.skipif(not (_kernel("zerop_compact") and _kernel("sw_fast_0p_mmap")),
                                reason="zerop_compact / sw_fast_0p_mmap not built")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    td = tmp_path_factory.mktemp("compact")
    subprocess.run([sys.executable, str(EXPORT), str(td), "--lmax", "2048"], check=True, capture_output=True)
    env = dict(os.environ, ZC_NULL_TABLE=str(td / "null_moments.f64"))
    zc = str(_kernel("zerop_compact"))

    def run(*args):
        return subprocess.run([zc, *map(str, args)], check=True, capture_output=True, text=True, env=env)

    ents = featurize_files(PDBS, workers=1)
    stock = createdb(ents, td / "stock")
    write_coords_bin(td / "gallery.coords.bin", ents)
    run("build", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "store", "--group", "2")
    qents = [copy.copy(e) for e in ents]
    for e in qents:
        e.name = "q_" + e.name
    qdb = createdb(qents, td / "qdb")
    np.stack([e.vec for e in qents]).astype(np.float32).tofile(td / "q.tier0.f32")
    return dict(td=td, run=run, ents=ents, stock=stock, qdb=qdb)


def test_store_is_lossless(setup):
    td, ents = setup["td"], setup["ents"]
    setup["run"]("dump", td / "store", td / "dump.txt")
    lines = (td / "dump.txt").read_text().splitlines()
    k = 0
    for e in ents:
        name, L = lines[k][1:].split()
        assert name == e.name and int(L) == len(e.seq)
        assert lines[k + 1] == e.seq
        xyz = np.array([list(map(int, s.split())) for s in lines[k + 2:k + 2 + len(e.seq)]], np.int64)
        assert np.array_equal(xyz, np.round(e.ca.astype(np.float64) * 1000).astype(np.int64))
        k += 2 + len(e.seq)


def test_features_bit_exact(setup):
    td, ents = setup["td"], setup["ents"]
    setup["run"]("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "cpp")
    ref = np.concatenate([e.feat for e in ents]).astype(np.float32)
    got = np.fromfile(td / "cpp.feat.bin", np.float32).reshape(ref.shape)
    assert np.array_equal(ref, got)
    vref = np.stack([e.vec for e in ents]).astype(np.float32)
    vgot = np.fromfile(td / "cpp.tier0.bin", np.float32).reshape(vref.shape)
    assert np.abs(vref - vgot).max() < 1e-5   # BLAS summation order only


def test_expanded_db_matches_createdb_and_scores_identical(setup):
    td, run = setup["td"], setup["run"]
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids.txt", "--n", "3", "--exact")
    run("expand", td / "store", td / "tier0_proj.f32", td / "ids.txt", td / "mini")
    ids = sorted({int(x) for x in (td / "ids.txt").read_text().split()})
    if ids == list(range(len(setup["ents"]))):
        for ext in DB_FILES:
            assert Path(f"{td / 'mini'}{ext}").read_bytes() == Path(f"{setup['stock']}{ext}").read_bytes(), ext
    ref = {(h.query, h.target): h.score for h in search(setup["qdb"], setup["stock"], topk=3)}
    got = {(h.query, h.target): h.score for h in search(setup["qdb"], td / "mini", topk=3)}
    assert ref == got


def test_gpu_matches_cpu(setup):
    """--gpu: same descriptors (up to CUDA exp last-bit rounding), same vectors to BLAS order, same shortlist."""
    td, run = setup["td"], setup["run"]
    try:
        run("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "gpu", "--gpu")
    except subprocess.CalledProcessError as e:
        pytest.skip("no CUDA build or device: " + (e.stderr or "").strip()[-120:])
    run("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "cpu")
    a = np.fromfile(td / "cpu.feat.bin", np.float32); b = np.fromfile(td / "gpu.feat.bin", np.float32)
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-9
    va = np.fromfile(td / "cpu.tier0.bin", np.float32); vb = np.fromfile(td / "gpu.tier0.bin", np.float32)
    assert np.abs(va - vb).max() < 1e-5
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids_gpu.txt", "--n", "3", "--exact", "--gpu")
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids_cpu.txt", "--n", "3", "--exact")
    sets = lambda p: [set(l.split()) for l in p.read_text().splitlines()]
    assert sets(td / "ids_gpu.txt") == sets(td / "ids_cpu.txt")


def test_binary_shortlist_matches_text(setup):
    """OUT_IDS ending in .bin holds the same shortlists (uint32 count + ids per query) and expands the same."""
    td, run = setup["td"], setup["run"]
    run("stage1", td / "store", td / "q.tier0.f32", td / "s.txt", "--n", "3", "--exact")
    run("stage1", td / "store", td / "q.tier0.f32", td / "s.bin", "--n", "3", "--exact")
    b = np.fromfile(td / "s.bin", np.uint32); pos = 0; got = []
    while pos < len(b):
        got.append([int(x) for x in b[pos + 1:pos + 1 + b[pos]]]); pos += int(b[pos]) + 1
    assert got == [[int(x) for x in l.split()] for l in (td / "s.txt").read_text().splitlines()]
    run("expand", td / "store", td / "tier0_proj.f32", td / "s.txt", td / "mt")
    run("expand", td / "store", td / "tier0_proj.f32", td / "s.bin", td / "mb")
    for ext in DB_FILES:
        assert Path(f"{td / 'mt'}{ext}").read_bytes() == Path(f"{td / 'mb'}{ext}").read_bytes(), ext
