"""Tests for scripts/zerop_fe.py (phase 7 command line).
Unit tests need only numpy. The end-to-end test needs the binaries, a GPU and a Foldseek DB; it runs only when
ZEROP_FE_IT=<foldseek db prefix> is set (e.g. the SCOPe40 DB) and uses the first 300 entries."""
import importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("zerop_fe", Path(__file__).parents[1] / "scripts" / "zerop_fe.py")
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)


def test_rt_term_matches_bruteforce():
    rng = np.random.default_rng(0)
    t0 = rng.normal(size=(301, 16)).astype(np.float32); z = rng.normal(size=(301, 8)).astype(np.float32)
    X = np.hstack([t0, z]); S = X @ X.T; np.fill_diagonal(S, -np.inf)
    ref = np.sort(S, 1)[:, -7:].mean(1)
    assert np.allclose(fe.rt_term(t0, z, 7, block=64), ref, atol=1e-5)


def test_rt_term_small_db_clamps_k():
    t0 = np.eye(3, dtype=np.float32); z = np.zeros((3, 2), np.float32)
    assert np.allclose(fe.rt_term(t0, z, 50), 0.0)


def test_modes_are_ordered():
    assert fe.MODES["fast"] < fe.MODES["default"] < fe.MODES["sensitive"]


@pytest.mark.parametrize("mode", list(fe.MODES))
def test_search_command(tmp_path, monkeypatch, mode):
    out = tmp_path / "db"; out.mkdir(); json.dump({"n": 3}, open(out / "build.json", "w"))
    calls = []
    monkeypatch.setattr(fe, "make_db", lambda *a: 3)
    monkeypatch.setattr(fe, "sh", lambda cmd, th: calls.append(cmd) or "")
    a = type("A", (), dict(outdir=str(out), query_fsdb="q", hits=str(tmp_path / "h.tsv"), mode=mode, threads=4,
                           timing_json="", calibrate=False, final_z3=0.0))
    fe.search(a)
    cmd = calls[-1]; K = fe.MODES[mode]
    assert cmd[cmd.index("--topk") + 1] == str(K)
    assert cmd[cmd.index("--gate-thresh") + 1] == "35" and "--rescore3d" in cmd and "--tm-fast1" in cmd
    assert cmd[cmd.index("--s1-bias-w") + 1] == "0.5"
    assert cmd[cmd.index("--s1-extra") + 1].endswith("z3t.f16")


@pytest.mark.skipif(not os.environ.get("ZEROP_FE_IT"), reason="set ZEROP_FE_IT=<foldseek db> for the end-to-end test")
def test_end_to_end(tmp_path):
    src = os.environ["ZEROP_FE_IT"]; sub = str(tmp_path / "sub")
    ids = tmp_path / "ids.txt"; ids.write_text("".join(l.split("\t")[0] + "\n" for l in open(src + ".index").readlines()[:300]))
    FS = os.environ.get("FOLDSEEK", "/home/noahh/programs/foldseek/bin/foldseek")
    for ext in ("", "_ss", "_ca", "_h"):
        subprocess.run([FS, "createsubdb", str(ids), src + ext, sub + ext, "--subdb-mode", "1"], check=True, capture_output=True)
    py = sys.executable; s = str(Path(__file__).parents[1] / "scripts" / "zerop_fe.py")
    subprocess.run([py, s, "build", sub, str(tmp_path / "db"), "--threads", "4"], check=True)
    assert json.load(open(tmp_path / "db" / "build.json"))["n"] == 300
    subprocess.run([py, s, "search", sub, str(tmp_path / "db"), str(tmp_path / "h.tsv"), "--mode", "fast"], check=True)
    best = {}
    for l in open(tmp_path / "h.tsv"):
        q, t, sc = l.split("\t")[:3]
        if float(sc) > best.get(q, ("", -1e9))[1]: best[q] = (t, float(sc))
    # self hits are excluded by design (as in the benchmark); the best hit should be a structural relative: same SCOPe
    # fold for most queries when the SCOPe lookup is available
    assert len(best) >= 295 and all(best[q][0] != q for q in best)
    lk = "/home/noahh/frontier_testbed/data/prep/lookup.tsv"
    if os.path.exists(lk):
        lab = dict(l.split() for l in open(lk))
        fold = lambda n: tuple(lab[n].split(".")[:2])
        sub_ids = [q for q in best if q in lab]; nf = {}
        for q in sub_ids: nf[fold(q)] = nf.get(fold(q), 0) + 1
        has = [q for q in sub_ids if nf[fold(q)] > 1 and best[q][0] in lab]   # queries with a same-fold partner in the subset
        same = [fold(q) == fold(best[q][0]) for q in has]
        assert len(same) >= 100 and sum(same) >= 0.8 * len(same)


def test_calibrate_columns(tmp_path):
    m = tmp_path / "m.npz"; np.savez(m, x=np.array([0.0, 50.0, 100.0]), y=np.array([0.0, 0.5, 1.0]))
    h = tmp_path / "h.tsv"
    h.write_text("q\ta\t1000\t0.9\t0.9\nq\tb\t100\t0.5\t0.5\nq\tc\t-0.5\t0\t0\n")
    fe.calibrate(str(h), {"q": 100}, {"a": 100, "b": 400, "c": 50}, model=str(m))
    r = [l.split("\t") for l in h.read_text().splitlines()]
    assert all(len(x) == 7 for x in r)
    assert float(r[0][5]) == 1.0 and float(r[0][6]) == 0.0          # z = 100 -> P = 1
    assert abs(float(r[1][5]) - 0.1) < 1e-6                           # z = 10 -> P = 0.1
    assert abs(float(r[1][6]) - 0.45) < 1e-6                          # mean(1 - P) of the two best
    assert float(r[2][5]) == 0.0 and float(r[2][6]) == 1.0            # not rescored


def test_fsdb_lengths():
    db = "/dev/shm/zerop_master/fs_scope/db"
    if not os.path.exists(db + "_h"): pytest.skip("SCOPe Foldseek DB not on the RAM disk")
    L = fe.fsdb_lengths(db)
    assert len(L) == 11211 and L["d12asa_"] == 327


def test_wccn_apply_dot_product(tmp_path):
    rng = np.random.default_rng(2); n = 50
    m = tmp_path / "w.npz"; M = rng.normal(size=(768, 768)).astype(np.float32); mu = rng.normal(size=768).astype(np.float32) * 0.01
    np.savez(m, mu=mu, M=M)
    t0 = rng.normal(size=(n, 512)).astype(np.float16); z = rng.normal(size=(n, 256)).astype(np.float16)
    pre = str(tmp_path / "db"); t0.tofile(pre + ".tier0_fp16"); z.tofile(tmp_path / "z.f16")
    u = fe.wccn_apply(pre, str(tmp_path / "z.f16"), n, 0.5, model=str(m))
    a = np.fromfile(pre + ".tier0_fp16", np.float16).reshape(n, 512).astype(np.float32)
    b = np.fromfile(tmp_path / "z.f16", np.float16).reshape(n, 256).astype(np.float32)
    eng = a @ a.T + b @ b.T                      # what the engine computes
    assert np.abs(eng - u @ u.T).max() < 5e-3 and np.allclose(np.diag(u @ u.T), 1, atol=1e-5)
