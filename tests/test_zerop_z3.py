"""C++ 3Di vector tool (cpp/zerop_z3.cpp) against the Python reference (research/master/phase1/vecs.py Z3Model).
Runs only where the frozen binary, the DEV model and the SCOPe40 Foldseek DB are present (gpu-m1 RAM disk)."""
import os, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

W = "/home/noahh/frontier_testbed/zerop_master"
BIN = os.environ.get("ZEROP_Z3", W + "/bin_fe/zerop_z3_v1"); SS = "/dev/shm/zerop_master/fs_scope/db_ss"
need = [BIN, W + "/phase1/z3model_dev.bin", W + "/phase1/z3model_dev.npz", SS]


@pytest.mark.skipif(not all(os.path.exists(p) for p in need), reason="binary, model or SCOPe DB not available")
def test_z3_cpp_matches_python(tmp_path):
    out = tmp_path / "z.f16"
    subprocess.run([BIN, W + "/phase1/z3model_dev.bin", SS, str(out)], check=True, capture_output=True,
                   env=dict(os.environ, OMP_NUM_THREADS="4"))
    sys.path.insert(0, str(Path(__file__).parents[1] / "research" / "master" / "phase1"))
    import vecs as V
    d = V.read_fsdb(SS); order = [int(l.split()[0]) for l in open(SS + ".index")]
    seqs = [d[k] for k in order[:500]]   # zerop_z3 writes in index-file order
    zp = V.Z3Model.load(W + "/phase1/z3model_dev.npz").transform(seqs)
    zc = np.fromfile(out, np.float16).reshape(-1, zp.shape[1])[:500].astype(np.float32)
    cos = (zp * zc).sum(1) / np.linalg.norm(zp, axis=1) / np.linalg.norm(zc, axis=1)
    assert cos.min() > 0.999
