"""Single BLOSUM62 source: src/blosum62.inc (order ARNDCQEGHILKMFPSTWYV), also #included by src/coop_bench.cpp."""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import re
from pathlib import Path
import numpy as np

B62_ORDER = "ARNDCQEGHILKMFPSTWYV"

def load_b62_raw(path=Path(__file__).resolve().parent.parent / "src" / "blosum62.inc"):
    rows = re.findall(r"\{([^{}]*)\}", Path(path).read_text())
    M = np.array([[int(x) for x in r.split(",")] for r in rows], dtype=np.float32)
    assert M.shape == (20, 20) and (M == M.T).all(), "BLOSUM62 must be 20x20 and symmetric"
    ix = B62_ORDER.index
    assert M[ix("C"), ix("C")] == 9 and M[ix("W"), ix("W")] == 11 and M[ix("K"), ix("Y")] == -2
    return M
