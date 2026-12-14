"""Coordinates-only store: same search with --aa-weight 0 (no amino acids used), exact and decoded coords.
usage: s4_aa0.py TAG_OF_DECODED [...]"""
import evallib as E
import sys, json
import numpy as np
s = E.S()
for tag in sys.argv[1:]:
    z = np.load(E.EXP / "decoded" / f"{tag}.npz", allow_pickle=True)
    info = json.loads(str(z["info"]))
    E.run_point(f"{tag}_aa0", list(z["D"]), rate_bpr=info["bpr"], extra=["--aa-weight", "0"])
E.run_point("orig_aa0", s.ca, rate_bpr=96.0, extra=["--aa-weight", "0"])
