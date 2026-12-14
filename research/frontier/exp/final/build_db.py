"""build_db.py sph0.3|sph0.45 [sub|all]   (all -> db/<db>_all with QQ_ copies of all 11,211 queries)
Decoded lossy CA (exp/coords/decoded) -> 55-D descriptors + 512-D Stage-1 vectors (reference featurizer, 4 procs)
-> cache/<db>_F.npy, cache/<db>_T0.npy. Then one engine DB (db/<db>/db) holding
  * the 11,211 lossy entries under their own names (feat/tier0/CA from decoded coords, original aa), and
  * the 2,000 subset queries under the name 'QQ_<name>' with their ORIGINAL structure (set.feat / set.tier0 / set.ca).
With --cands-tsv the engine takes queries by name from the target DB, so the QQ_ entries give original-structure
queries against lossy targets. The QQ_ entries never appear as targets in any candidate file."""
import os, sys, struct, subprocess, time
os.environ["TMPDIR"] = "$TESTBED/tmp/final"
os.environ["COORDS_WORKERS"] = "4"
from pathlib import Path
HERE = Path(__file__).resolve().parent; BASE = HERE.parent.parent
sys.path.insert(0, str(BASE / "exp" / "coords")); sys.path.insert(0, str(BASE / "harness"))
import evallib as E
import frontier as H
import numpy as np

which = sys.argv[1]; q = which[3:]
s = E.S(); N = len(s.names)
fF, fT = HERE / "cache" / f"{which}_F.npy", HERE / "cache" / f"{which}_T0.npy"
zp = BASE / f"exp/coords/decoded/c_sph_{q}_0.2_b8_e3.npz"
if not zp.exists():   # exp/coords deleted it later; recovered bit-exactly from exp/combo/db/<db>/db.ca (float32 SoA per entry)
    zp = HERE / "cache" / f"c_sph_{q}_recovered.npz"
z = np.load(zp, allow_pickle=True)
D = [np.asarray(c, np.float32) for c in z["D"]]
print("rmsd/maxdev", E.rmsd_stats(D), flush=True)
if not fF.exists():
    F, T0, dt = E.featurize_all(D, workers=4); print("featurize wall s", dt, flush=True)
    np.save(fF, F); np.save(fT, T0)
F = np.load(fF, mmap_mode="r"); T0 = np.load(fT)

idx = {n: i for i, n in enumerate(s.names)}
QSET = sys.argv[2] if len(sys.argv) > 2 else "sub"; qn = H.query_names(QSET); qi = [idx[n] for n in qn]
out = HERE / "db" / (which + ("" if QSET == "sub" else "_" + QSET)); out.mkdir(parents=True, exist_ok=True); raw = str(out / "raw")
names = list(s.names) + ["QQ_" + n for n in qn]
cas = D + [s.ca[i] for i in qi]
seqs = list(s.seq) + [s.seq[i] for i in qi]
Ls = list(s.L) + [s.L[i] for i in qi]
with open(raw + ".coords.bin", "wb") as f:
    f.write(struct.pack("<i", len(names)))
    for nm, ca, sq, L in zip(names, cas, seqs, Ls):
        b = nm.encode(); L = int(L); assert len(ca) == L
        f.write(struct.pack("<i", len(b))); f.write(b); f.write(struct.pack("<i", L))
        f.write(np.ascontiguousarray(np.asarray(ca, np.float32).T).tobytes()); f.write(sq.encode()); f.write(b"A" * L)
with open(raw + ".feat.bin", "wb") as f:
    np.ascontiguousarray(F, np.float32).tofile(f)
    for i in qi:
        np.ascontiguousarray(s.feat[s.off[i]:s.off[i + 1]], np.float32).tofile(f)
np.ascontiguousarray(np.vstack([T0, np.asarray(s.tier0)[qi]]), np.float32).tofile(raw + ".tier0.bin")
subprocess.run([str(H.BIN / "sw_fast_0p_mmap"), "createdb", raw + ".coords.bin", raw + ".feat.bin", raw + ".tier0.bin",
                str(out / "db"), "--dim", "55", "--tier0-dim", "512"], check=True, capture_output=True)
for e in (".coords.bin", ".feat.bin", ".tier0.bin"):
    os.unlink(raw + e)
print("db done", out / "db", len(names), flush=True)
