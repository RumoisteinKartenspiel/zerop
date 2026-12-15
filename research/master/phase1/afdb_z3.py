"""3Di vectors (int8, 256-D, DEV-fitted Z3Model) for every entry of the AFDB sample, in Foldseek index (key) order.
usage: afdb_z3.py FSDB_PREFIX Z3MODEL OUT_I8   (parallel over chunks, atomic output)"""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vecs as V
db, model, out = sys.argv[1:4]
idx = np.loadtxt(db + "_ss.index", dtype=np.int64, ndmin=2)
idx = idx[np.argsort(idx[:, 0])]
N = len(idx); CH = 50000
M = V.Z3Model.load(model)

def work(c):
    a, b = c * CH, min(N, (c + 1) * CH)
    data = np.memmap(db + "_ss", np.uint8, "r")
    seqs = [bytes(data[o:o + l - 2]).decode() for o, l in idx[a:b, 1:3]]
    return c, M.transform(seqs, int8=True)

if __name__ == "__main__":
    res = np.lib.format.open_memmap(out + ".tmp.npy", "w+", np.int8, (N, 256))
    with Pool(int(os.environ.get("NPROC", "24"))) as p:
        for c, q in p.imap_unordered(work, range((N + CH - 1) // CH)):
            res[c * CH:c * CH + len(q)] = q
            print("chunk", c, flush=True)
    res.flush(); del res; os.replace(out + ".tmp.npy", out)
    np.save(out.replace(".npy", "") + ".keys.npy", idx[:, 0])
    print("done", N)
