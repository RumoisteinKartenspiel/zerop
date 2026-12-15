"""Phase 4c offline: final score log(s) + 0.5 cos(z3) (b = 0.5 chosen on DEV, cosmix.py; reproduced by engine v5 within
0.001) applied to a SCOPe40 hit TSV whose Stage 1 used other vectors (e.g. WCCN, where the engine's --final-z3 would see
transformed vectors). usage: fz_offline.py IN.tsv OUT.tsv"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/noahh/frontier_testbed/zerop_master/phase1'); sys.path.insert(0, '/home/noahh/frontier_testbed/zerop_master/bin')
import vecs as V, zfast
F = zfast.FastEval('dev')
df = pd.read_csv(sys.argv[1], sep='\t', header=None)
qi = df[0].map(F.idx).values; ti = df[1].map(F.idx).values; s = df[2].values.astype(np.float64)
z3 = V.Z3Model.load('/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz').transform(V.scope_3di(F.names))
cz = np.empty(len(qi), np.float32)
for i in range(0, len(qi), 1000000): cz[i:i + 1000000] = np.einsum('ij,ij->i', z3[qi[i:i + 1000000]], z3[ti[i:i + 1000000]])
df[2] = np.where(s > 0, np.log(np.maximum(s, 1e-3)) + 0.5 * cz, s)
df.to_csv(sys.argv[2] + '.tmp', sep='\t', header=False, index=False, float_format='%.6f'); os.replace(sys.argv[2] + '.tmp', sys.argv[2])
