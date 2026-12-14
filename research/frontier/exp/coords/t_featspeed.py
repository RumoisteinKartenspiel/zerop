"""Single-thread speed of the reference featurizer (features.featurize) and pooling (pool.domain_vector)."""
import evallib as E
import time
import numpy as np
from zerop.features import featurize
from zerop.pool import domain_vector
s = E.S(); rng = np.random.default_rng(0); idx = rng.choice(len(s.names), 600, replace=False)
tf = tp = 0.0; n = 0
for i in idx:
    ca = s.ca[i]; L = len(ca); bb = np.zeros((L, 3, 3), np.float32); bb[:, 1] = ca; sg = s.seg[s.off[i]:s.off[i + 1]]
    t = time.perf_counter(); f = featurize(bb, sg); t1 = time.perf_counter(); v = domain_vector(f, sg); t2 = time.perf_counter()
    tf += t1 - t; tp += t2 - t1; n += L
print("residues %d  featurize %.0f res/s  pool %.0f res/s  both %.0f res/s (1 thread, machine load %s)" % (
    n, n / tf, n / tp, n / (tf + tp), open("/proc/loadavg").read().split()[0]))
