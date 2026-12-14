import numpy as np, sys, common as C
sys.path.insert(0, C.BASE + "/harness"); import frontier as F
S = F.load(); assert S.names == C.names; np.save("lengths.npy", S.L)
