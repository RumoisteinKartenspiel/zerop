import numpy as np, common as C
exec(open("stage1_recall.py").read().split("Sq = S[q]")[0])
Sq = S[q]; srt = np.sort(S, 1)
for k in (500, 1000, 2000):
    r = srt[:, -k:].mean(1); rr = recall(Sq - 0.5 * r[None, :]); print(f"k={k} beta=0.5  A {rr['A']} | B {rr['B']}", flush=True)
r = srt[:, -200:].mean(1); np.save("tier0_rt_k200.npy", r.astype(np.float32))
top = np.argsort(-(Sq - 0.5 * r[None, :]), 1)[:, :1000]
with open("runs/cands_csls_k200_b05.tsv", "w") as f:
    for i, qi in enumerate(q):
        f.write("".join(f"{C.names[qi]}\t{C.names[tj]}\n" for tj in top[i]))
