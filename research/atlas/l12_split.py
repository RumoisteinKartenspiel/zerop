"""7.5 M development benchmark split by whether the query's fold was used to train the letters. usage: l12_split.py (after l10_scale.py eval)"""
import numpy as np, os
D="/dev/shm/zerop_master/dev/"; lab=dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); Q=[l.strip().replace(".pdb","") for l in open(D+"q.names")]; fold=lambda n: lab[n].rsplit(".",2)[0]
sp={"train":set(),"val":set()}
for l in open(D+"l0/pairs.tsv"): p=l.split("\t",3); sp[p[0]]|={fold(p[1]),fold(p[2])}
print("folds", {k:len(v) for k,v in sp.items()}, "shared", len(sp["train"]&sp["val"])); g=np.array(["train" if fold(q) in sp["train"] else "val" if fold(q) in sp["val"] else "neither" for q in Q]); print("queries",{k:int((g==k).sum()) for k in set(g)})
H=np.load(D+"big/last_eval.npy",allow_pickle=True).item()
for k in ("train","val","neither"):
    print("---- query folds:",k)
    for f,R in H.items(): m=np.nanmean(R[g==k],0) if (g==k).any() else [0]*12; print(f"{os.path.basename(f):24s}"+" | ".join("@%d fam %.3f sf %.3f fold %.3f"%(c,*m[3*i:3*i+3]) for i,c in enumerate((100,1000,3000,10000)) if i!=2))
