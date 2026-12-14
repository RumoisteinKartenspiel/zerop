# Split superfamilies into halves A (tune) / B (test), seed 20261214. Writes split_sf.tsv (sf<TAB>A|B).
import numpy as np
P="$TESTBED/data/prep/"
lab=dict(l.split() for l in open(P+"lookup.tsv"))
sfs=sorted({".".join(v.split(".")[:3]) for v in lab.values()})
rng=np.random.default_rng(20261214); perm=rng.permutation(len(sfs))
half={sfs[i]:("A" if k<len(sfs)//2 else "B") for k,i in enumerate(perm)}
open("split_sf.tsv","w").write("".join(f"{s}\t{half[s]}\n" for s in sfs))
sub=open(P+"queries_sub.txt").read().split(); allq=open(P+"domains.txt").read().split()
for nm,qs in (("sub",sub),("all",allq)):
    a=sum(half[".".join(lab[q].split(".")[:3])]=="A" for q in qs); print(nm,"A",a,"B",len(qs)-a)
