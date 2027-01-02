"""Length correction of the 3Di scan (development folds only). 300 DEV queries, 7.5 M structures, the 100,000 best raw scores per query. Recall of other superfamily members (family members left out: sf; family only: fam) and of fold members."""
import numpy as np, sys
D="/dev/shm/zerop_master/dev/"; lab=dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); name={}; ix=np.loadtxt(D+"pad_ss.index",dtype=np.int64); L=np.zeros(ix[:,0].max()+1,np.int32); L[ix[:,0]]=np.maximum(ix[:,2]-1,1)
for l in open(D+"pad_ss.lookup"):
    k,n,_=l.split("\t")
    if n[:3]!="AF-" and n in lab: name[int(k)]=n
q={int(l.split("\t")[0]):l.split("\t")[1] for l in open(D+"q.lookup")}; al={}
for n,c in ((n,lab[n]) for n in name.values()): al[n]=c
b=open(D+"pf","rb").read(); Q=[]
for l in open(D+"pf.index"):
    k,o,n=map(int,l.split()); a=np.fromstring(b[o:o+n-1].decode(),dtype=np.int64,sep=" ").reshape(-1,3); Q.append((q[k],a[:,0],a[:,1].astype(float)))
qi={int(l.split()[0]):int(l.split()[2])-2 for l in open(D+"q.index")}; ql={q[k]:v for k,v in qi.items()}; lev=lambda c,i: c.rsplit(".",i)[0]; print("queries",len(Q),"min score kept, median",np.median([s.min() for _,_,s in Q]))
T={}
for n,_,_ in Q:
    c=lab[n]; T[n]=({m for m,d in al.items() if d==c and m!=n},{m for m,d in al.items() if lev(d,1)==lev(c,1) and d!=c},{m for m,d in al.items() if lev(d,2)==lev(c,2) and lev(d,1)!=lev(c,1)})
def show(nm,f,cut=(1000,3000,10000)):
    R=[]
    for n,t,s in Q:
        v=f(s,L[t],ql[n]); r=[]; o=np.argpartition(-v,cut[-1])[:cut[-1]]; o=o[np.argsort(-v[o],kind="stable")]; h=[name.get(x) for x in t[o].tolist()]
        for c in cut: H=set(h[:c]); r+=[len(H&x)/len(x) if x else np.nan for x in T[n]]
        R.append(r)
    m=np.nanmean(R,0); print(f"{nm:34s}"+" | ".join("@%d fam %.3f sf %.3f fold %.3f"%(c,*m[3*i:3*i+3]) for i,c in enumerate(cut)),flush=True)
if __name__=="__main__":
    show("raw",lambda s,t,l:s)
    for a in (.1,.2,.3,.4,.5,.7): show(f"score / Lt^{a}",lambda s,t,l:s/t**a)
    for a in (.3,.5): show(f"score / max(Lt,Lq)^{a}",lambda s,t,l:s/np.maximum(t,l)**a)
    for c in (10,20,30,45,60): show(f"score - {c} ln Lt",lambda s,t,l:s-c*np.log(t))
    for lo in (.3,.5): show(f"raw, Lmin/Lmax >= {lo}",lambda s,t,l:np.where(np.minimum(t,l)>=lo*np.maximum(t,l),s,s-1e6))
