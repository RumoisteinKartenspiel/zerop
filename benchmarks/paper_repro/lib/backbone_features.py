"""Concrete sequence-blind 20D interpretation of proposal; no native side chains.
Input backbone shape(L,3,3): N,CA,C. Rows retained across discontinuities;
parse returns segment IDs. No labels/AA are read by geometric featurization.
Counts exclude same-segment sequence offsets<=2; this is a documented choice.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import numpy as np
from scipy.special import expit
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
AA='ARNDCQEGHILKMFPSTWYV'
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def parse_backbone(path):
 p=PDBParser(QUIET=True).get_structure('x',path);bb=[];aa=[];segments=[];seg=0
 for chain in p[0]:
  seg+=1;last=None
  for r in chain:
   if r.id[0]!=' ' or not all(a in r for a in ['N','CA','C']):continue
   x=np.stack([r[a].coord for a in ['N','CA','C']]).astype(np.float64)
   if last is not None and not 2.5<np.linalg.norm(x[1]-last)<4.5:seg+=1
   last=x[1];a=seq1(r.resname);bb.append(x);aa.append(AA.index(a) if a in AA else -1);segments.append(seg)
 if not bb:return None
 return np.asarray(bb),np.asarray(aa,dtype=np.int64),np.asarray(segments)
def virtual_centers(backbone):
 n,ca,c=backbone[:,0],backbone[:,1],backbone[:,2];v1=unit(c-ca);v2=unit(n-ca)
 b1=v2+v1/3;u1=unit(b1);u2=unit(np.cross(v1,b1));v4=-v1/3+(-u1/2-u2*np.sqrt(3)/2)*np.sqrt(8)/3
 v=v4*1.5336;axis=unit(np.cross(v,n-ca));rot=-np.cross(axis,v)+axis*(axis*v).sum(-1,keepdims=True)
 return ca+2*rot

def features20(backbone,segments,excl=1):
 L=len(backbone);ca=backbone[:,1];n=backbone[:,0];c=backbone[:,2];feat=np.zeros((L,20));valid=np.ones(L,dtype=bool)
 if L<3:return feat.astype(np.float32),np.zeros(L,dtype=bool)
 e1=unit(c-ca);e2raw=n-ca-e1*((n-ca)*e1).sum(-1,keepdims=True);e2=unit(e2raw);e3=np.cross(e1,e2);frame=np.stack([e1,e2,e3],axis=-2)
 valid &= (np.linalg.norm(e2raw,axis=-1)>1e-4)
 idx=np.arange(L);same=segments[:,None]==segments[None,:];near=same&(np.abs(idx[:,None]-idx[None,:])<=2)
 delta=ca[None,:,:]-ca[:,None,:];d=np.linalg.norm(delta,axis=-1);allowed=~near
 for k,r in enumerate([6.,8.,10.,12.]):feat[:,k]=(expit((r-d)/.5)*allowed).sum(1)
 w=expit((10-d)/.5)*allowed;crowd=(w[:,:,None]*unit(delta)).sum(1)/np.maximum(w.sum(1,keepdims=True),1e-10)
 feat[:,4:7]=np.einsum('nij,nj->ni',frame,crowd)
 inside=np.zeros(L,dtype=bool);inside[1:-1]=(segments[:-2]==segments[1:-1])&(segments[1:-1]==segments[2:])
 feat[1:-1,7:10]=np.einsum('nij,nj->ni',frame[1:-1],ca[2:]-2*ca[1:-1]+ca[:-2])
 valid &= inside
 vc=virtual_centers(backbone);vd=np.linalg.norm(vc[None]-vc[:,None],axis=-1)
 # Exclude self and chain neighbors (|i-j|<=excl on same segment; excl=1 = covalent neighbors only) when selecting spatial partners,
 # falling back to i!=j only if a very short segment has no non-adjacent valid partner.
 adj=same&(np.abs(idx[:,None]-idx[None,:])<=excl)
 good=np.broadcast_to(inside[None],(L,L)).copy()&(~adj)
 no_good=~good.any(1)
 if no_good.any():
  fallback=np.broadcast_to(inside[None],(L,L)).copy();np.fill_diagonal(fallback,False)
  good[no_good]=fallback[no_good]
 vd[~good]=np.inf
 K=min(4,max(L-1,1));j=np.argsort(vd,axis=1)[:,:K];jd=np.take_along_axis(vd,j,1)
 safej=np.clip(j,1,L-2);prev=np.maximum(idx-1,0);nxt=np.minimum(idx+1,L-1)
 u1=unit(ca-ca[prev]);u2=unit(ca[nxt]-ca);u3=u1[safej];u4=u2[safej];u5=unit(ca[safej]-ca[:,None]);sep=safej-idx[:,None]
 dot=lambda a,b:(a*b).sum(-1)
 partner=np.stack([np.broadcast_to(dot(u1,u2)[:,None],j.shape),dot(u3,u4),dot(u1[:,None],u5),dot(u3,u5),dot(u1[:,None],u4),dot(u2[:,None],u3),dot(u1[:,None],u3),np.linalg.norm(ca[safej]-ca[:,None],axis=-1),np.sign(sep)*np.minimum(abs(sep),4),np.sign(sep)*np.log1p(abs(sep))],axis=-1)
 wt=np.exp(-jd**2/(2*4**2));wt/=np.maximum(wt.sum(1,keepdims=True),1e-30);feat[:,10:]=(wt[:,:,None]*partner).sum(1)
 valid &= np.isfinite(jd).any(1)
 feat[~valid]=0
 return feat.astype(np.float32),valid
