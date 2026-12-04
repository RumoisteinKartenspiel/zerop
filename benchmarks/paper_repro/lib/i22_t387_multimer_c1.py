#!/usr/bin/env python3
"""T387: gallery-frozen complex C1 -> all chain pairs, coop aa1.4, rigid consistency.

Uses the frozen T365 panel, label transfer and exports, with the three-seed
T387 gallery-frozen Stage1 matrices. T371 remains a pinned historical control.
C1 is calibrated on eligible queries in the original 100-query calibration
split; the original 100-query test split remains untouched for selection.
CRC uses (sum loss + 1)/(n+1), discarding only undefined (no positives) losses.
All chain combinations within each candidate complex pair are scored, then
Hungarian is recomputed per seed. SE3 checks the excess least-squares residual
of a single proper rigid transform over independent per-chain transforms on
the actual coop alignment paths. No minimum-distance geometry proxy is used.
No promise of an empirical gain or exchangeability of this transductive panel.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
# Derived from i22_t371_multimer_c1.py; original protocol and source unchanged.
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO=Path(_P("MPNN_REPO"))
OLD=Path((_P("MPNN_DATA") + '/queue_v2/T365'))
TASK_ROOT=Path((_P("MPNN_DATA") + '/queue_v2/T387'))
OUT=TASK_ROOT/'multimer'
STAGE=TASK_ROOT/'stage_results'
sys.path.insert(0,str(OLD/'scripts'))
import t365_cplx_eval as E
import t365_mm_eval as M
sys.path.insert(0,str(REPO/'scripts'))
from i22_t352_common import sha

PATH_BIN=REPO/'bin/coop_bench_t366'
PATH_SHA='b945a6d95b3df6dbd2308d478f55b4a6110458b336b2c83099402deca07908c9'
SEEDS=(42,43,44)
LEVELS=('fam','sfam','fold')
ALPHA=.1


def emit(tag,x):
    print(tag,json.dumps(E.san(x),sort_keys=True,allow_nan=False),flush=True)


def save(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(E.san(x),indent=2,allow_nan=False)+'\n');tmp.replace(path)


def eligible(pos):
    return any(pos[k] for k in LEVELS)


def c1_calibrate(Z,rel,cal):
    use=[r for r in cal if rel[r][2] and eligible(rel[r][0])]
    assert use,'No eligible calibration queries'
    # Exact observed breakpoints avoid arbitrary lower grid truncation. Including
    # equality follows C1={Z>=lambda}. -inf is the full nonself candidate set.
    grid=np.r_[-np.inf,np.unique(Z[np.isfinite(Z)]),np.inf]
    loss=np.zeros(len(grid))
    for r in use:
        pos=rel[r][0];den=sum(E.W[k] for k in LEVELS if pos[k])
        for k in LEVELS:
            if pos[k]:
                x=np.sort(Z[r,list(pos[k])])
                loss+=E.W[k]/den*np.searchsorted(x,grid,side='left')/len(x)
    crc=(loss+1)/(len(use)+1)
    feasible=np.flatnonzero(crc<=ALPHA)
    # The always-full set is a deterministic zero-loss fallback when n is too
    # small for CRC's generic finite-sample correction to certify alpha.
    j=int(feasible[-1]) if len(feasible) else 0
    lam=float(grid[j]);cand=Z>=lam;np.fill_diagonal(cand,False)
    return cand,dict(lambda_=lam if np.isfinite(lam) else str(lam),
        alpha=ALPHA,n_calibration=len(use),n_calibration_total=len(cal),
        calibration_risk=float(loss[j]/len(use)),crc_upper=float(crc[j]),
        certified_grid=bool(len(feasible)),full_set_fallback=not bool(len(feasible)))


def sufficient(P,Q):
    P=np.asarray(P,np.float64);Q=np.asarray(Q,np.float64)
    assert P.shape==Q.shape and P.ndim==2 and P.shape[1]==3
    return np.r_[len(P),P.sum(0),Q.sum(0),(P*P).sum()+(Q*Q).sum(),(P.T@Q).ravel()]


def rss(st):
    n=st[0]
    if n<1: return 0.
    a,b=st[1:4],st[4:7]
    cov=st[8:].reshape(3,3)-np.outer(a,b)/n
    u,d,vt=np.linalg.svd(cov)
    # Proper Kabsch: a reflection cannot be absorbed by the rigid transform.
    d[-1]*=1 if np.linalg.det(u@vt)>=0 else -1
    return max(0.,float(st[7]-(a@a+b@b)/n-2*d.sum()))


def rigid_consistency(stats):
    if len(stats)<2 or any(s[0]<3 for s in stats):
        return 0.,False
    common=rss(np.sum(stats,axis=0));independent=sum(rss(s) for s in stats)
    return -float(np.sqrt(max(0.,common-independent)/sum(s[0] for s in stats))),True


def selftest():
    # Calibration with one ineligible query, an interior exact threshold, and
    # enough eligible queries for the finite-sample correction.
    z=np.tile(np.array([-np.inf,0.,1.,2.]),(21,1))
    rel=[({'fam':{3},'sfam':set(),'fold':set()},set(),True) for _ in range(20)]
    rel.append((dict(fam=set(),sfam=set(),fold=set()),set(),True))
    # Test indexing must be square because self exclusions are part of C1.
    z=np.zeros((21,21));np.fill_diagonal(z,-np.inf)
    for i in range(20):
        target=(i+1)%20;rel[i][0]['fam']={target};z[i,target]=2.
    cand,cal=c1_calibrate(z,rel,list(range(21)))
    assert cal['n_calibration']==20 and cal['lambda_']==2. and cal['crc_upper']<=ALPHA
    assert not cand.diagonal().any()
    rng=np.random.default_rng(371)
    p=rng.normal(size=(25,3));q=rng.normal(size=(30,3))+[12,3,-2]
    rot,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(rot)<0: rot[:,0]*=-1
    trans=np.array([9.,-3.,2.])
    a=sufficient(p,p@rot+trans);b=sufficient(q,q@rot+trans)
    good,defined=rigid_consistency([a,b]);assert defined and abs(good)<1e-6
    bad,defined=rigid_consistency([a,sufficient(q,q@rot+trans+[6.,0.,0.])])
    assert defined and bad < -1
    # Arbitrary global transformations of either assembly do not change score.
    # Use a shared translation on P and independent common Q rotation below.
    Q1=p@rot+trans;Q2=q@rot+trans+[6.,0.,0.]
    check,_=rigid_consistency([sufficient(p+123,Q1@rot+trans),sufficient(q+123,Q2@rot+trans)])
    np.testing.assert_allclose(check,bad,atol=1e-6)
    # The optimum may differ from the Stage1 assignment; every chain is usable.
    ri,ci=linear_sum_assignment(-np.array([[1.,5.],[6.,1.]]))
    assert list(ci)==[1,0]
    emit('MULTIMER_SELFTEST',dict(eligible_calibration=True,exact_threshold=True,
        common_rigid_transform=True,inconsistent_pose_penalized=True,
        independent_global_se3_invariance=True,full_chain_assignment=True))


def run_binary(binary,coords,v8,pairs,out,threads,want_path=False):
    from i22_t352_common import COOP,COOP_SHA
    expected=COOP_SHA if binary==COOP else PATH_SHA
    assert sha(binary)==expected,(binary,'binary sha mismatch')
    argv=[str(binary),str(coords),str(v8),str(pairs),'coop','0.0','1.4']
    env=dict(os.environ,OMP_NUM_THREADS=str(threads))
    if want_path: env['T366_PATH']='1'
    t=time.monotonic()
    with out.open('w') as f:
        proc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.PIPE,text=True)
    out.with_suffix('.stderr').write_text(proc.stderr)
    assert proc.returncode==0,proc.stderr[-2000:]
    assert sha(binary)==expected
    return dict(binary=str(binary),sha256=expected,argv=argv,
        seconds=time.monotonic()-t,stderr=str(out.with_suffix('.stderr')))


def score_pairs(size,seed,pairs,pairset,records,threads,out):
    cell=f'{size}_s{seed}'
    coords=OLD/'cplx/bins'/f'coords_{cell}.bin';v8=OLD/'cplx/bins'/f'v8_{cell}.bin'
    for p in (coords,v8):assert p.exists(),p
    result=out/f'path_{cell}.tsv';receipt=out/f'path_{cell}_receipt.json'
    # Only reuse a completely emitted scorer output with matching source hashes.
    pins=dict(coords=sha(coords),v8=sha(v8),pairs=sha(pairs),binary=PATH_SHA)
    if not receipt.exists():
        short=out/f'parity_{cell}.pairs';subset=sorted(pairset)[:96]
        short.write_text(''.join(f'{a}\t{b}\n' for a,b in subset))
        ref=out/f'parity_{cell}_frozen.tsv';new=out/f'parity_{cell}_paths.tsv'
        from i22_t352_common import COOP
        timings=[run_binary(COOP,coords,v8,short,ref,threads),
                 run_binary(PATH_BIN,coords,v8,short,new,threads,True)]
        def first3(p):return [line.split()[:3] for line in p.read_text().splitlines()]
        assert first3(ref)==first3(new),'T366 mode coop differs from frozen scorer'
        # Count useful aligned path residues, not GPU occupancy. CPU is the frozen
        # scorer's native execution path; no GPU lease or numerical change.
        aligned=sum(int(line.split('\t')[7]) for line in new.read_text().splitlines())
        emit('MULTIMER_PERFORMANCE',dict(cell=cell,threads=threads,
            hardware=os.uname().machine,precision='frozen C++ floats',chains=len(records),
            pairs=len(subset),aligned_residues=aligned,timings=timings,
            aligned_residues_per_second=aligned/timings[1]['seconds'],
            config_reason='CPU OpenMP frozen scorer, six-thread qd lane; exact score-column parity, aa1.4; paths needed for rigid consistency'))
        timing=run_binary(PATH_BIN,coords,v8,pairs,result,threads,True)
        save(receipt,dict(pins=pins,timing=timing,parity=True))
        emit('FULL_CHAIN_COOP',dict(cell=cell,**timing))
    else:
        assert json.loads(receipt.read_text())['pins']==pins,'Refuse stale scores'
    scores={};stats={}
    for line in result.open():
        f=line.rstrip('\n').split('\t');assert len(f)==12,(len(f),line[:200])
        pair=(f[0],f[1]);assert pair in pairset and pair not in scores
        scores[pair]=float(f[2])
        path=np.array([list(map(int,p.split(':'))) for p in f[-1].split(',') if p],dtype=int).reshape(-1,2)
        assert len(path)==(int(f[7]) if int(f[7])>=2 else 0)
        if len(path):
            P=records[pair[0]]['atoms'][path[:,0],1];Q=records[pair[1]]['atoms'][path[:,1],1]
            stats[pair]=sufficient(P,Q)
        else: stats[pair]=np.zeros(17)
    assert set(scores)==pairset,('Scorer omitted pairs',len(scores),len(pairset))
    return scores,stats


def z_within(S,mask):
    z=np.zeros_like(S,dtype=np.float64)
    for r in range(len(S)):
        ok=mask[r]&np.isfinite(S[r])
        if ok.any():z[r,ok]=(S[r,ok]-S[r,ok].mean())/(S[r,ok].std()+1e-6)
    return z


def assemble(Z,cand,within):
    # Strict C1 precedence, no score range assumption or missing-value holes.
    result=np.zeros_like(Z,dtype=np.float64)
    for r in range(len(Z)):
        inside=np.flatnonzero(cand[r]);outside=np.flatnonzero(~cand[r])
        inside=inside[np.argsort(-within[r,inside],kind='stable')]
        outside=outside[np.argsort(-Z[r,outside],kind='stable')]
        order=np.r_[inside,outside]
        result[r,order]=len(Z)-np.arange(len(Z))
    np.fill_diagonal(result,-np.inf)
    return result


def paired(a,b,idx):
    rng=np.random.default_rng(371)
    out=[]
    for j in range(3):
        delta=(a-b)[idx,j];delta=delta[np.isfinite(delta)]
        if not len(delta):out.append(dict(n=0));continue
        boots=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
        out.append(dict(n=len(delta),delta=float(delta.mean()),ci95=np.quantile(boots,[.025,.975]).tolist()))
    return out


def run(size,threads):
    started=time.monotonic();selftest()
    out=OUT/size;out.mkdir(parents=True,exist_ok=True)
    labels=json.loads((OLD/'cplx/labels.json').read_text())
    sids=sorted(labels['complexes']);n=len(sids)
    chain_data=pickle.loads((OLD/'cplx/chains.pkl').read_bytes())
    complexes={c['sid']:c for c in chain_data['complexes']}
    records=pickle.loads((OLD/'cplx/records.pkl').read_bytes())
    for chain in chain_data['chains']:
        np.testing.assert_allclose(records[chain['sid']]['atoms'][:,1],chain['bb'][:,1],atol=1e-5,rtol=0,err_msg='Assembly coordinates must not be centered per chain')
    emit('ASSEMBLY_COORDINATES_PASS',dict(size=size,chains=len(records),per_chain_centering=False))
    mats=[np.load(STAGE/f'complex_scores_{size}_s{s}.npy').astype(np.float64) for s in SEEDS]
    C=np.stack(mats).mean(0);Z=E.zscores(C,sids);rel=E.pos_sets(labels,sids)
    import t365_cplx_rerank_eval as RE
    original_stage=E.zscores(RE.load_stage(size),sids)
    perm=np.random.default_rng(0).permutation(n)
    cal=sorted(perm[:n//2]);test=sorted(perm[n//2:])
    for name,idx in [('calibration',cal),('test',test)]:
        (out/f'{name}_ids.txt').write_text(''.join(sids[i]+'\n' for i in idx))
    cand,calibration=c1_calibrate(Z,rel,cal)
    np.save(out/'c1.npy',cand);np.save(out/'stage1_z.npy',Z)
    cap=[]
    top20=np.zeros_like(cand)
    for i in range(n):
        row=Z[i].copy();row[i]=-np.inf;top20[i,np.argsort(-row,kind='stable')[:20]]=True
    for name,mask in [('top20',top20),('c1',cand)]:
        recall=np.full((n,3),np.nan);risk=[]
        for i in test:
            pos,_,ok=rel[i]
            if ok and eligible(pos):
                risk.append(sum(E.W[k]*(1-mask[i,list(pos[k])].mean()) for k in LEVELS if pos[k])/sum(E.W[k] for k in LEVELS if pos[k]))
            for j,k in enumerate(LEVELS):
                if pos[k]:recall[i,j]=mask[i,list(pos[k])].mean()
        row=dict(size=size,selection=name,mean_size=float(mask[test].sum(1).mean()),
            empirical_fnr=float(np.mean(risk)),eligible_test=len(risk),
            recall_cap=np.nanmean(recall[test],0).tolist(),**calibration)
        emit('CANDIDATES',row);cap.append(row)
    pairset=set()
    for i,j in zip(*np.where(cand)):
        pairset.update(itertools.product(complexes[sids[i]]['chains'],complexes[sids[j]]['chains']))
    pairs=out/'all_chain_pairs.tsv';pairs.write_text(''.join(f'{a}\t{b}\n' for a,b in sorted(pairset)))
    input_paths=[OLD/'cplx/labels.json',OLD/'cplx/chains.pkl',OLD/'cplx/records.pkl',Path(__file__),
        REPO/'scripts/queue_v2/frozen_shas.toml',TASK_ROOT/'protocol.json']+[STAGE/f'complex_scores_{size}_s{s}.npy' for s in SEEDS]
    save(out/'protocol.json',dict(task='T387',size=size,seeds=SEEDS,calibration=calibration,
        split='original T365 RNG0 half100 calibration / half100 non-calibration queries inspected during development',
        inputs=[dict(path=str(p),sha256=sha(p)) for p in input_paths],
        candidates=int(cand.sum()),chain_pairs=len(pairset),aa_weight=1.4,
        assignment='per-seed Hungarian on ALL chain combinations, normalize min chain count',
        consistency='negative sqrt(excess proper-Kabsch SSE / aligned residues), single transform over independent chain transforms',
        beta_grid=[0,.05,.1,.15,.2,.3],se3_weight_grid=[0,.25,.5,1.],
        tuning='100 calibration queries only; frozen before reporting test metrics',
        limitations='NOT fold-clean; gallery-only fitted CATH whiteners with per-group fold/PDB/sequence exclusion; original panel QE/diffusion, Foldseek-transferred CATH tuple labels; 200 complexes, few family positives; no deduplication; CRC exchangeability not established. No chains filtered by alignability; <3 aligned residues disables only undefined SE3 penalty. No new training.'))
    emit('MULTIMER_PROTOCOL',dict(path=str(out/'protocol.json'),candidates=int(cand.sum()),chain_pairs=len(pairset)))
    coop=np.full((3,n,n),np.nan);se3=np.zeros((3,n,n));defined=np.zeros((3,n,n),bool)
    assignments={}
    for si,seed in enumerate(SEEDS):
        scores,stats=score_pairs(size,seed,pairs,pairset,records,threads,out)
        for i,j in zip(*np.where(cand)):
            qc=complexes[sids[i]]['chains'];tc=complexes[sids[j]]['chains']
            sub=np.array([[scores[a,b] for b in tc] for a in qc])
            assert np.isfinite(sub).all()
            ri,ci=linear_sum_assignment(-sub)
            chosen=[(qc[r],tc[c]) for r,c in zip(ri,ci)]
            coop[si,i,j]=sub[ri,ci].sum()/min(len(qc),len(tc))
            se3[si,i,j],defined[si,i,j]=rigid_consistency([stats[p] for p in chosen])
            assignments[f'{seed}:{i},{j}']=chosen
        emit('ASSIGNMENTS_DONE',dict(size=size,seed=seed,candidates=int(cand.sum()),
            rigid_defined=int(defined[si].sum())))
    save(out/'assignments.json',assignments)
    A=np.full((n,n),np.nan);A[cand]=coop[:,cand].mean(0)
    G=se3.mean(0)
    np.savez(out/'components.npz',coop=coop,se3=se3,rigid_defined=defined)
    za=z_within(A,cand);zg=z_within(G,cand)
    # Missing SE3 (short alignment or single chain) contributes neutral correction.
    zg[~defined.all(0)]=0
    best=(-np.inf,None,None,None)
    for beta in [0,.05,.1,.15,.2,.3]:
        for w in [0,.25,.5,1.]:
            score=assemble(Z,cand,za+beta*np.where(np.isfinite(Z),Z,0)+w*zg)
            met=E.metrics_for(score,sids,rel,cal)
            objective=sum(met['roc5'][k][0] for k in LEVELS if np.isfinite(met['roc5'][k][0]))
            if objective>best[0]+1e-12:best=(objective,beta,w,score)
    _,beta,w,selected=best
    save(out/'selection.json',dict(beta=beta,se3_weight=w,calibration_roc5_sum=best[0],
        rule='first grid maximum on calibration ROC5 sum; test labels unused'))
    emit('RERANK_SELECTION',dict(size=size,beta=beta,se3_weight=w,calibration_roc5_sum=best[0]))
    plain=assemble(Z,cand,za+beta*np.where(np.isfinite(Z),Z,0))
    soft=assemble(Z,cand,za+beta*np.where(np.isfinite(Z),Z,0)+.5*zg)
    # Exact historical reranker reconstruction, retained as negative control.
    old_coop=np.load(OLD/'results'/f'coop_complex_{size}.npy')
    old_se3=np.load(OLD/'results'/f'se3_complex_{size}.npy')
    old_z=E.zscores(np.where(np.isfinite(old_coop),old_coop,-1e9),sids)
    historical=original_stage+np.where(np.isfinite(old_z),old_z,0).astype(np.float32)+.5*z_within(old_se3,np.isfinite(old_se3)).astype(np.float32)
    oldexpected=json.loads((OLD/'results'/f'cplx_rerank_{size}.json').read_text())['variants']['stage1+coop+se3soft']['metrics']['roc5']
    oldgot=E.metrics_for(historical,sids,rel,test)['roc5']
    for k in LEVELS:np.testing.assert_allclose(oldgot[k][0],oldexpected[k][0],atol=2e-7)
    mm=np.load(OLD/'results/mm_avgtm.npy')
    variants=dict(stage1=Z,historical_panel_fit_stage1=original_stage,historical_top20_aa0_proxy=historical,
        c1_full_chain_aa14=plain,c1_full_chain_aa14_se3fixed05=soft,
        c1_full_chain_aa14_se3calibrated=selected,
        foldseek_multimer_avgTM=np.where(np.isfinite(mm),mm,-1e9))
    # Frozen T371 controls use the same panel, split and aa1.4 recipe.
    prior=Path((_P("MPNN_DATA") + '/queue_v2/T371/multimer'))/size
    prior_results=json.loads((prior/'results.json').read_text())
    outputs={};perq={}
    relnames=M.rel_labels(labels,sids)
    for name,score in variants.items():
        finite=np.where(np.isfinite(score),score,-1e9);np.fill_diagonal(finite,-np.inf)
        perq[name]=M.metrics_for(finite,sids,relnames)['roc5']
        np.save(out/f'{name}_perquery_roc5.npy',perq[name])
        outputs[name]={}
        for panel,idx in [('heldout100',test),('all200_descriptive',list(range(n)))]:
            met=E.metrics_for(finite,sids,rel,idx)
            outputs[name][panel]=met
            emit('MULTIMER_RESULT',dict(size=size,method=name,panel=panel,
                values=[met['roc5'][k][0] for k in LEVELS],metrics=met))
    # Keep historical C1 numbers and per-query arrays together with provenance.
    for method in ('c1_full_chain_aa14','c1_full_chain_aa14_se3calibrated'):
        name='historical_T371_'+method
        p=prior/f'{method}_perquery_roc5.npy'
        perq[name]=np.load(p)
        assert perq[name].shape==(n,3)
        outputs[name]=prior_results['metrics'][method]
        for panel in ('heldout100','all200_descriptive'):
            met=outputs[name][panel]
            indices=test if panel=='heldout100' else list(range(n))
            np.testing.assert_allclose(np.nanmean(perq[name][indices],0),[met['roc5'][k][0] for k in LEVELS],atol=1e-12)
            emit('MULTIMER_RESULT',dict(size=size,method=name,panel=panel,values=[met['roc5'][k][0] for k in LEVELS],metrics=met,source=str(prior/'results.json'),source_sha256=sha(prior/'results.json'),perquery_sha256=sha(p)))
    comparisons={}
    for a,b in [('stage1','historical_panel_fit_stage1'),
                ('stage1','foldseek_multimer_avgTM'),
                ('c1_full_chain_aa14','historical_T371_c1_full_chain_aa14'),
                ('c1_full_chain_aa14','foldseek_multimer_avgTM'),
                ('c1_full_chain_aa14_se3calibrated','historical_T371_c1_full_chain_aa14_se3calibrated'),('c1_full_chain_aa14_se3calibrated','historical_top20_aa0_proxy'),
                ('c1_full_chain_aa14_se3calibrated','foldseek_multimer_avgTM'),
                ('c1_full_chain_aa14_se3fixed05','c1_full_chain_aa14')]:
        contrast=paired(perq[a],perq[b],test);comparisons[a+' minus '+b]=contrast
        emit('MULTIMER_PAIRED',dict(size=size,a=a,b=b,panel='heldout100',bootstrap=10000,
            values=[c.get('delta') for c in contrast],contrasts=contrast))
    result=dict(size=size,calibration=calibration,candidates=cap,metrics=outputs,
        comparisons=comparisons,seconds=time.monotonic()-started,log=os.environ.get('QD_JOB'))
    save(out/'results.json',result);emit('MULTIMER_COMPLETE',dict(size=size,seconds=result['seconds']))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--size',choices=['4k','38k'])
    ap.add_argument('--selftest',action='store_true')
    ap.add_argument('--threads',type=int,default=6)
    args=ap.parse_args()
    assert os.environ.get('QD_TASK')=='T387' and os.environ.get('QD_JOB'),'Use qd run'
    if args.selftest:selftest()
    else:
        assert args.size
        from i22_t387_gallery_stage import finalize
        finalize(args.size)
        run(args.size,args.threads)

if __name__=='__main__':
    try:main()
    except Exception:
        emit('FAILURE',dict(error=traceback.format_exc()));raise
