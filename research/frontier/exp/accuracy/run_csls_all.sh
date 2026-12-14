#!/bin/bash
# finalist: CSLS Stage-1 shortlist (K=1000) for all 11,211 queries; waits for the B-half check to finish (thread cap)
export TMPDIR=$TESTBED/tmp/accuracy OMP_NUM_THREADS=3
while pgrep -f 'engine.py B' > /dev/null; do sleep 10; done
../../venv/bin/python -c "
import engine, common as C, numpy as np
sec = engine.run(C.HERE+'q_sub_A.txt', 'runs/csls_all.tsv', threads=3, cands=C.HERE+'runs/cands_csls_all_K1000.tsv')
q,T,S = engine.read('runs/csls_all.tsv'); A=C.HALF[q]=='A'; Lr=np.load('lengths.npy'); S2=np.clip(S,0,None)/Lr[q][:,None]**0.25
print(f'CSLS all sec {sec:.0f}', flush=True)
for nm,sc in (('csls',S),('csls+Lq',S2)):
    print(nm, 'ALL', C.short(C.evaluate(q,T,sc)), '| A', C.short(C.evaluate(q,T,sc,A)), '| B', C.short(C.evaluate(q,T,sc,~A)), flush=True)
d = C.load_run('runs/all'); A=C.HALF[d['q']]=='A'; s=d['s']; s2=np.clip(s,0,None)/Lr[d['q']][:,None]**0.25
for nm,sc in (('stock',s),('stock+Lq',s2)):
    print(nm, 'ALL', C.short(C.evaluate(d['q'],d['t'],sc)), '| A', C.short(C.evaluate(d['q'],d['t'],sc,A)), '| B', C.short(C.evaluate(d['q'],d['t'],sc,~A)), flush=True)
"
