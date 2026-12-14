"""Step 1: unmodified coordinates through the full recompute loop must reproduce the baseline."""
import evallib as E
s = E.S()
E.run_point("orig", s.ca, rate_bpr=96.0)
for f in ("sub_r3d1", "sub_r3d0"):
    print(f, E.H.short(E.H.evaluate_tsv(E.BASE / "baseline" / f"{f}.tsv", "sub")))
