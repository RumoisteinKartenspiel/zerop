"""Per-half evaluation (harness evaluator restricted to q_sub_A / q_sub_B; class sizes count all domains).
usage: halves.py TSV [TSV...]  -> prints ROC5 fam/sf/fold + sens@FDR for half A and half B; writes <tsv>.halves.json"""
import sys, json
sys.path.insert(0, "$TESTBED/harness"); import frontier as H
from run_bench import read_zerop_hits
A = "$TESTBED/exp/accuracy/q_sub_"
lab = dict(l.split() for l in (H.PREP / "lookup.tsv").read_text().splitlines()); alln = (H.PREP / "domains.txt").read_text().split()
for tsv in sys.argv[1:]:
    hits = read_zerop_hits(tsv); out = {}
    for h in "AB":
        qs = set(open(A + h + ".txt").read().split()); out[h] = H.evaluate_subset(hits, lab, alln, qs)
        print(tsv.split("/")[-1], h, H.short(out[h]), flush=True)
    open(tsv + ".halves.json", "w").write(json.dumps(out))
