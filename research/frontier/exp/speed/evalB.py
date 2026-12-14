"""Evaluate a hits TSV on the 2,000 subset, plus separately on subset queries inside / outside the codebook fit half.
usage: evalB.py TAG HITS.tsv [note]   -> appends to runs/partB.jsonl"""
import json, os, sys
from pathlib import Path
BASE = Path("$TESTBED")
sys.path.insert(0, str(BASE / "harness")); os.environ["TMPDIR"] = str(BASE / "tmp" / "speed")
import frontier as F
from run_bench import read_zerop_hits
tag, tsv = sys.argv[1], sys.argv[2]; note = sys.argv[3] if len(sys.argv) > 3 else ""
hits = read_zerop_hits(tsv)
lab = dict(l.split() for l in (F.PREP / "lookup.tsv").read_text().splitlines())
alln = (F.PREP / "domains.txt").read_text().split()
sub = set(F.query_names("sub")); fit = set((BASE / "exp/speed/data/fit_half.txt").read_text().split())
rec = {"tag": tag, "note": note}
for nm, qs in (("sub", sub), ("sub_fithalf", sub & fit), ("sub_heldout", sub - fit)):
    m = F._evaluate({q: v for q, v in hits.items() if q in qs}, lab, alln, [n for n in alln if n in qs])
    rec[nm] = m; print(f"{tag} {nm:12s} n={len(qs)}  {F.short(m)}")
with open(BASE / "exp/speed/runs/partB.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
