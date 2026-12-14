"""Print the RESULTS tables from results/*.json and rates.all.json."""
import json
from pathlib import Path
E = Path(__file__).resolve().parent
R = json.loads((E / "rates.all.json").read_text())
def f(m): return "%.3f / %.3f / %.3f" % (m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"])
names = ["vq_20", "vq_64", "vq_256", "vq_1024", "vq_4096", "pq_2x256", "rvq_2x256", "pq_4x256", "rvq_4x256"]
print("| codebook | log2K | H0 | best context H | asym r0 | asym r1 | sym r0 | sym r1 |\n|---|---|---|---|---|---|---|---|")
for n in names:
    r = json.loads((E / "results" / f"{n}.all.unit.json").read_text()); s = R[n]["summary"]
    hb = min(s["code_H0"], s["code_H1"], s["code_H2"])
    print(f"| {n} | {s['log2K_total']:.1f} | {s['code_H0']:.2f} | {hb:.2f} | " + " | ".join(f(r[m]) if m in r else "not run" for m in ["asym_r0", "asym_r1", "sym_r0", "sym_r1"]) + " |")
print("\n| codebook | code best | aa best | code+aa separate | code given aa (best) | aa given code (best) | joint best |\n|---|---|---|---|---|---|---|")
for n in names:
    rr = R[n]; s = rr["summary"]
    hb = min(s["code_H0"], s["code_H1"], s["code_H2"]); ab = min(rr["aa"])
    cga = min(s["code_given_aa_H0ctx"], s["code_given_aa_H2ctx"]); agc = min(s["aa_given_code"], s["aa_given_code_prev2aa"])
    print(f"| {n} | {hb:.2f} | {ab:.2f} | {hb+ab:.2f} | {cga:.2f} | {agc:.2f} | {min(hb+agc, ab+cga):.2f} |")
