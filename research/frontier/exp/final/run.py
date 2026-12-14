"""run.py TAG DB CANDS|stock K [extra engine flags...]
DB = sph0.3|sph0.45 (db/<DB>/db, queries QQ_<name> = original structure) or 'stock' (data/prep/db/scope40).
CANDS = file name in db/<DB>/ (query<TAB>target) or 'stock' (engine Stage-1, --topk K).
CPU-s = user+sys of the engine process (os.wait4). Writes runs/TAG.{tsv,log,timing.json,json}; evaluates the
2,000 subset and half B (exp/accuracy/q_sub_B.txt), gate fraction from timing json, shortlist overlap with stock top-1000."""
import os, sys, json, time, subprocess
os.environ["TMPDIR"] = "$TESTBED/tmp/final"
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent; BASE = HERE.parent.parent
sys.path.insert(0, str(BASE / "harness")); import frontier as H
from run_bench import read_zerop_hits
QSET = os.environ.get("QSET", "sub")  # QSET=all: all 11,211 queries, half B = queries whose sf is B in split_sf.tsv
tag, dbn, cands, K = sys.argv[1:5]; K = int(K); extra = sys.argv[5:]
db = str(H.STOCK_DB) if dbn == "stock" else str(HERE / "db" / dbn / "db")
R = HERE / "runs"; raw = str(R / f"{tag}.raw.tsv"); tsv = str(R / f"{tag}.tsv"); tj = str(R / f"{tag}.timing.json")
cmd = [str(H.BIN / "sw_fast_0p_mmap"), "search", str(H.PREP / ("domains.txt" if QSET == "all" else "queries_sub.txt")), db, raw, "--topk", str(K),
       "--max-out", str(K), "--threads", "4"] + [f for f in H.FLAGS if not (os.environ.get("NOCB") and f == "--comp-bias")] + ["--rescore3d", "--timing-json", tj]
if cands != "stock":
    cmd += ["--cands-tsv", str(HERE / "db" / dbn / cands)]
cmd += extra   # later flags override earlier ones (e.g. --aa-weight 0 after FLAGS' 1.4)
t = time.time(); p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
_, st, ru = os.wait4(p.pid, 0); wall = time.time() - t
err = p.stderr.read().decode(); (R / f"{tag}.log").write_text(" ".join(cmd) + "\n" + err)
assert os.WEXITSTATUS(st) == 0, err[-2000:]
with open(raw) as fi, open(tsv, "w") as fo:
    for l in fi:
        fo.write(l[3:] if l.startswith("QQ_") else l)
os.unlink(raw)
hits = read_zerop_hits(tsv)
lab = St_lab = dict(l.split() for l in (H.PREP / "lookup.tsv").read_text().splitlines())
alln = (H.PREP / "domains.txt").read_text().split()
m = H.evaluate_subset(hits, lab, alln, set(H.query_names(QSET)))
if QSET == "all":
    sfB = {l.split()[0] for l in open(BASE / "exp/accuracy/split_sf.tsv") if l.split()[1] == "B"}
    qBset = {n for n in alln if ".".join(lab[n].split(".")[:3]) in sfB}
else:
    qBset = set((BASE / "exp/accuracy/q_sub_B.txt").read_text().split())
mB = H.evaluate_subset(hits, lab, alln, qBset)
T = json.loads(Path(tj).read_text())
gate = T.get("total_3d_calls", 0) / max(T.get("total_pairs", 1), 1)
ov = None
if cands != "stock" and QSET == "sub":
    ref = defaultdict(set)
    for l in open(BASE / "baseline/sub_r3d1.tsv"):
        a = l.split("\t", 2); ref[a[0]].add(a[1])
    cs = defaultdict(set)
    for l in open(HERE / "db" / dbn / cands):
        a, b = l.rstrip("\n").split("\t"); cs[a[3:]].add(b)
    fr = [len(cs[q] & ref[q]) / len(ref[q]) for q in ref if q in cs]
    ov = [sum(fr) / len(fr), min(fr)]
r = {"tag": tag, "cmd": " ".join(cmd), "cpu": ru.ru_utime + ru.ru_stime, "cpu_user": ru.ru_utime, "cpu_sys": ru.ru_stime,
     "wall": wall, "gate_frac_3d": gate, "overlap_stock_top1000": ov, "sub": m, "B": mB,
     "aa_weight": T.get("aa_weight"), "comp_bias": T.get("comp_bias")}
(R / f"{tag}.json").write_text(json.dumps(r, indent=1))
print(f"{tag} cpu {r['cpu']:.1f} wall {wall:.1f} gate3d {gate:.3f} overlap {ov} | sub {H.short(m)} | B {H.short(mB)}", flush=True)
