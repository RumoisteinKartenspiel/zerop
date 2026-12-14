"""One combo search row: run.py TAG DBNAME K|stock [extra engine flags...]
DBNAME in db/<name>/dbpath.txt; K = CSLS shortlist size (cands_K<K>.tsv) or 'stock' (engine Stage-1, topk 1000).
Measures CPU-s (user+sys of the engine process via wait4), writes runs/TAG.tsv, runs/TAG.timing.json, runs/TAG.json."""
import os, sys, json, time, subprocess
os.environ["TMPDIR"] = "$TESTBED/tmp/combo"
from pathlib import Path
HERE = Path(__file__).resolve().parent; BASE = HERE.parent.parent
sys.path.insert(0, str(BASE / "harness")); import frontier as H
tag, dbn, K = sys.argv[1:4]; extra = sys.argv[4:]
db = (HERE / "db" / dbn / "dbpath.txt").read_text().strip()
R = HERE / "runs"; R.mkdir(exist_ok=True); tsv = str(R / f"{tag}.tsv")
topk = 1000 if K == "stock" else int(K)
cmd = [str(H.BIN / "sw_fast_0p_mmap"), "search", str(H.PREP / "queries_sub.txt"), db, tsv, "--topk", str(topk),
       "--max-out", str(topk), "--threads", "4"] + H.FLAGS + ["--rescore3d", "--timing-json", str(R / f"{tag}.timing.json")]
if K != "stock":
    cmd += ["--cands-tsv", str(HERE / "db" / dbn / f"cands_K{K}.tsv")]
# later flags override earlier ones (e.g. --aa-weight 0 after FLAGS' 1.4)
cmd += extra
t = time.time(); p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
_, st, ru = os.wait4(p.pid, 0); wall = time.time() - t
err = p.stderr.read().decode(); (R / f"{tag}.log").write_text(" ".join(cmd) + "\n" + err)
assert os.WEXITSTATUS(st) == 0, err[-2000:]
m = H.evaluate_tsv(tsv, "sub")
r = {"tag": tag, "cmd": " ".join(cmd), "cpu_user": ru.ru_utime, "cpu_sys": ru.ru_stime, "cpu": ru.ru_utime + ru.ru_stime, "wall": wall, "metrics": m}
(R / f"{tag}.json").write_text(json.dumps(r, indent=1))
print(tag, "cpu %.1f wall %.1f" % (r["cpu"], wall), H.short(m), flush=True)
