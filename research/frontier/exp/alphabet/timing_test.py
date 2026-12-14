"""Back-to-back timing of stock asym vs LUT engine on the same coded DB (vq codebook)."""
import sys, json, resource
from pathlib import Path
from alpha import *
from fit_codebooks import reconstruct, lut_tables
name = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
V = reconstruct(name, "all", True); db = write_db(EXP / "db" / ("t_" + name), V)
T, C = lut_tables(name, "all", True); cbf, cf = write_lut(EXP / "db" / ("t_" + name), T, C)
out = []
for r in range(reps):
    for eng in ("stock", "lut"):
        tj = EXP / "db" / "t.json"; ru0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        if eng == "stock":
            _, sec = H.search(db, EXP / "db" / "t.tsv", qdb=H.Q_SUB_DB, rescore3d=False, threads=4, extra=["--timing-json", tj])
        else:
            _, sec = search_lut(db, cbf, cf, EXP / "db" / "t.tsv", qdb=H.Q_SUB_DB, extra=["--timing-json", tj])
        cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - ru0
        t = json.loads(tj.read_text()); out.append((eng, sec, t["stage2_s"], cpu))
        print(name, eng, f"wall {sec:.1f}s stage2 {t['stage2_s']:.1f}s usercpu {cpu:.1f}s", flush=True)
(EXP / "results").mkdir(exist_ok=True)
(EXP / "results" / f"timing_{name}.json").write_text(json.dumps(out))
drop_db(db); os.unlink(cbf); os.unlink(cf)
Path(EXP / "db" / "t.tsv").unlink(); (EXP / "db" / "t.json").unlink()
