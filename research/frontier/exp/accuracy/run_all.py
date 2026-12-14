import sys; sys.path.insert(0, "$TESTBED/harness")
import frontier as F
q = sys.argv[1]
tsv, sec = F.search(F.STOCK_DB, f"runs/{q}_r3d1.tsv", queries=q, threads=int(sys.argv[2]) if len(sys.argv)>2 else 4,
                    extra=["--dump-pre3d", f"runs/{q}_pre3d.tsv", "--timing-json", f"runs/{q}_timing.json"])
print("sec", sec)
print(F.short(F.evaluate_tsv(tsv, q)))
