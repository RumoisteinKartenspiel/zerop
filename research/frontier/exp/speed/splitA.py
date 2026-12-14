"""Print the Stage-2 time split of instrumented (prof) runs from runs/partA.jsonl."""
import json
for l in open("runs/partA.jsonl"):
    r = json.loads(l)
    if r["bin"] != "prof": continue
    T = r["timing"]; names = ["qp_init", "unary", "fwd", "rev", "trace", "lddt", "tm", "emit"]
    tot = sum(T[f"prof_{n}_s"] for n in names); thr = r["threads"]
    s2_thread = T["stage2_s"] * thr
    cpu = r.get("cpu_s", float("nan"))
    print(f"{r['tag']}: threads {thr} wall {r['wall_s']:.1f}s cpu {cpu:.1f}s | stage1 {T['stage1_s']:.2f}s stage2 {T['stage2_s']:.1f}s write {T['tsv_write_s']:.2f}s | accounted {tot/s2_thread*100:.1f}% of stage2 thread-time")
    for n in names:
        print(f"   {n:8s} {T[f'prof_{n}_s']:8.1f} thread-s  {100*T[f'prof_{n}_s']/tot:5.1f}%  calls {T[f'prof_{n}_calls']}")
    for n in ("fwd", "unary"):
        print(f"   cells/thread-s in {n}: {T['prof_cells_fwd']/T[f'prof_{n}_s']/1e9:.2f} G")
    print(f"   whole stage2 (unary+fwd+rev+...): {T['prof_cells_fwd']/s2_thread/1e9:.3f} G pair-cells per thread-s; 3d calls {T['total_3d_calls']} rev calls {T['prof_rev_calls']}")
