"""Training pairs for a learned residue alphabet. SCOPe40 domains of DEVELOPMENT folds only (scope_split_folds.tsv); development folds are split again by fold: 80 % train, 20 % val (seed 7).
Pairs within a superfamily, at most 40 partners per domain, aligned by TM-align (Foldseek, full) on original coordinates. Output l0/pairs.tsv: split, query, target, same family, TM by query, TM by target, qstart, tstart, cigar. usage: l0_pairs.py THREADS"""
import collections, csv, os, subprocess, sys, numpy as np
TH = sys.argv[1]; T = "/home/noahh/frontier_testbed"; S = T + "/ram_backup/zerop_master/fs_scope/db"; O = "/dev/shm/zerop_master/dev/l0"; os.makedirs(O, exist_ok=True); FS = "/home/noahh/programs/foldseek/bin/foldseek"
sp = {r["fold"]: r["split"] for r in csv.DictReader(open("/home/noahh/zerop/paper/data/scope_split_folds.tsv"), delimiter="\t")}; lab = dict(l.split() for l in open(T + "/data/prep/lookup.tsv")); key = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(S + ".lookup")}
folds = sorted(f for f, s in sp.items() if s == "DEV"); r = np.random.default_rng(7); val = set(r.permutation(folds)[:len(folds) // 5].tolist()); sf = collections.defaultdict(list)
for n, c in sorted(lab.items()):
    if n in key and sp.get(c.rsplit(".", 2)[0]) == "DEV": sf[c.rsplit(".", 1)[0]].append(n)
P = set()
for s, v in sf.items():
    for n in v:
        for m in r.permutation(v)[:40].tolist():
            if m != n and (m, n) not in P: P.add((n, m))
rk = {v: k for k, v in key.items()}; open(O + "/p.tsv", "w").writelines(f"{a}\t{b}\t0\t0\n" for a, b in sorted((key[a], key[b]) for a, b in P)); print(len(P), "pairs", len(sf), "superfamilies", len(val), "validation folds", flush=True)
e = dict(os.environ, CUDA_VISIBLE_DEVICES=""); run = lambda *c: subprocess.run([FS, *c, "-v", "1"], check=True, env=e, stdout=subprocess.DEVNULL); run("tsv2db", O + "/p.tsv", O + "/p", "--output-dbtype", "7")
run("tmalign", S, S, O + "/p", O + "/a", "--tmalign-fast", "0", "-a", "1", "--threads", TH); run("convertalis", S, S, O + "/a", O + "/o.tsv", "--format-output", "query,target,qtmscore,ttmscore,qstart,tstart,cigar", "--threads", TH); n = collections.Counter()
with open(O + "/pairs.tsv", "w") as h:
    for l in open(O + "/o.tsv"):
        q, t, a, b, rest = l.rstrip("\n").split("\t", 4); q, t = q.replace(".pdb", ""), t.replace(".pdb", ""); s = "val" if lab[q].rsplit(".", 2)[0] in val else "train"; n[s, max(float(a), float(b)) >= .5] += 1; h.write(f"{s}\t{q}\t{t}\t{int(lab[q] == lab[t])}\t{a}\t{b}\t{rest}\n")
print(dict(n))
