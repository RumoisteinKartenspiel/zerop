"""More training pairs for the residue code: AFDB cluster representatives that our own all-against-all search found similar (no labels). Two steps.
 select THREADS: 200,000 random queries of the ranked chunks, up to 2 targets each with both TM-scores >= 0.5, lower similarity preferred (weight exp(-6 TM)); length 50-600.
   Every protein with a Foldseek hit of E < 1 to a SCOPe40 domain outside the training folds (test and validation folds, 3Di + amino acids, sensitivity 9.5) is removed, with its pairs.
 align PART NPART THREADS: TM-align (Foldseek, fast) on original coordinates -> l0/afpairs.PART.tsv"""
import csv, glob, os, subprocess, sys, numpy as np
T = "/home/noahh/frontier_testbed"; M = "/dev/shm/zerop_master/atlas"; O = "/dev/shm/zerop_master/dev/l0/af"; FS = "/home/noahh/programs/foldseek/bin/foldseek"; S = T + "/ram_backup/zerop_master/fs_scope/db"; os.makedirs(O, exist_ok=True); e = dict(os.environ, CUDA_VISIBLE_DEVICES="")
run = lambda *c: subprocess.run([FS, *c, "-v", "1"], check=True, env=e, stdout=subprocess.DEVNULL); acn = lambda n: n[3:n.rindex("-F")]
if sys.argv[1] == "select":
    TH = sys.argv[2]; off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); L = np.diff(off); rng = np.random.default_rng(11); qm = np.fromfile(M + "/qmap.u32", "<u4"); ok = np.flatnonzero(qm != 0xffffffff); p2n = np.zeros(len(L), np.int64); p2n[qm[ok]] = ok; P = []; fs = sorted(glob.glob(T + "/atlas/rank/*.bin"))
    for f in fs:
        r = np.fromfile(f, [("q", "u4"), ("t", "u4"), ("tq", "f4"), ("tt", "f4"), ("n", "u2"), ("c", "u2")]); m = np.minimum(r["tq"], r["tt"]); r = r[(m >= .5) & (m < .95) & (L[r["q"]] >= 50) & (L[r["q"]] <= 600) & (L[r["t"]] >= 50) & (L[r["t"]] <= 600)]; m = np.minimum(r["tq"], r["tt"])
        g = -np.log(rng.random(len(r))) / np.exp(-6 * m); o = np.lexsort((g, r["q"])); r = r[o]; first = np.r_[True, r["q"][1:] != r["q"][:-1]]; second = np.r_[False, first[:-1]] & ~first; r = r[first | second]; P.append(np.stack([r["q"], r["t"]], 1))
    P = np.concatenate(P); q = rng.permutation(np.unique(P[:, 0]))[:200000]; P = P[np.isin(P[:, 0], q)]; print(len(fs), "chunks", len(P), "pairs", len(np.unique(P)), "proteins", flush=True)
    sp = {r["fold"]: r["split"] for r in csv.DictReader(open("/home/noahh/zerop/paper/data/scope_split_folds.tsv"), delimiter="\t")}; lab = dict(l.split() for l in open(T + "/data/prep/lookup.tsv")); folds = sorted(f for f, s in sp.items() if s == "DEV"); val = set(np.random.default_rng(7).permutation(folds)[:len(folds) // 5].tolist()); train = set(folds) - val
    ks = [l.split("\t")[0] for l in open(S + ".lookup") if lab[l.split("\t")[1].replace(".pdb", "")].rsplit(".", 2)[0] not in train]; open(O + "/s.keys", "w").write("\n".join(ks) + "\n"); open(O + "/d.keys", "w").write("\n".join(map(str, np.sort(p2n[np.unique(P)]))) + "\n"); print(len(ks), "SCOPe domains to stay away from", flush=True)
    for d, k, b in (("s", "s.keys", S), ("d", "d.keys", M + "/n")):
        for x in ("", "_ss", "_h"): subprocess.run(["rm", "-f", *glob.glob(f"{O}/{d}{x}")]); 
        run("createsubdb", O + "/" + k, b, O + "/" + d, "--subdb-mode", "1"); run("createsubdb", O + "/" + k, b + "_ss", O + "/" + d + "_ss", "--subdb-mode", "1")
    subprocess.run(["rm", "-rf", O + "/tmp"] + glob.glob(O + "/h.*") + glob.glob(O + "/h")); run("search", O + "/s", O + "/d", O + "/h", O + "/tmp", "-e", "1", "--max-seqs", "400000", "-s", "9.5", "--sort-by-structure-bits", "0", "--threads", TH); run("convertalis", O + "/s", O + "/d", O + "/h", O + "/h.m8", "--format-output", "target", "--threads", TH)
    a2p = {acn(l.split("\t")[1]): int(l.split("\t")[0]) for l in open(M + "/pad.lookup")}; bad = np.array(sorted({a2p[acn(l.strip())] for l in open(O + "/h.m8")})); k = ~np.isin(P, bad).any(1); print("removed proteins", len(bad), "pairs left", k.sum(), flush=True); np.save(O + "/pairs.npy", p2n[P[k]])
else:
    i, n, TH = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; P = np.load(O + "/pairs.npy")[i::n]; P = P[np.lexsort((P[:, 1], P[:, 0]))]; x = f"{O}/p{i}"; open(x + ".tsv", "w").writelines(f"{a}\t{b}\t0\t0\n" for a, b in P.tolist()); run("tsv2db", x + ".tsv", x, "--output-dbtype", "7"); run("tmalign", M + "/n", M + "/n", x, x + "a", "--tmalign-fast", "1", "-a", "1", "--threads", TH)
    run("convertalis", M + "/n", M + "/n", x + "a", x + ".out", "--format-output", "query,target,fident,qtmscore,ttmscore,qstart,tstart,cigar", "--threads", TH); os.replace(x + ".out", f"{O}/../afpairs.{i}.tsv"); print(i, len(P))
