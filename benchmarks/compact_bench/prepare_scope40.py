"""Prepare SCOPe40 v2.01 (Foldseek benchmark set) for the compact-store comparison.

usage: prepare_scope40.py PDB_DIR LOOKUP_TSV OUT_DIR

Keeps domains with N, CA and C atoms and at least 5 residues (all 11,211 of Foldseek's tarball pass;
the paper's 11,202 list is in its Zenodo deposit), writes OUT_DIR/domains.txt, OUT_DIR/lookup.tsv, featurizes with the zerop
Python reference (OUT_DIR/set.*, with the segment ids in set.seg.bin), and builds the stock 0PDBv4 DB OUT_DIR/db/scope40.
"""
import sys
from pathlib import Path

from zerop.io import write_seg_bin, write_set
from zerop.search import createdb_from_prefix, featurize_files


def backbone_complete(path):
    atoms = {}
    for line in open(path, errors="replace"):
        if line.startswith(("ATOM", "HETATM")):
            atoms.setdefault(line[12:16].strip(), 0)
            atoms[line[12:16].strip()] += 1
    return all(atoms.get(a, 0) > 0 for a in ("N", "CA", "C"))


def main():
    pdb_dir, lookup, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    lab = dict(l.split()[:2] for l in open(lookup) if l.strip())
    files = sorted(p for p in pdb_dir.iterdir() if p.name.removesuffix(".pdb") in lab)   # one <id>.pdb per domain
    keep = [p for p in files if backbone_complete(p)]
    ents = featurize_files(keep)
    ents = [e for e in ents if len(e.seq) >= 5]
    print(f"{len(files)} labelled domains, {len(keep)} backbone-complete, {len(ents)} featurized (>=5 residues)")
    (out / "domains.txt").write_text("".join(e.name + "\n" for e in ents))
    (out / "lookup.tsv").write_text("".join(f"{e.name}\t{lab[e.name]}\n" for e in ents))
    write_set(out / "set", ents, require_tier0=True)
    write_seg_bin(out / "set.seg.bin", ents)   # segment breaks for zerop_compact build --seg
    (out / "db").mkdir(exist_ok=True)
    createdb_from_prefix(out / "set", out / "db" / "scope40")
    print("residues", sum(len(e.seq) for e in ents))


if __name__ == "__main__":
    main()
