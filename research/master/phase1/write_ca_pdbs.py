"""Write Cα-only PDB files for the 11,211 SCOPe40 domains from zerop's set.coords.bin (to test 3Di from Cα only)."""
import sys, os
sys.path.insert(0, "/home/noahh/zerop/src")
import zerop.io as zio
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
P = "/home/noahh/frontier_testbed/data/prep/"
ents = zio.read_coords_bin(P + "set.coords.bin")
print(type(ents), len(ents))
three = dict(zip("ACDEFGHIKLMNPQRSTVWYX", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR UNK".split()))
for e in ents:
    name, xyz, seq = e[0], e[2], e[3]
    with open(f"{out}/{name}.pdb", "w") as f:
        for i, (c, p) in enumerate(zip(seq, xyz)):
            f.write("ATOM  %5d  CA  %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (i + 1, three.get(c, "UNK"), i + 1, p[0], p[1], p[2]))
        f.write("END\n")
