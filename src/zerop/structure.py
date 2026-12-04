"""Backbone parsing for 0p.

Parsing rules follow the parser that built the paper's SCOPe/CATH galleries
(Biopython-based ``parse_backbone``):

* first model only;
* standard residues only (HETATM residues such as MSE and waters are skipped);
* a residue is kept whenever CA is present, with NaN coordinates for missing N/C
  atoms; ``featurize`` uses the CA slot for both full backbones and CA-only traces;
* a new segment starts at every chain change and wherever consecutive CA-CA
  distance is outside the open interval (2.5, 4.5) Angstrom;
* for alternate locations the atom with the highest occupancy is kept
  (first one on ties), as Biopython does.

PDB parsing is pure Python. mmCIF needs the optional ``gemmi`` package.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import B62_ORDER

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
_BB = ("N", "CA", "C")
_CIF_SUFFIXES = (".cif.gz", ".mmcif.gz", ".cif", ".mmcif")
_PDB_SUFFIXES = (".pdb.gz", ".ent.gz", ".pdb", ".ent")
STRUCT_SUFFIXES = _PDB_SUFFIXES + _CIF_SUFFIXES


def is_gzip_path(path) -> bool:
    return Path(path).name.lower().endswith(".gz")


def is_cif_path(path) -> bool:
    return Path(path).name.lower().endswith(_CIF_SUFFIXES)


def structure_stem(path) -> str:
    """Strip one recognized structure suffix (case-insensitive), preserving inner dots."""
    name = Path(path).name
    low = name.lower()
    for suf in STRUCT_SUFFIXES:
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


@dataclass
class Backbone:
    """One structure (or one chain) ready for featurization."""
    name: str
    bb: np.ndarray            # (L, 3, 3) float32, atoms N, CA, C
    seq: str                  # one letter per residue; non-standard -> 'A'
    seg: np.ndarray           # (L,) int32 segment ids
    chains: list = field(default_factory=list)   # chain id per residue

    def __len__(self):
        return len(self.bb)

    @property
    def ca(self):
        return self.bb[:, 1]

    def select_chain(self, chain: str) -> "Backbone":
        m = np.array([c == chain for c in self.chains], bool)
        if not m.any():
            raise ValueError(f"chain {chain!r} not found in {self.name}")
        return Backbone(f"{self.name}_{chain}", self.bb[m], "".join(np.array(list(self.seq))[m]),
                        self.seg[m], [chain] * int(m.sum()))


def _open_text(path: Path):
    if is_gzip_path(path):
        return gzip.open(path, "rt", errors="replace")
    return open(path, errors="replace")


def _residues_from_pdb(path: Path):
    """Yield (chain, resname, {atom: (xyz, occ)}) in file order for model 0."""
    chains: dict = {}
    order: list = []
    seen_model = False
    with _open_text(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
                continue
            if rec.startswith("ENDMDL"):
                break
            if rec != "ATOM  ":
                continue
            atom = line[12:16].strip()
            if atom not in _BB:
                continue
            ch = line[21]
            key = (ch, line[22:26], line[26])
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0
            if key not in chains:
                chains[key] = (line[17:20].strip(), {})
                order.append(key)
            atoms = chains[key][1]
            if atom not in atoms or occ > atoms[atom][1]:
                atoms[atom] = (xyz, occ)
    for key in order:
        resname, atoms = chains[key]
        yield key[0], resname, atoms


def _residues_from_cif(path: Path):
    try:
        import gemmi
    except ImportError as e:  # pragma: no cover
        raise ImportError("mmCIF input needs gemmi: pip install 'zerop[cif]'") from e
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    for ch in st[0]:
        for r in ch:
            if r.het_flag == "H":
                continue
            atoms = {}
            for a in r:
                if a.name in _BB and (a.name not in atoms or a.occ > atoms[a.name][1]):
                    atoms[a.name] = ((a.pos.x, a.pos.y, a.pos.z), a.occ)
            yield ch.name, r.name, atoms


def read_structure(path, name: str | None = None) -> Backbone:
    """Parse a PDB (``.pdb``/``.ent``, optionally ``.gz``) or mmCIF file into a :class:`Backbone`."""
    path = Path(path)
    if name is None:
        name = structure_stem(path)
    gen = _residues_from_cif(path) if is_cif_path(path) else _residues_from_pdb(path)

    bb, seq, seg, chains = [], [], [], []
    s = 0
    last_chain, last_ca = None, None
    _NAN3 = (np.nan, np.nan, np.nan)
    for ch, resname, atoms in gen:
        if "CA" not in atoms:
            continue
        x = np.array([atoms[a][0] if a in atoms else _NAN3 for a in _BB], dtype=np.float64)
        if ch != last_chain:
            s += 1
            last_chain, last_ca = ch, None
        if last_ca is not None and not (2.5 < float(np.linalg.norm(x[1] - last_ca)) < 4.5):
            s += 1
        last_ca = x[1]
        bb.append(x)
        aa = THREE_TO_ONE.get(resname, "X")
        seq.append(aa if aa in B62_ORDER else "A")
        seg.append(s)
        chains.append(ch)
    if not bb:
        raise ValueError(f"no residues with CA in {path}")
    return Backbone(name, np.asarray(bb, dtype=np.float32), "".join(seq),
                    np.asarray(seg, dtype=np.int32), chains)


def list_chains(bbone: Backbone):
    """Chain ids in file order."""
    out = []
    for c in bbone.chains:
        if c not in out:
            out.append(c)
    return out
