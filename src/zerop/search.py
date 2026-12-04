"""End-to-end 0p search: featurize -> createdb -> Stage-1 512D + Stage-2 Smith-Waterman."""
from __future__ import annotations

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as K
from . import kernels
from .features import featurize
from .io import Entry, write_pairs_tsv, write_set
from .pool import domain_vector
from .structure import STRUCT_SUFFIXES, read_structure


def _entry_from_path(path) -> Entry:
    b = read_structure(path)
    X = featurize(b.bb, b.seg)
    return Entry(b.name, b.ca.astype(np.float32), b.seq, X, b.seg, domain_vector(X, b.seg))


def collect_structures(inputs):
    """Expand files and directories into a sorted list of structure files."""
    out = []
    for p in map(Path, inputs):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.is_file() and q.name.lower().endswith(STRUCT_SUFFIXES))
        else:
            out.append(p)
    if not out:
        raise ValueError("no structure files found")
    return out


def featurize_files(paths, workers: int | None = None):
    """Featurize structure files into :class:`zerop.io.Entry` objects (55D + 512D)."""
    paths = [str(p) for p in paths]
    workers = workers or min(len(paths), os.cpu_count() or 1)
    if workers <= 1 or len(paths) < 4:
        entries = [_entry_from_path(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            entries = list(ex.map(_entry_from_path, paths, chunksize=8))
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("duplicate structure names (file stems must be unique)")
    return entries


def createdb_from_prefix(src_prefix, db_prefix):
    """Build the mmap search DB at ``db_prefix`` directly from an existing ``featurize`` prefix."""
    src_prefix = Path(src_prefix)
    db_prefix = Path(db_prefix)
    db_prefix.parent.mkdir(parents=True, exist_ok=True)
    coords = Path(f"{src_prefix}.coords.bin")
    feat = Path(f"{src_prefix}.feat.bin")
    tier0 = Path(f"{src_prefix}.tier0.bin")
    for p in (coords, feat, tier0):
        if not p.is_file():
            raise FileNotFoundError(f"missing featurized input file: {p}")
    kernels.run("sw_fast_0p_mmap", ["createdb", coords, feat, tier0, db_prefix,
                                    "--dim", K.DIM, "--tier0-dim", K.TIER0_DIM])
    return db_prefix


def createdb(entries, db_prefix):
    """Stage raw binary inputs in a temporary directory and build the mmap search DB at ``db_prefix``."""
    db_prefix = Path(db_prefix)
    db_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=db_prefix.parent) as td:
        raw = write_set(Path(td) / "src", entries, require_tier0=True)
        kernels.run("sw_fast_0p_mmap", ["createdb", raw["coords"], raw["feat"], raw["tier0"], db_prefix,
                                        "--dim", K.DIM, "--tier0-dim", K.TIER0_DIM])
    return db_prefix


@dataclass
class Hit:
    query: str
    target: str
    score: float
    lddt: float | None = None
    tm: float | None = None

    @property
    def is_gated_out(self) -> bool:
        """True if score < 0.0 (only meaningful for ``--gate-enable`` searches;
        sequence-only ``fwd - rev`` and ``--t548-neg-3d`` hits can be legitimately negative)."""
        return self.score < 0.0


def _read_hits(path):
    hits = []
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 3:
                continue
            h = Hit(c[0], c[1], float(c[2]))
            if len(c) >= 5:
                h.lddt, h.tm = float(c[3]), float(c[4])
            hits.append(h)
    return hits


def search_to_file(query_db, target_db, out_tsv, *, topk: int = 1000, threads: int | None = None,
                   rescore3d: bool | None = None, aa_weight: float | None = None,
                   rev: bool = True, tm_fast1: bool = False,
                   stage1_thresh: float | None = None,
                   stage1_min_k: int = 0, stage1_max_k: int = 0, max_out: int | None = None,
                   isa: str | None = None, gate_enable: bool = False, gate_mode: str | None = None,
                   gate_thresh: float | None = None, skip_rev_early: bool = False,
                   dump_pre3d: str | Path | None = None, timing_json: str | Path | None = None,
                   bnb_exact: bool = False, bnb_cqr: str | Path | None = None,
                   extra=()):
    """Run the primary 0p search and stream hits directly from ``sw_fast_0p_mmap`` to ``out_tsv``.

    ``topk`` is the bounded Stage-1 shortlist size used when ``stage1_thresh`` is omitted.
    ``aa_weight`` overrides the BLOSUM62 weight (default ``K.AA_WEIGHT``), ``rev`` controls
    reverse-query subtraction (``--rev``), and ``tm_fast1`` enables 1-pass fast TM-score when
    3D rescoring is active. ``stage1_thresh`` switches to uncapped nested-threshold candidate
    admission, with ``stage1_min_k`` / ``stage1_max_k`` giving optional rank bounds and ``max_out``
    optionally capping emitted hits per query (``None`` means uncapped output in threshold mode).
    ``isa`` selects the Stage-2 instruction-set path (``auto``, ``avx2``, or ``vnni256``).
    ``gate_enable``, ``gate_mode``, ``gate_thresh``, and ``skip_rev_early`` forward the
    conformal 1D-to-3D gate controls. ``dump_pre3d`` writes the pre-3D candidate score TSV,
    and ``timing_json`` writes the kernel's timing/counter JSON. ``bnb_exact`` enables exact
    branch-and-bound 3D rescoring and ``bnb_cqr`` forwards a Mondrian CQR model JSON.
    ``threads`` forwards the kernel thread count; ``extra`` is appended verbatim after all
    standard options.

    Uncapped ``stage1_thresh=-math.inf`` admission can have a large memory footprint: for
    ``Q`` queries and ``N`` targets it keeps the int32 Stage-1 candidate IDs
    (``~Q * N * 4`` bytes). When ``dump_pre3d`` is also set, it additionally keeps a
    float32 Stage-1 score buffer (``~Q * N * 4`` bytes), plus a transient 64-row score
    block (``64 * N * 4`` bytes). For example, SCOPe ``11,202 x 11,202`` holds
    ``~502 MB`` of candidate IDs, plus ``~502 MB`` with ``dump_pre3d``.
    """
    do_bnb = bnb_exact or bnb_cqr is not None
    if bnb_exact and bnb_cqr is not None:
        raise ValueError("--bnb-exact and --bnb-cqr are mutually exclusive")
    if rescore3d is None:
        rescore3d = kernels.has_tmalign("sw_fast_0p_mmap")

    if do_bnb:
        if bnb_cqr is not None and not str(bnb_cqr):
            raise ValueError("--bnb-cqr requires a non-empty model path")
        if not rescore3d:
            raise ValueError("--bnb-exact/--bnb-cqr require rescore3d=True")
        if not rev:
            raise ValueError("--bnb-exact/--bnb-cqr require reverse subtraction (rev=True)")
        if stage1_thresh is None:
            effective_max_out = topk if max_out is None else max_out
        else:
            effective_max_out = 0 if max_out is None else max_out
        if effective_max_out is None or effective_max_out <= 0:
            raise ValueError("--bnb-exact/--bnb-cqr require max_out > 0")

        extra_args = [str(x) for x in extra]

        def extra_has(name):
            return any(x == name or x.startswith(name + "=") for x in extra_args)

        sort_hits_value = None
        for i, x in enumerate(extra_args):
            if x == "--sort-hits" and i + 1 < len(extra_args):
                sort_hits_value = extra_args[i + 1]
            elif x.startswith("--sort-hits="):
                sort_hits_value = x.split("=", 1)[1]
        sort_hits_zero = False
        if sort_hits_value is not None:
            try:
                sort_hits_zero = int(sort_hits_value) == 0
            except ValueError:
                pass  # the kernel reports malformed integer values itself

        if gate_enable or extra_has("--gate-enable"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with gate_enable")
        if skip_rev_early or extra_has("--skip-rev-early"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with skip_rev_early")
        if dump_pre3d is not None or extra_has("--dump-pre3d"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with dump_pre3d")
        if extra_has("--t548-neg-3d"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with --t548-neg-3d")
        if sort_hits_zero:
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with sort_hits == 0")
        if extra_has("--cands-tsv"):
            raise ValueError("--bnb-exact/--bnb-cqr cannot be combined with --cands-tsv")

    aa_w = K.AA_WEIGHT if aa_weight is None else float(aa_weight)
    flags = [
        "--cos-scale", str(K.COS_SCALE), "--cos-shift", str(K.COS_SHIFT),
        "--gap-open", str(K.GAP_OPEN), "--gap-extend", str(K.GAP_EXTEND),
        "--csls", str(K.CSLS), "--aa-weight", str(aa_w),
    ]
    if rev:
        flags.append("--rev")
    if aa_w > 0.0:
        flags.append("--comp-bias")
    if rescore3d:
        flags.append("--rescore3d")
        if tm_fast1:
            flags.append("--tm-fast1")
    if bnb_exact:
        flags.append("--bnb-exact")
    if bnb_cqr is not None:
        flags += ["--bnb-cqr", bnb_cqr]
    args = ["search", query_db, target_db, out_tsv]
    if stage1_thresh is None:
        args += ["--topk", topk, "--max-out", topk if max_out is None else max_out]
    else:
        args += ["--stage1-thresh", stage1_thresh,
                 "--stage1-min-k", stage1_min_k, "--stage1-max-k", stage1_max_k]
        if max_out is not None:
            args += ["--max-out", max_out]
    args += list(flags)
    if isa is not None:
        args += ["--isa", isa]
    if gate_enable:
        args += ["--gate-enable"]
    if gate_mode is not None:
        args += ["--gate-mode", gate_mode]
    if gate_thresh is not None:
        args += ["--gate-thresh", gate_thresh]
    if skip_rev_early:
        args += ["--skip-rev-early"]
    if dump_pre3d is not None:
        args += ["--dump-pre3d", dump_pre3d]
    if timing_json is not None:
        args += ["--timing-json", timing_json]
    if threads:
        args += ["--threads", threads]
    kernels.run("sw_fast_0p_mmap", args + list(extra))
    return Path(out_tsv)


def search(query_db, target_db, out_tsv=None, *, topk: int = 1000, threads: int | None = None,
           rescore3d: bool | None = None, aa_weight: float | None = None,
           rev: bool = True, tm_fast1: bool = False,
           stage1_thresh: float | None = None,
           stage1_min_k: int = 0, stage1_max_k: int = 0, max_out: int | None = None,
           isa: str | None = None, gate_enable: bool = False, gate_mode: str | None = None,
           gate_thresh: float | None = None, skip_rev_early: bool = False,
           dump_pre3d: str | Path | None = None, timing_json: str | Path | None = None,
           bnb_exact: bool = False, bnb_cqr: str | Path | None = None,
           extra=()):
    """Run the primary 0p search; returns a list of :class:`Hit` sorted per query by score.

    ``rescore3d=None`` uses the paper's primary configuration (with TM-align 3D rescoring) when
    the kernels were built with TM-align, and the unsuperposed structure + sequence score
    (55D geometry + BLOSUM62, ``fwd - rev`` with window-40 composition bias) otherwise.
    The remaining keyword arguments are forwarded to :func:`search_to_file` unchanged.
    """
    kw = dict(topk=topk, threads=threads, rescore3d=rescore3d, aa_weight=aa_weight,
              rev=rev, tm_fast1=tm_fast1, stage1_thresh=stage1_thresh,
              stage1_min_k=stage1_min_k, stage1_max_k=stage1_max_k, max_out=max_out,
              isa=isa, gate_enable=gate_enable, gate_mode=gate_mode,
              gate_thresh=gate_thresh, skip_rev_early=skip_rev_early,
              dump_pre3d=dump_pre3d, timing_json=timing_json,
              bnb_exact=bnb_exact, bnb_cqr=bnb_cqr, extra=extra)
    if out_tsv is not None:
        search_to_file(query_db, target_db, out_tsv, **kw)
        return _read_hits(out_tsv)
    with tempfile.TemporaryDirectory() as td:
        tmp_tsv = Path(td) / "hits.tsv"
        search_to_file(query_db, target_db, tmp_tsv, **kw)
        return _read_hits(tmp_tsv)


def align_pairs(coords_bin, feat_bin, pairs, *, rescore3d: bool | None = None, dump_aln=None,
                kernel: str = "sw_gotoh_t548_aln", extra=()):
    """Score explicit (query, target) pairs with the reference fp32 Gotoh kernel."""
    if rescore3d is None:
        rescore3d = kernels.has_tmalign(kernel)
    flags = K.PRIMARY_SEARCH_FLAGS if rescore3d else K.SEQ_ONLY_SEARCH_FLAGS
    # The reference Gotoh kernels fix the cosine scale at 55.
    keep = []
    it = iter(flags)
    for f in it:
        if f == "--cos-scale":
            next(it)
            continue
        keep.append(f)
    with tempfile.TemporaryDirectory() as td:
        ptsv = Path(td) / "pairs.tsv"
        write_pairs_tsv(ptsv, pairs)
        args = [coords_bin, feat_bin, ptsv, K.DIM, *keep, *extra]
        if dump_aln:
            args += ["--dump-aln", dump_aln]
        r = kernels.run(kernel, args)
    hits = []
    for line in r.stdout.splitlines():
        c = line.split("\t")
        if len(c) >= 3:
            h = Hit(c[0], c[1], float(c[2]))
            if len(c) >= 5:
                h.lddt, h.tm = float(c[3]), float(c[4])
            hits.append(h)
    return hits
