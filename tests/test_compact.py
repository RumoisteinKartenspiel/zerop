"""zerop_compact: lossless compact store, exact features, identical search scores, and input checking."""
from __future__ import annotations

import copy
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zerop import kernels
from zerop.features import featurize
from zerop.io import write_coords_bin, write_seg_bin
from zerop.pool import domain_vector
from zerop.search import createdb, featurize_files, search

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
PDBS = sorted(DATA.glob("*.ent"))
EXPORT = ROOT / "scripts" / "export_compact_tables.py"
DB_FILES = (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca")
STORE_FILES = (".zf", ".zoff", ".zdict", ".zmod", ".sq8", ".sq8p", ".sq8x")


def _kernel(name):
    try:
        return kernels.find_kernel(name)
    except kernels.KernelNotFound:
        return None


pytestmark = pytest.mark.skipif(not (_kernel("zerop_compact") and _kernel("sw_fast_0p_mmap")),
                                reason="zerop_compact / sw_fast_0p_mmap not built")


def _two_chain(e):
    """Copy of ``e`` with a chain change in the middle, where the two CA atoms are at bond distance."""
    d = np.linalg.norm(np.diff(e.ca.astype(np.float64), axis=0), axis=1)
    cut = len(e.seq) // 2
    assert 2.5 < d[cut - 1] < 4.5   # the distance rule alone would not break here
    seg = e.seg.copy()
    seg[cut:] += 1
    bb = np.full((len(e.seq), 3, 3), np.nan, np.float32)
    bb[:, 1] = e.ca
    X = featurize(bb, seg)
    return type(e)("two_" + e.name, e.ca, e.seq, X, seg, domain_vector(X, seg)), cut


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    td = tmp_path_factory.mktemp("compact")
    subprocess.run([sys.executable, str(EXPORT), str(td), "--lmax", "2048"], check=True, capture_output=True)
    env = dict(os.environ, ZC_NULL_TABLE=str(td / "null_moments.f64"))
    zc = str(_kernel("zerop_compact"))

    def run(*args, check=True):
        return subprocess.run([zc, *map(str, args)], check=check, capture_output=True, text=True, env=env)

    ents = featurize_files(PDBS, workers=1)
    two, cut = _two_chain(ents[0])
    assert not np.array_equal(two.feat, ents[0].feat)   # the break changes the descriptors
    ents.append(two)
    stock = createdb(ents, td / "stock")
    write_coords_bin(td / "gallery.coords.bin", ents)
    write_seg_bin(td / "gallery.seg.bin", ents)
    run("build", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "store", "--group", "2", "--seg", td / "gallery.seg.bin")
    qents = [copy.copy(e) for e in ents]
    for e in qents:
        e.name = "q_" + e.name
    qdb = createdb(qents, td / "qdb")
    np.stack([e.vec for e in qents]).astype(np.float32).tofile(td / "q.tier0.f32")
    return dict(td=td, run=run, ents=ents, stock=stock, qdb=qdb, cut=cut)


def _breaks(seg):
    return [i for i in range(1, len(seg)) if seg[i] != seg[i - 1]]


def test_store_is_lossless(setup):
    td, ents = setup["td"], setup["ents"]
    setup["run"]("dump", td / "store", td / "dump.txt")
    lines = (td / "dump.txt").read_text().splitlines()
    k = 0
    for e in ents:
        name, L, brk = lines[k][1:].split()
        assert name == e.name and int(L) == len(e.seq)
        assert ([] if brk == "-" else [int(x) for x in brk.split(",")]) == _breaks(e.seg)
        assert lines[k + 1] == e.seq
        xyz = np.array([list(map(int, s.split())) for s in lines[k + 2:k + 2 + len(e.seq)]], np.int64)
        assert np.array_equal(xyz, np.round(e.ca.astype(np.float64) * 1000).astype(np.int64))
        k += 2 + len(e.seq)
    assert setup["cut"] in _breaks(ents[-1].seg)


def test_features_bit_exact(setup):
    td, ents = setup["td"], setup["ents"]
    setup["run"]("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "cpp", "--seg", td / "gallery.seg.bin")
    ref = np.concatenate([e.feat for e in ents]).astype(np.float32)
    got = np.fromfile(td / "cpp.feat.bin", np.float32).reshape(ref.shape)
    assert np.array_equal(ref, got)
    vref = np.stack([e.vec for e in ents]).astype(np.float32)
    vgot = np.fromfile(td / "cpp.tier0.bin", np.float32).reshape(vref.shape)
    assert np.abs(vref - vgot).max() < 1e-5   # BLAS summation order only


def test_chain_change_at_bond_distance_needs_seg(setup):
    """Without --seg the distance rule misses the chain change, so the descriptors of that entry differ."""
    td, ents = setup["td"], setup["ents"]
    r = setup["run"]("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "noseg")
    assert "no --seg given" in r.stderr
    ref = np.concatenate([e.feat for e in ents]).astype(np.float32)
    got = np.fromfile(td / "noseg.feat.bin", np.float32).reshape(ref.shape)
    n_last = len(ents[-1].seq)
    assert np.array_equal(ref[:-n_last], got[:-n_last])
    assert not np.array_equal(ref[-n_last:], got[-n_last:])


def test_expanded_db_matches_createdb_and_scores_identical(setup):
    td, run = setup["td"], setup["run"]
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids.txt", "--n", "3", "--exact")
    run("expand", td / "store", td / "tier0_proj.f32", td / "ids.txt", td / "mini")
    ids = sorted({int(x) for x in (td / "ids.txt").read_text().split()})
    if ids == list(range(len(setup["ents"]))):
        for ext in DB_FILES:
            assert Path(f"{td / 'mini'}{ext}").read_bytes() == Path(f"{setup['stock']}{ext}").read_bytes(), ext
    ref = {(h.query, h.target): h.score for h in search(setup["qdb"], setup["stock"], topk=3)}
    got = {(h.query, h.target): h.score for h in search(setup["qdb"], td / "mini", topk=3)}
    assert ref == got


def test_exact_shortlist_with_vectors_outside_the_sq8_range(setup):
    """SQ8 ranges sampled from one frame: the other entries are kept as float vectors and --exact still holds."""
    td, run, ents = setup["td"], setup["run"], setup["ents"]
    run("build", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "clip", "--group", "1", "--sample-frames", "1",
        "--seg", td / "gallery.seg.bin")
    rec = 4 + 4 * 512
    sqx = (td / "clip.sq8x").read_bytes()
    # the range is a single point per dimension, so every other entry is outside it (the sampled entry
    # too if its recomputed vector differs in the last bit)
    assert len(sqx) % rec == 0 and len(sqx) // rec >= len(ents) - 1
    V = np.stack([e.vec for e in ents]).astype(np.float32)
    for k in range(len(sqx) // rec):
        i, = struct.unpack_from("<I", sqx, k * rec)
        assert np.abs(np.frombuffer(sqx, np.float32, 512, k * rec + 4) - V[i]).max() < 1e-5
    S = V.astype(np.float64) @ V.astype(np.float64).T
    for n in (1, 2, 3):
        run("stage1", td / "clip", td / "q.tier0.f32", td / "clip_ids.txt", "--n", n, "--exact")
        for qi, line in enumerate((td / "clip_ids.txt").read_text().splitlines()):
            got = {int(x) for x in line.split()}
            order = np.argsort(-S[qi], kind="stable")
            assert set(order[:n + 1].tolist()) <= got                              # float top-(n+1)
            assert set([t for t in order if t != qi][:n]) <= got                   # stock top-n without the query itself


def test_exact_refuses_a_cap(setup):
    td = setup["td"]
    r = setup["run"]("stage1", td / "store", td / "q.tier0.f32", td / "x.txt", "--n", "1", "--exact", "--cap", "1", check=False)
    assert r.returncode != 0 and "--cap" in r.stderr


def _copy_store(td, name):
    for ext in STORE_FILES:
        shutil.copyfile(f"{td / 'store'}{ext}", f"{td / name}{ext}")
    return td / name


def test_corrupt_inputs_are_rejected(setup):
    """Damaged store files, shortlists and inputs end in an error message, never a crash or silent garbage."""
    td, run = setup["td"], setup["run"]
    n = len(setup["ents"])

    def fails(*args, word="corrupt"):
        r = run(*args, check=False)
        assert r.returncode == 1 and word in r.stderr, (args, r.returncode, r.stderr[-300:])

    # offsets pointing past the frame file
    s = _copy_store(td, "bad_off"); b = bytearray(Path(f"{s}.zoff").read_bytes())
    b[-8:] = struct.pack("<Q", 1 << 40); Path(f"{s}.zoff").write_bytes(b)
    fails("dump", s, td / "o.txt")
    # entry count larger than the offsets table
    s = _copy_store(td, "bad_n"); b = bytearray(Path(f"{s}.zoff").read_bytes())
    b[8:12] = struct.pack("<I", 10 ** 9); Path(f"{s}.zoff").write_bytes(b)
    fails("dump", s, td / "o.txt")
    # truncated zoff, truncated frames, a flipped byte in every frame position
    s = _copy_store(td, "bad_trunc"); Path(f"{s}.zoff").write_bytes(Path(f"{s}.zoff").read_bytes()[:-3])
    fails("dump", s, td / "o.txt")
    s = _copy_store(td, "bad_zf"); Path(f"{s}.zf").write_bytes(Path(f"{s}.zf").read_bytes()[:-5])
    fails("dump", s, td / "o.txt")
    zf = Path(f"{td / 'store'}.zf").read_bytes()
    s = _copy_store(td, "bad_flip")
    ref = (td / "dump.txt").read_bytes() if (td / "dump.txt").exists() else None
    if ref is None:
        run("dump", td / "store", td / "dump.txt"); ref = (td / "dump.txt").read_bytes()
    for pos in range(0, len(zf), max(1, len(zf) // 200)):
        b = bytearray(zf); b[pos] ^= 0x5A; Path(f"{s}.zf").write_bytes(b)
        r = run("dump", s, td / "flip.txt", check=False)
        assert r.returncode in (0, 1), (pos, r.returncode)   # no signal
        assert r.returncode == 1 or (td / "flip.txt").read_bytes() == ref, pos
    # rANS model with a frequency table that does not sum to 2^16
    s = _copy_store(td, "bad_mod"); b = bytearray(Path(f"{s}.zmod").read_bytes())
    b[8:12] = struct.pack("<I", 0xFFFFFFFF); Path(f"{s}.zmod").write_bytes(b)
    fails("dump", s, td / "o.txt")
    # SQ8 files of the wrong size or with a bad range / id
    s = _copy_store(td, "bad_sq8"); Path(f"{s}.sq8").write_bytes(Path(f"{s}.sq8").read_bytes()[:-1])
    fails("stage1", s, td / "q.tier0.f32", td / "o.txt", "--n", "1")
    s = _copy_store(td, "bad_sq8p"); Path(f"{s}.sq8p").write_bytes(struct.pack("<f", float("nan")) + Path(f"{s}.sq8p").read_bytes()[4:])
    fails("stage1", s, td / "q.tier0.f32", td / "o.txt", "--n", "1")
    s = _copy_store(td, "bad_sq8x"); Path(f"{s}.sq8x").write_bytes(struct.pack("<I", n) + bytes(4 * 512))
    fails("stage1", s, td / "q.tier0.f32", td / "o.txt", "--n", "1")
    # shortlists: id outside the store (text and binary), count past the end, not a number
    (td / "big.txt").write_text(f"0 {n}\n"); fails("expand", td / "store", td / "tier0_proj.f32", td / "big.txt", td / "m", word="not in the store")
    np.array([1, n + 7], np.uint32).tofile(td / "big.bin"); fails("expand", td / "store", td / "tier0_proj.f32", td / "big.bin", td / "m", word="not in the store")
    np.array([5, 0], np.uint32).tofile(td / "cnt.bin"); fails("expand", td / "store", td / "tier0_proj.f32", td / "cnt.bin", td / "m")
    (td / "nan.txt").write_text("0 x 1\n"); fails("expand", td / "store", td / "tier0_proj.f32", td / "nan.txt", td / "m", word="not a list of ids")
    # queries: wrong size, non-finite
    (td / "q_short.f32").write_bytes(bytes(4 * 512 + 2)); fails("stage1", td / "store", td / "q_short.f32", td / "o.txt", word="expected float32")
    np.full(512, np.nan, np.float32).tofile(td / "q_nan.f32"); fails("stage1", td / "store", td / "q_nan.f32", td / "o.txt", word="not finite")
    # coords.bin: non-finite coordinate, absurd length, truncated; --seg of the wrong size
    raw = (td / "gallery.coords.bin").read_bytes()
    k, = struct.unpack_from("<i", raw, 4)
    b = bytearray(raw); b[12 + k:16 + k] = struct.pack("<f", float("inf")); (td / "inf.coords.bin").write_bytes(b)
    fails("build", td / "inf.coords.bin", td / "tier0_proj.f32", td / "s2", word="not finite")
    b = bytearray(raw); b[8 + k:12 + k] = struct.pack("<i", 2 ** 31 - 1); (td / "len.coords.bin").write_bytes(b)
    fails("build", td / "len.coords.bin", td / "tier0_proj.f32", td / "s2", word="outside 0..65535")
    (td / "cut.coords.bin").write_bytes(raw[:len(raw) // 2])
    fails("build", td / "cut.coords.bin", td / "tier0_proj.f32", td / "s2", word="truncated")
    (td / "short.seg.bin").write_bytes((td / "gallery.seg.bin").read_bytes()[:-4])
    fails("build", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "s2", "--seg", td / "short.seg.bin", word="--seg")
    # arguments
    fails("stage1", td / "store", td / "q.tier0.f32", td / "o.txt", "--n", "0", word="--n")
    fails("stage1", td / "store", td / "q.tier0.f32", td / "o.txt", "--n", "abc", word="bad argument")


def _write_fsdb(prefix, records):
    """Synthetic Foldseek DB at ``prefix``: records are (name, seq, _ca bytes without the trailing NUL)."""
    for key, recs in (("", [r[1].encode() + b"\n\0" for r in records]), ("_ca", [r[2] + b"\0" for r in records]),
                      ("_h", [r[0].encode() + b"\n\0" for r in records])):
        off = np.cumsum([0] + [len(b) for b in recs])
        Path(f"{prefix}{key}").write_bytes(b"".join(recs))
        Path(f"{prefix}{key}.index").write_text("".join(f"{i}\t{off[i]}\t{len(b)}\n" for i, b in enumerate(recs)))


def _ca_f32(ca):
    """Float _ca layout: x[L], y[L], z[L] as float32."""
    return np.ascontiguousarray(np.asarray(ca, np.float32).T).tobytes()


def _ca_d16(ca):
    """Foldseek delta layout: per axis an int32 start in milli-A and L-1 int16 deltas, then one pad byte."""
    m = np.round(ca.astype(np.float64) * 1000).astype(np.int64).T
    d = np.diff(m, axis=1)
    assert np.abs(d).max() < 2 ** 15
    return b"".join(struct.pack("<i", int(a[0])) + da.astype("<i2").tobytes() for a, da in zip(m, d)) + b"\0"


def _dist_breaks(ca):
    d = np.linalg.norm(np.diff(ca.astype(np.float32).astype(np.float64), axis=0), axis=1)
    return [i + 1 for i in np.flatnonzero(~((d > 2.5) & (d < 4.5)))]


def _parse_dump(path):
    lines = path.read_text().splitlines(); k = 0; out = []
    while k < len(lines):
        name, L, brk = lines[k][1:].split(); L = int(L)
        xyz = np.array([list(map(int, s.split())) for s in lines[k + 2:k + 2 + L]], np.int64).reshape(L, 3)
        out.append((name, lines[k + 1], [] if brk == "-" else [int(x) for x in brk.split(",")], xyz))
        k += 2 + L
    return out


@pytest.fixture(scope="module")
def fs_d16(setup):
    """Store built from a Foldseek DB in the delta-int16 _ca layout, of all entries and of all but the two-chain one."""
    td, run, ents = setup["td"], setup["run"], setup["ents"]
    errs = []
    for tag, es in (("d16", ents), ("d16s", ents[:-1])):
        _write_fsdb(td / tag, [(e.name, e.seq, _ca_d16(e.ca)) for e in es])
        assert Path(f"{td / tag}_ca.index").read_text().splitlines()[0].split("\t")[2] == str(6 * len(es[0].seq) + 8)
        errs.append(run("build", td / tag, td / "tier0_proj.f32", td / f"{tag}store", "--group", "2").stderr)
    return dict(stderr=errs, store=td / "d16store", short=td / "d16sstore")


def test_foldseek_d16_is_lossless(setup, fs_d16):
    td, ents = setup["td"], setup["ents"]
    for err in fs_d16["stderr"]:
        assert "bad=0" in err and "off the 0.001 A grid" not in err, err
    setup["run"]("dump", fs_d16["store"], td / "d16dump.txt")
    got = _parse_dump(td / "d16dump.txt")
    assert len(got) == len(ents)
    for e, (name, seq, brk, xyz) in zip(ents, got):
        assert name == e.name and seq == e.seq
        assert brk == _dist_breaks(e.ca)
        assert np.array_equal(xyz, np.round(e.ca.astype(np.float64) * 1000).astype(np.int64))
    assert ents[-1].name.startswith("two_") and setup["cut"] not in got[-1][2]   # no chain info in a Foldseek DB


def test_foldseek_d16_expanded_scores_identical(setup, fs_d16):
    td, run, ents = setup["td"], setup["run"], setup["ents"][:-1]
    stock = createdb(ents, td / "d16stock")
    qents = [copy.copy(e) for e in ents]
    for e in qents:
        e.name = "q_" + e.name
    qdb = createdb(qents, td / "d16qdb")
    np.stack([e.vec for e in qents]).astype(np.float32).tofile(td / "d16q.f32")
    run("stage1", fs_d16["short"], td / "d16q.f32", td / "d16ids.txt", "--n", "2", "--exact")
    run("expand", fs_d16["short"], td / "tier0_proj.f32", td / "d16ids.txt", td / "d16mini")
    ref = {(h.query, h.target): h.score for h in search(qdb, stock, topk=2)}
    got = {(h.query, h.target): h.score for h in search(qdb, td / "d16mini", topk=2)}
    assert ref == got


def test_foldseek_malformed_index_is_rejected(setup):
    td, run, e = setup["td"], setup["run"], setup["ents"][0]
    _write_fsdb(td / "mal", [(e.name, e.seq, _ca_f32(e.ca))])
    good = Path(f"{td / 'mal'}_ca.index").read_text()
    for bad in ("0\t0\n", "0\tx\t5\n", f"0\t0\t{2 ** 32 + 1}\n"):
        Path(f"{td / 'mal'}_ca.index").write_text(bad)
        r = run("build", td / "mal", td / "tier0_proj.f32", td / "malstore", check=False)
        assert r.returncode == 1 and "malformed" in r.stderr, (bad, r.returncode, r.stderr[-300:])
    Path(f"{td / 'mal'}_ca.index").write_text(good)
    run("build", td / "mal", td / "tier0_proj.f32", td / "malstore")


def test_foldseek_ca_with_bad_coordinates_is_an_empty_entry(setup):
    """A Foldseek _ca record with a non-finite float coordinate is not quantized; the entry is stored empty."""
    td, run, ents = setup["td"], setup["run"], setup["ents"][:2]
    ca = ents[1].ca.copy(); ca[3, 1] = np.nan
    _write_fsdb(td / "fs", [(ents[0].name, ents[0].seq, _ca_f32(ents[0].ca)), (ents[1].name, ents[1].seq, _ca_f32(ca))])
    r = run("build", td / "fs", td / "tier0_proj.f32", td / "fsstore", "--group", "2")
    assert "1 entries could not be stored" in r.stderr
    run("dump", td / "fsstore", td / "fsdump.txt")
    heads = [l for l in (td / "fsdump.txt").read_text().splitlines() if l.startswith(">")]
    assert heads[0].split()[:2] == [">" + ents[0].name, str(len(ents[0].seq))] and heads[1].split()[:2] == [">" + ents[1].name, "0"]
    (td / "fs.index").write_text(f"0\t0\t{Path(td / 'fs').stat().st_size + 99}\n1\t0\t5\n")
    r = run("build", td / "fs", td / "tier0_proj.f32", td / "fsstore2", check=False)
    assert r.returncode == 1 and "outside the data file" in r.stderr


def test_foldseek_float_off_grid_and_out_of_range(setup):
    """Off-grid float coordinates are rounded with a warning; |x| * 1000 beyond int32 leaves the entry empty."""
    td, run, ents = setup["td"], setup["run"], setup["ents"][:2]
    off = ents[0].ca.copy(); off[2, 0] += np.float32(0.0003)
    _write_fsdb(td / "og", [(ents[0].name, ents[0].seq, _ca_f32(off)), (ents[1].name, ents[1].seq, _ca_f32(ents[1].ca))])
    r = run("build", td / "og", td / "tier0_proj.f32", td / "ogstore")
    assert "WARNING 1 entries had float coordinates off the 0.001 A grid" in r.stderr and "bad=0" in r.stderr, r.stderr
    run("dump", td / "ogstore", td / "ogdump.txt")
    xyz = _parse_dump(td / "ogdump.txt")[0][3]
    assert np.array_equal(xyz, np.round(off.astype(np.float64) * 1000).astype(np.int64))
    big = ents[1].ca.copy(); big[5, 2] = np.float32(3e6)
    _write_fsdb(td / "big", [(ents[0].name, ents[0].seq, _ca_f32(ents[0].ca)), (ents[1].name, ents[1].seq, _ca_f32(big))])
    r = run("build", td / "big", td / "tier0_proj.f32", td / "bigstore")
    assert "1 entries could not be stored" in r.stderr, r.stderr
    run("dump", td / "bigstore", td / "bigdump.txt")
    assert [len(x[1]) for x in _parse_dump(td / "bigdump.txt")] == [len(ents[0].seq), 0]


def test_gpu_matches_cpu(setup):
    """--gpu: same descriptors (up to CUDA exp last-bit rounding), same vectors to BLAS order, same shortlist."""
    td, run = setup["td"], setup["run"]
    seg = ["--seg", td / "gallery.seg.bin"]
    try:
        run("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "gpu", *seg, "--gpu")
    except subprocess.CalledProcessError as e:
        pytest.skip("no CUDA build or device: " + (e.stderr or "").strip()[-120:])
    run("feat-set", td / "gallery.coords.bin", td / "tier0_proj.f32", td / "cpu", *seg)
    a = np.fromfile(td / "cpu.feat.bin", np.float32); b = np.fromfile(td / "gpu.feat.bin", np.float32)
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-9
    va = np.fromfile(td / "cpu.tier0.bin", np.float32); vb = np.fromfile(td / "gpu.tier0.bin", np.float32)
    assert np.abs(va - vb).max() < 1e-5
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids_gpu.txt", "--n", "3", "--exact", "--gpu")
    run("stage1", td / "store", td / "q.tier0.f32", td / "ids_cpu.txt", "--n", "3", "--exact")
    sets = lambda p: [set(l.split()) for l in p.read_text().splitlines()]
    assert sets(td / "ids_gpu.txt") == sets(td / "ids_cpu.txt")


def test_binary_shortlist_matches_text(setup):
    """OUT_IDS ending in .bin holds the same shortlists (uint32 count + ids per query) and expands the same."""
    td, run = setup["td"], setup["run"]
    run("stage1", td / "store", td / "q.tier0.f32", td / "s.txt", "--n", "3", "--exact")
    run("stage1", td / "store", td / "q.tier0.f32", td / "s.bin", "--n", "3", "--exact")
    b = np.fromfile(td / "s.bin", np.uint32); pos = 0; got = []
    while pos < len(b):
        got.append([int(x) for x in b[pos + 1:pos + 1 + b[pos]]]); pos += int(b[pos]) + 1
    assert got == [[int(x) for x in l.split()] for l in (td / "s.txt").read_text().splitlines()]
    run("expand", td / "store", td / "tier0_proj.f32", td / "s.txt", td / "mt")
    run("expand", td / "store", td / "tier0_proj.f32", td / "s.bin", td / "mb")
    for ext in DB_FILES:
        assert Path(f"{td / 'mt'}{ext}").read_bytes() == Path(f"{td / 'mb'}{ext}").read_bytes(), ext
